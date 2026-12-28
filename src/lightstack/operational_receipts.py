"""Optional aggregate operational receipts, separate from existing raw traces.

Only fixed categories, bounded numeric observations and coarse status flags
are retained. No event payload, source identity, corpus revision identifier,
query, citation reference, model name, path or provider secret is recorded.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import Any

from .errors import LightStackError, ProviderError
from .publication_guard import CorpusRecoveryRequired

_SCHEMA = "lightstack-operational-receipt/v1"
_STORE_SCHEMA = "lightstack-operational-receipts/v1"
_FILENAME = "operational-receipts-v1.json"
_MODES = {"auto", "agentic", "lexical", "vector", "hybrid", "graph", "global", "sql", "unknown"}
_LEXICAL = {"legacy-v1", "unicode-nfc-v1", "unicode-table-v1", "unknown"}
_RUNTIME = {"offline", "standard", "unknown"}
_RERANK = {"enabled", "disabled", "unknown"}
_OUTCOMES = {"completed", "abstained", "failed", "provider_error", "recovery_required", "clarification", "abandoned", "incomplete"}
_CACHE = {"hit", "miss", "bypass", "unknown"}
_CORPUS = {"ready_unchanged", "changed", "unverified"}
_STAGES = ("embedding", "llm", "reranker", "retrieval", "verification")
_COUNTS = ("events", "tool_starts", "tool_ends", "retrieval_events", "reported_items", "verification_events")
_MAX_COUNT = 4096
_MAX_DURATION_MS = 86_400_000
_MAX_RECEIPTS = 128
_MAX_STORE_BYTES = 256 * 1024
_MAX_RECEIPT_BYTES = 4096
_PUBLICATION = re.compile(r"(ready|dirty):[0-9a-f]{32}")
_STORE_LOCK = Lock()
log = logging.getLogger("lightstack.operational_receipts")


class ReceiptError(LightStackError):
    """An explicit receipt could not be validated or retained safely."""


def _category(value: Any, allowed: set[str], default: str = "unknown") -> str:
    return value if isinstance(value, str) and value in allowed else default


def _error_outcome(code: Any) -> str:
    if code == "provider_error":
        return "provider_error"
    if code == "corpus_recovery_required":
        return "recovery_required"
    return "failed"


def _boolean(value: Any) -> bool | None:
    return value if type(value) is bool else None


def receipt_profile(
    *,
    lexical_profile: Any = None,
    offline: Any = None,
    reranking: Any = None,
    parallel_hybrid: Any = None,
    diverse_evidence: Any = None,
) -> dict[str, Any]:
    """Project allowed operational profile categories, never arbitrary config."""
    return {
        "lexical_index": _category(lexical_profile, _LEXICAL),
        "runtime": "offline" if offline is True else "standard" if offline is False else "unknown",
        "reranking": "enabled" if reranking is True else "disabled" if reranking is False else "unknown",
        "parallel_hybrid": _boolean(parallel_hybrid),
        "diverse_evidence": _boolean(diverse_evidence),
    }


def corpus_generation_state(before: Any, after: Any) -> str:
    """Return only generation relation, without retaining either opaque marker."""
    if not isinstance(before, str) or not isinstance(after, str):
        return "unverified"
    if not _PUBLICATION.fullmatch(before) or not _PUBLICATION.fullmatch(after):
        return "unverified"
    if before != after:
        return "changed"
    return "ready_unchanged" if before.startswith("ready:") else "unverified"


def _valid_counter(value: Any, maximum: int = _MAX_COUNT) -> bool:
    return type(value) is int and 0 <= value <= maximum


def _elapsed(value: Any) -> int:
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
    except (OverflowError, ValueError):
        valid = False
    if not valid:
        raise ReceiptError("invalid aggregate duration")
    return min(round(value), _MAX_DURATION_MS)


def _validate_profile(profile: Any) -> None:
    if (
        not isinstance(profile, dict)
        or set(profile) != {"lexical_index", "runtime", "reranking", "parallel_hybrid", "diverse_evidence"}
        or _category(profile["lexical_index"], _LEXICAL) != profile["lexical_index"]
        or _category(profile["runtime"], _RUNTIME) != profile["runtime"]
        or _category(profile["reranking"], _RERANK) != profile["reranking"]
        or any(profile[key] is not None and type(profile[key]) is not bool for key in ("parallel_hybrid", "diverse_evidence"))
    ):
        raise ReceiptError("invalid redacted profile")


def _bounded_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def validate_receipt(receipt: Any) -> bytes:
    """Strictly reject arbitrary fields even when called by a local store user."""
    if (
        not isinstance(receipt, dict)
        or set(receipt) != {
            "schema", "requested_route", "observed_route", "profile", "corpus_state", "outcome",
            "duration_ms", "counts", "calls", "answer_cache", "evidence_cache", "degradation_observed",
            "citation_count", "observation_capped", "observation_incomplete",
        }
        or receipt["schema"] != _SCHEMA
    ):
        raise ReceiptError("invalid operational receipt schema")
    for key, allowed in (
        ("requested_route", _MODES), ("observed_route", _MODES), ("corpus_state", _CORPUS),
        ("outcome", _OUTCOMES), ("answer_cache", _CACHE), ("evidence_cache", _CACHE),
    ):
        if not isinstance(receipt[key], str) or receipt[key] not in allowed:
            raise ReceiptError("invalid operational receipt category")
    _validate_profile(receipt["profile"])
    if (
        not _valid_counter(receipt["duration_ms"], _MAX_DURATION_MS)
        or type(receipt["degradation_observed"]) is not bool or type(receipt["observation_capped"]) is not bool
        or type(receipt["observation_incomplete"]) is not bool
        or (receipt["citation_count"] is not None and not _valid_counter(receipt["citation_count"]))
        or not isinstance(receipt["counts"], dict) or set(receipt["counts"]) != set(_COUNTS)
        or not all(_valid_counter(value) for value in receipt["counts"].values())
        or not isinstance(receipt["calls"], dict) or set(receipt["calls"]) != set(_STAGES)
    ):
        raise ReceiptError("invalid aggregate operational receipt counts")
    for stage in receipt["calls"].values():
        if stage is None:
            continue  # no explicit call-level instrumentation for this stage
        if (
            not isinstance(stage, dict) or set(stage) != {"count", "failed", "duration_ms"}
            or not _valid_counter(stage["count"]) or not _valid_counter(stage["failed"])
            or stage["failed"] > stage["count"] or not _valid_counter(stage["duration_ms"], _MAX_DURATION_MS)
        ):
            raise ReceiptError("invalid aggregate call instrumentation")
    try:
        encoded = _bounded_json(receipt)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReceiptError("invalid operational receipt data") from exc
    if len(encoded) > _MAX_RECEIPT_BYTES:
        raise ReceiptError("operational receipt size limit exceeded")
    return encoded


class TurnReceipt:
    """Accumulate one opted-in request; never retain event objects."""

    def __init__(
        self,
        *,
        requested_route: Any,
        profile: dict[str, Any],
        instrumented_stages: tuple[str, ...] = (),
        answer_cache: str = "unknown",
        evidence_cache: str = "unknown",
    ):
        _validate_profile(profile)
        if not isinstance(instrumented_stages, tuple) or any(
            not isinstance(kind, str) or kind not in _STAGES for kind in instrumented_stages
        ):
            raise ReceiptError("unknown call instrumentation stage")
        self._started = perf_counter_ns()
        self._finished: dict | None = None
        self._requested = _category(requested_route.casefold() if isinstance(requested_route, str) else requested_route, _MODES)
        self._route = "unknown"
        self._profile = deepcopy(profile)
        self._answer_cache = _category(answer_cache, _CACHE)
        self._evidence_cache = _category(evidence_cache, _CACHE)
        self._counts = dict.fromkeys(_COUNTS, 0)
        self._calls = {
            stage: {"count": 0, "failed": 0, "duration_ms": 0} if stage in instrumented_stages else None
            for stage in _STAGES
        }
        self._capped = False
        self._observation_incomplete = False
        self._terminal_conflict = False
        self._degraded = False
        self._citation_count: int | None = None
        self._terminal: str | None = None
        self._error: str | None = None

    def _add(self, key: str, amount: int = 1) -> None:
        next_count = self._counts[key] + amount
        if next_count > _MAX_COUNT:
            self._capped = True
        self._counts[key] = min(next_count, _MAX_COUNT)

    def _check_open(self) -> None:
        if self._finished is not None:
            raise ReceiptError("operational receipt already finalized")

    def observe(self, event: Any) -> None:
        """Inspect only fixed event keys; do not retain event contents or IDs."""
        self._check_open()
        if not isinstance(event, dict):
            return
        self._add("events")
        kind = event.get("type")
        if self._terminal is not None and kind in ("done", "clarify", "error"):
            self._terminal = "incomplete"
            self._terminal_conflict = True
            self._observation_incomplete = True
            return
        if kind == "start":
            self._route = _category(event.get("mode"), _MODES, self._route)
            if event.get("cached") is True:
                self._answer_cache = "hit"
        elif kind == "route":
            self._route = _category(event.get("route"), _MODES, self._route)
        elif kind == "tool_start":
            self._add("tool_starts")
        elif kind == "tool_end":
            self._add("tool_ends")
        elif kind == "retrieval":
            self._add("retrieval_events")
            count = event.get("count")
            if type(count) is int and count >= 0:
                self._add("reported_items", count)
            if event.get("evidence_cached") is True:
                self._evidence_cache = "hit"
        elif kind == "verification":
            self._add("verification_events")
        elif kind == "error":
            self._error = _error_outcome(event.get("code"))
        elif kind == "clarify":
            self._terminal = "clarification"
        elif kind == "done":
            error = event.get("error")
            has_error = (isinstance(error, str) and bool(error)) or error is True
            if self._error is not None and not has_error:
                self._terminal = "incomplete"
                self._terminal_conflict = True
                self._observation_incomplete = True
            elif has_error:
                typed = _error_outcome(event.get("error_code"))
                self._terminal = typed if typed != "failed" else self._error or "failed"
            elif event.get("abstained") is True:
                self._terminal = "abstained"
            elif isinstance(event.get("answer"), str) and event["answer"].strip():
                self._terminal = "completed"
            else:
                self._terminal = "incomplete"
            citations = event.get("citations")
            if isinstance(citations, list):
                self._citation_count = min(len(citations), _MAX_COUNT)
                self._capped |= len(citations) > _MAX_COUNT
        if event.get("degraded") is True or event.get("retrieval_degraded") is True:
            self._degraded = True

    def record_call(self, stage: str, *, duration_ms: float, ok: bool) -> None:
        """Explicit instrumentation only; model-call counts are never guessed."""
        self._check_open()
        if not isinstance(stage, str) or stage not in _STAGES or type(ok) is not bool:
            raise ReceiptError("invalid call instrumentation category")
        measured = _elapsed(duration_ms)
        self._capped |= duration_ms > _MAX_DURATION_MS
        record = self._calls[stage]
        if record is None:
            record = self._calls[stage] = {"count": 0, "failed": 0, "duration_ms": 0}
        if record["count"] >= _MAX_COUNT or record["duration_ms"] + measured > _MAX_DURATION_MS:
            self._capped = True
        record["count"] = min(record["count"] + 1, _MAX_COUNT)
        record["failed"] = min(record["failed"] + int(not ok), _MAX_COUNT)
        record["duration_ms"] = min(record["duration_ms"] + measured, _MAX_DURATION_MS)

    def finish(self, *, corpus_state: str = "unverified", outcome: str | None = None) -> dict[str, Any]:
        """Finalize once, including abandoned or exception paths."""
        if self._finished is not None:
            return deepcopy(self._finished)
        if not isinstance(corpus_state, str) or corpus_state not in _CORPUS:
            raise ReceiptError("invalid corpus generation state")
        if outcome is not None and (not isinstance(outcome, str) or outcome not in _OUTCOMES):
            raise ReceiptError("invalid operational receipt outcome")
        elapsed = max(0, (perf_counter_ns() - self._started) / 1_000_000)
        self._capped |= elapsed > _MAX_DURATION_MS
        final_outcome = self._terminal or self._error or outcome or "abandoned"
        if outcome in {"provider_error", "recovery_required"} and final_outcome not in {"completed", "abstained", "clarification"}:
            final_outcome = outcome
        if self._terminal_conflict or (self._observation_incomplete and final_outcome in {"completed", "incomplete"}):
            final_outcome = "incomplete"
        if final_outcome == "recovery_required":
            corpus_state = "unverified"
        receipt = {
            "schema": _SCHEMA,
            "requested_route": self._requested,
            "observed_route": self._route,
            "profile": deepcopy(self._profile),
            "corpus_state": corpus_state,
            "outcome": final_outcome,
            "duration_ms": _elapsed(elapsed),
            "counts": deepcopy(self._counts),
            "calls": deepcopy(self._calls),
            "answer_cache": self._answer_cache,
            "evidence_cache": self._evidence_cache,
            "degradation_observed": self._degraded,
            "citation_count": self._citation_count,
            "observation_capped": self._capped,
            "observation_incomplete": self._observation_incomplete,
        }
        validate_receipt(receipt)
        self._finished = receipt
        return deepcopy(receipt)


def new_turn_receipt(*, enabled: bool = False, **kwargs) -> TurnReceipt | None:
    """Default off: no timestamps, event observations, or persistence."""
    return TurnReceipt(**kwargs) if enabled is True else None


class ReceiptStore:
    """Single-owner-process bounded local aggregate snapshot, explicitly enabled."""

    def __init__(self, directory: Path, *, enabled: bool = False, keep: int = 64):
        if type(keep) is not int or not 1 <= keep <= _MAX_RECEIPTS:
            raise ReceiptError("operational receipt retention limit is invalid")
        self.directory = Path(directory)
        self.enabled = enabled is True
        self.keep = keep

    @property
    def path(self) -> Path:
        return self.directory / _FILENAME

    def _read(self) -> list[dict]:
        if self.directory.is_symlink() or not self.directory.is_dir() or self.path.is_symlink():
            raise ReceiptError("operational receipt directory must be an existing local directory")
        if not self.path.exists():
            return []
        if not self.path.is_file():
            raise ReceiptError("operational receipt store is not a regular local file")
        with self.path.open("rb") as source:
            data = source.read(_MAX_STORE_BYTES + 1)
        if len(data) > _MAX_STORE_BYTES:
            raise ReceiptError("operational receipt store size limit exceeded")
        envelope = json.loads(data)
        if (
            not isinstance(envelope, dict) or set(envelope) != {"schema", "receipts"}
            or envelope["schema"] != _STORE_SCHEMA
            or not isinstance(envelope["receipts"], list) or len(envelope["receipts"]) > _MAX_RECEIPTS
            or _bounded_json(envelope) != data
        ):
            raise ReceiptError("invalid operational receipt store")
        for receipt in envelope["receipts"]:
            validate_receipt(receipt)
        return envelope["receipts"]

    def read(self) -> list[dict]:
        if not self.enabled:
            return []
        try:
            with _STORE_LOCK:
                return self._read()[-self.keep:]
        except ReceiptError:
            raise
        except Exception:
            raise ReceiptError("operational receipt store unreadable") from None

    def append(self, receipt: dict) -> bool:
        """Publish a bounded snapshot atomically; disabled appends touch nothing."""
        if not self.enabled:
            return False
        # Detach caller mutation before publishing.
        record = json.loads(validate_receipt(receipt))
        temporary = None
        try:
            with _STORE_LOCK:
                records = [*self._read(), record][-self.keep:]
                payload = _bounded_json({"schema": _STORE_SCHEMA, "receipts": records})
                while len(payload) > _MAX_STORE_BYTES and len(records) > 1:
                    records = records[1:]
                    payload = _bounded_json({"schema": _STORE_SCHEMA, "receipts": records})
                if len(payload) > _MAX_STORE_BYTES:
                    raise ReceiptError("operational receipt retention size limit exceeded")
                with tempfile.NamedTemporaryFile(
                    dir=self.directory, prefix=".operational-receipts-", delete=False,
                ) as target:
                    temporary = Path(target.name)
                    target.write(payload)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, self.path)
            return True
        except ReceiptError:
            raise
        except Exception:
            raise ReceiptError("operational receipt store write failed") from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _publication_marker(root: Path) -> str | None:
    """Bound only the local publication marker; do not inspect source data."""
    path = Path(root) / "cache-revision"
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            raw = stream.read(65)
        marker = raw.decode("ascii")
        return marker if _PUBLICATION.fullmatch(marker) else None
    except (OSError, UnicodeError):
        return None


def observe_turn_event(receipt: TurnReceipt | None, event: Any) -> None:
    """Instrumentation failure must not interrupt the original query."""
    if receipt is not None:
        try:
            receipt.observe(event)
        except Exception:
            receipt._observation_incomplete = True
            log.warning("operational receipt observation unavailable")


@contextmanager
def capture_turn_receipt(
    root: Path,
    *,
    enabled: bool = False,
    requested_route: Any = None,
    profile: dict[str, Any] | None = None,
    answer_cache: str = "unknown",
    evidence_cache: str = "unknown",
) -> Iterator[TurnReceipt | None]:
    """Own one explicit per-turn receipt's lifecycle without changing stream output.

    Normal terminal events, typed failures, generator close and abandoned
    consumers all pass through finalization. Disabled capture does not read the
    marker, start a clock, create a store or touch the filesystem.
    """
    if enabled is not True:
        yield None
        return
    try:
        receipt = new_turn_receipt(
            enabled=True, requested_route=requested_route,
            profile=profile if profile is not None else receipt_profile(),
            answer_cache=answer_cache, evidence_cache=evidence_cache,
        )
        before = _publication_marker(root)
    except Exception:
        log.warning("operational receipt initialization unavailable")
        yield None
        return
    outcome = None
    try:
        yield receipt
    except CorpusRecoveryRequired:
        outcome = "recovery_required"
        raise
    except ProviderError:
        outcome = "provider_error"
        raise
    except Exception:
        outcome = "failed"
        raise
    finally:
        if receipt is not None:
            try:
                after = _publication_marker(root)
                report = receipt.finish(corpus_state=corpus_generation_state(before, after), outcome=outcome)
                ReceiptStore(root, enabled=True).append(report)
            except Exception:
                # Never mask a provider/query/recovery exception or expose
                # filesystem paths and errors through receipt diagnostics.
                log.warning("operational receipt persistence unavailable")
