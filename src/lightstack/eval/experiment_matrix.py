"""Bounded, paired retrieval-only experiments with redacted aggregate output."""

from __future__ import annotations

import hashlib
import math
import re
import statistics
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import yaml

from ..errors import LightStackError
from ..index_doctor import MAX_MANIFEST_BYTES, _read, inspect_index
from ..pipeline import assert_embedding_profile
from ..provenance import normalize_locator
from ..providers.embeddings import SentenceTransformerEmbeddings
from ..retrieval.lexical_rag import search_chunks
from ..retrieval.vector_rag import hybrid_search, semantic_search
from ..stores.lexical import LEGACY_PROFILE, TABLE_PROFILE, UNICODE_PROFILE

if TYPE_CHECKING:
    from ..service import LightStack

MAX_CASES = 64
MAX_GOLDEN_BYTES = 256 * 1024
MAX_EXPECTED = 32
MAX_K = 64
PROFILES = ("lexical", "lexical_diverse", "dense", "hybrid_serial", "hybrid_parallel", "hybrid_diverse", "hybrid_parallel_diverse")
_CASE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_READY = re.compile(rb"ready:[0-9a-f]{32}")


class MatrixError(LightStackError):
    """Experiment refused or not complete enough to report paired metrics."""


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise MatrixError("duplicate experiment mapping field")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _bounded_string(value: Any, limit: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit and bool(value.strip())


def load_experiment_cases(path: Path) -> list[dict[str, Any]]:
    try:
        raw = _read(Path(path), MAX_GOLDEN_BYTES)
        if raw is None:
            raise MatrixError("experiment case file not found")
        loader = _UniqueLoader(raw)
        try:
            data = loader.get_single_data()
        finally:
            loader.dispose()
        if not isinstance(data, dict) or set(data) != {"cases"}:
            raise MatrixError("experiment file must contain only a cases list")
        return validate_cases(data["cases"])
    except MatrixError:
        raise
    except Exception as exc:
        raise MatrixError("experiment case file is malformed or oversized") from exc


def validate_cases(cases: Any) -> list[dict[str, Any]]:
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise MatrixError("experiment needs a bounded nonempty cases list")
    normalized = []
    case_ids = set()
    for case in cases:
        if (
            not isinstance(case, dict) or set(case) != {"id", "question", "expected"}
            or not isinstance(case["id"], str) or not _CASE_ID.fullmatch(case["id"])
            or case["id"] in case_ids or not _bounded_string(case["question"], 2048)
            or not isinstance(case["expected"], list) or not 1 <= len(case["expected"]) <= MAX_EXPECTED
        ):
            raise MatrixError("invalid or duplicate experiment case identity")
        case_ids.add(case["id"])
        expected = []
        identities = set()
        for label in case["expected"]:
            if (
                not isinstance(label, dict) or not {"doc_id", "chunk_id"} <= set(label) <= {"doc_id", "chunk_id", "locator"}
                or not _bounded_string(label["doc_id"], 1024) or not _bounded_string(label["chunk_id"], 1024)
            ):
                raise MatrixError("invalid expected evidence identity")
            identity = label["chunk_id"], label["doc_id"]
            if identity in identities:
                raise MatrixError("duplicate expected evidence identity")
            identities.add(identity)
            locator = normalize_locator(label.get("locator"))
            if label.get("locator") is not None and locator is None:
                raise MatrixError("invalid expected evidence locator")
            expected.append({"chunk_id": identity[0], "doc_id": identity[1], "locator": locator})
        normalized.append({"id": case["id"], "question": case["question"], "expected": expected})
    return normalized


def _publication(root: Path) -> tuple[bytes, bytes]:
    try:
        marker = _read(root / "cache-revision", 64)
        manifest = _read(root / "manifest.jsonl", MAX_MANIFEST_BYTES)
        if marker is None or manifest is None or not _READY.fullmatch(marker):
            raise MatrixError("experiment requires a ready corpus revision")
        return marker, hashlib.sha256(manifest).digest()
    except (OSError, ValueError) as exc:
        raise MatrixError("experiment publication unavailable") from exc


def _check_expected(service: LightStack, cases: list[dict[str, Any]]) -> None:
    # Exact indexed chunk identities only; no text, source file, or provider lookup.
    labels = {(label["chunk_id"], label["doc_id"]) for case in cases for label in case["expected"]}
    rows = service.lexical.get_by_ids(sorted({chunk_id for chunk_id, _ in labels}))
    present = {
        (row.get("id"), row.get("doc_id")): normalize_locator(row.get("locator"))
        for row in rows if row.get("kind") == "chunk"
    }
    if not labels <= set(present):
        raise MatrixError("expected evidence identity absent in current corpus")
    for case in cases:
        for label in case["expected"]:
            identity = label["chunk_id"], label["doc_id"]
            if label["locator"] is not None and present[identity] != label["locator"]:
                raise MatrixError("expected evidence locator differs from current corpus")


def _retrieve(service: LightStack, variant: str, question: str, k: int, on_degraded):
    if variant in {"lexical", "lexical_diverse"}:
        return search_chunks(service.lexical, question, top_k=k, diverse_evidence=variant == "lexical_diverse")
    if variant == "dense":
        return semantic_search(service.embeddings, service.vector, question, top_k=k, on_degraded=on_degraded)
    return hybrid_search(
        service.embeddings, service.vector, service.lexical, question, top_k=k,
        parallel=variant in {"hybrid_parallel", "hybrid_parallel_diverse"},
        diverse_evidence=variant in {"hybrid_diverse", "hybrid_parallel_diverse"},
        on_degraded=on_degraded,
    )


def _metrics(items, expected: list[dict[str, Any]], k: int) -> dict[str, float]:
    if not isinstance(items, list) or len(items) > k:
        raise MatrixError("retrieval profile produced an invalid ranklist")
    labels = {(label["chunk_id"], label["doc_id"]): label["locator"] for label in expected}
    found = set()
    seen = set()
    first = 0
    for rank, item in enumerate(items, start=1):
        identity = item.chunk_id, item.doc_id
        if not item.chunk_id or not item.doc_id or identity in seen:
            raise MatrixError("retrieval profile produced duplicate or missing evidence identity")
        seen.add(identity)
        if identity in labels and (labels[identity] is None or normalize_locator(item.locator) == labels[identity]):
            if not first:
                first = rank
            found.add(identity)
    return {
        "hit": float(bool(found)),
        "reciprocal_rank": 1 / first if first else 0.0,
        "recall": len(found) / len(labels),
        "all_evidence": float(len(found) == len(labels)),
    }


def _aggregate(values: list[dict[str, float]]) -> dict[str, float]:
    metric_keys = ("hit", "reciprocal_rank", "recall", "all_evidence")
    return {key: round(statistics.mean(row[key] for row in values), 6) for key in metric_keys}


def _require_exact_profile(service: LightStack) -> None:
    # The matrix compares these exact-native retrieval profiles only. An
    # opted-in ANN derivative may alter candidate sets even at one unchanged
    # corpus revision and must not be silently benchmarked as dense/serial.
    if service.cfg.index.ann_enabled is not False:
        raise MatrixError("experiment requires exact retrieval; disable index.ann_enabled")


def run_experiment_matrix(
    service: LightStack,
    cases: list[dict[str, Any]],
    *,
    variants: Sequence[str] = PROFILES,
    baseline: str = "hybrid_serial",
    top_k: int = 8,
) -> dict[str, Any]:
    """Compare current native retrieval profiles at one unchanged ready revision.

    This never calls an answering LLM, reads original source files, enables a
    remote model, or returns case text/identities. Incomplete/degraded runs fail
    as a matrix; do not silently cherry-pick successful case/profile pairs.
    Callers must stop all index writers before running.
    """
    cases = validate_cases(cases)
    if (
        not isinstance(variants, (tuple, list)) or not 2 <= len(variants) <= len(PROFILES)
        or any(not isinstance(v, str) or v not in PROFILES for v in variants)
        or len(set(variants)) != len(variants) or baseline not in variants
        or type(top_k) is not int or not 1 <= top_k <= MAX_K
    ):
        raise MatrixError("invalid declared experiment profiles, baseline or cutoff")
    if not service.cfg.runtime.offline or service.cfg.mode.lower() != "local":
        raise MatrixError("experiment requires explicit offline local runtime")
    _require_exact_profile(service)
    ready = _publication(service.root)
    doctor = inspect_index(service.root)
    if doctor["status"] != "healthy" or not doctor["counts"]["expected_chunks"]:
        raise MatrixError("experiment requires a nonempty healthy committed corpus")
    lexical_profile = service.cfg.index.lexical_profile
    if lexical_profile not in {LEGACY_PROFILE, UNICODE_PROFILE, TABLE_PROFILE} or service.lexical.profile != lexical_profile:
        raise MatrixError("experiment lexical profile is not qualified")
    try:
        service.lexical.validate_profile()
    except LightStackError:
        raise MatrixError("experiment lexical profile does not match committed corpus") from None
    model_profile = (service.cfg.embedding.provider, service.cfg.embedding.model, service.cfg.embedding.roles)
    use_dense = any(variant not in {"lexical", "lexical_diverse"} for variant in variants)
    if use_dense:
        if service.cfg.embedding.provider != "sentence-transformers":
            raise MatrixError("dense experiment profiles require in-process offline embeddings")
        provider = service.embeddings
        if not isinstance(provider, SentenceTransformerEmbeddings) or not provider.offline:
            raise MatrixError("dense experiment embedding provider is not qualified local-only")
        try:
            assert_embedding_profile(service.root, service.cfg, provider)
        except LightStackError as exc:
            raise MatrixError("experiment embedding profile does not match committed corpus") from exc
    _check_expected(service, cases)
    _require_exact_profile(service)
    if _publication(service.root) != ready:
        raise MatrixError("corpus changed during experiment preparation")
    scores = {variant: [None] * len(cases) for variant in variants}
    latencies: dict[str, list[float]] = {variant: [] for variant in variants}
    # Rotate variant order among cases, rather than always warming the same
    # variant last. Timings are mixed warm/cold observations, not a speed claim.
    for index, case in enumerate(cases):
        start_at = index % len(variants)
        order = [*variants[start_at:], *variants[:start_at]]
        for variant in order:
            _require_exact_profile(service)
            degraded = False

            def on_degraded() -> None:
                nonlocal degraded
                degraded = True

            started = perf_counter()
            try:
                items = _retrieve(service, variant, case["question"], top_k, on_degraded)
                duration = perf_counter() - started
                if degraded:
                    raise MatrixError("experiment profile degraded; incomplete matrix refused")
                scores[variant][index] = _metrics(items, case["expected"], top_k)
            except MatrixError:
                raise
            except Exception as exc:
                raise MatrixError("experiment retrieval failed; incomplete matrix refused") from exc
            latencies[variant].append(duration * 1000)
            _require_exact_profile(service)
            if _publication(service.root) != ready:
                raise MatrixError("corpus changed during paired experiment")
            if (
                service.cfg.index.lexical_profile != lexical_profile
                or service.lexical.profile != lexical_profile
                or not service.cfg.runtime.offline
                or (use_dense and (service.cfg.embedding.provider, service.cfg.embedding.model, service.cfg.embedding.roles) != model_profile)
            ):
                raise MatrixError("retrieval profile changed during paired experiment")
    reports = {}
    baseline_scores = scores[baseline]
    for variant in variants:
        values = scores[variant]
        if any(value is None for value in values):
            raise MatrixError("incomplete experiment matrix refused")
        metrics = _aggregate(values)
        deltas = [
            {key: current[key] - previous[key] for key in current}
            for current, previous in zip(values, baseline_scores, strict=True)
        ]
        ms = sorted(latencies[variant])
        reports[variant] = {
            "completed_cases": len(values),
            "metrics": metrics,
            "paired_delta_vs_baseline": _aggregate(deltas),
            "latency_ms": {
                "p50": round(statistics.median(ms), 3),
                "p95_nearest_rank": round(ms[math.ceil(len(ms) * 0.95) - 1], 3),
            },
        }
    _require_exact_profile(service)
    return {
        "status": "complete",
        "cases": len(cases),
        "top_k": top_k,
        "baseline": baseline,
        "profiles": reports,
        "same_ready_revision_verified": True,
        "lexical_index_profile": lexical_profile,
        "dense_provider": "in-process local" if use_dense else "not used",
        "scope": "retrieval only; no answer generation, judge, reranker, or remote model calls",
        "latency_scope": "one mixed warm/cold observation per case/profile; not a speed guarantee",
        "metric_scope": "hit, first relevant reciprocal rank, all-labeled-evidence recall, and all-evidence hit",
    }
