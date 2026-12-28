"""Explicit local as-of query over operator-declared, already indexed versions.

Uses the service's existing exact direct metadata-filtered core under one
read gate. No source opens, traces, cache/session/agent fallback or retention.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from .publication_guard import CorpusRecoveryRequired, _check_manifest
from .runtime_policy import validate_offline
from .source_reconciliation import (
    ReconcileError,
    _open_root,
    _pairs,
    _platform_check,
    _prior_rows,
    _read_regular_at,
    _same,
)
from .version_family import (
    AsOfUnavailable,
    VersionFamily,
    _date,
    resolve_family_as_of,
    version_family_from_metadata,
)

if TYPE_CHECKING:
    from .service import LightStack

_MAX_DECLARATION_BYTES = 64 * 1024
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_QUESTION_BYTES = 16 * 1024


def _reject_constant(_value):
    raise ValueError("invalid nonfinite version-family declaration")


def read_version_family_file(file: str | Path) -> VersionFamily:
    """Read one explicitly chosen bounded local operator metadata file."""
    path = Path(file)
    if ".." in path.parts or not path.name:
        raise AsOfUnavailable("select an explicit local version-family JSON file")
    absolute = Path(os.path.abspath(path))
    if absolute.anchor != "/" or len(str(absolute)) > 4096:
        raise AsOfUnavailable("select a bounded local version-family path")
    try:
        _platform_check()
        parent = _open_root(absolute.parent)
        try:
            before = os.fstat(parent)
            raw = _read_regular_at(parent, absolute.name, _MAX_DECLARATION_BYTES)
            check = _open_root(absolute.parent)
            try:
                after = os.fstat(check)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise AsOfUnavailable("version-family path changed while reading")
            finally:
                os.close(check)
        finally:
            os.close(parent)
        value = json.loads(
            raw.decode("utf-8", errors="strict"), object_pairs_hook=_pairs, parse_constant=_reject_constant,
        )
        return version_family_from_metadata(value)
    except (OSError, ReconcileError, ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise AsOfUnavailable("version-family metadata file is unavailable or invalid") from exc


def _committed_manifest(root: Path) -> tuple[str, bytes]:
    _platform_check()
    if not root.is_absolute() or root == root.parent or ".." in root.parts:
        raise AsOfUnavailable("as-of retrieval needs a canonical local index root")
    directory = _open_root(root)
    try:
        identity = os.fstat(directory)
        marker = _read_regular_at(directory, "cache-revision", 64).decode("ascii")
        raw = _read_regular_at(directory, "manifest.jsonl", _MAX_MANIFEST_BYTES)
        _check_manifest(raw)
        _prior_rows(raw, marker)
        check = _open_root(root)
        try:
            if (
                not _same(identity, os.fstat(check))
                or _read_regular_at(check, "cache-revision", 64).decode("ascii") != marker
                or _read_regular_at(check, "manifest.jsonl", _MAX_MANIFEST_BYTES) != raw
            ):
                raise AsOfUnavailable("committed version-family index snapshot changed")
        finally:
            os.close(check)
        return marker, raw
    finally:
        os.close(directory)


def query_as_of(
    service: LightStack, family: VersionFamily, requested_date: str, question: str, *,
    mode: str = "lexical", top_k: int = 8,
) -> dict:
    """Query exactly one explicit effective-date version, without persisting history.

    The service must have been configured for its existing offline runtime
    policy. The internal direct core is intentional: public stream_query
    optionally persists raw traces and answer snapshots.
    """
    if _date(requested_date) is None:
        raise AsOfUnavailable("select an explicit ISO calendar date (YYYY-MM-DD)")
    if mode not in {"lexical", "vector", "hybrid"}:
        raise AsOfUnavailable("as-of queries require explicit lexical, vector or hybrid mode")
    if type(top_k) is not int or not 1 <= top_k <= 50:
        raise AsOfUnavailable("as-of retrieval count must be between 1 and 50")
    if not isinstance(question, str) or not question.strip():
        raise AsOfUnavailable("provide an explicit question for the selected date")
    try:
        if len(question.encode("utf-8", errors="strict")) > _MAX_QUESTION_BYTES:
            raise AsOfUnavailable("as-of question exceeds the input bound")
    except UnicodeError as exc:
        raise AsOfUnavailable("invalid as-of question") from exc
    try:
        if not service.cfg.runtime.offline:
            raise AsOfUnavailable("as-of queries require explicit offline runtime policy")
        validate_offline(service.cfg)
        # No separate selection/read race. Hold the same reader permission
        # from committed selection through complete buffered direct outcome.
        with service._operation():
            service._publication_guard.require()
            revision, manifest = _committed_manifest(service.root)
            selection = resolve_family_as_of(
                family, requested_date, manifest,
                revision_before=revision, revision_after=revision,
            )
            # Match exact citation source, not just filename or document title.
            selected = next(
                row for row in _prior_rows(manifest, revision)
                if row["doc_id"] == selection.version.document_id
            )
            scope = selection.metadata_filter()
            expected = ((selection.version.document_id, selected["chunks"]),)
            if service.lexical.metadata_scope(scope) != expected or service.vector.metadata_scope(scope) != expected:
                raise AsOfUnavailable("selected version native indexes do not match the committed scope")
            if _committed_manifest(service.root) != (revision, manifest):
                raise AsOfUnavailable("as-of selected corpus changed before retrieval")
            done = None
            events = service._stream_core(
                question, mode, top_k, False, None,
                metadata_filter=scope, expected_filter_revision=revision,
            )
            try:
                for event in events:
                    if (
                        not isinstance(event, dict) or event.get("type") == "error"
                        or event.get("error") or event.get("retrieval_degraded") or event.get("degraded")
                    ):
                        raise AsOfUnavailable("exact as-of retrieval did not complete")
                    if event.get("type") == "start" and event.get("mode") != mode:
                        raise AsOfUnavailable("exact as-of retrieval route was not honored")
                    if event.get("type") == "done":
                        if done is not None:
                            raise AsOfUnavailable("exact as-of retrieval returned multiple outcomes")
                        done = event
            finally:
                close = getattr(events, "close", None)
                if callable(close):
                    close()
            service._publication_guard.require()
            if _committed_manifest(service.root) != (revision, manifest):
                raise AsOfUnavailable("as-of selected corpus changed during retrieval")
            if (
                not isinstance(done, dict) or not isinstance(done.get("answer"), str)
                or not isinstance(done.get("citations"), list)
                or any(
                    not isinstance(citation, dict) or citation.get("source") != selected["path"]
                    or (isinstance(selected.get("title"), str) and citation.get("title") != selected["title"])
                    for citation in done["citations"]
                )
            ):
                raise AsOfUnavailable("exact as-of evidence could not be verified")
            abstained = done.get("abstained") is True
            if not abstained and (not done["answer"].strip() or not done["citations"]):
                raise AsOfUnavailable("exact as-of answer had no selected-version citation")
            return {
                "scope": "operator-declared-receipt-bound-direct-as-of",
                "selection": selection.metadata(),
                "mode": mode,
                "answer": done["answer"],
                "citations": [] if abstained else done["citations"],
                "abstained": abstained,
            }
    except AsOfUnavailable:
        raise
    except (CorpusRecoveryRequired, ReconcileError, OSError, ValueError, TypeError, UnicodeError) as exc:
        raise AsOfUnavailable("exact as-of query unavailable") from exc
    except Exception:
        # Provider/config or reader failure: never expose a rejected draft or
        # fall back to a broader corpus or another version.
        raise AsOfUnavailable("exact as-of query unavailable") from None
