"""Read-only admission preview for one exact indexed document.

A preview does not authorize deletion, grant a capability, or persist an
intent. Native stores are inspected only through bounded identity reads.
Original source files, history contents, graph contents and job contents are
never opened. Actual removal requires a separately reviewed durable protocol.
"""

from __future__ import annotations

import re
import stat
from collections import Counter
from pathlib import Path
from typing import Any

from .document_collections import COLLECTIONS_FILE, CollectionUnavailable, DocumentCollections
from .errors import LightStackError
from .index_doctor import _lexical, _vector
from .index_physical_coverage import inspect_physical_coverage
from .local_sqlite_snapshot import LocalSnapshotUnavailable, _no_sidecars
from .publication_guard import (
    _MAX_MANIFEST_BYTES,
    CorpusRecoveryRequired,
    _bounded_read,
    _check_manifest,
    _signature,
)
from .writer_journal import load_writer_manifest

_DOC_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_READY = re.compile(rb"ready:[0-9a-f]{32}")
_METHOD = "indexed-document-removal-preview-v1"
_GRAPH_ARTIFACTS = ("graph.db", "graph.db-wal", "graph.db-shm", "graph.db-journal", "graph-invalidated")
_MEMORY_ARTIFACTS = ("memory.db", "memory.db-wal", "memory.db-shm", "memory.db-journal")
_JOB_ARTIFACTS = (
    "ingestion-jobs-v1.sqlite3", "ingestion-jobs-v1.sqlite3-journal",
    "ingestion-jobs-v1.sqlite3-wal", "ingestion-jobs-v1.sqlite3-shm",
)
_REQUIRED_NEXT = (
    "review_exact_removal_intent_and_recovery_protocol",
    "hold_exclusive_writer_gate_and_repeat_preview_at_exact_revision",
    "mark_publication_dirty_before_any_native_mutation",
    "verify_complete_native_and_manifest_postcondition_before_new_ready_revision",
    "invalidate_answer_evidence_and_citation_snapshot_scopes",
    "withhold_stale_collection_and_revision_pin_queries",
)


class RemovalPreviewUnavailable(LightStackError):
    code = "indexed_removal_preview_unavailable"


def _present(root: Path, names: tuple[str, ...]) -> bool:
    """Observe fixed local artifact existence, never read/follow its contents."""
    for name in names:
        try:
            (root / name).lstat()
            return True
        except FileNotFoundError:
            continue
    return False


def preview_indexed_removal(
    root: Path, document_id: str, *, expected_revision: str | None = None,
    graph_enabled: bool = True, graph_backend: str = "sqlite", writers_stopped: bool = False,
) -> dict[str, Any]:
    """Inspect one exact committed document and the bounded native identity sets.

    Caller must hold the in-process service read/write gate (and ensure no
    independent writers), or explicitly stop every writer before calling.
    A preview's revision must be rechecked under a future writer gate and is
    not a removal token. No native or manifest modification is performed.
    """
    if not isinstance(document_id, str) or _DOC_ID.fullmatch(document_id) is None:
        raise RemovalPreviewUnavailable("Select one exact indexed document identifier.")
    if expected_revision is not None and (
        not isinstance(expected_revision, str)
        or not expected_revision.isascii()
        or _READY.fullmatch(expected_revision.encode("ascii")) is None
    ):
        raise RemovalPreviewUnavailable("Select an exact ready corpus revision.")
    if (
        writers_stopped is not True or type(graph_enabled) is not bool
        or not isinstance(graph_backend, str) or graph_backend not in {"sqlite", "neo4j"}
    ):
        raise RemovalPreviewUnavailable("Indexed removal preview requires a stable local inspection scope.")

    root = Path(root)
    blockers: list[str] = []
    revision: str | None = None
    native_verified = False
    collection_impact: dict[str, int] | None = None
    counts: dict[str, int | None] = {
        "declared_chunks": None,
        "lexical_chunks": None,
        "lexical_pages": None,
        "vector_chunks": None,
        "remaining_documents": None,
        "remaining_declared_chunks": None,
    }

    def block(reason: str) -> None:
        if reason not in blockers:
            blockers.append(reason)

    def result() -> dict[str, Any]:
        return {
            "method": _METHOD,
            "document_id": document_id,
            "ready_revision": revision,
            "state": "blocked" if blockers else "eligible_for_review",
            "native_membership_verified": native_verified,
            "counts": dict(counts),
            "collection_impact": collection_impact,
            "blockers": list(blockers),
            "required_before_actual_removal": list(_REQUIRED_NEXT),
            "removal_performed": False,
            "scope": "current local indexed membership preview only, not deletion or privacy erasure",
            "not_checked_or_removed": [
                "original source files",
                "graph or conversation contents",
                "historical traces, packets, backups or exported source evidence",
                "semantic completeness and vector values",
            ],
        }

    try:
        try:
            root_info = root.lstat()
        except OSError:
            block("local_index_root_unavailable")
            return result()
        if not stat.S_ISDIR(root_info.st_mode):
            block("local_index_root_unavailable")
            return result()
        marker = _bounded_read(root / "cache-revision", 64)
        if marker is None:
            block("ready_revision_required")
            return result()
        if _READY.fullmatch(marker) is None:
            block("publication_pending_or_invalid")
            return result()
        revision = marker.decode("ascii")
        if expected_revision is not None and revision != expected_revision:
            block("expected_revision_changed")
            return result()
        manifest_raw = _bounded_read(root / "manifest.jsonl", _MAX_MANIFEST_BYTES)
        if manifest_raw is None:
            block("committed_manifest_missing")
            return result()
        _check_manifest(manifest_raw)
        manifest = load_writer_manifest(root)
    except (CorpusRecoveryRequired, OSError, ValueError, TypeError, UnicodeError, RecursionError):
        revision = None
        block("manifest_pending_or_unverified")
        return result()

    declared = {row["doc_id"]: row["chunks"] for row in manifest.values()}
    if document_id not in declared:
        block("selected_document_missing")
        return result()
    selected = declared[document_id]
    remaining = sum(declared.values()) - selected
    counts.update(
        declared_chunks=selected,
        remaining_documents=len(declared) - 1,
        remaining_declared_chunks=remaining,
    )
    if selected == 0:
        block("selected_document_has_no_indexed_chunks")
    if len(declared) == 1 or remaining == 0:
        block("last_document_or_last_indexed_evidence_requires_empty_index_protocol")

    if graph_enabled or graph_backend != "sqlite":
        block("configured_graph_support_requires_removal_protocol")
    if any(
        row.get(flag) is True
        for row in manifest.values()
        for flag in ("graph_indexed", "graph_pending", "graph_stale")
    ):
        block("graph_derivatives_or_pending_state_require_review")

    def observe_derivative_artifacts() -> None:
        try:
            if _present(root, _GRAPH_ARTIFACTS):
                block("graph_derivatives_or_pending_state_require_review")
            # Current retained Q&A is not scoped to a corpus revision or
            # exact source ID; do not authorize unsliced conversational data.
            if _present(root, _MEMORY_ARTIFACTS) or _present(root, ("recall",)):
                block("unscoped_conversation_or_recall_state_requires_review")
            # A queued ingest could reintroduce an ID. Ledger content is
            # intentionally not opened by this preview.
            if _present(root, _JOB_ARTIFACTS):
                block("ingestion_job_state_requires_review")
        except OSError:
            block("derived_state_unverified")

    observe_derivative_artifacts()
    # Definitions have independent versions: a collection edit does not rotate
    # the corpus revision. Observe the fixed store before and after the scan.
    collection_path = root / COLLECTIONS_FILE
    collection_checks = (CollectionUnavailable, LocalSnapshotUnavailable, CorpusRecoveryRequired, OSError, RecursionError)
    try:
        _no_sidecars(collection_path)
        collection_before = _signature(collection_path)
        if collection_before is None:
            definitions = []
        else:
            # Existing bounded, query-only in-memory reader validates all rows.
            # Do not expose collection names, IDs or unselected member IDs.
            definitions = DocumentCollections(root).list()["collections"]
        affected = [row for row in definitions if document_id in row["doc_ids"]]
        stale = sum(row["status"] == "stale" for row in affected)
        collection_impact = {
            "referencing_definitions": len(affected),
            "already_stale": stale,
            "would_become_stale": len(affected) - stale,
        }
    except collection_checks:
        block("collection_membership_unverified")

    try:
        lex_count, lexical, lexical_pages = _lexical(root)
        vec_count, vector, dimensions_ok = _vector(root)
        if lexical is None or vector is None or lexical_pages is None:
            block("native_membership_exceeds_inspection_bound")
        elif type(lex_count) is not int or type(vec_count) is not int or (
            len(lexical) != lex_count or len(vector) != vec_count
        ):
            block("native_membership_unverified")
        else:
            lex_chunks = Counter((identity, doc_id) for identity, doc_id, kind in lexical if kind == "chunk")
            lex_pages = Counter(doc_id for _identity, doc_id, kind in lexical if kind == "page")
            vec_chunks = Counter(vector)
            counts.update(
                lexical_chunks=sum(n for (_cid, doc_id), n in lex_chunks.items() if doc_id == document_id),
                lexical_pages=lex_pages[document_id],
                vector_chunks=sum(n for (_cid, doc_id), n in vec_chunks.items() if doc_id == document_id),
            )
            expected_counts = Counter({doc_id: chunks for doc_id, chunks in declared.items() if chunks})
            lexical_counts = Counter()
            for (_cid, doc_id), count in lex_chunks.items():
                lexical_counts[doc_id] += count
            vector_counts = Counter()
            for (_cid, doc_id), count in vec_chunks.items():
                vector_counts[doc_id] += count
            native_verified = (
                dimensions_ok is True
                and all(kind in {"chunk", "page"} for _identifier, _doc, kind in lexical)
                and len({identifier for identifier, _doc, _kind in lexical}) == len(lexical)
                and len({identifier for identifier, _doc in vector}) == len(vector)
                and lexical_counts == vector_counts == expected_counts
                and lex_chunks == vec_chunks
                and set(lex_pages) == set(expected_counts)
            )
            if not native_verified:
                block("native_manifest_or_chunk_identity_mismatch")
            physical = inspect_physical_coverage(manifest.values(), lexical_pages)
            coverage = physical.get("counts") or {}
            if physical["status"] == "mismatch":
                block("known_physical_membership_mismatch")
            if coverage.get("invalid_coverage_sources") or coverage.get("unknown_locator_sources"):
                block("qualified_physical_membership_unverified")
    except Exception:
        # Native parser/internal errors may contain raw paths. Do not expose them.
        native_verified = False
        block("native_membership_unverified")

    # Other in-process readers can retain conversations or enqueue jobs
    # without changing the corpus marker. Check fixed artifacts again; either
    # observation can conservatively block the advisory preview.
    observe_derivative_artifacts()
    if collection_impact is not None:
        try:
            _no_sidecars(collection_path)
            if _signature(collection_path) != collection_before:
                raise CollectionUnavailable("Collection definitions changed during preview.")
        except collection_checks:
            collection_impact = None
            block("collection_membership_unverified")
    try:
        if (
            _bounded_read(root / "cache-revision", 64) != marker
            or _bounded_read(root / "manifest.jsonl", _MAX_MANIFEST_BYTES) != manifest_raw
        ):
            revision = None
            native_verified = False
            block("publication_changed_during_preview")
    except (CorpusRecoveryRequired, OSError, ValueError, TypeError):
        revision = None
        native_verified = False
        block("publication_changed_during_preview")
    if revision is None:
        collection_impact = None
    elif collection_impact is not None and collection_impact["referencing_definitions"]:
        block("collection_definitions_reference_selected_document")
    return result()
