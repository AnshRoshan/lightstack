"""Vector index over chunks — LanceDB (embedded, scales to millions)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import StoreError
from ..metadata_filters import MAX_METADATA_SCAN, FilterUnavailable, MetadataFilter, eligible_ids
from ..provenance import locator_from_meta
from ..utils import get_logger
from .ann_profile import (
    MIN_ANN_ROWS,
    AnnUnavailable,
    build_owned_ann,
    decide_ann,
    prepare_vector_query,
    resolve_ann_corpus,
)

log = get_logger("lightstack.vector")

_SCHEMA_META = "meta.json"


def _literal(value: str) -> str:
    """Quote one SQL string literal for the local Lance predicate API."""
    return "'" + value.replace("'", "''") + "'"


def _valid_ann_rows(rows: object, expected: int) -> bool:
    if not isinstance(rows, list) or len(rows) != expected:
        return False
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            return False
        identity, distance = row.get("id"), row.get("_distance")
        if (
            not isinstance(identity, str) or not identity or identity in seen
            or any(not isinstance(row.get(field), str) for field in ("doc_id", "source", "title", "text"))
            or isinstance(distance, bool) or not isinstance(distance, (int, float))
            or not math.isfinite(distance) or distance < 0
        ):
            return False
        seen.add(identity)
    return True


class VectorStore:
    def __init__(
        self, root: Path, *, ann_enabled: bool | Callable[[], bool] = False,
        ann_embedding_identity: Callable[[], tuple[str | None, int | None]] | None = None,
    ):
        self.dir = Path(root) / "vector"
        self._table = None
        self._ann_enabled = ann_enabled
        self._ann_embedding_identity = ann_embedding_identity

    def _ann_is_enabled(self) -> bool:
        value = self._ann_enabled() if callable(self._ann_enabled) else self._ann_enabled
        return value is True

    # -- meta ----------------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.dir / _SCHEMA_META

    def get_meta(self) -> dict[str, Any]:
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        return {}

    def set_meta(self, **kwargs: Any) -> None:
        meta = self.get_meta()
        meta.update(kwargs)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # -- table ---------------------------------------------------------------
    def _open_existing(self):
        if self._table is not None:
            return self._table
        if not (self.dir / "chunks.lance").exists():
            return None
        import lancedb

        try:
            self._table = lancedb.connect(str(self.dir)).open_table("chunks")
        except Exception as exc:
            raise StoreError("cannot open the existing vector index") from exc
        return self._table

    def _ensure_table(self, dim: int):
        stored = self.get_meta()
        if stored.get("dim") not in (None, dim):
            raise StoreError(
                f"vector dim mismatch: store has {stored['dim']}, provider gives {dim}. "
                "Run `lightstack reset` or switch back to the original embedding model."
            )
        table = self._open_existing()
        if table is not None:
            return table
        import lancedb
        import pyarrow as pa

        self.dir.mkdir(parents=True, exist_ok=True)
        db = lancedb.connect(str(self.dir))
        schema = pa.schema(
            [
                pa.field("id", pa.string()),
                pa.field("doc_id", pa.string()),
                pa.field("ordinal", pa.int32()),
                pa.field("title", pa.string()),
                pa.field("source", pa.string()),
                pa.field("text", pa.string()),
                pa.field("context", pa.string()),
                pa.field("meta", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), dim)),
            ]
        )
        self._table = db.create_table("chunks", schema=schema, mode="create", exist_ok=True)
        self.set_meta(dim=dim)
        return self._table

    # -- ops -----------------------------------------------------------------
    def validate_batch(self, row_count: int, vectors: np.ndarray) -> np.ndarray:
        """Check a replacement batch without creating or changing the index."""
        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise StoreError("vector batch must be a numeric matrix") from exc
        if (
            matrix.ndim != 2
            or matrix.shape[0] != row_count
            or matrix.shape[1] == 0
            or not np.isfinite(matrix).all()
        ):
            raise StoreError("vector batch must be finite and match the input rows")
        expected = self.get_meta().get("dim")
        table = self._open_existing()
        if table is not None:
            try:
                actual = table.schema.field("vector").type.list_size
            except (AttributeError, KeyError) as exc:
                raise StoreError("existing vector table has no fixed vector dimension") from exc
            if expected not in (None, actual):
                raise StoreError("vector metadata does not match the existing table")
            expected = actual
        if expected not in (None, matrix.shape[1]):
            raise StoreError(
                f"vector dim mismatch: store has {expected}, provider gives {matrix.shape[1]}. "
                "Run `lightstack reset` or switch back to the original embedding model."
            )
        return matrix

    def add(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
        if not rows:
            return
        vectors = self.validate_batch(len(rows), vectors)
        table = self._ensure_table(int(vectors.shape[1]))
        payload = []
        for row, vec in zip(rows, vectors, strict=True):
            payload.append({**row, "vector": np.asarray(vec, dtype=np.float32)})
        table.add(payload)

    def delete_doc(self, doc_id: str) -> None:
        table = self._open_existing()
        if table is not None:
            try:
                table.delete(f"doc_id = {_literal(doc_id)}")
            except Exception as exc:
                raise StoreError("failed to delete document vectors") from exc

    def search(
        self, vector: np.ndarray, top_k: int = 10, *, metadata_filter: MetadataFilter | None = None,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        row_count = self.count()
        if row_count == 0:
            return []
        vec = np.asarray(vector, dtype=np.float32)
        if vec.ndim != 1 or not vec.size or not np.isfinite(vec).all():
            raise StoreError("query vector must be a finite nonempty one-dimensional array")
        profile, dimension = None, None
        ann_enabled = self._ann_is_enabled()
        if ann_enabled and metadata_filter is None and row_count < MIN_ANN_ROWS:
            log.info("ANN query uses exact fallback: corpus_below_ann_floor")
            ann_enabled = False
        if ann_enabled and metadata_filter is None:
            try:
                scope = resolve_ann_corpus(self.dir.parent, self._table)
                if self._ann_embedding_identity is not None:
                    profile, dimension = self._ann_embedding_identity()
                if (
                    profile != scope.embedding_profile or type(dimension) is not int
                    or dimension != scope.dimension or dimension != vec.size
                ):
                    profile, dimension = None, None
            except AnnUnavailable:
                # An unverified profile is never promoted to approximate search.
                log.info("ANN query uses exact fallback: corpus_scope_unverified")
                ann_enabled = False
            except Exception:
                log.info("ANN query uses exact fallback: embedding_identity_unverified")
                ann_enabled = False
        query, decision = prepare_vector_query(
            self._table, vec, self.dir.parent,
            ann_enabled=ann_enabled, filtered=metadata_filter is not None,
            embedding_profile=profile, expected_dimension=dimension,
        )
        if ann_enabled and metadata_filter is None and not decision.use_ann:
            log.info("ANN query uses exact fallback: %s", decision.reason)
        if metadata_filter is not None:
            predicates, ids = self._metadata_constraints(metadata_filter)
            if ids is not None and not ids:
                return []
            query = query.where(" AND ".join(predicates), prefilter=True)
        try:
            results = query.limit(top_k).to_list()
            if decision.use_ann and not _valid_ann_rows(results, min(row_count, top_k)):
                raise AnnUnavailable("Approximate query returned incomplete or invalid native rows.")
        except Exception:
            if not decision.use_ann:
                raise
            # A verified derivative can still fail to execute or return too
            # few rows. Retry once exhaustively with the identical embedding.
            log.info("ANN query uses exact fallback: native_query_failed_or_incomplete")
            exact, _ = prepare_vector_query(self._table, vec, self.dir.parent)
            results = exact.limit(top_k).to_list()
        out = []
        for r in results:
            dist = float(r.pop("_distance"))
            r["score"] = max(0.0, 1.0 - dist / 2.0)
            r["locator"] = locator_from_meta(r.get("meta"))
            if metadata_filter is not None and not metadata_filter.matches(r):
                raise FilterUnavailable("The vector index could not honor the metadata filter.")
            out.append(r)
        return out

    def ann_status(self) -> dict[str, Any]:
        """Inspect derivative readiness, not actual-provider or recall qualification."""
        table = self._open_existing()
        enabled = self._ann_is_enabled()
        reason, ready, probes = "no_vector_corpus", False, None
        if table is not None:
            try:
                scope = resolve_ann_corpus(self.dir.parent, table)
                if scope.row_count < MIN_ANN_ROWS:
                    reason = "corpus_below_ann_floor"
                else:
                    decision = decide_ann(
                        table, self.dir.parent, enabled=True, embedding_profile=scope.embedding_profile,
                        expected_dimension=scope.dimension,
                    )
                    reason, ready, probes = decision.reason, decision.use_ann, decision.nprobes
            except AnnUnavailable:
                reason = "corpus_scope_unverified"
        return {
            "enabled": enabled,
            "derivative_ready": ready,
            "reason": reason if enabled else "disabled",
            "derivative_reason": reason,
            "nprobes": probes,
            "provider_identity": "checked_at_query",
            "scope": "unfiltered_dense_only",
        }

    def build_ann(self, *, partitions: int = 8, nprobes: int = 4) -> dict[str, Any]:
        """Explicit native derivative creation from already indexed vectors only."""
        table = self._open_existing()
        if table is None:
            raise AnnUnavailable("ANN build requires an existing vector corpus.")
        scope = resolve_ann_corpus(self.dir.parent, table)
        build_owned_ann(
            table, self.dir.parent, embedding_profile=scope.embedding_profile,
            expected_dimension=scope.dimension, partitions=partitions, nprobes=nprobes,
        )
        return self.ann_status()

    def _metadata_constraints(self, metadata_filter: MetadataFilter):
        predicates = []
        if metadata_filter.doc_ids:
            predicates.append("doc_id IN (" + ", ".join(_literal(value) for value in metadata_filter.doc_ids) + ")")
        ids = None
        if metadata_filter.requires_scan:
            scope = " AND ".join(predicates)
            count = self._table.count_rows(filter=scope) if scope else self._table.count_rows()
            if count > MAX_METADATA_SCAN:
                raise FilterUnavailable("Metadata filter exceeds the scan bound; select fewer documents.")
            scan = self._table.search().select(["id", "doc_id", "meta"]).limit(MAX_METADATA_SCAN + 1)
            if scope:
                scan = scan.where(scope, prefilter=True)
            scanned = 0

            def rows():
                nonlocal scanned
                for batch in scan.to_batches(batch_size=64):
                    for row in batch.to_pylist():
                        scanned += 1
                        yield row

            ids = eligible_ids(rows(), metadata_filter)
            if scanned != count:
                raise FilterUnavailable("The vector metadata scan did not complete.")
            if ids:
                predicates.append("id IN (" + ", ".join(_literal(value) for value in ids) + ")")
        return predicates, ids

    def metadata_scope(self, metadata_filter: MetadataFilter) -> tuple:
        table = self._open_existing()
        if table is None:
            return () if metadata_filter.requires_scan else tuple((doc, 0) for doc in metadata_filter.doc_ids)
        if metadata_filter.requires_scan:
            _, ids = self._metadata_constraints(metadata_filter)
            return tuple(ids)
        return tuple((doc, table.count_rows(filter=f"doc_id = {_literal(doc)}")) for doc in metadata_filter.doc_ids)

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        if self.count() == 0 or not ids:
            return []
        found: dict[str, dict[str, Any]] = {}
        chunk_size = 200
        for i in range(0, len(ids), chunk_size):
            batch = ids[i : i + chunk_size]
            quoted = ", ".join(_literal(value) for value in batch)
            try:
                rows = self._table.search().where(f"id IN ({quoted})", prefilter=True).limit(len(batch)).to_list()
            except Exception as e:
                log.debug("get_by_ids batch failed: %s", e)
                continue
            for r in rows:
                r.pop("_distance", None)
                r.pop("vector", None)
                r["locator"] = locator_from_meta(r.get("meta"))
                found[r["id"]] = r
        return [found[i] for i in ids if i in found]

    def _context_rows(self, predicate: str, limit: int) -> list[dict[str, Any]]:
        table = self._open_existing()
        if table is None:
            return []
        rows = table.search().where(predicate, prefilter=True).limit(limit).to_list()
        for row in rows:
            row.pop("_distance", None)
            row.pop("vector", None)
            row["locator"] = locator_from_meta(row.get("meta"))
        return rows

    def context_anchors(self, ids: list[str]) -> list[dict[str, Any]]:
        """Read exact anchor rows, retaining duplicate IDs so callers can reject conflicts."""
        if not 1 <= len(ids) <= 4 or any(not isinstance(cid, str) or not cid for cid in ids):
            return []
        quoted = ", ".join(_literal(cid) for cid in ids)
        return self._context_rows(f"id IN ({quoted})", len(ids) + 1)

    def context_neighbors(self, doc_id: str, source: str, ordinals: list[int]) -> list[dict[str, Any]]:
        """Bounded exact ordinal lookup under a literal document and source."""
        if (
            not isinstance(doc_id, str) or not doc_id or not isinstance(source, str) or not source
            or not 1 <= len(ordinals) <= 2
            or any(type(n) is not int or not 0 <= n < 2_147_483_647 for n in ordinals)
        ):
            return []
        values = ", ".join(str(n) for n in ordinals)
        return self._context_rows(
            f"doc_id = {_literal(doc_id)} AND source = {_literal(source)} AND ordinal IN ({values})",
            len(ordinals) + 1,
        )

    def count(self) -> int:
        table = self._open_existing()
        if table is None:
            return 0
        try:
            return int(table.count_rows())
        except Exception as exc:
            raise StoreError("failed to count vector index rows") from exc

    def clear(self) -> None:
        self._table = None
        import shutil

        if self.dir.is_symlink():
            raise StoreError("vector reset refused an unexpected symbolic link")
        if self.dir.exists():
            try:
                shutil.rmtree(self.dir)
            except OSError as exc:
                raise StoreError("vector reset could not remove all native artifacts") from exc
        if self.dir.exists() or self.dir.is_symlink():
            raise StoreError("vector reset did not remove the native directory")
