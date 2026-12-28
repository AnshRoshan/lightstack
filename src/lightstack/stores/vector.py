"""Vector index over chunks — LanceDB (embedded, scales to millions)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import StoreError
from ..provenance import locator_from_meta
from ..utils import get_logger

log = get_logger("lightstack.vector")

_SCHEMA_META = "meta.json"


def _literal(value: str) -> str:
    """Quote one SQL string literal for the local Lance predicate API."""
    return "'" + value.replace("'", "''") + "'"


class VectorStore:
    def __init__(self, root: Path):
        self.dir = Path(root) / "vector"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._table = None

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

    def search(self, vector: np.ndarray, top_k: int = 10) -> list[dict[str, Any]]:
        if top_k <= 0 or self.count() == 0:
            return []
        vec = np.asarray(vector, dtype=np.float32)
        if vec.ndim != 1 or not vec.size or not np.isfinite(vec).all():
            raise StoreError("query vector must be a finite nonempty one-dimensional array")
        results = self._table.search(vec).limit(top_k).to_list()
        out = []
        for r in results:
            dist = float(r.pop("_distance"))
            r["score"] = max(0.0, 1.0 - dist / 2.0)
            r["locator"] = locator_from_meta(r.get("meta"))
            out.append(r)
        return out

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

        shutil.rmtree(self.dir, ignore_errors=True)
