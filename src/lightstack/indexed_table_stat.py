"""Explicit deterministic arithmetic over an exact current indexed table source."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .as_of_query import _committed_manifest
from .metadata_filters import MAX_ELIGIBLE_CHUNKS, LocatorFilter, MetadataFilter
from .source_reconciliation import (
    ReconcileError,
    SourceByteReceipt,
    _open_root,
    _prior_rows,
    _read_regular_at,
    receipt_from_metadata,
)
from .tables import MAX_TABLE_BYTES, TableError, table_stat_bytes
from .utils import sha1

if TYPE_CHECKING:
    from .service import LightStack

_DOC_ID = re.compile(r"d[0-9a-f]{20}\Z")
_READY = re.compile(r"ready:[0-9a-f]{32}\Z")


def _capture(path: Path, receipt: SourceByteReceipt) -> bytes:
    if receipt.size > MAX_TABLE_BYTES:
        raise TableError("committed table source exceeds the arithmetic snapshot bound")
    try:
        parent = _open_root(path.parent)
        try:
            before = os.fstat(parent)
            data = _read_regular_at(parent, path.name, MAX_TABLE_BYTES)
            check = _open_root(path.parent)
            try:
                after = os.fstat(check)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise TableError("indexed table source path changed during capture")
            finally:
                os.close(check)
        finally:
            os.close(parent)
    except (OSError, ReconcileError) as exc:
        raise TableError("indexed table source is unavailable or unsafe") from exc
    if SourceByteReceipt(len(data), hashlib.sha256(data).hexdigest()) != receipt:
        raise TableError("current table bytes do not match the committed source receipt")
    return data


def _native_membership(service: LightStack, doc_id: str, kind: str, count: int) -> tuple[str, ...]:
    if type(count) is not int or not 1 <= count <= MAX_ELIGIBLE_CHUNKS:
        raise TableError("indexed table chunk membership exceeds the supported bound or is empty")
    exact_doc = MetadataFilter(doc_ids=[doc_id])
    expected = ((doc_id, count),)
    if service.lexical.metadata_scope(exact_doc) != expected or service.vector.metadata_scope(exact_doc) != expected:
        raise TableError("indexed table native chunk count does not match the committed membership")
    # Locator filters materialize bounded unique chunk identities, not only
    # counts. Requiring every chunk to have the table's observed locator kind
    # prevents legacy unqualified documents from being promoted to this path.
    located = MetadataFilter(doc_ids=[doc_id], locator=LocatorFilter(kind=kind))
    lex_ids = service.lexical.metadata_scope(located)
    vec_ids = service.vector.metadata_scope(located)
    if len(lex_ids) != count or lex_ids != vec_ids or len(set(lex_ids)) != count:
        raise TableError("indexed table native located chunk identities do not match")
    return lex_ids


def indexed_table_stat(
    service: LightStack, document_id: str, *, expected_revision: str, column: str,
    operation: str, sheet: str | None = None, cell_range: str | None = None,
) -> dict:
    """Compute against one exact local receipt-bound source at a ready revision.

    The same immutable bytes used to verify the receipt are the sole arithmetic
    input. The index is an admission/identity guard, not the numeric data source:
    this does not assert each computed cell was individually indexed.
    """
    if not isinstance(document_id, str) or _DOC_ID.fullmatch(document_id) is None:
        raise TableError("select an exact canonical local indexed document ID")
    if not isinstance(expected_revision, str) or _READY.fullmatch(expected_revision) is None:
        raise TableError("select an explicit committed ready revision")
    try:
        with service._operation():
            service._publication_guard.require()
            revision, manifest = _committed_manifest(service.root)
            if revision != expected_revision:
                raise TableError("selected indexed table revision is stale")
            selected = [row for row in _prior_rows(manifest, revision) if row["doc_id"] == document_id]
            if len(selected) != 1:
                raise TableError("exact indexed table source is unavailable")
            row = selected[0]
            path = Path(row["path"])
            suffix = path.suffix.lower()
            if (
                path.anchor != "/" or ".." in path.parts or path.as_posix() != row["path"]
                or path == path.parent or len(str(path)) > 4096
                or path.is_relative_to(service.root) or suffix not in {".csv", ".xlsx"}
                or "d" + sha1(row["path"])[:20] != document_id
            ):
                raise TableError("selected indexed source is not a canonical local CSV or XLSX table")
            receipt = receipt_from_metadata(row.get("source_receipt"))
            if receipt is None:
                raise TableError("indexed table has no exact committed source byte receipt; re-index explicitly")
            kind = "csv" if suffix == ".csv" else "sheet"
            membership = _native_membership(service, document_id, kind, row["chunks"])
            if _committed_manifest(service.root) != (revision, manifest):
                raise TableError("selected indexed table revision changed before capture")
            data = _capture(path, receipt)
            result = table_stat_bytes(path, data, column=column, operation=operation, sheet=sheet, cell_range=cell_range)
            service._publication_guard.require()
            if (
                _committed_manifest(service.root) != (revision, manifest)
                or _native_membership(service, document_id, kind, row["chunks"]) != membership
            ):
                raise TableError("selected indexed table revision or membership changed during arithmetic")
            return {
                **result,
                "scope": "receipt-bound-current-indexed-source",
                "document_id": document_id,
                "ready_revision": revision,
                "source_receipt": receipt.metadata(),
                "native_located_chunk_count": len(membership),
                "arithmetic_basis": "captured-source-bytes-not-retrieved-chunks",
            }
    except TableError:
        raise
    except Exception:
        # No broader path, file, document, model, or query fallback.
        raise TableError("exact indexed table arithmetic is unavailable") from None
