"""Certify the narrow complete-raw Markdown cross-reference ingestion case.

No source-file reads or reconstructed section bounds. A trusted source-byte
receipt and exact single indexed raw chunk are jointly required.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
from collections.abc import Mapping, Sequence

from ..source_reconciliation import SourceByteReceipt, receipt_from_metadata
from ..types import Chunk, Document, RetrievedItem
from ..utils import chunk_id, sha1
from .cross_references import (
    MAX_REGION_BYTES,
    MAX_REGIONS,
    MAX_SNAPSHOT_BYTES,
    AuthoredRegion,
    CrossReference,
    expand_cross_references,
    observe_author_references,
)

CERTIFICATE_METHOD = "complete-utf8-markdown-chunk-v1"
_MAX_MANIFEST_ROWS = 5000
_READY = re.compile(r"ready:[0-9a-f]{32}\Z")
_UPLOAD = re.compile(r"upload:[0-9a-f]{64}/([^/\\]+)\Z")


def _canonical_markdown(source: object) -> bool:
    return (
        isinstance(source, str) and source.startswith("/") and not source.startswith("//")
        and "\\" not in source and "\x00" not in source and len(source) <= 2048
        and source == posixpath.normpath(source)
        and posixpath.splitext(source)[1].lower() in {".md", ".markdown"}
    )


def _byte_exact(text: object, receipt: SourceByteReceipt) -> bool:
    if not isinstance(text, str) or not text.strip() or text.startswith("\ufeff") or len(text) > MAX_REGION_BYTES:
        return False
    try:
        data = text.encode("utf-8", errors="strict")
    except UnicodeError:
        return False
    return len(data) <= MAX_REGION_BYTES and len(data) == receipt.size and hashlib.sha256(data).hexdigest() == receipt.sha256


def _certificate(identity: str, receipt: SourceByteReceipt) -> dict:
    return {
        "method": CERTIFICATE_METHOD, "chunk_id": identity,
        "bytes": receipt.size, "sha256": receipt.sha256,
    }


def certify_raw_markdown(
    doc: Document, chunks: Sequence[Chunk], trusted_receipt: SourceByteReceipt | None,
) -> dict | None:
    """Return an ingestion-only receipt for actually preserved complete syntax.

    trusted_receipt must come from the source snapshot helper's separate
    trusted admission map, never arbitrary doc.metadata.
    """
    if not isinstance(trusted_receipt, SourceByteReceipt) or receipt_from_metadata(trusted_receipt.metadata()) != trusted_receipt:
        return None
    if (
        not isinstance(doc, Document) or not _canonical_markdown(doc.source)
        or doc.id != "d" + sha1(doc.source)[:20] or doc.segments
        or doc.metadata.get("format") not in {"md", "markdown"}
        or not _byte_exact(doc.text, trusted_receipt)
        or len(chunks) != 1
    ):
        return None
    only = chunks[0]
    if (
        not isinstance(only, Chunk) or only.doc_id != doc.id or only.ordinal != 0
        or only.text != doc.text or only.id != chunk_id(doc.id, 0, doc.text)
        or only.metadata.get("source") != doc.source or only.metadata.get("title") != doc.title
        or only.metadata.get("locator") is not None
    ):
        return None
    try:
        observe_author_references(doc.text, "markdown")
    except (UnicodeError, ValueError, TypeError, RecursionError):
        return None
    return _certificate(only.id, trusted_receipt)


def _nonlocal_source(path: str) -> bool:
    if path.startswith(("http://", "https://")):
        return True
    upload = _UPLOAD.fullmatch(path)
    if not upload:
        return False
    from ..web.upload_staging import UploadError, validated_filename

    try:
        validated_filename(upload[1])
    except UploadError:
        return False
    return True


def _certificates(manifest: Sequence[dict]) -> dict[str, tuple[dict, SourceByteReceipt]] | None:
    if len(manifest) > _MAX_MANIFEST_ROWS:
        return None
    paths: set[str] = set()
    ids: set[str] = set()
    result = {}
    total = 0
    for row in manifest:
        if not isinstance(row, dict):
            return None
        path, identity, count = row.get("path"), row.get("doc_id"), row.get("chunks")
        if (
            not isinstance(path, str) or not path or path in paths
            or not isinstance(identity, str) or not identity or identity in ids
            or type(count) is not int or count < 0
            or ("pending" in row and row["pending"] is not False) or row.get("retired_ids")
        ):
            return None
        paths.add(path)
        ids.add(identity)
        # A relative/aliased prior local identity could collide with a bound
        # canonical target. Do not treat the certified subset as unique then.
        if not _nonlocal_source(path) and (
            not path.startswith("/") or path.startswith("//") or path != posixpath.normpath(path)
            or "\\" in path or "\x00" in path
        ):
            return None
        if "cross_reference" not in row:
            continue
        value = row["cross_reference"]
        receipt = receipt_from_metadata(row.get("source_receipt"))
        if (
            not _canonical_markdown(path) or identity != "d" + sha1(path)[:20] or count != 1
            or not isinstance(row.get("title"), str) or not row["title"]
            or not isinstance(value, dict) or receipt is None or receipt.size > MAX_REGION_BYTES
            or not isinstance(value.get("chunk_id"), str) or value["chunk_id"] in result
            or value != _certificate(value["chunk_id"], receipt)
        ):
            return None
        total += receipt.size
        if total > MAX_SNAPSHOT_BYTES or len(result) >= MAX_REGIONS:
            return None
        result[value["chunk_id"]] = (row, receipt)
    return result


def certified_chunk_ids(manifest: Sequence[dict]) -> tuple[str, ...]:
    """Exact bounded lookup identities; unavailable/malformed proof yields none."""
    values = _certificates(manifest)
    return tuple(values) if values is not None else ()


def bind_certified_markdown(
    manifest: Sequence[dict], indexed_rows: Sequence[Mapping],
    *, revision_before: str | None, revision_after: str | None,
) -> tuple[AuthoredRegion, ...]:
    """Rebind each certified document to the exact current indexed raw row."""
    if not isinstance(revision_before, str) or _READY.fullmatch(revision_before) is None or revision_after != revision_before:
        return ()
    certificates = _certificates(manifest)
    if not certificates or len(indexed_rows) != len(certificates):
        return ()
    regions = []
    seen = set()
    for row in indexed_rows:
        if not isinstance(row, Mapping):
            return ()
        identity = row.get("id")
        if not isinstance(identity, str) or identity in seen or identity not in certificates:
            return ()
        prior, receipt = certificates[identity]
        text = row.get("text")
        if (
            row.get("doc_id") != prior["doc_id"] or row.get("source") != prior["path"]
            or row.get("title") != prior["title"] or type(row.get("ordinal")) is not int or row["ordinal"] != 0
            or row.get("locator") is not None or not _byte_exact(text, receipt)
            or identity != chunk_id(prior["doc_id"], 0, text)
        ):
            return ()
        try:
            observe_author_references(text, "markdown")
        except (UnicodeError, ValueError, TypeError, RecursionError):
            return ()
        seen.add(identity)
        item = RetrievedItem(
            chunk_id=identity, doc_id=prior["doc_id"], source=prior["path"],
            title=prior["title"], text=text, locator=None,
        )
        regions.append(AuthoredRegion(item, "markdown", syntax_complete=True, whole_document=True))
    return tuple(regions)


def expand_certified_markdown(
    ranked: Sequence[RetrievedItem], manifest: Sequence[dict], indexed_rows: Sequence[Mapping],
    *, revision_before: str | None, revision_after: str | None,
) -> list[CrossReference]:
    """Use the guarded one-hop graph with no synthetic or inferred locations.

    Caller reads the same ready marker before/after manifest+row reads under
    corpus guard and rechecks again before publishing any supplementary row.
    """
    regions = bind_certified_markdown(
        manifest, indexed_rows, revision_before=revision_before, revision_after=revision_after,
    )
    return expand_cross_references(ranked, regions, complete_snapshot=bool(regions))
