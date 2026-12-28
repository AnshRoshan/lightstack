"""Exact Unicode quote lookup within one ready, explicitly selected stored source."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import tantivy

from .as_of_query import _committed_manifest
from .errors import LightStackError
from .index_physical_coverage import _expected
from .provenance import normalize_locator
from .source_reconciliation import _pairs, _prior_rows
from .stores.vector import _literal

if TYPE_CHECKING:
    from .service import LightStack

MAX_RECORDS = 1024
MAX_RECORD_BYTES = 400_000
MAX_SCAN_BYTES = 4 * 1024 * 1024
MAX_QUOTE_CHARS = 1024
MAX_CONTEXT_CHARS = 128
MAX_OCCURRENCES = 256
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_READY = re.compile(r"ready:[0-9a-f]{32}\Z")


class QuoteUnavailable(LightStackError):
    """Exact bounded stored quote scope could not be established."""


@dataclass(frozen=True, slots=True)
class StoredQuoteRecord:
    record_id: str
    record_kind: str
    text: str
    locator: dict | None


def _bounded_text(value: object, limit: int) -> int:
    if not isinstance(value, str):
        raise QuoteUnavailable("invalid native stored text")
    try:
        size = len(value.encode("utf-8", errors="strict"))
    except UnicodeError as exc:
        raise QuoteUnavailable("invalid native Unicode text") from exc
    if size > limit:
        raise QuoteUnavailable("exact stored quote scan exceeds its byte bound")
    return size


def _validate_query(quote: str, context_chars: int, record_kind: str) -> None:
    if not isinstance(quote, str) or not 1 <= len(quote) <= MAX_QUOTE_CHARS:
        raise QuoteUnavailable("provide a bounded nonempty exact quote")
    _bounded_text(quote, MAX_QUOTE_CHARS * 4)
    if type(context_chars) is not int or not 0 <= context_chars <= MAX_CONTEXT_CHARS:
        raise QuoteUnavailable("quote context exceeds its codepoint bound")
    if record_kind not in ("chunk", "page"):
        raise QuoteUnavailable("select one explicit chunk or page stored record kind")


def _locator(meta: object) -> dict | None:
    _bounded_text(meta, 4096)
    try:
        decoded = json.loads(meta, object_pairs_hook=_pairs)
    except Exception as exc:
        raise QuoteUnavailable("invalid stored locator metadata") from exc
    if not isinstance(decoded, dict):
        raise QuoteUnavailable("invalid stored locator metadata")
    if "locator" not in decoded:
        return None
    locator = normalize_locator(decoded["locator"])
    if locator is None:
        raise QuoteUnavailable("invalid observed stored locator")
    return locator


def _record(row: dict, doc_id: str, source: str, title: str) -> StoredQuoteRecord:
    identity, kind, text = row.get("id"), row.get("kind"), row.get("text")
    if (
        row.get("doc_id") != doc_id or row.get("source") != source or row.get("title") != title
        or not isinstance(identity, str) or _ID.fullmatch(identity) is None
        or kind not in ("chunk", "page") or not isinstance(text, str) or not text
    ):
        raise QuoteUnavailable("stored record does not match the selected source identity")
    _bounded_text(text, MAX_RECORD_BYTES)
    return StoredQuoteRecord(identity, kind, text, _locator(row.get("meta")))


def find_exact_occurrences(
    records: tuple[StoredQuoteRecord, ...], quote: str, *,
    context_chars: int = 80, record_kind: str = "chunk",
) -> list[dict]:
    """Return every overlapping literal match in independent stored records.

    No Unicode folding, normalization, tokenization, regular expressions,
    cross-record joins, or synthetic source offsets. The whole scan is refused
    if any result or input budget would prevent exhaustive reporting.
    """
    _validate_query(quote, context_chars, record_kind)
    if not isinstance(records, tuple) or len(records) > MAX_RECORDS:
        raise QuoteUnavailable("exact stored quote scan exceeds its record bound")
    result = []
    seen: set[str] = set()
    bytes_seen = 0
    for record in records:
        if (
            not isinstance(record, StoredQuoteRecord) or record.record_kind not in ("chunk", "page")
            or not isinstance(record.record_id, str) or _ID.fullmatch(record.record_id) is None
            or record.record_id in seen
        ):
            raise QuoteUnavailable("invalid or duplicated stored quote record")
        seen.add(record.record_id)
        bytes_seen += _bounded_text(record.text, MAX_RECORD_BYTES)
        if bytes_seen > MAX_SCAN_BYTES:
            raise QuoteUnavailable("exact stored quote scan exceeds its byte bound")
        if record.locator is not None and normalize_locator(record.locator) is None:
            raise QuoteUnavailable("invalid observed stored locator")
    for record in sorted(records, key=lambda r: (r.record_kind, r.record_id)):
        if record.record_kind != record_kind:
            continue
        start = record.text.find(quote)
        while start >= 0:
            if len(result) >= MAX_OCCURRENCES:
                raise QuoteUnavailable("exact quote occurrences exceed reporting bound; narrow the quote")
            end = start + len(quote)
            result.append({
                "record_kind": record.record_kind,
                "record_id": record.record_id,
                "locator": record.locator,
                "start_codepoint": start,
                "end_codepoint": end,
                "quote": record.text[start:end],
                "prefix": record.text[max(0, start - context_chars):start],
                "suffix": record.text[end:end + context_chars],
            })
            # Advance by one codepoint so overlapping occurrences survive.
            start = record.text.find(quote, start + 1)
    return result


def _lexical_records(service: LightStack, doc_id: str, source: str, title: str) -> tuple[StoredQuoteRecord, ...]:
    lexical = service.lexical
    lexical.validate_profile()
    index = lexical._index
    if index is None:
        raise QuoteUnavailable("selected source lexical records are unavailable")
    searcher = index.searcher()
    native = searcher.search(
        tantivy.Query.term_query(index.schema, "doc_id", doc_id, index_option="basic"),
        MAX_RECORDS + 1,
    )
    if not 1 <= native.count <= MAX_RECORDS or len(native.hits) != native.count:
        raise QuoteUnavailable("selected native lexical scan is incomplete or over bound")
    records = []
    seen: set[str] = set()
    total = 0
    for _, address in native.hits:
        raw = searcher.doc(address).to_dict()
        fields = {}
        for key in ("id", "kind", "doc_id", "source", "title", "body", "meta"):
            value = raw.get(key)
            if not isinstance(value, list) or len(value) != 1:
                raise QuoteUnavailable("ambiguous native lexical identity or body")
            fields[key] = value[0]
        fields["text"] = fields.pop("body")
        record = _record(fields, doc_id, source, title)
        if record.record_id in seen:
            raise QuoteUnavailable("duplicate native lexical record identity")
        seen.add(record.record_id)
        total += _bounded_text(record.text, MAX_RECORD_BYTES)
        if total > MAX_SCAN_BYTES:
            raise QuoteUnavailable("selected native lexical text exceeds scan bound")
        records.append(record)
    return tuple(sorted(records, key=lambda r: (r.record_kind, r.record_id)))


def _vector_records(service: LightStack, doc_id: str, source: str, title: str, expected: int) -> dict:
    table = service.vector._open_existing()
    if table is None or not 1 <= expected <= MAX_RECORDS:
        raise QuoteUnavailable("selected source native chunk records are unavailable")
    predicate = f"doc_id = {_literal(doc_id)}"
    if table.count_rows(filter=predicate) != expected:
        raise QuoteUnavailable("selected native vector membership differs from committed count")
    query = table.search().where(predicate, prefilter=True).select(
        ["id", "doc_id", "source", "title", "text", "meta"],
    ).limit(expected + 1)
    result = {}
    total = 0
    for batch in query.to_batches(batch_size=32):
        for raw in batch.to_pylist():
            record = _record({**raw, "kind": "chunk"}, doc_id, source, title)
            if record.record_id in result or len(result) >= expected:
                raise QuoteUnavailable("duplicate or excess native vector chunk identity")
            total += _bounded_text(record.text, MAX_RECORD_BYTES)
            if total > MAX_SCAN_BYTES:
                raise QuoteUnavailable("selected native vector text exceeds scan bound")
            result[record.record_id] = record
    if len(result) != expected:
        raise QuoteUnavailable("selected native vector scan is incomplete")
    return result


def _complete_scope(service: LightStack, row: dict) -> tuple[StoredQuoteRecord, ...]:
    doc_id, source, title = row["doc_id"], row["path"], row.get("title")
    count = row["chunks"]
    if not isinstance(title, str):
        raise QuoteUnavailable("selected stored source title is unavailable")
    _bounded_text(title, 4096)
    if not 1 <= count <= MAX_RECORDS:
        raise QuoteUnavailable("selected committed chunk count is empty or over bound")
    records = _lexical_records(service, doc_id, source, title)
    chunks = {record.record_id: record for record in records if record.record_kind == "chunk"}
    pages = [record for record in records if record.record_kind == "page"]
    if len(chunks) != count or not pages or _vector_records(service, doc_id, source, title, count) != chunks:
        raise QuoteUnavailable("selected native chunk identities or text disagree")
    # Qualified observed physical coverage gives an additionally checkable
    # expected page/slide set. Other parent-row formats have no such manifest
    # declaration: absence is only within currently stored record bodies.
    extraction = row.get("extraction")
    if isinstance(extraction, dict) and extraction.get("method") in {"pdf-native", "pdf-selective-ocr", "pptx-native"}:
        physical = _expected(row)
        if physical is None:
            raise QuoteUnavailable("invalid committed physical coverage metadata")
        kind, total, residual = physical
        observed = [p.locator.get(kind) if p.locator and p.locator["kind"] == kind else None for p in pages]
        if len(observed) != len(set(observed)) or set(observed) != set(range(1, total + 1)) - residual:
            raise QuoteUnavailable("selected native physical record membership is incomplete")
    return records


def lookup_indexed_quote(
    service: LightStack, document_id: str, quote: str, *, expected_revision: str,
    record_kind: str, context_chars: int = 80,
) -> dict:
    """One complete bounded exact stored-record scan at an explicit ready revision."""
    _validate_query(quote, context_chars, record_kind)
    if not isinstance(document_id, str) or _ID.fullmatch(document_id) is None:
        raise QuoteUnavailable("select an exact indexed document ID")
    if not isinstance(expected_revision, str) or _READY.fullmatch(expected_revision) is None:
        raise QuoteUnavailable("select an explicit committed ready revision")
    try:
        with service._operation():
            service._publication_guard.require()
            revision, manifest = _committed_manifest(service.root)
            if revision != expected_revision:
                raise QuoteUnavailable("selected indexed quote revision is stale")
            selected = [r for r in _prior_rows(manifest, revision) if r["doc_id"] == document_id]
            if len(selected) != 1:
                raise QuoteUnavailable("exact indexed quote source is unavailable")
            row = selected[0]
            records = _complete_scope(service, row)
            matches = find_exact_occurrences(records, quote, context_chars=context_chars, record_kind=record_kind)
            service._publication_guard.require()
            if _committed_manifest(service.root) != (revision, manifest):
                raise QuoteUnavailable("selected indexed quote revision changed during lookup")
            return {
                "scope": "complete-bounded-current-stored-records-only",
                "document_id": document_id,
                "ready_revision": revision,
                "source": row["path"],
                "title": row["title"],
                "record_kind": record_kind,
                "offset_convention": "zero-based-half-open-unicode-codepoints-in-each-stored-record",
                "source_completeness": "not-asserted-stored-records-may-overlap-or-be-truncated",
                "scanned_chunk_records": sum(r.record_kind == "chunk" for r in records),
                "scanned_page_records": sum(r.record_kind == "page" for r in records),
                "occurrences": matches,
                "occurrence_count": len(matches),
                "found": bool(matches),
            }
    except QuoteUnavailable:
        raise
    except Exception:
        raise QuoteUnavailable("exact indexed quote lookup is unavailable") from None
