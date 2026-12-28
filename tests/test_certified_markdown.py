"""Actual chunker-certified raw Markdown and guarded current-row expansion."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from lightstack.config import ChunkingConfig
from lightstack.ingestion.chunker import chunk_document
from lightstack.retrieval.certified_markdown import (
    bind_certified_markdown,
    certified_chunk_ids,
    certify_raw_markdown,
    expand_certified_markdown,
)
from lightstack.source_reconciliation import SourceByteReceipt
from lightstack.types import Document, RetrievedItem
from lightstack.utils import sha1

READY = "ready:" + "a" * 32


def case(source, text, raw=None):
    raw = text.encode("utf-8") if raw is None else raw
    receipt = SourceByteReceipt(len(raw), hashlib.sha256(raw).hexdigest())
    title = source.rsplit("/", 1)[-1].split(".")[0]
    doc = Document("d" + sha1(source)[:20], source, title, text, metadata={"format": "md"})
    chunks = chunk_document(doc, ChunkingConfig(size=256, overlap=0, min_size=1))
    cert = certify_raw_markdown(doc, chunks, receipt)
    return doc, chunks, receipt, cert


def records(source, text):
    doc, chunks, receipt, cert = case(source, text)
    assert cert is not None
    only = chunks[0]
    manifest = {
        "path": doc.source, "doc_id": doc.id, "title": doc.title, "chunks": 1,
        "source_receipt": receipt.metadata(), "cross_reference": cert,
    }
    row = {
        "id": only.id, "doc_id": only.doc_id, "source": doc.source, "title": doc.title,
        "ordinal": 0, "text": only.text, "locator": None,
    }
    item = RetrievedItem(chunk_id=only.id, doc_id=doc.id, source=doc.source, title=doc.title, text=only.text)
    return manifest, row, item


def test_actual_single_chunk_raw_markdown_cross_reference_resolves_file_level_only():
    a, row_a, item_a = records("/docs/guide.md", "[Refund details](rules.md#refund)")
    b, row_b, item_b = records("/docs/rules.md", '<a id="refund"></a> Refund terms are thirty days.')
    manifests, rows = [a, b], [row_a, row_b]
    assert certified_chunk_ids(manifests) == (row_a["id"], row_b["id"])
    result = expand_certified_markdown([item_a], manifests, rows, revision_before=READY, revision_after=READY)
    assert len(result) == 1
    assert result[0].item.chunk_id == item_b.chunk_id
    assert result[0].item.text == item_b.text
    assert result[0].item.locator is None  # anchor is not an observed section title


@pytest.mark.parametrize(("text", "raw"), [
    ("# Heading\n\nSee [target](x.md#id)", None),
    ("line with trailing newline\n", None),
    ("exact text", b"changed text"),
    ("exact text", b"\xef\xbb\xbfexact text"),
    ("line\nbreak", b"line\r\nbreak"),
])
def test_changed_projection_or_decoded_bytes_never_certified(text, raw):
    assert case("/docs/source.md", text, raw)[3] is None


def test_untrusted_metadata_receipt_cannot_certify():
    doc, chunks, receipt, _ = case("/docs/source.md", "[go](target.md#id)")
    doc.metadata["source_receipt"] = receipt.metadata()
    assert certify_raw_markdown(doc, chunks, None) is None


def test_multiple_chunks_or_locator_not_whole_raw_region():
    doc, chunks, receipt, cert = case("/docs/source.md", "[go](target.md#id)")
    assert cert is not None
    assert certify_raw_markdown(doc, chunks + chunks, receipt) is None
    only = replace(chunks[0], metadata={**chunks[0].metadata, "locator": {"kind": "section", "section": "inferred"}})
    assert certify_raw_markdown(doc, [only], receipt) is None


@pytest.mark.parametrize("revision", [None, "ready:" + "b" * 32, "dirty:" + "a" * 32])
def test_stale_or_dirty_revision_never_binds(revision):
    a, row, _ = records("/docs/source.md", "text")
    assert bind_certified_markdown([a], [row], revision_before=READY, revision_after=revision) == ()


@pytest.mark.parametrize("changes", [
    {"text": "replaced content"}, {"source": "/other/source.md"}, {"ordinal": True},
    {"locator": {"kind": "section", "section": "fabricated"}}, {"title": "other"},
])
def test_indexed_identity_mismatch_never_binds(changes):
    a, row, _ = records("/docs/source.md", "text")
    assert bind_certified_markdown([a], [{**row, **changes}], revision_before=READY, revision_after=READY) == ()


def test_duplicate_or_unscoped_manifest_identity_refuses_subset():
    a, row, _ = records("/docs/source.md", "text")
    old = {"path": "source.md", "doc_id": "legacy", "chunks": 1}
    assert certified_chunk_ids([a, old]) == ()
    assert bind_certified_markdown([a, a], [row], revision_before=READY, revision_after=READY) == ()


def test_missing_or_extra_indexed_row_fails_closed():
    a, row_a, _ = records("/docs/a.md", "first")
    b, row_b, _ = records("/docs/b.md", "second")
    assert bind_certified_markdown([a, b], [row_a], revision_before=READY, revision_after=READY) == ()
    assert bind_certified_markdown([a], [row_a, row_b], revision_before=READY, revision_after=READY) == ()


def test_unmapped_plain_heading_does_not_infer_slug():
    a, row_a, item_a = records("/docs/a.md", "[go](b.md#heading)")
    b, row_b, _ = records("/docs/b.md", "Heading is mentioned in plain text.")
    assert expand_certified_markdown([item_a], [a, b], [row_a, row_b], revision_before=READY, revision_after=READY) == []
