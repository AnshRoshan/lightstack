"""Committed source inventory is bounded, local and sanitized."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from lightstack.cache import mark_corpus_revision
from lightstack.metadata_filters import MetadataFilter
from lightstack.source_inventory import InventoryUnavailable, inspect_sources

_READY = b"ready:" + b"a"*32
_DIGEST = "f"*64
_INDEX_HASH = "e"*40


def _write(root, rows, marker=_READY):
    root.mkdir(parents=True, exist_ok=True)
    (root / "cache-revision").write_bytes(marker)
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def _row(path, doc_id="Opaque_01", **kwargs):
    return {"path": str(path), "doc_id": doc_id, "chunks": 3, **kwargs}


def test_actual_local_pdf_ingest_inventory_after_original_source_removed(app_config, tmp_path):
    from conftest import FakeEmbeddings
    from test_precise_ingestion_locations import _pdf

    from lightstack.service import LightStack

    source = tmp_path / "private-folder" / "invoice.pdf"
    source.parent.mkdir()
    source.write_bytes(_pdf(["Invoice entry", None]))
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    stats = svc.ingest([source], with_graph=False)
    assert stats.indexed == 1 and svc.vector.count() == stats.chunks
    manifest = json.loads((svc.root / "manifest.jsonl").read_text())
    source.unlink()
    report = inspect_sources(svc.root)
    assert report["scope"] == "committed_manifest_only" and report["state"] == "ready"
    assert report["source_count"] == 1 and report["declared_chunk_count"] == stats.chunks
    [row] = report["sources"]
    assert row["doc_id"] == manifest["doc_id"]
    assert MetadataFilter(doc_ids=[row["doc_id"]]).doc_ids == [row["doc_id"]]
    assert row["display_name"] == "invoice.pdf" and row["display_title"] == "invoice"
    assert row["index_profile"] == row["embedding_profile"] == "recorded"
    assert row["extraction"] == {
        "status": "known_partial", "method": "pdf-native", "ocr_performed": False,
        "page_count": 2, "textless_page_count": 1,
    }
    encoded = json.dumps(report)
    assert str(source.parent) not in encoded and manifest["hash"] not in encoded
    assert manifest["embedding_profile"] not in encoded


def test_legacy_record_has_explicit_unknown_optional_coverage(tmp_path):
    _write(tmp_path, [_row("/legacy/root/notes.txt", "legacy-id")])
    result = inspect_sources(tmp_path)
    assert result["sources"] == [{
        "doc_id": "legacy-id", "display_name": "notes.txt", "display_title": "notes.txt",
        "declared_chunks": 3, "index_profile": "unknown", "embedding_profile": "unknown",
        "source_receipt": "unknown", "extraction": {"status": "unknown"},
    }]
    assert result["unknown_coverage_source_count"] == 1
    assert result["known_partial_source_count"] == 0


def test_source_title_and_receipt_projection_does_not_leak_paths_urls_or_digests(tmp_path):
    _write(tmp_path, [
        _row("/home/private-admin/files/payroll.pdf", "doc-A", title="/home/private-admin/files/payroll",
             profile=_INDEX_HASH, embedding_profile=_DIGEST, source_receipt={
                 "method": "source-bytes-v1", "bytes": 99, "sha256": hashlib.sha256(b"private").hexdigest(),
             }),
        _row(r"C:\Customers\secret-client\policy.docx", "doc-B",
             title=r"C:\Customers\secret-client\policy"),
        _row("https://owner:password@internal.invalid/folder/receipt.pdf?access_token=secret#fragment", "doc-C",
             title="https://owner:password@internal.invalid/folder/Report?token=secret"),
        _row("https://internal.invalid/%2Fprivate%2Fsecret-directory%2Fdocument.txt", "doc-D",
             title=f"digest {_DIGEST}"),
        _row("/special/\u202e<script>unsafe&name.pdf", "doc-E", title="<img onerror=script>"),
    ])
    report = inspect_sources(tmp_path)
    rows = {row["doc_id"]: row for row in report["sources"]}
    assert rows["doc-A"]["display_name"] == "payroll.pdf" and rows["doc-A"]["display_title"] == "payroll"
    assert rows["doc-B"]["display_name"] == "policy.docx" and rows["doc-B"]["display_title"] == "policy"
    assert rows["doc-C"]["display_name"] == "receipt.pdf" and rows["doc-C"]["display_title"] == "Report"
    assert rows["doc-D"]["display_name"] == "document.txt" and rows["doc-D"]["display_title"] == "digest [digest]"
    assert rows["doc-E"]["display_name"] == "[script]unsafe+name.pdf"
    assert rows["doc-A"]["source_receipt"] == "recorded" and report["recorded_receipt_source_count"] == 1
    encoded = json.dumps(report)
    for secret in ("private-admin", "secret-client", "internal.invalid", "access_token", "password",
                   "secret-directory", _DIGEST, _INDEX_HASH, hashlib.sha256(b"private").hexdigest()):
        assert secret not in encoded
    assert "<script>" not in encoded and "source_receipt" in encoded


def test_duplicate_basenames_preserve_distinct_opaque_doc_ids(tmp_path):
    _write(tmp_path, [_row("/one/a.pdf", "doc-2"), _row("/two/a.pdf", "doc-1")])
    rows = inspect_sources(tmp_path)["sources"]
    assert [row["doc_id"] for row in rows] == ["doc-1", "doc-2"]
    assert [row["display_name"] for row in rows] == ["a.pdf", "a.pdf"]


def test_invalid_optional_fields_are_explicit_not_falsely_claimed(tmp_path):
    _write(tmp_path, [_row(
        "/secret/data.pdf", profile="raw-private-data", embedding_profile=123,
        source_receipt={"method": "source-bytes-v1", "bytes": 5, "sha256": "invalid"},
        extraction={"method": "pdf-native", "page_count": 2, "textless_pages": [3], "ocr_performed": False},
    )])
    [row] = inspect_sources(tmp_path)["sources"]
    assert row["index_profile"] == row["embedding_profile"] == row["source_receipt"] == "invalid"
    assert row["extraction"] == {"status": "invalid"}


def test_native_office_and_selective_ocr_are_projected_as_bounded_counts(tmp_path):
    _write(tmp_path, [
        _row("/x/policy.docx", "docx", extraction={
            "method": "docx-native", "ocr_performed": False,
            "unsupported_content": ["equations"], "unlocated_sections": 2,
        }),
        _row("/x/slides.pptx", "pptx", extraction={
            "method": "pptx-native", "ocr_performed": False, "unsupported_content": [],
            "slide_count": 3, "textless_slides": [3],
        }),
        _row("/x/book.pdf", "pdf", extraction={
            "method": "pdf-selective-ocr", "page_count": 4, "ocr_performed": True,
            "native_textless_pages": [2, 3, 4], "textless_pages": [3, 4],
            "ocr_attempted_pages": [2, 3], "ocr_recovered_pages": [2],
            "ocr_empty_pages": [], "ocr_failed_pages": [3], "ocr_omitted_pages": [4],
            "ocr_failures": {"engine-error": [3]}, "ocr_omissions": {"page-limit": [4]},
        }),
    ])
    rows = {row["doc_id"]: row["extraction"] for row in inspect_sources(tmp_path)["sources"]}
    assert rows["docx"] == {
        "status": "known_partial", "method": "docx-native", "ocr_performed": False,
        "unsupported_content": ["equations"], "unlocated_sections": 2,
    }
    assert rows["pptx"]["slide_count"] == 3 and rows["pptx"]["textless_slide_count"] == 1
    assert rows["pdf"]["ocr_recovered_page_count"] == 1
    assert rows["pdf"]["ocr_failed_page_count"] == 1 and rows["pdf"]["ocr_omitted_page_count"] == 1
    assert rows["pdf"]["textless_page_count"] == 2 and rows["pdf"]["native_textless_page_count"] == 3
    assert "ocr_failures" not in rows["pdf"] and "textless_pages" not in rows["pdf"]


def test_empty_ready_reset_inventory_and_missing_manifest_with_artifacts(tmp_path):
    mark_corpus_revision(tmp_path, ready=True)
    assert inspect_sources(tmp_path)["sources"] == []
    (tmp_path / "vector").mkdir()
    (tmp_path / "vector" / "opaque-index-artifact").touch()
    with pytest.raises(InventoryUnavailable, match="manifest is missing"):
        inspect_sources(tmp_path)


@pytest.mark.parametrize("marker", [b"dirty:" + b"a"*32, b"legacy", b"ready:unknown", b""])
def test_nonready_marker_refused(tmp_path, marker):
    _write(tmp_path, [_row("/secret/a.pdf")], marker=marker)
    with pytest.raises(InventoryUnavailable, match="ready corpus"):
        inspect_sources(tmp_path)


@pytest.mark.parametrize("rows", [
    [_row("/x/a", chunks=True)], [_row("/x/a", chunks=-1)],
    [_row("/x/a", "bad/id")], [_row("/x/a", "x"*129)],
    [_row("/x/a", pending=True)], [_row("/x/a", graph_pending=True)],
    [_row("/x/a", retired_ids=["old"])],
    [_row("/x/a", "a"), _row("/x/a", "b")],
    [_row("/x/a", "a"), _row("/x/b", "a")],
    [_row("/x/a", graph_indexed="false")],
    [{"path": "/x/a", "doc_id": "id"}],
])
def test_invalid_duplicate_or_pending_manifest_rows_refused(tmp_path, rows):
    _write(tmp_path, rows)
    with pytest.raises(InventoryUnavailable):
        inspect_sources(tmp_path)


def test_fixed_files_are_bounded_and_no_symlink_or_duplicate_json_key(tmp_path, monkeypatch):
    import lightstack.source_inventory as module

    _write(tmp_path, [_row("/x/a")])
    path = tmp_path / "manifest.jsonl"
    path.write_text('{"path":"/x/a","doc_id":"one","doc_id":"two","chunks":1}\n')
    with pytest.raises(InventoryUnavailable, match="duplicate fields"):
        inspect_sources(tmp_path)
    _write(tmp_path, [_row("/x/a")])
    monkeypatch.setattr(module, "MAX_MANIFEST_BYTES", 5)
    with pytest.raises(InventoryUnavailable):
        inspect_sources(tmp_path)
    monkeypatch.setattr(module, "MAX_MANIFEST_BYTES", 8*1024*1024)
    path.unlink()
    unrelated = tmp_path / "other"
    unrelated.write_bytes(b"private unrelated data")
    path.symlink_to(unrelated)
    with pytest.raises(InventoryUnavailable):
        inspect_sources(tmp_path)
    assert unrelated.read_bytes() == b"private unrelated data"


def test_original_source_is_never_accessed_even_if_fifo(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFOs unavailable")
    source = tmp_path / "named_pipe"
    os.mkfifo(source)
    _write(tmp_path, [_row(source)])
    assert inspect_sources(tmp_path)["sources"][0]["display_name"] == "named_pipe"


def test_concurrent_manifest_or_ready_marker_change_refused(tmp_path, monkeypatch):
    import lightstack.source_inventory as module

    _write(tmp_path, [_row("/x/a")])
    read = module._read_fixed
    manifest_reads = 0

    def changing(path: Path, limit: int):
        nonlocal manifest_reads
        if path.name == "manifest.jsonl":
            manifest_reads += 1
            if manifest_reads == 2:
                path.write_text(json.dumps(_row("/x/b")), encoding="utf-8")
        return read(path, limit)

    monkeypatch.setattr(module, "_read_fixed", changing)
    with pytest.raises(InventoryUnavailable, match="changed"):
        inspect_sources(tmp_path)


def test_display_titles_bounded_and_unicode_line_separator_not_manifest_break(tmp_path):
    _write(tmp_path, [_row("/x/a", title="Name\u2028" + "z"*500)])
    [row] = inspect_sources(tmp_path)["sources"]
    assert len(row["display_title"]) == 160
    assert row["display_title"].endswith("…")


def test_empty_manifest_with_existing_artifacts_not_claimed_empty(tmp_path):
    _write(tmp_path, [])
    (tmp_path / "lexical").mkdir()
    (tmp_path / "lexical" / "opaque-index-artifact").touch()
    with pytest.raises(InventoryUnavailable, match="manifest is empty"):
        inspect_sources(tmp_path)


def test_actual_reset_inventory_is_ready_and_empty(app_config, tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.service import LightStack

    source = tmp_path / "a.md"
    source.write_text("Indexed evidence in a local source.", encoding="utf-8")
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([source], with_graph=False).indexed == 1
    assert inspect_sources(svc.root)["source_count"] == 1
    svc.reset()
    report = inspect_sources(svc.root)
    assert report["source_count"] == 0 and report["declared_chunk_count"] == 0


def test_manifest_row_bound_and_symlink_root(tmp_path, monkeypatch):
    import lightstack.source_inventory as module

    _write(tmp_path / "root", [_row("/x/a", "id-a"), _row("/x/b", "id-b")])
    link = tmp_path / "alias"
    link.symlink_to(tmp_path / "root", target_is_directory=True)
    with pytest.raises(InventoryUnavailable, match="local index directory"):
        inspect_sources(link)
    monkeypatch.setattr(module, "MAX_MANIFEST_ROWS", 1)
    with pytest.raises(InventoryUnavailable, match="row limit"):
        inspect_sources(tmp_path / "root")


@pytest.mark.parametrize("retired", [None, False, {}, "", 0])
def test_falsey_malformed_retired_identity_is_refused(tmp_path, retired):
    _write(tmp_path, [_row("/x/a", retired_ids=retired)])
    with pytest.raises(InventoryUnavailable, match="invalid"):
        inspect_sources(tmp_path)


@pytest.mark.parametrize("nonfinite", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_data_anywhere_in_manifest_refused(tmp_path, nonfinite):
    (tmp_path / "cache-revision").write_bytes(_READY)
    (tmp_path / "manifest.jsonl").write_text(
        '{"path":"/x/a","doc_id":"id","chunks":1,"legacy":' + nonfinite + '}\n',
        encoding="utf-8",
    )
    with pytest.raises(InventoryUnavailable, match="non-finite"):
        inspect_sources(tmp_path)
