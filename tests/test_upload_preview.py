"""Actual local parser/chunker preview over trusted staged leases."""

from __future__ import annotations

import asyncio

import pytest
from test_precise_ingestion_locations import _pdf

from lightstack.config import AppConfig
from lightstack.ingestion.chunker import chunk_document
from lightstack.web import upload_preview
from lightstack.web.upload_staging import UploadError, UploadStaging


def _stage(store, name, data):
    async def body():
        yield data

    return asyncio.run(store.stage(name, body(), len(data)))


def _cfg():
    cfg = AppConfig(mode="local")
    cfg.runtime.offline = True
    cfg.chunking.size, cfg.chunking.overlap, cfg.chunking.min_size = 64, 0, 0
    return cfg.resolve_providers()


@pytest.fixture
def staged(tmp_path):
    store = UploadStaging(tmp_path / "staging", max_file_bytes=100_000, max_total_bytes=200_000, max_files=4)
    try:
        yield store
    finally:
        store.close()


def test_preview_csv_exact_actual_chunks_and_observed_locations(staged, tmp_path):
    upload = _stage(staged, "sample.csv", b"name,value\nfirst,10\nsecond,20\n")
    cfg = _cfg()
    with staged.claim([upload.token]) as batch:
        result = upload_preview.preview_staged_upload(batch[0], cfg)
        doc = upload_preview.parse_upload_document(batch[0].path, batch[0].source, cfg)
        actual = chunk_document(doc, cfg.chunking)
    assert not result["indexed"] and result["scope"] == "parse-and-chunk-only"
    assert result["chunks"] == len(actual) == 3
    assert result["located_chunks"] == 3 and result["unlocated_chunks"] == 0
    assert result["chunk_tokens"] == sum(chunk.n_tokens for chunk in actual)
    assert [s["locator"]["start_row"] for s in result["samples"]] == [1, 2, 3]
    assert result["samples"][1]["excerpt"] == actual[1].text
    assert result["coverage"]["known_partial"] is None
    assert str(tmp_path) not in repr(result)
    assert staged.list() == [upload.public()]
    assert [p.name for p in tmp_path.iterdir()] == ["staging"]


def test_preview_native_pdf_counts_real_blank_page_and_no_fabricated_location(staged):
    upload = _stage(staged, "sample.pdf", _pdf(["Page one", "", "Page three"]))
    with staged.claim([upload.token]) as batch:
        result = upload_preview.preview_staged_upload(batch[0], _cfg())
    assert result["coverage"] == {
        "known_partial": True, "method": "pdf-native", "page_count": 3,
        "textless_pages": 1, "ocr_performed": False,
    }
    assert [sample["locator"]["page"] for sample in result["samples"]] == [1, 3]


def test_binding_is_exact_lease_bytes_and_current_profile(staged):
    cfg = _cfg()
    upload = _stage(staged, "sample.txt", b"same text")
    duplicate = _stage(staged, "sample.txt", b"same text")
    changed = _stage(staged, "sample.txt", b"new text")
    binding = upload_preview.preview_profile_binding(upload, cfg)
    assert len(binding) == 64 and binding == upload_preview.preview_profile_binding(upload, cfg)
    assert binding != upload_preview.preview_profile_binding(duplicate, cfg)
    assert binding != upload_preview.preview_profile_binding(changed, cfg)
    cfg.chunking.size = 128
    assert binding != upload_preview.preview_profile_binding(upload, cfg)
    staged.discard(upload.token)
    with pytest.raises(UploadError), staged.claim([upload.token]):
        pytest.fail("stale lease must not preview")


def test_receipt_checks_actual_reparsed_projection_before_index(staged):
    cfg = _cfg()
    upload = _stage(staged, "sample.csv", b"name,value\nfirst,10\n")
    with staged.claim([upload.token]) as batch:
        original = upload_preview.preview_staged_upload(batch[0], cfg)
        doc = upload_preview.parse_upload_document(batch[0].path, batch[0].source, cfg)
        receipt = original["preview_binding"]
        assert len(receipt) == 64
        upload_preview.validate_preview_binding(batch[0], cfg, doc, receipt)
        doc.segments[1].text = "different extraction"
        with pytest.raises(UploadError) as failure:
            upload_preview.validate_preview_binding(batch[0], cfg, doc, receipt)
        assert failure.value.status == 409
        doc = upload_preview.parse_upload_document(batch[0].path, batch[0].source, cfg)
        cfg.chunking.size = 128
        with pytest.raises(UploadError) as failure:
            upload_preview.validate_preview_binding(batch[0], cfg, doc, receipt)
        assert failure.value.status == 409


def test_bounded_preview_refuses_oversize_and_does_not_consume(staged, monkeypatch):
    cfg = _cfg()
    upload = _stage(staged, "sample.csv", b"a,b\nx,y\nz,q\n")
    with staged.claim([upload.token]) as batch:
        monkeypatch.setattr(upload_preview, "MAX_PREVIEW_FILE_BYTES", 2)
        with pytest.raises(UploadError) as failure:
            upload_preview.preview_staged_upload(batch[0], cfg)
        assert failure.value.status == 413
        monkeypatch.setattr(upload_preview, "MAX_PREVIEW_FILE_BYTES", 1000)
        monkeypatch.setattr(upload_preview, "MAX_PREVIEW_CHUNKS", 2)
        with pytest.raises(UploadError) as failure:
            upload_preview.preview_staged_upload(batch[0], cfg)
        assert failure.value.status == 413
    assert staged.list() == [upload.public()]


def test_preview_samples_are_bounded_and_parse_failure_safe(staged, tmp_path):
    upload = _stage(staged, "sample.csv", b"a,b\n" + b"x,y\n" * 12)
    with staged.claim([upload.token]) as batch:
        result = upload_preview.preview_staged_upload(batch[0], _cfg())
    assert result["chunks"] == 13 and result["sample_count"] == 8 == len(result["samples"])
    broken = _stage(staged, "broken.pdf", b"not a PDF")
    with staged.claim([broken.token]) as batch, pytest.raises(UploadError) as failure:
        upload_preview.preview_staged_upload(batch[0], _cfg())
    assert failure.value.status == 422 and str(tmp_path) not in str(failure.value)
    cfg = _cfg()
    cfg.runtime.offline = False
    with staged.claim([upload.token]) as batch, pytest.raises(UploadError) as failure:
        upload_preview.preview_staged_upload(batch[0], cfg)
    assert failure.value.status == 409
