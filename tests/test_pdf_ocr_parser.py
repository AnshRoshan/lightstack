"""Selective OCR is parser-opt-in and maintains exact physical PDF location."""

from __future__ import annotations

import pytest
from test_precise_ingestion_locations import _pdf
from test_selective_pdf_ocr import mixed_pdf

from lightstack.ingestion import parsers, pdf_ocr


def test_mixed_pdf_parser_ocr_default_off_and_local_opt_in(tmp_path, monkeypatch):
    path = tmp_path / "mixed.pdf"
    path.write_bytes(mixed_pdf())
    original = pdf_ocr.shutil.which
    with monkeypatch.context() as patch:
        def never_probe(*args):
            pytest.fail("default native parser must not probe Tesseract")
        patch.setattr(pdf_ocr.shutil, "which", never_probe)
        native = parsers.parse_file(path, offline=True)
    assert [segment.locator["page"] for segment in native.segments] == [1]
    assert native.metadata["textless_pages"] == [2, 3]
    assert native.metadata["ocr_performed"] is False
    assert "native_textless_pages" not in native.metadata
    if not original("tesseract"):
        pytest.skip("local Tesseract not installed")
    result = parsers.parse_file(path, offline=True, ocr_options=pdf_ocr.OcrOptions())
    if "local-artifact-unavailable" in result.metadata["ocr_omissions"]:
        pytest.skip("local English traineddata unavailable")
    assert [segment.locator for segment in result.segments] == [
        {"kind": "page", "page": 1}, {"kind": "page", "page": 2},
    ]
    assert result.segments[0].text == native.segments[0].text
    assert "SCANNED INVOICE 4821" in result.segments[1].text.upper()
    assert result.metadata["native_textless_pages"] == [2, 3]
    assert result.metadata["textless_pages"] == [3]
    assert result.metadata["ocr_attempted_pages"] == [2, 3]
    assert result.metadata["ocr_recovered_pages"] == [2]
    assert result.metadata["ocr_empty_pages"] == [3]
    assert result.metadata["ocr_failed_pages"] == []


def test_all_textless_missing_artifact_fails_with_exact_metadata(tmp_path, monkeypatch):
    path = tmp_path / "textless.pdf"
    path.write_bytes(_pdf(["", ""]))
    monkeypatch.setattr(pdf_ocr.shutil, "which", lambda _name: None)
    with pytest.raises(parsers.PdfOcrCoverageError, match="omitted=2") as exc:
        parsers.parse_file(path, offline=True, ocr_options=pdf_ocr.OcrOptions())
    metadata = exc.value.metadata
    assert metadata["page_count"] == 2
    assert metadata["textless_pages"] == [1, 2]
    assert metadata["native_textless_pages"] == [1, 2]
    assert metadata["ocr_performed"] is False
    assert metadata["ocr_omitted_pages"] == [1, 2]
    assert metadata["ocr_omissions"] == {"local-artifact-unavailable": [1, 2]}
    with pytest.raises(parsers.ParseError, match="OCR was not performed"):
        parsers.parse_file(path, offline=True)


def test_all_native_pdf_enabled_ocr_never_probes_local_artifacts(tmp_path, monkeypatch):
    path = tmp_path / "native.pdf"
    path.write_bytes(_pdf(["native page", "another native page"]))

    def reject_probe(*args):
        pytest.fail("native text already available")

    monkeypatch.setattr(pdf_ocr.shutil, "which", reject_probe)
    doc = parsers.parse_file(path, offline=True, ocr_options=pdf_ocr.OcrOptions())
    assert doc.metadata["native_textless_pages"] == doc.metadata["textless_pages"] == []
    assert doc.metadata["ocr_attempted_pages"] == doc.metadata["ocr_omitted_pages"] == []
    assert doc.metadata["ocr_performed"] is False
    assert len(doc.segments) == 2


def test_opt_in_pipeline_local_ocr_persists_exact_page_coverage(app_config, tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.retrieval.lexical_rag import search_pages
    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    if not pdf_ocr.shutil.which("tesseract"):
        pytest.skip("local Tesseract not installed")
    path = tmp_path / "mixed-pipeline.pdf"
    path.write_bytes(mixed_pdf())
    app_config.ocr.enabled = True
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    result = svc.ingest([path], with_graph=False)
    if result.ocr_attempted_pdf_pages == 0:
        pytest.skip("local English OCR artifact unavailable")
    assert result.indexed == 1
    assert result.ocr_attempted_pdf_pages == 2 and result.ocr_recovered_pdf_pages == 1
    assert result.textless_pdf_pages == 1 and result.partial_sources == 1
    assert "no usable text after selective local OCR" in result.warnings[0]
    meta = load_jsonl(svc.root / "manifest.jsonl")[0]["extraction"]
    assert meta["method"] == "pdf-selective-ocr"
    assert meta["native_textless_pages"] == [2, 3]
    assert meta["textless_pages"] == [3]
    assert meta["ocr_recovered_pages"] == [2]
    assert meta["ocr_empty_pages"] == [3]
    assert svc.status()["known_partial_sources"] == 1
    assert search_pages(svc.lexical, "4821")[0].locator == {"kind": "page", "page": 2}


def test_selective_ocr_manifest_rejects_invalid_outcome_partition():
    from lightstack.pipeline import _ocr_pdf_coverage

    coverage = {
        "page_count": 3, "native_textless_pages": [2, 3], "textless_pages": [3],
        "ocr_attempted_pages": [2], "ocr_recovered_pages": [2],
        "ocr_empty_pages": [], "ocr_failed_pages": [], "ocr_omitted_pages": [3],
        "ocr_performed": True, "ocr_omissions": {"page-limit": [3]}, "ocr_failures": {},
    }
    assert _ocr_pdf_coverage(coverage)["method"] == "pdf-selective-ocr"
    for corrupt in (
        {"ocr_recovered_pages": [2, 3]}, {"ocr_failed_pages": [2]},
        {"ocr_omitted_pages": [True]}, {"ocr_performed": False},
        {"ocr_omissions": {"unqualified": [3]}}, {"ocr_omissions": {}},
        {"native_textless_pages": [2]},
    ):
        assert _ocr_pdf_coverage({**coverage, **corrupt}) is None
