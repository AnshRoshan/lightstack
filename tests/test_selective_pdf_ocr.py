"""Real local PDF/Tesseract fixtures and bounded omission/failure semantics."""

from __future__ import annotations

import subprocess
from contextlib import closing
from io import BytesIO
from unittest.mock import Mock

import pypdfium2 as pdfium
import pytest
from test_precise_ingestion_locations import _pdf

from lightstack.ingestion import pdf_ocr
from lightstack.ingestion.pdf_ocr import OcrOptions, SelectivePdfOcr


def mixed_pdf() -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (1000, 600), 255)
    ImageDraw.Draw(img).text(
        (90, 220), "SCANNED INVOICE 4821", fill=0,
        font=ImageFont.load_default(size=54),
    )
    raster = BytesIO()
    img.save(raster, format="PDF", resolution=120)
    with pdfium.PdfDocument(raster.getvalue()) as scan, pdfium.PdfDocument(_pdf(["Native first", ""])) as plain:
        with pdfium.PdfDocument.new() as result:
            result.import_pages(plain, [0])
            result.import_pages(scan, [0])
            result.import_pages(plain, [1])
            output = BytesIO()
            result.save(output)
            return output.getvalue()


def test_actual_mixed_pdf_selective_local_tesseract():
    # Optional system binary/traineddata, never provision automatically.
    helper = SelectivePdfOcr()
    if not pdf_ocr.shutil.which("tesseract"):
        pytest.skip("local Tesseract not installed")
    output = {}
    with pdfium.PdfDocument(mixed_pdf()) as doc:
        for number in range(1, len(doc) + 1):
            with closing(doc[number - 1]) as page:
                with closing(page.get_textpage()) as native:
                    text = native.get_text_bounded()
                if text.strip():
                    output[number] = text
                    continue
                value = helper.recover(page, number)
                if value.reason == "local-artifact-unavailable":
                    pytest.skip("local English traineddata unavailable")
                if value.text:
                    output[number] = value.text
    assert "Native first" in output[1]
    assert "SCANNED INVOICE 4821" in output[2].upper()
    assert 3 not in output
    assert helper.coverage() == {
        "ocr_performed": True, "ocr_attempted_pages": [2, 3],
        "ocr_recovered_pages": [2], "ocr_empty_pages": [3],
        "ocr_failed_pages": [], "ocr_omitted_pages": [],
        "ocr_omissions": {}, "ocr_failures": {},
    }


def test_missing_binary_never_renders_or_attempts(monkeypatch):
    monkeypatch.setattr(pdf_ocr.shutil, "which", lambda name: None)
    page = Mock()
    page.get_width.return_value = 612
    page.get_height.return_value = 792
    helper = SelectivePdfOcr()
    assert helper.recover(page, 3).reason == "local-artifact-unavailable"
    page.render.assert_not_called()
    assert helper.coverage()["ocr_attempted_pages"] == []
    assert helper.coverage()["ocr_omissions"] == {"local-artifact-unavailable": [3]}
    assert helper.coverage()["ocr_performed"] is False


def test_missing_language_never_calls_recognition(monkeypatch):
    monkeypatch.setattr(pdf_ocr.shutil, "which", lambda name: "/local/tesseract")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b"List of available languages:\neng\n"))
    monkeypatch.setattr(pdf_ocr, "_run", run)
    page = Mock()
    page.get_width.return_value = 612
    page.get_height.return_value = 792
    helper = SelectivePdfOcr(OcrOptions(language="fra"))
    assert helper.recover(page, 1).status == "omitted"
    page.render.assert_not_called()
    assert run.call_count == 1
    assert run.call_args.args[0] == ["/local/tesseract", "--list-langs"]


def test_pixel_limit_rejects_before_render_or_artifact_probe(monkeypatch):
    which = Mock()
    monkeypatch.setattr(pdf_ocr.shutil, "which", which)
    page = Mock()
    page.get_width.return_value = 100_000
    page.get_height.return_value = 100_000
    helper = SelectivePdfOcr()
    assert helper.recover(page, 1).reason == "pixel-limit"
    page.render.assert_not_called()
    which.assert_not_called()


def test_render_failure_counts_as_attempt_and_page_limit_preserves_omissions(monkeypatch):
    helper = SelectivePdfOcr(OcrOptions(max_pages=1))
    monkeypatch.setattr(helper, "_available", lambda: True)
    page = Mock()
    page.get_width.return_value = 612
    page.get_height.return_value = 792
    page.render.side_effect = RuntimeError("render failed")
    assert helper.recover(page, 1).status == "failed"
    assert helper.recover(page, 4).reason == "page-limit"
    assert helper.coverage()["ocr_failed_pages"] == [1]
    assert helper.coverage()["ocr_omitted_pages"] == [4]
    assert page.render.call_count == 1


def test_process_timeout_is_failed_never_empty_or_recovered(monkeypatch):
    monkeypatch.setattr(pdf_ocr.shutil, "which", lambda name: "/local/tesseract")

    def run(args, data, timeout):
        if args[-1] == "--list-langs":
            return subprocess.CompletedProcess(args, 0, b"eng\n")
        assert data.startswith(b"P5\n")
        assert 0 < timeout <= 12
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(pdf_ocr, "_run", run)
    helper = SelectivePdfOcr()
    with pdfium.PdfDocument(_pdf([""])) as doc, closing(doc[0]) as page:
        assert helper.recover(page, 1).reason == "time-limit"
    assert helper.coverage()["ocr_attempted_pages"] == [1]
    assert helper.coverage()["ocr_failed_pages"] == [1]
    assert helper.coverage()["ocr_empty_pages"] == []
    assert helper.coverage()["ocr_failures"] == {"time-limit": [1]}


@pytest.mark.parametrize("bad", [{"dpi": 999}, {"max_pixels": 0}, {"document_timeout": float("inf")}, {"language": "../../bad"}])
def test_invalid_ocr_settings_fail_closed(bad):
    with pytest.raises(ValueError):
        OcrOptions(**bad)
