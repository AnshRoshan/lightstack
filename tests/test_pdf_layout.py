"""Bounded raster-only word evidence, including real rotated PDFium/Tesseract."""
from __future__ import annotations

import math
from contextlib import closing

import pypdfium2 as pdfium
import pytest
from test_selective_pdf_ocr import mixed_pdf

from lightstack.ingestion import pdf_ocr
from lightstack.ingestion.pdf_layout import MAX_TSV_BYTES, parse_tesseract_tsv

HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
PAGE = "1\t1\t0\t0\t0\t0\t0\t0\t120\t80\t-1\t\n"
BLOCK = "2\t1\t1\t0\t0\t0\t10\t5\t100\t65\t-1\t\n"
PAR = "3\t1\t1\t1\t0\t0\t10\t5\t100\t65\t-1\t\n"
LINE = "4\t1\t1\t1\t1\t0\t10\t5\t100\t15\t-1\t\n"
WORD = "5\t1\t1\t1\t1\t1\t10\t5\t30\t15\t96.123456\tREFUND\n"
WORD2 = "5\t1\t1\t1\t1\t2\t45\t5\t20\t15\t95.25\t30\n"
VALID = HEADER + PAGE + BLOCK + PAR + LINE + WORD + WORD2
GEOMETRY = {"physical_page": 4, "width": 120, "height": 80, "pdf_rotation": 90, "dpi": 220}


def test_exact_raster_boxes_no_pdf_coordinates_or_confidence():
    result = parse_tesseract_tsv(VALID.encode(), **GEOMETRY)
    assert result.engine_text() == "REFUND 30"
    assert result.physical_page == 4
    assert result.words[0].pixel_box == (10, 5, 40, 20)
    data = result.as_dict()
    assert data["raster"] == {
        "width": 120, "height": 80, "pdf_rotation": 90, "dpi": 220,
        "box_convention": "zero-based-top-left-half-open-pixels",
    }
    assert data["words"][0] == {
        "text": "REFUND", "engine_line": [1, 1, 1], "engine_word": 1,
        "pixel_box": [10, 5, 40, 20],
    }
    assert "confidence" not in repr(data).lower()


def test_no_words_is_empty_recognition_not_proof_empty_page():
    layout = parse_tesseract_tsv((HEADER + PAGE).encode(), **GEOMETRY)
    assert layout.words == () and layout.engine_text() == ""


@pytest.mark.parametrize("data", [
    b"", b"\xff", b"x" * (MAX_TSV_BYTES + 1),
    (HEADER + BLOCK).encode(),
    VALID.replace("level\t", "type\t", 1).encode(),
    VALID.replace(PAGE, PAGE.replace("\t120\t80\t", "\t121\t80\t")).encode(),
    VALID.replace(WORD, WORD.replace("\t1\t1\t1\t1\t1\t10", "\t2\t1\t1\t1\t1\t10")).encode(),
    VALID.replace(WORD, WORD.replace("\t10\t5\t30\t15\t", "\t110\t5\t30\t15\t")).encode(),
    VALID.replace(WORD, WORD.replace("\t10\t5\t30\t15\t", "\t-1\t5\t30\t15\t")).encode(),
    VALID.replace(WORD, WORD.replace("\t10\t5\t30\t15\t", "\t10\t5\t0\t15\t")).encode(),
    VALID.replace(WORD, WORD.replace("\t10\t5\t30\t15\t", "\t10\t5\t30\t100\t")).encode(),
    VALID.replace(WORD, WORD.replace("96.123456", "NaN")).encode(),
    VALID.replace(WORD, WORD.replace("96.123456", "100.1")).encode(),
    VALID.replace(WORD, WORD.replace("REFUND", "REFUND\textra")).encode(),
    VALID.replace(WORD, WORD.replace("REFUND", "REFUND\x00")).encode(),
    VALID.replace(WORD, WORD.replace("REFUND", "")).encode(),
    VALID.replace(LINE, "").encode(),
    (VALID + WORD).encode(),
    (VALID + PAGE).encode(),
])
def test_malformed_or_partial_layout_is_rejected(data):
    with pytest.raises(ValueError):
        parse_tesseract_tsv(data, **GEOMETRY)


@pytest.mark.parametrize("update", [
    {"physical_page": 0}, {"physical_page": True}, {"width": 0},
    {"width": 20_000_000}, {"height": True}, {"pdf_rotation": 45}, {"dpi": 0},
])
def test_invalid_raster_geometry_is_rejected(update):
    with pytest.raises(ValueError):
        parse_tesseract_tsv(VALID.encode(), **(GEOMETRY | update))


@pytest.mark.parametrize("rotation", [0, 90])
def test_real_local_tsv_on_exact_rendered_pdf_page(rotation):
    tool = pdf_ocr.shutil.which("tesseract")
    if not tool:
        pytest.skip("local Tesseract not installed")
    langs = pdf_ocr._run([tool, "--list-langs"], None, 12)
    if langs.returncode != 0 or b"eng" not in langs.stdout.splitlines():
        pytest.skip("local English traineddata unavailable")
    scale = 220 / 72
    with pdfium.PdfDocument(mixed_pdf()) as document, closing(document[1]) as page:
        page.set_rotation(rotation)
        with closing(page.get_textpage()) as native:
            assert not native.get_text_bounded().strip()
        with closing(page.render(scale=scale, grayscale=True, may_draw_forms=False,
                                 draw_annots=False, limit_image_cache=True)) as raster:
            width, height = raster.width, raster.height
            assert (width, height) == tuple(math.ceil(x * scale) for x in page.get_size())
            assert raster.n_channels == 1 and width * height <= 8_000_000
            pixels = raster.to_numpy().tobytes(order="C")
            assert len(pixels) == width * height
        observed_rotation = page.get_rotation()
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    result = pdf_ocr._run([tool, "stdin", "stdout", "--dpi", "220", "-l", "eng",
                           "--psm", "3", "tsv"], header + pixels, 12)
    assert result.returncode == 0
    layout = parse_tesseract_tsv(result.stdout, physical_page=2, width=width,
                                 height=height, pdf_rotation=observed_rotation, dpi=220)
    assert layout.engine_text() == "SCANNED INVOICE 4821"
    assert layout.pdf_rotation == rotation
    for word in layout.words:
        left, top, right, bottom = word.pixel_box
        assert 0 <= left < right <= width and 0 <= top < bottom <= height
        # Verify each observed word region actually contains black source pixels.
        assert min(pixels[y * width + x] for y in range(top, bottom)
                   for x in range(left, right)) < 100
        assert (right - left > bottom - top) == (rotation == 0)
