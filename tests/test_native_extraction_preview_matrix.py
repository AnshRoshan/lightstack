"""Cross-format acceptance based on independently authored physical locations.

This synthetic matrix exercises actual native parsing and staged-preview
entry points; it does not treat parser-computed locators as ground truth.
"""
from __future__ import annotations

import asyncio
from io import BytesIO

import pytest
from test_pdf_native_layout_inspection import _authored_pdf
from test_precise_ingestion_locations import _pdf

from lightstack.config import AppConfig
from lightstack.ingestion.parsers import parse_file
from lightstack.provenance import normalize_locator
from lightstack.web.upload_preview import preview_staged_upload
from lightstack.web.upload_staging import UploadStaging


def _record(kind, row, columns, sheet=None):
    locator = {"kind": kind, "start_row": row, "end_row": row, "start_col": 1, "end_col": columns}
    if sheet is not None:
        locator["sheet"] = sheet
    return locator


def _case(name):
    # Expected labels are authored here, not extracted from PDF, table or
    # Office producers after serialization. Each marker and full canonical
    # locator is independently required at both entry points.
    if name == "rotated.pdf":
        labels = [
            (marker, {"kind": "page", "page": page})
            for page in (1, 2)
            for marker in ("NET PAID", "NET DUE", "ROW 042", "USD 867")
        ]
        return _authored_pdf(), labels
    if name == "gaps.pdf":
        return _pdf(["ORCHID71", "", "VIOLET72"]), [
            ("ORCHID71", {"kind": "page", "page": 1}),
            ("VIOLET72", {"kind": "page", "page": 3}),
        ]
    if name == "logical.csv":
        return b'name,value\n"LOT23\ncontinued",7\n\nLOT25,9\n', [
            ("name", _record("csv", 1, 2)),
            ("LOT23", _record("csv", 2, 2)),
            ("continued", _record("csv", 2, 2)),
            ("LOT25", _record("csv", 4, 2)),
        ]
    output = BytesIO()
    if name == "sheets.xlsx":
        openpyxl = pytest.importorskip("openpyxl")
        wb = openpyxl.Workbook()
        wb.active.title = "North"
        wb.active["A1"], wb.active["C3"] = "BATCH31", "BATCH33"
        other = wb.create_sheet("South")
        other["C3"] = "BATCH93"
        wb.save(output)
        return output.getvalue(), [
            ("BATCH31", _record("sheet", 1, 1, "North")),
            ("BATCH33", _record("sheet", 3, 3, "North")),
            ("BATCH93", _record("sheet", 3, 3, "South")),
        ]
    if name == "sections.docx":
        docx = pytest.importorskip("docx")
        doc = docx.Document()
        doc.add_paragraph("UNLOCATED10")
        doc.add_heading("Maintenance", 1)
        doc.add_paragraph("SCOPE11")
        doc.add_heading("Checklist", 2)
        doc.add_paragraph("CHECK12")
        doc.add_heading("Appendix", 1)
        doc.add_paragraph("APPEND13")
        doc.save(output)
        return output.getvalue(), [
            ("UNLOCATED10", None),
            ("SCOPE11", {"kind": "section", "section": "Maintenance"}),
            ("CHECK12", {"kind": "section", "section": "Maintenance > Checklist"}),
            ("APPEND13", {"kind": "section", "section": "Appendix"}),
        ]
    if name == "deck.pptx":
        pptx = pytest.importorskip("pptx")
        from pptx.util import Inches
        deck = pptx.Presentation()
        for marker in ("SLIDE51", "", "SLIDE53"):
            slide = deck.slides.add_slide(deck.slide_layouts[6])
            if marker:
                slide.shapes.add_textbox(Inches(1), Inches(1), Inches(2), Inches(1)).text = marker
        deck.save(output)
        return output.getvalue(), [
            ("SLIDE51", {"kind": "slide", "slide": 1}),
            ("SLIDE53", {"kind": "slide", "slide": 3}),
        ]
    raise AssertionError("unknown fixture")


@pytest.mark.parametrize("name", [
    "rotated.pdf", "gaps.pdf", "logical.csv", "sheets.xlsx", "sections.docx", "deck.pptx",
])
def test_authored_markers_have_exact_native_and_preview_locations(tmp_path, name):
    data, labels = _case(name)
    original = tmp_path / name
    original.write_bytes(data)
    direct = parse_file(original, offline=True)

    cfg = AppConfig(mode="local")
    cfg.runtime.offline = True
    cfg.chunking.size, cfg.chunking.overlap, cfg.chunking.min_size = 128, 0, 0
    cfg = cfg.resolve_providers()

    staging = UploadStaging(tmp_path / "staging", max_file_bytes=100_000, max_total_bytes=200_000, max_files=1)
    try:
        async def body():
            yield data

        upload = asyncio.run(staging.stage(name, body(), len(data)))
        with staging.claim([upload.token]) as batch:
            preview = preview_staged_upload(batch[0], cfg)
        assert not preview["indexed"] and preview["scope"] == "parse-and-chunk-only"
        assert preview["sample_count"] == preview["chunks"] <= 8
        assert not any(sample["excerpt_truncated"] for sample in preview["samples"])

        coverage = preview["coverage"]
        if name in ("rotated.pdf", "gaps.pdf"):
            # A blank physical page is a known text gap, not renumbered.
            gap = int(name == "gaps.pdf")
            assert coverage == {
                "known_partial": bool(gap), "method": "pdf-native", "page_count": 2 + gap,
                "textless_pages": gap, "ocr_performed": False,
            }
        elif name == "deck.pptx":
            assert coverage["slide_count"] == 3 and coverage["textless_slides"] == 1
            assert coverage["known_partial"] is True
        elif name == "sections.docx":
            assert coverage["unlocated_sections"] == 1
            assert coverage["known_partial"] is False
        else:
            assert coverage == {"known_partial": None, "method": None}

        expected_locators = [loc for _, loc in labels]
        native_rows = [(seg.text, normalize_locator(seg.locator)) for seg in direct.segments]
        preview_rows = [(sample["excerpt"], sample["locator"]) for sample in preview["samples"]]
        for rows in (native_rows, preview_rows):
            assert all(loc in expected_locators for _, loc in rows)
            for marker in {marker for marker, _ in labels}:
                expected = [loc for text, loc in labels if text == marker]
                actual = [loc for text, loc in rows if marker in text]
                assert len(actual) == len(expected)
                assert all(loc in actual for loc in expected)
        assert preview["located_chunks"] == sum(loc is not None for _, loc in preview_rows)
        assert preview["unlocated_chunks"] == sum(loc is None for _, loc in preview_rows)
        assert staging.list() == [upload.public()]
        assert original.read_bytes() == data
    finally:
        staging.close()
