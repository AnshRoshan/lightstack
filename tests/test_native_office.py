"""Native Office files preserve observed section and slide locations without rendering."""

from __future__ import annotations

from io import BytesIO

import pytest

docx = pytest.importorskip("docx")
pptx = pytest.importorskip("pptx")

from lightstack.config import ChunkingConfig  # noqa: E402
from lightstack.ingestion import native_office  # noqa: E402
from lightstack.ingestion.chunker import chunk_document  # noqa: E402
from lightstack.ingestion.parsers import ParseError, parse_file  # noqa: E402
from lightstack.provenance import normalize_locator  # noqa: E402


def test_word_sections_preamble_nested_headings_and_merged_table(tmp_path):
    path = tmp_path / "document.docx"
    source = docx.Document()
    source.add_paragraph("preamble without heading")
    source.add_heading("Policy", 1)
    source.add_paragraph("first policy section")
    source.add_heading("Details", 2)
    table = source.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(1, 0)).text = "Merged origin"
    table.cell(0, 1).text = "first row"
    table.cell(1, 1).text = "second row"
    source.add_paragraph("following table")
    source.add_heading("Appendix", 1)
    source.add_paragraph("appendix text")
    source.save(path)
    result = parse_file(path)
    assert [normalize_locator(seg.locator) for seg in result.segments] == [
        None,
        {"kind": "section", "section": "Policy"},
        {"kind": "section", "section": "Policy > Details"},
        {"kind": "section", "section": "Appendix"},
    ]
    details = result.segments[2].text
    assert details.count("Merged origin") == 1
    assert details.index("first row") < details.index("second row") < details.index("following table")
    assert result.metadata["ocr_performed"] is False
    assert result.metadata["unlocated_sections"] == 1
    chunks = chunk_document(result, ChunkingConfig(size=128, overlap=0, min_size=1))
    assert all(chunk.metadata.get("locator", {}).get("kind") != "page" for chunk in chunks)
    assert any(chunk.metadata.get("locator") == {"kind": "section", "section": "Policy > Details"} for chunk in chunks)


def test_word_duplicate_heading_has_no_precise_locator_and_headers_are_declared(tmp_path):
    path = tmp_path / "duplicates.docx"
    source = docx.Document()
    source.sections[0].header.paragraphs[0].text = "not in body extraction"
    for text in ("first", "second"):
        source.add_heading("Same", 1)
        source.add_paragraph(text)
    source.save(path)
    result = parse_file(path)
    assert all(not segment.locator for segment in result.segments)
    assert result.metadata["unlocated_sections"] == 2
    assert result.metadata["unsupported_content"] == ["notes-comments-or-headers"]
    assert "not in body extraction" not in result.text


def test_presentation_uses_physical_order_and_keeps_blank_slide_gap(tmp_path):
    from pptx.util import Inches

    path = tmp_path / "deck.pptx"
    source = pptx.Presentation()
    for content in ("first", "", "third"):
        slide = source.slides.add_slide(source.slide_layouts[6])
        if content:
            text = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(2), Inches(1))
            text.text = content
    # Presentation order differs from part filename order after reordering.
    entries = source.slides._sldIdLst
    entries.insert(0, entries[-1])
    source.save(path)
    result = parse_file(path)
    assert [segment.text for segment in result.segments] == ["third", "first"]
    assert [segment.locator for segment in result.segments] == [
        {"kind": "slide", "slide": 1}, {"kind": "slide", "slide": 2},
    ]
    assert result.metadata["slide_count"] == 3
    assert result.metadata["textless_slides"] == [3]
    assert result.metadata["unsupported_content"] == []


def test_presentation_table_and_picture_are_explicitly_partial(tmp_path):
    from PIL import Image
    from pptx.util import Inches

    path = tmp_path / "picture.pptx"
    source = pptx.Presentation()
    slide = source.slides.add_slide(source.slide_layouts[6])
    table = slide.shapes.add_table(2, 2, Inches(0), Inches(0), Inches(4), Inches(2)).table
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(0, 0).text = "merged"
    table.cell(1, 0).text = "left"
    table.cell(1, 1).text = "right"
    image = BytesIO()
    Image.new("RGB", (10, 10)).save(image, format="PNG")
    image.seek(0)
    slide.shapes.add_picture(image, Inches(0), Inches(3))
    source.save(path)
    result = parse_file(path)
    assert result.segments[0].locator == {"kind": "slide", "slide": 1}
    assert result.segments[0].text == "merged\nleft | right"
    assert result.metadata["unsupported_content"] == ["non-text-slide-shapes"]


@pytest.mark.parametrize("ext", [".docx", ".pptx"])
def test_invalid_office_archive_is_rejected(tmp_path, ext):
    path = tmp_path / ("bad" + ext)
    path.write_bytes(b"not Office")
    with pytest.raises(ParseError, match="invalid Office archive"):
        parse_file(path)


def test_archive_and_text_budget_fail_closed(tmp_path, monkeypatch):
    path = tmp_path / "limited.docx"
    source = docx.Document()
    source.add_paragraph("sample")
    source.save(path)
    monkeypatch.setattr(native_office, "MAX_OFFICE_MEMBERS", 1)
    with pytest.raises(ParseError, match="archive expansion"):
        parse_file(path)
    monkeypatch.setattr(native_office, "MAX_OFFICE_MEMBERS", 10_000)
    monkeypatch.setattr(native_office, "MAX_OFFICE_CHARS", 2)
    with pytest.raises(ParseError, match="block or text"):
        parse_file(path)


def test_empty_presentation_is_not_reported_as_success(tmp_path):
    path = tmp_path / "empty.pptx"
    source = pptx.Presentation()
    source.slides.add_slide(source.slide_layouts[6])
    source.save(path)
    with pytest.raises(ParseError, match="OCR was not performed"):
        parse_file(path)
