"""Parser-observed source locations and bounded native table/PDF extraction."""

from __future__ import annotations

import io
import zipfile

import pytest

from lightstack.config import ChunkingConfig
from lightstack.ingestion import chunker, parsers
from lightstack.types import Document, DocumentSegment


def test_complete_csv_logical_records_and_exact_ranges(tmp_path):
    path = tmp_path / "records.csv"
    path.write_text(
        'name,value\n"# starts like Markdown\nsecond line",a\n\nlast,tail\n'
        + "".join(f"item{i},value{i}\n" for i in range(150)),
        encoding="utf-8",
    )
    doc = parsers.parse_file(path)
    assert doc.metadata["record_count"] == 154
    assert "item149 | value149" in doc.text
    assert [segment.locator["start_row"] for segment in doc.segments[:3]] == [1, 2, 4]
    assert doc.segments[-1].locator == {
        "kind": "csv",
        "start_row": 154,
        "end_row": 154,
        "start_col": 1,
        "end_col": 2,
    }
    assert "# starts like Markdown\nsecond line" in doc.segments[1].text


def test_csv_full_extraction_limits_and_decode_errors_are_not_partial(tmp_path, monkeypatch):
    path = tmp_path / "bounded.csv"
    path.write_text("a,b\nx,y\nz,q\n", encoding="utf-8")
    monkeypatch.setattr(parsers, "MAX_TABLE_ROWS", 2)
    with pytest.raises(parsers.ParseError, match="exceeds 2 rows"):
        parsers.parse_file(path)
    path.write_bytes(b"col\n\xff\n")
    with pytest.raises(parsers.ParseError, match="UTF-8 records"):
        parsers.parse_file(path)


def test_segment_chunking_keeps_raw_syntax_and_never_merges_across_locations(monkeypatch):
    cfg = ChunkingConfig(size=64, overlap=0, min_size=60)
    monkeypatch.setattr(chunker, "token_count", len)
    doc = Document(
        "d1",
        "source",
        "title",
        "unlocated duplicate text",
        {"locator": {"kind": "page", "page": 999}},
        segments=[
            DocumentSegment("# Heading-looking cell", {"kind": "page", "page": 1}),
            DocumentSegment("!" * 150, {"kind": "page", "page": 2}),
            DocumentSegment("tail", {"kind": "page", "page": 3}),
            DocumentSegment("# invalid locator text", {"kind": "page", "page": 0}),
        ],
    )
    chunks = chunker.chunk_document(doc, cfg)
    assert [item.ordinal for item in chunks] == list(range(len(chunks)))
    assert all(item.doc_id == doc.id for item in chunks)
    assert chunks[0].text == "# Heading-looking cell"
    assert "".join(item.text for item in chunks if item.metadata.get("locator", {}).get("page") == 2) == "!" * 150
    assert any(item.text == "tail" and item.metadata["locator"]["page"] == 3 for item in chunks)
    assert chunks[-1].text == "# invalid locator text"
    assert "locator" not in chunks[-1].metadata
    legacy = Document("d2", "x", "x", "plain text", {"locator": {"kind": "page", "page": 9}})
    assert all("locator" not in item.metadata for item in chunker.chunk_document(legacy, cfg))


def _rewrite_xlsx(path, *, misleading_dimension=False, add_cached_formula=False):
    """Adjust a local fictional fixture without evaluating formulas."""
    output = io.BytesIO()
    with zipfile.ZipFile(path) as original, zipfile.ZipFile(output, "w") as updated:
        for item in original.infolist():
            data = original.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                if misleading_dimension:
                    assert b'<dimension ref="A1:C4"/>' in data
                    data = data.replace(b'<dimension ref="A1:C4"/>', b'<dimension ref="A1:A1"/>')
                if add_cached_formula:
                    assert b"<f>1+2</f><v></v>" in data
                    data = data.replace(b"<f>1+2</f><v></v>", b"<f>1+2</f><v>3</v>")
            updated.writestr(item, data)
    path.write_bytes(output.getvalue())


def test_xlsx_actual_cached_cells_sparse_rows_and_sheet_locations(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "fixture.xlsx"
    wb = openpyxl.Workbook()
    sheet = wb.active
    sheet.title = "Primary"
    sheet["A1"] = "Name"
    sheet["B1"] = "Amount"
    sheet["A3"] = "Fictional third row"
    sheet["C3"] = 12
    sheet["A4"] = "=1+2"
    second = wb.create_sheet("Other sheet")
    second["B2"] = "Secondary"
    second["A3"] = "=3+4"  # no cached value
    wb.save(path)
    wb.close()
    _rewrite_xlsx(path, misleading_dimension=True, add_cached_formula=True)
    doc = parsers.parse_file(path)
    assert doc.metadata["formula_values"] == "cached_only"
    assert doc.metadata["sheet_count"] == 2
    lookup = {(s.locator["sheet"], s.locator["start_row"]): s for s in doc.segments}
    assert ("Primary", 2) not in lookup
    assert lookup["Primary", 3].text == "Fictional third row |  | 12"
    assert lookup["Primary", 3].locator["end_col"] == 3
    assert lookup["Primary", 4].text == "3"
    assert lookup["Other sheet", 2].locator["end_col"] == 2
    assert ("Other sheet", 3) not in lookup
    assert "=1+2" not in doc.text and "=3+4" not in doc.text


def test_xlsx_archive_limit_refuses_before_extraction(tmp_path, monkeypatch):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "tiny.xlsx"
    wb = openpyxl.Workbook()
    wb.active["A1"] = "Fictional"
    wb.save(path)
    wb.close()
    monkeypatch.setattr(parsers, "MAX_WORKBOOK_UNCOMPRESSED_BYTES", 1)
    with pytest.raises(parsers.ParseError, match="archive expansion limit"):
        parsers.parse_file(path)


def _pdf(pages):
    """Generate a tiny local text PDF with real xref offsets; no external renderer."""
    count = len(pages)
    font = 3 + 2 * count
    kids = " ".join(f"{3 + i} 0 R" for i in range(count))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode("ascii"),
    ]
    for i in range(count):
        stream = 3 + count + i
        objects.append(
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
             f" /Resources << /Font << /F1 {font} 0 R >> >> /Contents {stream} 0 R >>").encode("ascii")
        )
    for page in pages:
        content = f"BT /F1 12 Tf 40 700 Td ({page}) Tj ET".encode("ascii") if page else b""
        objects.append(f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return bytes(output)


def test_native_pdf_physical_page_numbers_gaps_and_no_ocr(tmp_path, monkeypatch):
    pytest.importorskip("pypdfium2")
    path = tmp_path / "actual_pages.pdf"
    path.write_bytes(_pdf(["First fictional page", "", "Third fictional page"]))
    doc = parsers.parse_file(path)
    assert doc.metadata["page_count"] == 3
    assert doc.metadata["textless_pages"] == [2]
    assert doc.metadata["ocr_performed"] is False
    assert [segment.locator for segment in doc.segments] == [
        {"kind": "page", "page": 1},
        {"kind": "page", "page": 3},
    ]
    assert "First fictional page" in doc.segments[0].text
    assert "Third fictional page" in doc.segments[1].text
    monkeypatch.setattr(parsers, "MAX_PDF_PAGES", 1)
    with pytest.raises(parsers.ParseError, match="exceeds 1 pages"):
        parsers.parse_file(path)
    path.write_bytes(_pdf([""]))
    with pytest.raises(parsers.ParseError, match="OCR was not performed"):
        parsers.parse_file(path)
