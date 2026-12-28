"""Observed table-header extraction and actual Tantivy relevance isolation."""

from __future__ import annotations

import io
import zipfile

import pytest
import tantivy

from lightstack.ingestion.table_headers import (
    bind_xlsx_header,
    csv_first_record,
    csv_row_header,
    xlsx_declared_tables,
    xlsx_row_header,
)


@pytest.mark.parametrize("header", [[], ["", "Amount"], ["A", "a"], ["4", "5"], ["x" * 129], ["bad\x00"]])
def test_ambiguous_or_incomplete_csv_header_is_not_invented(header):
    assert csv_first_record(header) is None


def test_csv_only_complete_first_record_context_preserves_exact_labels():
    header = csv_first_record(["Customer", "Revenue, net", "Unit\ntext"])
    assert header is not None
    assert header.locator == {"kind": "csv", "start_row": 1, "end_row": 1, "start_col": 1, "end_col": 3}
    assert header.labels == ("Customer", "Revenue, net", "Unit\ntext")
    assert csv_row_header(header, 1, ["A", "B", "C"]) is None
    assert csv_row_header(header, 2, ["A", "B"]) is None
    assert csv_row_header(header, 2, ["A", "B", "C"]) is header


def workbook_archive(*, declared=True, totals=False, mismatch=False, external=False, overlapping=False, invalid_count=False, nested=False):
    """An actual minimal OOXML worksheet/table package (no temporary XML writer)."""
    out = io.BytesIO()
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    relns = "http://schemas.openxmlformats.org/package/2006/relationships"
    ridns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    sheet = f'<worksheet xmlns="{ns}" xmlns:r="{ridns}"><sheetData/><tableParts count="1"><tablePart r:id="rId1"/></tableParts></worksheet>'
    mode = ' TargetMode="External"' if external else ''
    rel = f'<Relationships xmlns="{relns}"><Relationship Type="{ridns}/table" Target="/xl/tables/table1.xml" Id="rId1"{mode}/></Relationships>'
    labels = "Mismatched" if mismatch else "Revenue"
    table = f'<table xmlns="{ns}" name="Table" displayName="Table" ref="B2:C5" headerRowCount="1" totalsRowCount="{int(totals)}"><tableColumns count="2"><tableColumn id="1" name="{labels}"/><tableColumn id="2" name="Customer"/></tableColumns></table>'
    if overlapping:
        sheet = sheet.replace('count="1"', 'count="2"').replace("</tableParts>", '<tablePart r:id="rId2"/></tableParts>')
        rel = rel.replace("</Relationships>", f'<Relationship Type="{ridns}/table" Target="/xl/tables/table2.xml" Id="rId2"/></Relationships>')
    if invalid_count:
        sheet = sheet.replace('count="1"', 'count="9"')
    if nested:
        sheet = sheet.replace("<tableParts", "<extension><tableParts").replace("</tableParts>", "</tableParts></extension>")
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", sheet if declared else sheet.replace('<tablePart r:id="rId1"/>', ""))
        archive.writestr("xl/worksheets/_rels/sheet1.xml.rels", rel)
        archive.writestr("xl/tables/table1.xml", table)
        if overlapping:
            archive.writestr("xl/tables/table2.xml", table.replace("B2:C5", "B3:C6"))
    out.seek(0)
    return zipfile.ZipFile(out)


def test_declared_table_exact_header_only_no_totals_or_mixed_rows():
    with workbook_archive(totals=True) as archive:
        tables = xlsx_declared_tables(archive, "xl/worksheets/sheet1.xml", "Quarter")
    assert len(tables) == 1
    table = tables[0]
    assert bind_xlsx_header(table, 1, ["", "Revenue", "Customer"]) is None
    header = bind_xlsx_header(table, 2, ["", "Revenue", "Customer"])
    assert header.locator == {"kind": "sheet", "sheet": "Quarter", "start_row": 2, "end_row": 2, "start_col": 2, "end_col": 3}
    headers = {table: header}
    assert xlsx_row_header(tables, headers, 3, [None, 123, "Acme"]) is header
    assert xlsx_row_header(tables, headers, 3, ["outside", 123, "Acme"]) is None
    assert xlsx_row_header(tables, headers, 5, [None, 999, "TOTAL"]) is None
    assert xlsx_row_header(tables, headers, 2, [None, "Revenue", "Customer"]) is None
    assert xlsx_row_header(tables, headers, 3, [None, 123]) is None


@pytest.mark.parametrize("options", [
    {"declared": False}, {"external": True}, {"overlapping": True},
    {"invalid_count": True}, {"nested": True},
])
def test_no_explicit_unambiguous_local_table_relationship_no_header(options):
    with workbook_archive(**options) as archive:
        assert xlsx_declared_tables(archive, "xl/worksheets/sheet1.xml", "Quarter") == ()


def test_table_column_declaration_must_match_observed_header_cells():
    with workbook_archive(mismatch=True) as archive:
        table = xlsx_declared_tables(archive, "xl/worksheets/sheet1.xml", "Quarter")[0]
    assert bind_xlsx_header(table, 2, [None, "Revenue", "Customer"]) is None


def test_actual_openpyxl_declared_table_roundtrip(tmp_path):
    from openpyxl import Workbook, load_workbook
    from openpyxl.worksheet.table import Table

    path = tmp_path / "table.xlsx"
    source = Workbook()
    sheet = source.active
    sheet.title = "Quarter"
    sheet.append([None, "Revenue", "Customer"])
    sheet.append([None, 12500, "Acme"])
    sheet.add_table(Table(displayName="Observed", ref="B1:C2"))
    source.save(path)
    source.close()
    workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        sheet = workbook["Quarter"]
        tables = xlsx_declared_tables(workbook._archive, sheet._worksheet_path, sheet.title)
        assert len(tables) == 1
        rows = iter(sheet.iter_rows(values_only=True))
        header = bind_xlsx_header(tables[0], 1, list(next(rows)))
        assert header is not None
        assert xlsx_row_header(tables, {tables[0]: header}, 2, list(next(rows))) is header
    finally:
        workbook.close()


def test_actual_tantivy_header_only_query_retrieves_row_once():
    header = csv_first_record(["Customer", "Revenue"])
    assert header is not None
    b = tantivy.SchemaBuilder()
    b.add_text_field("id", stored=True, tokenizer_name="raw")
    b.add_text_field("body", stored=True)
    b.add_text_field("header_search")
    schema = b.build()
    index = tantivy.Index(schema)
    writer = index.writer()
    writer.add_document(tantivy.Document(id=["header"], body=["Customer | Revenue"]))
    writer.add_document(tantivy.Document(id=["row"], body=["Acme | 12500"], header_search=[header.search_text]))
    writer.add_document(tantivy.Document(id=["noise"], body=["Acme | unrelated"]))
    writer.commit()
    writer.wait_merging_threads()
    index.reload()
    searcher = index.searcher()

    def read(fields, query):
        return [
            searcher.doc(address).to_dict()
            for _, address in searcher.search(index.parse_query(query, fields), 10).hits
        ]

    assert [item["id"][0] for item in read(["body"], "Revenue")] == ["header"]
    results = read(["body", "header_search"], "Revenue")
    assert {item["id"][0] for item in results} == {"header", "row"}
    row = next(item for item in results if item["id"] == ["row"])
    assert row == {"id": ["row"], "body": ["Acme | 12500"]}


def test_native_parsers_opt_in_preserve_original_rows(tmp_path):
    from openpyxl import Workbook
    from openpyxl.worksheet.table import Table

    from lightstack.ingestion.parsers import parse_file
    from lightstack.pipeline import _document_content_hash

    csv = tmp_path / "records.csv"
    csv.write_text("Customer,Revenue\nAcme,12500\nBeta,18000\n", encoding="utf8")
    native, enhanced = parse_file(csv), parse_file(csv, table_headers=True)
    assert native.text == enhanced.text
    assert [(s.text, s.locator) for s in native.segments] == [(s.text, s.locator) for s in enhanced.segments]
    assert all(s.header_context is None for s in native.segments)
    assert enhanced.segments[0].header_context is None
    assert enhanced.segments[1].header_context.labels == ("Customer", "Revenue")
    assert _document_content_hash(native) != _document_content_hash(enhanced)

    xlsx = tmp_path / "book.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Quarter"
    ws.append(["Customer", "Revenue"])
    ws.append(["Acme", 12500])
    ws.add_table(Table(displayName="RevenueTable", ref="A1:B2"))
    wb.save(xlsx)
    wb.close()
    native, enhanced = parse_file(xlsx), parse_file(xlsx, table_headers=True)
    assert native.text == enhanced.text
    assert [(s.text, s.locator) for s in native.segments] == [(s.text, s.locator) for s in enhanced.segments]
    assert enhanced.segments[1].header_context.labels == ("Customer", "Revenue")
    assert enhanced.segments[1].header_context.locator == native.segments[0].locator


def test_real_table_profile_header_search_preserves_raw_evidence_and_filter_scope(app_config, tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.metadata_filters import MetadataFilter
    from lightstack.retrieval.lexical_rag import search_chunks
    from lightstack.service import LightStack
    from lightstack.stores.lexical import TABLE_PROFILE

    target = tmp_path / "a.csv"
    target.write_text("Customer,Revenue\nAcme,12500\n", encoding="utf8")
    noise = tmp_path / "b.csv"
    noise.write_text("Customer,Employees\nAcme,50\n", encoding="utf8")
    app_config.index.lexical_profile = TABLE_PROFILE
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([target, noise], with_graph=False).indexed == 2
    result = search_chunks(svc.lexical, "Acme Revenue", top_k=10)
    data = [item for item in result if item.text.startswith("Acme")]
    assert data[0].text == "Acme | 12500"
    assert "Revenue" not in data[0].text and data[0].locator["start_row"] == 2
    # Exact raw header remains independently retrievable, not copied into row evidence.
    assert any(item.text == "Customer | Revenue" and item.locator["start_row"] == 1 for item in result)
    rows = svc.lexical.search("Revenue", kind="chunk", top_k=10, metadata_filter=MetadataFilter(doc_ids=[data[0].doc_id]))
    assert all(row["doc_id"] == data[0].doc_id for row in rows)
    assert any(row["text"] == "Acme | 12500" for row in rows)
    index = svc.lexical._open()
    hits = index.searcher().search(tantivy.Query.term_query(index.schema, "id", data[0].chunk_id), 1).hits
    stored = index.searcher().doc(hits[0][1]).to_dict()
    assert stored["body"] == ["Acme | 12500"] and "header_search" not in stored
    assert '"method": "csv-first-record"' in stored["header_meta"][0]
