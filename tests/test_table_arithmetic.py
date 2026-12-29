"""Deterministic offline table arithmetic and owner-only CLI boundaries."""

import hashlib
import json
import zipfile
from datetime import date

import pytest
from openpyxl import Workbook
from typer.testing import CliRunner

from lightstack import cli, config, service, tables
from lightstack.tables import TableError, table_stat


def _csv(tmp_path, content):
    path = tmp_path / "local.csv"
    path.write_text(content, encoding="utf-8")
    return path


def _xlsx(tmp_path, cells):
    path = tmp_path / "local.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Exact"
    for row in cells:
        sheet.append(row)
    workbook.save(path)
    workbook.close()
    return path


@pytest.mark.parametrize(("operation", "expected"), [
    ("COUNT", "3"), ("SUM", "0.3"), ("MIN", "-0.1"), ("MAX", "0.3"), ("AVG", "0.1"),
])
def test_csv_decimal_exact_value_and_ranges(tmp_path, operation, expected):
    path = _csv(tmp_path, 'Name,Amount\n"first\nmultiline",0.1\nmissing,\nthird,0.3\nfourth,-0.1\n')
    result = table_stat(path, column="Amount", operation=operation)
    assert result["value"] == expected and result["value_kind"] == "decimal"
    assert result["table_range"] == "A1:B5"
    assert result["header_cell"] == "B1"
    assert result["participating_ranges"] == ["B2", "B4:B5"]
    assert (result["row_count"], result["numeric_count"], result["blank_count"]) == (4, 3, 1)
    assert result["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_exact_repeating_avg_and_empty_count(tmp_path):
    path = _csv(tmp_path, "Amount\n1\n0\n0\n")
    result = table_stat(path, column="Amount", operation="AVG")
    assert (result["value_kind"], result["value"]) == ("rational", "1/3")
    path.write_text("Amount\n\"\"\n", encoding="utf-8")
    assert table_stat(path, column="Amount", operation="COUNT")["value"] == "0"
    with pytest.raises(TableError, match="no numeric data"):
        table_stat(path, column="Amount", operation="SUM")


@pytest.mark.parametrize("bad", [
    "00123", "1 USD", "2 EUR", "$2", "€3", "5%", "NaN", "Infinity", "true",
    "2025-01-01", "=2+2", "1e100", "1,234", " 23", "+3",
])
def test_csv_refuses_ambiguous_values_even_for_count(tmp_path, bad):
    path = _csv(tmp_path, f'Amount\n1\n"{bad}"\n')
    with pytest.raises(TableError):
        table_stat(path, column="Amount", operation="COUNT")


@pytest.mark.parametrize(("content", "column"), [
    ("Amount,amount\n1,2\n", "Amount"),
    ("Amount,\n1,2\n", "Amount"),
    ("Amount,Other\n1\n", "Amount"),
    ("Amount\n1\n", "amount"),
    ("Amount\n1\n", "other"),
])
def test_csv_refuses_unknown_or_ambiguous_schema(tmp_path, content, column):
    with pytest.raises(TableError):
        table_stat(_csv(tmp_path, content), column=column, operation="SUM")


def test_csv_selected_range_can_start_after_first_record(tmp_path):
    path = _csv(tmp_path, "note,old\nName,Amount\na,2\nb,3\n")
    result = table_stat(path, column="Amount", operation="SUM", cell_range="A2:B4")
    assert result["value"] == "5" and result["header_cell"] == "B2"
    assert result["participating_ranges"] == ["B3:B4"]


def test_xlsx_raw_numeric_precision_is_not_converted_through_float(tmp_path):
    path = _xlsx(tmp_path, [["Other", "Amount"], ["a", 0.1], ["b", 0.2]])
    # Patch fixture XML to contain a raw decimal value beyond binary floating
    # precision. Computation must see exact decimal spelling and snapshot hash.
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    sheet = "xl/worksheets/sheet1.xml"
    assert b"<v>0.1</v>" in members[sheet]
    members[sheet] = members[sheet].replace(b"<v>0.1</v>", b"<v>0.100000000000000000001</v>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
    result = table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="A1:B3")
    assert result["value"] == "0.300000000000000000001"
    assert result["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["sheet"] == "Exact" and result["participating_ranges"] == ["B2:B3"]


@pytest.mark.parametrize("bad", [True, date(2025, 1, 1), "=1+1", "0012", "1 USD", "#DIV/0!"])
def test_xlsx_unsupported_type_or_formula_refused(tmp_path, bad):
    path = _xlsx(tmp_path, [["Amount"], [bad], [2]])
    with pytest.raises(TableError):
        table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="A1:A3")


@pytest.mark.parametrize("fmt", ["0%", '"USD" 0.00', '"EUR" 0.00', "0000", "0.00E+00"])
def test_xlsx_unsupported_style_units_or_identifier_refused(tmp_path, fmt):
    book = Workbook()
    book.active.title = "Exact"
    book.active.append(["Amount"])
    book.active.append([1.2])
    book.active["A2"].number_format = fmt
    path = tmp_path / "local.xlsx"
    book.save(path)
    book.close()
    with pytest.raises(TableError):
        table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="A1:A2")


def test_ranges_and_sheet_are_explicit_and_bounded(tmp_path):
    path = _xlsx(tmp_path, [["Amount"], [4]])
    for kwargs in (
        {}, {"sheet": "Exact"}, {"cell_range": "A1:A2"}, {"sheet": "Other", "cell_range": "A1:A2"},
        {"sheet": "Exact", "cell_range": "A1:A1000000"},
        {"sheet": "Exact", "cell_range": "A1:XFD2"},
    ):
        with pytest.raises(TableError):
            table_stat(path, column="Amount", operation="SUM", **kwargs)


def test_snapshot_limits_and_symlink_refusal(tmp_path, monkeypatch):
    path = _csv(tmp_path, "Amount\n1\n")
    link = tmp_path / "link.csv"
    link.symlink_to(path)
    with pytest.raises(TableError, match="regular file"):
        table_stat(link, column="Amount", operation="SUM")
    monkeypatch.setattr(tables, "MAX_TABLE_BYTES", 1)
    with pytest.raises(TableError, match="size limit"):
        table_stat(path, column="Amount", operation="SUM")


@pytest.mark.parametrize("kind", ["hidden_row", "hidden_column", "merged"])
def test_xlsx_hidden_or_merged_selection_is_not_silently_aggregated(tmp_path, kind):
    book = Workbook()
    sheet = book.active
    sheet.title = "Exact"
    sheet.append(["Amount", "Other"])
    sheet.append([2, 3])
    sheet.append([4, 5])
    if kind == "hidden_row":
        sheet.row_dimensions[3].hidden = True
    elif kind == "hidden_column":
        sheet.column_dimensions["B"].hidden = True
    else:
        sheet.merge_cells("A2:A3")
    path = tmp_path / "local.xlsx"
    book.save(path)
    book.close()
    with pytest.raises(TableError, match=r"hidden|merged"):
        table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="A1:B3")


def test_xlsx_xml_declaration_refused_before_any_openpyxl_parse(tmp_path, monkeypatch):
    path = tmp_path / "malicious.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", '<!DOCTYPE a [<!ENTITY x "text">]><a>&x;</a>')
    import openpyxl

    def forbidden(*args, **kwargs):
        pytest.fail("unsafe XML cannot reach workbook loading")

    monkeypatch.setattr(openpyxl, "load_workbook", forbidden)
    with pytest.raises(TableError, match="declarations"):
        table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="A1:A2")


def test_cli_table_stat_is_json_and_never_initializes_model_config_or_service(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("local table arithmetic cannot initialize model, config or service")

    monkeypatch.setattr(cli, "_service", forbidden)
    monkeypatch.setattr(config, "load_config", forbidden)
    monkeypatch.setattr(service, "LightStack", forbidden)
    path = _csv(tmp_path, "[bold]Value[/bold]\n0.1\n0.2\n")
    args = ["--config", "missing.yaml", "table-stat", str(path), "--column", "[bold]Value[/bold]", "--operation", "SUM"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["value"] == "0.3"
    assert json.loads(result.stdout)["column"] == "[bold]Value[/bold]"
    bad = CliRunner().invoke(cli.app, [*args[:-3], "unknown", "--operation", "SUM"])
    assert bad.exit_code == 2 and not bad.stdout and "header" in bad.stderr


@pytest.mark.parametrize("label", ["EUR", "unknown", "", "N/A", "ZZZ", "USD/EUR"])
def test_csv_refuses_mixed_or_unknown_explicit_unit_labels(tmp_path, label):
    path = _csv(tmp_path, f"Amount,Currency\n1,USD\n2,{label}\n")
    with pytest.raises(TableError, match=r"mixed|unknown|unsupported"):
        table_stat(path, column="Amount", operation="SUM")


def test_homogeneous_unit_is_preserved_without_unit_inference(tmp_path):
    path = _csv(tmp_path, "Amount,Currency\n1,USD\n2,USD\n")
    result = table_stat(path, column="Amount", operation="SUM")
    assert result["declared_unit"] == {"column": "Currency", "header_cell": "B1", "label": "USD", "participating_ranges": ["B2:B3"]}
    assert result["value"] == "3"


def test_xlsx_unit_labels_must_be_uniform(tmp_path):
    path = _xlsx(tmp_path, [["Amount", "UOM"], [1, "kg"], [2, "g"]])
    with pytest.raises(TableError, match="mixed"):
        table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="A1:B3")


def test_xlsx_cached_formula_is_refused_without_reading_cached_value(tmp_path):
    path = _xlsx(tmp_path, [["Amount"], ["=1+1"], [2]])
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    sheet = "xl/worksheets/sheet1.xml"
    assert b"<f>1+1</f><v></v>" in members[sheet]
    members[sheet] = members[sheet].replace(b"<f>1+1</f><v></v>", b"<f>1+1</f><v>2</v>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
    with pytest.raises(TableError, match="formula"):
        table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="A1:A3")


@pytest.mark.parametrize("kind", ["array", "dataTable", "shared"])
def test_xlsx_cli_refuses_declared_formula_footprint_from_unselected_column(tmp_path, kind):
    # Owner A2 is outside the rectangle. B2 is a numeric-looking output.
    path = _xlsx(tmp_path, [["Forecast", "Amount", "Manual"], ["=1+1", 2, 7], [None, 3, 8]])
    attrs = f't="{kind}" ref="A2:B2"' + (' si="0"' if kind == "shared" else "")
    _rewrite_formula(path, f'<f {attrs}>1+1</f>')

    args = ["table-stat", str(path), "--sheet", "Exact", "--operation", "SUM"]
    result = CliRunner().invoke(cli.app, [*args, "--range", "B1:B3", "--column", "Amount"])
    assert result.exit_code == 2 and not result.stdout, result.output
    assert "formula range" in result.stderr
    safe = CliRunner().invoke(cli.app, [*args, "--range", "C1:C3", "--column", "Manual"])
    assert safe.exit_code == 0, safe.output
    output = json.loads(safe.stdout)
    assert output["value"] == "15" and output["participating_ranges"] == ["C2:C3"]


def _rewrite_formula(path, replacement):
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    sheet = "xl/worksheets/sheet1.xml"
    original = b"<f>1+1</f>"
    assert members[sheet].count(original) == 1
    members[sheet] = members[sheet].replace(original, replacement.encode("ascii"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)


@pytest.mark.parametrize("markup", [
    '<f t="array">1+1</f>',
    '<f t="dataTable" ref="B2:A2">1+1</f>',
    '<f t="array" ref="B2:B3">1+1</f>',
    '<f t="shared" ref="A2:B2">1+1</f>',
    '<f t="shared" si="8"></f>',
])
def test_xlsx_refuses_ambiguous_formula_coverage(tmp_path, markup):
    path = _xlsx(tmp_path, [["Forecast", "Amount"], ["=1+1", 2]])
    _rewrite_formula(path, markup)
    with pytest.raises(TableError, match="formula"):
        table_stat(path, column="Amount", operation="COUNT", sheet="Exact", cell_range="B1:B2")


def test_large_declared_formula_range_checks_bounds_without_enumerating_cells(tmp_path):
    path = _xlsx(tmp_path, [["Forecast", "Amount", "Manual"], ["=1+1", 2, 7]])
    _rewrite_formula(path, '<f t="array" ref="A2:B1048576">1+1</f>')
    with pytest.raises(TableError, match="intersect a declared formula range"):
        table_stat(path, column="Amount", operation="SUM", sheet="Exact", cell_range="B1:B2")
    result = table_stat(path, column="Manual", operation="SUM", sheet="Exact", cell_range="C1:C2")
    assert result["value"] == "7" and result["participating_ranges"] == ["C2"]
