"""Real receipt-bound local table arithmetic and strict native scope admission."""

from __future__ import annotations

import hashlib
import os
from unittest.mock import Mock

import pytest

from lightstack.indexed_table_stat import indexed_table_stat
from lightstack.tables import TableError, table_stat_bytes

pytestmark = pytest.mark.skipif(os.name != "posix", reason="descriptor-safe local source capture")


def _fixture(app_config, tmp_path, *, receipts=True):
    from conftest import FakeEmbeddings

    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    folder = tmp_path / "source-tables"
    folder.mkdir()
    selected = folder / "invoice.csv"
    selected.write_bytes(b"Name,Amount,Currency\nA,0.1,USD\nB,0.2,USD\n")
    decoy = folder / "decoy.csv"
    decoy.write_bytes(b"Name,Amount,Currency\nA,900,USD\nB,100,USD\n")
    app_config.index.capture_source_receipts = receipts
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([selected, decoy], with_graph=False).indexed == 2
    row = next(r for r in load_jsonl(svc.root / "manifest.jsonl") if r["path"] == str(selected))
    revision = (svc.root / "cache-revision").read_text()
    return svc, selected, decoy, row, revision


def test_receipt_bound_arithmetic_same_captured_bytes_no_provider(app_config, tmp_path, monkeypatch):
    from lightstack import indexed_table_stat as module

    svc, selected, decoy, row, revision = _fixture(app_config, tmp_path)
    captured = []
    original = module._capture

    def spy(path, receipt):
        captured.append(path)
        return original(path, receipt)

    monkeypatch.setattr(module, "_capture", spy)
    result = indexed_table_stat(
        svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM",
    )
    assert result["value"] == "0.3" and result["declared_unit"]["label"] == "USD"
    assert result["participating_ranges"] == ["B2:B3"]
    assert result["source_receipt"] == row["source_receipt"]
    assert result["source"]["sha256"] == hashlib.sha256(selected.read_bytes()).hexdigest()
    assert result["source"]["path"] == str(selected) and str(decoy) not in repr(result)
    assert result["ready_revision"] == revision
    assert result["arithmetic_basis"] == "captured-source-bytes-not-retrieved-chunks"
    assert captured == [selected]
    assert svc._llm is None and svc._reranker is None and svc._graph is None


def test_stale_revision_and_missing_native_rows_refuse_before_capture(app_config, tmp_path, monkeypatch):
    from lightstack import indexed_table_stat as module

    svc, _, _, row, revision = _fixture(app_config, tmp_path)
    capture = Mock()
    monkeypatch.setattr(module, "_capture", capture)
    with pytest.raises(TableError, match="stale"):
        indexed_table_stat(svc, row["doc_id"], expected_revision="ready:" + "0" * 32,
                           column="Amount", operation="SUM")
    svc.vector.delete_doc(row["doc_id"])
    with pytest.raises(TableError, match="native chunk count"):
        indexed_table_stat(svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM")
    capture.assert_not_called()


def test_missing_receipt_never_reads_source(app_config, tmp_path, monkeypatch):
    from lightstack import indexed_table_stat as module

    svc, _, _, row, revision = _fixture(app_config, tmp_path, receipts=False)
    capture = Mock()
    monkeypatch.setattr(module, "_capture", capture)
    with pytest.raises(TableError, match="no exact committed"):
        indexed_table_stat(svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM")
    capture.assert_not_called()


def test_changed_same_length_source_and_symlink_are_refused(app_config, tmp_path):
    svc, selected, decoy, row, revision = _fixture(app_config, tmp_path)
    original = selected.read_bytes()
    metadata = selected.stat()
    selected.write_bytes(original.replace(b"0.1", b"9.1"))
    os.utime(selected, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    with pytest.raises(TableError, match="receipt"):
        indexed_table_stat(svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM")
    selected.unlink()
    selected.symlink_to(decoy)
    with pytest.raises(TableError, match="unsafe"):
        indexed_table_stat(svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM")


def test_revision_drift_after_arithmetic_withholds_result(app_config, tmp_path, monkeypatch):
    from lightstack import indexed_table_stat as module

    svc, _, _, row, revision = _fixture(app_config, tmp_path)
    original = module.table_stat_bytes

    def changed(*args, **kwargs):
        value = original(*args, **kwargs)
        (svc.root / "cache-revision").write_text("ready:" + "f" * 32)
        return value

    monkeypatch.setattr(module, "table_stat_bytes", changed)
    with pytest.raises(TableError, match="changed"):
        indexed_table_stat(svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM")


def test_pure_same_bytes_arithmetic_retains_exact_range_and_units(monkeypatch):
    from lightstack import tables

    monkeypatch.setattr(tables, "_snapshot", Mock(side_effect=AssertionError("no source reopen")))
    data = b"Amount,Unit\n1,kg\n2,kg\n"
    result = table_stat_bytes("not-opened.csv", data, column="Amount", operation="AVG")
    assert result["value"] == "1.5" and result["declared_unit"]["label"] == "kg"
    assert result["source"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert result["participating_ranges"] == ["A2:A3"]


def test_same_count_different_native_ids_refuse_before_capture(app_config, tmp_path, monkeypatch):
    from lightstack import indexed_table_stat as module

    svc, _, _, row, revision = _fixture(app_config, tmp_path)
    actual = svc.vector.metadata_scope

    def mismatched(filt):
        result = actual(filt)
        return tuple("other" + value for value in result) if filt.requires_scan else result

    monkeypatch.setattr(svc.vector, "metadata_scope", mismatched)
    capture = Mock()
    monkeypatch.setattr(module, "_capture", capture)
    with pytest.raises(TableError, match="identities"):
        indexed_table_stat(svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM")
    capture.assert_not_called()


def test_receipt_bound_xlsx_exact_sheet_range_and_unit(app_config, tmp_path):
    from conftest import FakeEmbeddings
    from openpyxl import Workbook

    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    file = tmp_path / "sales.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "Exact"
    for values in (["Name", "Amount", "Unit"], ["A", 0.1, "kg"], ["B", 0.2, "kg"]):
        sheet.append(values)
    book.save(file)
    book.close()
    app_config.index.capture_source_receipts = True
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([file], with_graph=False).indexed == 1
    row = load_jsonl(svc.root / "manifest.jsonl")[0]
    revision = (svc.root / "cache-revision").read_text()
    result = indexed_table_stat(
        svc, row["doc_id"], expected_revision=revision, column="Amount",
        operation="SUM", sheet="Exact", cell_range="A1:C3",
    )
    assert result["value"] == "0.3" and result["declared_unit"]["label"] == "kg"
    assert result["participating_ranges"] == ["B2:B3"] and result["sheet"] == "Exact"
    with pytest.raises(TableError, match="exact worksheet"):
        indexed_table_stat(svc, row["doc_id"], expected_revision=revision, column="Amount", operation="SUM")


def test_indexed_table_stat_cli_json_and_stale_no_constructor(app_config, tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from lightstack import cli, config, service

    svc, selected, _, row, revision = _fixture(app_config, tmp_path)
    monkeypatch.setattr(config, "load_config", lambda _: svc.cfg)
    construct = Mock(return_value=svc)
    monkeypatch.setattr(service, "LightStack", construct)
    args = ["indexed-table-stat", row["doc_id"], "--revision", revision,
            "--column", "Amount", "--operation", "SUM"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    output = json.loads(result.output)
    assert output["source"]["path"] == str(selected) and output["value"] == "0.3"
    construct.assert_called_once()
    construct.reset_mock()
    stale = CliRunner().invoke(cli.app, [*args[:3], "ready:" + "f" * 32, *args[4:]])
    assert stale.exit_code == 2
    construct.assert_not_called()



def test_indexed_table_stat_refuses_native_array_formula_outputs_but_keeps_disjoint_provenance(
    app_config, tmp_path,
):
    from conftest import FakeEmbeddings
    from openpyxl import Workbook
    from openpyxl.worksheet.formula import ArrayFormula

    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    file = tmp_path / "projected.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "Exact"
    sheet.append(["Forecast", "Projected", "Observed", "Unit"])
    sheet.append([None, 200, 2, "kg"])
    sheet.append([None, 300, 3, "kg"])
    sheet["A2"] = ArrayFormula("A2:B3", "=A1:B1")
    book.save(file)
    book.close()
    app_config.index.capture_source_receipts = True
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([file], with_graph=False).indexed == 1
    row = load_jsonl(svc.root / "manifest.jsonl")[0]
    revision = (svc.root / "cache-revision").read_text()
    with pytest.raises(TableError, match="formula range"):
        indexed_table_stat(
            svc, row["doc_id"], expected_revision=revision, column="Projected",
            operation="COUNT", sheet="Exact", cell_range="B1:B3",
        )
    observed = indexed_table_stat(
        svc, row["doc_id"], expected_revision=revision, column="Observed",
        operation="SUM", sheet="Exact", cell_range="C1:D3",
    )
    assert observed["value"] == "5" and observed["header_cell"] == "C1"
    assert observed["participating_ranges"] == ["C2:C3"]
    assert observed["declared_unit"] == {
        "column": "Unit", "header_cell": "D1", "label": "kg", "participating_ranges": ["D2:D3"],
    }
    assert observed["source_receipt"] == row["source_receipt"]
