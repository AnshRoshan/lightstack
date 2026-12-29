"""Check persisted citation evidence, not just equal counts or IDs."""

from __future__ import annotations

import json

import pytest
from conftest import FakeEmbeddings
from test_index_doctor import tree_bytes
from typer.testing import CliRunner

from lightstack.cli import app
from lightstack.index_doctor import inspect_index
from lightstack.service import LightStack


@pytest.fixture
def corpus(app_config, tmp_path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    for i in range(2):
        source = tmp_path / f"private-record-{i}.csv"
        source.write_text(f"name,value\nFICTIONAL_HIDDEN_{i},10\nother,20\n")
        assert service.ingest([source], with_graph=False).indexed == 1
        source.unlink()  # No original is needed by inspection.
    return service


def run_check(service):
    before = tree_bytes(service.root)
    result = CliRunner().invoke(app, ["index-doctor", "--root", str(service.root), "--verify-chunk-evidence"])
    report = json.loads(result.stdout)
    assert result.exit_code == int(report["status"] != "healthy")
    assert tree_bytes(service.root) == before
    assert "FICTIONAL_HIDDEN" not in result.stdout
    assert "private-record" not in result.stdout
    return report


def test_cli_checks_real_index_and_preserves_privacy(corpus):
    report = run_check(corpus)
    assert report["status"] == "healthy"
    assert report["counts"]["manifest_sources"] == 2
    assert report["chunk_evidence"] == {
        "status": "match", "compared_chunks": report["counts"]["expected_chunks"], "mismatched_chunks": 0,
    }
    assert report["chunk_evidence"]["compared_chunks"] > 1
    assert "chunk_evidence" not in inspect_index(corpus.root)


@pytest.mark.parametrize(("column", "different"), [
    ("text", "changed citation text"), ("meta", '{"locator":{"kind":"page","page":99}}'),
    ("source", "private-record-wrong.csv"), ("title", "wrong title"),
])
def test_same_native_ids_and_counts_but_different_projection_is_dirty(corpus, column, different):
    table = corpus.vector._open_existing()
    record = table.search().limit(1).to_list()[0]
    table.delete(f"id = '{record['id']}'")
    table.add([{**record, column: different}])
    assert inspect_index(corpus.root)["status"] == "healthy"
    report = run_check(corpus)
    assert report["status"] == "dirty"
    assert report["chunk_evidence"] == {
        "status": "mismatch", "compared_chunks": report["counts"]["expected_chunks"], "mismatched_chunks": 1,
    }
    assert report["findings"] == [{"code": "chunk_evidence_projection_mismatch", "severity": "dirty"}]


@pytest.mark.parametrize("limit", ["MAX_FIELD_BYTES", "MAX_PROJECTED_BYTES"])
def test_incomplete_projection_does_not_report_partial_success(corpus, monkeypatch, limit):
    monkeypatch.setattr(f"lightstack.index_chunk_evidence.{limit}", 20)
    report = run_check(corpus)
    assert report["status"] == "unknown"
    assert report["chunk_evidence"] == {"status": "unknown", "compared_chunks": None, "mismatched_chunks": None}
    assert report["counts"]["vector_chunks"] == report["counts"]["expected_chunks"]
    assert {f["code"] for f in report["findings"]} == {"chunk_evidence_projection_unverified"}


def test_unstable_read_never_certifies_match(corpus, monkeypatch):
    import lightstack.index_doctor as doctor

    read = doctor._read
    n = 0

    def changed(path, limit):
        nonlocal n
        if path.name == "cache-revision":
            n += 1
            if n == 2:
                return b"ready:" + b"2" * 32
        return read(path, limit)

    monkeypatch.setattr(doctor, "_read", changed)
    report = run_check(corpus)
    assert report["status"] == "unknown"
    assert report["chunk_evidence"]["compared_chunks"] is None
    assert "publication_changed_during_inspection" in {f["code"] for f in report["findings"]}


def test_missing_index_never_certifies_empty_match(tmp_path):
    report = inspect_index(tmp_path / "missing", verify_chunk_evidence=True)
    assert report["chunk_evidence"]["status"] == "unknown"


def test_budget_exhausted_during_vector_scan_retains_all_identity_counts(corpus, monkeypatch):
    table = corpus.vector._open_existing()
    fields = ["title", "source", "text", "meta"]
    rows = table.search().select(fields).limit(table.count_rows()).to_list()
    one_store_bytes = sum(len(row[name].encode("utf-8")) for row in rows for name in fields)
    monkeypatch.setattr("lightstack.index_chunk_evidence.MAX_PROJECTED_BYTES", one_store_bytes + 1)
    report = run_check(corpus)
    assert report["chunk_evidence"] == {"status": "unknown", "compared_chunks": None, "mismatched_chunks": None}
    assert report["counts"]["vector_chunks"] == len(rows)
    assert report["findings"] == [{"code": "chunk_evidence_projection_unverified", "severity": "unknown"}]


def test_unchanged_concatenation_with_shifted_field_boundary_still_mismatches(corpus):
    table = corpus.vector._open_existing()
    row = table.search().limit(1).to_list()[0]
    table.delete(f"id = '{row['id']}'")
    table.add([{**row, "title": row["title"] + row["source"][0], "source": row["source"][1:]}])
    report = run_check(corpus)
    assert report["chunk_evidence"]["mismatched_chunks"] == 1
