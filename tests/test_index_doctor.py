"""Exercise the doctor against actual disposable local indexes."""

from __future__ import annotations

import hashlib
import json

import pytest
from conftest import FakeEmbeddings
from typer.testing import CliRunner

from lightstack.cli import app
from lightstack.index_doctor import inspect_index
from lightstack.service import LightStack


def tree_bytes(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).digest()
        if path.is_file() else None
        for path in root.rglob("*")
    }


def index_fixture(app_config, tmp_path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    file = tmp_path / "fixture.md"
    file.write_text("Fixture corpus about storage policies. " * 30)
    assert service.ingest([file], with_graph=False).indexed == 1
    file.unlink()  # Doctor must not touch or require original files.
    return service


def codes(report):
    return {finding["code"] for finding in report["findings"]}


def test_real_index_inspection_and_cli_leave_tree_untouched(app_config, tmp_path):
    service = index_fixture(app_config, tmp_path)
    before = tree_bytes(service.root)
    report = inspect_index(service.root)
    assert report["status"] == "healthy", report
    assert report["counts"]["manifest_sources"] == 1
    assert report["counts"]["expected_chunks"] == report["counts"]["vector_chunks"] > 0
    run = CliRunner().invoke(app, ["index-doctor", "--root", str(service.root)])
    assert run.exit_code == 0, run.stdout
    assert json.loads(run.stdout) == report
    assert tree_bytes(service.root) == before


def test_fresh_root_remains_absent(tmp_path):
    root = tmp_path / "missing"
    report = inspect_index(root)
    assert report["status"] == "unknown"
    assert not root.exists()


def test_dirty_marker_missing_vector_and_manifest(app_config, tmp_path):
    service = index_fixture(app_config, tmp_path)
    path = service.root / "manifest.jsonl"
    record = json.loads(path.read_text())
    (service.root / "cache-revision").write_text("dirty:" + "a" * 32)
    record["pending"] = True
    path.write_text(json.dumps(record) + "\n")
    service.vector.delete_doc(record["doc_id"])
    before = tree_bytes(service.root)
    report = inspect_index(service.root)
    assert report["status"] == "dirty"
    assert {"publication_pending", "manifest_pending", "vector_manifest_chunk_mismatch", "lexical_vector_identity_mismatch"} <= codes(report)
    assert tree_bytes(service.root) == before


def test_duplicate_manifest_not_reported_healthy(app_config, tmp_path):
    service = index_fixture(app_config, tmp_path)
    path = service.root / "manifest.jsonl"
    path.write_bytes(path.read_bytes() * 2)
    report = inspect_index(service.root)
    assert report["status"] == "dirty"
    assert "manifest_invalid" in codes(report)


def test_bounded_inspection_exposes_unknown_without_scanning(app_config, tmp_path, monkeypatch):
    service = index_fixture(app_config, tmp_path)
    monkeypatch.setattr("lightstack.index_doctor.MAX_INDEX_ROWS", 0)
    report = inspect_index(service.root)
    assert report["status"] == "unknown"
    assert "index_identity_row_limit" in codes(report)
    assert report["counts"]["vector_chunks"] > 0


def test_mixed_profiles_and_graph_marker(app_config, tmp_path):
    service = index_fixture(app_config, tmp_path)
    path = service.root / "manifest.jsonl"
    existing = json.loads(path.read_text())
    extra = {**existing, "doc_id": "other-doc", "path": "other-path", "embedding_profile": "0" * 64}
    path.write_text(json.dumps(existing) + "\n" + json.dumps(extra) + "\n")
    (service.root / "graph-invalidated").touch()
    report = inspect_index(service.root)
    assert report["status"] == "dirty"
    assert {"embedding_profiles_mixed", "graph_rebuild_required"} <= codes(report)


def test_equal_counts_with_wrong_vector_identity_still_dirty(app_config, tmp_path):
    service = index_fixture(app_config, tmp_path)
    table = service.vector._open_existing()
    rows = table.search().limit(table.count_rows()).to_list()
    original = rows[0]
    table.delete(f"id = '{original['id']}'")
    table.add([{**original, "id": "unexpected-but-same-row-count"}])
    report = inspect_index(service.root)
    assert report["status"] == "dirty"
    assert report["counts"]["expected_chunks"] == report["counts"]["vector_chunks"]
    assert "lexical_vector_identity_mismatch" in codes(report)


def test_store_symlink_is_unknown_and_never_opened(tmp_path):
    root = tmp_path / "idx"
    root.mkdir()
    (root / "cache-revision").write_text("ready:" + "a" * 32)
    (root / "manifest.jsonl").write_text("")
    outside = tmp_path / "outsider"
    outside.mkdir()
    try:
        (root / "lexical").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation not permitted")
    report = inspect_index(root)
    assert report["status"] == "unknown"
    assert "lexical_index_unreadable" in codes(report)
    assert not list(outside.iterdir())


def test_unknown_vector_artifact_is_not_healthy(tmp_path):
    root = tmp_path / "idx"
    (root / "vector").mkdir(parents=True)
    (root / "cache-revision").write_text("ready:" + "a" * 32)
    (root / "manifest.jsonl").write_text("")
    (root / "vector" / "unrecognized").write_bytes(b"opaque")
    report = inspect_index(root)
    assert report["status"] == "unknown"
    assert "vector_index_unreadable" in codes(report)
    assert "lexical page counts or locations" in report["not_checked"]
