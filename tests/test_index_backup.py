"""Local logical backup tests; no model calls or source document reads."""

from __future__ import annotations

import hashlib
import json
import zipfile

import pytest
from conftest import FakeEmbeddings
from typer.testing import CliRunner

from lightstack.cli import app
from lightstack.index_backup import (
    BackupError,
    _float32_exact,
    export_index_backup,
    verify_index_backup,
)
from lightstack.service import LightStack


def _tree(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).digest() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.fixture
def indexed(app_config, tmp_path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    file = tmp_path / "private-example.md"
    file.write_text("ERASED_HISTORICAL_FIXTURE. " * 50)
    assert service.ingest([file], with_graph=False).indexed == 1
    file.write_text("CURRENT_ACTIVE_FIXTURE. " * 50)
    assert service.ingest([file], with_graph=False).indexed == 1
    file.unlink()
    # Non-index artifacts are intentionally not included.
    (service.root / "memory.db").write_bytes(b"FICTIONAL_CONVERSATION")
    (service.root / "lightstack.yaml").write_text("secret: FICTIONAL_SECRET")
    return service


def test_export_current_logical_records_only_and_leave_source_tree_unchanged(indexed, tmp_path):
    target = tmp_path / "backup.zip"
    before = _tree(indexed.root)
    report = export_index_backup(indexed.root, target, writers_stopped=True)
    assert report["status"] == "verified"
    assert report["sources"] == 1
    assert report == verify_index_backup(target)
    assert _tree(indexed.root) == before
    with zipfile.ZipFile(target) as archive:
        assert set(archive.namelist()) == {
            "backup.json", "cache-revision", "manifest.jsonl", "lexical.jsonl", "vector.jsonl",
        }
        payload = b"".join(archive.read(name) for name in archive.namelist())
        assert b"CURRENT_ACTIVE_FIXTURE" in payload
        assert b"ERASED_HISTORICAL_FIXTURE" not in payload
        assert b"FICTIONAL_CONVERSATION" not in payload and b"FICTIONAL_SECRET" not in payload
        assert b"private-example.md" not in archive.read("backup.json")
        assert str(indexed.root).encode() not in archive.read("backup.json")


def test_operator_confirmation_and_no_overwrite(indexed, tmp_path):
    target = tmp_path / "backup.zip"
    with pytest.raises(BackupError, match="stop all writers"):
        export_index_backup(indexed.root, target)
    assert not target.exists()
    target.write_bytes(b"keep-me")
    with pytest.raises(BackupError, match="destination must not exist"):
        export_index_backup(indexed.root, target, writers_stopped=True)
    assert target.read_bytes() == b"keep-me"
    with pytest.raises(BackupError, match="outside the index"):
        export_index_backup(indexed.root, indexed.root / "backup.zip", writers_stopped=True)


def test_dirty_and_graph_backups_fail_closed(indexed, tmp_path):
    target = tmp_path / "backup.zip"
    marker = indexed.root / "cache-revision"
    ready = marker.read_bytes()
    marker.write_text("dirty:" + "a" * 32)
    with pytest.raises(BackupError, match="not verified healthy"):
        export_index_backup(indexed.root, target, writers_stopped=True)
    marker.write_bytes(ready)
    (indexed.root / "graph.db").touch()
    with pytest.raises(BackupError, match="without graph data"):
        export_index_backup(indexed.root, target, writers_stopped=True)
    assert not target.exists()
    assert not list(tmp_path.glob(".lightstack-backup-*"))


def test_member_tampering_detected(indexed, tmp_path):
    target = tmp_path / "backup.zip"
    export_index_backup(indexed.root, target, writers_stopped=True)
    with zipfile.ZipFile(target) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    other = tmp_path / "tampered.zip"
    files["vector.jsonl"] = files["vector.jsonl"].replace(b"CURRENT_ACTIVE_FIXTURE", b"CHANGED_ACTIVE_FIXTURE")
    with zipfile.ZipFile(other, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with pytest.raises(BackupError, match="hashes, sizes or dimensions"):
        verify_index_backup(other)


def test_unknown_archive_members_and_size_limits(indexed, tmp_path, monkeypatch):
    bad = tmp_path / "unexpected.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../arbitrary-path", b"never extracted")
    with pytest.raises(BackupError, match="layout or size"):
        verify_index_backup(bad)
    monkeypatch.setattr("lightstack.index_backup.MAX_BACKUP_BYTES", 100)
    target = tmp_path / "too-large.zip"
    with pytest.raises(BackupError, match="size limit"):
        export_index_backup(indexed.root, target, writers_stopped=True)
    assert not target.exists()
    assert not list(tmp_path.glob(".lightstack-backup-*"))


def test_publication_change_refuses_publish(indexed, tmp_path, monkeypatch):
    from lightstack import index_backup

    original = index_backup._vector_rows
    marker = indexed.root / "cache-revision"

    def changing(root):
        yield from original(root)
        marker.write_text("ready:" + "b" * 32)

    monkeypatch.setattr(index_backup, "_vector_rows", changing)
    target = tmp_path / "unstable.zip"
    with pytest.raises(BackupError, match="publication changed"):
        export_index_backup(indexed.root, target, writers_stopped=True)
    assert not target.exists()


def test_rehashed_logically_wrong_archive_still_refused(indexed, tmp_path):
    target = tmp_path / "backup.zip"
    export_index_backup(indexed.root, target, writers_stopped=True)
    with zipfile.ZipFile(target) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    rows = [json.loads(line) for line in files["vector.jsonl"].splitlines()]
    rows[0]["id"] = "other-id"
    data = b"".join(json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode() + b"\n" for row in rows)
    files["vector.jsonl"] = data
    metadata = json.loads(files["backup.json"])
    metadata["members"]["vector.jsonl"] = {
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows),
    }
    files["backup.json"] = json.dumps(metadata, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    other = tmp_path / "logically-wrong.zip"
    with zipfile.ZipFile(other, "w") as archive:
        for name, member in files.items():
            archive.writestr(name, member)
    with pytest.raises(BackupError, match="identities"):
        verify_index_backup(other)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 1e39, 1e-100, 0.1, True])
def test_invalid_float32_representation(value):
    assert not _float32_exact(value)


def test_cli_requires_writer_confirmation_and_verifies_explicit_archive(indexed, tmp_path):
    destination = tmp_path / "explicit.zip"
    runner = CliRunner()
    args = ["index-backup", "--root", str(indexed.root), str(destination)]
    assert runner.invoke(app, args).exit_code != 0
    assert not destination.exists()
    result = runner.invoke(app, [*args, "--writers-stopped"])
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["status"] == "verified"
    verify = runner.invoke(app, ["index-backup-verify", str(destination)])
    assert verify.exit_code == 0
    assert json.loads(verify.stdout) == json.loads(result.stdout)


def test_unicode_index_profile_refused_without_publishing(app_config, tmp_path):
    from lightstack.stores.lexical import UNICODE_PROFILE

    app_config.index.lexical_profile = UNICODE_PROFILE
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    file = tmp_path / "unicode.md"
    file.write_text("Unicode evidence café नीति. " * 40, encoding="utf-8")
    assert service.ingest([file], with_graph=False).indexed == 1
    target = tmp_path / "unicode.zip"
    with pytest.raises(BackupError, match="lexical index profile"):
        export_index_backup(service.root, target, writers_stopped=True)
    assert not target.exists()
