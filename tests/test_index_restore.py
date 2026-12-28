"""Actual local v1 logical restore and no-overwrite publication checks."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import FakeEmbeddings

from lightstack.cache import ready_corpus_revision
from lightstack.index_backup import (
    BackupError,
    _lexical_rows,
    _vector_rows,
    export_index_backup,
    verify_index_backup,
)
from lightstack.index_doctor import inspect_index
from lightstack.index_restore import restore_index_backup
from lightstack.publication_guard import CorpusPublicationGuard, CorpusRecoveryRequired
from lightstack.service import LightStack
from lightstack.stores.lexical import LexicalStore
from lightstack.stores.vector import VectorStore
from lightstack.types import Document


def _snapshot(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.fixture
def backup(app_config, tmp_path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    source = tmp_path / "original.md"
    source.write_text("A private current fixture with exact Unicode café evidence. " * 50, encoding="utf-8")
    assert service.ingest([source], with_graph=False).indexed == 1
    source.unlink()  # restoration must not need the original source
    (service.root / "memory.db").write_bytes(b"FICTIONAL_PRIVATE_MEMORY")
    archive = tmp_path / "backup.zip"
    export_index_backup(service.root, archive, writers_stopped=True)
    return service, archive


def _canonical(rows):
    return sorted(json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")) for row in rows)


def test_restore_actual_native_rows_vectors_and_manifest_exactly(backup, tmp_path):
    service, archive = backup
    before = _snapshot(service.root)
    archive_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    target = tmp_path / "new-index"
    report = restore_index_backup(archive, target, writers_stopped=True)
    assert report["status"] == "restored" and not report["active_index_changed"]
    assert report["source_paths_opened"] is False and not report["graph_included"]
    assert _snapshot(service.root) == before and hashlib.sha256(archive.read_bytes()).hexdigest() == archive_digest
    assert not (target / "memory.db").exists()
    assert inspect_index(target)["status"] == "healthy"
    CorpusPublicationGuard(target).require()
    assert ready_corpus_revision(target) != ready_corpus_revision(service.root)
    with zipfile.ZipFile(archive) as verified:
        assert (target / "manifest.jsonl").read_bytes() == verified.read("manifest.jsonl")
        lex = [json.loads(line) for line in verified.read("lexical.jsonl").splitlines()]
        vec = [json.loads(line) for line in verified.read("vector.jsonl").splitlines()]
    assert _canonical(_lexical_rows(target)) == _canonical(lex)
    assert _canonical(_vector_rows(target)) == _canonical(vec)
    assert LexicalStore(target).search("fixture", kind="chunk")
    assert VectorStore(target).search(np.asarray(vec[0]["vector"], dtype=np.float32), top_k=1)[0]["id"] in {row["id"] for row in vec}
    assert not list(tmp_path.glob(".lightstack-restore-*"))


def test_confirmation_existing_empty_and_overlapping_paths_refused(backup, tmp_path):
    service, archive = backup
    target = tmp_path / "not-created"
    with pytest.raises(BackupError, match="stop all writers"):
        restore_index_backup(archive, target)
    assert not target.exists()
    target.mkdir()
    with pytest.raises(BackupError, match="new path"):
        restore_index_backup(archive, target, writers_stopped=True)
    assert not list(target.iterdir())
    (target / "preserve.txt").write_text("keep")
    with pytest.raises(BackupError, match="new path"):
        restore_index_backup(archive, target, writers_stopped=True)
    assert (target / "preserve.txt").read_text() == "keep"
    nested = service.root / "overlap"
    with pytest.raises(BackupError, match="overlaps"):
        restore_index_backup(archive, nested, writers_stopped=True)
    assert not nested.exists()
    deleted_source = tmp_path / "original.md"
    assert not deleted_source.exists()
    with pytest.raises(BackupError, match="overlaps a recorded source"):
        restore_index_backup(archive, deleted_source, writers_stopped=True)
    assert not deleted_source.exists()


def test_symlinked_source_destination_and_parent_refused(backup, tmp_path):
    _, archive = backup
    source_link = tmp_path / "source-link.zip"
    source_link.symlink_to(archive)
    target = tmp_path / "not-created"
    with pytest.raises(BackupError, match="non-symlinked"):
        restore_index_backup(source_link, target, writers_stopped=True)
    assert not target.exists()
    directory = tmp_path / "existing"
    directory.mkdir()
    parent_link = tmp_path / "parent-link"
    parent_link.symlink_to(directory, target_is_directory=True)
    with pytest.raises(BackupError, match="non-symlinked"):
        restore_index_backup(archive, parent_link / "index", writers_stopped=True)
    assert not (directory / "index").exists()
    with pytest.raises(BackupError, match="non-symlinked"):
        restore_index_backup(archive, parent_link, writers_stopped=True)


def test_tampered_archive_never_creates_destination(backup, tmp_path):
    _, archive = backup
    invalid = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive) as source:
        files = {name: source.read(name) for name in source.namelist()}
    files["vector.jsonl"] = files["vector.jsonl"].replace(b"fixture", b"changed")
    with zipfile.ZipFile(invalid, "w", compression=zipfile.ZIP_STORED) as output:
        for name, data in files.items():
            output.writestr(name, data)
    target = tmp_path / "not-created"
    with pytest.raises(BackupError):
        restore_index_backup(invalid, target, writers_stopped=True)
    assert not target.exists() and not list(tmp_path.glob(".lightstack-restore-*"))


def test_internally_verified_archive_with_incompatible_current_journal_refused(backup, tmp_path):
    _, archive = backup
    old = tmp_path / "old-journal.zip"
    with zipfile.ZipFile(archive) as source:
        files = {name: source.read(name) for name in source.namelist()}
    row = json.loads(files["manifest.jsonl"])
    row["title"] = 17  # older archive verifier did not qualify this field
    manifest = (json.dumps(row) + "\n").encode()
    files["manifest.jsonl"] = manifest
    metadata = json.loads(files["backup.json"])
    metadata["members"]["manifest.jsonl"] = {
        "bytes": len(manifest), "sha256": hashlib.sha256(manifest).hexdigest(),
    }
    files["backup.json"] = json.dumps(metadata, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    with zipfile.ZipFile(old, "w", compression=zipfile.ZIP_STORED) as output:
        for name, data in files.items():
            output.writestr(name, data)
    assert verify_index_backup(old)["status"] == "verified"
    target = tmp_path / "not-created"
    with pytest.raises(BackupError):
        restore_index_backup(old, target, writers_stopped=True)
    assert not target.exists()


def test_interrupted_native_write_leaves_new_root_dirty_and_original_untouched(backup, tmp_path, monkeypatch):
    service, archive = backup
    before = _snapshot(service.root)
    target = tmp_path / "interrupted"

    def fail(*_args, **_kwargs):
        raise RuntimeError("fixture native write failed")

    monkeypatch.setattr(VectorStore, "add", fail)
    with pytest.raises(BackupError):
        restore_index_backup(archive, target, writers_stopped=True)
    assert target.is_dir() and ready_corpus_revision(target) is None
    assert (target / "cache-revision").read_bytes().startswith(b"dirty:")
    with pytest.raises(CorpusRecoveryRequired):
        CorpusPublicationGuard(target).require()
    assert _snapshot(service.root) == before and verify_index_backup(archive)["status"] == "verified"


def test_native_projection_mismatch_never_publishes_ready(backup, tmp_path, monkeypatch):
    _, archive = backup
    target = tmp_path / "different-native"
    original = VectorStore.add

    def altered(self, rows, vectors):
        changed = np.array(vectors, dtype=np.float32, copy=True)
        changed[0, 0] += np.float32(0.25)
        return original(self, rows, changed)

    monkeypatch.setattr(VectorStore, "add", altered)
    with pytest.raises(BackupError, match="does not match verified logical rows"):
        restore_index_backup(archive, target, writers_stopped=True)
    assert ready_corpus_revision(target) is None
    assert (target / "cache-revision").read_bytes().startswith(b"dirty:")


def test_destination_created_after_verification_is_not_replaced(backup, tmp_path, monkeypatch):
    _, archive = backup
    target = tmp_path / "racing-existing"
    real_verify = verify_index_backup

    def race(path):
        report = real_verify(path)
        target.mkdir()
        (target / "keep.txt").write_text("unrelated")
        return report

    monkeypatch.setattr("lightstack.index_restore.verify_index_backup", race)
    with pytest.raises(BackupError):
        restore_index_backup(archive, target, writers_stopped=True)
    assert [path.name for path in target.iterdir()] == ["keep.txt"]
    assert (target / "keep.txt").read_text() == "unrelated"


def test_same_size_private_snapshot_tamper_after_verification_never_creates_target(backup, tmp_path, monkeypatch):
    _, archive = backup
    before = hashlib.sha256(archive.read_bytes()).digest()
    target = tmp_path / "tampered-after-verify"
    real_verify = verify_index_backup

    def tamper(path):
        assert path != archive and path.stat().st_mode & 0o222 == 0
        report = real_verify(path)
        os.chmod(path, 0o600)
        with path.open("r+b") as stream:
            first = stream.read(1)
            stream.seek(0)
            stream.write(bytes([first[0] ^ 1]))
        os.chmod(path, 0o400)
        return report

    monkeypatch.setattr("lightstack.index_restore.verify_index_backup", tamper)
    with pytest.raises(BackupError, match="snapshot changed after verification"):
        restore_index_backup(archive, target, writers_stopped=True)
    assert not target.exists() and hashlib.sha256(archive.read_bytes()).digest() == before


def test_private_snapshot_tamper_after_consumption_cannot_publish_ready(backup, tmp_path, monkeypatch):
    from lightstack import index_restore

    _, archive = backup
    target = tmp_path / "tampered-after-consume"
    original = index_restore._restore_member

    def tamper(root, staged, kind, maximum):
        result = original(root, staged, kind, maximum)
        if kind == "vector":
            path = Path(staged.filename)
            os.chmod(path, 0o600)
            with path.open("ab") as stream:
                stream.write(b"x")
            os.chmod(path, 0o400)
        return result

    monkeypatch.setattr(index_restore, "_restore_member", tamper)
    with pytest.raises(BackupError, match="snapshot changed during materialization"):
        restore_index_backup(archive, target, writers_stopped=True)
    assert target.is_dir() and ready_corpus_revision(target) is None
    assert (target / "cache-revision").read_bytes().startswith(b"dirty:")


def test_restore_cli_requires_explicit_writer_confirmation_and_never_overwrites(backup, tmp_path):
    from typer.testing import CliRunner

    from lightstack.cli import app

    _, archive = backup
    target = tmp_path / "cli-restored"
    cli = CliRunner()
    args = ["index-backup-restore", str(archive), str(target)]
    assert cli.invoke(app, args).exit_code != 0 and not target.exists()
    result = cli.invoke(app, [*args, "--writers-stopped"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "restored" and not report["active_index_changed"]
    before = _snapshot(target)
    assert cli.invoke(app, [*args, "--writers-stopped"]).exit_code != 0
    assert _snapshot(target) == before


def test_zero_chunk_committed_archive_restores_empty_logical_projection(app_config, tmp_path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    original = Document("fixture", "fixture.txt", "Fixture", "Previous evidence.")
    assert service.pipeline.index_documents([original], with_graph=False).indexed == 1
    assert service.pipeline.index_documents([Document("fixture", "fixture.txt", "Fixture", "")],
                                            with_graph=False).indexed == 1
    archive, target = tmp_path / "empty.zip", tmp_path / "restored-empty"
    report = export_index_backup(service.root, archive, writers_stopped=True)
    assert report["chunks"] == 0
    restored = restore_index_backup(archive, target, writers_stopped=True)
    assert restored["status"] == "restored" and restored["chunks"] == 0
    assert inspect_index(target)["status"] == "healthy"
    assert list(_vector_rows(target)) == list(_lexical_rows(target)) == []
