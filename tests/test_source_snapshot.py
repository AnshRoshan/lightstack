"""Real parser snapshots, exact byte receipts, and cleanup/fail-closed boundaries."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import replace
from pathlib import Path

import pytest

from lightstack.ingestion.parsers import ParseError, parse_file
from lightstack.ingestion.source_snapshot import SourceSnapshotError, capture_source_document

pytestmark = pytest.mark.skipif(os.name != "posix", reason="safe descriptor-relative snapshot requires POSIX")


def test_actual_csv_parser_same_source_identity_locations_and_bytes(tmp_path):
    source = tmp_path / "sales data.csv"
    raw = b"Customer,Revenue\r\nAcme,42\r\n"
    source.write_bytes(raw)
    direct = parse_file(source)
    captured_paths = []

    def parser(path):
        captured_paths.append(path)
        assert path.name == source.name and path != source
        assert path.read_bytes() == raw
        assert stat.S_IMODE(path.stat().st_mode) == 0o400
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        return parse_file(path)

    captured = capture_source_document(source, parser)
    assert captured.source == direct.source == str(source)
    assert captured.id == direct.id and captured.title == direct.title
    assert captured.text == direct.text and captured.segments == direct.segments
    assert captured.metadata["source_receipt"] == {
        "method": "source-bytes-v1", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert source.read_bytes() == raw
    assert not captured_paths[0].exists() and not captured_paths[0].parent.exists()


def test_same_mtime_and_length_rewritten_source_gets_different_byte_receipt(tmp_path):
    source = tmp_path / "data.txt"
    source.write_bytes(b"alpha")
    original_times = source.stat()
    first = capture_source_document(source, parse_file)
    source.write_bytes(b"omega")
    os.utime(source, ns=(original_times.st_atime_ns, original_times.st_mtime_ns))
    assert source.stat().st_mtime_ns == original_times.st_mtime_ns
    second = capture_source_document(source, parse_file)
    assert first.id == second.id and first.source == second.source
    assert first.metadata["source_receipt"]["bytes"] == second.metadata["source_receipt"]["bytes"]
    assert first.metadata["source_receipt"]["sha256"] != second.metadata["source_receipt"]["sha256"]
    assert first.text != second.text


def test_parser_failure_path_is_not_exposed_and_private_copy_is_deleted(tmp_path):
    source = tmp_path / "broken.csv"
    source.write_text("temporary fictional source", encoding="utf-8")
    paths = []

    def parser(path):
        paths.append(path)
        raise ParseError(f"parse failed in {path}")

    with pytest.raises(SourceSnapshotError) as exc:
        capture_source_document(source, parser)
    assert paths[0].parent.name not in str(exc.value)
    assert not paths[0].exists()
    assert source.read_text(encoding="utf-8") == "temporary fictional source"


def test_ordinary_parse_error_message_is_retained_without_temp_location(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_bytes(b'"\xff')
    with pytest.raises(SourceSnapshotError, match=r"could not fully read CSV bad\.csv"):
        capture_source_document(source, parse_file)


def test_original_replaced_or_changed_during_parser_fails_closed(tmp_path):
    source = tmp_path / "changing.txt"
    source.write_text("old", encoding="utf-8")
    times = source.stat()
    paths = []

    def parser(path):
        paths.append(path)
        doc = parse_file(path)
        source.write_text("new", encoding="utf-8")
        os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns))
        return doc

    with pytest.raises(SourceSnapshotError, match="original source changed"):
        capture_source_document(source, parser)
    assert source.read_text(encoding="utf-8") == "new"
    assert not paths[0].exists()


def test_modified_private_copy_or_leaked_path_is_not_accepted(tmp_path):
    source = tmp_path / "example.txt"
    source.write_text("source", encoding="utf-8")

    def modifying_parser(path):
        doc = parse_file(path)
        path.chmod(0o600)
        path.write_text("forged", encoding="utf-8")
        return doc

    with pytest.raises(SourceSnapshotError, match="private source snapshot"):
        capture_source_document(source, modifying_parser)
    def leaking_parser(path):
        return replace(parse_file(path), metadata={"unexpected": str(path)})
    with pytest.raises(SourceSnapshotError, match="private snapshot path"):
        capture_source_document(source, leaking_parser)
    assert source.read_text(encoding="utf-8") == "source"


def test_relative_source_keeps_parser_display_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("relative.txt")
    source.write_text("text", encoding="utf-8")
    direct = parse_file(source)
    result = capture_source_document(source, parse_file)
    assert result.source == "relative.txt" == direct.source
    assert result.id == direct.id and result.title == direct.title


def test_symlink_file_or_parent_and_byte_limit_refused_before_parser(tmp_path):
    regular = tmp_path / "ordinary.txt"
    regular.write_bytes(b"abc")
    symlink = tmp_path / "link.txt"
    symlink.symlink_to(regular)
    directory = tmp_path / "directory"
    directory.mkdir()
    inside = directory / "inside.txt"
    inside.write_bytes(b"abc")
    linked_dir = tmp_path / "linked-dir"
    linked_dir.symlink_to(directory, target_is_directory=True)

    def reject_parser(path):
        pytest.fail("unsafe or oversized input reached parser")

    for path in (symlink, linked_dir / "inside.txt"):
        with pytest.raises(SourceSnapshotError):
            capture_source_document(path, reject_parser)
    with pytest.raises(SourceSnapshotError, match="byte limit"):
        capture_source_document(regular, reject_parser, max_file_bytes=2)


def test_nonregular_source_is_rejected_without_opening_fifo(tmp_path):
    source = tmp_path / "pipe"
    os.mkfifo(source)
    with pytest.raises(SourceSnapshotError, match="regular file"):
        capture_source_document(source, parse_file)


def test_actual_ingestion_commits_exact_receipt_and_does_not_keep_stale_identity(app_config, tmp_path):
    import hashlib

    from conftest import FakeEmbeddings

    from lightstack.service import LightStack
    from lightstack.source_reconciliation import reconcile_index
    from lightstack.utils import load_jsonl

    folder = tmp_path / "documents"
    folder.mkdir()
    path = folder / "records.csv"
    original = b"Name,Revenue\r\nAcme,12\r\n"
    revised = b"Name,Revenue\nAcme,12\n"
    path.write_bytes(original)
    app_config.index.capture_source_receipts = True
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([path], with_graph=False).indexed == 1

    def row():
        return load_jsonl(svc.root / "manifest.jsonl")[0]

    before = row()
    assert before["source_receipt"] == {
        "method": "source-bytes-v1", "bytes": len(original), "sha256": hashlib.sha256(original).hexdigest(),
    }
    assert reconcile_index(svc.root, folder, writers_stopped=True).report()["counts"] == {"unchanged": 1}
    assert svc.ingest([path], with_graph=False).skipped == 1
    path.write_bytes(revised)
    assert reconcile_index(svc.root, folder, writers_stopped=True).report()["counts"] == {"changed": 1}
    assert svc.ingest([path], with_graph=False).indexed == 1
    after = row()
    assert after["hash"] == before["hash"]  # extracted text identical, raw bytes changed
    assert after["source_receipt"]["sha256"] == hashlib.sha256(revised).hexdigest()
    assert after["doc_id"] == before["doc_id"] and after["path"] == str(path)
    svc.cfg.index.capture_source_receipts = False
    assert svc.ingest([path], with_graph=False).indexed == 1
    assert "source_receipt" not in row()
    assert reconcile_index(svc.root, folder, writers_stopped=True).report()["counts"] == {"unknown": 1}


def test_arbitrary_document_metadata_cannot_publish_source_receipt(app_config):
    from conftest import FakeEmbeddings

    from lightstack.service import LightStack
    from lightstack.types import Document
    from lightstack.utils import load_jsonl

    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    doc = Document("forged", "/fictional/document.txt", "Document", "text", metadata={
        "source_receipt": {"method": "source-bytes-v1", "bytes": 4, "sha256": "b" * 64},
    })
    assert svc.pipeline.index_documents([doc], with_graph=False).indexed == 1
    assert "source_receipt" not in load_jsonl(svc.root / "manifest.jsonl")[0]
