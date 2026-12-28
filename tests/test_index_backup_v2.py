"""V2 logical backup preserves qualified receipts and lexical schema, not source files."""

from __future__ import annotations

import hashlib
import json
import unicodedata
import zipfile

import pytest
from conftest import FakeEmbeddings

from lightstack.cache import ready_corpus_revision
from lightstack.index_backup import (
    BackupError,
    _json,
    _lexical_rows,
    _native_lexical_profile,
    _vector_rows,
    export_index_backup,
    verify_index_backup,
)
from lightstack.index_restore import restore_index_backup
from lightstack.retrieval.certified_markdown import bind_certified_markdown, certified_chunk_ids
from lightstack.retrieval.stable_crossrefs import (
    expand_stable_author_links,
    read_committed_reference_manifest,
)
from lightstack.service import LightStack
from lightstack.stores.lexical import LEGACY_PROFILE, TABLE_PROFILE, UNICODE_PROFILE, LexicalStore
from lightstack.stores.vector import VectorStore


def _tree(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).digest() if path.is_file() else None
        for path in root.rglob("*")
    }


def _fixture(config, tmp_path, profile):
    config.index.lexical_profile = profile
    config.index.capture_source_receipts = True
    config.index.capture_cross_references = True
    service = LightStack(config)
    service._embeddings = FakeEmbeddings()
    guide, rules = tmp_path / "guide.md", tmp_path / "rules.md"
    # Decomposed raw evidence must survive; only derived search fields use NFC.
    guide.write_text("Cafe\u0301 guide [details](rules.md#refund)", encoding="utf-8")
    rules.write_text('<a id="refund"></a> Refund terms are thirty days.', encoding="utf-8")
    assert service.ingest([guide, rules], with_graph=False).indexed == 2
    assert all("cross_reference" in row for row in _manifest(service.root))
    # No original source file is available at export or restore time.
    guide.unlink()
    rules.unlink()
    return service, guide, rules


def _manifest(root):
    return [json.loads(line) for line in (root / "manifest.jsonl").read_bytes().splitlines()]


def _canonical(rows):
    return sorted(_json(row) for row in rows)


@pytest.mark.parametrize("profile", [LEGACY_PROFILE, UNICODE_PROFILE])
def test_v2_actual_receipts_and_certificate_round_trip_with_supported_native_profiles(app_config, tmp_path, profile):
    service, guide, rules = _fixture(app_config, tmp_path, profile)
    (service.root / "memory.db").write_text("PRIVATE_MEMORY_FIXTURE")
    derivative_paths = ("vector/ann-profile-v1.json", "ingestion-jobs-v1.sqlite3", "embedding-reuse-v1.sqlite3")
    for name in derivative_paths:
        (service.root / name).write_text("UNTRUSTED_DERIVATIVE_FIXTURE")
    before = _tree(service.root)
    archive, target = tmp_path / "modern.zip", tmp_path / "restored"
    with pytest.raises(BackupError):
        export_index_backup(service.root, archive, writers_stopped=True)  # v1 still refuses modern journal
    assert not archive.exists()
    report = export_index_backup(service.root, archive, writers_stopped=True, version=2)
    assert report["format"].endswith("/v2") and report["lexical_profile"] == profile
    assert report["source_receipts"] == 2 and report["certified_cross_references"] == 2
    assert report == verify_index_backup(archive)
    archive_before = archive.read_bytes()
    restored = restore_index_backup(archive, target, writers_stopped=True)
    assert restored["status"] == "restored" and restored["lexical_profile"] == profile
    assert restored["source_receipts"] == restored["certified_cross_references"] == 2
    assert _tree(service.root) == before and archive.read_bytes() == archive_before
    assert not guide.exists() and not rules.exists()
    assert all(not (target / name).exists() for name in ("memory.db", *derivative_paths))
    assert _manifest(service.root) == _manifest(target)
    assert _native_lexical_profile(target) == profile
    assert _canonical(_lexical_rows(service.root, profile=profile)) == _canonical(_lexical_rows(target, profile=profile))
    assert _canonical(_vector_rows(service.root)) == _canonical(_vector_rows(target))
    marker = ready_corpus_revision(target)
    assert marker != ready_corpus_revision(service.root)
    manifests = _manifest(target)
    vector = VectorStore(target)
    candidates = vector.get_by_ids(list(certified_chunk_ids(manifests)))
    regions = bind_certified_markdown(manifests, candidates, revision_before=marker, revision_after=marker)
    assert len(regions) == 2
    # Real retrieval continues to bind exact file-level cited evidence.
    selected = next(region.item for region in regions if region.item.source == str(guide))
    assert not unicodedata.is_normalized("NFC", selected.text)
    linked = expand_stable_author_links(
        [selected], vector.get_by_ids, lambda revision: read_committed_reference_manifest(target, revision),
        lambda: ready_corpus_revision(target), expected_revision=marker,
    )
    assert len(linked) == 1 and linked[0].item.source == str(rules)
    query = "café" if profile == UNICODE_PROFILE else "guide"
    original_hits = LexicalStore(service.root, profile).search(query, kind="chunk")
    restored_hits = LexicalStore(target, profile).search(query, kind="chunk")
    assert original_hits and restored_hits
    assert [row["id"] for row in original_hits] == [row["id"] for row in restored_hits]
    assert restored_hits[0]["text"] == selected.text


def _rewrite(archive, destination, update):
    with zipfile.ZipFile(archive) as source:
        files = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(files["backup.json"])
    update(files, metadata)
    for key in metadata["members"]:
        value = files[key]
        entry = {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        if key in {"lexical.jsonl", "vector.jsonl"}:
            entry["rows"] = len(value.splitlines())
        metadata["members"][key] = entry
    files["backup.json"] = _json(metadata)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as out:
        for name, data in files.items():
            out.writestr(name, data)


def _modify_manifest(files, metadata, field):
    rows = [json.loads(line) for line in files["manifest.jsonl"].splitlines()]
    if field == "invalid_receipt":
        rows[0]["source_receipt"]["bytes"] = True
    elif field == "crossref_receipt_mismatch":
        rows[0]["cross_reference"]["sha256"] = "0" * 64
    elif field == "raw_binding_mismatch":
        # Internally consistent receipt+certificate, but not the indexed raw text.
        rows[0]["source_receipt"]["sha256"] = rows[0]["cross_reference"]["sha256"] = "0" * 64
    elif field == "missing_chunk":
        rows[0]["cross_reference"]["chunk_id"] = "unknown"
    elif field == "unknown_field":
        rows[0]["future_capability"] = True
    elif field == "wrong_title":
        rows[0]["title"] = "unrelated"
    elif field == "table_profile":
        metadata["lexical_profile"] = TABLE_PROFILE
    elif field == "wrong_ordinal":
        raw = [json.loads(line) for line in files["vector.jsonl"].splitlines()]
        raw[0]["ordinal"] = 4
        files["vector.jsonl"] = b"".join(_json(row) + b"\n" for row in raw)
    files["manifest.jsonl"] = b"".join(_json(row) + b"\n" for row in rows)


@pytest.mark.parametrize("field", [
    "invalid_receipt", "crossref_receipt_mismatch", "raw_binding_mismatch", "missing_chunk",
    "unknown_field", "wrong_title", "table_profile", "wrong_ordinal",
])
def test_rehashed_modern_archive_with_invalid_proof_or_profile_refused(app_config, tmp_path, field):
    service, _, _ = _fixture(app_config, tmp_path, UNICODE_PROFILE)
    archive, bad, target = tmp_path / "modern.zip", tmp_path / "bad.zip", tmp_path / "no-index"
    export_index_backup(service.root, archive, writers_stopped=True, version=2)
    _rewrite(archive, bad, lambda files, metadata: _modify_manifest(files, metadata, field))
    with pytest.raises(BackupError):
        verify_index_backup(bad)
    with pytest.raises(BackupError):
        restore_index_backup(bad, target, writers_stopped=True)
    assert not target.exists()


def test_table_profile_refuses_v2_without_publication(app_config, tmp_path):
    service, _, _ = _fixture(app_config, tmp_path, TABLE_PROFILE)
    archive = tmp_path / "unsupported.zip"
    with pytest.raises(BackupError, match="lexical index profile"):
        export_index_backup(service.root, archive, writers_stopped=True, version=2)
    assert not archive.exists()


def test_v2_records_missing_receipts_without_inventing_them(app_config, tmp_path):
    app_config.index.lexical_profile = UNICODE_PROFILE
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    source = tmp_path / "ordinary.md"
    source.write_text("Uncertified local evidence.")
    assert service.ingest([source], with_graph=False).indexed == 1
    archive, target = tmp_path / "modern.zip", tmp_path / "restored"
    report = export_index_backup(service.root, archive, writers_stopped=True, version=2)
    assert report["source_receipts"] == report["certified_cross_references"] == 0
    restore_index_backup(archive, target, writers_stopped=True)
    assert "source_receipt" not in _manifest(target)[0]


def test_v2_empty_unicode_index_retains_known_schema(app_config, tmp_path):
    from lightstack.types import Document

    app_config.index.lexical_profile = UNICODE_PROFILE
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    item = Document("fixture", "fictional.md", "Fixture", "Previous evidence.")
    assert service.pipeline.index_documents([item], with_graph=False).indexed == 1
    assert service.pipeline.index_documents([Document(item.id, item.source, item.title, "")], with_graph=False).indexed == 1
    archive, target = tmp_path / "empty.zip", tmp_path / "new-empty"
    report = export_index_backup(service.root, archive, writers_stopped=True, version=2)
    assert report["chunks"] == 0 and report["lexical_profile"] == UNICODE_PROFILE
    restore_index_backup(archive, target, writers_stopped=True)
    assert _native_lexical_profile(target) == UNICODE_PROFILE
    assert list(_lexical_rows(target, profile=UNICODE_PROFILE)) == list(_vector_rows(target)) == []


def test_v2_refuses_ambiguous_native_lexical_multivalue_row(app_config, tmp_path):
    import tantivy

    service, _, _ = _fixture(app_config, tmp_path, LEGACY_PROFILE)
    rows = list(_lexical_rows(service.root))
    selected = next(row for row in rows if row["kind"] == "chunk")
    index = service.lexical._open()
    writer = index.writer()
    writer.delete_documents_by_term("id", selected["id"])
    doc = {key: [value] for key, value in selected.items()}
    doc["body"].append("Unrepresented extra body value.")
    writer.add_document(tantivy.Document(**doc))
    writer.commit()
    writer.wait_merging_threads()
    index.reload()
    target = tmp_path / "ambiguous.zip"
    with pytest.raises(BackupError, match="multiplicity"):
        export_index_backup(service.root, target, writers_stopped=True, version=2)
    assert not target.exists()


def test_v2_refuses_native_vector_schema_with_unrepresented_column(app_config, tmp_path):
    import lancedb

    service, _, _ = _fixture(app_config, tmp_path, UNICODE_PROFILE)
    table = lancedb.connect(str(service.root / "vector")).open_table("chunks")
    table.add_columns({"extra_column": "'unrepresented extra value'"})
    target = tmp_path / "unsupported.zip"
    with pytest.raises(BackupError, match="vector row schema"):
        export_index_backup(service.root, target, writers_stopped=True, version=2)
    assert not target.exists()


def test_v2_native_pdf_receipt_and_locations_preserved_and_forged_coverage_refused(app_config, tmp_path):
    pytest.importorskip("pypdfium2")
    from test_precise_ingestion_locations import _pdf

    from lightstack.index_doctor import inspect_index

    app_config.index.capture_source_receipts = True
    app_config.index.lexical_profile = UNICODE_PROFILE
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    source = tmp_path / "fictional.pdf"
    source.write_bytes(_pdf(["First page private note", "", "Third page private note"]))
    assert service.ingest([source], with_graph=False).indexed == 1
    source.unlink()
    archive, target = tmp_path / "modern.zip", tmp_path / "restored"
    report = export_index_backup(service.root, archive, writers_stopped=True, version=2)
    assert report["source_receipts"] == 1 and report["certified_cross_references"] == 0
    restore_index_backup(archive, target, writers_stopped=True)
    diagnostic = inspect_index(target)
    assert diagnostic["status"] == "healthy" and diagnostic["physical_coverage"]["status"] == "match"
    assert diagnostic["physical_coverage"]["counts"]["recorded_residual_locations"] == 1
    assert _manifest(target)[0]["extraction"]["textless_pages"] == [2]

    def change_residual(files, metadata):
        row = json.loads(files["manifest.jsonl"])
        row["extraction"]["textless_pages"] = [1]
        files["manifest.jsonl"] = _json(row) + b"\n"

    bad = tmp_path / "bad-coverage.zip"
    _rewrite(archive, bad, change_residual)
    with pytest.raises(BackupError, match="physical page membership"):
        verify_index_backup(bad)
    with pytest.raises(BackupError):
        restore_index_backup(bad, tmp_path / "not-created", writers_stopped=True)
    assert not (tmp_path / "not-created").exists()


def test_v2_refuses_empty_manifest_with_native_artifacts(app_config, tmp_path):
    from lightstack.types import Document

    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    item = Document("fixture", "fictional.md", "Fixture", "Previous evidence.")
    assert service.pipeline.index_documents([item], with_graph=False).indexed == 1
    assert service.pipeline.index_documents([Document(item.id, item.source, item.title, "")], with_graph=False).indexed == 1
    (service.root / "manifest.jsonl").write_text("")
    target = tmp_path / "unsupported.zip"
    with pytest.raises(BackupError, match="publication guard"):
        export_index_backup(service.root, target, writers_stopped=True, version=2)
    assert not target.exists()


def test_v2_refuses_invalidated_graph_even_without_graph_db(app_config, tmp_path):
    service, _, _ = _fixture(app_config, tmp_path, LEGACY_PROFILE)
    (service.root / "graph-invalidated").touch()
    archive = tmp_path / "unsupported.zip"
    with pytest.raises(BackupError):
        export_index_backup(service.root, archive, writers_stopped=True, version=2)
    assert not archive.exists()


def test_v2_cli_explicit_opt_in_and_autodetected_restore(app_config, tmp_path):
    from typer.testing import CliRunner

    from lightstack.cli import app

    service, _, _ = _fixture(app_config, tmp_path, UNICODE_PROFILE)
    archive, target = tmp_path / "modern.zip", tmp_path / "restored"
    cli = CliRunner()
    base = ["index-backup", "--root", str(service.root), "--writers-stopped", str(archive)]
    assert cli.invoke(app, base).exit_code != 0 and not archive.exists()
    result = cli.invoke(app, [*base, "--version", "2"])
    assert result.exit_code == 0, result.output
    exported = json.loads(result.output)
    assert exported["format"].endswith("/v2")
    verified = cli.invoke(app, ["index-backup-verify", str(archive)])
    assert verified.exit_code == 0 and json.loads(verified.output) == exported
    restored = cli.invoke(app, ["index-backup-restore", str(archive), str(target), "--writers-stopped"])
    assert restored.exit_code == 0, restored.output
    assert json.loads(restored.output)["lexical_profile"] == UNICODE_PROFILE
