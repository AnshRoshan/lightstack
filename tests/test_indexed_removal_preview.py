"""Read-only indexed removal admission against actual local native stores."""

from __future__ import annotations

import hashlib
import json

import pytest
from conftest import FakeEmbeddings

from lightstack import indexed_removal
from lightstack.cache import mark_corpus_revision, ready_corpus_revision
from lightstack.indexed_removal import RemovalPreviewUnavailable, preview_indexed_removal
from lightstack.service import LightStack


def _tree(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        for path in root.rglob("*")
    }


def _indexed(app_config, tmp_path, count=2):
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    names = [tmp_path / f"PRIVATE_ORIGINAL_{i}.md" for i in range(count)]
    for i, file in enumerate(names):
        file.write_text(f"PRIVATE_CONTENT_{i} indexed policy and local authorization. " * 30)
    assert svc.ingest(names, with_graph=False).indexed == count
    rows = [json.loads(line) for line in (svc.root / "manifest.jsonl").read_text().splitlines()]
    for file in names:
        file.unlink()
    return svc, rows


@pytest.fixture
def corpus(app_config, tmp_path):
    return _indexed(app_config, tmp_path)


def _preview(svc, doc, **kwargs):
    return preview_indexed_removal(
        svc.root, doc, graph_enabled=False, writers_stopped=True, **kwargs,
    )


def test_actual_preview_complete_exact_counts_and_no_source_or_index_mutation(corpus):
    svc, rows = corpus
    doc = rows[0]["doc_id"]
    marker = ready_corpus_revision(svc.root)
    before = _tree(svc.root)
    report = _preview(svc, doc, expected_revision=marker)
    assert report["method"] == "indexed-document-removal-preview-v1"
    assert report["document_id"] == doc and report["ready_revision"] == marker
    assert report["state"] == "eligible_for_review" and report["blockers"] == []
    assert report["native_membership_verified"] and not report["removal_performed"]
    assert report["counts"] == {
        "declared_chunks": rows[0]["chunks"], "lexical_chunks": rows[0]["chunks"],
        "lexical_pages": 1, "vector_chunks": rows[0]["chunks"],
        "remaining_documents": 1, "remaining_declared_chunks": rows[1]["chunks"],
    }
    assert "invalidate_answer_evidence_and_citation_snapshot_scopes" in report["required_before_actual_removal"]
    assert "withhold_stale_collection_and_revision_pin_queries" in report["required_before_actual_removal"]
    encoded = json.dumps(report)
    for value in (str(svc.root), "PRIVATE_ORIGINAL", "PRIVATE_CONTENT", rows[0]["path"], rows[0]["hash"]):
        assert value not in encoded
    assert _tree(svc.root) == before


@pytest.mark.parametrize("document_id", ["", "../source", "d*ir", "a" * 129, "d\x00", ["doc"]])
def test_only_exact_bounded_document_identifier(corpus, document_id):
    svc, _ = corpus
    with pytest.raises(RemovalPreviewUnavailable, match="exact"):
        _preview(svc, document_id)


def test_scope_authority_and_revision_are_strict(corpus):
    svc, rows = corpus
    with pytest.raises(RemovalPreviewUnavailable, match="stable"):
        preview_indexed_removal(svc.root, rows[0]["doc_id"], graph_enabled=False)
    with pytest.raises(RemovalPreviewUnavailable, match="revision"):
        _preview(svc, rows[0]["doc_id"], expected_revision="dirty:" + "a" * 32)
    with pytest.raises(RemovalPreviewUnavailable, match="stable"):
        preview_indexed_removal(
            svc.root, rows[0]["doc_id"], graph_enabled=False, graph_backend=[], writers_stopped=True,
        )
    changed = _preview(svc, rows[0]["doc_id"], expected_revision="ready:" + "a" * 32)
    assert changed["state"] == "blocked"
    assert changed["blockers"] == ["expected_revision_changed"]
    absent = _preview(svc, "nonexistent-id")
    assert absent["state"] == "blocked" and absent["blockers"] == ["selected_document_missing"]


def test_missing_legacy_dirty_and_pending_never_create_or_mutate(corpus, tmp_path):
    svc, rows = corpus
    root = tmp_path / "absent"
    result = preview_indexed_removal(root, "doc", graph_enabled=False, writers_stopped=True)
    assert result["blockers"] == ["local_index_root_unavailable"] and not root.exists()
    marker = svc.root / "cache-revision"
    marker.unlink()
    before = _tree(svc.root)
    assert _preview(svc, rows[0]["doc_id"])["blockers"] == ["ready_revision_required"]
    assert _tree(svc.root) == before
    mark_corpus_revision(svc.root, ready=False)
    before = _tree(svc.root)
    assert _preview(svc, rows[0]["doc_id"])["blockers"] == ["publication_pending_or_invalid"]
    assert _tree(svc.root) == before
    mark_corpus_revision(svc.root, ready=True)
    rows[0]["pending"] = True
    (svc.root / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    before = _tree(svc.root)
    result = _preview(svc, rows[0]["doc_id"])
    assert result["blockers"] == ["manifest_pending_or_unverified"]
    assert result["ready_revision"] is None
    assert _tree(svc.root) == before


def test_last_document_or_last_indexed_evidence_explicitly_blocked(app_config, tmp_path):
    svc, rows = _indexed(app_config, tmp_path, count=1)
    doc = rows[0]["doc_id"]
    reason = "last_document_or_last_indexed_evidence_requires_empty_index_protocol"
    result = _preview(svc, doc)
    assert result["state"] == "blocked" and reason in result["blockers"]
    assert result["native_membership_verified"]
    empty = {"path": str(tmp_path / "missing.md"), "doc_id": "empty-source", "chunks": 0}
    (svc.root / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in [*rows, empty]))
    result = _preview(svc, doc)
    assert result["counts"]["remaining_documents"] == 1
    assert result["counts"]["remaining_declared_chunks"] == 0
    assert reason in result["blockers"]
    empty_result = _preview(svc, "empty-source")
    assert "selected_document_has_no_indexed_chunks" in empty_result["blockers"]
    assert empty_result["native_membership_verified"]


def test_equal_native_counts_but_wrong_chunk_identity_is_blocked(corpus):
    svc, rows = corpus
    table = svc.vector._open_existing()
    original = table.search().limit(1).to_list()[0]
    table.delete(f"id = '{original['id']}'")
    table.add([{**original, "id": "different-chunk-same-count"}])
    before = _tree(svc.root)
    result = _preview(svc, rows[0]["doc_id"])
    assert not result["native_membership_verified"]
    assert "native_manifest_or_chunk_identity_mismatch" in result["blockers"]
    assert result["state"] == "blocked"
    assert _tree(svc.root) == before


def test_lexical_orphan_page_blocks_whole_corpus_admission(corpus):
    svc, rows = corpus
    svc.lexical.add([{
        "id": "orphan-page", "doc_id": "not-in-manifest", "kind": "page",
        "text": "orphan", "source": "not-an-original-path",
    }])
    result = _preview(svc, rows[0]["doc_id"])
    assert not result["native_membership_verified"]
    assert "native_manifest_or_chunk_identity_mismatch" in result["blockers"]


def test_native_metadata_and_bounded_scan_block(corpus, monkeypatch):
    svc, rows = corpus
    svc.vector.set_meta(dim=999)
    result = _preview(svc, rows[0]["doc_id"])
    assert "native_manifest_or_chunk_identity_mismatch" in result["blockers"]
    assert not result["native_membership_verified"]
    monkeypatch.setattr("lightstack.index_doctor.MAX_INDEX_ROWS", 0)
    result = _preview(svc, rows[0]["doc_id"])
    assert "native_membership_exceeds_inspection_bound" in result["blockers"]
    assert result["counts"]["lexical_chunks"] is None


def test_graph_configuration_manifest_and_artifacts_explicitly_block(corpus):
    svc, rows = corpus
    doc = rows[0]["doc_id"]
    configured = preview_indexed_removal(svc.root, doc, graph_enabled=True, writers_stopped=True)
    assert "configured_graph_support_requires_removal_protocol" in configured["blockers"]
    remote = _preview(svc, doc, graph_backend="neo4j")
    assert "configured_graph_support_requires_removal_protocol" in remote["blockers"]
    rows[1]["graph_indexed"] = True
    (svc.root / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    assert "graph_derivatives_or_pending_state_require_review" in _preview(svc, doc)["blockers"]
    rows[1]["graph_indexed"] = False
    (svc.root / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    (svc.root / "graph-invalidated").touch()
    assert "graph_derivatives_or_pending_state_require_review" in _preview(svc, doc)["blockers"]


@pytest.mark.parametrize("artifact,reason", [
    ("memory.db", "unscoped_conversation_or_recall_state_requires_review"),
    ("memory.db-wal", "unscoped_conversation_or_recall_state_requires_review"),
    ("recall", "unscoped_conversation_or_recall_state_requires_review"),
    ("ingestion-jobs-v1.sqlite3", "ingestion_job_state_requires_review"),
    ("ingestion-jobs-v1.sqlite3-journal", "ingestion_job_state_requires_review"),
])
def test_unscoped_memory_recall_or_job_artifact_not_opened(corpus, tmp_path, artifact, reason):
    svc, rows = corpus
    external = tmp_path / "secret-other-file"
    external.write_text("PRIVATE_EXTERNAL_CONTENT")
    (svc.root / artifact).symlink_to(external)
    result = _preview(svc, rows[0]["doc_id"])
    assert reason in result["blockers"] and result["state"] == "blocked"
    assert "PRIVATE_EXTERNAL" not in json.dumps(result)
    assert external.read_text() == "PRIVATE_EXTERNAL_CONTENT"


def test_publication_changed_mid_native_scan_no_reviewable_result(corpus, monkeypatch):
    svc, rows = corpus
    original = indexed_removal._lexical

    def changed(root):
        result = original(root)
        mark_corpus_revision(root, ready=True)
        return result

    monkeypatch.setattr(indexed_removal, "_lexical", changed)
    result = _preview(svc, rows[0]["doc_id"])
    assert result["ready_revision"] is None and not result["native_membership_verified"]
    assert "publication_changed_during_preview" in result["blockers"]


def test_derivative_artifact_appearing_during_preview_blocks_even_without_marker_change(corpus, monkeypatch):
    svc, rows = corpus
    original = indexed_removal._lexical

    def changed(root):
        result = original(root)
        (root / "memory.db").touch()
        return result

    monkeypatch.setattr(indexed_removal, "_lexical", changed)
    marker = ready_corpus_revision(svc.root)
    result = _preview(svc, rows[0]["doc_id"])
    assert result["ready_revision"] == marker
    assert result["state"] == "blocked"
    assert "unscoped_conversation_or_recall_state_requires_review" in result["blockers"]


def test_exact_collection_impact_is_redacted_and_does_not_change_definitions(corpus):
    from lightstack.document_collections import DocumentCollections

    svc, rows = corpus
    doc, other = (row["doc_id"] for row in rows)
    store = DocumentCollections(svc.root)
    # A previously retained member is missing now. Retain that definition in
    # the preview instead of silently dropping the missing member.
    journal = svc.root / "manifest.jsonl"
    original = journal.read_bytes()
    historical = {"doc_id": "former", "chunks": 0, "path": "/fictional/historical.md"}
    journal.write_bytes(original.rstrip(b"\n") + b"\n" + json.dumps(historical).encode() + b"\n")
    created = [
        store.create("PRIVATE_STALE_COLLECTION", [doc, "former"]),
        store.create("PRIVATE_READY_COLLECTION", [doc]),
        store.create("PRIVATE_OTHER_COLLECTION", [other]),
    ]
    journal.write_bytes(original)
    mark_corpus_revision(svc.root, ready=True)
    before = _tree(svc.root)
    report = _preview(svc, doc)
    assert report["collection_impact"] == {
        "referencing_definitions": 2, "already_stale": 1, "would_become_stale": 1,
    }
    assert report["state"] == "blocked" and report["native_membership_verified"]
    assert report["blockers"] == ["collection_definitions_reference_selected_document"]
    assert not report["removal_performed"]
    encoded = json.dumps(report)
    for row in created:
        assert row["name"] not in encoded and row["collection_id"] not in encoded
    assert other not in encoded and '"former"' not in encoded
    assert _tree(svc.root) == before
    for row in created[:2]:
        store.delete(row["collection_id"], row["version"])
    reviewed = _preview(svc, doc)
    assert reviewed["collection_impact"] == {
        "referencing_definitions": 0, "already_stale": 0, "would_become_stale": 0,
    }
    assert reviewed["state"] == "eligible_for_review"
    assert store.select(created[2]["collection_id"], 1).doc_ids == [other]


@pytest.mark.parametrize("case", ["orphan_journal", "wal", "malformed", "symlink"])
def test_unverified_collection_store_is_not_zero_impact(corpus, case, tmp_path):
    from lightstack.document_collections import DocumentCollections

    svc, rows = corpus
    store = DocumentCollections(svc.root)
    if case == "orphan_journal":
        store.path.with_name(store.path.name + "-journal").touch()
    elif case == "wal":
        store.create("Fictional collection", [rows[0]["doc_id"]])
        store.path.with_name(store.path.name + "-wal").touch()
    elif case == "malformed":
        store.path.write_bytes(b"not a SQLite archive")
        store.path.chmod(0o600)
    else:
        target = tmp_path / "unrelated"
        target.write_text("PRIVATE_COLLECTION_FILE")
        store.path.symlink_to(target)
    before = _tree(svc.root)
    report = _preview(svc, rows[0]["doc_id"])
    assert report["collection_impact"] is None
    assert report["blockers"] == ["collection_membership_unverified"]
    assert report["state"] == "blocked" and not report["removal_performed"]
    assert "PRIVATE_COLLECTION_FILE" not in json.dumps(report)
    assert _tree(svc.root) == before


@pytest.mark.parametrize("preexisting", [False, True])
def test_collection_changes_without_revision_rotation_invalidate_observation(corpus, monkeypatch, preexisting):
    from lightstack.document_collections import DocumentCollections

    svc, rows = corpus
    doc, other = (row["doc_id"] for row in rows)
    store = DocumentCollections(svc.root)
    if preexisting:
        prior = store.create("Other only", [other])
    marker = ready_corpus_revision(svc.root)
    original = indexed_removal._lexical

    def changed(root):
        state = original(root)
        if preexisting:
            store.update(prior["collection_id"], 1, name="Now selected", doc_ids=[doc])
        else:
            store.create("New selection", [doc])
        return state

    monkeypatch.setattr(indexed_removal, "_lexical", changed)
    report = _preview(svc, doc, expected_revision=marker)
    assert report["ready_revision"] == marker
    assert report["native_membership_verified"]
    assert report["collection_impact"] is None
    assert report["state"] == "blocked" and report["blockers"] == ["collection_membership_unverified"]
