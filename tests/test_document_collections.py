"""Local versioned retrieval collections: exact indexed scope, never ACLs."""

import json
import os
import sqlite3

import pytest

from lightstack.cache import mark_corpus_revision
from lightstack.document_collections import (
    CollectionConflict,
    CollectionUnavailable,
    DocumentCollections,
)
from lightstack.metadata_filters import MetadataFilter


def _ready(root, ids):
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps({"path": "/private/" + identifier + ".md", "doc_id": identifier, "chunks": 1})
                  for identifier in ids),
        encoding="utf-8",
    )
    mark_corpus_revision(root, ready=True)


def test_empty_list_and_missing_update_do_not_create_store(tmp_path):
    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    assert store.list() == {"scope": "local_retrieval_scope_not_acl", "collections": []}
    assert not store.path.exists()
    with pytest.raises(CollectionUnavailable):
        store.update("col_" + "a"*32, 1, name="Missing", doc_ids=["docA"])
    with pytest.raises(CollectionConflict):
        store.select("col_" + "a"*32, 1)
    assert not store.path.exists()


def test_create_reopen_select_exact_filter_and_no_hidden_paths(tmp_path):
    _ready(tmp_path, ["docB", "docA", "excluded"])
    store = DocumentCollections(tmp_path)
    created = store.create("Finance records", ["docB", "docA"])
    assert created["collection_id"].startswith("col_") and created["version"] == 1
    assert created["doc_ids"] == ["docA", "docB"] and created["status"] == "ready"
    reopened = DocumentCollections(tmp_path)
    listed = reopened.list()
    assert listed["collections"] == [created]
    selection = reopened.select(created["collection_id"], 1)
    assert selection == MetadataFilter(doc_ids=["docA", "docB"])
    assert selection.matches({"doc_id": "docA"})
    assert not selection.matches({"doc_id": "excluded"})
    assert "/private/" not in json.dumps(listed)
    assert b"/private/" not in store.path.read_bytes()
    if os.name == "posix":
        assert store.path.stat().st_mode & 0o777 == 0o600


def test_explicit_version_update_and_old_selection_conflict(tmp_path):
    _ready(tmp_path, ["docA", "docB", "docC"])
    store = DocumentCollections(tmp_path)
    initial = store.create("First", ["docA", "docB"])
    updated = DocumentCollections(tmp_path).update(
        initial["collection_id"], 1, name="Renamed", doc_ids=["docC"],
    )
    assert updated["version"] == 2 and updated["doc_ids"] == ["docC"]
    with pytest.raises(CollectionConflict, match="changed"):
        store.select(initial["collection_id"], 1)
    with pytest.raises(CollectionConflict, match="changed"):
        store.update(initial["collection_id"], 1, name="stale update", doc_ids=["docA"])
    assert store.select(initial["collection_id"], 2).doc_ids == ["docC"]
    assert store.list()["collections"] == [updated]


def test_stale_members_are_not_silently_dropped_and_can_be_explicitly_repaired(tmp_path):
    _ready(tmp_path, ["docA", "docB", "docC"])
    store = DocumentCollections(tmp_path)
    created = store.create("Scope", ["docA", "docB"])
    _ready(tmp_path, ["docA", "docC"])
    [stale] = store.list()["collections"]
    assert stale["status"] == "stale" and stale["doc_ids"] == ["docA", "docB"]
    assert stale["missing_doc_ids"] == ["docB"]
    with pytest.raises(CollectionUnavailable, match="missing indexed"):
        store.select(created["collection_id"], 1)
    repaired = store.update(created["collection_id"], 1, name="Scope", doc_ids=["docC"])
    assert repaired["status"] == "ready" and repaired["version"] == 2
    assert store.select(created["collection_id"], 2).doc_ids == ["docC"]


def test_unchanged_exact_ids_across_ready_revision_resolve_current_indexed_version(tmp_path):
    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    created = store.create("Reusable", ["docA"])
    _ready(tmp_path, ["docA", "docB"])
    assert store.select(created["collection_id"], 1).doc_ids == ["docA"]


@pytest.mark.parametrize("ids", [[], ["docA", "docA"], ["../private"], ["missing"], ["x"*129], ["x"]*17])
def test_invalid_or_missing_members_fail_without_creating_store(tmp_path, ids):
    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    with pytest.raises(CollectionUnavailable):
        store.create("Scope", ids)
    assert not store.path.exists()


@pytest.mark.parametrize("name", ["", " ", " Leading", "name/part", r"C:\private", "<script>", "x"*81,
                                    "secret-" + "a"*64, "\u202ename", "."])
def test_invalid_display_name_fails_without_creating_store(tmp_path, name):
    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    with pytest.raises(CollectionUnavailable, match="display label"):
        store.create(name, ["docA"])
    assert not store.path.exists()


def test_casefold_and_unicode_name_conflicts_are_atomic(tmp_path):
    _ready(tmp_path, ["docA", "docB"])
    store = DocumentCollections(tmp_path)
    original = store.create("Café", ["docA"])
    with pytest.raises(CollectionConflict, match="name"):
        store.create("CAFE\u0301", ["docB"])
    another = store.create("Second", ["docB"])
    with pytest.raises(CollectionConflict, match="name"):
        store.update(another["collection_id"], 1, name="café", doc_ids=["docA"])
    assert store.list()["collections"] == [original, another]


def test_limits_dirty_or_concurrent_revision_do_not_commit(tmp_path, monkeypatch):
    import lightstack.document_collections as module

    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    created = store.create("Scope", ["docA"])
    monkeypatch.setattr(module, "MAX_COLLECTIONS", 1)
    with pytest.raises(CollectionConflict, match="limit"):
        store.create("Other", ["docA"])
    with monkeypatch.context() as patch:
        def changed(_revision):
            mark_corpus_revision(tmp_path, ready=False)
            raise CollectionUnavailable("changed during update")

        patch.setattr(store, "_check_revision", changed)
        with pytest.raises(CollectionUnavailable, match="changed"):
            store.update(created["collection_id"], 1, name="Uncommitted", doc_ids=["docA"])
    with pytest.raises(CollectionUnavailable, match="ready"):
        store.list()
    _ready(tmp_path, ["docA"])
    assert store.list()["collections"] == [created]


def test_invalid_definition_or_symlink_never_overwritten(tmp_path):
    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    store.path.write_bytes(b"invalid sqlite")
    store.path.chmod(0o600)
    with pytest.raises(CollectionUnavailable):
        store.create("Scope", ["docA"])
    assert store.path.read_bytes() == b"invalid sqlite"
    store.path.unlink()
    other = tmp_path / "private-file"
    other.write_bytes(b"never change")
    store.path.symlink_to(other)
    with pytest.raises(CollectionUnavailable):
        store.create("Scope", ["docA"])
    assert other.read_bytes() == b"never change"


def test_tampered_definition_rejected_not_treated_as_empty_scope(tmp_path):
    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    created = store.create("Scope", ["docA"])
    conn = sqlite3.connect(store.path)
    try:
        conn.execute("UPDATE collections SET doc_ids='[]'")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(CollectionUnavailable):
        store.select(created["collection_id"], 1)


def test_actual_indexed_ids_collection_scopes_native_retrieval_and_reset(app_config, tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.retrieval.lexical_rag import search_chunks
    from lightstack.service import LightStack

    source = tmp_path / "first.md"
    source.write_text("Shared record selected by exact indexed ID.", encoding="utf-8")
    other = tmp_path / "other.md"
    other.write_text("Shared record that must remain outside the collection.", encoding="utf-8")
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([source, other], with_graph=False).indexed == 2
    report = svc.source_inventory()
    selected = next(item["doc_id"] for item in report["sources"] if item["display_name"] == "first.md")
    store = DocumentCollections(svc.root)
    created = store.create("Exact scope", [selected])
    source.unlink()
    filtered = search_chunks(svc.lexical, "record", top_k=10, metadata_filter=store.select(created["collection_id"], 1))
    assert filtered and {hit.doc_id for hit in filtered} == {selected}
    assert all(hit.source != str(other) for hit in filtered)
    svc.reset()
    [stale] = store.list()["collections"]
    assert stale["status"] == "stale" and stale["missing_doc_ids"] == [selected]
    with pytest.raises(CollectionUnavailable, match="missing indexed"):
        store.select(created["collection_id"], 1)


def test_manifest_changed_without_marker_still_refuses_selection(tmp_path, monkeypatch):
    _ready(tmp_path, ["docA"])
    store = DocumentCollections(tmp_path)
    created = store.create("Scope", ["docA"])
    original = store._check_revision

    def changed(revision):
        (tmp_path / "manifest.jsonl").write_text(
            json.dumps({"path": "/private/new.md", "doc_id": "docB", "chunks": 1}),
            encoding="utf-8",
        )
        original(revision)

    monkeypatch.setattr(store, "_check_revision", changed)
    with pytest.raises(CollectionUnavailable, match="changed"):
        store.select(created["collection_id"], 1)


def test_competing_version_updates_have_one_atomic_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    _ready(tmp_path, ["docA", "docB"])
    initial = DocumentCollections(tmp_path).create("Scope", ["docA"])

    def update(doc):
        try:
            return DocumentCollections(tmp_path).update(
                initial["collection_id"], 1, name="Scope", doc_ids=[doc],
            )
        except CollectionConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(update, ("docA", "docB")))
    assert sum(result is not None for result in results) == 1
    [definition] = DocumentCollections(tmp_path).list()["collections"]
    assert definition["version"] == 2
    assert definition == next(result for result in results if result is not None)


def test_definition_only_delete_requires_exact_version_and_leaves_index(app_config, tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.service import LightStack

    source = tmp_path / "source.md"
    source.write_text("The record stays indexed.", encoding="utf-8")
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([source], with_graph=False).indexed == 1
    selected = svc.source_inventory()["sources"][0]["doc_id"]
    store = DocumentCollections(svc.root)
    created = store.create("Scope", [selected])
    with pytest.raises(CollectionConflict):
        store.delete(created["collection_id"], 2)
    before = (svc.vector.count(), svc.lexical.count())
    deleted = store.delete(created["collection_id"], 1)
    assert deleted["deleted_definition"] is True
    assert store.list()["collections"] == []
    assert (svc.vector.count(), svc.lexical.count()) == before
    assert source.read_text() == "The record stays indexed."
