"""Actual SDK/CLI collection queries keep exact scopes and operation gates."""

import json

import pytest
from conftest import FakeEmbeddings, FakeLLM
from typer.testing import CliRunner

from lightstack import cli
from lightstack.cache import mark_corpus_revision
from lightstack.document_collections import (
    COLLECTIONS_FILE,
    CollectionConflict,
    CollectionUnavailable,
    DocumentCollections,
)
from lightstack.metadata_filters import MetadataFilter
from lightstack.service import LightStack, ServiceBusy


def _service(app_config, tmp_path, *, enabled=True):
    app_config.index.document_collections_enabled = enabled
    app_config.agent.evidence_grading = False
    app_config.rerank.provider = "none"
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "The selected indexed record [S1]."}] * 8)
    target = tmp_path / "selected.md"
    target.write_text("Shared record from the selected source.", encoding="utf-8")
    other = tmp_path / "other.md"
    other.write_text("Shared record from a source outside the collection.", encoding="utf-8")
    assert svc.ingest([target, other], with_graph=False).indexed == 2
    ids = {row["display_name"]: row["doc_id"] for row in svc.source_inventory()["sources"]}
    return svc, ids, target, other


def test_sdk_collection_feature_defaults_off_and_never_creates_store(app_config, tmp_path):
    svc, ids, _, _ = _service(app_config, tmp_path, enabled=False)
    with pytest.raises(CollectionUnavailable, match="disabled"):
        svc.list_collections()
    with pytest.raises(CollectionUnavailable, match="disabled"):
        svc.create_collection("Scope", [ids["selected.md"]])
    with pytest.raises(CollectionUnavailable, match="disabled"):
        svc.query("record", mode="lexical", collection_id="col_" + "a"*32, collection_version=1)
    assert not (svc.root / COLLECTIONS_FILE).exists()
    assert not svc._llm.calls


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_actual_sdk_collection_query_uses_only_exact_selected_scope_never_history_or_cache(
    app_config, tmp_path, monkeypatch, mode,
):
    svc, ids, target, other = _service(app_config, tmp_path)
    created = svc.create_collection("Scope", [ids["selected.md"]])
    svc.cfg.cache.enabled = True
    svc.cfg.cache.evidence_enabled = True

    def forbidden(*args, **kwargs):
        pytest.fail("collection query must not use cache/history/graph paths")

    monkeypatch.setattr(LightStack, "cache", property(forbidden))
    monkeypatch.setattr(LightStack, "memory", property(forbidden))
    monkeypatch.setattr(LightStack, "recall", property(forbidden))
    monkeypatch.setattr(LightStack, "graph", property(forbidden))
    monkeypatch.setattr(svc, "_get_evidence_cache", forbidden)
    answer = svc.query(
        "record", mode=mode, collection_id=created["collection_id"],
        collection_version=created["version"], use_cache=True,
    )
    assert answer.citations and {citation.source for citation in answer.citations} == {str(target)}
    assert all(citation.source != str(other) for citation in answer.citations)


@pytest.mark.parametrize("kwargs", [
    {"mode": "auto"}, {"mode": "agentic"}, {"mode": "graph"}, {"mode": "global"}, {"mode": "sql"},
    {"mode": "lexical", "session_id": "history"},
    {"mode": "lexical", "metadata_filter": MetadataFilter(doc_ids=["other"])},
])
def test_collection_rejects_non_direct_modes_or_competing_scope_before_retrieval(app_config, tmp_path, kwargs):
    svc, ids, _, _ = _service(app_config, tmp_path)
    created = svc.create_collection("Scope", [ids["selected.md"]])
    with pytest.raises(CollectionUnavailable, match="Collections require"):
        svc.query("record", collection_id=created["collection_id"], collection_version=1, **kwargs)
    assert not svc._llm.calls


def test_collection_version_missing_or_stale_never_falls_back_to_default_scope(app_config, tmp_path):
    svc, ids, _, _ = _service(app_config, tmp_path)
    created = svc.create_collection("Scope", [ids["selected.md"]])
    updated = svc.update_collection(created["collection_id"], 1, name="Updated", doc_ids=[ids["other.md"]])
    with pytest.raises(CollectionUnavailable):
        svc.query("record", mode="lexical", collection_id=created["collection_id"])
    with pytest.raises(CollectionConflict):
        svc.query("record", mode="lexical", collection_id=created["collection_id"], collection_version=1)
    svc.reset()
    assert svc.list_collections()["collections"][0]["status"] == "stale"
    with pytest.raises(CollectionUnavailable, match="missing indexed"):
        svc.query("record", mode="lexical", collection_id=updated["collection_id"], collection_version=2)
    assert not svc._llm.calls


def test_selection_and_stream_hold_one_read_gate_against_definition_and_index_writers(
    app_config, tmp_path, monkeypatch,
):
    svc, ids, _, _ = _service(app_config, tmp_path)
    created = svc.create_collection("Scope", [ids["selected.md"]])
    original = DocumentCollections.select
    seen = []

    def guarded_selection(store, collection_id, version):
        with pytest.raises(ServiceBusy):
            svc.reset()
        seen.append(True)
        return original(store, collection_id, version)

    monkeypatch.setattr(DocumentCollections, "select", guarded_selection)
    events = svc.stream_query("record", mode="lexical", collection_id=created["collection_id"], collection_version=1)
    try:
        assert next(events)["type"] == "start" and seen == [True]
        with pytest.raises(ServiceBusy):
            svc.update_collection(created["collection_id"], 1, name="Busy", doc_ids=[ids["other.md"]])
        with pytest.raises(ServiceBusy):
            svc.delete_collection(created["collection_id"], 1)
        with pytest.raises(ServiceBusy):
            svc.reset()
        rest = list(events)
        assert rest[-1]["error"] is None
    finally:
        events.close()
    assert svc.update_collection(created["collection_id"], 1, name="Ready", doc_ids=[ids["other.md"]])["version"] == 2


def test_actual_native_membership_mismatch_refused_before_model(app_config, tmp_path):
    svc, ids, _, _ = _service(app_config, tmp_path)
    chosen = ids["selected.md"]
    created = svc.create_collection("Scope", [chosen])
    # Deliberately simulate a corrupt native store without republishing the
    # manifest. A declared document alone is not evidence of native membership.
    svc.vector.delete_doc(chosen)
    with pytest.raises(CollectionUnavailable, match="membership"):
        svc.query("record", mode="lexical", collection_id=created["collection_id"], collection_version=1)
    assert not svc._llm.calls


def test_changed_ready_revision_between_selection_and_core_fails_closed(app_config, tmp_path, monkeypatch):
    svc, ids, _, _ = _service(app_config, tmp_path)
    created = svc.create_collection("Scope", [ids["selected.md"]])
    resolve = svc._resolve_collection_scope

    def changed(*args):
        selected, revision = resolve(*args)
        mark_corpus_revision(svc.root, ready=True)
        return selected, revision

    monkeypatch.setattr(svc, "_resolve_collection_scope", changed)
    with pytest.raises(CollectionUnavailable, match="query unavailable"):
        svc.query("record", mode="lexical", collection_id=created["collection_id"], collection_version=1)
    assert not svc._llm.calls
    # The failed read must release the operation gate.
    assert svc.delete_collection(created["collection_id"], 1)["deleted_definition"]


def test_cli_explicit_definition_crud_and_versioned_query(app_config, tmp_path, monkeypatch):
    svc, ids, target, other = _service(app_config, tmp_path)
    monkeypatch.setattr(cli, "_service", lambda _: svc)
    runner = CliRunner()
    sources = runner.invoke(cli.app, ["sources"])
    assert sources.exit_code == 0 and str(target.parent) not in sources.stdout
    created = runner.invoke(cli.app, ["collection-create", "CLI scope", "--doc-id", ids["selected.md"]])
    assert created.exit_code == 0, created.output
    definition = json.loads(created.stdout)
    listed = runner.invoke(cli.app, ["collections"])
    assert json.loads(listed.stdout)["collections"] == [definition]
    identifier = definition["collection_id"]
    missing_version = runner.invoke(cli.app, ["query", "record", "--mode", "lexical", "--collection-id", identifier])
    assert missing_version.exit_code == 2
    invalid_mode = runner.invoke(cli.app, ["query", "record", "--collection-id", identifier, "--collection-version", "1"])
    assert invalid_mode.exit_code == 2
    assert not svc._llm.calls

    for stream_flag in ("--stream", "--no-stream"):
        result = runner.invoke(cli.app, [
            "query", "record", "--mode", "lexical", "--collection-id", identifier,
            "--collection-version", "1", stream_flag,
        ])
        assert result.exit_code == 0, result.output
        assert "selected indexed record" in result.stdout

    updated = runner.invoke(cli.app, [
        "collection-update", identifier, "--version", "1", "--name", "Updated",
        "--doc-id", ids["other.md"],
    ])
    assert updated.exit_code == 0 and json.loads(updated.stdout)["version"] == 2
    stale = runner.invoke(cli.app, [
        "query", "record", "--mode", "lexical", "--collection-id", identifier,
        "--collection-version", "1", "--no-stream",
    ])
    assert stale.exit_code == 2 and "changed" in stale.stderr
    before = (svc.vector.count(), svc.lexical.count(), target.read_bytes(), other.read_bytes())
    deletion = runner.invoke(cli.app, ["collection-delete", identifier, "--version", "2"])
    assert deletion.exit_code == 0 and json.loads(deletion.stdout)["deleted_definition"]
    assert (svc.vector.count(), svc.lexical.count(), target.read_bytes(), other.read_bytes()) == before


def test_collection_stream_preserves_explicit_packet_and_redacted_receipt_options(app_config, tmp_path):
    from lightstack.answer_packet import verify_answer_packet
    from lightstack.operational_receipts import ReceiptStore

    svc, ids, _, _ = _service(app_config, tmp_path)
    collection = svc.create_collection("Private collection label", [ids["selected.md"]])
    events = list(svc.stream_query(
        "record", mode="lexical", collection_id=collection["collection_id"], collection_version=1,
        inspect_citations=True, record_answer_packet=True, record_receipt=True,
    ))
    done = events[-1]
    assert done["error"] is None and done["citations"] and done["citation_scope"]
    refs = [row["ref_id"] for row in done["citations"]]
    packet = svc.export_evidence_packet(done["citation_scope"], refs, include_answer=True)
    assert packet is not None and verify_answer_packet(packet)
    assert packet["answer_included"] and packet["answer"] == done["answer"]
    receipts = ReceiptStore(svc.root, enabled=True).read()
    assert receipts and receipts[-1]["outcome"] == "completed"
    encoded = json.dumps(receipts)
    assert collection["collection_id"] not in encoded and collection["name"] not in encoded
    assert ids["selected.md"] not in encoded
