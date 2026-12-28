"""Native metadata prefilter regressions against real Tantivy and LanceDB."""

from __future__ import annotations

import json
from unittest.mock import Mock

import numpy as np
import pytest
from conftest import FakeEmbeddings, FakeLLM
from fastapi.testclient import TestClient

from lightstack.cache import mark_corpus_revision
from lightstack.metadata_filters import FilterUnavailable, MetadataFilter
from lightstack.retrieval.vector_rag import hybrid_search, semantic_search
from lightstack.service import LightStack
from lightstack.stores.lexical import LexicalStore
from lightstack.stores.vector import VectorStore
from lightstack.types import Document, DocumentSegment
from lightstack.web.app import create_app


def _filter(**kwargs):
    return MetadataFilter.model_validate(kwargs)


def _stores(tmp_path):
    lexical, vector = LexicalStore(tmp_path), VectorStore(tmp_path)
    rows = []
    for n in range(5):
        text = ("term " * (30 - n * 6) + "other " * (n * 6)).strip() if n < 4 else "term among many lower-ranked words"
        rows.append({
            "id": f"chunk{n}", "doc_id": "other" if n < 4 else "wanted",
            "ordinal": n, "title": "fixture", "source": f"source{n}", "text": text,
            "context": "", "meta": json.dumps({"locator": {"kind": "page", "page": n + 1}}),
        })
    vector.add(rows, np.asarray([[1, 0]] * 4 + [[0, 1]], dtype=np.float32))
    lexical.add([{**row, "kind": "chunk", "body": row["text"]} for row in rows])
    return lexical, vector


@pytest.mark.parametrize("metadata_filter", [
    _filter(doc_ids=["wanted"]),
    _filter(locator={"kind": "page", "start": 5, "end": 5}),
    _filter(doc_ids=["wanted"], locator={"kind": "page"}),
])
def test_native_prefilter_finds_target_excluded_by_unfiltered_top_k(tmp_path, metadata_filter):
    lexical, vector = _stores(tmp_path)
    assert vector.search(np.array([1, 0]), top_k=1)[0]["doc_id"] == "other"
    assert lexical.search("term", kind="chunk", top_k=1)[0]["doc_id"] == "other"
    assert lexical.metadata_scope(metadata_filter) == vector.metadata_scope(metadata_filter)
    for hits in (
        lexical.search("term", kind="chunk", top_k=1, metadata_filter=metadata_filter),
        vector.search(np.array([1, 0]), top_k=1, metadata_filter=metadata_filter),
    ):
        assert [hit["id"] for hit in hits] == ["chunk4"]
        assert hits[0]["locator"] == {"kind": "page", "page": 5}


def test_metadata_predicates_do_not_add_rarity_scores_or_change_within_scope_rank(tmp_path):
    lexical, _ = _stores(tmp_path)
    unfiltered = lexical.search("term", kind="chunk", top_k=5)
    relevant = [hit["id"] for hit in unfiltered if hit["doc_id"] == "other"]
    filtered = lexical.search("term", kind="chunk", top_k=4, metadata_filter=_filter(doc_ids=["other"]))
    assert [hit["id"] for hit in filtered] == relevant


def test_empty_or_overbound_scope_never_broadens(tmp_path, monkeypatch):
    from lightstack.stores import lexical as lexical_module
    from lightstack.stores import vector as vector_module

    lexical, vector = _stores(tmp_path)
    empty = _filter(doc_ids=["absent"], locator={"kind": "page"})
    assert lexical.search("term", kind="chunk", metadata_filter=empty) == []
    assert vector.search(np.array([1, 0]), metadata_filter=empty) == []
    embeddings = Mock()
    assert semantic_search(embeddings, vector, "term", metadata_filter=empty) == []
    assert hybrid_search(embeddings, vector, lexical, "term", metadata_filter=empty) == []
    embeddings.embed.assert_not_called()
    monkeypatch.setattr(lexical_module, "MAX_METADATA_SCAN", 2)
    monkeypatch.setattr(vector_module, "MAX_METADATA_SCAN", 2)
    broad = _filter(locator={"kind": "page"})
    with pytest.raises(FilterUnavailable):
        lexical.search("term", kind="chunk", metadata_filter=broad)
    with pytest.raises(FilterUnavailable):
        vector.search(np.array([1, 0]), metadata_filter=broad)


@pytest.mark.parametrize("parallel", [False, True])
def test_hybrid_requires_matching_scopes_and_both_legs(tmp_path, monkeypatch, parallel):
    lexical, vector = _stores(tmp_path)
    metadata_filter = _filter(locator={"kind": "page", "start": 5, "end": 5})
    embeddings = Mock()
    embeddings.embed.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
    result = hybrid_search(embeddings, vector, lexical, "term", top_k=1, metadata_filter=metadata_filter, parallel=parallel)
    assert [item.chunk_id for item in result] == ["chunk4"]

    monkeypatch.setattr(lexical, "search", Mock(side_effect=RuntimeError("fixture failure")))
    with pytest.raises(FilterUnavailable):
        hybrid_search(embeddings, vector, lexical, "term", top_k=1, metadata_filter=metadata_filter, parallel=parallel)
    with monkeypatch.context() as scoped:
        scoped.setattr(vector, "search", Mock(side_effect=RuntimeError("fixture failure")))
        with pytest.raises(FilterUnavailable):
            hybrid_search(embeddings, vector, lexical, "term", top_k=1, metadata_filter=metadata_filter, parallel=parallel)
    vector.delete_doc("wanted")
    with pytest.raises(FilterUnavailable):
        hybrid_search(embeddings, vector, lexical, "term", top_k=1, metadata_filter=metadata_filter, parallel=parallel)


def _service(cfg):
    cfg.rerank.provider = "none"
    cfg.agent.evidence_grading = True
    cfg.agent.recall_enabled = False
    cfg.cache.evidence_enabled = True
    svc = LightStack(cfg)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "Fixture [S1]."}] * 10)
    docs = [
        Document(doc, doc+".pdf", doc, "tungsten fixture", segments=[
            DocumentSegment(text="tungsten fixture", locator={"kind": "page", "page": page}),
        ]) for doc, page in (("one", 2), ("two", 7))
    ]
    assert svc.pipeline.index_documents(docs, with_graph=False).indexed == 2
    return svc


def _events(client, **params):
    response = client.post("/api/query", json={"question": "tungsten", **params})
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]


@pytest.mark.parametrize("mode", ["vector", "lexical", "hybrid"])
def test_filtered_api_is_stateless_bypasses_caches_and_preserves_locator(app_config, mode):
    svc = _service(app_config)
    svc.memory.append_pair("session", "old", "old private history")
    with TestClient(create_app(svc), base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        for page in (2, 7, 2):
            events = _events(client, mode=mode, metadata_filter={"locator": {"kind": "page", "start": page, "end": page}}, session_id="session")
            assert events[-1]["citations"][0]["locator"]["page"] == page
            assert not any(event.get("cached") or event.get("evidence_cached") or event.get("type") == "rewrite" for event in events)
        assert svc._cache is None and svc._evidence_cache is None
        assert len(svc.llm.calls) == 3
        assert "old private history" not in repr(svc.llm.calls)
        before = len(svc.llm.calls)
        empty = _events(client, mode=mode, metadata_filter={"doc_ids": ["absent"]})
        assert empty[-1]["abstained"] and not empty[-1]["citations"]
        assert len(svc.llm.calls) == before


def test_filter_requires_ready_revision_and_explicit_mode_with_auth(app_config):
    svc = _service(app_config)
    svc.cfg.server.auth_token = "fixture"
    metadata_filter = {"doc_ids": ["one"]}
    with TestClient(create_app(svc), base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        req = {"question":"tungsten", "metadata_filter":metadata_filter, "mode":"lexical"}
        assert client.post("/api/query", json=req).status_code == 401
        headers = {"Authorization":"Bearer fixture"}
        assert client.post("/api/query", json={**req, "mode":"auto"}, headers=headers).status_code == 422
        assert client.post("/api/query", json={**req, "metadata_filter":{"path":"/local"}}, headers=headers).status_code == 422
        mark_corpus_revision(svc.root, ready=False)
        before = len(svc.llm.calls)
        response = client.post("/api/query", json=req, headers=headers)
        assert response.status_code == 200 and "metadata_filter_unavailable" in response.text
        assert "no-store" == response.headers["cache-control"]
        assert len(svc.llm.calls) == before


def test_changed_revision_after_prefilter_cannot_publish_evidence_or_invoke_synthesis(app_config, monkeypatch):
    svc = _service(app_config)
    original = svc._retrieve_direct

    def retrieve(*args, **kwargs):
        result = original(*args, **kwargs)
        mark_corpus_revision(svc.root, ready=False)
        return result

    monkeypatch.setattr(svc, "_retrieve_direct", retrieve)
    events = list(svc.stream_query(
        "tungsten", mode="lexical", metadata_filter=_filter(doc_ids=["one"]),
    ))
    assert any(event.get("code") == "metadata_filter_unavailable" for event in events)
    assert not any(event.get("type") == "answer" or event.get("citations") for event in events)
    assert not svc.llm.calls
