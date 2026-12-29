"""Status observes optional local stores without initializing them or a provider."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lightstack.service import LightStack
from lightstack.web.app import create_app


def _forbid_initialization(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("status must not initialize an optional component")

    monkeypatch.setattr("lightstack.service.make_embedding_provider", unexpected)
    monkeypatch.setattr("lightstack.service.make_llm_provider", unexpected)
    monkeypatch.setattr("lightstack.service.make_reranker", unexpected)
    monkeypatch.setattr("lightstack.stores.graph.open_graph", unexpected)


def _existing_files(root: Path):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(("graph_enabled", "cache_enabled"), [(True, True), (False, True), (False, False)])
def test_cold_status_without_optional_state_is_read_only_and_authenticated(
    app_config, monkeypatch, graph_enabled, cache_enabled,
):
    app_config.graph.enabled = graph_enabled
    app_config.cache.enabled = cache_enabled
    app_config.server.auth_token = "fixture-token"
    svc = LightStack(app_config)
    assert svc.cfg.agent.recall_enabled and svc.cfg.agent.memory_turns > 0
    _forbid_initialization(monkeypatch)

    with TestClient(create_app(svc), base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        assert client.get("/api/status").status_code == 401
        status = client.get("/api/status", headers={"Authorization": "Bearer fixture-token"})
        assert status.status_code == 200
        assert status.headers["cache-control"] == "no-store"

    info = status.json()
    assert info["lexical_docs"] == info["vector_chunks"] == 0
    assert info["cache_entries"] == info["recall_entries"] == 0
    assert info["memory"] == {"sessions": 0, "turns": 0}
    assert info["graph"] == ({"entities": 0, "relations": 0, "communities": 0} if graph_enabled else {})
    assert list(svc.root.iterdir()) == []
    assert svc._embeddings is svc._cache is svc._recall is svc._memory is svc._graph is None


def test_status_counts_open_native_stores_but_leaves_reopened_stores_unobserved(
    app_config, fake_embeddings, monkeypatch, tmp_path,
):
    app_config.graph.enabled = True
    svc = LightStack(app_config)
    svc._embeddings = fake_embeddings
    document = tmp_path / "fictional.txt"
    document.write_text("Fictional records are retained.", encoding="utf-8")
    assert svc.ingest([document], with_graph=False).indexed == 1
    svc.cache.store("question?", "lexical", "answer", [], [])
    svc.recall.add("fictional", "question?", "answer")
    svc.memory.append_pair("fictional", "question?", "answer")
    svc.graph.save_communities([{"summary": "fictional"}])

    hot = svc.status()
    assert hot["cache_entries"] == hot["recall_entries"] == 1
    assert hot["memory"] == {"sessions": 1, "turns": 2}
    assert hot["graph"] == {"entities": 0, "relations": 0, "communities": 1}
    before = _existing_files(svc.root)

    cold = LightStack(app_config)
    _forbid_initialization(monkeypatch)
    info = cold.status()
    assert info["lexical_docs"] == hot["lexical_docs"] > 0
    assert info["vector_chunks"] == hot["vector_chunks"] > 0
    assert info["cache_entries"] is info["recall_entries"] is None
    assert info["memory"] == {"sessions": None, "turns": None}
    assert info["graph"] == {"entities": None, "relations": None, "communities": None}
    assert cold._embeddings is cold._cache is cold._recall is cold._memory is cold._graph is None
    assert _existing_files(svc.root) == before


def test_status_does_not_contact_remote_graph_or_expose_stale_graph_counts(app_config, monkeypatch):
    app_config.graph.enabled = True
    app_config.graph.backend = "neo4j"
    svc = LightStack(app_config)
    _forbid_initialization(monkeypatch)

    class UnreachableGraph:
        backend = "neo4j"

        def stats(self):
            raise AssertionError("status must not call remote graph stats")

    svc._graph = UnreachableGraph()
    assert svc.status()["graph"] == {"entities": None, "relations": None, "communities": None}
    (svc.root / "graph-invalidated").touch()
    info = svc.status()
    assert info["graph_stale"] is True
    assert info["graph"] == {}


def test_unsettled_sqlite_sidecars_remain_unknown_without_opening_them(app_config):
    app_config.graph.enabled = True
    svc = LightStack(app_config)
    (svc.root / "memory.db-wal").write_bytes(b"fictional WAL marker")
    (svc.root / "graph.db-journal").write_bytes(b"fictional journal marker")
    before = _existing_files(svc.root)
    status = svc.status()
    assert status["memory"] == {"sessions": None, "turns": None}
    assert status["graph"] == {"entities": None, "relations": None, "communities": None}
    assert _existing_files(svc.root) == before

    svc.cfg.cache.enabled = False
    svc.cfg.agent.recall_enabled = False
    svc.cfg.agent.memory_turns = 0
    svc.cfg.graph.enabled = False
    (svc.root / "recall").mkdir()
    (svc.root / "qcache").mkdir()
    status = svc.status()
    assert status["cache_entries"] == status["recall_entries"] == 0
    assert status["memory"] == {"sessions": 0, "turns": 0}
    assert status["graph"] == {}
