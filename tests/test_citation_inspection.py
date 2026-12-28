"""Exact per-turn bounded citation inspection over the real service and HTTP API."""

from __future__ import annotations

import json

import pytest
from conftest import FakeEmbeddings, FakeLLM
from fastapi.testclient import TestClient

from lightstack.cache import mark_corpus_revision
from lightstack.citation_inspection import CitationSnapshots
from lightstack.service import LightStack
from lightstack.types import Document, DocumentSegment
from lightstack.web.app import create_app


def _service(cfg):
    cfg.rerank.provider = "none"
    cfg.agent.evidence_grading = False
    cfg.agent.recall_enabled = False
    svc = LightStack(cfg)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "Evidence [S1]."}] * 8)
    for key, text, page in (("alpha", "tungsten alpha evidence", 2), ("beta", "violet beta evidence", 7)):
        doc = Document(
            key, key + ".pdf", key, text,
            segments=[DocumentSegment(text=text, locator={"kind": "page", "page": page})],
        )
        assert svc.pipeline.index_documents([doc], with_graph=False).indexed == 1
    return svc


def _done(client, question, inspect=True):
    response = client.post("/api/query", json={
        "question": question, "mode": "lexical", "inspect_citations": inspect, "use_cache": False,
    })
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")][-1]


def _http(svc):
    return TestClient(create_app(svc), base_url="http://localhost", client=("127.0.0.1", 50000))


def _path(done, ref="S1"):
    return "/api/citations/" + done["citation_scope"] + "/" + ref


def test_two_turns_same_ref_keep_exact_immutable_excerpt_and_no_model_call(app_config):
    svc = _service(app_config)
    with _http(svc) as client:
        assert "citation_scope" not in _done(client, "alpha", inspect=False)
        a, b = _done(client, "alpha"), _done(client, "beta")
        assert a["citation_scope"] != b["citation_scope"]
        assert a["citations"][0]["locator"]["page"] == 2
        assert b["citations"][0]["locator"]["page"] == 7
        before = len(svc.llm.calls)
        for done in (a, b, a):
            response = client.get(_path(done))
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.json()["citation"] == done["citations"][0]
        assert len(svc.llm.calls) == before
        assert client.get(_path(a, "S2")).status_code == 404
        assert client.get("/api/citations/not-a-turn/S1").status_code == 404
        assert client.get("/api/citations/" + "1" * 32 + "/S1").status_code == 404
        trace = svc.root / "traces" / (a["trace_id"] + ".json")
        assert a["citation_scope"] not in trace.read_text()


def test_stale_dirty_or_reset_corpus_cannot_read_old_scope(app_config):
    svc = _service(app_config)
    with _http(svc) as client:
        old = _done(client, "alpha")
        mark_corpus_revision(svc.root, ready=False)
        assert client.get(_path(old)).status_code == 410
        assert "citation_scope" not in _done(client, "alpha")
        mark_corpus_revision(svc.root, ready=True)
        newer = _done(client, "alpha")
        svc.reset()
        assert client.get(_path(newer)).status_code == 404


def test_citation_requires_same_operational_auth(app_config):
    svc = _service(app_config)
    with _http(svc) as client:
        done = _done(client, "alpha")
    svc.cfg.server.auth_token = "fixture-token"
    with _http(svc) as client:
        assert client.get(_path(done)).status_code == 401
        assert client.get(_path(done), headers={"Authorization": "Bearer fixture-token"}).status_code == 200


def test_cached_answer_gets_new_exact_turn_scope(app_config):
    svc = _service(app_config)
    with _http(svc) as client:
        request = {"question": "alpha", "mode": "lexical", "inspect_citations": True}

        def send():
            response = client.post("/api/query", json=request)
            return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")][-1]

        cold, cached = send(), send()
        assert cached["cached"] and cold["citation_scope"] != cached["citation_scope"]
        for turn in (cold, cached):
            assert client.get(_path(turn)).json()["citation"] == cold["citations"][0]
        assert len(svc.llm.calls) == 1


@pytest.mark.parametrize("tool", ["graph_retrieval", "community_overview", "sql_query", "fetch_url", "recall_memory"])
def test_dynamic_or_graph_turn_does_not_publish_indexed_excerpt(app_config, monkeypatch, tool):
    svc = _service(app_config)
    done = _done(_http(svc), "alpha")
    event = {key: value for key, value in done.items() if key != "citation_scope"}
    event["steps"] = [{"tool": tool}]
    monkeypatch.setattr(svc, "_stream_core", lambda *_: iter([event]))
    assert "citation_scope" not in list(svc.stream_query("fixture", inspect_citations=True))[-1]


def test_bounded_snapshot_expiry_duplicate_and_detached_data(monkeypatch):
    from lightstack import citation_inspection as mod

    now = 10
    monkeypatch.setattr(mod, "monotonic", lambda: now)
    row = {"ref_id": "S1", "source": "source", "title": "title", "snippet": "text", "locator": {"kind": "page", "page": 2}}
    store = CitationSnapshots(max_turns=1, max_bytes=300, ttl=5)
    assert store.publish("rev", [row, row]) is None
    assert store.publish("rev", [{**row, "snippet": "x" * 1000}]) is None
    a = store.publish("rev", [row])
    row["locator"]["page"] = 7
    assert store.get(a, "S1", "rev")["locator"]["page"] == 2
    b = store.publish("rev", [row])
    assert store.get(a, "S1", "rev") is None
    now = 16
    assert store.get(b, "S1", "rev") is None
