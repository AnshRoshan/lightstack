"""Operational HTTP and service regression fixtures without local models/providers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from conftest import FakeLLM
from fastapi.testclient import TestClient

from lightstack.config import AppConfig, ServerConfig
from lightstack.service import LightStack, ServiceBusy
from lightstack.types import RetrievedItem
from lightstack.web.app import create_app


@dataclass
class _Stats:
    indexed: int = 1
    failed: int = 0
    errors: list[str] = field(default_factory=list)


class _Service:
    def __init__(self, server=None):
        self.cfg = SimpleNamespace(server=server or ServerConfig())
        self.calls = []
        self.fail = False
        self.busy = False

    def status(self):
        return {"vector_chunks": 4}

    def ingest(self, paths, **kwargs):
        self.calls.append(("index", paths))
        if self.busy:
            raise ServiceBusy("fixture busy")
        if self.fail:
            raise RuntimeError("private fixture diagnostic")
        return _Stats()

    ingest_url = ingest

    def stream_query(self, question, **kwargs):
        self.calls.append(("query", question))
        yield {"type": "start"}
        if self.fail:
            yield {"type": "error", "message": "private fixture diagnostic"}
            yield {"type": "done", "error": "private fixture diagnostic", "answer": "partial"}
        else:
            yield {"type": "done", "answer": "fixture"}


def _http(service, *, peer="127.0.0.1", hostname="localhost"):
    return TestClient(create_app(service), base_url=f"http://{hostname}", client=(peer, 50000))


def test_operational_auth_applies_to_loopback_and_status():
    service = _Service(ServerConfig(auth_token="fixture-token"))  # noqa: S106
    client = _http(service)
    assert client.get("/api/modes").status_code == 200
    status = client.get("/api/status")
    assert status.status_code == 401 and status.headers["www-authenticate"] == "Bearer"
    assert client.post("/api/query", json={"question": "fixture"}).status_code == 401
    assert service.calls == []
    status = client.get("/api/status", headers={"Authorization": "Bearer fixture-token"})
    assert status.json() == {"vector_chunks": 4}
    assert status.headers["cache-control"] == "no-store"


def test_tokenless_requires_loopback_and_allowed_origin():
    service = _Service()
    assert _http(service).get("/api/status").status_code == 200
    assert _http(service, peer="192.0.2.2").get("/api/status").status_code == 403
    assert _http(service, hostname="example.invalid").get("/api/status").status_code == 403
    blocked = _http(service).post(
        "/api/query", json={"question": "fixture"}, headers={"Origin": "https://example.invalid"},
    )
    assert blocked.status_code == 403 and service.calls == []
    explicit = _Service(ServerConfig(cors_origins=["https://example.invalid"]))
    result = _http(explicit).get("/api/status", headers={"Origin": "https://example.invalid"})
    assert result.status_code == 200
    assert result.headers["access-control-allow-origin"] == "https://example.invalid"


def test_body_bounds_hold_with_and_without_content_length():
    service = _Service(ServerConfig(max_request_bytes=1024))
    client = _http(service)
    assert client.post("/api/query", json={"question": "x" * 2000}).status_code == 413
    response = client.post(
        "/api/query",
        content=iter([b'{"question":"', b"x" * 2000, b'"}']),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413 and service.calls == []
    assert client.post("/api/query", content=b"fixture").status_code == 415
    assert client.post("/api/query", json={"question": "fixture", "top_k": 0}).status_code == 422


def test_api_errors_are_public_safe_and_stream_ends_normally():
    service = _Service()
    service.fail = True
    client = _http(service)
    index = client.post("/api/index", json={"paths": ["fixture"]})
    assert index.status_code == 500 and "private fixture" not in index.text
    query = client.post("/api/query", json={"question": "fixture"})
    assert query.status_code == 200 and query.text.endswith("data: [DONE]\n\n")
    assert "private fixture" not in query.text and "partial" not in query.text
    events = [
        json.loads(line[6:]) for line in query.text.splitlines()
        if line.startswith("data: {")
    ]
    assert [e["type"] for e in events] == ["start", "error", "done"]
    service.busy = True
    assert client.post("/api/index", json={"paths": ["fixture"]}).status_code == 409


def _stack(root):
    cfg = AppConfig(mode="local")
    cfg.index.root = str(root)
    cfg.llm.provider, cfg.llm.model = "ollama", "fixture"
    cfg.agent.evidence_grading = False
    cfg.agent.memory_turns = 0
    cfg.generation.trace_enabled = False
    return LightStack(cfg)


def test_active_stream_fences_index_mutation_and_releases_on_close(tmp_path, monkeypatch):
    svc = _stack(tmp_path)
    monkeypatch.setattr(svc, "_stream_core", lambda *_: iter([{"type": "start"}]))
    svc._pipeline = SimpleNamespace(_ingest_files=lambda *args, **kwargs: "wrote")
    stream = svc.stream_query("fixture")
    next(stream)
    with pytest.raises(ServiceBusy):
        svc.ingest(["fixture"])
    stream.close()
    assert svc.ingest(["fixture"]) == "wrote"


def test_direct_answer_is_not_emitted_until_grounded(tmp_path, monkeypatch):
    svc = _stack(tmp_path)
    svc._llm = FakeLLM([{"content": "Unsupported draft [S99]."}])
    monkeypatch.setattr(
        svc, "_retrieve_direct",
        lambda *_: ([RetrievedItem(
            chunk_id="fixture-source", source="fixture.md", title="Fixture", text="Known fact",
        )], []),
    )
    events = list(svc.stream_query("fixture", mode="lexical", use_cache=False))
    assert events[-1]["type"] == "done" and events[-1]["abstained"] is True
    assert all("Unsupported draft" not in repr(event) for event in events)
    assert [event["delta"] for event in events if event["type"] == "answer"] == [events[-1]["answer"]]


def test_graph_retired_by_reset_tombstone_does_not_load_provider(tmp_path):
    svc = _stack(tmp_path)
    (tmp_path / "graph-invalidated").touch()
    events = list(svc.stream_query("fixture", mode="graph", use_cache=False))
    assert events[-1]["type"] == "done" and events[-1]["abstained"] is True
    assert svc._graph is None and svc._llm is None



def test_successful_memory_is_committed_before_done(tmp_path, monkeypatch):
    svc = _stack(tmp_path)
    svc.cfg.agent.memory_turns = 3
    svc.cfg.agent.recall_enabled = False
    svc.cfg.generation.verify_answers = False
    monkeypatch.setattr(svc, "_stream_direct", lambda *_: iter([
        {"type": "done", "answer": "fixture result", "error": None, "citations": [], "steps": []},
    ]))
    stream = svc.stream_query("fixture question", mode="lexical", use_cache=False, session_id="fixture")
    try:
        done = next(event for event in stream if event["type"] == "done")
        assert done["answer"] == "fixture result"
        assert svc.memory.history("fixture") == [
            {"role": "user", "content": "fixture question"},
            {"role": "assistant", "content": "fixture result"},
        ]
    finally:
        stream.close()


def test_no_citations_cannot_silently_skip_requested_verification(tmp_path, monkeypatch):
    svc = _stack(tmp_path)
    monkeypatch.setattr(svc, "_stream_direct", lambda *_: iter([
        {"type": "done", "answer": "unverified fixture", "error": None, "citations": [], "steps": []},
    ]))
    events = list(svc.stream_query("fixture question", mode="lexical", use_cache=False))
    assert events[-1]["abstained"] is True
    assert events[-1]["manifest"]["status"] == "unavailable"
    assert all("unverified fixture" not in repr(event) for event in events)


def test_same_session_recall_prefilters_before_top_k(tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.memory import RecallStore

    store = RecallStore(tmp_path, FakeEmbeddings())
    store.add("primary", "catalog preserves stable identifiers", "primary evidence")
    store.add("another", "fixture query", "different conversation")
    rows = store.search("fixture query", top_k=1, session="primary")
    assert [row["answer"] for row in rows] == ["primary evidence"]


def test_hybrid_degraded_answer_is_not_cached(tmp_path, monkeypatch):
    from conftest import FakeEmbeddings

    svc = _stack(tmp_path)
    svc.cfg.generation.verify_answers = False
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "Fixture answer [S1]."}])
    stored = []
    svc._cache = SimpleNamespace(lookup=lambda *args, **kwargs: None, store=lambda *args, **kwargs: stored.append(args))

    def degraded_retrieval(question, mode, top_k, on_degraded):
        on_degraded()
        return [RetrievedItem(chunk_id="fixture", text="fixture source")], []

    monkeypatch.setattr(svc, "_retrieve_direct", degraded_retrieval)
    events = list(svc.stream_query("fixture", mode="hybrid"))
    assert events[-1]["retrieval_degraded"] is True and events[-1]["answer"] == "Fixture answer [S1]."
    assert stored == []


def test_semantic_cache_preserves_verification_metadata(tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.cache import SemanticCache

    cache = SemanticCache(tmp_path, FakeEmbeddings())
    manifest = {"status": "checked", "supported_ratio": 1.0, "claims": []}
    cache.store("fixture query", "lexical", "fixture", [], [], confidence=0.83, manifest=manifest)
    hit = cache.lookup("fixture query", "lexical")
    assert hit and hit["confidence"] == 0.83 and hit["manifest"] == manifest


def test_partial_index_failure_reports_counts_without_raw_backend_details(monkeypatch):
    service = _Service()
    monkeypatch.setattr(
        service, "ingest", lambda *args, **kwargs: _Stats(failed=1, errors=["private fixture diagnostic"]),
    )
    response = _http(service).post("/api/index", json={"paths": ["fixture"]})
    assert response.status_code == 200 and response.json()["failed"] == 1
    assert not response.json()["ok"] and "private fixture" not in response.text
    assert response.json()["errors"]


def test_direct_incomplete_stream_never_publishes_draft(tmp_path, monkeypatch):
    from lightstack.providers.llm import StreamDelta

    svc = _stack(tmp_path)
    svc.cfg.generation.verify_answers = False
    released = []

    def partial(*args, **kwargs):
        try:
            yield StreamDelta(kind="text", text="unfinished private fixture text [S1]")
        finally:
            released.append(True)

    svc._llm = SimpleNamespace(stream=partial)
    monkeypatch.setattr(
        svc, "_retrieve_direct", lambda *_: ([RetrievedItem(chunk_id="fixture", text="evidence")], []),
    )
    events = list(svc.stream_query("fixture", mode="lexical", use_cache=False))
    assert events[-1]["error"] and events[-1]["answer"] == ""
    assert all("unfinished private fixture text" not in repr(event) for event in events)
    assert released == [True]


def test_openai_compatible_stream_without_finish_is_incomplete():
    from lightstack.providers.llm import OpenAICompatLLM, read_stream_result

    llm = object.__new__(OpenAICompatLLM)
    llm.model = "fixture"
    chunk = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=None, delta=SimpleNamespace(content="partial", tool_calls=[]),
    )])
    llm.client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kwargs: iter([chunk])),
    ))
    assert read_stream_result(llm.stream([])).finish_reason == "incomplete"


def test_plain_ingest_does_not_initialize_llm_or_remote_graph(tmp_path, monkeypatch):
    from conftest import FakeEmbeddings

    from lightstack import service as service_module
    from lightstack.stores import graph

    def unavailable(*args, **kwargs):
        pytest.fail("plain ingestion unexpectedly initialized a model/graph provider")

    monkeypatch.setattr(service_module, "make_llm_provider", unavailable)
    monkeypatch.setattr(graph, "open_graph", unavailable)
    svc = _stack(tmp_path / "index")
    svc._embeddings = FakeEmbeddings()
    svc.cfg.graph.enabled = True
    svc.cfg.graph.backend = "neo4j"
    doc = tmp_path / "fixture.md"
    doc.write_text("Local index only. " * 40, encoding="utf-8")
    assert svc.ingest([doc], with_graph=False, enrich=False).indexed == 1
    assert svc._llm is None and svc._graph is None


def test_local_config_resolves_without_http_or_provider_discovery(monkeypatch):
    import httpx

    def no_network(*args, **kwargs):
        pytest.fail("config resolution must not contact a model service")

    monkeypatch.setattr(httpx, "get", no_network)
    cfg = AppConfig(mode="local").resolve_providers()
    assert cfg.llm.provider == "ollama" and cfg.llm.model == "llama3.1"
    explicit = AppConfig(mode="local", llm={"provider": "ollama", "model": "named-local-model"})
    assert explicit.resolve_providers().llm.model == "named-local-model"
