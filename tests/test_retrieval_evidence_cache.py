"""Exact-query evidence caching using only local fixture indexes and fake providers."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import FakeEmbeddings, FakeLLM

from lightstack.cache import RetrievalEvidenceCache, mark_corpus_revision
from lightstack.config import CacheConfig
from lightstack.service import LightStack
from lightstack.types import Document, DocumentSegment, RetrievedItem

_QUESTION = "violet monograph"
_ITEM = RetrievedItem(
    chunk_id="fixture-chunk", source="fixture.pdf", title="Fixture",
    text="The fictional dossier contains a violet monograph.",
    locator={"kind": "page", "page": 2},
)


def _service(config, *answers):
    config.rerank.provider = "none"
    config.agent.evidence_grading = False
    service = LightStack(config)
    service._embeddings = FakeEmbeddings()
    service._llm = FakeLLM([{"content": answer} for answer in answers])
    return service


def _index(service, page=2):
    doc = Document(
        "fixture-document", _ITEM.source, _ITEM.title, _ITEM.text,
        segments=[DocumentSegment(text=_ITEM.text, locator={"kind": "page", "page": page})],
    )
    assert service.pipeline.index_documents([doc], with_graph=False).indexed == 1


def _run(service, question=_QUESTION, mode="lexical", **kwargs):
    return list(service.stream_query(question, mode=mode, **kwargs))


def _hit(events):
    return any(event.get("evidence_cached") is True for event in events)


def test_default_does_not_initialize_evidence_cache(app_config):
    assert CacheConfig().evidence_enabled is False
    service = _service(app_config, "fixture [S1].")
    _index(service)
    assert not _hit(_run(service))
    assert service._evidence_cache is None


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_cache_reuses_only_evidence_and_regrounds_fresh_answer(app_config, monkeypatch, mode):
    from lightstack.agent import verifier

    app_config.cache.evidence_enabled = True
    app_config.generation.verify_answers = True
    verified = []

    def verify(_llm, answer, citations):
        verified.append((answer, citations[0].locator))
        return {"claims": [{"claim": answer}], "supported_ratio": 1.0}

    monkeypatch.setattr(verifier, "verify_claims", verify)
    service = _service(app_config, "First answer [S1].", "Second answer [S1].")
    _index(service)
    first = _run(service, mode=mode)[-1]
    assert not first.get("cached") and first["answer"] == "First answer [S1]."
    first["citations"][0]["locator"]["page"] = 99

    def unexpected_search(*args, **kwargs):
        raise AssertionError("warm evidence lookup touched the retrieval path")

    monkeypatch.setattr(service, "_retrieve_direct", unexpected_search)
    monkeypatch.setattr(type(service), "cache", property(lambda _: pytest.fail("used semantic cache")))
    second = _run(service, mode=mode)
    assert _hit(second) and not second[-1].get("cached")
    assert second[-1]["answer"] == "Second answer [S1]."
    assert second[-1]["citations"][0]["locator"] == {"kind": "page", "page": 2}
    assert len(service.llm.calls) == len(verified) == 2


def test_exact_query_top_k_mode_and_retrieval_configuration_are_scoped(app_config, monkeypatch):
    app_config.cache.evidence_enabled = True
    service = _service(app_config, *["fixture [S1]."] * 12)
    mark_corpus_revision(service.root, ready=True)
    monkeypatch.setattr(service, "_retrieve_direct", lambda *_: ([_ITEM], []))
    assert not _hit(_run(service))
    assert _hit(_run(service, top_k=service.cfg.agent.top_k))
    assert not _hit(_run(service, question=_QUESTION.upper()))
    assert not _hit(_run(service, question=_QUESTION + " "))
    assert not _hit(_run(service, top_k=2))
    assert _hit(_run(service, top_k=2))
    assert not _hit(_run(service, mode="vector"))
    assert _hit(_run(service, mode="vector"))
    service.embeddings.model_name = "changed-effective-embedding-model"
    assert not _hit(_run(service, mode="vector"))
    service.cfg.rerank.model = "changed-rerank-config"
    assert not _hit(_run(service))


def test_ready_revision_changes_and_legacy_or_dirty_marker_bypass(app_config):
    app_config.cache.evidence_enabled = True
    service = _service(app_config, *["fixture [S1]."] * 10)
    _index(service)
    marker = service.root / "cache-revision"
    revision = marker.read_bytes()
    marker.unlink()
    assert not _hit(_run(service))
    assert service._evidence_cache is None
    marker.write_bytes(revision)
    assert not _hit(_run(service))
    assert _hit(_run(service))
    _index(service, page=7)
    revised = _run(service)
    assert not _hit(revised)
    assert revised[-1]["citations"][0]["locator"]["page"] == 7
    assert _hit(_run(service))
    mark_corpus_revision(service.root, ready=False)
    calls = len(service.llm.calls)
    unavailable = _run(service)
    assert not _hit(unavailable)
    assert unavailable[-1]["error_code"] == "corpus_recovery_required"
    assert not unavailable[-1]["citations"] and len(service.llm.calls) == calls
    mark_corpus_revision(service.root, ready=True)
    assert not _hit(_run(service))

    # Simulate a separate supported writer while the client consumes a stream.
    mark_corpus_revision(service.root, ready=True)
    key = service._evidence_key(_QUESTION, "lexical", None)
    stream = service.stream_query(_QUESTION, mode="lexical")
    for event in stream:
        if event["type"] == "answer":
            mark_corpus_revision(service.root, ready=False)
            mark_corpus_revision(service.root, ready=True)
            break
    assert list(stream)[-1]["type"] == "done"
    assert service._evidence_cache.lookup(key) is None
    assert not _hit(_run(service))


@pytest.mark.parametrize("kwargs", [{"use_cache": False}, {"session_id": "private"}])
def test_explicit_bypass_and_sessions_never_read_or_write(app_config, kwargs):
    app_config.cache.evidence_enabled = True
    app_config.agent.memory_turns = 0
    app_config.agent.recall_enabled = False
    service = _service(app_config, *["fixture [S1]."] * 4)
    _index(service)
    assert not _hit(_run(service, **kwargs))
    assert service._evidence_cache is None
    assert not _hit(_run(service))
    assert not _hit(_run(service, **kwargs))
    assert _hit(_run(service))


def test_http_stream_reports_evidence_hits_without_answer_reuse(app_config):
    from fastapi.testclient import TestClient

    from lightstack.web.app import create_app

    app_config.cache.evidence_enabled = True
    service = _service(app_config, "Cold [S1].", "Warm [S1].", "Bypass [S1].")
    _index(service)

    def events(client, use_cache=True):
        response = client.post(
            "/api/query", json={"question": _QUESTION, "mode": "lexical", "use_cache": use_cache},
        )
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.text.endswith("data: [DONE]\n\n")
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]

    with TestClient(create_app(service), base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        cold, warm, bypass = events(client), events(client), events(client, use_cache=False)
    assert [_hit(e) for e in (cold, warm, bypass)] == [False, True, False]
    assert [e[-1]["answer"] for e in (cold, warm, bypass)] == ["Cold [S1].", "Warm [S1].", "Bypass [S1]."]
    assert all(e[-1]["citations"][0]["locator"] == {"kind": "page", "page": 2} for e in (cold, warm, bypass))


@pytest.mark.parametrize("mode", ["graph", "global"])
def test_graph_modes_never_consume_evidence_cache(app_config, mode):
    app_config.cache.evidence_enabled = True
    app_config.cache.enabled = False
    service = _service(app_config)
    _index(service)
    assert _run(service, mode=mode)[-1]["abstained"]
    assert service._evidence_cache is None


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_failed_rerank_is_not_cached(app_config, mode):
    app_config.cache.evidence_enabled = True
    service = _service(app_config, *["fixture [S1]."] * 4)
    _index(service)

    def fail_rerank(*args, **kwargs):
        raise RuntimeError("fixture outage")

    service.cfg.rerank.provider = "cross-encoder"
    service._reranker = SimpleNamespace(rerank=fail_rerank)
    for _ in range(2):
        events = _run(service, mode=mode)
        assert not _hit(events)
        assert events[-1]["retrieval_degraded"] and events[-1]["answer"] == "fixture [S1]."
    service._reranker.rerank = lambda _q, items, **_kw: list(items)
    assert not _hit(_run(service, mode=mode))
    assert _hit(_run(service, mode=mode))


@pytest.mark.parametrize("failure", [
    "degraded", "dynamic_context", "dynamic_item", "exception", "empty", "model", "abstained", "verification",
])
def test_failed_incomplete_or_dynamic_turn_cannot_populate_cache(app_config, monkeypatch, failure):
    from lightstack.agent import verifier

    app_config.cache.evidence_enabled = True
    app_config.generation.verify_answers = failure == "verification"
    answer = "Unsupported [S99]." if failure == "abstained" else "fixture [S1]."
    service = _service(app_config, answer)
    mark_corpus_revision(service.root, ready=True)

    def retrieve(_query, _mode, _top_k, on_degraded):
        if failure == "degraded":
            on_degraded()
        if failure == "exception":
            raise RuntimeError("fixture outage")
        item = replace(_ITEM, origin="sql") if failure == "dynamic_item" else _ITEM
        return ([] if failure == "empty" else [item]), (["dynamic context"] if failure == "dynamic_context" else [])

    if failure == "model":
        def fail_model(*args, **kwargs):
            raise RuntimeError("fixture outage")

        service._llm.stream = fail_model

    if failure == "verification":
        monkeypatch.setattr(
            verifier, "verify_claims", lambda *_: {"claims": [{"claim": "withheld"}], "supported_ratio": 0},
        )
    monkeypatch.setattr(service, "_retrieve_direct", retrieve)
    assert not _hit(_run(service))
    key = service._evidence_key(_QUESTION, "lexical", None)
    assert service._evidence_cache.lookup(key) is None


def test_entry_count_byte_budget_lru_and_detached_locator():
    def insert(cache, key, item=_ITEM):
        payload = cache.snapshot(key, [item])
        assert payload is not None
        cache.store(key, payload)

    cache = RetrievalEvidenceCache(max_entries=2, max_bytes=2048)
    insert(cache, "a")
    insert(cache, "b")
    copy = cache.lookup("a")
    copy[0].locator["page"] = 99
    insert(cache, "c")
    assert cache.lookup("b") is None
    assert cache.lookup("a")[0].locator["page"] == 2
    assert cache.lookup("c")[0].locator is not _ITEM.locator

    size = len(cache.snapshot("x", [_ITEM])) + 1
    limited = RetrievalEvidenceCache(max_entries=10, max_bytes=size)
    insert(limited, "x")
    insert(limited, "y")
    assert limited.lookup("x") is None
    assert limited.snapshot("z", [RetrievedItem(text="é" * size)]) is None
    assert limited.lookup("y") is not None
    limited.clear()
    assert limited.lookup("y") is None
