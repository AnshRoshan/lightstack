"""Exact opt-in routing: count classifier calls rather than infer latency."""

from __future__ import annotations

import json
from threading import get_ident
from unittest import TestCase

import pytest
from conftest import FakeEmbeddings, FakeLLM

from lightstack.agent.planner import decomposed_search
from lightstack.agent.query_intel import (
    classify,
    fast_classify,
    matches_exact_identifier,
    resolve_route,
)
from lightstack.config import AgentConfig
from lightstack.service import LightStack
from lightstack.types import Document, DocumentSegment, LLMResult, RetrievedItem


class CountingClassifier:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return LLMResult(json.dumps({
            "intent": "compare",
            "complexity": "multi_hop",
            "suggested_mode": "agentic",
            "top_k": 12,
        }))


class TestFastRouting(TestCase):
    def test_simple_identifier_uses_corpus_without_classifier_call(self):
        llm = CountingClassifier()
        cfg = AgentConfig(fast_routing=True, top_k=9)
        for question, expected in (
            ("CODE-4212", "CODE-4212"),
            ("error code CODE-4212", "CODE-4212"),
            ("What does error CODE-4212 mean?", "CODE-4212"),
            ("What is CODE-4212?", "CODE-4212"),
            ("look up SKU ZX-123", "ZX-123"),
        ):
            result = classify(llm, question, cfg=cfg)
            assert result["suggested_mode"] == "lexical"
            assert result["exact_identifier"] == expected
            assert result["top_k"] == 9
            assert result["routing_source"] == "fast_rule"
        assert llm.calls == 0

    def test_greeting_only_is_conversational(self):
        llm = CountingClassifier()
        cfg = AgentConfig(fast_routing=True)
        for text in ("Hello!", "thank you", "Good morning."):
            result = classify(llm, text, cfg=cfg)
            assert result["intent"] == "conversational"
            assert result["routing_source"] == "fast_rule"
        assert llm.calls == 0

    def test_ambiguous_and_complex_queries_still_call_current_classifier(self):
        llm = CountingClassifier()
        cfg = AgentConfig(fast_routing=True)
        for idx, request in enumerate((
            "Compare CODE-4212 and CODE-4213",
            "hello what is CODE-4212?",
            "What does CODE-4212 mean for the owner of table A?",
            "How many CODE-4212 errors did we see?",
            "What is RAG?",
            "explain code-4212",
            "section 2",
            "hello? what is the weather?",
        ), start=1):
            assert fast_classify(request, cfg) is None
            result = classify(llm, request, cfg=cfg)
            assert result["suggested_mode"] == "agentic"
            assert "routing_source" not in result and llm.calls == idx

    def test_default_and_rewritten_history_do_not_skip_classifier(self):
        llm = CountingClassifier()
        assert not AgentConfig().fast_routing
        classify(llm, "What does CODE-4212 mean?", cfg=AgentConfig())
        classify(llm, "What does CODE-4212 mean?", cfg=AgentConfig(fast_routing=True), allow_fast=False)
        assert llm.calls == 2

    def test_no_fast_route_when_query_intelligence_disabled_and_explicit_mode_wins(self):
        assert fast_classify("Hello", AgentConfig(fast_routing=True, query_intelligence=False)) is None
        cfg = AgentConfig(fast_routing=True)
        result = fast_classify("CODE-4212", cfg)
        assert resolve_route(result, "vector", 17) == ("vector", 17)


def test_match_rejects_substrings_and_extended_identifiers():
    assert matches_exact_identifier("CODE-4212", "Troubleshooting (code-4212).")
    for nonmatch in ("CODE-42120", "X-CODE-4212", "CODE-4212-addon", "CODE-4212_9", "CODE 4212"):
        assert not matches_exact_identifier("CODE-4212", nonmatch)
    assert not matches_exact_identifier("SKU-12", "The lookalike S\u212aU-12")


def _service(app_config, llm):
    app_config.agent.query_intelligence = True
    app_config.agent.fast_routing = True
    app_config.agent.evidence_grading = False
    app_config.agent.recall_enabled = False
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = llm
    return svc


def _indexed_code(svc, code):
    txt = f"The incident guide lists {code} as a routing error."
    doc = Document("incident-guide", "incident-guide.pdf", "Incident guide", txt, segments=[
        DocumentSegment(text=txt, locator={"kind": "page", "page": 2}),
    ])
    assert svc.pipeline.index_documents([doc], with_graph=False).indexed == 1


@pytest.mark.parametrize("evidence_enabled", [False, True])
def test_public_stream_fast_identifier_keeps_current_corpus_citation_without_classifier(
    app_config, monkeypatch, evidence_enabled,
):
    llm = FakeLLM([{"content": "It is a routing error [S1]."}])
    svc = _service(app_config, llm)
    _indexed_code(svc, "CODE-4212")
    svc.cfg.cache.evidence_enabled = evidence_enabled

    def fail_cache(_):
        pytest.fail("Fast exact identifier queries must not use the answer or evidence cache")

    monkeypatch.setattr(LightStack, "cache", property(fail_cache))
    monkeypatch.setattr(LightStack, "_get_evidence_cache", fail_cache)
    events = list(svc.stream_query("What does CODE-4212 mean?", top_k=3))
    route = next(e for e in events if e["type"] == "route")
    assert route["route"] == "lexical"
    assert route["classification"]["routing_source"] == "fast_rule"
    assert events[-1]["answer"] == "It is a routing error [S1]."
    assert events[-1]["citations"][0]["source"] == "incident-guide.pdf"
    assert events[-1]["citations"][0]["locator"] == {"kind": "page", "page": 2}
    assert events[-1]["steps"][0]["args"]["top_k"] == 3
    assert len(llm.calls) == 1
    assert "QUESTION: What does CODE-4212 mean?" in llm.calls[0][0]["content"]


@pytest.mark.parametrize("session_id", [None, "empty-history"])
def test_public_stream_fast_identifier_abstains_without_initializing_providers(
    app_config, monkeypatch, session_id,
):
    svc = _service(app_config, FakeLLM([]))
    _indexed_code(svc, "CODE-42120")
    svc.cfg.agent.evidence_grading = True
    svc.cfg.agent.recall_enabled = True

    def fail_provider(_):
        pytest.fail("Unmatched identifier must not initialize a provider or answer from memory")

    monkeypatch.setattr(LightStack, "llm", property(fail_provider))
    monkeypatch.setattr(LightStack, "embeddings", property(fail_provider))
    events = list(svc.stream_query("CODE-4212", use_cache=False, session_id=session_id))
    assert next(e for e in events if e["type"] == "retrieval")["count"] == 0
    done = events[-1]
    assert done["abstained"] and done["error"] is None and not done["citations"]


def test_public_stream_fast_identifier_filters_before_final_top_k_without_reranker(
    app_config, monkeypatch,
):
    svc = _service(app_config, FakeLLM([{"content": "Routing error [S1]."}]))
    near = RetrievedItem(
        chunk_id="near", doc_id="near", source="near.md", title="Distractor",
        text="Multiple mentions of CODE 4212", score=0.9, origin="lexical",
    )
    exact = RetrievedItem(
        chunk_id="exact", doc_id="exact", source="exact.md", title="Incidents",
        text="CODE-4212 is a routing error.", score=0.4, origin="lexical",
    )

    def shortlist(store, query, top_k, **kwargs):
        assert query == "CODE-4212"
        assert kwargs.get("reranker") is None
        return [near, exact][:top_k]

    def fail_reranker():
        pytest.fail("Fast exact identifier lookup must not rerank lexical candidates")

    monkeypatch.setattr("lightstack.retrieval.lexical_rag.search_identifier_candidates", shortlist)
    monkeypatch.setattr(svc, "_direct_reranker", fail_reranker)
    events = list(svc.stream_query("CODE-4212", top_k=1, use_cache=False))
    assert [c["source"] for c in events[-1]["citations"]] == ["exact.md"]


def test_public_stream_fast_identifier_rejects_uncited_answer(app_config):
    svc = _service(app_config, FakeLLM([{"content": "I remember a different cause."}]))
    _indexed_code(svc, "CODE-4212")
    events = list(svc.stream_query("CODE-4212", use_cache=False))
    assert events[-1]["abstained"]
    assert not any("different cause" in str(event) for event in events)


def test_public_stream_fast_greeting_does_not_retrieve_or_classify(app_config, monkeypatch):
    llm = FakeLLM([{"content": "Hello! How can I help?"}])
    svc = _service(app_config, llm)

    def fail_retrieval(*args, **kwargs):
        pytest.fail("Plain greetings must not run retrieval")

    monkeypatch.setattr(svc, "_retrieve_direct", fail_retrieval)
    events = list(svc.stream_query("Good morning!", use_cache=False))
    assert next(e for e in events if e["type"] == "route")["classification"]["routing_source"] == "fast_rule"
    assert not any(e["type"] in {"retrieval", "tool_start"} for e in events)
    assert events[-1]["answer"] == "Hello! How can I help?"
    assert events[-1]["citations"] == [] and len(llm.calls) == 1


def test_public_stream_retains_classifier_after_history_rewrites_an_ambiguous_question(app_config):
    llm = FakeLLM([
        {"content": "What is CODE-4212?"},
        {"content": json.dumps({
            "suggested_mode": "hybrid", "needs_clarification": True,
            "clarifying_question": "Which incident guide do you mean?",
            "routing_source": "fast_rule", "exact_identifier": "CODE-0000",
        })},
    ])
    svc = _service(app_config, llm)
    svc.memory.append_pair("incident-session", "Let's inspect incidents.", "Which one?")
    events = list(svc.stream_query("What about that one?", session_id="incident-session"))
    assert next(e for e in events if e["type"] == "rewrite")["standalone"] == "What is CODE-4212?"
    classification = next(e for e in events if e["type"] == "route")["classification"]
    assert "routing_source" not in classification and "exact_identifier" not in classification
    assert events[-1]["type"] == "clarify" and len(llm.calls) == 2


def test_public_stream_explicit_lexical_does_not_enter_an_auto_rule(app_config):
    llm = FakeLLM([{"content": "It is a routing error [S1]."}])
    svc = _service(app_config, llm)
    _indexed_code(svc, "CODE-4212")
    events = list(svc.stream_query("CODE-4212", mode="lexical", use_cache=False))
    assert not any(e["type"] == "route" for e in events)
    assert events[-1]["answer"] == "It is a routing error [S1]." and len(llm.calls) == 1


@pytest.mark.parametrize(("sub_queries", "parallel"), [(["first"], True), (["first", "second"], False)])
def test_decomposition_uses_one_concurrency_layer_and_aggregates_degradation(
    sub_queries, parallel, monkeypatch,
):
    flags = []
    callback_threads = []
    item = RetrievedItem(
        chunk_id="real", doc_id="doc", source="source", title="title", text="kept", score=0.7,
        origin="lexical",
    )

    def hybrid(*args, **kwargs):
        flags.append(kwargs["parallel"])
        kwargs["on_degraded"]()
        return [item]

    class BrokenReranker:
        def rerank(self, *args, **kwargs):
            raise RuntimeError("reranker unavailable")

    monkeypatch.setattr("lightstack.agent.planner.hybrid_search", hybrid)
    llm = FakeLLM([{"content": json.dumps({"sub_queries": sub_queries})}])
    used, hits = decomposed_search(
        llm, None, None, None, "query", reranker=BrokenReranker(),
        parallel_hybrid=True, on_degraded=lambda: callback_threads.append(get_ident()),
    )
    assert used == sub_queries and hits[0].chunk_id == item.chunk_id
    assert flags == [parallel] * len(sub_queries)
    assert callback_threads == [get_ident()]
