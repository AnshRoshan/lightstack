"""Explicit bounded query variants preserve original evidence and fail closed."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from lightstack.agent.query_intel import classify
from lightstack.cache import mark_corpus_revision
from lightstack.config import AgentConfig
from lightstack.metadata_filters import MetadataFilter
from lightstack.pipeline import embedding_profile
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.retrieval.query_expansion import (
    query_expansion_eligible,
    retrieve_query_variants,
    validate_query_variants,
)
from lightstack.service import LightStack
from lightstack.stores.lexical import LexicalStore
from lightstack.types import RetrievedItem

_Q = "deployment rollback policy"
_V1 = "deployment rollback policy failure procedures"
_V2 = "deployment rollback policy incident guidance"


def _item(name, **kw):
    values = dict(chunk_id=name, doc_id="doc", source="guide.pdf", title="Guide", text=f"Evidence {name}",
                  locator={"kind": "page", "page": 2}, score=0.4, origin="vector")
    values.update(kw)
    return RetrievedItem(**values)


def test_exact_original_and_two_distinct_related_variants_only():
    original = " Deployment rollback policy "
    assert validate_query_variants(original, [_V1, _V2]) == (original,)
    assert validate_query_variants(original, ["  " + _V1 + "  ", _V2], enabled=True) == (original, _V1, _V2)
    assert validate_query_variants(original, ["deployment rollback policy!", "unrelated cat"], enabled=True) == (original,)
    assert validate_query_variants(original, [_V1, _V1.upper()], enabled=True) == (original, _V1)
    assert validate_query_variants(original, [_V1, _V2, _V1], enabled=True) == (original,)


@pytest.mark.parametrize("question", [
    "What does ERR-42 mean?", "deploy in 2025", "search \"literal phrase\"",
    "error code analysis", "SKU lookup", "incident identifier", "https://example.test",
    "deploy /var/config", "audit", "deployment\nrollback", "rollback" * 100,
    "find “literal text” policy", "namespace.symbol deployment", "invoice_id policy",
    "zero-downtime deployment",
])
def test_literal_numeric_or_ambiguous_queries_are_not_expanded(question):
    assert not query_expansion_eligible(question)
    assert validate_query_variants(question, [_V1], enabled=True) == (question,)


def test_relatedness_requires_anchors_and_same_negation_words():
    assert validate_query_variants(_Q, ["do not follow deployment rollback policy"], enabled=True) == (_Q,)
    question = "do not use deployment rollback"
    variants = ["deployment rollback instructions", "do not use deployment rollback procedure"]
    assert validate_query_variants(question, variants, enabled=True) == (question, variants[1])


@pytest.mark.parametrize("question,variant", [
    ("retain policy data", "destroy policy data"),
    ("service blocks deployment", "deployment blocks service"),
    ("copy from source to target", "copy to source from target"),
    ("não enviar dados privados", "enviar dados privados"),
    ("निजी डेटा नहीं भेजें", "निजी डेटा भेजें"),
])
def test_additive_variants_cannot_remove_or_reverse_original_words(question, variant):
    assert validate_query_variants(question, [variant], enabled=True) == (question,)


def test_rank_only_fusion_protects_original_half_and_labels_variant_only_scores():
    baseline = [_item(n, score=100.0 - i) for i, n in enumerate(("a", "b", "c", "d"))]
    x, y, z = _item("x", score=-1000), _item("y", score=10000), _item("z", score=1e9)
    stages = {_Q: baseline, _V1: [x, y, z], _V2: [x, y]}
    calls = []

    def search(q, k, _mark):
        calls.append((q, k))
        return stages[q]

    result = retrieve_query_variants(_Q, [_V1, _V2], search, 4, enabled=True)
    assert result.queries_used == (_Q, _V1, _V2) and result.expanded
    assert result.items[0] is baseline[0] and result.items[1] is baseline[1]
    assert [item.chunk_id for item in result.items] == ["a", "b", "x", "y"]
    assert [item.score for item in result.items] == [100.0, 99.0, -1000, 10000]
    assert [item.origin for item in result.items] == ["vector", "vector", "query-expansion", "query-expansion"]
    assert calls == [(_Q, 4), (_V1, 4), (_V2, 4)]


def test_variants_with_no_selected_new_evidence_leave_baseline_exact():
    baseline = [_item("a"), _item("b"), _item("c")]
    search = Mock(side_effect=[baseline, list(reversed(baseline)), baseline])
    result = retrieve_query_variants(_Q, [_V1, _V2], search, 3, enabled=True)
    assert not result.expanded and result.items == baseline
    assert all(x is y for x, y in zip(result.items, baseline, strict=True))


def test_empty_original_evidence_cannot_be_rescued_by_speculation():
    search = Mock(return_value=[])
    result = retrieve_query_variants(_Q, [_V1, _V2], search, 4, enabled=True)
    assert result.items == [] and result.queries_used == (_Q,)
    search.assert_called_once()


@pytest.mark.parametrize("failure", ["original-degraded", "extra-error", "extra-degraded", "conflict"])
def test_any_uncertain_probe_falls_back_without_retry(failure):
    baseline = [_item("a"), _item("b")]
    used = []
    mark = Mock()

    def search(q, _k, degraded):
        used.append(q)
        if q == _Q:
            if failure == "original-degraded":
                degraded()
            return baseline
        if failure == "extra-error":
            raise RuntimeError("fixture outage")
        if failure == "extra-degraded":
            degraded()
            return [_item("new")]
        return [replace(baseline[0], locator={"kind": "page", "page": 9})]

    result = retrieve_query_variants(_Q, [_V1, _V2], search, 2, enabled=True, on_degraded=mark)
    assert result.items == baseline and not result.expanded
    assert all(x is y for x, y in zip(result.items, baseline, strict=True))
    if failure == "original-degraded":
        assert used == [_Q]
    else:
        assert used == [_Q, _V1]
    mark.assert_called_once_with()


@pytest.mark.parametrize("enabled,k", [(False, 5), (True, 1), (True, 51)])
def test_expansion_disabled_or_unbounded_cutoff_never_executes_variants(enabled, k):
    search = Mock(return_value=[_item("a")])
    result = retrieve_query_variants(_Q, [_V1, _V2], search, k, enabled=enabled)
    assert search.call_count == 1 and result.queries_used == (_Q,) and not result.expanded


def test_real_local_lexical_variants_use_persisted_evidence_without_model(tmp_path):
    store = LexicalStore(tmp_path)
    rows = [
        ("a", "deployment rollback policy baseline guide", 1),
        ("b", "deployment rollback policy overview", 2),
        ("c", "deployment rollback failure procedures incident guidance", 3),
        ("d", "rollback policy incident guidance failure procedures", 4),
    ]
    store.add([
        dict(id=key, kind="chunk", doc_id="doc", source="guide.pdf", title="Guide", body=text,
             meta=json.dumps({"locator": {"kind": "page", "page": page}}))
        for key, text, page in rows
    ])
    def search(query, k, _mark):
        return search_chunks(store, query, k)
    baseline = search(_Q, 3, None)
    result = retrieve_query_variants(_Q, [_V1, _V2], search, 3, enabled=True)
    assert result.queries_used == (_Q, _V1, _V2)
    assert result.items[:2] == baseline[:2]
    assert all(item.locator["page"] in {1, 2, 3, 4} for item in result.items)


def _classification():
    return json.dumps({
        "intent": "factual", "complexity": "simple", "ambiguity": "none",
        "suggested_mode": "vector", "top_k": 4, "search_variants": [_V1, _V2],
    })


def test_classifier_uses_same_single_call_optional_additive_field():
    from conftest import FakeLLM

    disabled = FakeLLM([{"content": _classification()}])
    assert "search_variants" not in classify(disabled, _Q, cfg=AgentConfig())
    assert "search_variants" not in disabled.calls[0][0]["content"]
    enabled = FakeLLM([{"content": _classification()}])
    cfg = AgentConfig(query_expansion=True)
    out = classify(enabled, _Q, cfg=cfg)
    assert out["search_variants"] == [_V1, _V2] and len(enabled.calls) == 1
    assert "search_variants" in enabled.calls[0][0]["content"]
    for question in ("ERR-42", "deployment rollback in 2025"):
        literal = FakeLLM([{"content": _classification()}])
        assert "search_variants" not in classify(literal, question, cfg=cfg)
        assert "search_variants" not in literal.calls[0][0]["content"]


def _live_service(app_config, responses):
    from conftest import FakeLLM

    class ScriptEmbeddings:
        name = "fixture"
        dim = 2
        calls: list[str]
        def __init__(self):
            self.calls = []

        def embed(self, texts):
            self.calls.extend(texts)
            return np.array([[0, 1] if text in {_V1, _V2} else [1, 0] for text in texts], dtype=np.float32)

    app_config.agent.query_intelligence = True
    app_config.agent.query_expansion = True
    app_config.agent.evidence_grading = False
    app_config.agent.recall_enabled = False
    app_config.agent.memory_turns = 0
    app_config.rerank.provider = "cross-encoder"
    app_config.cache.enabled = False
    app_config.generation.verify_answers = False
    service = LightStack(app_config)
    service._embeddings = ScriptEmbeddings()
    service._llm = FakeLLM([{"content": response} for response in responses])
    service._reranker = Mock()
    service._reranker.rerank.side_effect = lambda _query, items, **_: items
    rows = [
        dict(id=key, doc_id="doc", source="guide.pdf", title="Guide", text=f"Evidence {key}",
             context="", ordinal=n, meta=json.dumps({"locator": {"kind": "page", "page": n + 1}}))
        for n, key in enumerate(("a", "b", "c", "d", "x", "y", "z", "w"))
    ]
    service.vector.add(rows, np.array([
        [1, 0], [0.99, 0.01], [0.9, 0.1], [0.8, 0.2],
        [0, 1], [0.01, 0.99], [0.1, 0.9], [0.2, 0.8],
    ], dtype=np.float32))
    service.lexical.add([{**row, "kind": "chunk", "body": row["text"]} for row in rows])
    # This fixture writes native stores by hand rather than using the
    # ingestion pipeline. Publish the exact matching journal row as well.
    manifest = {
        "path": "guide.pdf", "doc_id": "doc", "title": "Guide", "chunks": len(rows),
        "embedding_profile": embedding_profile(service.cfg, service.embeddings),
    }
    (service.root / "manifest.jsonl").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    mark_corpus_revision(service.root, ready=True)
    return service


def test_real_auto_expansion_preserves_original_refs_without_extra_reranker_or_cache(app_config, monkeypatch):
    service = _live_service(app_config, [_classification(), "Supported [S1][S3]."])
    service.cfg.cache.enabled = service.cfg.cache.evidence_enabled = True
    monkeypatch.setattr(service, "_get_evidence_cache", lambda: pytest.fail("accepted variants cannot use evidence cache"))
    monkeypatch.setattr(type(service), "cache", property(lambda _: pytest.fail("accepted variants cannot use answer cache")))
    events = list(service.stream_query(_Q, top_k=4))
    expansion = next(e["query_expansion"] for e in events if e.get("query_expansion"))
    assert expansion == {
        "profile": "original-anchored-query-rrf-v1", "queries_used": [_Q, _V1, _V2],
        "variant_probes": 2, "selected_variant_evidence": True,
    }
    assert len(service.llm.calls) == 2  # one existing classifier, one final answer
    assert service.embeddings.calls == [_Q, _V1, _V2]
    assert service.reranker.rerank.call_count == 1
    assert events[-1]["answer"] == "Supported [S1][S3]."
    assert events[-1]["citations"][0]["locator"] == {"kind": "page", "page": 1}
    assert "Exploratory query-variant evidence (not proof by itself)" in service.llm.calls[-1][0]["content"]


def test_variant_only_answer_cannot_pass_original_evidence_gate(app_config):
    service = _live_service(app_config, [_classification(), "Variant alone [S3]."])
    events = list(service.stream_query(_Q, top_k=4, use_cache=False))
    assert events[-1]["abstained"] and not events[-1]["citations"]
    assert "Variant alone" not in events[-1]["answer"]


@pytest.mark.parametrize("scope", ["explicit", "session", "literal", "dirty", "filtered"])
def test_expansion_not_requested_for_ineligible_direct_scope(app_config, scope):
    classify_once = scope not in {"explicit", "filtered"}
    service = _live_service(app_config, ([_classification()] if classify_once else []) + ["Baseline [S1]."])
    mode, question, options = "auto", _Q, {}
    if scope == "explicit":
        mode = "vector"
    elif scope == "session":
        options["session_id"] = "fixture"
    elif scope == "literal":
        question += " ERR-42"
    elif scope == "dirty":
        mark_corpus_revision(service.root, ready=False)
    elif scope == "filtered":
        mode = "vector"
        options["metadata_filter"] = MetadataFilter(doc_ids=["doc"])
    events = list(service.stream_query(question, mode=mode, top_k=4, use_cache=False, **options))
    assert not any(event.get("query_expansion") for event in events)
    if scope == "dirty":
        assert events[-1]["type"] == "done" and events[-1]["error_code"] == "corpus_recovery_required"
        assert not service.embeddings.calls and not service.llm.calls and not events[-1]["citations"]
        return
    assert service.embeddings.calls == [question]
    assert len(service.llm.calls) == (2 if classify_once else 1)
    if classify_once:
        assert "search_variants" not in service.llm.calls[0][0]["content"]


@pytest.mark.parametrize("failure", ["variant", "generation-change"])
def test_first_failed_or_unstable_probe_never_makes_second_variant_call(app_config, monkeypatch, failure):
    service = _live_service(app_config, [_classification(), "Baseline [S1]."])
    embed = service.embeddings.embed

    def failed(texts):
        result = embed(texts)
        if texts == [_V1]:
            if failure == "variant":
                raise RuntimeError("variant unavailable")
            mark_corpus_revision(service.root, ready=True)
        return result

    monkeypatch.setattr(service.embeddings, "embed", failed)
    events = list(service.stream_query(_Q, top_k=4, use_cache=False))
    expansion = next(e["query_expansion"] for e in events if e.get("query_expansion"))
    assert expansion["queries_used"] == [_Q, _V1] and not expansion["selected_variant_evidence"]
    assert events[-1]["retrieval_degraded"] and service.embeddings.calls == [_Q, _V1]
    assert service.reranker.rerank.call_count == 1
