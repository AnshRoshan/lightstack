"""Deterministic, rank-based diversity without provenance reconstruction."""

import json
from dataclasses import asdict, replace
from unittest.mock import Mock

import numpy as np
import pytest

from lightstack.agent.planner import decomposed_search
from lightstack.cache import mark_corpus_revision
from lightstack.config import AgentConfig
from lightstack.retrieval.diversity import diversity_candidate_window, select_diverse_evidence
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.retrieval.vector_rag import hybrid_search, semantic_search
from lightstack.service import LightStack
from lightstack.stores.lexical import LexicalStore
from lightstack.stores.vector import VectorStore
from lightstack.types import RetrievedItem

_PAGE = {"kind": "page", "page": 2}
_TEXT = "The annual audit must include the invoice and approval records."


def _item(name, **kw):
    values = {
        "chunk_id": name,
        "doc_id": "doc",
        "source": "guide.pdf",
        "title": "Guide",
        "text": _TEXT,
        "locator": dict(_PAGE),
        "origin": "hybrid",
        "score": 0.01,
    }
    values.update(kw)
    return RetrievedItem(**values)


def _select(ranked, k, **kw):
    return select_diverse_evidence(ranked, k, enabled=True, **kw)


def test_disabled_selection_returns_exact_unchanged_baseline():
    ranked = [_item("first"), _item("duplicate"), _item("new", doc_id="other")]
    assert select_diverse_evidence(ranked, 2) == ranked[:2]
    assert select_diverse_evidence(ranked, 0) == []
    assert select_diverse_evidence(ranked, 2, max_per_span=0) == ranked[:2]


def test_same_location_and_literal_duplicate_is_deferred_in_favor_of_new_evidence():
    a = _item("first", score=0.01, ref_id="S1")
    b = _item("redundant", score=0.99, ref_id="S2")
    c = _item("different", score=-100, doc_id="other", source="other.pdf", ref_id="S3")
    ranked = [a, b, c]
    before = [asdict(item) for item in ranked]
    chosen = _select(ranked, 2)
    assert chosen == [a, c]
    assert chosen[0] is a and chosen[1] is c
    assert [asdict(item) for item in ranked] == before


def test_same_document_same_page_distinct_passages_are_not_capped():
    items = [
        _item("first"),
        _item("second", text="The invoice amount can be disputed until Friday."),
        _item("third", text="The audit requires a signed exception form."),
        _item("another-page", locator={"kind": "page", "page": 3}),
    ]
    assert _select(items, 4, max_per_span=1, fill_shortfall=False) == items


def test_literal_containment_only_deprioritizes_passages_without_new_text():
    long = _item("long", text="The policy states: " + _TEXT + " A receipt is also required.")
    contained = _item("contained")
    new = _item("new", text=_TEXT + " The owner must sign the record by Monday.")
    ranked = [long, contained, new]
    assert _select(ranked, 2) == [long, new]
    # A later, longer passage is new evidence, even if it contains an earlier hit.
    assert _select([contained, long], 2, fill_shortfall=False) == [contained, long]


def test_partial_word_or_short_substring_does_not_prove_redundancy():
    text = "The audit cannot accept transaction receipt number"
    accepted = _item("long", text="prefix " + text + "ing. Add more context.")
    partial = _item("partial", text=text)
    short = _item("short", text="audit")
    assert _select([accepted, partial, short], 3, fill_shortfall=False) == [
        accepted, partial, short,
    ]


@pytest.mark.parametrize("following", ["\u0301", "\u200c", "\u200d"])
def test_combining_marks_and_join_controls_do_not_prove_literal_boundary(following):
    text = "The long record has a precise verified word"
    accepted = _item("long", text=text + following + " continuation")
    candidate = _item("partial", text=text)
    assert _select([accepted, candidate], 2, fill_shortfall=False) == [accepted, candidate]


def test_distinct_observed_locations_keep_exact_same_text():
    first = _item("a")
    page = _item("b", locator={"kind": "page", "page": 9})
    slide = _item("c", locator={"kind": "slide", "slide": 2})
    other_doc = _item("d", doc_id="another")
    different_path = _item("e", source="another.pdf")
    items = [first, page, slide, other_doc, different_path]
    assert _select(items, len(items), fill_shortfall=False) == items


@pytest.mark.parametrize("kind", ["sheet", "csv"])
def test_overlapping_table_locations_do_not_drop_a_more_precise_range(kind):
    wide = {"kind": kind, "start_row": 1, "end_row": 5, "start_col": 1, "end_col": 2}
    narrow = {**wide, "start_row": 3, "end_row": 4}
    if kind == "sheet":
        wide["sheet"] = narrow["sheet"] = "Revenue"
    a = _item("wide", locator=wide)
    b = _item("narrow", locator=narrow)
    duplicate = _item("same-range", locator=dict(narrow))
    assert _select([a, b, duplicate], 3, fill_shortfall=False) == [a, b]


def test_legacy_conflicted_or_anonymous_spans_are_not_inferred():
    a = _item("a", locator=None)
    b = _item("b", locator={"kind": "page", "page": 0})
    c = _item("c", source="")
    d = _item("", locator=None)
    known = _item("a", locator=dict(_PAGE))
    conflicting_body = replace(a, text="Distinct evidence")
    items = [a, b, c, d, known, conflicting_body]
    assert _select(items, len(items), fill_shortfall=False) == items
    exact_repeat = replace(a)
    assert _select([a, exact_repeat], 2, fill_shortfall=False) == [a]


def test_span_cap_and_fallback_are_explicit_and_preserve_rank_order():
    a, b, c = (_item(name) for name in ("a", "b", "c"))
    useful = _item("other", locator={"kind": "page", "page": 6})
    items = [a, b, c, useful]
    assert _select(items, 3, max_per_span=2) == [a, b, useful]
    assert _select(items, 4, max_per_span=1) == items
    assert _select(items, 4, max_per_span=1, fill_shortfall=False) == [a, useful]


def test_bounded_prefix_is_not_expanded_and_large_top_k_preserves_baseline():
    a, b = _item("a"), _item("b")
    beyond = _item("beyond", locator={"kind": "page", "page": 9})
    ranked = [a, b, beyond]
    assert _select(ranked, 2, candidate_limit=2) == [a, b]
    assert _select(ranked, 2, candidate_limit=2, fill_shortfall=False) == [a]
    assert _select(ranked, 3, candidate_limit=2, fill_shortfall=False) == ranked


def test_large_text_and_untrusted_or_missing_identity_not_compared():
    text = "x" * 20_000
    a, b = _item("a", text=text), _item("b", text=text)
    anonymous = _item("anon", doc_id="")
    another = _item("anon-2", doc_id="")
    items = [a, b, anonymous, another]
    assert _select(items, len(items), fill_shortfall=False) == items


@pytest.mark.parametrize("kwargs", [
    {"candidate_limit": 0}, {"candidate_limit": 513},
    {"max_per_span": 0}, {"max_per_span": True},
])
def test_bad_enabled_limits_refused(kwargs):
    with pytest.raises(ValueError):
        _select([_item("a")], 1, **kwargs)


def test_real_persisted_lexical_locators_survive_selection(tmp_path):
    rows = []
    for item in (
        _item("original"), _item("duplicate"),
        _item("same-doc-new-page", locator={"kind": "page", "page": 4}),
        _item("same-doc-new-fact", text="The audit assignment is valid until Friday."),
    ):
        rows.append({
            "id": item.chunk_id, "doc_id": item.doc_id, "source": item.source,
            "title": item.title, "body": item.text, "kind": "chunk",
            "meta": json.dumps({"locator": item.locator}),
        })
    store = LexicalStore(tmp_path)
    store.add(rows)
    hits = {hit.chunk_id: hit for hit in search_chunks(LexicalStore(tmp_path), "audit", top_k=8)}
    ranked = [hits[row["id"]] for row in rows]
    selected = _select(ranked, 3)
    assert [hit.chunk_id for hit in selected] == [
        "original", "same-doc-new-page", "same-doc-new-fact",
    ]
    assert [hit.locator for hit in selected] == [
        _PAGE, {"kind": "page", "page": 4}, _PAGE,
    ]


def _fixture_rows():
    text = "audit audit audit audit audit annual approval record"
    return [
        {"id": "a", "doc_id": "d", "source": "guide.pdf", "title": "Guide",
         "text": text, "locator": _PAGE, "score": 5.0},
        {"id": "b", "doc_id": "d", "source": "guide.pdf", "title": "Guide",
         "text": text, "locator": _PAGE, "score": 4.0},
        {"id": "c", "doc_id": "d", "source": "guide.pdf", "title": "Guide",
         "text": "The audit assignment is valid until Friday.", "locator": {"kind": "page", "page": 4}, "score": 3.0},
    ]


def test_real_lexical_and_vector_seams_diversify_only_opt_in(tmp_path):
    rows = _fixture_rows()
    lexical, vector = LexicalStore(tmp_path), VectorStore(tmp_path)
    lexical.add([{**r, "kind": "chunk", "body": r["text"],
                  "meta": json.dumps({"locator": r["locator"]})} for r in rows])
    vector.add([{**{key: value for key, value in r.items() if key not in {"locator", "score"}},
                 "ordinal": n, "context": "",
                 "meta": json.dumps({"locator": r["locator"]})} for n, r in enumerate(rows)],
               np.array([[1, 0], [0.99, 0.01], [0.5, 0.5]], dtype=np.float32))
    fake_embeddings = Mock()
    fake_embeddings.embed.return_value = np.array([[1, 0]], dtype=np.float32)
    baseline_lexical = search_chunks(lexical, "audit", top_k=2)
    selected_lexical = search_chunks(lexical, "audit", top_k=2, diverse_evidence=True)
    assert {item.chunk_id for item in baseline_lexical} == {"a", "b"}
    assert selected_lexical[0] == baseline_lexical[0]
    assert selected_lexical[1].chunk_id == "c"
    baseline_dense = semantic_search(fake_embeddings, vector, "audit", top_k=2)
    selected_dense = semantic_search(fake_embeddings, vector, "audit", top_k=2, diverse_evidence=True)
    assert [item.chunk_id for item in selected_dense] == ["a", "c"]
    assert selected_dense[0] == baseline_dense[0]
    assert selected_dense[1].locator == {"kind": "page", "page": 4}
    assert fake_embeddings.embed.call_count == 2  # one real search leg per call


def test_bounded_candidate_expansion_exactly_one_search_and_no_extra_rerank_candidates():
    assert not AgentConfig().diverse_evidence
    assert [diversity_candidate_window(k, enabled=True) for k in (2, 50, 128, 129)] == [6, 128, 128, 129]
    assert diversity_candidate_window(2, enabled=False) == 2
    lexical = Mock()
    lexical.search.side_effect = lambda _q, **kw: _fixture_rows()[:kw["top_k"]]
    search_chunks(lexical, "q", top_k=2, diverse_evidence=True)
    lexical.search.assert_called_once_with("q", kind="chunk", top_k=6)
    lexical.search.reset_mock()
    reranker = Mock()
    reranker.rerank.side_effect = lambda _q, items, **_kw: items
    search_chunks(lexical, "q", top_k=2, reranker=reranker, diverse_evidence=True)
    lexical.search.assert_called_once_with("q", kind="chunk", top_k=20)
    assert reranker.rerank.call_count == 1


def test_degraded_hybrid_returns_baseline_without_diversity():
    lexical, embeddings, vector = Mock(), Mock(), Mock()
    lexical.search.return_value = _fixture_rows()
    embeddings.embed.side_effect = RuntimeError("fixture offline")
    done = Mock()
    fallback = hybrid_search(embeddings, vector, lexical, "q", top_k=2,
                             diverse_evidence=True, on_degraded=done)
    assert [item.chunk_id for item in fallback] == ["a", "b"]
    done.assert_called_once_with()


def test_decomposition_preserves_probe_candidates_until_final_selection(monkeypatch):
    from conftest import FakeLLM

    first, duplicate = _item("first"), _item("duplicate")
    unique = _item("unique", locator={"kind": "page", "page": 7})
    flags = []

    def probe(*_args, **kwargs):
        flags.append(kwargs.get("diverse_evidence", False))
        return [first, duplicate, unique]

    monkeypatch.setattr("lightstack.agent.planner.hybrid_search", probe)
    llm = FakeLLM([{"content": json.dumps({"sub_queries": ["one", "two"]})}])
    used, selected = decomposed_search(llm, None, None, None, "two questions",
                                       top_k=2, diverse_evidence=True)
    assert used == ["one", "two"] and flags == [False, False]
    assert [item.chunk_id for item in selected] == ["first", "unique"]


def test_exact_literal_routing_ignores_diversity_even_when_opted_in(app_config):
    app_config.agent.diverse_evidence = True
    service = LightStack(app_config)
    service._lexical = Mock()
    rows = _fixture_rows()
    for row in rows:
        row["text"] = "The confirmed exact identifier CODE-4321 " + row["text"]
    service._lexical.search_identifier_candidates.return_value = rows
    selected, _ = service._retrieve_direct("CODE-4321", "lexical", 2, exact_identifier="CODE-4321")
    assert [item.chunk_id for item in selected] == ["a", "b"]
    service._lexical.search_identifier_candidates.assert_called_once_with("CODE-4321", top_k=20)
    service._lexical.search.assert_not_called()


def test_evidence_cache_scope_does_not_replay_other_diversity_profile(app_config):
    from conftest import FakeLLM

    app_config.agent.evidence_grading = False
    app_config.cache.evidence_enabled = True
    app_config.rerank.provider = "none"
    service = LightStack(app_config)
    service._llm = FakeLLM([{"content": "Both [S1][S2]."}] * 5)
    service._lexical = Mock()
    service._lexical.search.side_effect = lambda _q, **kw: _fixture_rows()[:kw["top_k"]]
    mark_corpus_revision(service.root, ready=True)

    def run():
        return list(service.stream_query("audit", mode="lexical", top_k=2))

    first, hot = run(), run()
    assert first[-1]["citations"][1]["locator"] == _PAGE
    assert any(event.get("evidence_cached") for event in hot)
    service.cfg.agent.diverse_evidence = True
    varied, hot_varied = run(), run()
    assert not any(event.get("evidence_cached") for event in varied)
    assert varied[-1]["citations"][1]["locator"] == {"kind": "page", "page": 4}
    assert any(event.get("evidence_cached") for event in hot_varied)
    assert service._lexical.search.call_count == 2
