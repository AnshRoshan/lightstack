"""Deterministic retrieval regressions; no models, credentials or network."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from lightstack.errors import ProviderError, StoreError
from lightstack.providers.embeddings import OpenAICompatEmbeddings
from lightstack.providers.reranker import CohereReranker, rerank_or_original
from lightstack.retrieval.evaluator import EvidenceGrader
from lightstack.retrieval.lexical_rag import search_pages
from lightstack.retrieval.vector_rag import hybrid_search, rrf
from lightstack.stores.vector import VectorStore
from lightstack.types import RetrievedItem


def _row(key: str, score: float = 0.8) -> dict:
    return {
        "id": key, "doc_id": f"d-{key}", "source": f"{key}.md",
        "title": key, "text": f"Evidence for {key}", "score": score,
    }


def test_rrf_duplicate_only_votes_once_and_preserves_raw_evidence():
    noisy = RetrievedItem(chunk_id="noisy", origin="vector", score=0.8)
    relevant = RetrievedItem(chunk_id="answer", origin="vector", score=0.7)
    sparse_hit = RetrievedItem(chunk_id="answer", origin="lexical", score=4.0)
    result = rrf([[noisy, noisy, noisy, relevant], [sparse_hit]])
    assert [item.chunk_id for item in result] == ["answer", "noisy"]
    assert result[0].score == round(1 / 62 + 1 / 61, 6)
    assert result[0].origin == "hybrid" and result[0] is not relevant
    assert (noisy.origin, noisy.score, relevant.origin, relevant.score) == ("vector", 0.8, "vector", 0.7)


def test_rrf_retains_distinct_unidentified_passages_and_stable_ties():
    one = RetrievedItem(source="same.md", text="first passage")
    two = RetrievedItem(source="same.md", text="second passage")
    assert [r.text for r in rrf([[one, two]])] == ["first passage", "second passage"]
    assert [r.text for r in rrf([[one], [two]])] == ["first passage", "second passage"]


def test_hybrid_golden_consensus_and_single_candidate_window():
    embeddings = Mock()
    embeddings.embed.return_value = np.array([[1.0, 0.0]])
    dense = Mock()
    dense.search.return_value = [_row("dense-only"), _row("answer")]
    sparse = Mock()
    sparse.search.return_value = [_row("sparse-only", 8.0), _row("answer", 7.0)]
    result = hybrid_search(embeddings, dense, sparse, "exact golden query", top_k=2)
    assert [item.chunk_id for item in result] == ["answer", "dense-only"]
    assert dense.search.call_args.kwargs == {"top_k": 6}
    sparse.search.assert_called_once_with("exact golden query", kind="chunk", top_k=6)


def test_each_hybrid_branch_can_fail_without_discarding_surviving_evidence():
    embeddings = Mock()
    embeddings.embed.return_value = np.array([[1.0, 0.0]])
    dense = Mock()
    dense.search.return_value = [_row("answer", 0.9)]
    sparse = Mock()
    sparse.search.side_effect = RuntimeError("offline lexical")
    dense_hit = hybrid_search(embeddings, dense, sparse, "q", top_k=1)[0]
    assert (dense_hit.origin, dense_hit.score) == ("vector", 0.9)
    sparse.search.side_effect = None
    sparse.search.return_value = [_row("answer", 8.0)]
    dense.search.side_effect = RuntimeError("offline vector")
    sparse_hit = hybrid_search(embeddings, dense, sparse, "q", top_k=1)[0]
    assert (sparse_hit.origin, sparse_hit.score) == ("lexical", 8.0)


def test_dual_failure_is_not_a_successful_empty_retrieval():
    dense, sparse, embeddings = Mock(), Mock(), Mock()
    embeddings.embed.side_effect = RuntimeError("dense unavailable")
    sparse.search.side_effect = RuntimeError("lexical unavailable")
    try:
        hybrid_search(embeddings, dense, sparse, "q")
    except StoreError as exc:
        assert "both retrieval legs failed" in str(exc)
    else:
        raise AssertionError("dual backend error must not be reported as an empty corpus")


def test_empty_or_nonpositive_search_has_no_io():
    dense, sparse, embeddings = Mock(), Mock(), Mock()
    assert hybrid_search(embeddings, dense, sparse, "   ") == []
    assert hybrid_search(embeddings, dense, sparse, "q", top_k=0) == []
    assert search_pages(sparse, "q", top_k=-1) == []
    assert not embeddings.mock_calls and not dense.mock_calls and not sparse.mock_calls


def test_reranker_must_keep_every_candidate():
    first, second = RetrievedItem(), RetrievedItem()
    provider = Mock()
    for invalid in ([first], [first, first], [first, RetrievedItem()], iter([second, first])):
        provider.rerank.return_value = invalid
        ranked = rerank_or_original(provider, "q", [first, second])
        assert len(ranked) == 2 and ranked[0] is first and ranked[1] is second
    provider.rerank.return_value = [second, first]
    assert rerank_or_original(provider, "q", [first, second])[0] is second


def test_cohere_incomplete_or_invalid_result_keeps_full_retrieval_order():
    items = [RetrievedItem(text="one"), RetrievedItem(text="two")]
    provider = object.__new__(CohereReranker)
    provider.model_name = "fixture"
    provider.api_key = "fixture"
    for rows in (
        [{"index": 1, "relevance_score": 0.99}],
        [{"index": 1, "relevance_score": 0.99}, {"index": 1, "relevance_score": 0.5}],
        [{"index": 1, "relevance_score": float("nan")}, {"index": 0, "relevance_score": 0.5}],
    ):
        with patch("httpx.post") as post:
            post.return_value.json.return_value = {"results": rows}
            assert rerank_or_original(provider, "q", items) is items


def test_llm_grade_requires_exact_score_and_accepts_ten():
    llm = Mock()
    grader = EvidenceGrader(grader="llm", llm=llm)
    item = RetrievedItem(text="a source")
    for content, expected in (
        ("10", ("correct", 1.0)),
        (" 0\n", ("incorrect", 0.0)),
        ("Score: 10", ("ambiguous", None)),
        ("42", ("ambiguous", None)),
        ("10\n0", ("ambiguous", None)),
    ):
        llm.chat.return_value = SimpleNamespace(content=content)
        verdict = grader.grade("question", [item])
        assert (verdict["action"], verdict["score"]) == expected


def test_heuristic_never_spends_reranker_call_or_calibrates_non_dense_scores():
    reranker = Mock()
    grader = EvidenceGrader(reranker=reranker)
    bad_scores = [
        RetrievedItem(score=10.0, origin="lexical"),
        RetrievedItem(score=0.8, origin="hybrid"),
        RetrievedItem(score=float("inf"), origin="vector"),
        RetrievedItem(score=-0.1, origin="vector"),
    ]
    assert grader.grade("q", bad_scores)["action"] == "ambiguous"
    assert grader.grade("q", [*bad_scores, RetrievedItem(score=0.8, origin="vector")])["action"] == "correct"
    reranker.rerank.assert_not_called()


def test_refinement_preserves_original_sentence_order_and_citation_identity():
    ranker = Mock()
    ranker.rerank.side_effect = lambda _query, items, **_kwargs: list(reversed(items))
    grade = EvidenceGrader(reranker=ranker)
    first = "The first long sentence talks about another subject."
    second = "The second long sentence describes a relevant rule."
    third = "The third long sentence states a relevant exception."
    item = RetrievedItem(ref_id="S1", chunk_id="c", text=f"{first} {second} {third}")
    out = grade.refine("rule exception", [item], max_strips=2)
    assert out[0].text == f"{second} … {third}"
    assert out[0].ref_id == "S1" and out[0].chunk_id == "c"
    assert item.text.startswith(first)


def _embedding_fixture(data_sets: list[list[SimpleNamespace]]) -> OpenAICompatEmbeddings:
    provider = object.__new__(OpenAICompatEmbeddings)
    provider.model_name = "fixture"
    provider.dim = 0
    provider.batch_size = 2
    provider.client = Mock()
    provider.client.embeddings.create.side_effect = [
        SimpleNamespace(data=data) for data in data_sets
    ]
    return provider


def test_embedding_response_restores_batch_order_and_normalizes():
    provider = _embedding_fixture([
        [SimpleNamespace(index=1, embedding=[0.0, 5.0]), SimpleNamespace(index=0, embedding=[3.0, 0.0])],
        [SimpleNamespace(index=0, embedding=[1.0, 1.0])],
    ])
    matrix = provider.embed(["one", "two", "three"])
    np.testing.assert_allclose(matrix, [[1, 0], [0, 1], [2**-0.5, 2**-0.5]])
    assert matrix.dtype == np.float32 and provider.dim == 2


def test_embedding_response_rejects_duplicates_missing_and_nonfinite():
    for bad_data in (
        [SimpleNamespace(index=0, embedding=[1.0, 0.0])],
        [SimpleNamespace(index=0, embedding=[1.0]), SimpleNamespace(index=0, embedding=[2.0])],
        [SimpleNamespace(index=0, embedding=[1.0]), SimpleNamespace(index=1, embedding=[float("inf")])],
    ):
        provider = _embedding_fixture([bad_data])
        try:
            provider.embed(["one", "two"])
        except ProviderError:
            assert provider.dim == 0
        else:
            raise AssertionError("malformed response must fail without accepting a dimension")


def test_vector_delete_opens_existing_handle_before_first_query():
    store = object.__new__(VectorStore)
    store.dir = MagicMock()
    (store.dir / "chunks.lance").exists.return_value = True
    store._table = None
    db = Mock()
    with patch.dict(sys.modules, {"lancedb": SimpleNamespace(connect=Mock(return_value=db))}):
        store.delete_doc("one")
    db.open_table.assert_called_once_with("chunks")
    db.open_table.return_value.delete.assert_called_once_with("doc_id = 'one'")




def test_vector_preflight_reads_actual_dimension_without_creating_or_mutating():
    store = object.__new__(VectorStore)
    store.get_meta = Mock(return_value={})
    table = Mock()
    table.schema.field.return_value.type.list_size = 2
    store._open_existing = Mock(return_value=table)
    store._ensure_table = Mock(side_effect=AssertionError("should not create table"))
    try:
        store.validate_batch(1, np.array([[1, 0, 0]], dtype=np.float32))
    except StoreError as exc:
        assert "store has 2, provider gives 3" in str(exc)
    else:
        raise AssertionError("same row count does not imply compatible dimensions")
    store._ensure_table.assert_not_called()
    table.delete.assert_not_called()
    table.add.assert_not_called()




def test_vector_reopen_replaces_only_exact_document_in_real_lance(tmp_path):
    initial = VectorStore(tmp_path)
    rows = [
        {
            "id": key, "doc_id": doc_id, "ordinal": 0, "title": key, "source": "fixture",
            "text": key, "context": "", "meta": "{}",
        }
        for key, doc_id in [("old", "owner's guide"), ("keep", "another guide")]
    ]
    initial.add(rows, np.eye(2, dtype=np.float32))

    reopened = VectorStore(tmp_path)
    reopened.delete_doc("owner's guide")
    reopened.add([{**rows[0], "id": "new"}], np.array([[1, 0]], dtype=np.float32))
    assert reopened.count() == 2
    assert [row["id"] for row in reopened.get_by_ids(["old", "keep", "new"])] == ["keep", "new"]




def test_hybrid_signals_degradation_only_on_a_failed_leg():
    dense, sparse, embeddings, on_degraded = Mock(), Mock(), Mock(), Mock()
    embeddings.embed.return_value = np.array([[1.0, 0.0]])
    dense.search.return_value = []
    sparse.search.return_value = [_row("only")]
    assert hybrid_search(embeddings, dense, sparse, "q", on_degraded=on_degraded)
    on_degraded.assert_not_called()
    dense.search.side_effect = RuntimeError("fictional dense outage")
    assert hybrid_search(embeddings, dense, sparse, "q", on_degraded=on_degraded)
    on_degraded.assert_called_once_with()
