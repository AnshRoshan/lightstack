"""Offline checks for bounded hybrid overlap and observable degradation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, get_ident
from unittest.mock import Mock

import numpy as np
import pytest

from lightstack.errors import StoreError
from lightstack.retrieval import vector_rag
from lightstack.retrieval.lexical_rag import search_chunks, search_identifier_candidates
from lightstack.retrieval.vector_rag import hybrid_search, semantic_search
from lightstack.stores.lexical import LexicalStore


def _hit(key: str) -> dict:
    return {
        "id": key, "doc_id": "doc", "source": "manual.pdf",
        "title": key, "text": f"content for {key}", "score": 1.0,
    }


def _stores():
    e, d, s = Mock(), Mock(), Mock()
    e.embed.return_value = np.array([[1.0, 0.0]])
    d.search.return_value = [_hit("dense"), _hit("shared")]
    s.search.return_value = [_hit("lexical"), _hit("shared")]
    return e, d, s


def test_opt_in_overlaps_with_dense_but_keeps_exact_serial_ranking():
    e, d, s = _stores()
    caller = get_ident()
    serial = hybrid_search(e, d, s, "q", top_k=3)
    each_started = Barrier(2, timeout=3)

    def embed(_texts):
        assert get_ident() == caller
        each_started.wait()
        return e.embed.return_value

    def lexical(_q, **_kwargs):
        assert get_ident() != caller
        each_started.wait()
        return s.search.return_value

    e.embed.side_effect = embed
    s.search.side_effect = lexical
    degraded = Mock()
    parallel = hybrid_search(e, d, s, "q", top_k=3, parallel=True, on_degraded=degraded)
    assert [item.chunk_id for item in parallel] == ["shared", "dense", "lexical"]
    assert parallel == serial
    degraded.assert_not_called()


def test_default_calls_both_legs_synchronously_in_caller():
    e, d, s = _stores()
    order = []

    def record(name, result):
        order.append((name, get_ident()))
        return result

    e.embed.side_effect = lambda _texts: record("dense", e.embed.return_value)
    s.search.side_effect = lambda _q, **_kwargs: record("sparse", s.search.return_value)
    assert hybrid_search(e, d, s, "q")
    assert order == [("dense", get_ident()), ("sparse", get_ident())]


def test_empty_parallel_query_never_schedules_or_calls_retrieval(monkeypatch):
    e, d, s = _stores()
    submit = Mock()
    monkeypatch.setattr(vector_rag._sparse_pool, "submit", submit)
    assert hybrid_search(e, d, s, "  ", parallel=True) == []
    assert hybrid_search(e, d, s, "q", top_k=0, parallel=True) == []
    submit.assert_not_called()
    assert not e.mock_calls and not d.mock_calls and not s.mock_calls


def test_pool_saturation_keeps_next_query_serial_without_waiting():
    all_workers_started = Barrier(5, timeout=3)
    release = Event()
    caller = get_ident()

    def occupy_slot():
        e, d, s = _stores()

        def lexical(_q, **_kwargs):
            all_workers_started.wait()
            assert release.wait(3)
            return s.search.return_value

        s.search.side_effect = lexical
        return hybrid_search(e, d, s, "block", parallel=True)

    with ThreadPoolExecutor(max_workers=4) as queries:
        work = [queries.submit(occupy_slot) for _ in range(4)]
        try:
            all_workers_started.wait()
            e, d, s = _stores()

            def serial_lexical(_q, **_kwargs):
                assert get_ident() == caller
                assert all(not future.done() for future in work)
                return s.search.return_value

            s.search.side_effect = serial_lexical
            degraded = Mock()
            assert len(hybrid_search(e, d, s, "excess", parallel=True, on_degraded=degraded)) == 3
            degraded.assert_not_called()
            s.search.assert_called_once()
        finally:
            release.set()
        assert all(len(future.result(timeout=3)) == 3 for future in work)


def test_unavailable_executor_falls_back_to_serial(monkeypatch):
    e, d, s = _stores()
    degraded = Mock()
    submit = Mock(side_effect=RuntimeError("executor shut down"))
    monkeypatch.setattr(vector_rag._sparse_pool, "submit", submit)
    for _ in range(5):
        assert len(hybrid_search(e, d, s, "q", parallel=True, on_degraded=degraded)) == 3
    assert submit.call_count == 5  # failed submissions did not exhaust slots
    assert s.search.call_count == 5  # one serial lexical read per query
    degraded.assert_not_called()


@pytest.mark.parametrize("failed", ["dense", "sparse", "both"])
def test_parallel_failure_keeps_native_evidence_or_typed_error(failed):
    e, d, s = _stores()
    degraded = Mock()
    if failed in {"dense", "both"}:
        d.search.side_effect = RuntimeError("test dense failure")
    if failed in {"sparse", "both"}:
        s.search.side_effect = RuntimeError("test lexical failure")
    if failed == "both":
        with pytest.raises(StoreError, match="both retrieval legs failed"):
            hybrid_search(e, d, s, "q", parallel=True, on_degraded=degraded)
    else:
        result = hybrid_search(e, d, s, "q", parallel=True, on_degraded=degraded)
        assert [item.origin for item in result] == ["lexical" if failed == "dense" else "vector"] * 2
        assert [item.score for item in result] == [1.0, 1.0]
        degraded.assert_called_once_with()
    s.search.assert_called_once()


@pytest.mark.parametrize("mode", ["lexical", "dense", "hybrid", "hybrid-failed-leg"])
def test_rerank_fallback_signals_degradation_once_without_losing_evidence(mode):
    e, d, s = _stores()
    invalid = Mock()
    invalid.rerank.return_value = []
    degraded = Mock()
    if mode == "lexical":
        result = search_chunks(s, "q", reranker=invalid, on_degraded=degraded)
        assert [item.chunk_id for item in result] == ["lexical", "shared"]
    elif mode == "dense":
        result = semantic_search(e, d, "q", reranker=invalid, on_degraded=degraded)
        assert [item.chunk_id for item in result] == ["dense", "shared"]
    else:
        if mode == "hybrid-failed-leg":
            s.search.side_effect = RuntimeError("test lexical failure")
        result = hybrid_search(e, d, s, "q", parallel=True, reranker=invalid, on_degraded=degraded)
        assert result[0].chunk_id == ("dense" if mode == "hybrid-failed-leg" else "shared")
    degraded.assert_called_once_with()


def test_concurrent_cold_lexical_store_then_parallel_search(tmp_path):
    store = LexicalStore(tmp_path)
    readers_ready = Barrier(4, timeout=3)

    def cold_read(_):
        readers_ready.wait()
        return store.search("needle", kind="chunk")

    with ThreadPoolExecutor(max_workers=4) as callers:
        assert list(callers.map(cold_read, range(4))) == [[], [], [], []]

    row = _hit("dense")
    store.add([{**row, "body": "needle " + row["text"]}])
    e, d, _ = _stores()
    d.search.return_value = [{**row, "text": "needle " + row["text"]}]
    reopened = LexicalStore(tmp_path)
    result = hybrid_search(e, d, reopened, "needle", parallel=True)
    assert [(item.chunk_id, item.origin) for item in result] == [("dense", "hybrid")]


def test_identifier_candidates_require_adjacent_tokens_in_chunks(tmp_path):
    store = LexicalStore(tmp_path)
    store.add([
        {"id": "matches-body", "body": "The incident guide lists code-4212 as a routing error."},
        {"id": "matches-title", "title": "CODE-4212 troubleshooting", "body": "Restart the service."},
        {"id": "space-variant", "body": "The filing code 4212 is retired."},
        {"id": "suffix", "body": "CODE-42120 means something else."},
        {"id": "separate", "body": "The code is 4212."},
        {"id": "page", "kind": "page", "body": "CODE-4212"},
    ])
    hits = search_identifier_candidates(store, "CODE-4212", 20)
    # The caller applies its literal boundary check to reject the space variant.
    assert {item.chunk_id for item in hits} == {"matches-body", "matches-title", "space-variant"}
    assert len(search_identifier_candidates(store, "CODE-4212", top_k=1)) == 1
    assert not search_identifier_candidates(store, 'CODE-4212"', top_k=20)
