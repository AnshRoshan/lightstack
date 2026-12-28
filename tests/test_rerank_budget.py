"""Candidate caps and fallback are exact; model quality is not simulated."""

from __future__ import annotations

from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest

from lightstack.config import RerankConfig
from lightstack.providers.rerank_budget import BudgetedReranker
from lightstack.providers.reranker import (
    CrossEncoderReranker,
    NoopReranker,
    make_reranker,
    rerank_or_original,
)
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.retrieval.vector_rag import hybrid_search, semantic_search
from lightstack.service import LightStack
from lightstack.types import RetrievedItem


def _hits(count):
    return [
        RetrievedItem(chunk_id=str(i), text=f"Evidence {i}", score=1.0 / (i + 1),
                      origin="hybrid", locator={"kind": "page", "page": i + 1})
        for i in range(count)
    ]


class Reverse:
    name = "fake-cross-encoder"

    def __init__(self):
        self.calls = []

    def rerank(self, query, items, text_key="text"):
        self.calls.append((query, list(items), text_key))
        # Even an in-place sort of the provider input cannot reorder the
        # caller's list or leak a partially reranked tail.
        items.reverse()
        return items


@pytest.mark.parametrize(("count", "budget"), [(0, 2), (1, 2), (2, 2), (5, 4), (80, 12)])
def test_exact_candidate_cap_and_native_order_tail(count, budget):
    items = _hits(count)
    original = list(items)
    evidence = [(item.score, item.locator, item.origin) for item in items]
    provider = Reverse()
    degraded = Mock()
    wrapper = BudgetedReranker(provider, budget)
    ranked = rerank_or_original(wrapper, "question", items, on_degraded=degraded)
    expected = [*reversed(items[:budget]), *items[budget:]]
    assert [id(item) for item in ranked] == [id(item) for item in expected]
    assert items == original
    assert [(item.score, item.locator, item.origin) for item in items] == evidence
    if count > 1:
        assert provider.calls == [("question", original[:budget], "text")]
    else:
        assert not provider.calls
    degraded.assert_not_called()


@pytest.mark.parametrize("kind", ["throws", "missing", "duplicate", "invented", "tuple", "foreign-tail"])
def test_invalid_prefix_permutation_or_exception_returns_original(kind):
    items = _hits(4)
    provider = Mock()
    provider.name = "fake"
    if kind == "throws":
        provider.rerank.side_effect = RuntimeError("model unavailable")
    elif kind == "missing":
        provider.rerank.return_value = [items[0]]
    elif kind == "duplicate":
        provider.rerank.return_value = [items[0], items[0]]
    elif kind == "invented":
        provider.rerank.return_value = [items[0], RetrievedItem(chunk_id="invented")]
    elif kind == "tuple":
        provider.rerank.return_value = (items[1], items[0])
    else:
        provider.rerank.return_value = [items[2], items[3]]
    degraded = Mock()
    result = rerank_or_original(BudgetedReranker(provider, 2), "q", items, on_degraded=degraded)
    assert result is items
    provider.rerank.assert_called_once_with("q", items[:2], text_key="text")
    degraded.assert_called_once_with()


@pytest.mark.parametrize("invalid", [0, 1, -2, 2.0, True, "4"])
def test_invalid_budgets_rejected(invalid):
    with pytest.raises(ValueError, match="candidate budget"):
        BudgetedReranker(Reverse(), invalid)


def test_budget_is_per_invocation_not_mutable_global_state():
    provider = Reverse()
    reranker = BudgetedReranker(provider, 3)
    left, right = _hits(9), _hits(5)
    assert len(reranker.rerank("left", left, text_key="title")) == 9
    assert len(reranker.rerank("right", right)) == 5
    assert provider.calls == [("left", left[:3], "title"), ("right", right[:3], "text")]


def test_default_factory_unwrapped_and_service_config_uses_wrapper(app_config):
    assert RerankConfig().max_candidates is None
    unwrapped = make_reranker("cross-encoder", "fixture", offline=True)
    assert isinstance(unwrapped, CrossEncoderReranker) and unwrapped._model is None
    app_config.rerank.provider = "cross-encoder"
    app_config.rerank.max_candidates = 3
    service = LightStack(app_config)
    assert isinstance(service.reranker, BudgetedReranker)
    assert service.reranker.max_candidates == 3
    assert service.reranker.delegate._model is None
    assert service.reranker is service.reranker  # lazy provider reuse
    assert isinstance(make_reranker("none", "fixture", max_candidates=3), NoopReranker)


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_retrieval_reranks_only_first_candidates_then_preserves_tail(mode):
    def rows(start):
        return [
            {"id": str(i), "doc_id": "d", "text": f"Evidence {i}", "source": "fixture",
             "title": "fixture", "score": 1.0 / (i + 1)}
            for i in range(start, start + 6)
        ]

    lexical, vector, embeddings = Mock(), Mock(), Mock()
    lexical.search.return_value = rows(2)
    vector.search.return_value = rows(0)
    embeddings.embed.return_value = np.array([[1, 0]], dtype=float)
    if mode == "lexical":
        call = partial(search_chunks, lexical, "q", top_k=6)
    elif mode == "vector":
        call = partial(semantic_search, embeddings, vector, "q", top_k=6)
    else:
        call = partial(hybrid_search, embeddings, vector, lexical, "q", top_k=6)
    base = call(reranker=None)
    fake = Reverse()
    result = call(reranker=BudgetedReranker(fake, 3))
    assert [item.chunk_id for item in fake.calls[0][1]] == [item.chunk_id for item in base[:3]]
    assert result == [*reversed(base[:3]), *base[3:]]
