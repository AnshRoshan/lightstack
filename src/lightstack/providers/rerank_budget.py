"""Opt-in rank-only candidate budgeting for expensive reranker calls."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .reranker import Reranker


class BudgetedReranker(Reranker):
    """Rerank a bounded prefix of the retrieval order, then keep its tail intact.

    The budget bounds candidate submissions per rerank invocation, not entire
    agent turns or unknown internal model work. Ranking earlier in the cascade
    determines eligibility. This is a cost/quality trade-off, not a quality
    guarantee.
    """

    def __init__(self, delegate: Reranker, max_candidates: int):
        if type(max_candidates) is not int or max_candidates < 2:
            raise ValueError("rerank candidate budget must be an integer of at least two")
        self.delegate = delegate
        self.max_candidates = max_candidates
        self.name = delegate.name

    def rerank(self, query: str, items: list[Any], text_key: str = "text") -> list[Any]:
        if len(items) <= 1:
            return items
        prefix = items[:self.max_candidates]
        # Providers may reorder their input list; validate against the
        # unchanged prefix, never compare scores from distinct ranking legs.
        ranked = self.delegate.rerank(query, list(prefix), text_key=text_key)
        if not isinstance(ranked, list) or Counter(map(id, ranked)) != Counter(map(id, prefix)):
            raise ValueError("rerank stage returned an invalid candidate permutation")
        return [*ranked, *items[self.max_candidates:]]
