"""Reranker providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from math import isfinite
from typing import Any, TypeVar

from ..errors import ProviderError
from ..runtime_policy import local_model_directory
from ..utils import get_logger

log = get_logger("lightstack.rerank")
_T = TypeVar("_T")
_CROSS_ENCODER_SETUP = (
    "Local cross-encoder unavailable; run 'uv sync --locked --extra local' "
    "in the LightStack checkout or set rerank.provider to none"
)


class _CrossEncoderUnavailable(ProviderError):
    """The configured cross-encoder runtime could not be imported."""


class Reranker(ABC):
    name = "base"

    @abstractmethod
    def rerank(self, query: str, items: list[Any], text_key: str = "text") -> list[Any]:
        """Return items sorted by relevance to query (best first)."""


class NoopReranker(Reranker):
    name = "none"

    def rerank(self, query: str, items: list[Any], text_key: str = "text") -> list[Any]:
        return items


class CrossEncoderReranker(Reranker):
    name = "cross-encoder"

    def __init__(self, model_name: str, *, offline: bool = False):
        self.model_name = model_name
        self.offline = offline
        self._model = None

    def _ensure(self):
        if self._model is None:
            model = str(local_model_directory(self.model_name)) if self.offline else self.model_name
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise _CrossEncoderUnavailable(_CROSS_ENCODER_SETUP) from e

            log.info("loading reranker %s …", self.model_name)
            options = {"local_files_only": True, "trust_remote_code": False, "model_kwargs": {"use_safetensors": True}} if self.offline else {}
            self._model = CrossEncoder(model, max_length=512, **options)

    def rerank(self, query: str, items: list[Any], text_key: str = "text") -> list[Any]:
        if not items:
            return items
        self._ensure()
        pairs = [[query, getattr(it, text_key)[:4000]] for it in items]
        scores = [float(score) for score in self._model.predict(pairs, show_progress_bar=False)]
        if len(scores) != len(items) or not all(isfinite(score) for score in scores):
            raise ValueError("reranker returned invalid scores")
        return [items[i] for i in sorted(range(len(items)), key=scores.__getitem__, reverse=True)]


class CohereReranker(Reranker):
    """Cohere Rerank API (v2). Requires COHERE_API_KEY; uses httpx (no extra dep)."""

    name = "cohere"
    _API = "https://api.cohere.com/v2/rerank"

    def __init__(self, model_name: str, api_key_env: str = "COHERE_API_KEY"):
        import os

        self.model_name = model_name
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise ValueError(f"missing {api_key_env} for cohere reranker")

    def rerank(self, query: str, items: list[Any], text_key: str = "text") -> list[Any]:
        if not items:
            return items
        import httpx

        resp = httpx.post(
            self._API,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_name,
                "query": query,
                "documents": [getattr(it, text_key)[:4000] for it in items],
                "top_n": len(items),
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        by_index: dict[int, float] = {}
        for result in results:
            index = result["index"]
            score = result["relevance_score"]
            if (
                type(index) is not int
                or not 0 <= index < len(items)
                or index in by_index
                or type(score) not in (float, int)
                or not isfinite(score)
            ):
                raise ValueError("reranker returned an invalid index or score")
            by_index[index] = float(score)
        if len(by_index) != len(items):
            raise ValueError("reranker returned an incomplete ranking")
        order = sorted(range(len(items)), key=by_index.__getitem__, reverse=True)
        return [items[index] for index in order]


def rerank_or_original(
    reranker: Reranker | None,
    query: str,
    items: list[_T],
    text_key: str = "text",
    *,
    on_degraded: Callable[[], None] | None = None,
) -> list[_T]:
    """Keep evidence on reranking failure and signal fallback to cache callers."""
    if reranker is None or not items:
        return items
    try:
        ranked = reranker.rerank(query, list(items), text_key=text_key)
        if not isinstance(ranked, list) or Counter(map(id, ranked)) != Counter(map(id, items)):
            raise ValueError("ranking is not a permutation of the candidates")
        return ranked
    except Exception as exc:
        if isinstance(exc, _CrossEncoderUnavailable):
            log.warning("%s; using retrieval order", _CROSS_ENCODER_SETUP)
        else:
            log.warning("reranking unavailable (%s); using retrieval order", type(exc).__name__)
        if on_degraded is not None:
            on_degraded()
        return items


def make_reranker(
    provider: str, model: str, *, offline: bool = False, max_candidates: int | None = None,
) -> Reranker:
    if provider in ("none", "noop"):
        return NoopReranker()
    if provider == "cross-encoder":
        reranker: Reranker = CrossEncoderReranker(model, offline=offline)
    elif provider == "cohere":
        if offline:
            raise ProviderError("offline runtime requires local or disabled reranking")
        reranker = CohereReranker(model or "rerank-v3.5")
    else:
        raise ValueError(f"unknown reranker provider: {provider}")
    if max_candidates is not None:
        from .rerank_budget import BudgetedReranker

        return BudgetedReranker(reranker, max_candidates)
    return reranker
