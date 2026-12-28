"""Vectorless page-level + chunk-level BM25 retrieval."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..metadata_filters import MetadataFilter
from ..provenance import normalize_locator
from ..providers.reranker import rerank_or_original
from ..types import RetrievedItem
from .diversity import diversity_candidate_window, select_diverse_evidence


def search_pages(
    lexical_store, query: str, top_k: int = 5, *, diverse_evidence: bool = False,
) -> list[RetrievedItem]:
    if top_k <= 0 or not query.strip():
        return []
    limit = diversity_candidate_window(top_k, enabled=diverse_evidence)
    hits = lexical_store.search(query, kind="page", top_k=limit)
    items = [
        RetrievedItem(
            chunk_id=r["id"],
            doc_id=r["doc_id"],
            source=r["source"],
            title=r["title"],
            text=r["text"],
            locator=normalize_locator(r.get("locator")),
            score=float(r["score"]),
            origin="page",
        )
        for r in hits
    ]
    return select_diverse_evidence(items, top_k, enabled=diverse_evidence)


def search_chunks(
    lexical_store,
    query: str,
    top_k: int = 10,
    reranker=None,
    *,
    on_degraded: Callable[[], None] | None = None,
    diverse_evidence: bool = False,
    metadata_filter: MetadataFilter | None = None,
) -> list[RetrievedItem]:
    if top_k <= 0 or not query.strip():
        return []
    limit = (
        max(top_k * 3, 20) if reranker is not None
        else diversity_candidate_window(top_k, enabled=diverse_evidence)
    )
    options = {"metadata_filter": metadata_filter} if metadata_filter is not None else {}
    items = _chunk_items(lexical_store.search(query, kind="chunk", top_k=limit, **options))
    ranked = rerank_or_original(reranker, query, items, on_degraded=on_degraded)
    return select_diverse_evidence(
        ranked, top_k, enabled=diverse_evidence and (reranker is None or ranked is not items),
    )


def search_identifier_candidates(lexical_store, identifier: str, top_k: int = 20) -> list[RetrievedItem]:
    return _chunk_items(lexical_store.search_identifier_candidates(identifier, top_k=top_k))


def _chunk_items(hits: list[dict[str, Any]]) -> list[RetrievedItem]:
    return [
        RetrievedItem(
            chunk_id=r["id"],
            doc_id=r["doc_id"],
            source=r["source"],
            title=r["title"],
            text=r["text"],
            locator=normalize_locator(r.get("locator")),
            score=float(r["score"]),
            origin="lexical",
        )
        for r in hits
    ]
