"""Dense vector retrieval and rank-based hybrid fusion."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from threading import BoundedSemaphore

import numpy as np

from ..errors import StoreError
from ..metadata_filters import FilterUnavailable, MetadataFilter
from ..provenance import normalize_locator
from ..providers.embeddings import embed_for
from ..providers.reranker import rerank_or_original
from ..types import RetrievedItem
from ..utils import get_logger
from .diversity import diversity_candidate_window, select_diverse_evidence
from .lexical_rag import search_chunks

log = get_logger("lightstack.vector_rag")

_SPARSE_WORKERS = 4
_sparse_pool = ThreadPoolExecutor(max_workers=_SPARSE_WORKERS, thread_name_prefix="lightstack-bm25")
_sparse_slots = BoundedSemaphore(_SPARSE_WORKERS)


def _submit_sparse(
    lexical_store, query: str, limit: int, metadata_filter: MetadataFilter | None = None,
) -> Future[list[RetrievedItem]] | None:
    # The pool's queue is otherwise unbounded. Under load, don't enqueue more
    # work or wait for a slot: preserve the original serial execution path.
    slots = _sparse_slots
    if not slots.acquire(blocking=False):
        return None
    try:
        options = {"metadata_filter": metadata_filter} if metadata_filter is not None else {}
        future = _sparse_pool.submit(search_chunks, lexical_store, query, top_k=limit, **options)
    except RuntimeError:
        slots.release()
        return None
    future.add_done_callback(lambda _: slots.release())
    return future


def _dense_items(
    embeddings, vector_store, query: str, limit: int, metadata_filter: MetadataFilter | None = None,
) -> list[RetrievedItem]:
    qvec = embed_for(embeddings, [query], "query")[0]
    options = {"metadata_filter": metadata_filter} if metadata_filter is not None else {}
    return [
        RetrievedItem(
            chunk_id=row["id"],
            doc_id=row["doc_id"],
            source=row["source"],
            title=row["title"],
            text=row["text"],
            locator=normalize_locator(row.get("locator")),
            score=float(row["score"]),
            origin="vector",
        )
        for row in vector_store.search(np.asarray(qvec), top_k=limit, **options)
    ]


def semantic_search(
    embeddings,
    vector_store,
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
    if metadata_filter is not None:
        scope = vector_store.metadata_scope(metadata_filter)
        if not _scope_nonempty(scope, metadata_filter):
            return []
    limit = (
        max(top_k * 2, 20) if reranker is not None
        else diversity_candidate_window(top_k, enabled=diverse_evidence)
    )
    options = {"metadata_filter": metadata_filter} if metadata_filter is not None else {}
    items = _dense_items(embeddings, vector_store, query, limit, **options)
    ranked = rerank_or_original(reranker, query, items, on_degraded=on_degraded)
    return select_diverse_evidence(
        ranked, top_k, enabled=diverse_evidence and (reranker is None or ranked is not items),
    )


def _rank_key(item: RetrievedItem) -> tuple[str, ...]:
    if item.chunk_id:
        return ("chunk", item.chunk_id)
    locator = normalize_locator(item.locator)
    position = json.dumps(locator, sort_keys=True, separators=(",", ":")) if locator else ""
    return ("fallback", item.doc_id, item.source, item.title, item.text, position)


def _merge_locators(
    rows: list[list[RetrievedItem]],
) -> dict[tuple[str, ...], dict | None]:
    """Withhold a claimed position if observations disagree on identity or position."""
    first: dict[tuple[str, ...], RetrievedItem] = {}
    locators: dict[tuple[str, ...], dict | None] = {}
    conflicts: set[tuple[str, ...]] = set()
    for ranklist in rows:
        for item in ranklist:
            key = _rank_key(item)
            locator = normalize_locator(item.locator)
            if key not in first:
                first[key] = item
                locators[key] = locator
                # A previously fused hit with no position may already have
                # withheld a conflict. Later fusion must not resurrect it.
                if item.origin == "hybrid" and locator is None:
                    conflicts.add(key)
                continue
            previous = first[key]
            if key in conflicts:
                continue
            old = locators[key]
            if (
                (item.doc_id, item.source, item.text) != (previous.doc_id, previous.source, previous.text)
                or (old is not None and locator is not None and old != locator)
                or (item.origin == "hybrid" and locator is None)
            ):
                conflicts.add(key)
                locators[key] = None
            elif old is None and locator is not None:
                locators[key] = locator
    return locators


def rrf(ranklists: list[list[RetrievedItem]], k: int = 60) -> list[RetrievedItem]:
    """Fuse independent rankings without mutating hits or counting duplicates twice."""
    if k < 0:
        raise ValueError("rank constant must be non-negative")
    scores: dict[tuple[str, ...], float] = {}
    items: dict[tuple[str, ...], RetrievedItem] = {}
    for ranklist in ranklists:
        seen: set[tuple[str, ...]] = set()
        for item in ranklist:
            key = _rank_key(item)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + len(seen))
            items.setdefault(key, item)
    keys = sorted(items, key=scores.__getitem__, reverse=True)
    locators = _merge_locators(ranklists)
    return [
        replace(items[key], score=round(scores[key], 6), origin="hybrid", locator=locators[key])
        for key in keys
    ]


def hybrid_search(
    embeddings,
    vector_store,
    lexical_store,
    query: str,
    top_k: int = 10,
    reranker=None,
    *,
    parallel: bool = False,
    on_degraded: Callable[[], None] | None = None,
    diverse_evidence: bool = False,
    metadata_filter: MetadataFilter | None = None,
) -> list[RetrievedItem]:
    """Search both stores, optionally overlapping a thread-safe lexical read with dense search."""
    if top_k <= 0 or not query.strip():
        return []
    limit = top_k * 3
    options = {"metadata_filter": metadata_filter} if metadata_filter is not None else {}
    if metadata_filter is not None:
        try:
            scope = vector_store.metadata_scope(metadata_filter)
            if bool(vector_store.count()) != bool(lexical_store.count()) or scope != lexical_store.metadata_scope(metadata_filter):
                raise FilterUnavailable("Filtered hybrid retrieval requires matching index scopes.")
        except FilterUnavailable:
            raise
        except Exception as exc:
            raise FilterUnavailable("Filtered hybrid retrieval requires both complete index scopes.") from exc
        if not _scope_nonempty(scope, metadata_filter):
            return []
    sparse_future = _submit_sparse(lexical_store, query, limit, **options) if parallel else None
    dense_failed = False
    try:
        dense = _dense_items(embeddings, vector_store, query, limit, **options)
    except Exception as exc:
        log.warning("dense retrieval unavailable (%s)", type(exc).__name__)
        dense = []
        dense_failed = True
    sparse_failed = False
    try:
        sparse = (
            sparse_future.result()
            if sparse_future is not None
            else search_chunks(lexical_store, query, top_k=limit, **options)
        )
    except Exception as exc:
        if dense_failed:
            if metadata_filter is not None:
                raise FilterUnavailable("Filtered hybrid retrieval requires both complete retrieval legs.") from exc
            raise StoreError("hybrid retrieval unavailable: both retrieval legs failed") from exc
        log.warning("lexical retrieval unavailable (%s)", type(exc).__name__)
        sparse = []
        sparse_failed = True
    retrieval_degraded = dense_failed or sparse_failed
    if metadata_filter is not None and retrieval_degraded:
        raise FilterUnavailable("Filtered hybrid retrieval requires both complete retrieval legs.")
    if retrieval_degraded and on_degraded is not None:
        on_degraded()

    # A single contributing leg already provides its ranking and native evidence score.
    # Deduplicate it too, without turning a native score into an RRF score.
    if dense and sparse:
        ranked = rrf([dense, sparse])
    else:
        seen: set[tuple[str, ...]] = set()
        ranked = []
        source_hits = dense or sparse
        locators = _merge_locators([source_hits])
        for item in source_hits:
            key = _rank_key(item)
            if key not in seen:
                seen.add(key)
                ranked.append(replace(item, locator=locators[key]))
    reranked = rerank_or_original(
        reranker, query, ranked, on_degraded=None if retrieval_degraded else on_degraded,
    )
    if metadata_filter is not None and not all(
        metadata_filter.matches({"doc_id": item.doc_id, "locator": item.locator}) for item in reranked
    ):
        raise FilterUnavailable("Filtered hybrid evidence could not be reconciled.")
    return select_diverse_evidence(
        reranked, top_k,
        enabled=diverse_evidence and not retrieval_degraded and (reranker is None or reranked is not ranked),
    )


def _scope_nonempty(scope: tuple, metadata_filter: MetadataFilter) -> bool:
    return bool(scope) if metadata_filter.requires_scan else any(count > 0 for _, count in scope)
