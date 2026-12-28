"""Query decomposition planner: split compound questions, retrieve in parallel, fuse."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ..errors import ToolError
from ..provenance import normalize_locator
from ..providers.llm import LLMProvider
from ..providers.reranker import rerank_or_original
from ..retrieval.diversity import select_diverse_evidence
from ..retrieval.vector_rag import hybrid_search, rrf
from ..types import RetrievedItem
from ..utils import get_logger, truncate

log = get_logger("lightstack.planner")

DECOMPOSE_PROMPT = """Break the question below into independent search queries (1-4).
Each sub-query must be answerable by searching a document corpus on its own.
Keep the original wording of key terms. If the question is already simple,
return just one query equal to the question.
Reply with ONLY JSON: {{"sub_queries": ["...", "..."]}}

QUESTION: {question}"""


def decompose(llm: LLMProvider, question: str) -> list[str]:
    try:
        result = llm.chat(
            [{"role": "user", "content": DECOMPOSE_PROMPT.format(question=question)}],
            temperature=0.0,
            max_tokens=300,
        )
        if result.finish_reason != "stop" or result.tool_calls:
            return [question]
        raw = (result.content or "").strip()
        if raw.startswith("```json\n") and raw.endswith("\n```"):
            raw = raw[len("```json\n") : -len("\n```")]
        data = json.loads(raw)
        if not isinstance(data, dict):
            return [question]
        candidates = data.get("sub_queries")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 4:
            return [question]
        if any(not isinstance(q, str) or not q.strip() or len(q) > 512 for q in candidates):
            return [question]
        return list(dict.fromkeys(q.strip() for q in candidates))
    except Exception:
        log.debug("decomposition unavailable; using original question")
        return [question]


def decomposed_search(
    llm: LLMProvider,
    embeddings,
    vector_store,
    lexical_store,
    question: str,
    top_k: int = 8,
    reranker=None,
    workers: int = 3,
    *,
    parallel_hybrid: bool = False,
    on_degraded: Callable[[], None] | None = None,
    diverse_evidence: bool = False,
    batch_probe_embeddings: bool = False,
) -> tuple[list[str], list[RetrievedItem]]:
    """Returns (sub_queries_used, fused_items), with one bounded layer of concurrency."""
    sub_queries = decompose(llm, question)
    parallel_legs = parallel_hybrid and len(sub_queries) == 1
    probe_embeddings = embeddings
    if batch_probe_embeddings and len(sub_queries) > 1 and top_k > 0 and workers > 0:
        from ..retrieval.probe_batch import prepare_probe_embeddings

        # Keep existing retrieval behavior if metadata is unavailable or corrupt.
        # Passing a known index dimension prevents a mismatched batch from being
        # handed to any worker; the original dimension gate remains authoritative.
        try:
            get_meta = getattr(vector_store, "get_meta", None)
            expected_dim = get_meta().get("dim") if callable(get_meta) else None
        except Exception as exc:
            log.debug("probe batch skipped: index dimension unavailable (%s)", type(exc).__name__)
        else:
            probe_embeddings = prepare_probe_embeddings(
                embeddings, sub_queries, enabled=True, expected_dim=expected_dim,
            )

    def run_one(sub: str) -> tuple[str, list[RetrievedItem] | None, bool]:
        degraded = False

        def mark_probe_degraded() -> None:
            nonlocal degraded
            degraded = True

        try:
            items = hybrid_search(
                probe_embeddings, vector_store, lexical_store, sub, top_k=top_k * 2,
                parallel=parallel_legs, on_degraded=mark_probe_degraded,
            )
            return sub, items, degraded
        except Exception:
            log.warning("one decomposed retrieval probe failed")
            return sub, None, True

    if len(sub_queries) == 1:
        results = [run_one(sub_queries[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(sub_queries))) as pool:
            results = list(pool.map(run_one, sub_queries))
    successful = [(sub, items) for sub, items, _ in results if items is not None]
    if not successful:
        raise ToolError("all decomposed retrieval probes failed")
    degraded = any(probe_degraded for _, _, probe_degraded in results)

    def mark_rerank_degraded() -> None:
        nonlocal degraded
        degraded = True

    ranklists = [items for _, items in successful]
    merged = ranklists[0] if len(ranklists) == 1 else rrf(ranklists)
    ranked = rerank_or_original(reranker, question, merged, on_degraded=mark_rerank_degraded)
    if degraded and on_degraded is not None:
        on_degraded()
    return [sub for sub, _ in successful], select_diverse_evidence(
        ranked, top_k, enabled=diverse_evidence and not degraded,
    )


def format_decomposed(sub_queries: list[str], items: list[RetrievedItem], register) -> str:
    """register: callable RetrievedItem -> ref_id."""
    rows = []
    remaining = 7500
    for it in items:
        row = {
            "score": round(it.score, 4), "source": truncate(it.source, 512),
            "title": truncate(it.title, 200), "text": truncate(it.text, 700), "origin": it.origin,
        }
        locator = normalize_locator(it.locator)
        if locator is not None:
            row["locator"] = locator
        size = len(json.dumps(row, ensure_ascii=False)) + 32
        if size > remaining:
            break
        remaining -= size
        rows.append({"ref": register(it), **row})
    return json.dumps({
        "sub_queries": [truncate(query, 512) for query in sub_queries], "results": rows,
    }, ensure_ascii=False)
