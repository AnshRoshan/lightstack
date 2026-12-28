"""Agent tool definitions (OpenAI function-calling schema) + execution."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from ..errors import ToolError
from ..prompt_budget import PromptBudget
from ..provenance import normalize_locator
from ..types import Citation, RetrievedItem
from ..utils import truncate

log = logging.getLogger("lightstack.tools")

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_pages",
            "description": "Vectorless BM25 keyword search over whole indexed documents/pages. Best for broad lookups, exact terms, IDs, names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_chunks",
            "description": "BM25 keyword search over text chunks with reranking. Good for precise phrase/keyword matching inside passages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": "Dense embedding search over chunks. Best for meaning-based queries where exact words may not appear.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hybrid_search",
            "description": "Fused dense+keyword search (RRF) with reranking. Strong default for most questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "decomposed_search",
            "description": "For compound or multi-part questions: splits the question into sub-queries, runs hybrid retrieval for each in parallel, and fuses the results. Use when a question compares things, has multiple parts, or needs several facts combined.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "top_k": {"type": "integer", "default": 8},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_contradicting_evidence",
            "description": "Search the corpus for evidence that contradicts or disagrees with a given claim. Returns candidate passages; judge conflicts yourself and present both sides when they genuinely conflict.",
            "parameters": {
                "type": "object",
                "properties": {"claim": {"type": "string"}},
                "required": ["claim"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Search past conversations with this user: earlier questions you already answered, with their answers. Use when the question might have been asked before or builds on an earlier answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "graph_search",
            "description": "Knowledge-graph neighborhood: entities and relations related to a topic/name, plus their source chunks. Use for multi-hop 'who/what connects to what' questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_hint": {"type": "string", "description": "topic, name or entity to anchor on"},
                    "top_k": {"type": "integer", "default": 8},
                },
                "required": ["entity_hint"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "community_overview",
            "description": "Global GraphRAG: thematic community summaries of the whole corpus. Use for broad 'what are the main themes' questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_database",
            "description": "Read the table and column names of a single registered database. No rows or values.",
            "parameters": {
                "type": "object",
                "properties": {"database": {"type": "string", "description": "registered database name"}},
                "required": ["database"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "Run a read-only SELECT against a registered external database. Use for numbers, aggregates, records. Schemas available via description.",
            "parameters": {
                "type": "object",
                "properties": {
                    "database": {"type": "string", "description": "registered database name"},
                    "sql": {"type": "string", "description": "SELECT statement"},
                },
                "required": ["database", "sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch and extract readable text from a public web page URL. Use only if the user asks for live web content.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
]


_MAX_TOP_K = 50
_STRING_LIMITS = {"database": 128, "sql": 8000, "url": 2048}
_TOOL_PARAMETERS = {
    tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOL_SCHEMAS
}


def validate_tool_args(name: str, args: object, top_k: int) -> dict[str, Any] | None:
    """Validate arguments at the execution boundary, not just in model schemas."""
    schema = _TOOL_PARAMETERS.get(name)
    if schema is None or not isinstance(args, dict):
        return None
    properties = schema["properties"]
    if not set(schema["required"]).issubset(args) or not args.keys() <= properties.keys():
        return None
    cap = max(1, min(top_k, _MAX_TOP_K))
    out: dict[str, Any] = {}
    for key, value in args.items():
        if properties[key]["type"] == "integer":
            if type(value) is not int or not 1 <= value <= _MAX_TOP_K:
                return None
            out[key] = min(value, cap)
        else:
            if not isinstance(value, str) or not value.strip() or len(value) > _STRING_LIMITS.get(key, 2048):
                return None
            out[key] = value.strip()
    if "top_k" in properties and "top_k" not in out:
        out["top_k"] = min(properties["top_k"].get("default", cap), cap)
    return out


def _evidence_key(item: RetrievedItem, locator: dict[str, Any] | None) -> str:
    """Deduplicate observations without conflating different source locations."""
    fields = (
        ["chunk", item.chunk_id, item.source, locator]
        if item.chunk_id else ["observation", item.origin, item.source, item.title, item.text, locator]
    )
    identity = json.dumps(fields, ensure_ascii=False, sort_keys=True)
    return sha256(identity.encode("utf-8", errors="replace")).hexdigest()


@dataclass
class ToolContext:
    embeddings: Any = None
    vector_store: Any = None
    lexical_store: Any = None
    graph_store: Any = None
    llm: Any = None
    sql_catalog: Any = None
    recall_store: Any = None
    recall_session: str | None = None
    reranker: Any = None
    grader: Any = None
    top_k: int = 8
    max_hops: int = 2
    max_steps: int = 8
    strip_refinement: bool = True
    parallel_hybrid: bool = field(default=False, kw_only=True)
    diverse_evidence: bool = field(default=False, kw_only=True)
    batch_probe_embeddings: bool = field(default=False, kw_only=True)
    requirement_ledger: bool = field(default=False, kw_only=True)
    prompt_budget: PromptBudget | None = field(default=None, kw_only=True)
    offline: bool = field(default=False, kw_only=True)
    citations: dict[str, Citation] = field(default_factory=dict)
    last_verdict: str | None = None
    retrieval_degraded: bool = False
    _counter: int = 0

    def reset_evidence(self) -> None:
        self.citations.clear()
        self.last_verdict = None
        self.retrieval_degraded = False
        self._counter = 0

    def mark_degraded(self) -> None:
        self.retrieval_degraded = True

    def register(self, item: RetrievedItem) -> str:
        locator = normalize_locator(item.locator)
        key = _evidence_key(item, locator)
        if self.requirement_ledger:
            from .requirement_ledger import evidence_identity

            identity = evidence_identity(item)
            if identity is not None:
                # A previously registered ref cannot represent a different
                # body, document or other observed location in this turn.
                key = "exact:" + identity
        existing = self.citations.get(key)
        if existing:
            return existing.ref_id
        self._counter += 1
        ref = f"S{self._counter}"
        self.citations[key] = Citation(
            ref_id=ref,
            source=item.source,
            title=item.title,
            snippet=truncate(item.text, 1000 if item.origin == "sql" else 300),
            locator=locator,
        )
        return ref


def _format_hits(ctx: ToolContext, items: list[RetrievedItem], limit: int) -> str:
    if not items:
        return "[]"
    out = []
    remaining = 8500
    for it in items[:limit]:
        row = {
            "score": round(it.score, 4), "source": truncate(it.source, 512),
            "title": truncate(it.title, 200), "origin": it.origin,
            "text": truncate(it.text, 700),
        }
        locator = normalize_locator(it.locator)
        if locator is not None:
            row["locator"] = locator
        size = len(json.dumps(row, ensure_ascii=False)) + 32
        if size > remaining:
            break
        remaining -= size
        out.append({"ref": ctx.register(it), **row})
    return json.dumps(out, ensure_ascii=False)


def make_executor(
    ctx: ToolContext, *, fetch_targets: Collection[str] = (),
) -> Callable[[str, dict], str]:
    from ..agent.planner import decomposed_search, format_decomposed
    from ..graphrag.search import global_search, local_search
    from ..retrieval.lexical_rag import search_chunks, search_pages
    from ..retrieval.vector_rag import hybrid_search, semantic_search

    authorized_fetch_targets = frozenset(fetch_targets)

    def execute(name: str, args: dict[str, Any]) -> str:
        checked = validate_tool_args(name, args, ctx.top_k)
        if checked is None:
            return '{"error":"unknown tool or invalid arguments"}'
        args = checked
        try:
            if name == "search_pages":
                items = search_pages(
                    ctx.lexical_store, args["query"], args["top_k"], diverse_evidence=ctx.diverse_evidence,
                )
                return _format_hits(ctx, items, limit=args["top_k"])

            if name == "search_chunks":
                items = search_chunks(
                    ctx.lexical_store, args["query"], args["top_k"],
                    reranker=ctx.reranker, on_degraded=ctx.mark_degraded,
                    diverse_evidence=ctx.diverse_evidence,
                )
                return _format_hits(ctx, items, limit=len(items))

            if name == "semantic_search":
                items = semantic_search(
                    ctx.embeddings, ctx.vector_store, args["query"], args["top_k"],
                    reranker=ctx.reranker, on_degraded=ctx.mark_degraded,
                    diverse_evidence=ctx.diverse_evidence,
                )
                return _format_hits(ctx, items, limit=len(items))

            if name == "hybrid_search":
                items = hybrid_search(
                    ctx.embeddings, ctx.vector_store, ctx.lexical_store, args["query"], args["top_k"],
                    reranker=ctx.reranker, parallel=ctx.parallel_hybrid, on_degraded=ctx.mark_degraded,
                    diverse_evidence=ctx.diverse_evidence,
                )
                return _format_hits(ctx, items, limit=len(items))

            if name == "decomposed_search":
                requirement_capture = None

                def capture_requirements(plan, observations):
                    nonlocal requirement_capture
                    requirement_capture = (plan, observations)

                ledger_options = (
                    {"on_probe_observations": capture_requirements} if ctx.requirement_ledger else {}
                )
                subs, items = decomposed_search(
                    ctx.llm,
                    ctx.embeddings,
                    ctx.vector_store,
                    ctx.lexical_store,
                    args["question"],
                    top_k=args["top_k"],
                    reranker=ctx.reranker,
                    parallel_hybrid=ctx.parallel_hybrid,
                    on_degraded=ctx.mark_degraded,
                    diverse_evidence=ctx.diverse_evidence,
                    batch_probe_embeddings=ctx.batch_probe_embeddings,
                    **ledger_options,
                )
                if requirement_capture is not None:
                    return format_decomposed(subs, items, ctx.register, requirements=requirement_capture)
                return format_decomposed(subs, items, ctx.register)

            if name == "graph_search":
                context, items = local_search(
                    ctx.graph_store, ctx.vector_store, args["entity_hint"], args["top_k"], ctx.max_hops
                )
                hits = _format_hits(ctx, items, limit=len(items))
                return f"{truncate(context, 2600)}\n\nSOURCE CHUNKS:\n{hits}" if items else truncate(context, 2600)

            if name == "community_overview":
                context, items = global_search(ctx.graph_store, ctx.llm, args["topic"], args["top_k"])
                hits = _format_hits(ctx, items, limit=len(items))
                return f"{truncate(context, 2600)}\n\nCOMMUNITY EVIDENCE:\n{hits}"

            if name == "find_contradicting_evidence":
                claim = str(args.get("claim", "")).strip()
                if not claim:
                    return json.dumps({"error": "claim required"})
                candidates: list[RetrievedItem] = []
                seen_ids: set[str] = set()
                for probe in (f"evidence against {claim}", f"{claim} is incorrect", claim):
                    try:
                        found = semantic_search(ctx.embeddings, ctx.vector_store, probe, top_k=6)
                    except Exception:
                        found = []
                    for it in found:
                        key = _evidence_key(it, normalize_locator(it.locator))
                        if key not in seen_ids:
                            seen_ids.add(key)
                            candidates.append(it)
                return _format_hits(ctx, candidates, limit=10)

            if name == "recall_memory":
                if ctx.recall_store is None or not ctx.recall_session:
                    return '{"error":"no current session authorized for recall"}'
                hits = ctx.recall_store.search(args["query"], args["top_k"], session=ctx.recall_session)
                scoped = [
                    {"question": row["question"], "answer": row["answer"], "similarity": row["similarity"]}
                    for row in hits if row.get("session") == ctx.recall_session
                ]
                return json.dumps(scoped, ensure_ascii=False)

            if name == "describe_database":
                if ctx.sql_catalog is None:
                    raise ToolError("no databases registered")
                database = args["database"]
                result = ctx.sql_catalog.schema_digest(database)
                item = RetrievedItem(
                    source=f"database:{database}/schema", title=f"Database schema: {database}",
                    text=truncate(result, 4000), origin="sql",
                )
                return json.dumps({
                    "ref": ctx.register(item), "source": item.source, "title": item.title, "text": item.text,
                }, ensure_ascii=False)

            if name == "sql_query":
                if ctx.sql_catalog is None:
                    raise ToolError("no databases registered")
                result = ctx.sql_catalog.query(args["database"], args["sql"])
                identity = json.dumps([args["database"], args["sql"], result], ensure_ascii=False)
                item = RetrievedItem(
                    chunk_id="sql:" + sha256(identity.encode("utf-8", errors="replace")).hexdigest(),
                    source=f"database:{args['database']}", title=f"Database result: {args['database']}",
                    text=truncate(result, 4000), origin="sql",
                )
                return json.dumps({
                    "ref": ctx.register(item), "source": item.source, "title": item.title, "text": item.text,
                }, ensure_ascii=False)

            if name == "fetch_url":
                if ctx.offline:
                    return '{"error":"live URL retrieval is disabled by the offline runtime policy"}'
                if args["url"] not in authorized_fetch_targets:
                    return '{"error":"live URL was not authorized for this request"}'
                from ..ingestion.crawler import crawl

                docs = crawl(args["url"], depth=0, max_pages=1)
                if not docs:
                    return '{"error":"fetch failed or returned no evidence"}'
                doc = docs[0]
                item = RetrievedItem(chunk_id="", doc_id=doc.id, source=doc.source, title=doc.title, text=doc.text, origin="web")
                ref = ctx.register(item)
                return json.dumps({"ref": ref, "source": doc.source, "title": doc.title, "text": truncate(doc.text, 4000)}, ensure_ascii=False)

            raise ToolError(f"unknown tool {name}")
        except ToolError:
            return '{"error":"tool could not retrieve evidence"}'
        except Exception:
            log.warning("tool %s could not retrieve evidence", name)
            return '{"error":"tool could not retrieve evidence"}'

    return execute


def tools_for_mode(mode: str) -> list[dict]:
    by_name = {t["function"]["name"]: t for t in TOOL_SCHEMAS}
    mode = (mode or "auto").lower()
    if mode == "lexical":
        names = ["search_pages", "search_chunks"]
    elif mode == "vector":
        names = ["semantic_search", "hybrid_search"]
    elif mode == "hybrid":
        names = ["hybrid_search", "decomposed_search", "search_chunks", "semantic_search"]
    elif mode == "graph":
        names = ["graph_search", "community_overview", "semantic_search"]
    elif mode == "sql":
        names = ["describe_database", "sql_query", "search_chunks"]
    else:
        names = [t["function"]["name"] for t in TOOL_SCHEMAS]
    return [deepcopy(by_name[n]) for n in names]


RETRIEVAL_TOOLS = {"search_pages", "search_chunks", "semantic_search", "hybrid_search", "decomposed_search"}
