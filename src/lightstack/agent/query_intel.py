"""Query understanding + adaptive strategy routing (spec §7).

An optional exact rule can avoid the classifier call for standalone greetings
and identifiers. Other queries use the same structured LLM classification with
a deterministic fallback.
"""

from __future__ import annotations

import json
import re

from ..config import AgentConfig
from ..providers.llm import LLMProvider
from ..retrieval.query_expansion import query_expansion_eligible, validate_query_variants
from ..utils import get_logger

log = get_logger("lightstack.intel")

VALID_ROUTES = {"vector", "lexical", "hybrid", "graph", "global", "sql", "agentic"}
_CLASSIFICATION_ENUMS = {
    "intent": {"factual", "compare", "aggregate", "research", "conversational", "meta"},
    "complexity": {"simple", "multi_hop", "broad"},
    "ambiguity": {"none", "low", "high"},
    "suggested_mode": VALID_ROUTES,
}

CLASSIFY_PROMPT = """Classify this question for a retrieval system. Reply with ONLY JSON:

{{"intent": "factual|compare|aggregate|research|conversational|meta",
  "complexity": "simple|multi_hop|broad",
  "ambiguity": "none|low|high",
  "needs_clarification": true|false,
  "clarifying_question": null | "...",
  "suggested_mode": "vector|lexical|hybrid|graph|global|sql|agentic",
  "top_k": 5..14}}

Rules:
- compare/multi-part/dependent questions -> complexity multi_hop, mode agentic
- corpus-wide themes -> mode global; relationships between entities -> mode graph
- numbers/counts/statuses when databases are registered -> mode sql
- exact identifiers/error codes -> mode lexical; ordinary meaning questions -> hybrid
- high ambiguity about WHICH entity/document/time -> needs_clarification true
- top_k: 5 simple, 8 multi_hop, 12 broad

QUESTION: {question}
REGISTERED_DATABASES: {databases}"""

EXPANSION_SUFFIX = (
    "\nFor an unambiguous ordinary hybrid/vector question only, optionally include a "
    "search_variants JSON array with zero to two additive search queries. Every variant must "
    "retain every original word in its original order, including negation and relation terms, "
    "and may add only narrow related search terms. Do not guess facts, substitute entities, "
    "or propose variants for exact identifiers, quoted text or numeric scope. Variants are "
    "exploratory search probes, not answers or semantic-equivalence claims."
)

_AGGREGATE_RE = re.compile(r"\b(how many|total|sum|average|count|revenue|profit|number of)\b", re.I)
_COMPARE_RE = re.compile(r"\b(compare|versus|\bvs\b|difference between|which changed)\b", re.I)
_EXACT_RE = re.compile(r"(error code|[A-Z]{2,}-\d+|\bsku\b|section \d+|\bcite\b)", re.I)
_FAST_GREETING = re.compile(
    r"(?:hi|hello|hey|good morning|good evening|thanks|thank you)[.!]?", re.IGNORECASE,
)
_IDENTIFIER = r"[A-Z]{2,12}-[0-9]{1,12}"
_ID_PREFIX = r"(?:(?i:error(?: code)?|code|sku) )?"
_FAST_IDENTIFIER = re.compile(
    rf"(?:(?:(?i:find|lookup|look up|explain|what is) )?"
    rf"{_ID_PREFIX}(?P<direct>{_IDENTIFIER})"
    rf"|(?i:what does) {_ID_PREFIX}(?P<meaning>{_IDENTIFIER}) (?i:mean))[?.!]?",
)


def fast_classify(question: str, cfg: AgentConfig | None = None) -> dict | None:
    """Opt-in, no-probe routing only for a deliberately tiny exact grammar.

    Callers with session-history rewrites must use the original question and
    skip this optimization when disambiguation is still needed. Factual
    matches always route to corpus retrieval, never a closed-book answer.
    """
    if cfg is None or not cfg.fast_routing or not cfg.query_intelligence:
        return None
    if not isinstance(question, str) or len(question) > 128:
        return None
    q = question.strip()
    k = max(1, min(50, cfg.top_k))
    if _FAST_GREETING.fullmatch(q):
        out = _pkg("conversational", "simple", "hybrid", k)
    elif match := _FAST_IDENTIFIER.fullmatch(q):
        out = _pkg("factual", "simple", "lexical", k)
        out["exact_identifier"] = match.group("direct") or match.group("meaning")
    else:
        return None
    return {**out, "routing_source": "fast_rule"}


def matches_exact_identifier(identifier: str, text: str) -> bool:
    """Reject partial identifiers in lexical candidates (e.g. ERR-42 vs ERR-420)."""
    if not identifier:
        return False
    pattern = rf"(?<![\w-])(?ai:{re.escape(identifier)})(?![\w-])"
    return re.search(pattern, text) is not None


def _heuristic(question: str, has_databases: bool) -> dict:
    q = question.strip()
    words = len(q.split())
    if _COMPARE_RE.search(q):
        return _pkg("compare", "multi_hop", "agentic", 8)
    if _AGGREGATE_RE.search(q) and has_databases:
        return _pkg("aggregate", "simple", "sql", 5)
    if _EXACT_RE.search(q):
        return _pkg("factual", "simple", "lexical", 5)
    if words <= 6:
        return _pkg("factual", "simple", "hybrid", 5)
    if words >= 22 or (q.count("?") >= 2 and words >= 14):
        return _pkg("research", "broad", "agentic", 12)
    return _pkg("factual", "simple", "hybrid", 8)


def _pkg(intent: str, complexity: str, mode: str, top_k: int, ambiguity: str = "none") -> dict:
    return {
        "intent": intent,
        "complexity": complexity,
        "ambiguity": ambiguity,
        "needs_clarification": False,
        "clarifying_question": None,
        "suggested_mode": mode,
        "top_k": top_k,
    }


def _parse_json(raw: str) -> dict | None:
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def classify(
    llm: LLMProvider | None,
    question: str,
    databases: list[str] | None = None,
    cfg: AgentConfig | None = None,
    *,
    allow_fast: bool = True,
    allow_expansion: bool = True,
) -> dict:
    """Structured query understanding; optional exact-rule classifier."""
    if allow_fast:
        fast = fast_classify(question, cfg)
        if fast is not None:
            return fast
    out = _heuristic(question, bool(databases))
    if llm is None:
        return out
    dbs = ", ".join(name[:128] for name in (databases or [])[:32]) or "(none)"
    expansion_requested = (
        allow_expansion and cfg is not None and cfg.query_intelligence and cfg.query_expansion
        and query_expansion_eligible(question)
    )
    try:
        prompt = CLASSIFY_PROMPT.format(question=question[:2000], databases=dbs)
        if expansion_requested:
            prompt += EXPANSION_SUFFIX
        result = llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=300,
        )
        data = _parse_json(result.content or "") if result.finish_reason == "stop" and not result.tool_calls else None
        if not data:
            return out
        for key, choices in _CLASSIFICATION_ENUMS.items():
            value = data.get(key)
            if isinstance(value, str) and value in choices and (value != "sql" or databases):
                out[key] = value
        top_k = data.get("top_k")
        if type(top_k) is int:
            out["top_k"] = max(3, min(20, top_k))
        clarification = data.get("clarifying_question")
        if data.get("needs_clarification") is True and isinstance(clarification, str):
            clarification = " ".join(clarification.split())
            if 1 <= len(clarification) <= 300 and clarification.isprintable():
                out["needs_clarification"] = True
                out["clarifying_question"] = clarification
        if (
            expansion_requested and out["suggested_mode"] in {"hybrid", "vector"}
            and not out["needs_clarification"] and out["ambiguity"] == "none"
            and out["intent"] in {"factual", "research"} and out["complexity"] == "simple"
        ):
            plan = validate_query_variants(question, data.get("search_variants"), enabled=True)
            if len(plan) > 1:
                out["search_variants"] = list(plan[1:])
    except Exception:
        log.debug("classification unavailable; using heuristic")
    return out


def resolve_route(classification: dict, requested_mode: str | None, default_top_k: int) -> tuple[str, int]:
    """Returns (effective_mode, top_k). Explicit user mode always wins over suggestion."""
    if requested_mode and requested_mode != "auto":
        return requested_mode, default_top_k
    mode = classification.get("suggested_mode", "hybrid")
    if mode not in VALID_ROUTES:
        mode = "hybrid"
    return mode, int(classification.get("top_k") or default_top_k)
