"""Optional query-variant validation and original-anchored rank fusion."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace

from ..provenance import normalize_locator
from ..types import RetrievedItem

QUERY_EXPANSION_PROFILE = "original-anchored-query-rrf-v1"
MAX_VARIANTS = 2
MAX_QUERY_CHARS = 512
MAX_EXPANDED_TOP_K = 50
_EXACT = re.compile(r"\b(?:error\s+code|sku|cite|identifier|section\s+number)\b", re.I)
_INTERNAL_PUNCTUATION = re.compile(r"(?<=\w)[.,!?;](?=\w)")
_FUNCTION_WORDS = frozenset("a an the about and or is are was were what which how why when where who of to in for on with by as do does did it this that these those".split())
_NEGATION = frozenset("not no never without exclude except cannot neither non".split())


def _safe_text(query: object) -> bool:
    return (
        isinstance(query, str) and 0 < len(query) <= MAX_QUERY_CHARS and bool(query.strip())
        and query.isprintable()
        and all(
            c.isalpha() or unicodedata.category(c).startswith("M") or c.isspace()
            or c in ".,!?;…。\uff01\uff1f、\uff0c؟"
            for c in query
        )
        and not _INTERNAL_PUNCTUATION.search(query)
        and not _EXACT.search(query)
    )


def _words(text: str) -> tuple[str, ...]:
    words: list[str] = []
    token: list[str] = []
    for char in unicodedata.normalize("NFC", text.casefold()):
        if char.isalnum() or unicodedata.category(char).startswith("M"):
            token.append(char)
        elif token:
            words.append("".join(token))
            token = []
    if token:
        words.append("".join(token))
    return tuple(words)


def _preserves_words(original: tuple[str, ...], variant: tuple[str, ...]) -> bool:
    # Additive expansion cannot delete or reverse observed words, including
    # negation and relation terms outside an English stopword list.
    remaining = iter(variant)
    return all(any(word == candidate for candidate in remaining) for word in original)


def query_expansion_eligible(question: str) -> bool:
    """Avoid literal identifiers, numeric scope, quoted text, paths and short probes."""
    return _safe_text(question) and len(set(_words(question)) - _FUNCTION_WORDS) >= 2


def validate_query_variants(
    question: str, variants: object, *, enabled: bool = False,
) -> tuple[str, ...]:
    """Bound related-looking variants; lexical overlap is not semantic equivalence."""
    if not enabled or not query_expansion_eligible(question):
        return (question,)
    if not isinstance(variants, list) or not 1 <= len(variants) <= MAX_VARIANTS:
        return (question,)
    original_words = _words(question)
    original_negation = set(original_words) & _NEGATION
    seen = {original_words}
    queries = [question]  # retain exact original bytes, do not normalize the original
    for candidate in variants:
        if not _safe_text(candidate):
            continue
        text = candidate.strip()
        words = _words(text)
        if words in seen or set(words) & _NEGATION != original_negation:
            continue
        if not _preserves_words(original_words, words):
            continue
        seen.add(words)
        queries.append(text)
    return tuple(queries)


@dataclass(frozen=True, slots=True)
class QueryExpansionResult:
    items: list[RetrievedItem]
    queries_used: tuple[str, ...]
    expanded: bool


def _identity(item: RetrievedItem) -> tuple[str, str, str, str, dict | None] | None:
    if (
        not isinstance(item.chunk_id, str) or not item.chunk_id
        or not isinstance(item.doc_id, str) or not item.doc_id
        or not isinstance(item.source, str) or not item.source
        or not isinstance(item.title, str) or not isinstance(item.text, str)
    ):
        return None
    return (item.doc_id, item.source, item.title, item.text, normalize_locator(item.locator))


def _check_identities(rows: list[RetrievedItem], observed: dict) -> None:
    for row in rows:
        identity = _identity(row)
        if identity is None:
            continue
        if row.chunk_id in observed and observed[row.chunk_id] != identity:
            raise ValueError("query variants returned conflicting indexed evidence")
        observed[row.chunk_id] = identity


def _rank_only_fusion(original: list[RetrievedItem], expanded: list[list[RetrievedItem]], top_k: int) -> list[RetrievedItem]:
    first: dict[str, RetrievedItem] = {}
    identities = {}
    scores: dict[str, float] = {}
    original_ids = {item.chunk_id for item in original}
    for ranklist in [original, *expanded]:
        seen: set[str] = set()
        for position, item in enumerate(ranklist, 1):
            identity = _identity(item)
            if identity is None:
                continue
            cid = item.chunk_id
            if cid in identities and identities[cid] != identity:
                raise ValueError("query variants returned conflicting indexed evidence")
            identities[cid] = identity
            first.setdefault(cid, item)
            if cid not in seen:
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + position)
                seen.add(cid)
    if not original or set(first) - original_ids:
        # The original best half (and its native scores/objects) is protected.
        output = list(original[:(top_k + 1) // 2])
        delivered = {item.chunk_id for item in output}
        for cid in sorted(first, key=scores.__getitem__, reverse=True):
            if cid in delivered:
                continue
            item = first[cid]
            # Variant-only native scores are not original-query similarity.
            # Preserve their numeric value but label origin explicitly.
            output.append(item if cid in original_ids else replace(item, origin="query-expansion"))
            delivered.add(cid)
            if len(output) >= top_k:
                break
        if delivered - original_ids:
            return output[:top_k]
    return original


def retrieve_query_variants(
    question: str,
    variants: object,
    search: Callable[[str, int, Callable[[], None]], list[RetrievedItem]],
    top_k: int,
    *,
    enabled: bool = False,
    on_degraded: Callable[[], None] | None = None,
) -> QueryExpansionResult:
    """One original probe and at most two explicit extra probes; no model invocation here.

    A failed/degraded original or supplemental read never triggers automatic
    retries. Any supplemental conflict/failure returns the original ranking.
    Native numeric scores are never used to compare distinct query rankings.
    """
    if top_k <= 0:
        return QueryExpansionResult([], (), False)
    plan = validate_query_variants(question, variants, enabled=enabled and 1 < top_k <= MAX_EXPANDED_TOP_K)
    degraded = False

    def mark() -> None:
        nonlocal degraded
        degraded = True

    original = search(question, top_k, mark)[:top_k]
    used = [question]
    supplemental: list[list[RetrievedItem]] = []
    result = original
    if original and not degraded and len(plan) > 1 and all(_identity(item) is not None for item in original):
        try:
            observed: dict = {}
            _check_identities(original, observed)
            for query in plan[1:]:
                used.append(query)
                rows = search(query, top_k, mark)[:top_k]
                if degraded:
                    break
                _check_identities(rows, observed)
                supplemental.append(rows)
            if not degraded:
                result = _rank_only_fusion(original, supplemental, top_k)
        except Exception:
            mark()
    if degraded:
        result = original
        if on_degraded is not None:
            on_degraded()
    return QueryExpansionResult(result, tuple(used), result is not original)
