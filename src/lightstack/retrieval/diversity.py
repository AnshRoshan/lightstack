"""Conservative optional post-ranking evidence selection.

The ranked candidate list remains the authoritative relevance order. We only
defer demonstrably redundant observations of the same document and location,
never invent a place or collapse an entire document to one hit. No model,
distance calculations, score thresholds, provider or mutable citation state.
"""
from __future__ import annotations

from collections import defaultdict
from unicodedata import category

from ..provenance import normalize_locator
from ..types import RetrievedItem

MAX_CANDIDATES = 512
DEFAULT_CANDIDATE_LIMIT = 128
DIVERSITY_PROFILE = "literal-contained-location-v1"
MAX_TEXT_CHARS = 16_384
_MIN_CONTAINED_CHARS = 32

_SpanKey = tuple[object, ...]


def diversity_candidate_window(top_k: int, *, enabled: bool) -> int:
    """One cheap leg may overfetch 3 * k, without expanding above the scan cap."""
    if not enabled or top_k <= 0 or top_k > DEFAULT_CANDIDATE_LIMIT:
        return top_k
    return min(top_k * 3, DEFAULT_CANDIDATE_LIMIT)


def _span_key(item: RetrievedItem) -> _SpanKey | None:
    if (
        not isinstance(item.doc_id, str) or not item.doc_id
        or not isinstance(item.source, str) or not item.source
        or not isinstance(item.text, str) or not item.text
    ):
        return None
    if len(item.text) > MAX_TEXT_CHARS:
        # Do not examine or compare unbounded source text in this optimization.
        return None
    loc = normalize_locator(item.locator)
    if loc is not None:
        # Preserve distinct (even overlapping) cell ranges, pages, and section
        # identities. A wider range is not a replacement for a precise citation.
        return ("observed", item.doc_id, item.source, tuple(sorted(loc.items())))
    if isinstance(item.chunk_id, str) and item.chunk_id:
        # Legacy rows without a locator can only be compared by exact chunk
        # identity and identical text. Do not infer a position from their body.
        return ("chunk-only", item.doc_id, item.source, item.chunk_id)
    return None


def _word_char(char: str) -> bool:
    return char.isalnum() or char in "_-\u200c\u200d" or category(char).startswith("M")


def _literal_contained(candidate: str, accepted: str) -> bool:
    """Exact equality or one complete, sufficiently long contained passage."""
    if candidate == accepted:
        return True
    if len(candidate) < _MIN_CONTAINED_CHARS or len(candidate) >= len(accepted):
        return False
    start = accepted.find(candidate)
    while start >= 0:
        end = start + len(candidate)
        left_ok = (
            start == 0 or not _word_char(candidate[0]) or not _word_char(accepted[start-1])
        )
        right_ok = (
            end == len(accepted) or not _word_char(candidate[-1]) or not _word_char(accepted[end])
        )
        if left_ok and right_ok:
            return True
        start = accepted.find(candidate, start+1)
    return False


def select_diverse_evidence(
    ranked: list[RetrievedItem],
    top_k: int,
    *,
    enabled: bool = False,
    max_per_span: int = 1,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    fill_shortfall: bool = True,
) -> list[RetrievedItem]:
    """Keep rank order while deferring redundant known spans.

    A later candidate only counts toward the cap when its literal text provides
    no new evidence relative to an already selected observation with the same
    validated location. New/longer text within the same document is retained.
    Unknown or conflicting positions are never populated or restored.

    The cap is soft by default: insufficient distinct candidates are filled
    with previously deferred observations in original rank order. Strict
    callers may disable that fallback. If top_k exceeds the bounded candidate
    prefix, return the baseline selection rather than silently inspecting more
    hits or truncating below requested capacity. Disabled means exact baseline.
    """
    if top_k <= 0:
        return []
    if not enabled:
        return ranked[:top_k]
    if type(max_per_span) is not int or max_per_span < 1:
        raise ValueError("max_per_span must be a positive integer")
    if type(candidate_limit) is not int or not 1 <= candidate_limit <= MAX_CANDIDATES:
        raise ValueError("candidate_limit must be within the supported range")
    if top_k > candidate_limit:
        return ranked[:top_k]

    prefix = ranked[:candidate_limit]
    observations: dict[_SpanKey, list[str]] = defaultdict(list)
    selected: list[int] = []
    deferred: list[int] = []
    for index, item in enumerate(prefix):
        key = _span_key(item)
        if key is not None:
            previous = observations[key]
            if key[0] == "chunk-only":
                duplicates = sum(item.text == text for text in previous)
            else:
                duplicates = sum(_literal_contained(item.text, text) for text in previous)
            if duplicates >= max_per_span:
                deferred.append(index)
                continue
            previous.append(item.text)
        selected.append(index)
        if len(selected) == top_k:
            break
    if fill_shortfall and len(selected) < top_k:
        selected.extend(deferred[:top_k-len(selected)])
    return [prefix[index] for index in sorted(selected)]
