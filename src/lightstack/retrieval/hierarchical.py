"""Optional bounded context from exact indexed parents and adjacent chunks."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from ..provenance import normalize_locator
from ..types import RetrievedItem

HIERARCHY_PROFILE = "indexed-neighbors-and-parent-v1"
MAX_ANCHORS = 4
MAX_ADDITIONS = 4
MAX_EXTRA_BYTES = 4096

_Rows = Sequence[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class ExpandedContext:
    """A separately cited, unranked indexed record tied to a delivered anchor."""

    anchor_id: str
    relation: str
    item: RetrievedItem


def _same_identity(row: dict, item: RetrievedItem) -> bool:
    return (
        row.get("id") == item.chunk_id
        and row.get("doc_id") == item.doc_id
        and row.get("source") == item.source
        and row.get("title") == item.title
        and row.get("text") == item.text
        and normalize_locator(row.get("locator")) == normalize_locator(item.locator)
    )


def _ordinal(row: dict) -> int | None:
    value = row.get("ordinal")
    return value if type(value) is int and 0 <= value < 2_147_483_647 else None


def _neighbor_location(anchor: dict, candidate: dict, direction: int) -> bool:
    if candidate == anchor:
        return True
    # Only actual observed, consecutive physical pages/slides may cross a
    # locator boundary. Logical section names and table ranges are not enough
    # to infer an ancestor or adjacency.
    kind = anchor["kind"]
    return (
        kind in ("page", "slide") and candidate["kind"] == kind
        and candidate[kind] == anchor[kind] + direction
    )


def _candidate(row: dict, anchor: RetrievedItem) -> RetrievedItem | None:
    location = normalize_locator(row.get("locator"))
    if (
        location is None or row.get("doc_id") != anchor.doc_id
        or row.get("source") != anchor.source or row.get("title") != anchor.title
        or not isinstance(row.get("id"), str) or not row["id"]
        or not isinstance(row.get("text"), str) or not row["text"].strip()
    ):
        return None
    return RetrievedItem(
        chunk_id=row["id"], doc_id=row["doc_id"], source=row["source"],
        title=row["title"], text=row["text"], locator=location,
        origin="context",  # supplementary, not a similarity or fusion score
    )


def _serialized_size(context: ExpandedContext) -> int:
    return len(json.dumps(asdict(context), ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="replace"))


def expand_indexed_context(
    ranked: Sequence[RetrievedItem],
    lookup_anchors: Callable[[list[str]], _Rows],
    lookup_neighbors: Callable[[str, str, list[int]], _Rows],
    lookup_parents: Callable[[str, str, dict], _Rows] | None = None,
    *,
    enabled: bool = False,
    max_extra_bytes: int = MAX_EXTRA_BYTES,
    on_degraded: Callable[[], None] | None = None,
) -> list[ExpandedContext]:
    """Return separate whole supplements; never modify or re-rank the anchors.

    Call only with ranked anchors already selected for delivery, under a
    consistent index read scope. The caller must also fit the returned records
    into the *remaining main prompt budget*; this byte cap is an additional
    bound, not a model-token budget. Lookup contracts return exact stored rows
    (including validated locator), never snippets synthesized from raw files.
    """
    if not enabled or not ranked:
        return []
    if type(max_extra_bytes) is not int or not 1 <= max_extra_bytes <= MAX_EXTRA_BYTES:
        raise ValueError("hierarchical context byte budget is outside the supported range")
    eligible = [
        item for item in ranked
        if all(isinstance(value, str) and value for value in (item.chunk_id, item.doc_id, item.source, item.text))
        and isinstance(item.title, str)
        and normalize_locator(item.locator) is not None
    ][:MAX_ANCHORS]
    if not eligible:
        return []
    degraded = False
    selected: list[ExpandedContext] = []
    seen = {item.chunk_id for item in ranked}
    remaining = max_extra_bytes

    def read(lookup, *args, maximum: int) -> list[dict]:
        nonlocal degraded
        try:
            result = lookup(*args)
            if (
                not isinstance(result, (list, tuple)) or len(result) > maximum
                or any(not isinstance(row, dict) for row in result)
            ):
                raise ValueError("invalid indexed context lookup")
            return list(result)
        except Exception:
            degraded = True
            return []

    def append(anchor: RetrievedItem, candidate: RetrievedItem, relation: str) -> None:
        nonlocal remaining
        if candidate.chunk_id in seen or len(selected) >= MAX_ADDITIONS:
            return
        if any(len(value) > remaining for value in (
            candidate.chunk_id, candidate.doc_id, candidate.source, candidate.title, candidate.text,
        )):
            return
        context = ExpandedContext(anchor.chunk_id, relation, candidate)
        size = _serialized_size(context)
        if size > remaining:
            return
        remaining -= size
        seen.add(candidate.chunk_id)
        selected.append(context)

    fetched = read(lookup_anchors, [item.chunk_id for item in eligible], maximum=MAX_ANCHORS)
    for anchor in eligible:
        if len(selected) >= MAX_ADDITIONS or remaining <= 0:
            break
        matches = [row for row in fetched if row.get("id") == anchor.chunk_id]
        if len(matches) != 1 or not _same_identity(matches[0], anchor):
            degraded = True
            continue
        ordinal = _ordinal(matches[0])
        location = normalize_locator(anchor.locator)
        if ordinal is None or location is None:
            degraded = True
            continue
        adjacent = [n for n in (ordinal - 1, ordinal + 1) if 0 <= n < 2_147_483_647]
        rows = read(lookup_neighbors, anchor.doc_id, anchor.source, adjacent, maximum=len(adjacent))
        if any(_ordinal(row) not in adjacent for row in rows):
            degraded = True
            continue
        for target in adjacent:
            candidates = [row for row in rows if _ordinal(row) == target]
            if len(candidates) != 1:
                if candidates:
                    degraded = True
                continue
            item = _candidate(candidates[0], anchor)
            if item is None:
                degraded = True
            elif item.locator is not None and _neighbor_location(location, item.locator, target - ordinal):
                append(anchor, item, "previous" if target < ordinal else "next")
        if lookup_parents is not None and len(selected) < MAX_ADDITIONS and remaining > 0:
            # Segment rows have no stored ordinal. Require a unique exact
            # observed locator and literal containment, never a guessed ID.
            parents = read(lookup_parents, anchor.doc_id, anchor.source, location, maximum=2)
            if len(parents) == 1 and parents[0].get("kind") == "page":
                parent = _candidate(parents[0], anchor)
                if parent is None or parent.locator != location:
                    degraded = True
                if (
                    parent is not None and parent.locator == location
                    and parent.text != anchor.text and anchor.text in parent.text
                ):
                    append(anchor, parent, "parent")
    if degraded and on_degraded is not None:
        on_degraded()
    return selected


def expand_stable_context(
    ranked: Sequence[RetrievedItem],
    lookup_anchors: Callable[[list[str]], _Rows],
    lookup_neighbors: Callable[[str, str, list[int]], _Rows],
    lookup_parents: Callable[[str, str, dict], _Rows],
    *,
    expected_revision: str | None,
    read_revision: Callable[[], str | None],
    enabled: bool = False,
    on_degraded: Callable[[], None] | None = None,
) -> list[ExpandedContext]:
    """Admit no supplements from a changed or incomplete index generation."""
    if not enabled or not ranked or expected_revision is None:
        return []
    degraded = False

    def mark() -> None:
        nonlocal degraded
        degraded = True

    try:
        if read_revision() != expected_revision:
            mark()
            added: list[ExpandedContext] = []
        else:
            added = expand_indexed_context(
                ranked, lookup_anchors, lookup_neighbors, lookup_parents,
                enabled=True, on_degraded=mark,
            )
            if read_revision() != expected_revision:
                mark()
    except Exception:
        mark()
        added = []
    if degraded:
        if on_degraded is not None:
            on_degraded()
        return []
    return added
