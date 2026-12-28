"""Offline literal citation audit against supplied extracted reference spans.

A matching excerpt is not proof of entailment, original-byte authenticity or
complete coverage. Unlabeled sources/locations remain explicitly unscored.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..errors import LightStackError
from ..provenance import normalize_locator

SCHEMA = "lightstack-citation-fidelity/v1"
MAX_FIXTURE_BYTES = 2 * 1024 * 1024
MAX_TEXT_CHARS = 1024 * 1024
MAX_LOCATIONS = 128
MAX_SEGMENTS_PER_LOCATION = 16
MAX_SEGMENT_CHARS = 8192
MAX_TURNS = 128
MAX_CITATIONS_PER_TURN = 32
MAX_CITATIONS = 512
MAX_SNIPPET_CHARS = 1024
_SOURCE_CHARS = 4096
_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_REF = re.compile(r"S[1-9][0-9]{0,8}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_KINDS = ("page", "slide", "section", "sheet", "csv", "missing", "invalid")
_OUTCOMES = ("answered", "abstained", "failed", "unscored")
_STATUSES = (
    "literal_match",
    "display_truncated_match",
    "different_labeled_location",
    "excerpt_at_other_labeled_location",
    "excerpt_not_in_labeled_span",
    "unlabeled_source",
    "unlabeled_location",
    "missing_locator",
    "invalid_locator",
    "missing_excerpt",
)
_MATCHED = frozenset(_STATUSES[:2])
# Native non-SQL citation helpers display the first 300 or 400 characters
# followed by this exact suffix. SQL/other unlocated evidence is not inferred.
_DISPLAY_SUFFIX = " …"
_DISPLAY_PREFIX_LENGTHS = frozenset({300, 400})


class CitationFidelityError(LightStackError):
    """Malformed, over-budget or scope-incompatible annotation bundle."""


def _text(value: Any, limit: int, *, empty: bool = False) -> bool:
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def _valid_locator(value: Any) -> dict[str, Any] | None:
    locator = normalize_locator(value)
    if locator is None or any(
        not _text(label, 256) for label in locator.values() if isinstance(label, str)
    ):
        return None
    return locator


def _locator_key(locator: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(locator.items()))


def _literal_match(snippet: str, segments: tuple[str, ...]) -> str | None:
    if any(snippet in segment for segment in segments):
        return "literal_match"
    if snippet.endswith(_DISPLAY_SUFFIX):
        prefix = snippet[:-len(_DISPLAY_SUFFIX)]
        if len(prefix) in _DISPLAY_PREFIX_LENGTHS:
            # The display suffix is only explained by an actual continuation,
            # not by arbitrary ellipsis, fuzzy matching or a completed span.
            for segment in segments:
                start = segment.find(prefix)
                if start != -1 and start + len(prefix) < len(segment):
                    return "display_truncated_match"
    return None


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _summarize(counts: Counter) -> dict[str, Any]:
    matched = sum(counts[status] for status in _MATCHED)
    # Only exact labeled locations with nonempty excerpts can establish
    # mismatch against those spans. Other statuses are not silently scored.
    compared = counts["compared"]
    total = sum(counts[status] for status in _STATUSES)
    return {
        "citations": total,
        "compared_at_labeled_location": compared,
        "unscored": total - compared,
        "matched": matched,
        "matched_nonunique_across_labeled_locations": counts["nonunique"],
        "repeated_exact_citations_with_distinct_refs": counts["repeated"],
        "literal_fidelity": _ratio(matched, compared),
        "labeled_comparison_coverage": _ratio(compared, total),
        "statuses": {status: counts[status] for status in _STATUSES},
    }


def score_citation_fidelity(bundle: Any) -> dict[str, Any]:
    """Score exact source identity, typed locator and literal cited excerpt.

    Reference and observation profile IDs must agree by caller declaration.
    Each reference location can contain several separate extracted spans; a
    quote must appear inside one span (never joined across unrelated spans).
    All content and identifiers are excluded from aggregate output.
    """
    if (
        not isinstance(bundle, dict)
        or set(bundle) != {"schema", "reference_profile", "observed_profile", "references", "turns"}
        or bundle["schema"] != SCHEMA
        or not isinstance(bundle["reference_profile"], str)
        or not _DIGEST.fullmatch(bundle["reference_profile"])
        or not isinstance(bundle["observed_profile"], str)
        or bundle["observed_profile"] != bundle["reference_profile"]
        or not isinstance(bundle["references"], list)
        or not 1 <= len(bundle["references"]) <= MAX_LOCATIONS
        or not isinstance(bundle["turns"], list)
        or not 1 <= len(bundle["turns"]) <= MAX_TURNS
    ):
        raise CitationFidelityError("invalid bounded citation bundle or mismatched declared profiles")

    references: dict[str, dict[tuple, tuple[str, ...]]] = defaultdict(dict)
    text_chars = 0
    for row in bundle["references"]:
        if (
            not isinstance(row, dict)
            or set(row) != {"source", "locator", "segments"}
            or not _text(row["source"], _SOURCE_CHARS)
            or not isinstance(row["segments"], list)
            or not 1 <= len(row["segments"]) <= MAX_SEGMENTS_PER_LOCATION
            or any(not _text(segment, MAX_SEGMENT_CHARS) for segment in row["segments"])
        ):
            raise CitationFidelityError("invalid extracted reference span")
        locator = _valid_locator(row["locator"])
        if locator is None:
            raise CitationFidelityError("invalid reference locator")
        key = _locator_key(locator)
        spans = tuple(row["segments"])
        if key in references[row["source"]] or len(set(spans)) != len(spans):
            raise CitationFidelityError("duplicate reference location or span")
        text_chars += len(row["source"]) + sum(map(len, spans))
        if text_chars > MAX_TEXT_CHARS:
            raise CitationFidelityError("citation bundle text budget exceeded")
        references[row["source"]][key] = spans

    by_kind: dict[str, Counter] = {kind: Counter() for kind in _KINDS}
    all_counts: Counter = Counter()
    outcomes: Counter = Counter()
    turns_without_citations: Counter = Counter()
    annotated_turns: set[str] = set()
    total_citations = 0
    for turn in bundle["turns"]:
        if (
            not isinstance(turn, dict) or set(turn) != {"id", "outcome", "citations"}
            or not isinstance(turn["id"], str) or not _ID.fullmatch(turn["id"])
            or turn["id"] in annotated_turns
            or not isinstance(turn["outcome"], str) or turn["outcome"] not in _OUTCOMES
            or not isinstance(turn["citations"], list)
            or len(turn["citations"]) > MAX_CITATIONS_PER_TURN
        ):
            raise CitationFidelityError("invalid or duplicate observed citation turn")
        annotated_turns.add(turn["id"])
        outcome = turn["outcome"]
        outcomes[outcome] += 1
        if not turn["citations"]:
            turns_without_citations[outcome] += 1
        total_citations += len(turn["citations"])
        if total_citations > MAX_CITATIONS:
            raise CitationFidelityError("citation observation limit exceeded")
        seen_refs: set[str] = set()
        seen_exact: set[tuple] = set()
        for row in turn["citations"]:
            if (
                not isinstance(row, dict)
                or not {"ref_id", "source", "locator", "snippet"} <= set(row)
                or not set(row) <= {"ref_id", "source", "locator", "snippet", "title"}
                or ("title" in row and not _text(row["title"], _SOURCE_CHARS, empty=True))
                or not isinstance(row["ref_id"], str) or not _REF.fullmatch(row["ref_id"])
                or row["ref_id"] in seen_refs
                or not _text(row["source"], _SOURCE_CHARS)
                or not _text(row["snippet"], MAX_SNIPPET_CHARS, empty=True)
            ):
                raise CitationFidelityError("invalid or duplicate observed citation")
            seen_refs.add(row["ref_id"])
            text_chars += len(row["source"]) + len(row["snippet"]) + len(row.get("title", ""))
            if text_chars > MAX_TEXT_CHARS:
                raise CitationFidelityError("citation bundle text budget exceeded")
            locator = _valid_locator(row["locator"])
            kind = locator["kind"] if locator is not None else (
                "missing" if row["locator"] is None else "invalid"
            )
            compared = False
            nonunique = False
            snippet = row["snippet"]
            repeated = False
            if locator is not None and snippet.strip():
                identity = (row["source"], _locator_key(locator), snippet)
                repeated = identity in seen_exact
                seen_exact.add(identity)
            if locator is None:
                status = "missing_locator" if kind == "missing" else "invalid_locator"
            elif not snippet.strip():
                status = "missing_excerpt"
            else:
                locations = references.get(row["source"])
                key = _locator_key(locator)
                if locations is None:
                    status = "unlabeled_source"
                else:
                    spans = locations.get(key)
                    matched = _literal_match(snippet, spans) if spans is not None else None
                    if spans is not None:
                        compared = True
                    found_elsewhere = any(
                        _literal_match(snippet, other_spans)
                        for other_key, other_spans in locations.items() if other_key != key
                    )
                    if matched:
                        status = matched
                        nonunique = found_elsewhere
                    elif found_elsewhere:
                        status = (
                            "different_labeled_location" if spans is not None
                            else "excerpt_at_other_labeled_location"
                        )
                    elif spans is not None:
                        status = "excerpt_not_in_labeled_span"
                    else:
                        status = "unlabeled_location"
            for counts in (all_counts, by_kind[kind]):
                counts[status] += 1
                counts["compared"] += int(compared)
                counts["nonunique"] += int(nonunique)
                counts["repeated"] += int(repeated)

    return {
        "schema": SCHEMA,
        "declared_profile_match": True,
        "reference_locations": len(bundle["references"]),
        "turns": len(annotated_turns),
        "turn_outcomes": {outcome: outcomes[outcome] for outcome in _OUTCOMES},
        "turns_without_citations": {outcome: turns_without_citations[outcome] for outcome in _OUTCOMES},
        "overall": _summarize(all_counts),
        "by_locator_kind": {kind: _summarize(by_kind[kind]) for kind in _KINDS},
        "scope": (
            "Literal excerpt fidelity within supplied extracted spans at exact source and locator; "
            "profile agreement is declared, not independently verified. No original-byte, semantic "
            "entailment, answer-correctness or complete source-coverage proof."
        ),
    }


def score_citation_fidelity_file(path: Path) -> dict[str, Any]:
    """Read a single explicitly supplied bounded regular local JSON fixture."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise CitationFidelityError("duplicate citation fixture field")
            result[key] = value
        return result

    def reject_constant(_value):
        raise CitationFidelityError("non-finite citation fixture value")

    try:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise CitationFidelityError("citation fixture must be a regular local file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_FIXTURE_BYTES + 1)
        if len(raw) > MAX_FIXTURE_BYTES:
            raise CitationFidelityError("citation fixture exceeds the local size limit")
        bundle = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
        return score_citation_fidelity(bundle)
    except CitationFidelityError:
        raise
    except Exception:
        raise CitationFidelityError("citation fixture is unreadable or malformed") from None
