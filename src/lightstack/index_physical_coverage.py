"""Read-only physical membership comparison against stored extraction observations.

This is intentionally narrower than document completeness: no source bytes,
semantic checks, or inferred physical locations are used.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .provenance import normalize_locator

_MAX_LOCATOR_META = 4096
_MAX_MANIFEST_ROWS = 5000
_MAX_PAGE_ROWS = 10000


@dataclass(frozen=True, slots=True)
class PhysicalPageRecord:
    """A single persisted lexical page record (not a chunk or a source read)."""

    doc_id: str
    locator: tuple[str, int] | None
    # A valid nonphysical locator is a definite wrong kind, not missing metadata.
    other_locator: bool = False


def unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("ambiguous JSON object")
        result[key] = value
    return result


def finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite JSON number")
    return result


def reject_json_constant(value: str) -> Any:
    raise ValueError("nonfinite JSON constant")


def lexical_page_observation(doc_id: str, values: object) -> PhysicalPageRecord:
    """Project exactly one stored meta value without retaining its raw content."""
    if not isinstance(values, list) or len(values) != 1:
        return PhysicalPageRecord(doc_id, None)
    raw = values[0]
    if not isinstance(raw, str) or len(raw) > _MAX_LOCATOR_META:
        return PhysicalPageRecord(doc_id, None)
    try:
        meta = json.loads(
            raw, object_pairs_hook=unique_json_object,
            parse_constant=reject_json_constant, parse_float=finite_json_float,
        )
        locator = normalize_locator(meta.get("locator")) if isinstance(meta, dict) else None
    except (ValueError, TypeError, RecursionError):
        locator = None
    if locator is None:
        return PhysicalPageRecord(doc_id, None)
    kind = locator["kind"]
    if kind not in {"page", "slide"}:
        return PhysicalPageRecord(doc_id, None, other_locator=True)
    return PhysicalPageRecord(doc_id, (kind, locator[kind]))


def _expected(row: Mapping[str, Any]) -> tuple[str, int, set[int]] | None:
    from .pipeline import _native_pdf_coverage, _ocr_pdf_coverage, _office_coverage

    extraction = row.get("extraction")
    if not isinstance(extraction, dict):
        return None
    method = extraction.get("method")
    try:
        if method == "pdf-native":
            valid = _native_pdf_coverage(extraction.get("page_count"), extraction.get("textless_pages"), extraction.get("ocr_performed"))
        elif method == "pdf-selective-ocr":
            valid = _ocr_pdf_coverage(extraction)
        elif method == "pptx-native":
            valid = _office_coverage(method, extraction)
        else:
            return None
        if valid is None or set(valid) != set(extraction):
            return None
        if method == "pptx-native":
            return "slide", valid["slide_count"], set(valid["textless_slides"])
        return "page", valid["page_count"], set(valid["textless_pages"])
    except (ValueError, TypeError, KeyError, RecursionError):
        return None


def inspect_physical_coverage(
    manifest_rows: Iterable[Mapping[str, Any]],
    lexical_pages: Iterable[PhysicalPageRecord] | None,
) -> dict[str, Any]:
    """Compare exact qualified physical membership, returning only aggregate counts.

    The caller binds both inputs to the same stable publication observation and
    reports any other index integrity failures independently. Unsupported or
    missing metadata never becomes a completeness claim.
    """
    counts: Counter[str] = Counter({key: 0 for key in (
        "matched_sources", "mismatched_sources", "unknown_sources", "unsupported_or_missing_sources",
        "invalid_coverage_sources", "pending_sources", "unknown_locator_sources", "qualified_sources",
        "recorded_physical_locations", "recorded_residual_locations", "expected_present_locations",
        "observed_page_records", "matched_present_locations", "missing_present_locations",
        "unexpected_page_records", "duplicate_page_records", "unknown_locator_records",
    )})

    def result(status: str, available: bool = True) -> dict[str, Any]:
        return {
            "status": status,
            "counts": dict(counts) if available else None,
            "scope": "qualified stored PDF/PPT physical page or slide membership only; not source or semantic completeness",
        }

    if lexical_pages is None:
        return result("unknown", False)
    grouped: dict[str, list[PhysicalPageRecord]] = defaultdict(list)
    for i, page in enumerate(lexical_pages):
        if i >= _MAX_PAGE_ROWS:
            return result("unknown", False)
        grouped[page.doc_id].append(page)
    seen: set[str] = set()
    for i, row in enumerate(manifest_rows):
        if i >= _MAX_MANIFEST_ROWS:
            return result("unknown", False)
        doc_id = row.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id or doc_id in seen:
            return result("unknown", False)
        seen.add(doc_id)
        extraction = row.get("extraction")
        method = extraction.get("method") if isinstance(extraction, dict) else None
        expected = _expected(row)
        if expected is None or row.get("pending") is True:
            counts["unknown_sources"] += 1
            if row.get("pending") is True:
                counts["pending_sources"] += 1
            elif method in ("pdf-native", "pdf-selective-ocr", "pptx-native"):
                counts["invalid_coverage_sources"] += 1
            else:
                counts["unsupported_or_missing_sources"] += 1
            continue
        kind, total, residual = expected
        records = grouped.get(doc_id, [])
        expected_count = total - len(residual)
        matched: set[int] = set()
        duplicate = unexpected = unknown = 0
        for record in records:
            if record.other_locator:
                unexpected += 1
                continue
            if record.locator is None:
                unknown += 1
                continue
            seen_kind, position = record.locator
            if seen_kind != kind or not 1 <= position <= total or position in residual:
                unexpected += 1
            elif position in matched:
                duplicate += 1
            else:
                matched.add(position)
        counts["qualified_sources"] += 1
        counts["recorded_physical_locations"] += total
        counts["recorded_residual_locations"] += len(residual)
        counts["expected_present_locations"] += expected_count
        counts["observed_page_records"] += len(records)
        counts["matched_present_locations"] += len(matched)
        counts["missing_present_locations"] += max(0, expected_count - len(matched) - unknown)
        counts["unexpected_page_records"] += unexpected
        counts["duplicate_page_records"] += duplicate
        counts["unknown_locator_records"] += unknown
        if len(records) != expected_count or unexpected or duplicate:
            counts["mismatched_sources"] += 1
        elif unknown:
            counts["unknown_sources"] += 1
            counts["unknown_locator_sources"] += 1
        else:
            counts["matched_sources"] += 1
    # Orphan membership is handled by base doctor. A direct helper caller also
    # must not turn unbound rows into a clean physical result.
    if grouped.keys() - seen:
        return result("unknown", False)
    status = (
        "mismatch" if counts["mismatched_sources"] else
        "unknown" if not counts["qualified_sources"] or counts["unknown_sources"] else "match"
    )
    return result(status)
