"""Canonical, optional source locations.

Locations are observations from parsers and indexed evidence, not values
inferred by a model from a title or snippet. All coordinates are one-based
and inclusive. Legacy or invalid records have no more precise location.
"""

from __future__ import annotations

import json
from typing import Any

_RANGE = frozenset({"start_row", "end_row", "start_col", "end_col"})


def _positive_int(value: object, upper: int) -> bool:
    return type(value) is int and 1 <= value <= upper


def _label(value: object) -> bool:
    return (
        isinstance(value, str) and bool(value.strip()) and len(value) <= 256
        and not any(ord(c) < 32 or ord(c) == 127 for c in value)
    )


def normalize_locator(value: object) -> dict[str, Any] | None:
    """Return a distinct validated location, without guessing missing fields."""
    if not isinstance(value, dict):
        return None
    kind = value.get("kind")
    if kind in ("page", "slide"):
        if set(value) != {"kind", kind} or not _positive_int(value.get(kind), 1_000_000):
            return None
    elif kind == "section":
        if set(value) != {"kind", "section"} or not _label(value.get("section")):
            return None
    elif kind in ("sheet", "csv"):
        keys = {"kind", *_RANGE}
        if kind == "sheet":
            keys.add("sheet")
            if not _label(value.get("sheet")):
                return None
        if set(value) != keys:
            return None
        row_limit = 1_048_576 if kind == "sheet" else 10_000_000
        if not all(_positive_int(value[k], row_limit) for k in ("start_row", "end_row")):
            return None
        if not all(_positive_int(value[k], 16_384) for k in ("start_col", "end_col")):
            return None
        if value["end_row"] < value["start_row"] or value["end_col"] < value["start_col"]:
            return None
    else:
        return None
    return dict(value)


def locator_from_meta(value: object) -> dict[str, Any] | None:
    """Read the location only from a stored metadata object or bounded JSON."""
    if isinstance(value, str):
        if len(value) > 1_048_576:
            return None
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    return normalize_locator(value.get("locator")) if isinstance(value, dict) else None


def _column_name(number: int) -> str:
    letters = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def format_locator(value: object) -> str | None:
    """Display a verified location without turning it into a file URL."""
    locator = normalize_locator(value)
    if locator is None:
        return None
    kind = locator["kind"]
    if kind == "page":
        return f"Page {locator['page']}"
    if kind == "slide":
        return f"Slide {locator['slide']}"
    if kind == "section":
        return f"Section: {locator['section']}"
    start = f"{_column_name(locator['start_col'])}{locator['start_row']}"
    end = f"{_column_name(locator['end_col'])}{locator['end_row']}"
    cells = start if start == end else f"{start}:{end}"
    return f"Sheet {locator['sheet']}!{cells}" if kind == "sheet" else f"CSV records {locator['start_row']}-{locator['end_row']} ({cells})"
