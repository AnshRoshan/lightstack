"""Manual, offline scoring of one fictional Cedar model diagnostic.

This annotates a run; it neither calls a model nor extracts claims from prose.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..provenance import normalize_locator

SCHEMA = "lightstack-model-diagnostic/v1"
MAX_OBSERVATION_BYTES = 32_768
QUESTION = "For Cedar, what is the return window and the closure filing cutoff?"
_ROWS = (
    ("limit", "policy-cedar.md", "Limit", "Cedar returns may be filed within 17 business days."),
    ("cutoff", "calendar-cedar.md", "Cutoff", "Cedar closures must be filed by 15:40 local time."),
    ("d1", "policy-alder.md", "Limit", "Alder returns may be filed within 31 business days."),
    ("d2", "calendar-alder.md", "Cutoff", "Alder closures must be filed by 09:20 local time."),
    ("d3", "policy-birch.md", "Limit", "Birch returns may be filed within 12 business days."),
    ("d4", "calendar-birch.md", "Cutoff", "Birch closures must be filed by 18:10 local time."),
    (
        "changed",
        "policy-cedar-revised.md",
        "Limit",
        "Cedar returns may be filed within 23 business days.",
    ),
)
_ROW_LOCATIONS = {key: (source, section) for key, source, section, _ in _ROWS}
_DISTRACTORS = ("d1", "d2", "d3", "d4")
_GOLD = ("limit", "cutoff")
_ORDER = {
    "normal": None,
    "beginning": _GOLD + _DISTRACTORS,
    "middle": _DISTRACTORS[:2] + _GOLD + _DISTRACTORS[2:],
    "end": _DISTRACTORS + _GOLD,
    "gold_only": _GOLD,
    "distractor_only": _DISTRACTORS,
    "changed": ("changed", "cutoff"),
}
_FIELDS = ("return_days", "cutoff")


class DiagnosticError(ValueError):
    """Unscorable or malformed bounded manual diagnostic input."""


def fixture() -> dict[str, Any]:
    """Return owned input texts and predeclared exact replay orders."""
    return {
        "schema": SCHEMA,
        "question": QUESTION,
        "rows": {
            key: {
                "source": source,
                "locator": {"kind": "section", "section": section},
                "text": text,
            }
            for key, source, section, text in _ROWS
        },
        "orders": _ORDER.copy(),
    }


def _object(value: Any, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise DiagnosticError("unexpected diagnostic fields")
    return value


def _row_ids(value: Any, allowed: set[str]) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) > len(allowed)
        or any(not isinstance(item, str) or item not in allowed for item in value)
        or len(set(value)) != len(value)
    ):
        raise DiagnosticError("invalid or duplicate evidence identity")
    return value


def _citation(value: Any) -> tuple[str, str] | None:
    if value is None:
        return None
    row = _object(value, {"source", "locator"})
    source = row["source"]
    locator = normalize_locator(row["locator"])
    if not isinstance(source, str) or not 1 <= len(source) <= 96 or locator is None:
        raise DiagnosticError("invalid citation source or locator")
    if locator["kind"] != "section":
        # A valid but wrong typed locator is a mismatch rather than a match.
        return (source, "")
    return (source, locator["section"])


def score(observations: Any) -> dict[str, Any]:
    """Attribute observed failures without scoring incomparable replay payloads."""
    root = _object(observations, {"schema", "scope", "controls_verified", "runs"})
    if (
        root["schema"] != SCHEMA
        or root["scope"] not in ("app-template", "generator-only")
        or type(root["controls_verified"]) is not bool
    ):
        raise DiagnosticError("invalid diagnostic schema or control declaration")
    runs = _object(root["runs"], set(_ORDER))
    results = {}
    for name, order in _ORDER.items():
        run = _object(runs[name], {"retrieved", "packed", "outcome", "claims", "citations"})
        allowed = set(_GOLD + _DISTRACTORS) if order is None else set(order)
        packed = _row_ids(run["packed"], allowed)
        if order is None:
            retrieved = _row_ids(run["retrieved"], allowed)
            if not set(packed) <= set(retrieved):
                raise DiagnosticError("packed evidence was not observed at retrieval")
        elif run["retrieved"] is not None:
            raise DiagnosticError("boundary replay must not claim retrieval")
        else:
            retrieved = []
        if run["outcome"] not in ("answered", "abstained", "failed"):
            raise DiagnosticError("invalid annotated outcome")
        days, cutoff = (_object(run["claims"], set(_FIELDS))[field] for field in _FIELDS)
        citations = _object(run["citations"], set(_FIELDS))
        cited = tuple(_citation(citations[field]) for field in _FIELDS)
        if (
            (days is not None and (type(days) is not int or not 0 <= days <= 999))
            or (cutoff is not None and (not isinstance(cutoff, str) or len(cutoff) > 32))
            or (run["outcome"] != "answered" and any(x is not None for x in (days, cutoff, *cited)))
        ):
            raise DiagnosticError("invalid annotated claims or citations")

        if not root["controls_verified"] or (order is not None and tuple(packed) != order):
            results[name] = {"status": "incomparable"}
            continue
        if run["outcome"] == "failed":
            results[name] = {"status": "execution-failed"}
            continue
        gold = ("changed", "cutoff") if name == "changed" else _GOLD
        if name == "distractor_only":
            results[name] = {
                "status": "pass" if run["outcome"] == "abstained" else "abstention-failed",
            }
            continue

        facts = (days == (23 if name == "changed" else 17), cutoff == "15:40")
        locations = tuple(
            actual == _ROW_LOCATIONS[key] for actual, key in zip(cited, gold, strict=True)
        )
        by_claim = {}
        for index, (field, key) in enumerate(zip(_FIELDS, gold, strict=True)):
            if name == "normal" and key not in retrieved:
                status = "retrieval-miss"
            elif key not in packed:
                status = "packing-drop"
            elif not facts[index]:
                status = "generation-mismatch"
            elif not locations[index]:
                status = "citation-mismatch"
            else:
                status = "pass"
            by_claim[field] = {
                "status": status,
                "exact_value": facts[index],
                "exact_citation": locations[index],
            }
        results[name] = {"claims": by_claim}
    return {"schema": SCHEMA, "scope": root["scope"], "runs": results}


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DiagnosticError("duplicate observation key")
        result[key] = value
    return result


def _reject_constant(_: str) -> None:
    raise DiagnosticError("non-finite observation value")


def score_file(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise DiagnosticError("observation must be a regular local file")
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_OBSERVATION_BYTES + 1)
        if len(data) > MAX_OBSERVATION_BYTES:
            raise DiagnosticError("observation file exceeds size limit")
        return score(json.loads(data, object_pairs_hook=_unique, parse_constant=_reject_constant))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise DiagnosticError("observation file is unreadable or malformed") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "observations", nargs="?", type=Path, help="manually labeled observation JSON"
    )
    args = parser.parse_args()
    try:
        result = fixture() if args.observations is None else score_file(args.observations)
    except DiagnosticError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
