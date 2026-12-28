"""Bounded, non-semantic coverage of exact executed retrieval requirements.

A requirement is the actual accepted subquery string, not a generated assertion
of what a source proves. Evidence associations survive only when an identical
retrieval observation is among the actually delivered citation references.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from ..provenance import normalize_locator
from ..types import RetrievedItem

MAX_REQUIREMENTS = 4
MAX_MULTI_QUERY_CHARS = 512
MAX_SINGLE_QUERY_CHARS = 2048
MAX_PROBE_HITS = 100
MAX_DELIVERED = 50
MAX_TEXT_CHARS = 16_384
_LEDGER_KIND = "retrieval_hits_only_not_entailment"
_REF = re.compile(r"S[1-9][0-9]{0,8}")
_ROW_KEYS = frozenset({
    "requirement_id", "query", "query_sha256", "status", "degraded",
    "raw_hit_count", "scanned_hit_count", "identified_unique_hits",
    "unidentified_hit_count", "unscanned_hit_count", "retained_refs",
})
_STATUSES = frozenset({"observed", "withheld", "no_hits", "failed", "unattempted"})
_COUNT_KEYS = frozenset({
    "raw_hit_count", "scanned_hit_count", "identified_unique_hits",
    "unidentified_hit_count", "unscanned_hit_count",
})


@dataclass(frozen=True, slots=True)
class ProbeObservation:
    query: str
    hits: Sequence[RetrievedItem] | None
    degraded: bool = False
    raw_hit_count: int | None = None


def validate_requirement_plan(queries: Sequence[str]) -> list[str]:
    """Validate the accepted probe strings without rewriting their bytes."""
    if (
        isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence)
        or not 1 <= len(queries) <= MAX_REQUIREMENTS
    ):
        raise ValueError("requirement plan size is invalid")
    limit = MAX_SINGLE_QUERY_CHARS if len(queries) == 1 else MAX_MULTI_QUERY_CHARS
    result: list[str] = []
    for query in queries:
        if (
            not isinstance(query, str) or not query.strip() or len(query) > limit
            or any((ord(c) < 32 and c not in "\t\r\n") or 127 <= ord(c) <= 159 for c in query)
        ):
            raise ValueError("requirement query is invalid")
        try:
            query.encode("utf-8", errors="strict")
        except UnicodeError:
            raise ValueError("requirement query is invalid") from None
        if query in result:
            raise ValueError("requirement plan contains duplicate exact queries")
        result.append(query)
    return result


def _query_digest(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def evidence_identity(item: RetrievedItem) -> str | None:
    """Use exact persisted identity/body/location, never rank or score.

    Different or disputed positions, different bodies/titles and different
    document/source identifiers are intentionally not equivalent. Unbounded
    or unidentified rows cannot be associated with a requirement.
    """
    if not isinstance(item, RetrievedItem):
        return None
    fields = (
        (item.chunk_id, 512), (item.doc_id, 512), (item.source, 4096),
        (item.title, 1024), (item.text, MAX_TEXT_CHARS),
    )
    if any(not isinstance(value, str) or len(value) > bound for value, bound in fields):
        return None
    locator = normalize_locator(item.locator)
    if not item.doc_id or not item.source or not item.text or (not item.chunk_id and locator is None):
        return None
    try:
        payload = json.dumps(
            [item.chunk_id, item.doc_id, item.source, item.title, item.text, locator],
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8", errors="strict")
    except (ValueError, UnicodeError):
        return None
    return hashlib.sha256(payload).hexdigest()


def _coverage(rows: list[dict[str, Any]]) -> dict[str, int | bool]:
    observed = sum(bool(row["retained_refs"]) for row in rows)
    degraded = sum(row["degraded"] for row in rows)
    return {
        "total_requirements": len(rows),
        "requirements_with_retained_hits": observed,
        "requirements_without_retained_hits": len(rows) - observed,
        "degraded_requirements": degraded,
        "all_have_retained_hits": observed == len(rows),
    }


def _ledger(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"meaning": _LEDGER_KIND, "requirements": rows, "coverage": _coverage(rows)}


def build_requirement_ledger(
    queries: Sequence[str], observations: Sequence[ProbeObservation],
    delivered: Sequence[tuple[RetrievedItem, str]],
) -> dict[str, Any]:
    """Associate each requirement only with evidence actually delivered by a probe.

    Exact duplicate probe observations count once. One delivered reference may
    legitimately be shared by several requirements, but a reference that
    ambiguously labels different evidence is withheld from all associations.
    Every planned query gets a row, including failures/missing observations.
    """
    plan = validate_requirement_plan(queries)
    if len(observations) > MAX_REQUIREMENTS or len(delivered) > MAX_DELIVERED:
        raise ValueError("requirement ledger input exceeds its bounds")
    observed_by_query: dict[str, ProbeObservation] = {}
    for observation in observations:
        if (
            not isinstance(observation, ProbeObservation) or observation.query not in plan
            or observation.query in observed_by_query or type(observation.degraded) is not bool
            or (observation.hits is not None and (
                isinstance(observation.hits, (str, bytes)) or not isinstance(observation.hits, Sequence)
            ))
            or (observation.raw_hit_count is not None and (
                type(observation.raw_hit_count) is not int or observation.raw_hit_count < 0
                or observation.hits is None
                or len(observation.hits) != min(observation.raw_hit_count, MAX_PROBE_HITS)
            ))
        ):
            raise ValueError("probe observations do not match the exact requirement plan")
        observed_by_query[observation.query] = observation

    # Preserve delivered rank. A reused reference with conflicting content
    # cannot safely stand in for either observation.
    identities_by_ref: dict[str, set[str | None]] = {}
    delivered_order: list[tuple[str, str]] = []
    for item, ref in delivered:
        if not isinstance(ref, str) or _REF.fullmatch(ref) is None:
            raise ValueError("invalid delivered citation reference")
        identity = evidence_identity(item)
        identities_by_ref.setdefault(ref, set()).add(identity)
        if identity is not None:
            delivered_order.append((identity, ref))
    delivered_refs: dict[str, str] = {}
    for identity, ref in delivered_order:
        if len(identities_by_ref[ref]) == 1:
            delivered_refs.setdefault(identity, ref)

    rows = []
    for index, query in enumerate(plan, start=1):
        observation = observed_by_query.get(query)
        hits = observation.hits if observation is not None else None
        identities: set[str] = set()
        raw = (
            observation.raw_hit_count
            if observation is not None and observation.raw_hit_count is not None
            else len(hits) if hits is not None else 0
        )
        scanned = min(raw, MAX_PROBE_HITS)
        unidentified = 0
        if hits is not None:
            for item in hits[:scanned]:
                identity = evidence_identity(item)
                if identity is None:
                    unidentified += 1
                else:
                    identities.add(identity)
        refs = [ref for identity, ref in delivered_refs.items() if identity in identities]
        if observation is None:
            status = "unattempted"
        elif hits is None:
            status = "failed"
        elif refs:
            status = "observed"
        elif raw:
            status = "withheld"
        else:
            status = "no_hits"
        rows.append({
            "requirement_id": f"R{index}",
            "query": query,
            "query_sha256": _query_digest(query),
            "status": status,
            "degraded": observation is None or hits is None or observation.degraded,
            "raw_hit_count": raw,
            "scanned_hit_count": scanned,
            "identified_unique_hits": len(identities),
            "unidentified_hit_count": unidentified,
            "unscanned_hit_count": raw - scanned,
            "retained_refs": refs,
        })
    return _ledger(rows)


def restrict_requirement_ledger(
    ledger: dict[str, Any], allowed_refs: Collection[str],
) -> dict[str, Any]:
    """Project only the citation references that survived later evidence gates.

    The grader or a prompt-budget filter may remove previously registered
    evidence. Recompute missing/observed coverage; never invent associations
    or restore a previously withheld reference. Input format is validated.
    """
    if (
        not isinstance(ledger, dict) or set(ledger) != {"meaning", "requirements", "coverage"}
        or ledger["meaning"] != _LEDGER_KIND or not isinstance(ledger["requirements"], list)
        or not 1 <= len(ledger["requirements"]) <= MAX_REQUIREMENTS
        or len(allowed_refs) > 4096
    ):
        raise ValueError("invalid requirement ledger")
    source_rows = ledger["requirements"]
    if any(not isinstance(row, dict) or set(row) != _ROW_KEYS for row in source_rows):
        raise ValueError("invalid requirement ledger rows")
    plan = validate_requirement_plan([row["query"] for row in source_rows])
    if any(not isinstance(ref, str) or _REF.fullmatch(ref) is None for ref in allowed_refs):
        raise ValueError("invalid allowed citation reference")
    refs = set(allowed_refs)
    projected = []
    for index, (row, query) in enumerate(zip(source_rows, plan, strict=True), start=1):
        present = row["retained_refs"]
        if (
            row["requirement_id"] != f"R{index}" or row["query_sha256"] != _query_digest(query)
            or not isinstance(row["status"], str) or row["status"] not in _STATUSES
            or type(row["degraded"]) is not bool or not isinstance(present, list)
            or len(present) > MAX_DELIVERED
            or any(not isinstance(ref, str) or _REF.fullmatch(ref) is None for ref in present)
            or len(present) != len(set(present)) or bool(present) != (row["status"] == "observed")
            or any(type(row[key]) is not int or row[key] < 0 for key in _COUNT_KEYS)
            or row["scanned_hit_count"] != min(row["raw_hit_count"], MAX_PROBE_HITS)
            or row["unscanned_hit_count"] != row["raw_hit_count"] - row["scanned_hit_count"]
            or row["identified_unique_hits"] + row["unidentified_hit_count"] > row["scanned_hit_count"]
            or len(present) > row["identified_unique_hits"]
            or (row["status"] in {"no_hits", "failed", "unattempted"}) != (row["raw_hit_count"] == 0)
            or (row["status"] in {"failed", "unattempted"} and not row["degraded"])
        ):
            raise ValueError("invalid requirement ledger row")
        kept = [ref for ref in present if ref in refs]
        status = "withheld" if row["status"] == "observed" and not kept else row["status"]
        projected.append({**row, "status": status, "retained_refs": kept})
    if ledger["coverage"] != _coverage(source_rows):
        raise ValueError("invalid requirement ledger coverage")
    return _ledger(projected)



def project_retrieval_payload(payload: list | dict, rows: list[dict]) -> list | dict:
    """Replace displayed retrieval rows and project any current ledger together.

    This utility is intended for every whole-row projection (citation checks,
    optional evidence grading, prompt fitting). A malformed ledger fails
    closed instead of publishing references absent from the displayed rows.
    """
    if isinstance(payload, list):
        return rows
    if not isinstance(payload, dict):
        raise ValueError("invalid retrieval payload")
    result = {**payload, "results": rows}
    if "requirement_ledger" in payload:
        refs = {row["ref"] for row in rows if isinstance(row.get("ref"), str)}
        result["requirement_ledger"] = restrict_requirement_ledger(payload["requirement_ledger"], refs)
    return result
