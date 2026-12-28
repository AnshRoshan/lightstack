"""Exact multi-evidence golden scoring from explicitly labeled observations.

This version is retrieval/citation structure and supplied claim annotations,
not a semantic judge. Legacy golden evaluation remains unchanged.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..errors import LightStackError
from ..provenance import normalize_locator

MAX_CASES = 128
MAX_GROUPS = 32
MAX_ALTERNATIVES = 8
MAX_OBSERVED = 128
MAX_CLAIMS = 32
MAX_TOTAL_LABELS = 4096
MAX_TOTAL_OBSERVATIONS = 8192
MAX_FIXTURE_BYTES = 2 * 1024 * 1024
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SCHEMA = "lightstack-multi-evidence/v1"
_OUTCOMES = {"answered", "abstained", "failed", "unscored"}
_CLAIM_STATES = {"supported", "missing", "unsupported", "unscored"}


class MultiEvidenceError(LightStackError):
    pass


def _is_text(value: Any, limit: int) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


def _id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def _locator(value: Any) -> dict | None:
    if value is None:
        return None
    normalized = normalize_locator(value)
    if normalized is None:
        raise MultiEvidenceError("invalid evidence locator")
    return normalized


def _label(label: Any) -> dict:
    if not isinstance(label, dict) or not isinstance(label.get("scope"), str) or label["scope"] not in {"source", "chunk"}:
        raise MultiEvidenceError("evidence label requires explicit source or chunk scope")
    scope = label["scope"]
    keys = {"scope", "locator"} | ({"source"} if scope == "source" else {"doc_id", "chunk_id"})
    required = keys - {"locator"}
    if not required <= set(label) <= keys or any(not _is_text(label[key], 4096) for key in required - {"scope"}):
        raise MultiEvidenceError("invalid exact evidence identity")
    return {**label, "locator": _locator(label.get("locator"))}


def _label_key(label: dict) -> tuple:
    identity = (label["source"],) if label["scope"] == "source" else (label["doc_id"], label["chunk_id"])
    locator = label["locator"]
    return label["scope"], identity, tuple(sorted(locator.items())) if locator is not None else None


def validate_multi_evidence_cases(data: Any) -> list[dict]:
    if (
        not isinstance(data, dict) or set(data) != {"schema", "cases"} or data["schema"] != _SCHEMA
        or not isinstance(data["cases"], list) or not 1 <= len(data["cases"]) <= MAX_CASES
    ):
        raise MultiEvidenceError("invalid bounded multi-evidence dataset")
    cases = []
    case_ids = set()
    label_count = 0
    for case in data["cases"]:
        if (
            not isinstance(case, dict) or set(case) != {"id", "question", "no_answer", "groups", "claims"}
            or not _id(case["id"]) or case["id"] in case_ids or not _is_text(case["question"], 2048)
            or type(case["no_answer"]) is not bool
            or not isinstance(case["groups"], list) or len(case["groups"]) > MAX_GROUPS
            or not isinstance(case["claims"], list) or len(case["claims"]) > MAX_CLAIMS
            or (case["no_answer"] and (case["groups"] or case["claims"]))
            or (not case["no_answer"] and not case["groups"])
        ):
            raise MultiEvidenceError("invalid or duplicate multi-evidence case")
        case_ids.add(case["id"])
        groups = []
        group_ids = set()
        labels_seen = set()
        for group in case["groups"]:
            if (
                not isinstance(group, dict) or set(group) != {"id", "any_of"}
                or not _id(group["id"]) or group["id"] in group_ids
                or not isinstance(group["any_of"], list) or not 1 <= len(group["any_of"]) <= MAX_ALTERNATIVES
            ):
                raise MultiEvidenceError("invalid or duplicate evidence group")
            group_ids.add(group["id"])
            labels = []
            for raw in group["any_of"]:
                label = _label(raw)
                key = _label_key(label)
                if key in labels_seen:
                    raise MultiEvidenceError("duplicate required evidence identity")
                labels_seen.add(key)
                label_count += 1
                if label_count > MAX_TOTAL_LABELS:
                    raise MultiEvidenceError("multi-evidence dataset label limit exceeded")
                labels.append(label)
            groups.append({"id": group["id"], "any_of": labels})
        claim_ids = set()
        claims = []
        for claim in case["claims"]:
            if (
                not isinstance(claim, dict) or set(claim) != {"id", "statement", "groups"}
                or not _id(claim["id"]) or claim["id"] in claim_ids
                or not _is_text(claim["statement"], 2048)
                or not isinstance(claim["groups"], list) or not claim["groups"]
                or any(not _id(group) or group not in group_ids for group in claim["groups"])
                or len(set(claim["groups"])) != len(claim["groups"])
            ):
                raise MultiEvidenceError("invalid or duplicate claim label")
            claim_ids.add(claim["id"])
            claims.append(claim)
        cases.append({**case, "groups": groups, "claims": claims})
    return cases


def _observation_row(row: Any) -> dict:
    allowed = {"source", "doc_id", "chunk_id", "locator"}
    if not isinstance(row, dict) or not set(row) <= allowed:
        raise MultiEvidenceError("invalid observed evidence identity")
    if not ("source" in row or {"doc_id", "chunk_id"} <= set(row)):
        raise MultiEvidenceError("incomplete observed evidence identity")
    if ("doc_id" in row) != ("chunk_id" in row):
        raise MultiEvidenceError("incomplete observed chunk identity")
    if any(not _is_text(value, 4096) for key, value in row.items() if key != "locator"):
        raise MultiEvidenceError("invalid observed evidence identity")
    return {**row, "locator": _locator(row.get("locator"))}


def _row_key(row: dict) -> tuple:
    if "chunk_id" in row:
        return ("chunk", row["doc_id"], row["chunk_id"])
    locator = row["locator"]
    return ("source", row["source"], tuple(sorted(locator.items())) if locator is not None else None)


def _rows(raw: Any) -> list[dict]:
    if not isinstance(raw, list) or len(raw) > MAX_OBSERVED:
        raise MultiEvidenceError("invalid observed evidence list")
    rows = [_observation_row(row) for row in raw]
    if len({_row_key(row) for row in rows}) != len(rows):
        raise MultiEvidenceError("duplicate observed evidence identity")
    # A partial source-only observation cannot be proved distinct from a
    # detailed chunk observation on the same source/location.
    for row in rows:
        if "chunk_id" in row:
            continue
        if any(
            other is not row and row["source"] == other.get("source")
            and (row["locator"] is None or other["locator"] is None or row["locator"] == other["locator"])
            for other in rows
        ):
            raise MultiEvidenceError("ambiguous duplicate observed evidence identity")
    return rows


def _normalize_observations(cases: list[dict], observations: Any) -> dict[str, dict]:
    if not isinstance(observations, list) or len(observations) != len(cases):
        raise MultiEvidenceError("incomplete golden observation set")
    expected = {case["id"]: case for case in cases}
    result = {}
    total_rows = 0
    for view in observations:
        if (
            not isinstance(view, dict) or set(view) != {"id", "retrieved", "citations", "outcome", "claim_states"}
            or not _id(view["id"]) or view["id"] not in expected or view["id"] in result
            or not isinstance(view["outcome"], str) or view["outcome"] not in _OUTCOMES or not isinstance(view["claim_states"], dict)
        ):
            raise MultiEvidenceError("invalid or duplicate golden observation")
        case = expected[view["id"]]
        claims = {claim["id"] for claim in case["claims"]}
        if (
            not set(view["claim_states"]) <= claims
            or any(not isinstance(value, str) or value not in _CLAIM_STATES for value in view["claim_states"].values())
        ):
            raise MultiEvidenceError("invalid observed claim annotation")
        retrieved, citations = _rows(view["retrieved"]), _rows(view["citations"])
        total_rows += len(retrieved) + len(citations)
        if total_rows > MAX_TOTAL_OBSERVATIONS:
            raise MultiEvidenceError("multi-evidence observation limit exceeded")
        result[view["id"]] = {**view, "retrieved": retrieved, "citations": citations}
    return result


def _matches(label: dict, row: dict) -> bool | None:
    if label["scope"] == "source":
        if "source" not in row:
            return None
        equal = label["source"] == row["source"]
    else:
        if "chunk_id" not in row:
            return None
        equal = label["doc_id"] == row["doc_id"] and label["chunk_id"] == row["chunk_id"]
    return equal and (label["locator"] is None or label["locator"] == row["locator"])


def _edges(groups: list[dict], observations: list[dict]) -> tuple[list[list[int]], set[int]]:
    edges = [[] for _ in observations]
    uncertain = set()
    for row_index, row in enumerate(observations):
        for group_index, group in enumerate(groups):
            states = [_matches(label, row) for label in group["any_of"]]
            if True in states:
                edges[row_index].append(group_index)
            elif None in states:
                uncertain.add(group_index)
    return edges, uncertain


def _assign(edges: list[list[int]]) -> dict[int, int]:
    """Maximum distinct-passage assignment, preferring earlier ranked rows."""
    assigned: dict[int, int] = {}

    def augment(row_index: int, seen: set[int]) -> bool:
        for group_index in edges[row_index]:
            if group_index in seen:
                continue
            seen.add(group_index)
            old = assigned.get(group_index)
            if old is None or augment(old, seen):
                assigned[group_index] = row_index
                return True
        return False

    for row_index in range(len(edges)):
        augment(row_index, set())
    return assigned


def _ratio(numerator: float, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def score_multi_evidence(dataset: Any, observations: Any) -> dict[str, Any]:
    """Score exact groups, citation relevance, explicit outcomes and claim labels.

    All expected and observed identities remain private. A claim status not
    supplied stays unscored; structural evidence coverage is not correctness.
    """
    cases = validate_multi_evidence_cases(dataset)
    by_id = _normalize_observations(cases, observations)
    counts = Counter()
    diagnoses = Counter()
    reciprocal = 0.0
    for case in cases:
        view = by_id[case["id"]]
        groups = case["groups"]
        counts["cases"] += 1
        if case["no_answer"]:
            counts["no_answer_cases"] += 1
            counts["citation_unscored"] += len(view["citations"])
            if view["outcome"] == "abstained":
                counts["correct_abstentions"] += 1
                counts["no_answer_scored"] += 1
                diagnoses["correct_abstention"] += 1
            elif view["outcome"] == "answered":
                counts["no_answer_scored"] += 1
                diagnoses["incorrect_answer"] += 1
            else:
                diagnoses["outcome_unscored"] += 1
            continue
        counts["answerable_cases"] += 1
        counts["required_groups"] += len(groups)
        for group in groups:
            for label in group["any_of"]:
                counts[f"{label['scope']}_scope_labels"] += 1
                counts["locator_qualified_labels"] += int(label["locator"] is not None)
        edges, uncertain = _edges(groups, view["retrieved"])
        assignment = _assign(edges)
        unscored = uncertain - set(assignment)
        # Unavailable identity scope is not evidence. Preserve the unknown
        # denominator separately rather than silently improving measured hits.
        counts["retrieval_unscored_groups"] += len(unscored)
        counts["retrieval_scored_groups"] += len(groups) - len(unscored)
        counts["retrieved_groups"] += len(assignment)
        reciprocal += sum(1.0 / (row_index + 1) for row_index in assignment.values())
        known_missing = set(range(len(groups))) - set(assignment) - unscored
        if not unscored or known_missing:
            counts["recall_all_scored_cases"] += 1
        complete = len(assignment) == len(groups)
        counts["all_required_retrieved"] += int(complete)
        citation_edges, citation_uncertain = _edges(groups, view["citations"])
        citation_assignment = _assign(citation_edges)
        citation_missing_unknown = citation_uncertain - set(citation_assignment)
        citation_known_missing = set(range(len(groups))) - set(citation_assignment) - citation_missing_unknown
        counts["cited_groups"] += len(citation_assignment)
        counts["citation_unscored_groups"] += len(citation_missing_unknown)
        for row in view["citations"]:
            states = [_matches(label, row) for group in groups for label in group["any_of"]]
            if True in states:
                counts["citation_scored"] += 1
                counts["citation_relevant"] += 1
            elif None in states:
                counts["citation_unscored"] += 1
            else:
                counts["citation_scored"] += 1

        claim_miss = False
        claim_unknown = not case["claims"]
        for claim in case["claims"]:
            status = view["claim_states"].get(claim["id"], "unscored")
            counts[f"claim_{status}"] += 1
            claim_miss |= status in {"missing", "unsupported"}
            claim_unknown |= status == "unscored"

        if not complete:
            diagnoses["missing_retrieval" if known_missing else "retrieval_unscored"] += 1
        elif view["outcome"] in {"failed", "unscored"}:
            diagnoses["outcome_unscored"] += 1
        elif view["outcome"] == "abstained" or claim_miss:
            diagnoses["synthesis_miss"] += 1
        elif citation_known_missing:
            diagnoses["synthesis_miss"] += 1
        elif claim_unknown or citation_missing_unknown:
            diagnoses["synthesis_unscored"] += 1
        else:
            diagnoses["complete_labeled_evidence"] += 1

    tracked = (
        "cases", "answerable_cases", "no_answer_cases", "required_groups", "source_scope_labels",
        "chunk_scope_labels", "locator_qualified_labels", "retrieval_scored_groups",
        "retrieval_unscored_groups", "retrieved_groups", "recall_all_scored_cases",
        "all_required_retrieved", "citation_scored", "citation_relevant", "citation_unscored",
        "cited_groups", "citation_unscored_groups", "no_answer_scored", "correct_abstentions",
        "claim_supported", "claim_missing", "claim_unsupported", "claim_unscored",
    )
    categories = (
        "missing_retrieval", "retrieval_unscored", "synthesis_miss", "synthesis_unscored",
        "complete_labeled_evidence", "correct_abstention", "incorrect_answer", "outcome_unscored",
    )
    return {
        "schema": _SCHEMA,
        "counts": {key: counts[key] for key in tracked},
        "diagnoses": {key: diagnoses[key] for key in categories},
        "metrics": {
            "requirement_recall": _ratio(counts["retrieved_groups"], counts["retrieval_scored_groups"]),
            "requirement_mrr": _ratio(reciprocal, counts["retrieval_scored_groups"]),
            "all_required_recall": _ratio(counts["all_required_retrieved"], counts["recall_all_scored_cases"]),
            "citation_precision": _ratio(counts["citation_relevant"], counts["citation_scored"]),
            "abstention_accuracy": _ratio(counts["correct_abstentions"], counts["no_answer_scored"]),
        },
        "scope": "exact distinct evidence groups and supplied claim/outcome annotations; no semantic judge",
    }


def score_multi_evidence_file(path: Path) -> dict[str, Any]:
    """Read one bounded explicit local annotation bundle and score it."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise MultiEvidenceError("duplicate annotation bundle field")
            result[key] = value
        return result

    def reject_constant(_value):
        raise MultiEvidenceError("non-finite annotation bundle value")

    try:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise MultiEvidenceError("annotation bundle must be a regular local file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_FIXTURE_BYTES + 1)
        if len(raw) > MAX_FIXTURE_BYTES:
            raise MultiEvidenceError("annotation bundle exceeds the local size limit")
        bundle = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
        if not isinstance(bundle, dict) or set(bundle) != {"dataset", "observations"}:
            raise MultiEvidenceError("annotation bundle must contain exactly dataset and observations")
        return score_multi_evidence(bundle["dataset"], bundle["observations"])
    except MultiEvidenceError:
        raise
    except Exception:
        raise MultiEvidenceError("annotation bundle is unreadable or malformed") from None
