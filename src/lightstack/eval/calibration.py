"""One-profile empirical score calibration from explicit local annotations.

Raw BM25, transformed vector distance, RRF, and answer heuristics are not
probabilities and are never pooled. This standalone evaluator does not enable
or modify runtime scoring.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import LightStackError

_SCHEMA = "lightstack-score-calibration/v1"
_ORIGINS = {"bm25", "dense_distance_transform", "rrf", "answer_evidence_heuristic"}
_TARGETS = {"exact_evidence_success", "annotated_answer_correctness"}
_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
MIN_PER_SPLIT = 25
MIN_PER_CLASS = 5
MAX_PER_SPLIT = 512
MAX_FIXTURE_BYTES = 2 * 1024 * 1024
_BINS = 10
_THRESHOLDS = (0.0, 0.5, 0.7, 0.9)


class CalibrationError(LightStackError):
    """Invalid, incompatible or insufficient calibration observations."""


@dataclass(frozen=True, slots=True)
class ScoreProfile:
    origin: str
    profile_id: str
    target: str

    def __post_init__(self):
        if (
            not isinstance(self.origin, str) or self.origin not in _ORIGINS
            or not isinstance(self.target, str) or self.target not in _TARGETS
            or not isinstance(self.profile_id, str) or not _DIGEST.fullmatch(self.profile_id)
        ):
            raise CalibrationError("invalid score origin, exact profile, or label target")

    def as_dict(self) -> dict[str, str]:
        return {"origin": self.origin, "profile_id": self.profile_id, "target": self.target}


def make_score_profile(origin: str, target: str, descriptor: dict[str, Any]) -> ScoreProfile:
    """Fingerprint the caller's complete declared effective scoring configuration.

    The descriptor is not included in aggregate output; callers are responsible
    for supplying all effective scoring settings, model/index identities and
    algorithm versions. A new descriptor, origin or label target needs a new fit.
    """
    if not isinstance(descriptor, dict) or not 1 <= len(descriptor) <= 64:
        raise CalibrationError("score profile descriptor must be bounded and nonempty")
    for key, value in descriptor.items():
        if not isinstance(key, str) or not 0 < len(key) <= 128:
            raise CalibrationError("invalid score profile descriptor key")
        if type(value) not in (str, int, float, bool, type(None)):
            raise CalibrationError("score profile descriptor values must be scalar")
        if isinstance(value, str) and len(value) > 4096:
            raise CalibrationError("score profile descriptor value too large")
        if type(value) in (int, float) and not _finite(value):
            raise CalibrationError("invalid score profile descriptor number")
    # Validate origin and target before serializing arbitrary supplied values.
    ScoreProfile(origin, "0" * 64, target)
    raw = json.dumps(
        {"origin": origin, "target": target, "configuration": descriptor},
        ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("ascii")
    if len(raw) > 256 * 1024:
        raise CalibrationError("score profile descriptor too large")
    return ScoreProfile(origin, hashlib.sha256(raw).hexdigest(), target)


def retrieval_score_origin(item_origin: str) -> str | None:
    """Map existing native result origin to its underlying retrieval score.

    Ranking-only rerankers do not change the stored score. Fusion fallback
    retains the native leg's origin. Unknown/graph/other scores stay unknown.
    """
    if not isinstance(item_origin, str):
        return None
    return {
        "lexical": "bm25",
        "page": "bm25",
        "vector": "dense_distance_transform",
        "hybrid": "rrf",
    }.get(item_origin)


def _finite(score: Any) -> bool:
    if type(score) not in (float, int):
        return False
    try:
        return math.isfinite(score)
    except (OverflowError, ValueError):
        return False


def _valid_score(profile: ScoreProfile, score: Any) -> bool:
    if not _finite(score) or score < 0 or (type(score) is int and float(score) != score):
        return False
    if profile.origin in {"dense_distance_transform", "answer_evidence_heuristic"}:
        return score <= 1
    return True


def _parse_profile(raw: Any) -> ScoreProfile:
    if not isinstance(raw, dict) or set(raw) != {"origin", "profile_id", "target"}:
        raise CalibrationError("invalid score profile")
    return ScoreProfile(**raw)


@dataclass(frozen=True, slots=True)
class _Sample:
    case_id: str
    group_id: str
    raw_score: float
    correct: bool


def _sample_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def _parse_split(raw: Any, profile: ScoreProfile) -> list[_Sample]:
    if not isinstance(raw, list) or not MIN_PER_SPLIT <= len(raw) <= MAX_PER_SPLIT:
        raise CalibrationError("each split needs a bounded minimum of labeled observations")
    result = []
    for sample in raw:
        if (
            not isinstance(sample, dict)
            or set(sample) != {"id", "group", "profile", "raw_score", "correct"}
            or not _sample_id(sample["id"]) or not _sample_id(sample["group"])
            or type(sample["correct"]) is not bool
        ):
            raise CalibrationError("invalid labeled observation")
        if _parse_profile(sample["profile"]) != profile:
            raise CalibrationError("mixed score origins, profiles, or label targets")
        if not _valid_score(profile, sample["raw_score"]):
            raise CalibrationError("raw score is invalid for its declared origin")
        result.append(_Sample(sample["id"], sample["group"], float(sample["raw_score"]), sample["correct"]))
    if len({sample.case_id for sample in result}) != len(result):
        raise CalibrationError("duplicate labeled case identity")
    return result


def _class_support(samples: list[_Sample]) -> bool:
    positives = sum(sample.correct for sample in samples)
    return positives >= MIN_PER_CLASS and len(samples) - positives >= MIN_PER_CLASS


@dataclass(frozen=True, slots=True)
class _Block:
    low: float
    high: float
    count: int
    positives: int

    @property
    def rate(self) -> float:
        return self.positives / self.count


@dataclass(frozen=True, slots=True)
class CalibrationCurve:
    """Explicit offline artifact held in memory; never installed automatically."""

    profile: ScoreProfile
    blocks: tuple[_Block, ...]
    training_count: int
    scored_heldout_count: int

    def predict(self, profile: ScoreProfile, raw_score: Any) -> float | None:
        """Return unavailable for unknown profile, unsupported score, or sample."""
        if (
            profile != self.profile or self.training_count < MIN_PER_SPLIT
            or self.scored_heldout_count < MIN_PER_SPLIT
            or not self.blocks or not _valid_score(self.profile, raw_score)
            or raw_score < self.blocks[0].low or raw_score > self.blocks[-1].high
        ):
            return None
        index = bisect.bisect_left([block.high for block in self.blocks], raw_score)
        return self.blocks[index].rate


def _fit_blocks(training: list[_Sample]) -> tuple[_Block, ...]:
    """Fit monotone isotonic probabilities on training labels only.

    Repeated raw scores are grouped first. PAV merges decreasing adjacent
    empirical rates using exact integer comparisons, not cross-origin scores.
    """
    grouped: dict[float, tuple[int, int]] = {}
    for sample in training:
        count, positives = grouped.get(sample.raw_score, (0, 0))
        grouped[sample.raw_score] = count + 1, positives + int(sample.correct)
    if len(grouped) < 5:
        raise CalibrationError("training has insufficient distinct score support")
    stack: list[_Block] = []
    for score, (count, positives) in sorted(grouped.items()):
        stack.append(_Block(score, score, count, positives))
        while len(stack) > 1:
            left, right = stack[-2:]
            if left.positives * right.count <= right.positives * left.count:
                break
            stack[-2:] = [
                _Block(left.low, right.high, left.count + right.count, left.positives + right.positives)
            ]
    return tuple(stack)


def _estimate(blocks: tuple[_Block, ...], score: float) -> float | None:
    if score < blocks[0].low or score > blocks[-1].high:
        return None
    index = bisect.bisect_left([block.high for block in blocks], score)
    return blocks[index].rate


def fit_calibration(dataset: Any) -> tuple[CalibrationCurve, dict[str, Any]]:
    """Fit one bounded profile and measure disjoint held-out reliability.

    No model/provider/answer calls. No raw case IDs, groups, labels, source
    data, individual scores, or profile descriptor are returned in the report.
    This is empirical evidence on the supplied labels, not runtime activation.
    """
    if (
        not isinstance(dataset, dict)
        or set(dataset) != {"schema", "profile", "training", "heldout"}
        or dataset["schema"] != _SCHEMA
    ):
        raise CalibrationError("invalid calibration dataset")
    profile = _parse_profile(dataset["profile"])
    training = _parse_split(dataset["training"], profile)
    heldout = _parse_split(dataset["heldout"], profile)
    if (
        {sample.case_id for sample in training} & {sample.case_id for sample in heldout}
        or {sample.group_id for sample in training} & {sample.group_id for sample in heldout}
    ):
        raise CalibrationError("training and held-out identities or source groups overlap")
    if not _class_support(training) or not _class_support(heldout):
        raise CalibrationError("each split needs positive and negative label support")
    blocks = _fit_blocks(training)
    predictions = []
    for sample in heldout:
        estimate = _estimate(blocks, sample.raw_score)
        if estimate is not None:
            predictions.append((sample, estimate))
    if len(predictions) < MIN_PER_SPLIT or not _class_support([sample for sample, _ in predictions]):
        raise CalibrationError("insufficient labeled held-out observations within training score support")

    # Equal-width reliability bins; empty bins remain visible and unscored.
    bins: list[list[tuple[_Sample, float]]] = [[] for _ in range(_BINS)]
    for sample, estimate in predictions:
        bins[min(_BINS - 1, int(estimate * _BINS))].append((sample, estimate))
    weighted_gap = 0.0
    reliability = []
    for index, members in enumerate(bins):
        count = len(members)
        mean_probability = statistics.mean(p for _, p in members) if members else None
        empirical_rate = statistics.mean(s.correct for s, _ in members) if members else None
        gap = abs(mean_probability - empirical_rate) if members else None
        if gap is not None:
            weighted_gap += count * gap
        reliability.append({
            "lower": index / _BINS, "upper": (index + 1) / _BINS, "count": count,
            "mean_probability": round(mean_probability, 6) if mean_probability is not None else None,
            "empirical_positive_rate": round(empirical_rate, 6) if empirical_rate is not None else None,
            "absolute_gap": round(gap, 6) if gap is not None else None,
        })
    risk_coverage = []
    for threshold in _THRESHOLDS:
        accepted = [(sample, estimate) for sample, estimate in predictions if estimate >= threshold]
        risk_coverage.append({
            "threshold": threshold,
            "accepted": len(accepted),
            "coverage": round(len(accepted) / len(heldout), 6),
            "empirical_risk": round(statistics.mean(not sample.correct for sample, _ in accepted), 6) if accepted else None,
        })
    curve = CalibrationCurve(profile, blocks, len(training), len(predictions))
    report = {
        "schema": _SCHEMA,
        "profile": profile.as_dict(),
        "status": "heldout_measured_not_activated",
        "raw_score_is_probability": False,
        "method": "training-only isotonic regression (PAV); within-support predictions only",
        "training_cases": len(training),
        "heldout_cases": len(heldout),
        "heldout_scored": len(predictions),
        "heldout_unscored": len(heldout) - len(predictions),
        "brier": round(statistics.mean((estimate - int(sample.correct)) ** 2 for sample, estimate in predictions), 6),
        "ece": round(weighted_gap / len(predictions), 6),
        "reliability_bins": reliability,
        "risk_coverage": risk_coverage,
        "scope": "supplied binary labels; held-out metrics are not a runtime guarantee or semantic correctness proof",
    }
    return curve, report


def score_calibration_file(path: Path) -> dict[str, Any]:
    """Read one explicitly supplied bounded local JSON fixture; no output file."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise CalibrationError("duplicate calibration fixture field")
            result[key] = value
        return result

    def reject_constant(_value):
        raise CalibrationError("non-finite calibration fixture value")

    try:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise CalibrationError("calibration fixture must be a regular local file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_FIXTURE_BYTES + 1)
        if len(raw) > MAX_FIXTURE_BYTES:
            raise CalibrationError("calibration fixture exceeds the local size limit")
        dataset = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
        _, report = fit_calibration(dataset)
        return report
    except CalibrationError:
        raise
    except Exception:
        raise CalibrationError("calibration fixture is unreadable or malformed") from None
