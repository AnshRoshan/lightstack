"""Bounded redacted projection for the optional authenticated job-status view.

The local ledger's private CLI snapshots are not browser response objects.
Only explicitly allow-listed identifiers, recorded states, and aggregate counts
are admitted here. Nothing asserts executor liveness or current index readiness.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .errors import LightStackError

_MAX_JOBS = 128
_MAX_FILES_PER_JOB = 64
_MAX_FILES_TOTAL = 1024
_MAX_DB_BYTES = 16 * 1024 * 1024
_ID = re.compile(r"[0-9a-f]{32}")
_STATES = ("queued", "running", "succeeded", "failed", "interrupted", "cancelled")
_TERMINAL = ("succeeded", "failed", "interrupted", "cancelled")
_PROGRESS_KEYS = {"total", "terminal", *_STATES}


class JobStatusUnavailable(LightStackError):
    """The requested redacted ledger observation cannot be safely projected."""

    def __init__(self):
        super().__init__("Recorded ingestion job status unavailable.")


def read_quiescent_ledger_bytes(path: Path) -> bytes:
    from .local_sqlite_snapshot import LocalSnapshotUnavailable, read_quiescent_rollback_bytes

    try:
        return read_quiescent_rollback_bytes(path, max_bytes=_MAX_DB_BYTES)
    except LocalSnapshotUnavailable:
        raise JobStatusUnavailable() from None


def _opaque_id(value: object) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def _progress(state: str, value: object) -> dict[str, int]:
    if (
        not isinstance(value, dict) or set(value) != _PROGRESS_KEYS
        or any(type(number) is not int or not 0 <= number <= _MAX_FILES_PER_JOB for number in value.values())
        or not 1 <= value["total"] <= _MAX_FILES_PER_JOB
        or value["total"] != sum(value[key] for key in _STATES)
        or value["terminal"] != sum(value[key] for key in _TERMINAL)
    ):
        raise JobStatusUnavailable()
    terminal = next((key for key in ("cancelled", "interrupted", "failed", "succeeded") if value[key]), None)
    if (
        (state == "queued" and (not value["queued"] or value["running"] or value["cancelled"] or value["interrupted"]))
        or (state == "running" and value["running"] != 1)
        or (state in _TERMINAL and (value["queued"] or value["running"] or state != terminal))
    ):
        raise JobStatusUnavailable()
    return {key: value[key] for key in ("total", "terminal", *_STATES)}


def project_recorded_jobs(jobs: Sequence[dict[str, Any]], review_ids: Sequence[str]) -> dict[str, Any]:
    """Validate one coherent local read and project only redacted fields.

    The caller owns the read transaction and validates the private ledger. This
    function never opens a source, executes a job, or returns private snapshots.
    """
    if (
        not isinstance(jobs, (list, tuple)) or len(jobs) > _MAX_JOBS
        or not isinstance(review_ids, (list, tuple)) or len(review_ids) > _MAX_JOBS
        or any(not _opaque_id(value) for value in review_ids)
        or len(review_ids) != len(set(review_ids))
    ):
        raise JobStatusUnavailable()
    reviews = set(review_ids)
    seen: set[str] = set()
    state_counts: Counter[str] = Counter(dict.fromkeys(_STATES, 0))
    file_total = 0
    projected = []
    for row in jobs:
        if not isinstance(row, dict):
            raise JobStatusUnavailable()
        identity, state = row.get("job_id"), row.get("state")
        if not _opaque_id(identity) or identity in seen or not isinstance(state, str) or state not in _STATES:
            raise JobStatusUnavailable()
        progress = _progress(state, row.get("progress"))
        seen.add(identity)
        state_counts[state] += 1
        file_total += progress["total"]
        projected.append({
            "job_id": identity,
            "recorded_state": state,
            "progress": progress,
            "publication_review_pending": identity in reviews,
        })
    if file_total > _MAX_FILES_TOTAL or not reviews <= seen or state_counts["running"] > 1:
        raise JobStatusUnavailable()
    return {
        "kind": "lightstack-recorded-ingestion-jobs/v1",
        "status": "recorded",
        "jobs": projected,
        "counts": {
            "jobs": len(projected), "selected_files": file_total,
            "publication_reviews_pending": len(reviews),
            **dict(state_counts),
        },
        "scope": "Recorded local job intent and outcomes only; running owner/liveness and current index publication are unverified.",
        "current_index_ready": None,
        "executor_liveness_verified": False,
    }
