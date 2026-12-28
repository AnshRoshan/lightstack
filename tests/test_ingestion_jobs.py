"""Durable local ingestion job intent; synthetic commit outcomes, no executor."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from lightstack.ingestion_jobs import (
    FileCommitResult,
    IngestionJobLedger,
    IngestionOptions,
    JobError,
    JobReviewRequired,
    JobStale,
    SelectedSource,
)
from lightstack.source_reconciliation import SourceByteReceipt

_PROFILE = "a" * 64


def _selected(path: Path) -> SelectedSource:
    # Independent test-side byte observation; the ledger never opens sources.
    data = path.read_bytes()
    return SelectedSource(str(path.absolute()), SourceByteReceipt(len(data), hashlib.sha256(data).hexdigest()))


@pytest.fixture
def selected(tmp_path):
    directory = tmp_path / "sources"
    directory.mkdir()
    result = []
    for i in range(10):
        path = directory / f"fictional-{i:02d}.txt"
        path.write_text(f"PRIVATE_FILE_BODY_{i:02d} synthetic fixture")
        result.append(_selected(path))
    return result


def _root(tmp_path):
    root = tmp_path / "ledger"
    root.mkdir()
    return root


def _start(ledger, job_id, ordinal, source):
    return ledger.start_file(job_id, ordinal, observed=source, current_profile_digest=_PROFILE)


def test_ten_mixed_success_files_progress_monotonic_and_receipt_survives_restart(tmp_path, selected):
    root = _root(tmp_path)
    options = IngestionOptions(force=True)
    with IngestionJobLedger(root) as ledger:
        job = ledger.enqueue("owned-ten", selected, profile_digest=_PROFILE, options=options)
        jid = job["job_id"]
        assert ledger.enqueue("owned-ten", selected, profile_digest=_PROFILE, options=options)["job_id"] == jid
        assert job["progress"]["terminal"] == 0
        for i, source in enumerate(selected):
            assert ledger.next_queued(jid) == source
            running = _start(ledger, jid, i, source)
            assert running["progress"]["terminal"] == i
            assert running["progress"]["running"] == 1
            if i in {1, 4, 7}:
                outcome = FileCommitResult(False, publication="ready_observed", error_code="parse_error")
            elif i in {2, 6}:
                outcome = FileCommitResult(True, publication="ready_observed", coverage="partial_reported", residual_locations=2, chunks=3)
            else:
                outcome = FileCommitResult(True, publication="ready_observed", coverage="no_partial_reported", chunks=2)
            settled = ledger.finish_file(jid, i, outcome)
            assert settled["progress"]["terminal"] == i + 1
            assert settled["progress"]["running"] == 0
        assert settled["state"] == "failed"
        assert settled["progress"]["succeeded"] == 7
        assert settled["progress"]["failed"] == 3
        assert sum(row["coverage"] == "partial_reported" for row in settled["files"]) == 2
        assert settled["files"][2]["publication"] == "ready_observed"
        assert settled["files"][2]["state"] == "succeeded"
        assert "not current index publication proof" in settled["scope"]
        assert ledger.next_queued(jid) is None
        encoded = json.dumps(settled)
        assert "PRIVATE_FILE_BODY" not in encoded
        assert "owner_epoch" not in encoded
    with IngestionJobLedger(root) as reopened:
        assert reopened.inspect(jid) == settled
        assert reopened.inspect_restart() == []
        assert len(reopened.list_jobs()) == 1
    if os.name == "posix":
        assert (root / "ingestion-jobs-v1.sqlite3").stat().st_mode & 0o077 == 0


def test_intent_idempotency_duplicate_sources_and_changed_request(tmp_path, selected):
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        first = ledger.enqueue("repeat", selected[:2], profile_digest=_PROFILE)
        assert ledger.enqueue("repeat", selected[:2], profile_digest=_PROFILE) == first
        with pytest.raises(JobError, match="different"):
            ledger.enqueue("repeat", selected[1:3], profile_digest=_PROFILE)
        with pytest.raises(JobError, match="duplicate"):
            ledger.enqueue("duplicate", [selected[0], selected[0]], profile_digest=_PROFILE)
        assert len(ledger.list_jobs()) == 1


def test_current_selected_snapshot_and_profile_must_match_before_running(tmp_path, selected):
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        job = ledger.enqueue("selected", selected[:2], profile_digest=_PROFILE)
        jid = job["job_id"]
        path = Path(selected[0].path)
        path.write_text("changed fictional bytes")
        with pytest.raises(JobStale, match="changed"):
            _start(ledger, jid, 0, _selected(path))
        with pytest.raises(JobStale):
            ledger.start_file(jid, 0, observed=selected[0], current_profile_digest="b" * 64)
        with pytest.raises(JobError, match="exact next"):
            _start(ledger, jid, 1, selected[1])
        assert ledger.inspect(jid) == job


def test_commit_boundary_cancel_preserves_running_result_and_stops_pending(tmp_path, selected):
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        jid = ledger.enqueue("cancel-active", selected[:3], profile_digest=_PROFILE)["job_id"]
        _start(ledger, jid, 0, selected[0])
        pending = ledger.request_cancel(jid)
        assert pending["state"] == "running" and pending["cancel_requested"]
        assert pending["files"][0]["state"] == "running"
        assert pending["progress"]["queued"] == 2
        final = ledger.finish_file(jid, 0, FileCommitResult(True, publication="ready_observed", chunks=1))
        assert final["state"] == "cancelled"
        assert [file["state"] for file in final["files"]] == ["succeeded", "cancelled", "cancelled"]
        assert final["progress"]["terminal"] == 3
        assert not final["files"][1]["attempted"]


def test_cancel_before_start_and_too_late_at_last_commit(tmp_path, selected):
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        first = ledger.enqueue("cancel-queued", selected[:1], profile_digest=_PROFILE)["job_id"]
        cancelled = ledger.request_cancel(first)
        assert cancelled["state"] == "cancelled" and not cancelled["files"][0]["attempted"]
        second = ledger.enqueue("cancel-last", selected[1:2], profile_digest=_PROFILE)["job_id"]
        _start(ledger, second, 0, selected[1])
        ledger.request_cancel(second)
        completed = ledger.finish_file(second, 0, FileCommitResult(True, publication="ready_observed"))
        assert completed["state"] == "succeeded"
        assert completed["cancel_requested"]


def test_restart_never_auto_retries_or_claims_actual_publication(tmp_path, selected):
    root = _root(tmp_path)
    with IngestionJobLedger(root) as ledger:
        jid = ledger.enqueue("restart", selected[:3], profile_digest=_PROFILE)["job_id"]
        _start(ledger, jid, 0, selected[0])
        ledger.finish_file(jid, 0, FileCommitResult(True, publication="ready_observed"))
        before = _start(ledger, jid, 1, selected[1])
    with IngestionJobLedger(root) as reopened:
        stale = reopened.inspect_restart()
        assert len(stale) == 1
        assert stale[0]["ownership"] == "previous_owner_unconfirmed"
        assert reopened.inspect(jid) == before
        with pytest.raises(JobError, match="previous"):
            reopened.finish_file(jid, 1, FileCommitResult(True, publication="ready_observed"))
        with pytest.raises(JobError, match="confirm"):
            reopened.interrupt_stale(jid)
        interrupted = reopened.interrupt_stale(jid, previous_owner_stopped=True)
        assert interrupted["state"] == "interrupted"
        assert interrupted["files"][0]["state"] == "succeeded"
        assert interrupted["files"][1]["state"] == "interrupted"
        assert interrupted["files"][1]["attempted"] is True
        assert interrupted["files"][1]["publication"] == "unverified"
        assert interrupted["files"][2]["attempted"] is False
        assert interrupted["progress"]["terminal"] == 3
        assert reopened.inspect_restart() == []
        with pytest.raises(JobStale):
            reopened.retry(jid, "wrong-retry", observed_sources=selected[:2], profile_digest=_PROFILE)
        with pytest.raises(JobReviewRequired):
            reopened.retry(jid, "explicit-retry", observed_sources=selected[1:3], profile_digest=_PROFILE)
        child = reopened.retry(jid, "explicit-retry", observed_sources=selected[1:3], profile_digest=_PROFILE, publication_reviewed=True)
        assert child["retry_of"] == jid and child["state"] == "queued"
        assert child["progress"]["terminal"] == 0
        assert reopened.inspect(jid) == interrupted
        assert reopened.retry(jid, "explicit-retry", observed_sources=selected[1:3], profile_digest=_PROFILE) == child


def test_failed_file_retry_is_new_job_not_decreasing_old_progress(tmp_path, selected):
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        jid = ledger.enqueue("first", selected[:2], profile_digest=_PROFILE)["job_id"]
        _start(ledger, jid, 0, selected[0])
        ledger.finish_file(jid, 0, FileCommitResult(True, publication="ready_observed"))
        _start(ledger, jid, 1, selected[1])
        parent = ledger.finish_file(jid, 1, FileCommitResult(False, publication="ready_observed", error_code="provider_error"))
        child = ledger.retry(jid, "retry", observed_sources=[selected[1]], profile_digest=_PROFILE)
        assert child["retry_of"] == jid
        assert child["progress"]["total"] == 1
        assert ledger.inspect(jid) == parent and parent["progress"]["terminal"] == 2


def test_one_active_file_globally_and_wrong_settlement_rejected(tmp_path, selected):
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        first = ledger.enqueue("one", selected[:1], profile_digest=_PROFILE)["job_id"]
        second = ledger.enqueue("two", selected[1:2], profile_digest=_PROFILE)["job_id"]
        _start(ledger, first, 0, selected[0])
        with pytest.raises(JobError, match="already running"):
            _start(ledger, second, 0, selected[1])
        with pytest.raises(JobError, match="active claim"):
            ledger.finish_file(first, 1, FileCommitResult(True, publication="ready_observed"))
        assert ledger.next_queued(second) is None
        ledger.finish_file(first, 0, FileCommitResult(True, publication="ready_observed"))
        assert ledger.next_queued(second) == selected[1]
        _start(ledger, second, 0, selected[1])


def test_ledger_only_handles_metadata_and_never_opens_sources(tmp_path, selected):
    # Delete file bytes before metadata-only operations; no actual run is implied.
    Path(selected[0].path).unlink()
    root = _root(tmp_path)
    with IngestionJobLedger(root) as ledger:
        jid = ledger.enqueue("metadata-only", selected[:1], profile_digest=_PROFILE)["job_id"]
        assert ledger.next_queued(jid) == selected[0]
        assert ledger.inspect(jid)["state"] == "queued"
    assert not (root / "manifest.jsonl").exists()
    assert not (root / "vector").exists()


def test_bounded_capacity_refuses_without_partial_jobs(tmp_path, selected, monkeypatch):
    monkeypatch.setattr("lightstack.ingestion_jobs._MAX_JOBS", 2)
    monkeypatch.setattr("lightstack.ingestion_jobs._MAX_FILES_TOTAL", 2)
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        ledger.enqueue("first", selected[:2], profile_digest=_PROFILE)
        with pytest.raises(JobError, match="capacity"):
            ledger.enqueue("second", selected[2:3], profile_digest=_PROFILE)
        assert len(ledger.list_jobs(limit=2)) == 1


def test_unrelated_db_and_tampered_intent_are_refused(tmp_path, selected):
    root = _root(tmp_path)
    path = root / "ingestion-jobs-v1.sqlite3"
    unrelated = sqlite3.connect(path)
    unrelated.execute("CREATE TABLE other(data TEXT)")
    unrelated.commit()
    unrelated.close()
    if os.name == "posix":
        path.chmod(0o600)
    previous = path.read_bytes()
    with pytest.raises(JobError, match="unrecognized"):
        IngestionJobLedger(root)
    assert path.read_bytes() == previous
    path.unlink()
    with IngestionJobLedger(root) as ledger:
        jid = ledger.enqueue("tamper", selected[:1], profile_digest=_PROFILE)["job_id"]
    tamper = sqlite3.connect(path)
    tamper.execute("UPDATE files SET source_path=?", (selected[1].path,))
    tamper.commit()
    tamper.close()
    with IngestionJobLedger(root) as ledger:
        with pytest.raises(JobError, match="integrity"):
            ledger.next_queued(jid)


def test_no_arbitrary_error_payload_or_remote_source_metadata(tmp_path):
    with pytest.raises(JobError):
        FileCommitResult(False, error_code="PRIVATE_RAW_PROVIDER_SECRET")
    with pytest.raises(JobError):
        SelectedSource("https://example.test/secret", SourceByteReceipt(1, "a" * 64))
    with pytest.raises(JobError):
        SelectedSource(str(tmp_path / "a" / ".." / "b"), SourceByteReceipt(1, "a" * 64))


@pytest.mark.parametrize("publication", ["dirty_observed", "unverified"])
def test_success_cannot_claim_dirty_or_unknown_publication(publication):
    with pytest.raises(JobError, match="commit-boundary"):
        FileCommitResult(True, publication=publication)


@pytest.mark.parametrize("publication", ["dirty_observed", "unverified"])
def test_uncertain_attempt_halts_remaining_queue_and_other_jobs_until_review(tmp_path, selected, publication):
    root = _root(tmp_path)
    with IngestionJobLedger(root) as ledger:
        first = ledger.enqueue("uncertain", selected[:3], profile_digest=_PROFILE)["job_id"]
        other = ledger.enqueue("other", selected[3:4], profile_digest=_PROFILE)["job_id"]
        _start(ledger, first, 0, selected[0])
        halted = ledger.finish_file(first, 0, FileCommitResult(False, publication=publication, error_code="publication_recovery_required"))
        assert halted["state"] == "interrupted"
        assert halted["publication_review_required_at_settlement"]
        assert [row["state"] for row in halted["files"]] == ["failed", "interrupted", "interrupted"]
        assert halted["files"][0]["attempted"] and not halted["files"][1]["attempted"]
        assert ledger.inspect_publication_reviews() == [first]
        assert ledger.next_queued(first) is None
        with pytest.raises(JobReviewRequired):
            ledger.next_queued(other)
        with pytest.raises(JobReviewRequired):
            _start(ledger, other, 0, selected[3])
    with IngestionJobLedger(root) as reopened:
        assert reopened.inspect_publication_reviews() == [first]
        with pytest.raises(JobReviewRequired):
            reopened.acknowledge_publication_review(first)
        reviewed = reopened.acknowledge_publication_review(first, publication_reviewed=True)
        assert "writer guard still required" in reviewed["scope"]
        assert reopened.inspect(first) == halted  # historical result remains intact
        assert reopened.inspect_publication_reviews() == []
        assert reopened.next_queued(other) == selected[3]


def test_retry_acknowledges_uncertainty_only_with_exact_current_intent(tmp_path, selected):
    with IngestionJobLedger(_root(tmp_path)) as ledger:
        jid = ledger.enqueue("uncertain", selected[:2], profile_digest=_PROFILE)["job_id"]
        _start(ledger, jid, 0, selected[0])
        parent = ledger.finish_file(jid, 0, FileCommitResult(False, publication="unverified", error_code="provider_error"))
        with pytest.raises(JobStale):
            ledger.retry(jid, "bad-retry", observed_sources=selected[1:2], profile_digest=_PROFILE, publication_reviewed=True)
        assert ledger.inspect_publication_reviews() == [jid]
        with pytest.raises(JobReviewRequired):
            ledger.retry(jid, "exact-retry", observed_sources=selected[:2], profile_digest=_PROFILE)
        child = ledger.retry(jid, "exact-retry", observed_sources=selected[:2], profile_digest=_PROFILE, publication_reviewed=True)
        assert child["state"] == "queued" and child["retry_of"] == jid
        assert ledger.inspect_publication_reviews() == []
        assert ledger.inspect(jid) == parent


def test_explicit_read_only_inspection_never_changes_ledger(tmp_path, selected):
    root = _root(tmp_path)
    with IngestionJobLedger(root) as ledger:
        jid = ledger.enqueue("read-only", selected[:1], profile_digest=_PROFILE)["job_id"]
    path = root / "ingestion-jobs-v1.sqlite3"
    before = path.read_bytes()
    with IngestionJobLedger(root, create=False, read_only=True) as reader:
        assert reader.inspect(jid)["state"] == "queued"
        with pytest.raises(JobError, match="read-only"):
            reader.request_cancel(jid)
    assert path.read_bytes() == before
