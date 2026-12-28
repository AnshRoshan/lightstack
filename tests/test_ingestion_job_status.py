"""The optional browser job view must not serialize local private CLI metadata."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest

from lightstack.ingestion_job_status import (
    JobStatusUnavailable,
    project_recorded_jobs,
    read_quiescent_ledger_bytes,
)

_STATES = ("queued", "running", "succeeded", "failed", "interrupted", "cancelled")


def _job(identity="1" * 32, state="queued", **counts):
    progress = {key: counts.get(key, 0) for key in _STATES}
    if not counts:
        progress[state] = 1
    progress.update(total=sum(progress.values()), terminal=sum(progress[key] for key in _STATES[2:]))
    return {
        "job_id": identity, "state": state, "progress": progress,
        "request_id": "private-request", "profile_digest": "private-digest", "options": {"force": True},
        "files": [{"source_path": "/private/source", "source_digest": "private-source-digest", "source_bytes": 12345}],
        "retry_of": "private-retry", "cancel_requested": True,
        "publication_review_required_at_settlement": True,
    }


def test_redacted_explicit_whitelist_and_recorded_state_not_liveness():
    queued = _job(queued=2, succeeded=1)
    running = _job("2" * 32, "running", running=1, queued=1)
    failed = _job("3" * 32, "failed", failed=1, succeeded=1)
    report = project_recorded_jobs([queued, running, failed], [failed["job_id"]])
    assert report["counts"] == {
        "jobs": 3, "selected_files": 7, "publication_reviews_pending": 1,
        "queued": 1, "running": 1, "succeeded": 0, "failed": 1, "interrupted": 0, "cancelled": 0,
    }
    assert report["jobs"][1]["recorded_state"] == "running"
    assert report["jobs"][2]["publication_review_pending"]
    assert report["current_index_ready"] is None and not report["executor_liveness_verified"]
    assert all(set(row) == {"job_id", "recorded_state", "progress", "publication_review_pending"} for row in report["jobs"])
    serialized = json.dumps(report)
    assert "private" not in serialized
    assert all(key not in serialized for key in ("source_path", "source_bytes", "source_digest", "profile_digest", "retry_of", "request_id", "cancel_requested", '"files":'))


def test_empty_ledger_is_recorded_empty_not_index_or_liveness_proof():
    report = project_recorded_jobs([], [])
    assert report["status"] == "recorded" and report["jobs"] == []
    assert report["current_index_ready"] is None
    assert not report["executor_liveness_verified"]


@pytest.mark.parametrize("bad", [
    {**_job(), "job_id": "../../private"},
    {**_job(), "state": "private-state"},
    {**_job(), "state": "succeeded"},
    {**_job(), "progress": {**_job()["progress"], "queued": True}},
    {**_job(), "progress": {**_job()["progress"], "total": 2}},
    {**_job(), "progress": {**_job()["progress"], "terminal": 1}},
    {**_job(), "progress": {**_job()["progress"], "private": 3}},
    _job(queued=65),
    _job(state="running", running=2),
])
def test_bad_state_identity_count_or_unknown_progress_fails_closed(bad):
    with pytest.raises(JobStatusUnavailable, match="Recorded ingestion job status unavailable"):
        project_recorded_jobs([bad], [])


@pytest.mark.parametrize(("jobs", "reviews"), [
    ([_job(), _job()], []),
    ([_job()], ["3" * 32]),
    ([_job()], ["1" * 32, "1" * 32]),
    ([_job()], ["invalid"]),
    ([_job(state="running"), _job("2" * 32, "running")], []),
    ([_job(f"{n:032x}") for n in range(129)], []),
    ([_job(f"{n:032x}", queued=64) for n in range(17)], []),
])
def test_global_bounds_duplicate_unbound_review_or_multiple_active_jobs(jobs, reviews):
    with pytest.raises(JobStatusUnavailable):
        project_recorded_jobs(jobs, reviews)


def _rollback_db(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE fictional(value)")
    conn.execute("INSERT INTO fictional VALUES (27)")
    conn.commit()
    conn.close()
    if os.name == "posix":
        path.chmod(0o600)
    return path


def test_stable_rollback_snapshot_never_opens_filesystem_sqlite(tmp_path, monkeypatch):
    path = _rollback_db(tmp_path / "ledger.sqlite3")
    before = path.read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError("no filesystem sqlite connection")
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    assert read_quiescent_ledger_bytes(path) == before
    assert {file.name for file in tmp_path.iterdir()} == {path.name}
    assert path.read_bytes() == before


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_existing_sidecar_fail_closed_without_touching_files(tmp_path, suffix):
    path = _rollback_db(tmp_path / "ledger.sqlite3")
    sidecar = path.with_name(path.name + suffix)
    sidecar.write_bytes(b"unsettled")
    before = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    with pytest.raises(JobStatusUnavailable):
        read_quiescent_ledger_bytes(path)
    assert {file.name: file.read_bytes() for file in tmp_path.iterdir()} == before


def test_wal_header_rejected_even_without_current_sidecars(tmp_path):
    path = _rollback_db(tmp_path / "ledger.sqlite3")
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    conn.close()
    assert path.read_bytes()[18:20] == b"\x02\x02"
    assert {file.name for file in tmp_path.iterdir()} == {path.name}
    with pytest.raises(JobStatusUnavailable):
        read_quiescent_ledger_bytes(path)
    assert {file.name for file in tmp_path.iterdir()} == {path.name}


def test_symlink_missing_insecure_permissions_and_unstable_observation(tmp_path, monkeypatch):
    path = _rollback_db(tmp_path / "ledger.sqlite3")
    with pytest.raises(JobStatusUnavailable):
        read_quiescent_ledger_bytes(tmp_path / "missing")
    if os.name == "posix":
        alias = tmp_path / "alias.db"
        alias.symlink_to(path)
        with pytest.raises(JobStatusUnavailable):
            read_quiescent_ledger_bytes(alias)
        path.chmod(0o644)
        with pytest.raises(JobStatusUnavailable):
            read_quiescent_ledger_bytes(path)
        path.chmod(0o600)
    from lightstack import local_sqlite_snapshot
    real = local_sqlite_snapshot._no_sidecars
    checks = []
    def mutation(path):
        checks.append(True)
        if len(checks) == 2:
            payload = bytearray(path.read_bytes())
            payload[-1] ^= 7
            path.write_bytes(payload)
        real(path)
    monkeypatch.setattr(local_sqlite_snapshot, "_no_sidecars", mutation)
    with pytest.raises(JobStatusUnavailable):
        read_quiescent_ledger_bytes(path)


def test_actual_ledger_redacted_running_and_review_only_no_native_db_open(tmp_path, monkeypatch):
    from lightstack.ingestion_jobs import (
        FileCommitResult,
        IngestionJobLedger,
        SelectedSource,
        read_redacted_ingestion_jobs,
    )
    from lightstack.source_reconciliation import SourceByteReceipt

    root = tmp_path / "ledger"
    root.mkdir()
    path = root / "ingestion-jobs-v1.sqlite3"
    source = SelectedSource(str(tmp_path / "private-file.txt"), SourceByteReceipt(22, "b" * 64))
    profile = "a" * 64
    with IngestionJobLedger(root) as ledger:
        jid = ledger.enqueue("private-request", [source], profile_digest=profile)["job_id"]
        ledger.start_file(jid, 0, observed=source, current_profile_digest=profile)
        # Actual persisted running intent while original executor owns a local
        # connection, with no open write transaction. Not a liveness assertion.
        assert read_redacted_ingestion_jobs(root)["jobs"][0]["recorded_state"] == "running"
        ledger.finish_file(jid, 0, FileCommitResult(False, publication="dirty_observed", error_code="provider_error"))
    (root / "cache-revision").write_text("dirty:" + "d" * 32)
    before = {file.name: file.read_bytes() for file in root.iterdir()}
    real_connect = sqlite3.connect
    observations = []
    def memory_only(database, *args, **kwargs):
        observations.append(database)
        assert database == ":memory:"
        return real_connect(database, *args, **kwargs)
    monkeypatch.setattr(sqlite3, "connect", memory_only)
    report = read_redacted_ingestion_jobs(root)
    assert observations == [":memory:"]
    assert report["jobs"] == [{
        "job_id": jid, "recorded_state": "failed",
        "progress": {"total": 1, "terminal": 1, "queued": 0, "running": 0, "succeeded": 0, "failed": 1, "interrupted": 0, "cancelled": 0},
        "publication_review_pending": True,
    }]
    assert report["counts"]["publication_reviews_pending"] == 1
    assert not report["executor_liveness_verified"] and report["current_index_ready"] is None
    assert all(secret not in json.dumps(report) for secret in ("private-file", "private-request", "b" * 64, profile, "provider_error"))
    assert {file.name: file.read_bytes() for file in root.iterdir()} == before
    assert path.exists()
    assert not (tmp_path / "private-file.txt").exists()


def test_actual_missing_hot_wal_and_corrupt_ledger_no_creation(tmp_path):
    from lightstack.ingestion_jobs import IngestionJobLedger, read_redacted_ingestion_jobs

    root = tmp_path / "absent"
    with pytest.raises(JobStatusUnavailable):
        read_redacted_ingestion_jobs(root)
    assert not root.exists()
    root.mkdir()
    with pytest.raises(JobStatusUnavailable):
        read_redacted_ingestion_jobs(root)
    assert not list(root.iterdir())
    with IngestionJobLedger(root):
        pass
    path = root / "ingestion-jobs-v1.sqlite3"
    assert read_redacted_ingestion_jobs(root)["jobs"] == []
    with sqlite3.connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO sqlite_sequence(name,seq) VALUES ('jobs',1)")
        assert path.with_name(path.name + "-journal").exists()
        before = {file.name: file.read_bytes() for file in root.iterdir()}
        with pytest.raises(JobStatusUnavailable):
            read_redacted_ingestion_jobs(root)
        assert {file.name: file.read_bytes() for file in root.iterdir()} == before
        conn.rollback()
    conn.close()
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    conn.close()
    assert {file.name for file in root.iterdir()} == {path.name}
    with pytest.raises(JobStatusUnavailable):
        read_redacted_ingestion_jobs(root)
    assert {file.name for file in root.iterdir()} == {path.name}
    path.write_bytes(b"invalid" * 40)
    with pytest.raises(JobStatusUnavailable):
        read_redacted_ingestion_jobs(root)
    assert {file.name for file in root.iterdir()} == {path.name}
