"""Actual explicit local SDK/CLI job execution, with deterministic fake embeddings."""

from __future__ import annotations

import json
import os

import pytest
from conftest import FakeEmbeddings
from typer.testing import CliRunner

from lightstack.cli import app
from lightstack.ingestion import job_runner
from lightstack.ingestion_jobs import JobError, JobReviewRequired, JobStale
from lightstack.service import LightStack
from lightstack.writer_journal import WriterRecoveryRequired

pytestmark = pytest.mark.skipif(os.name != "posix", reason="descriptor-relative local snapshot adapter required")


@pytest.fixture
def service(app_config):
    app_config.runtime.offline = True
    app_config.index.capture_source_receipts = True
    result = LightStack(app_config)
    result._embeddings = FakeEmbeddings()
    return result


def _file(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_enqueue_no_parser_model_and_actual_one_file_per_explicit_reopen(service, tmp_path, monkeypatch):
    first = _file(tmp_path, "one.md", "Fictional indexed evidence alpha.")
    second = _file(tmp_path, "two.md", "Fictional indexed evidence beta.")

    def forbidden(*args, **kwargs):
        raise AssertionError("enqueue touched parser or provider")

    with monkeypatch.context() as patch:
        patch.setattr(job_runner, "parse_file", forbidden)
        patch.setattr(LightStack, "embeddings", property(forbidden))
        queued = service.enqueue_ingestion_job("owned-explicit", [first, second])
    assert queued["state"] == "queued"
    assert not (service.root / "manifest.jsonl").exists()
    jid = queued["job_id"]
    first_result = service.run_next_ingestion_job(jid)
    assert first_result["state"] == "queued"
    assert first_result["progress"]["terminal"] == 1
    assert first_result["files"][0]["publication"] == "ready_observed"
    assert first_result["files"][1]["state"] == "queued"
    assert service.ingestion_job_status(jid)["unconfirmed_previous_owners"] == []
    reopened = LightStack(service.cfg)
    reopened._embeddings = FakeEmbeddings()
    final = reopened.run_next_ingestion_job(jid)
    assert final["state"] == "succeeded"
    assert final["progress"]["terminal"] == 2
    rows = [json.loads(line) for line in (service.root / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    actual = {row["path"]: row["source_receipt"]["sha256"] for row in rows}
    assert actual == {row["source_path"]: row["source_digest"] for row in final["files"]}


def test_actual_snapshot_claim_is_running_before_parser_and_writer_gate_held(service, tmp_path, monkeypatch):
    path = _file(tmp_path, "selected.md", "Exact private snapshot evidence.")
    jid = service.enqueue_ingestion_job("claim", [path])["job_id"]
    original = job_runner.parse_file

    def checked(captured, **kwargs):
        assert captured != path and captured.name == path.name
        status = service.ingestion_job_status(jid)["jobs"][0]
        assert status["files"][0]["state"] == "running"
        assert service._writing
        return original(captured, **kwargs)

    monkeypatch.setattr(job_runner, "parse_file", checked)
    assert service.run_next_ingestion_job(jid)["state"] == "succeeded"


def test_source_or_profile_change_refused_before_parser_or_model(service, tmp_path, monkeypatch):
    path = _file(tmp_path, "selected.md", "Original bytes.")
    queued = service.enqueue_ingestion_job("stale", [path])
    path.write_text("Changed bytes.")

    def forbidden(*args, **kwargs):
        raise AssertionError("stale job reached parser/provider")

    monkeypatch.setattr(job_runner, "parse_file", forbidden)
    monkeypatch.setattr(LightStack, "embeddings", property(forbidden))
    with pytest.raises(JobStale):
        service.run_next_ingestion_job(queued["job_id"])
    assert service.ingestion_job_status(queued["job_id"])["jobs"][0] == queued
    service.cfg.chunking.size += 1
    with pytest.raises(JobStale, match="profile"):
        service.run_next_ingestion_job(queued["job_id"])
    assert not (service.root / "manifest.jsonl").exists()


def test_actual_parse_failure_with_prior_ready_corpus_then_next_file(service, tmp_path):
    seed = _file(tmp_path, "seed.md", "Ready corpus seed content.")
    jid = service.enqueue_ingestion_job("seed", [seed])["job_id"]
    assert service.run_next_ingestion_job(jid)["state"] == "succeeded"
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a PDF")
    valid = _file(tmp_path, "valid.md", "Later valid indexed source.")
    job = service.enqueue_ingestion_job("mixed", [broken, valid])
    first = service.run_next_ingestion_job(job["job_id"])
    assert first["state"] == "queued"
    assert first["files"][0]["state"] == "failed"
    assert first["files"][0]["publication"] == "ready_observed"
    final = service.run_next_ingestion_job(job["job_id"])
    assert final["state"] == "failed"
    assert final["files"][1]["state"] == "succeeded"


def test_actual_native_failure_dirty_blocks_jobs_until_explicit_review_and_retry(service, tmp_path, monkeypatch):
    first = _file(tmp_path, "failed.md", "First actual write target.")
    second = _file(tmp_path, "pending.md", "Pending next file.")
    other = _file(tmp_path, "other.md", "Unrelated queued file.")
    jid = service.enqueue_ingestion_job("failure", [first, second])["job_id"]
    other_id = service.enqueue_ingestion_job("other", [other])["job_id"]
    original = service.vector.add

    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE synthetic native write failure")

    monkeypatch.setattr(service.vector, "add", fail)
    halted = service.run_next_ingestion_job(jid)
    assert halted["state"] == "interrupted"
    assert halted["files"][0]["state"] == "failed"
    assert halted["files"][0]["publication"] != "ready_observed"
    assert halted["files"][1]["state"] == "interrupted"
    assert "PRIVATE" not in json.dumps(halted)
    with pytest.raises(JobReviewRequired):
        service.run_next_ingestion_job(other_id)
    with pytest.raises(JobReviewRequired):
        service.retry_ingestion_job(jid, "retry")
    monkeypatch.setattr(service.vector, "add", original)
    child = service.retry_ingestion_job(jid, "retry", publication_reviewed=True)
    # Writer guard still prevents unrelated dirty-root writes; exact retry owns pending intent.
    with pytest.raises(WriterRecoveryRequired, match="journal"):
        service.run_next_ingestion_job(other_id)
    assert service.run_next_ingestion_job(child["job_id"])["files"][0]["state"] == "succeeded"
    final = service.run_next_ingestion_job(child["job_id"])
    assert final["state"] == "succeeded"
    assert service.ingestion_job_status(jid)["jobs"][0] == halted


def test_cross_invocation_cancel_only_stops_after_active_file(service, tmp_path, monkeypatch):
    first = _file(tmp_path, "first.md", "First file to settle.")
    second = _file(tmp_path, "second.md", "Second file to cancel.")
    jid = service.enqueue_ingestion_job("cancel", [first, second])["job_id"]
    original = job_runner.parse_file

    def cancel_during_parse(path, **kwargs):
        status = service.cancel_ingestion_job(jid)
        assert status["state"] == "running"
        return original(path, **kwargs)

    monkeypatch.setattr(job_runner, "parse_file", cancel_during_parse)
    result = service.run_next_ingestion_job(jid)
    assert result["state"] == "cancelled"
    assert [row["state"] for row in result["files"]] == ["succeeded", "cancelled"]


def test_offline_required_and_private_metadata_status_cli_never_constructs_service(service, tmp_path, monkeypatch):
    path = _file(tmp_path, "private.md", "PRIVATE body not job metadata.")
    service.cfg.runtime.offline = False
    with pytest.raises(JobError, match="local offline"):
        service.enqueue_ingestion_job("no-offline", [path])
    service.cfg.runtime.offline = True
    from lightstack.config import save_config

    config = tmp_path / "job.yaml"
    save_config(service.cfg, config)
    monkeypatch.setattr("lightstack.cli._service", lambda *_: service)
    runner = CliRunner()
    enqueue = runner.invoke(app, ["--config", str(config), "job-enqueue", "cli", str(path)])
    assert enqueue.exit_code == 0, enqueue.output
    job = json.loads(enqueue.stdout)
    run = runner.invoke(app, ["--config", str(config), "job-run-next", job["job_id"]])
    assert run.exit_code == 0, run.output
    assert json.loads(run.stdout)["state"] == "succeeded"

    def forbidden(*args):
        raise AssertionError("status created service")

    monkeypatch.setattr("lightstack.cli._service", forbidden)
    status = runner.invoke(app, ["--config", str(config), "job-status", job["job_id"]])
    assert status.exit_code == 0, status.output
    assert "PRIVATE body" not in status.stdout
    assert json.loads(status.stdout)["jobs"][0]["state"] == "succeeded"


def test_reject_symlink_and_index_internal_sources(service, tmp_path):
    path = _file(tmp_path, "selected.md", "Local source.")
    link = tmp_path / "alias.md"
    link.symlink_to(path)
    with pytest.raises(JobError):
        service.enqueue_ingestion_job("alias", [link])
    internal = _file(service.root, "internal.md", "Internal index artifact.")
    with pytest.raises(JobError):
        service.enqueue_ingestion_job("internal", [internal])
    assert not (service.root / "ingestion-jobs-v1.sqlite3").exists()


def test_actual_partial_pdf_receipt_does_not_claim_full_extraction(service, tmp_path):
    from test_precise_ingestion_locations import _pdf

    path = tmp_path / "partial.pdf"
    path.write_bytes(_pdf(["First native fictional page", "", "Third native fictional page"]))
    job = service.enqueue_ingestion_job("partial-pdf", [path])
    result = service.run_next_ingestion_job(job["job_id"])
    assert result["state"] == "succeeded"
    file = result["files"][0]
    assert file["coverage"] == "partial_reported"
    assert file["residual_locations"] == 1
    assert file["publication"] == "ready_observed"


def test_metadata_status_missing_ledger_does_not_create_root(tmp_path):
    root = tmp_path / "absent-index"
    config = tmp_path / "local.yaml"
    config.write_text(f"mode: local\nindex: {{root: '{root}'}}\n")
    result = CliRunner().invoke(app, ["--config", str(config), "job-status"])
    assert result.exit_code == 1
    assert not root.exists()
