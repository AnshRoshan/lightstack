"""Recorded local ledger status is explicit, bounded, authenticated and read-only."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from lightstack.ingestion_job_status import project_recorded_jobs
from lightstack.ingestion_jobs import FileCommitResult, IngestionJobLedger, SelectedSource
from lightstack.service import LightStack
from lightstack.source_reconciliation import SourceByteReceipt
from lightstack.web.app import create_app

_TEST_TOKEN = "recorded-job-test-token"
_AUTH = {"Authorization": f"Bearer {_TEST_TOKEN}"}


def _service(app_config, *, enabled=True, token=_TEST_TOKEN):
    app_config.server.ingestion_job_status_enabled = enabled
    app_config.server.auth_token = token
    app_config.generation.trace_enabled = False
    return LightStack(app_config)


def _client(service):
    return TestClient(create_app(service), base_url="http://localhost", client=("127.0.0.1", 50000))


def _files(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_recorded_job_api_private_read_only_dirty_scope(app_config, tmp_path):
    svc = _service(app_config)
    source = SelectedSource(str(tmp_path / "private-source.txt"), SourceByteReceipt(12, "b" * 64))
    profile = "a" * 64
    with IngestionJobLedger(svc.root) as ledger:
        jid = ledger.enqueue("private-request", [source], profile_digest=profile)["job_id"]
        ledger.start_file(jid, 0, observed=source, current_profile_digest=profile)
        ledger.finish_file(jid, 0, FileCommitResult(False, publication="dirty_observed", error_code="provider_error"))
    (svc.root / "cache-revision").write_text("dirty:" + "d" * 32)
    before = _files(svc.root)
    with _client(svc) as client:
        assert client.get("/api/ingestion-jobs").status_code == 401
        assert client.get("/api/ingestion-jobs", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/api/ingestion-jobs", headers={**_AUTH, "Origin": "https://evil.invalid"}).status_code == 403
        assert client.get("/api/ingestion-jobs?path=../private", headers=_AUTH).status_code == 400
        result = client.get("/api/ingestion-jobs", headers=_AUTH)
        assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
        report = result.json()
        assert report["jobs"] == [{
            "job_id": jid, "recorded_state": "failed", "publication_review_pending": True,
            "progress": {"total": 1, "terminal": 1, "queued": 0, "running": 0, "succeeded": 0,
                         "failed": 1, "interrupted": 0, "cancelled": 0},
        }]
        assert report["counts"]["publication_reviews_pending"] == 1
        assert report["current_index_ready"] is None and report["executor_liveness_verified"] is False
        assert all(secret not in json.dumps(report) for secret in ("private-source", "private-request", profile, "b" * 64, "provider_error"))
        assert client.post("/api/ingestion-jobs", headers=_AUTH, json={}).status_code == 405
        query = client.post("/api/query", headers=_AUTH, json={"question": "record", "mode": "lexical"})
        assert query.status_code == 200 and "corpus_recovery_required" in query.text
    assert _files(svc.root) == before
    assert not (tmp_path / "private-source.txt").exists()


@pytest.mark.parametrize(("enabled", "token", "expected"), [(False, _TEST_TOKEN, 404), (True, None, 403)])
def test_disabled_or_tokenless_even_on_loopback(app_config, enabled, token, expected):
    svc = _service(app_config, enabled=enabled, token=token)
    before = _files(svc.root)
    with _client(svc) as client:
        assert client.get("/api/ingestion-jobs", headers=_AUTH if token else {}).status_code == expected
    assert _files(svc.root) == before


def test_missing_ledger_unavailable_without_creation(app_config):
    svc = _service(app_config)
    before = _files(svc.root)
    with _client(svc) as client:
        result = client.get("/api/ingestion-jobs", headers=_AUTH)
        assert result.status_code == 409 and result.headers["cache-control"] == "no-store"
        assert str(svc.root) not in result.text
    assert _files(svc.root) == before


def test_one_concurrent_observation_bounded_and_slot_released(app_config, monkeypatch):
    from lightstack import ingestion_jobs

    svc = _service(app_config)
    entered, release = Event(), Event()
    observations = []

    def slow(_root):
        observations.append(True)
        entered.set()
        assert release.wait(5)
        return project_recorded_jobs([], [])

    monkeypatch.setattr(ingestion_jobs, "read_redacted_ingestion_jobs", slow)
    with _client(svc) as client, ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.get, "/api/ingestion-jobs", headers=_AUTH)
        try:
            assert entered.wait(5)
            assert client.get("/api/ingestion-jobs", headers=_AUTH).status_code == 409
        finally:
            release.set()
        assert future.result(timeout=5).status_code == 200
        assert client.get("/api/ingestion-jobs", headers=_AUTH).status_code == 200
    assert len(observations) == 2
