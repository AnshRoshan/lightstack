"""Real HTTP staging and explicit local indexing without external providers."""

from __future__ import annotations

import json
from unittest.mock import Mock

from conftest import FakeEmbeddings, FakeLLM
from fastapi.testclient import TestClient

from lightstack.service import LightStack
from lightstack.web.app import create_app


def _service(cfg, *, enabled=True, offline=True):
    cfg.server.uploads_enabled = enabled
    cfg.server.upload_max_file_bytes = 128
    cfg.server.upload_max_total_bytes = 256
    cfg.server.upload_max_files = 3
    cfg.runtime.offline = offline
    cfg.rerank.provider = "none"
    cfg.agent.recall_enabled = False
    cfg.agent.evidence_grading = False
    svc = LightStack(cfg)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "Fixture [S1]."}])
    return svc


def _client(svc):
    return TestClient(create_app(svc), base_url="http://localhost", client=("127.0.0.1", 50000))


def _upload(client, name, payload, **kwargs):
    return client.post("/api/uploads", params={"filename": name}, content=payload, headers={
        "Content-Type": "application/octet-stream", **kwargs,
    })


def _index(client, ids):
    return client.post("/api/uploads/index", json={"upload_ids": ids})


def test_disabled_by_default_has_no_staging_directory_or_body_action(app_config):
    svc = _service(app_config, enabled=False)
    with _client(svc) as client:
        assert client.get("/api/uploads").json()["available"] is False
        assert _upload(client, "file.txt", b"x").status_code == 404
        assert _index(client, ["a" * 32]).status_code == 404
        assert not (svc.root / ".studio-uploads").exists()


def test_explicit_index_deduplicates_identical_files_and_hides_staging_paths(app_config):
    svc = _service(app_config)
    with _client(svc) as client:
        status = client.get("/api/uploads").json()
        assert status["available"] and status["index_allowed"]
        response = _upload(client, "sample.txt", b"local fixture tungsten record")
        first = response.json()
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert set(first) == {"upload_id", "filename", "bytes"}
        second = _upload(client, "sample.txt", b"local fixture tungsten record").json()
        assert first["upload_id"] != second["upload_id"]
        assert svc._pipeline is None and not (svc.root / "manifest.jsonl").exists()
        assert len(client.get("/api/uploads").json()["uploads"]) == 2
        # The older server-local path API cannot bypass the staged lease.
        stage = svc.root / ".studio-uploads" / first["upload_id"] / "sample.txt"
        assert client.post("/api/index", json={"paths": [str(stage)]}).status_code == 400
        result = _index(client, [first["upload_id"], second["upload_id"]]).json()
        assert result["ok"] and result["indexed"] == 1 and result["skipped"] == 1
        assert client.get("/api/uploads").json()["uploads"] == []
        manifest = (svc.root / "manifest.jsonl").read_text()
        assert str(svc.root) not in manifest and "upload:" in manifest
        response = client.post("/api/query", json={"question": "tungsten", "mode": "lexical", "use_cache": False})
        done = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")][-1]
        assert done["citations"][0]["source"].startswith("upload:")
        assert done["citations"][0]["source"].endswith("/sample.txt")
    assert not (svc.root / ".studio-uploads").exists()


def test_nonoffline_staging_remains_available_but_index_is_refused(app_config):
    svc = _service(app_config, offline=False)
    with _client(svc) as client:
        status = client.get("/api/uploads").json()
        assert status["available"] and not status["index_allowed"]
        upload = _upload(client, "sample.txt", b"local").json()
        assert _index(client, [upload["upload_id"]]).status_code == 409
        assert svc._pipeline is None
        response = client.post("/api/uploads/discard", json={"upload_id": upload["upload_id"]})
        assert response.json() == {"ok": True}


def test_auth_limits_and_invalid_paths_before_processing(app_config):
    svc = _service(app_config)
    svc.cfg.server.auth_token = "fixture"
    auth = {"Authorization": "Bearer fixture"}
    with _client(svc) as client:
        assert _upload(client, "sample.txt", b"x").status_code == 401
        assert _upload(client, "../secret.pdf", b"x", **auth).status_code == 400
        assert _upload(client, "file.exe", b"x", **auth).status_code == 415
        assert _upload(client, "sample.txt", b"x" * 129, **auth).status_code == 413
        response = client.post("/api/uploads", params={"filename":"sample.txt"}, json={"data": "x"}, headers=auth)
        assert response.status_code == 415
        assert client.post("/api/uploads/index", json={"upload_ids": ["../private"]}, headers=auth).status_code == 422
        assert client.post(
            "/api/uploads/index", json={"upload_ids": ["a" * 32], "paths": ["/not-an-upload"]}, headers=auth,
        ).status_code == 422
        assert _upload(client, "sample.txt", iter([b"x" * 64, b"y" * 65]), **auth).status_code == 413
        assert client.get("/api/uploads", headers=auth).json()["uploads"] == []


def test_failed_parse_and_busy_index_leave_stage_unconsumed_and_corpus_untouched(app_config):
    svc = _service(app_config)
    with _client(svc) as client:
        valid = _upload(client, "sample.txt", b"fixture").json()
        invalid = _upload(client, "invalid.pdf", b"not a PDF").json()
        tokens = [valid["upload_id"], invalid["upload_id"]]
        with svc._operation():
            assert _index(client, tokens).status_code == 409
        result = _index(client, tokens)
        assert result.status_code == 200 and not result.json()["ok"]
        assert len(client.get("/api/uploads").json()["uploads"]) == 2
        assert not (svc.root / "manifest.jsonl").exists()
        assert client.post("/api/uploads/discard", json={"upload_id": invalid["upload_id"]}).status_code == 200
        assert _index(client, [valid["upload_id"]]).json()["ok"]


def test_upload_uses_configured_local_ocr_options_without_changing_stage(app_config, monkeypatch):
    from lightstack.ingestion import parsers

    app_config.ocr.enabled = True
    original = parsers.parse_file
    seen = []

    def parse(path, **kwargs):
        seen.append(kwargs)
        return original(path, **kwargs)

    monkeypatch.setattr(parsers, "parse_file", parse)
    svc = _service(app_config)
    with _client(svc) as client:
        staged = _upload(client, "fixture.txt", b"local fixture").json()
        assert not seen
        assert _index(client, [staged["upload_id"]]).json()["ok"]
        assert seen[0]["offline"] is True
        assert seen[0]["ocr_options"] == app_config.ocr.options()


def test_preview_is_nonmutating_and_optional_exact_binding_fences_index(app_config, monkeypatch):
    svc = _service(app_config)
    svc._embeddings.embed = Mock(wraps=svc._embeddings.embed)
    with _client(svc) as client:
        staged = _upload(client, "fixture.csv", b"name,value\nfirst,10\n").json()
        upload_id = staged["upload_id"]
        preview = client.post("/api/uploads/preview", json={"upload_id": upload_id})
        assert preview.status_code == 200 and preview.headers["cache-control"] == "no-store"
        result = preview.json()
        assert result["indexed"] is False and result["located_chunks"] == 2
        assert result["samples"][1]["locator"]["start_row"] == 2
        assert str(svc.root) not in repr(result)
        assert svc._pipeline is None and not (svc.root / "manifest.jsonl").exists()
        svc._embeddings.embed.assert_not_called()
        assert not svc.llm.calls
        assert client.get("/api/uploads").json()["uploads"] == [staged]
        receipt = result["preview_binding"]
        request = {"upload_ids": [upload_id], "preview_bindings": {upload_id: receipt}}
        original_size = svc.cfg.chunking.size
        svc.cfg.chunking.size = original_size + 4
        assert client.post("/api/uploads/index", json=request).status_code == 409
        assert not (svc.root / "manifest.jsonl").exists()
        svc.cfg.chunking.size = original_size
        from lightstack.web import upload_preview

        original_parse = upload_preview.parse_upload_document

        def changed(*args, **kwargs):
            doc = original_parse(*args, **kwargs)
            doc.segments[1].text = "different extraction"
            return doc

        with monkeypatch.context() as patch:
            patch.setattr(upload_preview, "parse_upload_document", changed)
            assert client.post("/api/uploads/index", json=request).status_code == 409
        assert not (svc.root / "manifest.jsonl").exists()
        assert client.get("/api/uploads").json()["uploads"] == [staged]
        assert client.post("/api/uploads/index", json=request).json()["ok"]
        assert client.post("/api/uploads/preview", json={"upload_id": upload_id}).status_code == 404


def test_preview_obeys_auth_and_offline_policy(app_config):
    svc = _service(app_config, offline=False)
    svc.cfg.server.auth_token = "fixture"
    auth = {"Authorization": "Bearer fixture"}
    with _client(svc) as client:
        staged = _upload(client, "sample.txt", b"local", **auth).json()
        assert client.post("/api/uploads/preview", json={"upload_id": staged["upload_id"]}).status_code == 401
        assert client.post("/api/uploads/preview", json={"upload_id": staged["upload_id"]}, headers=auth).status_code == 409
        assert svc._pipeline is None


def test_busy_preview_limit_rejects_before_parsing_or_consuming(app_config, monkeypatch):
    from lightstack.web import app as web_app

    slots = Mock()
    slots.acquire.return_value = False
    monkeypatch.setattr(web_app, "BoundedSemaphore", lambda _: slots)
    svc = _service(app_config)
    with _client(svc) as client:
        staged = _upload(client, "sample.txt", b"local").json()
        assert client.post("/api/uploads/preview", json={"upload_id": staged["upload_id"]}).status_code == 409
        slots.acquire.assert_called_once_with(blocking=False)
        slots.release.assert_not_called()
        assert svc._pipeline is None
        assert client.get("/api/uploads").json()["uploads"] == [staged]
