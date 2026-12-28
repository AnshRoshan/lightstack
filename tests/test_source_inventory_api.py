"""Opt-in authenticated inventory API and exact indexed ID selection."""

import hashlib
import json

import pytest
from conftest import FakeEmbeddings, FakeLLM
from fastapi.testclient import TestClient

from lightstack.cache import mark_corpus_revision
from lightstack.service import LightStack
from lightstack.web.app import create_app

_AUTH = {"Authorization": "Bearer inventory-token"}


def _service(app_config, *, enabled=False, auth=True):
    app_config.server.source_inventory_enabled = enabled
    if auth:
        app_config.server.auth_token = "inventory-token"
    app_config.agent.evidence_grading = False
    app_config.rerank.provider = "none"
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "The selected indexed record [S1]."}])
    return svc


def _client(svc, *, peer="127.0.0.1"):
    return TestClient(create_app(svc), base_url="http://localhost", client=(peer, 50000))


def test_default_inventory_disabled_and_no_path_access(app_config, monkeypatch):
    svc = _service(app_config)
    monkeypatch.setattr(svc, "source_inventory", lambda: pytest.fail("disabled endpoint read inventory"))
    with _client(svc) as client:
        assert client.get("/api/sources").status_code == 401
        response = client.get("/api/sources", headers=_AUTH)
        assert response.status_code == 404
        assert response.headers["cache-control"] == "no-store"


def test_inventory_requires_token_or_direct_loopback_and_origin(app_config):
    svc = _service(app_config, enabled=True)
    mark_corpus_revision(svc.root, ready=True)
    with _client(svc) as client:
        assert client.get("/api/sources").status_code == 401
        assert client.get("/api/sources", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/api/sources", headers={**_AUTH, "Origin": "https://untrusted.invalid"}).status_code == 403
        assert client.get("/api/sources", headers=_AUTH).status_code == 200
    svc.cfg.server.auth_token = None
    with _client(svc, peer="203.0.113.7") as client:
        assert client.get("/api/sources").status_code == 403
    with _client(svc) as client:
        assert client.get("/api/sources").status_code == 200


def test_inventory_rejects_path_parameters_before_service_read(app_config, monkeypatch):
    svc = _service(app_config, enabled=True)
    monkeypatch.setattr(svc, "source_inventory", lambda: pytest.fail("path parameter must not read anything"))
    with _client(svc) as client:
        result = client.get("/api/sources", params={"path": "/private/host/secret"}, headers=_AUTH)
        assert result.status_code == 400 and "secret" not in result.text
        assert result.headers["cache-control"] == "no-store"


def test_actual_inventory_receipt_presence_without_source_or_digest_and_opaque_filter(app_config, tmp_path, monkeypatch):
    app_config.index.capture_source_receipts = True
    svc = _service(app_config, enabled=True)
    source = tmp_path / "private-source-folder" / "selected.md"
    source.parent.mkdir()
    data = b"Unique selected record for the authorization fixture."
    source.write_bytes(data)
    other = tmp_path / "other.md"
    other.write_text("Alternative record that must remain excluded.", encoding="utf-8")
    stats = svc.ingest([source, other], with_graph=False)
    assert stats.indexed == 2 and stats.failed == 0
    manifest = [json.loads(line) for line in (svc.root / "manifest.jsonl").read_text().splitlines()]
    selected = next(row for row in manifest if row["path"] == str(source))
    assert selected["source_receipt"]["sha256"] == hashlib.sha256(data).hexdigest()
    source.unlink()

    # Inventory reads only fixed publication files, not models or original paths.
    with monkeypatch.context() as patch:
        patch.setattr(LightStack, "embeddings", property(lambda _: pytest.fail("inventory must not load embeddings")))
        patch.setattr(LightStack, "llm", property(lambda _: pytest.fail("inventory must not load LLM")))
        with _client(svc) as client:
            result = client.get("/api/sources", headers=_AUTH)
            assert result.status_code == 200
            assert result.headers["cache-control"] == "no-store"
            report = result.json()
            row = next(r for r in report["sources"] if r["doc_id"] == selected["doc_id"])
            assert row["display_name"] == "selected.md" and row["source_receipt"] == "recorded"
            for hidden in (str(source.parent), selected["source_receipt"]["sha256"],
                           selected["embedding_profile"], selected["hash"], selected["profile"]):
                assert hidden not in result.text

    with _client(svc) as client:
        response = client.post("/api/query", headers=_AUTH, json={
            "question": "record", "mode": "lexical", "use_cache": False,
            "metadata_filter": {"doc_ids": [row["doc_id"]]},
        })
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
    done = next(event for event in events if event["type"] == "done")
    assert done.get("error") is None and done["citations"]
    assert all(citation["source"] == str(source) for citation in done["citations"])


def test_dirty_legacy_busy_and_malformed_states_are_fixed_errors(app_config):
    svc = _service(app_config, enabled=True)
    root = svc.root
    mark_corpus_revision(root, ready=True)
    with _client(svc) as client:
        with svc._operation(write=True):
            response = client.get("/api/sources", headers=_AUTH)
            assert response.status_code == 409 and "busy" in response.text
        mark_corpus_revision(root, ready=False)
        response = client.get("/api/sources", headers=_AUTH)
        assert response.status_code == 409 and "readiness" in response.text
        (root / "cache-revision").unlink()
        (root / "manifest.jsonl").write_text('{"path":"/private/legacy","doc_id":"opaque","chunks":1}\n')
        response = client.get("/api/sources", headers=_AUTH)
        assert response.status_code == 409 and "/private/legacy" not in response.text
        mark_corpus_revision(root, ready=True)
        (root / "manifest.jsonl").write_text('{"path":"/private/malformed","doc_id":"opaque","chunks":NaN}\n')
        response = client.get("/api/sources", headers=_AUTH)
        assert response.status_code == 409 and "/private/malformed" not in response.text
        assert response.headers["cache-control"] == "no-store"


def test_only_read_route_no_delete_or_repair(app_config):
    svc = _service(app_config, enabled=True)
    mark_corpus_revision(svc.root, ready=True)
    with _client(svc) as client:
        assert client.post("/api/sources", headers=_AUTH, json={}).status_code == 405
        assert client.delete("/api/sources", headers=_AUTH).status_code == 405
    assert svc.source_inventory()["source_count"] == 0
