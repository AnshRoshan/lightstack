"""Authenticated read-only Studio collection picker and explicit scoped query."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeEmbeddings, FakeLLM
from fastapi.testclient import TestClient

from lightstack.document_collections import COLLECTIONS_FILE, CollectionUnavailable
from lightstack.service import LightStack
from lightstack.web.app import create_app

_TEST_TOKEN = "collection-test-token"
_AUTH = {"Authorization": f"Bearer {_TEST_TOKEN}"}


def _service(app_config, tmp_path, *, picker=True, collections=True, token=_TEST_TOKEN):
    app_config.index.document_collections_enabled = collections
    app_config.server.collection_picker_enabled = picker
    app_config.server.auth_token = token
    app_config.agent.query_intelligence = False
    app_config.agent.evidence_grading = False
    app_config.generation.verify_answers = False
    app_config.generation.trace_enabled = False
    app_config.rerank.provider = "none"
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "Scoped record [S1]."}] * 6)
    selected = tmp_path / "selected.md"
    outside = tmp_path / "outside.md"
    selected.write_text("Shared record from selected document.", encoding="utf-8")
    outside.write_text("Shared record from outside collection.", encoding="utf-8")
    assert svc.ingest([selected, outside], with_graph=False).indexed == 2
    ids = {row["display_name"]: row["doc_id"] for row in svc.source_inventory()["sources"]}
    return svc, ids, selected, outside


def _client(svc, peer="127.0.0.1"):
    return TestClient(create_app(svc), base_url="http://localhost", client=(peer, 50000))


def _events(response):
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"]


def _request(definition, **kwargs):
    return {"question": "record", "mode": "lexical",
            "collection_id": definition["collection_id"],
            "collection_version": definition["version"], **kwargs}


def _files(root: Path):
    return {path.name: path.read_bytes() for path in root.glob(COLLECTIONS_FILE + "*")}


def test_picker_explicit_auth_no_store_no_init_minimal_projection(app_config, tmp_path):
    svc, ids, _, _ = _service(app_config, tmp_path)
    with _client(svc) as client:
        assert client.get("/api/collections").status_code == 401
        assert client.get("/api/collections", headers={**_AUTH, "Origin": "https://evil.invalid"}).status_code == 403
        assert client.get("/api/collections?source=../private", headers=_AUTH).status_code == 400
        empty = client.get("/api/collections", headers=_AUTH)
        assert empty.status_code == 200 and empty.headers["cache-control"] == "no-store"
        assert empty.json()["collections"] == [] and not _files(svc.root)
        assert not svc._llm.calls
        definition = svc.create_collection("Review scope", [ids["selected.md"]])
        before = _files(svc.root)
        result = client.get("/api/collections", headers=_AUTH)
        assert result.status_code == 200
        assert result.json() == {
            "scope": "local_collection_manifest_only_not_acl", "collection_count": 1,
            "collections": [{
                "collection_id": definition["collection_id"], "version": 1, "name": "Review scope",
                "source_count": 1, "missing_source_count": 0, "membership_status": "manifest_ready",
            }],
        }
        assert ids["selected.md"] not in result.text and str(tmp_path) not in result.text
        assert _files(svc.root) == before
        assert not svc._llm.calls


@pytest.mark.parametrize("picker,collections,token", [
    (False, True, "collection-test-token"), (True, False, "collection-test-token"), (True, True, None),
])
def test_picker_and_query_disabled_or_missing_bearer_even_loopback(app_config, tmp_path, picker, collections, token):
    svc, _, _, _ = _service(app_config, tmp_path, picker=picker, collections=collections, token=token)
    headers = _AUTH if token else {}
    with _client(svc) as client:
        assert client.get("/api/collections", headers=headers).status_code == 404
        result = client.post("/api/query", headers=headers, json=_request({
            "collection_id": "col_" + "a" * 32, "version": 1,
        }))
        assert result.status_code == 404
        assert not svc._llm.calls and not _files(svc.root)


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_api_sends_only_exact_current_scope_with_no_cache_history_or_graph(app_config, tmp_path, monkeypatch, mode):
    svc, ids, selected, outside = _service(app_config, tmp_path)
    definition = svc.create_collection("Review scope", [ids["selected.md"]])
    svc.cfg.cache.enabled = svc.cfg.cache.evidence_enabled = True

    def forbidden(*args, **kwargs):
        pytest.fail("collection query must not access unscoped cache/history/graph")

    monkeypatch.setattr(LightStack, "memory", property(forbidden))
    monkeypatch.setattr(LightStack, "recall", property(forbidden))
    monkeypatch.setattr(LightStack, "cache", property(forbidden))
    monkeypatch.setattr(LightStack, "graph", property(forbidden))
    monkeypatch.setattr(svc, "_get_evidence_cache", forbidden)
    with _client(svc) as client:
        r = client.post("/api/query", headers=_AUTH, json=_request(definition, mode=mode, use_cache=True))
        events = _events(r)
        assert events[-1]["type"] == "done" and not events[-1]["error"]
        assert events[-1]["citations"]
        assert {row["source"] for row in events[-1]["citations"]} == {str(selected)}
        assert all(row["source"] != str(outside) for row in events[-1]["citations"])


def test_request_contract_fails_before_retrieval_and_no_default_scope(app_config, tmp_path):
    svc, ids, _, _ = _service(app_config, tmp_path)
    definition = svc.create_collection("Review scope", [ids["selected.md"]])
    valid = _request(definition)
    bad = [
        {key: value for key, value in valid.items() if key != "collection_version"},
        {key: value for key, value in valid.items() if key != "collection_id"},
        {**valid, "collection_version": True}, {**valid, "collection_version": "1"},
        {**valid, "collection_version": 0}, {**valid, "collection_version": 2_147_483_648},
        {**valid, "collection_id": "../private"},
        {**valid, "collection_id": None, "collection_version": None},
        {**valid, "mode": "auto"}, {**valid, "mode": "agentic"}, {**valid, "mode": "graph"},
        {**valid, "mode": "sql"}, {**valid, "session_id": "history"},
        {**valid, "metadata_filter": {"doc_ids": [ids["outside.md"]]}},
        {**valid, "unknown_scope": "other"},
    ]
    with _client(svc) as client:
        for payload in bad:
            response = client.post("/api/query", headers=_AUTH, json=payload)
            assert response.status_code == 422, payload
        assert client.post("/api/query", json=valid).status_code == 401
        assert not svc._llm.calls
        # Existing ordinary query is unchanged and intentionally unscoped.
        response = client.post("/api/query", headers=_AUTH, json={"question": "record", "mode": "lexical"})
        assert _events(response)[-1]["type"] == "done"


def test_version_stale_native_mismatch_and_missing_scope_never_broaden(app_config, tmp_path):
    svc, ids, _, _ = _service(app_config, tmp_path)
    old = svc.create_collection("Review scope", [ids["selected.md"]])
    current = svc.update_collection(old["collection_id"], old["version"], name="Current scope", doc_ids=[ids["outside.md"]])
    with _client(svc) as client:
        def refused(definition):
            events = _events(client.post("/api/query", headers=_AUTH, json=_request(definition)))
            assert len(events) == 1
            assert events[0]["type"] == "error" and events[0]["code"] == "collection_scope_unavailable"
            assert str(tmp_path) not in events[0]["message"]
        refused(old)
        assert client.get("/api/collections", headers=_AUTH).json()["collections"][0]["version"] == 2
        svc.vector.delete_doc(ids["outside.md"])
        # Listing is manifest-only, never a claim that native stores agree.
        assert client.get("/api/collections", headers=_AUTH).json()["collections"][0]["membership_status"] == "manifest_ready"
        refused(current)
        svc.reset()
        assert client.get("/api/collections", headers=_AUTH).json()["collections"][0]["membership_status"] == "stale"
        refused(current)
        assert not svc._llm.calls


def test_picker_rejects_busy_and_unsupported_storage_without_side_effects(app_config, tmp_path):
    svc, ids, _, _ = _service(app_config, tmp_path)
    svc.create_collection("Review scope", [ids["selected.md"]])
    path = svc.root / COLLECTIONS_FILE
    with _client(svc) as client:
        with svc._operation(write=True):
            assert client.get("/api/collections", headers=_AUTH).status_code == 409
        good = path.read_bytes()
        for suffix in ("-wal", "-journal", "-shm"):
            sidecar = path.with_name(path.name + suffix)
            sidecar.write_bytes(b"possible interrupted transaction")
            before = _files(svc.root)
            assert client.get("/api/collections", headers=_AUTH).status_code == 409
            assert _files(svc.root) == before
            sidecar.unlink()
        path.write_bytes(good[:18] + b"\x02\x02" + good[20:])
        before = _files(svc.root)
        assert client.get("/api/collections", headers=_AUTH).status_code == 409
        assert _files(svc.root) == before
        path.write_bytes(good)
        assert client.get("/api/collections", headers=_AUTH).status_code == 200
        assert _files(svc.root) == {COLLECTIONS_FILE: good}
        path.unlink()
        dangling = path.with_name(path.name + "-shm")
        dangling.symlink_to(tmp_path / "no-such-file")
        with pytest.raises(CollectionUnavailable):
            svc.list_collections()
        assert dangling.is_symlink() and not path.exists()
