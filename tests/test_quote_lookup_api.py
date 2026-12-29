"""Protected quote projection over the actual native lexical and vector stores."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from test_indexed_quote import _fixture

from lightstack.cache import mark_corpus_revision
from lightstack.web.app import create_app

AUTH = {"Authorization": "Bearer fictional-quote-token"}
URL = "/api/quotes/lookup"
BASE = {"document_id": "indexed", "ready_revision": "ready:" + "0" * 32, "record_kind": "chunk", "quote": "ana"}


def _client(svc):
    return TestClient(create_app(svc), base_url="http://localhost", client=("127.0.0.1", 8877))


def test_actual_stored_only_native_projection_and_stale_refusal(app_config, tmp_path):
    app_config.server.auth_token = "fictional-quote-token"
    app_config.server.quote_lookup_enabled = True
    app_config.server.source_inventory_enabled = True
    svc, original, row, revision = _fixture(app_config, tmp_path)
    original.unlink()
    with _client(svc) as client:
        inventory = client.get("/api/sources", headers=AUTH).json()
        selected = next(r for r in inventory["sources"] if r["display_name"] == "selected.csv")
        assert selected["doc_id"] == row["doc_id"] and inventory["ready_revision"] == revision
        req = {**BASE, "document_id": selected["doc_id"], "ready_revision": inventory["ready_revision"]}
        result = client.post(URL, json=req, headers=AUTH)
        assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
        report = result.json()
        assert report["original_checked"] is False and report["ready_revision"] == revision
        hits = report["occurrences"]
        assert len(hits) == 2 and hits[1]["start_codepoint"] == hits[0]["start_codepoint"] + 2
        assert all(set(h) == {"record_id", "locator", "start_codepoint", "end_codepoint"} for h in hits)
        assert all(h["locator"]["start_row"] == 2 and h["end_codepoint"] - h["start_codepoint"] == 3 for h in hits)
        assert not any(hidden in result.text for hidden in (str(original), "selected.csv", "banana", "Policy"))
        assert client.post(URL, json={**req, "quote": "DECOY ONLY"}, headers=AUTH).json()["occurrences"] == []
        assert client.post(URL, json={**req, "ready_revision": BASE["ready_revision"]}, headers=AUTH).status_code == 409
        assert client.post(URL, json={**req, "document_id": "unknown"}, headers=AUTH).status_code == 409
        mark_corpus_revision(svc.root, ready=False)
        assert client.post(URL, json=req, headers=AUTH).status_code == 409


def test_requires_opt_in_and_bearer_even_on_loopback(app_config):
    from lightstack.service import LightStack

    app_config.server.auth_token = "fictional-quote-token"
    svc = LightStack(app_config)
    with _client(svc) as client:
        assert client.post(URL, json=BASE, headers=AUTH).status_code == 404
    svc.cfg.server.quote_lookup_enabled = True
    with _client(svc) as client:
        assert client.post(URL, json=BASE).status_code == 401
        assert client.post(URL, json=BASE, headers={**AUTH, "Origin": "https://untrusted.invalid"}).status_code == 403
    svc.cfg.server.auth_token = None
    with _client(svc) as client:
        assert client.post(URL, json=BASE).status_code == 403


@pytest.mark.parametrize("patch", [{"document_id": "not/an/id"}, {"quote": ""}, {"quote": "x" * 1025},
                                   {"record_kind": "all"}, {"ready_revision": "current"}, {"filepath": "/secret"}])
def test_rejects_bad_scope_and_input_without_echoing(app_config, patch):
    from lightstack.service import LightStack

    app_config.server.quote_lookup_enabled = True
    app_config.server.auth_token = "fictional-quote-token"
    with _client(LightStack(app_config)) as client:
        invalid = client.post(URL, json={**BASE, **patch}, headers=AUTH)
        assert invalid.status_code == 422 and invalid.json() == {"detail": "request validation failed"}
        assert client.post(URL + "?source=/secret", json=BASE, headers=AUTH).status_code == 400
