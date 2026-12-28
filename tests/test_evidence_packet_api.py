"""Recorded packet exports are operationally authenticated and turn/revision scoped."""

from __future__ import annotations

import json

from test_citation_inspection import _done, _http, _service

from lightstack.cache import mark_corpus_revision, ready_corpus_revision
from lightstack.evidence_packet import scope_fingerprint, verify_evidence_packet
from lightstack.types import Document, DocumentSegment


def _export(client, scope, refs, **kwargs):
    return client.post("/api/evidence-packet", json={"scope": scope, "refs": refs}, **kwargs)


def test_packet_exact_turn_profile_revision_and_no_live_capability(app_config):
    svc = _service(app_config)
    # The indexed source label resembles a private path but packet export must
    # not re-open that path or include the complete label.
    doc = Document("private", "/private/reports/sample.pdf", "/private/secret title", "private tungsten excerpt",
                   segments=[DocumentSegment("private tungsten excerpt", {"kind": "page", "page": 12})])
    assert svc.pipeline.index_documents([doc], with_graph=False).indexed == 1
    with _http(svc) as client:
        first = _done(client, "private")
        second = _done(client, "beta")
        before = len(svc.llm.calls)
        for turn, page in ((first, 12), (second, 7), (first, 12)):
            scope = turn["citation_scope"]
            response = _export(client, scope, ["S1"])
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["content-disposition"] == 'attachment; filename="lightstack-evidence.json"'
            packet = response.json()
            assert verify_evidence_packet(packet)
            assert packet["scope_fingerprint"] == scope_fingerprint(scope)
            assert packet["corpus_revision"] == ready_corpus_revision(svc.root)
            assert packet["evidence"][0]["locator"]["page"] == page
            assert packet["evidence"][0]["excerpt"] == turn["citations"][0]["snippet"]
            assert scope not in response.text and "/private/reports/" not in response.text
            assert "/private/secret title" not in response.text and "answer" not in packet
            assert client.get("/api/citations/" + packet["scope_fingerprint"] + "/S1").status_code == 404
            assert _export(client, packet["scope_fingerprint"], ["S1"]).status_code == 422
        assert len(svc.llm.calls) == before
        assert _export(client, first["citation_scope"], ["S99"]).status_code == 404
        assert _export(client, first["citation_scope"], ["S1", "S1"]).status_code == 422
        assert client.post("/api/evidence-packet", json={
            "scope": first["citation_scope"], "refs": ["S1"], "answer": "invented",
        }).status_code == 422


def test_recorded_profile_is_immutable_after_config_change_and_stale_revision_rejected(app_config):
    svc = _service(app_config)
    with _http(svc) as client:
        first = _done(client, "alpha")
        before = _export(client, first["citation_scope"], ["S1"]).json()
        svc.cfg.rerank.model = "changed-config"
        old = _export(client, first["citation_scope"], ["S1"]).json()
        assert old == before
        second = _done(client, "alpha")
        new = _export(client, second["citation_scope"], ["S1"]).json()
        assert new["recorded_profile_digest"] != old["recorded_profile_digest"]
        mark_corpus_revision(svc.root, ready=False)
        assert _export(client, first["citation_scope"], ["S1"]).status_code == 410
        assert _export(client, first["citation_scope"], ["S1"]).status_code == 404
        assert _export(client, "0"*32, ["S1"]).status_code == 404


def test_packet_requires_auth_and_expires_without_source_or_model_calls(app_config, monkeypatch):
    svc = _service(app_config)
    svc.cfg.server.auth_token = "fixture"
    auth = {"Authorization": "Bearer fixture"}
    monkeypatch.setattr("lightstack.citation_inspection.monotonic", lambda: 10)
    with _http(svc) as client:
        response = client.post("/api/query", json={
            "question": "alpha", "mode": "lexical", "inspect_citations": True, "use_cache": False,
        }, headers=auth)
        done = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")][-1]
        scope = done["citation_scope"]
        assert _export(client, scope, ["S1"]).status_code == 401
        assert _export(client, scope, ["S1"], headers=auth).status_code == 200
        monkeypatch.setattr("lightstack.citation_inspection.monotonic", lambda: 1811)
        assert _export(client, scope, ["S1"], headers=auth).status_code == 404
