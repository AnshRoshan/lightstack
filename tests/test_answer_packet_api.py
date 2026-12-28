"""Full answer packet opt-in is per-turn, separate from excerpt inspection/export."""

from __future__ import annotations

import json

from conftest import FakeLLM
from test_citation_inspection import _http, _service

from lightstack.answer_packet import MAX_RECORDED_ANSWER_CHARS, verify_answer_packet
from lightstack.cache import mark_corpus_revision
from lightstack.evidence_packet import verify_evidence_packet


def _query(client, *, record=False):
    response = client.post("/api/query", json={
        "question": "evidence", "mode": "lexical", "top_k": 2,
        "inspect_citations": True, "use_cache": False,
        **({"record_answer_packet": True} if record else {}),
    })
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")][-1]


def _packet(client, scope, refs, *, include=False):
    return client.post("/api/evidence-packet", json={
        "scope": scope, "refs": refs, **({"include_answer": True} if include else {}),
    })


def test_default_does_not_retain_answer_and_excerpt_export_remains_v1(app_config):
    app_config.generation.trace_enabled = False
    svc = _service(app_config)
    svc._llm = FakeLLM([{"content": "Exact terminal answer [S1] [S2]."}])
    with _http(svc) as client:
        done = _query(client)
        scope = done["citation_scope"]
        refs = [citation["ref_id"] for citation in done["citations"]]
        assert len(refs) == 2
        stored = svc._citation_snapshots._turns[scope]
        assert stored[-1] is None
        assert b"Exact terminal answer" not in stored[-2]
        assert not (svc.root / "traces").exists()
        ordinary = _packet(client, scope, refs).json()
        assert verify_evidence_packet(ordinary) and "answer" not in ordinary
        requested = _packet(client, scope, refs, include=True).json()
        assert verify_answer_packet(requested) and not requested["answer_included"]
        assert requested["answer_status"] == "answer_not_recorded" and "answer" not in requested


def test_exact_recorded_terminal_answer_requires_separate_export_opt_in_and_complete_snapshot(app_config):
    app_config.generation.trace_enabled = False
    svc = _service(app_config)
    svc._llm = FakeLLM([{"content": "Exact terminal answer [S1] [S2]."}])
    with _http(svc) as client:
        done = _query(client, record=True)
        scope = done["citation_scope"]
        refs = [citation["ref_id"] for citation in done["citations"]]
        assert len(refs) == 2
        before = len(svc.llm.calls)
        stored = svc._citation_snapshots._turns[scope]
        assert json.loads(stored[-1])["text"] == done["answer"]
        assert not (svc.root / "traces").exists()
        assert verify_evidence_packet(_packet(client, scope, refs).json())
        subset = _packet(client, scope, [refs[0]], include=True).json()
        assert verify_answer_packet(subset) and not subset["answer_included"]
        assert subset["answer_status"] == "selected_refs_incomplete" and "answer" not in subset
        full = _packet(client, scope, refs[::-1], include=True).json()
        assert verify_answer_packet(full) and full["answer_included"]
        assert full["answer"] == done["answer"] and full["recorded_citation_count"] == 2
        assert scope not in json.dumps(full)
        assert len(svc.llm.calls) == before
        mark_corpus_revision(svc.root, ready=False)
        assert _packet(client, scope, refs, include=True).status_code == 410


def test_oversized_answer_is_never_retained_whole_or_truncated(app_config):
    app_config.generation.trace_enabled = False
    svc = _service(app_config)
    answer = "x" * MAX_RECORDED_ANSWER_CHARS + " [S1]."
    svc._llm = FakeLLM([{"content": answer}])
    with _http(svc) as client:
        done = _query(client, record=True)
        assert done["answer"] == answer
        scope = done["citation_scope"]
        refs = [citation["ref_id"] for citation in done["citations"]]
        retained = json.loads(svc._citation_snapshots._turns[scope][-1])
        assert retained == {"text": None, "status": "answer_over_bound"}
        packet = _packet(client, scope, refs, include=True).json()
        assert verify_answer_packet(packet) and "answer" not in packet
        assert packet["answer_status"] == "answer_over_bound"


def test_record_and_export_flags_are_strict_and_no_client_answer_accepted(app_config):
    svc = _service(app_config)
    with _http(svc) as client:
        base = {"question": "evidence", "mode": "lexical"}
        assert client.post("/api/query", json={**base, "record_answer_packet": True}).status_code == 422
        assert client.post("/api/query", json={
            **base, "inspect_citations": True, "record_answer_packet": "true",
        }).status_code == 422
        done = _query(client, record=True)
        scope = done["citation_scope"]
        assert client.post("/api/evidence-packet", json={
            "scope": scope, "refs": ["S1"], "include_answer": "true",
        }).status_code == 422
        assert client.post("/api/evidence-packet", json={
            "scope": scope, "refs": ["S1"], "include_answer": True, "answer": "client text",
        }).status_code == 422
