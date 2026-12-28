"""A partial native generation is not eligible to answer a query."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from lightstack.cache import mark_corpus_revision
from lightstack.errors import LightStackError
from lightstack.publication_guard import CorpusPublicationGuard, CorpusRecoveryRequired
from lightstack.service import ALL_MODES, LightStack

READY = "ready:" + "a" * 32
ROW = {"path": "fictional.md", "doc_id": "fictional", "chunks": 2}


@pytest.mark.parametrize("mode", sorted(ALL_MODES))
@pytest.mark.parametrize("state", ["dirty", "invalid", "pending", "legacy-pending"])
def test_every_corpus_mode_refuses_before_provider_or_store(app_config, mode, state):
    service = LightStack(app_config)
    marker, manifest = service.root / "cache-revision", service.root / "manifest.jsonl"
    if state == "dirty":
        mark_corpus_revision(service.root, ready=False)
    elif state == "invalid":
        marker.write_text("legacy")
    elif state == "pending":
        marker.write_text(READY)
        manifest.write_text(json.dumps({**ROW, "pending": True}))
    else:
        manifest.write_text(json.dumps({**ROW, "pending": True}))
    service._lexical = Mock()
    service._vector = Mock()
    service._llm = Mock()
    service._embeddings = Mock()
    events = list(service.stream_query("query", mode=mode))
    assert [event["type"] for event in events] == ["error", "done"]
    assert events[-1]["error_code"] == "corpus_recovery_required"
    assert not events[-1]["answer"] and not events[-1]["citations"]
    assert not any(component.mock_calls for component in (service._lexical, service._vector, service._llm, service._embeddings))


@pytest.mark.parametrize("bad", [
    b'{"path":"a","doc_id":"d","chunks":1,"pending":"false"}',
    b'{"path":"a","doc_id":"d","chunks":1,"pending":false,"pending":false}',
    b'{"path":"a","doc_id":"d","chunks":1,"retired_ids":["old"]}',
    b'{"path":"a","doc_id":"d","chunks":true}',
    b'{"path":"a","doc_id":"d","chunks":1}\n{"path":"b","doc_id":"d","chunks":1}',
    b'not json',
])
def test_invalid_journal_never_admits(tmp_path, bad):
    (tmp_path / "cache-revision").write_text(READY)
    (tmp_path / "manifest.jsonl").write_bytes(bad)
    with pytest.raises(CorpusRecoveryRequired):
        CorpusPublicationGuard(tmp_path).require()


def test_positive_cache_rechecks_marker_and_manifest_identity(tmp_path):
    marker, manifest = tmp_path / "cache-revision", tmp_path / "manifest.jsonl"
    guard = CorpusPublicationGuard(tmp_path)
    guard.require()  # fresh empty root
    manifest.write_text(json.dumps(ROW))
    guard.require()  # well-formed legacy without an explicit marker
    marker.write_text(READY)
    guard.require()
    manifest.write_text(json.dumps({**ROW, "pending": True}))
    with pytest.raises(CorpusRecoveryRequired):
        guard.require()
    manifest.write_text(json.dumps(ROW))
    guard.require()
    marker.write_text("dirty:" + "b" * 32)
    with pytest.raises(CorpusRecoveryRequired):
        guard.require()


def test_missing_manifest_cannot_certify_native_artifacts(tmp_path):
    (tmp_path / "cache-revision").write_text(READY)
    (tmp_path / "lexical").mkdir()
    (tmp_path / "lexical" / "meta.json").write_text("{}")
    with pytest.raises(LightStackError):
        CorpusPublicationGuard(tmp_path).require()


def test_empty_manifest_cannot_certify_native_artifacts(tmp_path):
    (tmp_path / "cache-revision").write_text(READY)
    (tmp_path / "manifest.jsonl").write_text(" ")
    guard = CorpusPublicationGuard(tmp_path)
    guard.require()
    (tmp_path / "vector").mkdir()
    (tmp_path / "vector" / "unknown").write_text("opaque")
    with pytest.raises(CorpusRecoveryRequired):
        guard.require()


@pytest.mark.parametrize("extra", [
    {"retired_ids": None}, {"retired_ids": False}, {"graph_pending": "false"}, {"unexpected": float("nan")},
])
def test_invalid_state_flags_or_json_constants_rejected(tmp_path, extra):
    (tmp_path / "cache-revision").write_text(READY)
    (tmp_path / "manifest.jsonl").write_text(json.dumps({**ROW, **extra}))
    with pytest.raises(CorpusRecoveryRequired):
        CorpusPublicationGuard(tmp_path).require()


def test_fresh_empty_query_reads_do_not_create_native_artifacts(app_config):
    service = LightStack(app_config)
    assert service.lexical.search("empty") == []
    assert service.lexical.search_identifier_candidates("ID-123") == []
    assert service.lexical.get_by_ids(["missing"]) == []
    assert service.lexical.context_parents("missing", "source.pdf", {"kind": "page", "page": 1}) == []
    assert service.lexical.count() == 0
    service._publication_guard.require()
    assert not (service.root / "lexical").exists()


def test_failed_native_reset_preserves_journal_and_dirty_marker(app_config, tmp_path, monkeypatch):
    import shutil

    from conftest import FakeEmbeddings, FakeLLM

    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    service._llm = FakeLLM([])
    source = tmp_path / "source.md"
    source.write_text("Fictional indexed evidence.")
    assert service.ingest([source], with_graph=False).indexed == 1
    manifest = service.root / "manifest.jsonl"
    before = manifest.read_bytes()
    original = shutil.rmtree

    def fail_vector(path, *args, **kwargs):
        if str(path) == str(service.root / "vector"):
            raise PermissionError("fixture lock")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", fail_vector)
    with pytest.raises(LightStackError, match="vector reset"):
        service.reset()
    assert manifest.read_bytes() == before
    assert (service.root / "cache-revision").read_text().startswith("dirty:")
    events = list(service.stream_query("fictional", mode="vector"))
    assert events[-1]["error_code"] == "corpus_recovery_required"
    assert not service.llm.calls
    monkeypatch.setattr(shutil, "rmtree", original)
    service.reset()
    assert not manifest.exists()
    assert (service.root / "cache-revision").read_text().startswith("ready:")


def test_overflowed_json_number_is_not_a_valid_manifest(tmp_path):
    (tmp_path / "cache-revision").write_text(READY)
    (tmp_path / "manifest.jsonl").write_text('{"path":"a","doc_id":"a","chunks":1,"other":1e9999}')
    with pytest.raises(CorpusRecoveryRequired):
        CorpusPublicationGuard(tmp_path).require()


def test_asgi_recovery_error_is_actionable_and_mutation_refused(app_config, tmp_path):
    from fastapi.testclient import TestClient

    from lightstack.web.app import create_app

    service = LightStack(app_config)
    service._embeddings = Mock()
    service._llm = Mock()
    mark_corpus_revision(service.root, ready=False)
    source = tmp_path / "fictional.md"
    source.write_text("not indexed")
    with TestClient(create_app(service), base_url="http://localhost", client=("127.0.0.1", 50000)) as http:
        query = http.post("/api/query", json={"question": "query", "mode": "lexical"})
        assert query.status_code == 200
        assert '"code": "corpus_recovery_required"' in query.text
        assert '"error_code": "corpus_recovery_required"' in query.text
        assert "read-only recovery plan" in query.text
        assert "no-store" == query.headers["cache-control"]
        index = http.post("/api/index", json={"paths": [str(source)], "graph": False})
        assert index.status_code == 409
        assert "read-only recovery plan" in index.text
        assert str(source) not in index.text
        assert not service._embeddings.mock_calls and not service._llm.mock_calls


def test_nonstream_sdk_and_cli_recovery_are_not_success(app_config, monkeypatch):
    from typer.testing import CliRunner

    from lightstack import cli

    service = LightStack(app_config)
    service._embeddings = Mock()
    service._llm = Mock()
    mark_corpus_revision(service.root, ready=False)
    with pytest.raises(CorpusRecoveryRequired):
        service.query("query", mode="lexical")
    monkeypatch.setattr(cli, "_service", lambda _config: service)
    for flag in ("--stream", "--no-stream"):
        result = CliRunner().invoke(cli.app, ["query", "query", "--mode", "lexical", flag])
        assert result.exit_code != 0
        assert "recover" in result.output.lower() or "incomplete" in result.output.lower()
    assert not service._embeddings.mock_calls and not service._llm.mock_calls


def test_nonstream_sdk_incomplete_result_is_error_but_clarification_is_returned(app_config, monkeypatch):
    service = LightStack(app_config)
    monkeypatch.setattr(service, "stream_query", lambda *args, **kwargs: iter([{"type": "retrieval", "count": 0}]))
    with pytest.raises(LightStackError, match="did not complete"):
        service.query("query", mode="lexical")
    monkeypatch.setattr(service, "stream_query", lambda *args, **kwargs: iter([{"type": "clarify", "question": "Which year?"}]))
    answer = service.query("query", mode="auto")
    assert answer.text == "Which year?" and answer.citations == []


def test_query_api_rejects_unknown_scope_fields_instead_of_broadening(app_config):
    from fastapi.testclient import TestClient

    from lightstack.web.app import create_app

    service = LightStack(app_config)
    service._llm = Mock()
    service._embeddings = Mock()
    with TestClient(create_app(service), base_url="http://localhost", client=("127.0.0.1", 50000)) as http:
        response = http.post("/api/query", json={
            "question": "fixture", "mode": "lexical", "collection_id": "unknown",
            "collection_version": 1,
        })
        assert response.status_code == 422
        assert not service._llm.mock_calls and not service._embeddings.mock_calls


def test_fresh_vector_read_does_not_create_directory(app_config):
    service = LightStack(app_config)
    assert service.vector.count() == 0
    assert service.vector.get_by_ids(["missing"]) == []
    assert not (service.root / "vector").exists()
