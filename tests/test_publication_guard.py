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
