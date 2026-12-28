"""Actual SDK/CLI receipt integration; keep legacy raw traces separate."""

from __future__ import annotations

import json

import pytest
from conftest import FakeEmbeddings, FakeLLM
from typer.testing import CliRunner

from lightstack.cli import app
from lightstack.errors import ProviderError
from lightstack.operational_receipts import ReceiptStore
from lightstack.service import LightStack

_PRIVATE = "PRIVATE_FIXTURE_RECEIPT_SENTINEL"


@pytest.fixture
def indexed(app_config, tmp_path):
    app_config.generation.trace_enabled = False
    app_config.agent.evidence_grading = False
    app_config.cache.enabled = False
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    service._llm = FakeLLM([{"content": f"{_PRIVATE} answer [S1]."}] * 8)
    path = tmp_path / "private-receipt-source.md"
    path.write_text(f"{_PRIVATE} fictional access policy evidence.")
    assert service.ingest([path], with_graph=False).indexed == 1
    return service


def _read(service):
    return ReceiptStore(service.root, enabled=True).read()


def test_actual_sdk_default_off_then_explicit_per_turn_receipt(indexed):
    store = ReceiptStore(indexed.root, enabled=True)
    assert not store.path.exists()
    answer = indexed.query(f"{_PRIVATE} access policy", mode="lexical", use_cache=False)
    assert answer.text and not store.path.exists()
    answer = indexed.query(f"{_PRIVATE} access policy", mode="lexical", use_cache=False, record_receipt=True)
    assert answer.text and answer.citations
    record = _read(indexed)[0]
    assert record["outcome"] == "completed"
    assert record["observed_route"] == "lexical"
    assert record["corpus_state"] == "ready_unchanged"
    assert record["citation_count"] == len(answer.citations)
    assert record["counts"]["retrieval_events"] == 1
    assert record["calls"]["llm"] is None
    assert record["answer_cache"] == record["evidence_cache"] == "unknown"
    assert _PRIVATE not in store.path.read_text()
    assert "private-receipt-source.md" not in store.path.read_text()
    assert not (indexed.root / "traces").exists()


def test_actual_publication_recovery_receipt_is_unverified_even_ready_marker(indexed):
    path = indexed.root / "manifest.jsonl"
    row = json.loads(path.read_text())
    row["pending"] = True
    path.write_text(json.dumps(row) + "\n")
    marker = (indexed.root / "cache-revision").read_text()
    assert marker.startswith("ready:")
    events = list(indexed.stream_query("access policy", mode="lexical", use_cache=False, record_receipt=True))
    assert any(event.get("error_code") == "corpus_recovery_required" for event in events)
    record = _read(indexed)[0]
    assert record["outcome"] == "recovery_required"
    assert record["corpus_state"] == "unverified"
    assert record["degradation_observed"]
    assert marker not in json.dumps(record)


def test_actual_stream_abandonment_finalizes_once_and_releases_gate(indexed):
    stream = indexed.stream_query(f"{_PRIVATE} access policy", mode="lexical", use_cache=False, record_receipt=True)
    assert next(stream)["type"] == "start"
    assert _read(indexed) == []
    stream.close()
    stream.close()
    records = _read(indexed)
    assert len(records) == 1
    assert records[0]["outcome"] == "abandoned"
    assert records[0]["citation_count"] is None
    assert indexed._readers == 0
    assert _PRIVATE not in json.dumps(records)


def test_uncaught_provider_failure_preserves_original_exception(indexed, monkeypatch):
    def fail(*args, **kwargs):
        yield {"type": "start", "mode": "vector"}
        raise ProviderError(_PRIVATE)

    monkeypatch.setattr(indexed, "_stream_core", fail)
    with pytest.raises(ProviderError, match=_PRIVATE):
        list(indexed.stream_query("fixture", mode="vector", record_receipt=True))
    assert _read(indexed)[0]["outcome"] == "provider_error"
    assert _PRIVATE not in json.dumps(_read(indexed))


def test_existing_raw_trace_behavior_remains_explicitly_separate(indexed):
    indexed.cfg.generation.trace_enabled = True
    indexed.query(f"{_PRIVATE} access policy", mode="lexical", use_cache=False, record_receipt=True)
    traces = list((indexed.root / "traces").glob("*.json"))
    assert traces
    assert _PRIVATE in traces[0].read_text()
    assert _PRIVATE not in json.dumps(_read(indexed))


def test_cli_query_receipt_flag_and_read_command(indexed, monkeypatch):
    monkeypatch.setattr("lightstack.cli._service", lambda *_: indexed)
    runner = CliRunner()
    result = runner.invoke(app, ["query", _PRIVATE, "access policy", "--mode", "lexical", "--no-stream", "--no-cache", "--receipt", "--no-citations"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["query", _PRIVATE, "access policy", "--mode", "lexical", "--no-cache", "--receipt", "--no-citations"])
    assert result.exit_code == 0, result.output
    assert len(_read(indexed)) == 2

    def forbidden(*args, **kwargs):
        raise AssertionError("receipts command constructed service")

    monkeypatch.setattr("lightstack.cli._service", forbidden)
    result = runner.invoke(app, ["receipts", "--root", str(indexed.root), "--limit", "1"])
    assert result.exit_code == 0, result.output
    records = json.loads(result.stdout)["receipts"]
    assert len(records) == 1 and records[0]["outcome"] == "completed"
    assert _PRIVATE not in result.stdout


def test_receipt_write_failure_does_not_change_query_answer(indexed, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise OSError(_PRIVATE)

    monkeypatch.setattr(ReceiptStore, "append", fail)
    answer = indexed.query("fictional access policy", mode="lexical", use_cache=False, record_receipt=True)
    assert answer.text and answer.citations
    assert "operational receipt persistence unavailable" in caplog.text
    assert not ReceiptStore(indexed.root, enabled=True).path.exists()
