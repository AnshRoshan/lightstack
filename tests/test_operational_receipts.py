"""Operational receipts are redacted, explicitly opt-in, and bounded."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from lightstack.operational_receipts import (
    ReceiptError,
    ReceiptStore,
    corpus_generation_state,
    new_turn_receipt,
    receipt_profile,
    validate_receipt,
)

_PRIVATE = "PRIVATE_TOKEN_NEVER_RECORD"
_REVISION = "ready:" + "a" * 32


def _profile():
    return receipt_profile(
        lexical_profile="legacy-v1", offline=True, reranking=False,
        parallel_hybrid=True, diverse_evidence=False,
    )


def _turn(**kwargs):
    return new_turn_receipt(enabled=True, requested_route="auto", profile=_profile(), **kwargs)


def _done(**kwargs):
    return {
        "type": "done", "answer": _PRIVATE, "trace_id": _PRIVATE,
        "citations": [{"source": _PRIVATE, "ref_id": _PRIVATE, "snippet": _PRIVATE}],
        "steps": [{"tool": _PRIVATE, "args": _PRIVATE, "raw_score": 1.0}],
        **kwargs,
    }


@pytest.mark.parametrize(("events", "status"), [
    ([{"type": "start", "mode": "lexical", "query": _PRIVATE}, _done()], "completed"),
    ([{"type": "route", "route": "hybrid", "classification": _PRIVATE}, _done()], "completed"),
    ([{"type": "start", "mode": "hybrid", "cached": True}, _done()], "completed"),
    ([{"type": "retrieval", "count": 4, "refs": [_PRIVATE], "evidence_cached": True}, _done()], "completed"),
    ([{"type": "error", "message": _PRIVATE}, _done(error=_PRIVATE)], "failed"),
    ([{"type": "error", "code": "provider_error", "message": _PRIVATE}], "provider_error"),
    ([{"type": "clarify", "question": _PRIVATE}], "clarification"),
    ([{"type": "tool_start", "name": _PRIVATE, "args": _PRIVATE}], "abandoned"),
    ([_done(abstained=True)], "abstained"),
    ([_done(answer="", citations=[])], "incomplete"),
    ([{"type": "retrieval", "count": 2, "degraded": True}, _done(retrieval_degraded=True)], "completed"),
    ([], "abandoned"),
])
def test_twelve_terminal_failure_abandonment_and_cache_fixtures_are_redacted(events, status):
    turn = _turn()
    for event in events:
        turn.observe(event)
    report = turn.finish(corpus_state=corpus_generation_state(_REVISION, _REVISION))
    assert report["outcome"] == status
    assert report["corpus_state"] == "ready_unchanged"
    raw = validate_receipt(report)
    assert _PRIVATE.encode() not in raw
    assert _REVISION.encode() not in raw
    assert "trace_id" not in report and "question" not in report and "citations" not in report
    assert report["calls"]["llm"] is None  # not inferred from streamed events


def test_explicit_instrumentation_counts_only_actual_measured_calls():
    turn = _turn(instrumented_stages=("embedding", "llm"), answer_cache="bypass")
    turn.observe({"type": "start", "mode": "hybrid", "tools": [_PRIVATE]})
    turn.observe({"type": "tool_start", "name": _PRIVATE})
    turn.record_call("embedding", duration_ms=12.3, ok=True)
    turn.record_call("llm", duration_ms=5.8, ok=False)
    turn.observe({"type": "retrieval", "count": 3, "degraded": True, "refs": [_PRIVATE]})
    turn.observe({"type": "verification", "manifest": _PRIVATE})
    turn.observe({"type": "tool_end", "name": _PRIVATE, "result": _PRIVATE})
    report = turn.finish(outcome="provider_error")
    assert report["calls"]["embedding"] == {"count": 1, "failed": 0, "duration_ms": 12}
    assert report["calls"]["llm"] == {"count": 1, "failed": 1, "duration_ms": 6}
    assert report["calls"]["verification"] is None
    assert report["counts"]["tool_starts"] == report["counts"]["tool_ends"] == 1
    assert report["answer_cache"] == "bypass"
    assert report["degradation_observed"]
    assert report["outcome"] == "provider_error"
    assert report["citation_count"] is None


def test_unknown_categories_and_corpus_markers_are_not_preserved():
    profile = receipt_profile(lexical_profile=_PRIVATE, offline=_PRIVATE, reranking=_PRIVATE)
    turn = new_turn_receipt(enabled=True, requested_route=_PRIVATE, profile=profile)
    turn.observe({"type": "route", "route": _PRIVATE, "classification": _PRIVATE})
    report = turn.finish(corpus_state=corpus_generation_state(_PRIVATE, _REVISION))
    assert report["requested_route"] == report["observed_route"] == "unknown"
    assert report["profile"]["lexical_index"] == "unknown"
    assert report["corpus_state"] == "unverified"
    assert _PRIVATE not in json.dumps(report)
    assert corpus_generation_state(_REVISION, "ready:" + "b" * 32) == "changed"
    assert corpus_generation_state(_REVISION, "dirty:" + "b" * 32) == "changed"


def test_opt_in_disabled_never_starts_clock_or_touches_directory(tmp_path, monkeypatch):
    def forbidden():
        raise AssertionError("disabled receipt started timing")

    monkeypatch.setattr("lightstack.operational_receipts.perf_counter_ns", forbidden)
    assert new_turn_receipt(enabled=False) is None
    location = tmp_path / "absent"
    store = ReceiptStore(location)
    assert not store.append({"raw": _PRIVATE})
    assert store.read() == []
    assert not location.exists()


def test_counts_saturate_and_mark_lower_bounds(monkeypatch):
    monkeypatch.setattr("lightstack.operational_receipts._MAX_COUNT", 4)
    # Validation defaults have a larger bound; actual accumulator saturates now.
    turn = _turn()
    for _ in range(8):
        turn.observe({"type": "retrieval", "count": 100, "refs": [_PRIVATE]})
    turn.record_call("llm", duration_ms=200_000_000, ok=False)
    turn.observe(_done(citations=[{}] * 12))
    report = turn.finish()
    assert report["observation_capped"] is True
    assert report["counts"]["events"] == report["counts"]["reported_items"] == 4
    assert report["citation_count"] == 4
    assert report["calls"]["llm"]["duration_ms"] == 86_400_000


def test_finalization_is_idempotent_and_no_mutation_after_final():
    turn = _turn()
    turn.observe(_done())
    report = turn.finish()
    report["outcome"] = _PRIVATE
    assert turn.finish()["outcome"] == "completed"
    with pytest.raises(ReceiptError, match="finalized"):
        turn.observe(_done())


def test_atomic_retention_no_raw_fields_and_thread_safe(tmp_path):
    store = ReceiptStore(tmp_path, enabled=True, keep=5)

    def append(index):
        turn = _turn()
        turn.observe({"type": "retrieval", "count": index, "refs": [_PRIVATE]})
        turn.observe(_done())
        assert store.append(turn.finish())

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(append, range(12)))
    records = store.read()
    assert len(records) == 5
    assert not list(tmp_path.glob(".operational-receipts-*"))
    assert _PRIVATE not in store.path.read_text()
    assert store.path.stat().st_size <= 256 * 1024
    assert all(row["outcome"] == "completed" for row in records)
    # Subsequent read-only retention setting does not rewrite the store.
    assert len(ReceiptStore(tmp_path, enabled=True, keep=2).read()) == 2


def test_tampered_receipt_and_corrupt_store_refused_no_overwrite(tmp_path):
    store = ReceiptStore(tmp_path, enabled=True)
    turn = _turn()
    turn.observe(_done())
    record = turn.finish()
    with pytest.raises(ReceiptError, match="schema"):
        store.append({**record, "raw_prompt": _PRIVATE})
    assert not store.path.exists()
    store.path.write_text(json.dumps({"raw_prompt": _PRIVATE}))
    before = store.path.read_bytes()
    with pytest.raises(ReceiptError, match="invalid"):
        store.append(record)
    assert store.path.read_bytes() == before


def test_failed_atomic_replace_does_not_damage_prior_snapshot(tmp_path, monkeypatch):
    store = ReceiptStore(tmp_path, enabled=True)
    turn = _turn()
    turn.observe(_done())
    record = turn.finish()
    assert store.append(record)
    before = store.path.read_bytes()

    def fail(*args):
        raise OSError(_PRIVATE)

    monkeypatch.setattr("lightstack.operational_receipts.os.replace", fail)
    with pytest.raises(ReceiptError, match="write failed") as caught:
        store.append(record)
    assert _PRIVATE not in str(caught.value)
    assert store.path.read_bytes() == before
    assert not list(tmp_path.glob(".operational-receipts-*"))


def test_explicit_provider_error_preserves_known_class_not_message():
    turn = _turn()
    turn.observe({"type": "error", "message": _PRIVATE})
    result = turn.finish(outcome="provider_error")
    assert result["outcome"] == "provider_error"
    assert _PRIVATE not in json.dumps(result)


def test_duplicate_terminal_events_never_confirm_complete_turn():
    turn = _turn()
    turn.observe(_done())
    turn.observe(_done())
    assert turn.finish()["outcome"] == "incomplete"


def test_byte_retention_is_bounded_independently_of_record_count(tmp_path, monkeypatch):
    monkeypatch.setattr("lightstack.operational_receipts._MAX_STORE_BYTES", 1600)
    store = ReceiptStore(tmp_path, enabled=True, keep=128)
    for _ in range(8):
        turn = _turn()
        turn.observe(_done())
        assert store.append(turn.finish())
    assert store.path.stat().st_size <= 1600
    assert 1 <= len(store.read()) < 8


def test_capture_context_distinguishes_recovery_event_and_provider_exception(tmp_path):
    from lightstack.errors import ProviderError
    from lightstack.operational_receipts import capture_turn_receipt, observe_turn_event
    from lightstack.publication_guard import CorpusRecoveryRequired

    marker = tmp_path / "cache-revision"
    marker.write_text("dirty:" + "b" * 32)
    with capture_turn_receipt(tmp_path, enabled=True, requested_route="lexical", profile=_profile()) as receipt:
        observe_turn_event(receipt, {"type": "error", "code": "corpus_recovery_required", "message": _PRIVATE})
        observe_turn_event(receipt, _done(error=_PRIVATE, error_code="corpus_recovery_required", retrieval_degraded=True))
    with pytest.raises(ProviderError):
        with capture_turn_receipt(tmp_path, enabled=True, requested_route="hybrid", profile=_profile()):
            raise ProviderError(_PRIVATE)
    with pytest.raises(CorpusRecoveryRequired):
        with capture_turn_receipt(tmp_path, enabled=True, requested_route="auto", profile=_profile()):
            raise CorpusRecoveryRequired()
    records = ReceiptStore(tmp_path, enabled=True).read()
    assert [row["outcome"] for row in records] == ["recovery_required", "provider_error", "recovery_required"]
    assert records[0]["degradation_observed"]
    assert all(row["corpus_state"] == "unverified" for row in records)
    assert _PRIVATE not in json.dumps(records)


def test_capture_context_abandoned_stream_seals_partial_receipt(tmp_path):
    from lightstack.operational_receipts import capture_turn_receipt, observe_turn_event

    marker = tmp_path / "cache-revision"
    marker.write_text(_REVISION)

    def stream():
        with capture_turn_receipt(tmp_path, enabled=True, requested_route="lexical", profile=_profile()) as receipt:
            event = {"type": "start", "mode": "lexical", "query": _PRIVATE}
            observe_turn_event(receipt, event)
            yield event
            observe_turn_event(receipt, _done())
            yield _done()

    iterator = stream()
    assert next(iterator)["type"] == "start"
    assert ReceiptStore(tmp_path, enabled=True).read() == []
    iterator.close()
    report = ReceiptStore(tmp_path, enabled=True).read()[0]
    assert report["outcome"] == "abandoned"
    assert report["counts"]["events"] == 1
    assert report["citation_count"] is None
    assert report["corpus_state"] == "ready_unchanged"
    assert _PRIVATE not in json.dumps(report)


def test_capture_context_disabled_never_reads_marker(tmp_path, monkeypatch):
    from lightstack.operational_receipts import capture_turn_receipt, observe_turn_event

    def forbidden(*args):
        raise AssertionError("disabled capture read publication")

    monkeypatch.setattr("lightstack.operational_receipts._publication_marker", forbidden)
    with capture_turn_receipt(tmp_path, enabled=False) as receipt:
        assert receipt is None
        observe_turn_event(receipt, _done())
    assert not list(tmp_path.iterdir())


def test_optional_observation_failure_does_not_interrupt_query(tmp_path, monkeypatch):
    from lightstack.operational_receipts import (
        TurnReceipt,
        capture_turn_receipt,
        observe_turn_event,
    )

    original = TurnReceipt.observe

    def sometimes_fail(self, event):
        if event["type"] == "retrieval":
            raise ReceiptError(_PRIVATE)
        return original(self, event)

    monkeypatch.setattr(TurnReceipt, "observe", sometimes_fail)
    with capture_turn_receipt(tmp_path, enabled=True, requested_route="hybrid", profile=_profile()) as receipt:
        observe_turn_event(receipt, {"type": "retrieval", "count": 1})
        observe_turn_event(receipt, _done())
    report = ReceiptStore(tmp_path, enabled=True).read()[0]
    assert report["outcome"] == "incomplete"
    assert report["observation_incomplete"]
    assert _PRIVATE not in json.dumps(report)


def test_persistence_failure_never_masks_original_provider_exception(tmp_path, monkeypatch, caplog):
    from lightstack.errors import ProviderError
    from lightstack.operational_receipts import capture_turn_receipt

    def failed_write(self, record):
        raise OSError(_PRIVATE)

    monkeypatch.setattr(ReceiptStore, "append", failed_write)
    with pytest.raises(ProviderError, match="original provider"):
        with capture_turn_receipt(tmp_path, enabled=True, requested_route="lexical", profile=_profile()):
            raise ProviderError("original provider")
    assert "operational receipt persistence unavailable" in caplog.text
    assert _PRIVATE not in caplog.text


@pytest.mark.parametrize("events", [
    [{"type": "error", "code": "provider_error", "message": _PRIVATE}, _done()],
    [_done(), {"type": "error", "code": "corpus_recovery_required", "message": _PRIVATE}],
])
def test_conflicting_terminal_success_and_error_are_incomplete(events):
    turn = _turn()
    for event in events:
        turn.observe(event)
    record = turn.finish()
    assert record["outcome"] == "incomplete"
    assert record["observation_incomplete"]
    assert _PRIVATE not in json.dumps(record)
