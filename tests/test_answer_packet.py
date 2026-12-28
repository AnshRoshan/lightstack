"""Recorded answer inclusion never implies completeness from a selected subset."""

from __future__ import annotations

from copy import deepcopy

import pytest

from lightstack.answer_packet import (
    MAX_RECORDED_ANSWER_CHARS,
    RecordedAnswer,
    build_answer_packet,
    retain_recorded_answer,
    verify_answer_packet,
)
from lightstack.evidence_packet import MAX_PACKET_REFS, verify_evidence_packet

SCOPE, REVISION, PROFILE = "a" * 32, "ready:" + "b" * 32, "c" * 64


def _rows(count=2, snippet="Exact excerpt"):
    return {
        f"S{i}": {
            "ref_id": f"S{i}", "source": f"/private/source{i}.pdf",
            "snippet": snippet, "locator": {"kind": "page", "page": i},
        }
        for i in range(1, count + 1)
    }


def _packet(answer, selected=None, rows=None):
    rows = rows or _rows()
    retained = retain_recorded_answer(answer, list(rows))
    return build_answer_packet(SCOPE, REVISION, PROFILE, rows, selected or list(rows), retained)


def test_full_answer_exact_whitespace_and_all_recorded_refs_only():
    answer = "  Terminal answer [S2], then [S1].\n"
    packet = _packet(answer, ["S2", "S1"])
    assert verify_answer_packet(packet) and not verify_evidence_packet(packet)
    assert packet["answer_included"] and packet["answer_status"] == "included"
    assert packet["answer"] == answer
    assert packet["recorded_citation_count"] == 2
    assert [row["ref_id"] for row in packet["evidence"]] == ["S1", "S2"]
    assert SCOPE not in repr(packet) and "/private/" not in repr(packet)
    assert "not factual verification" in packet["notice"]
    assert "original not checked" in packet["notice"]


def test_subset_omits_entire_answer_even_if_selected_ref_was_only_referenced():
    packet = _packet("An answer refers only to [S1].", ["S1"])
    assert verify_answer_packet(packet)
    assert not packet["answer_included"] and "answer" not in packet
    assert packet["answer_status"] == "selected_refs_incomplete"
    assert packet["recorded_citation_count"] == 2
    assert len(packet["evidence"]) == 1 and "not a complete answer" in packet["notice"]


@pytest.mark.parametrize(("answer", "status"), [
    ("No references.", "unbound_answer_references"),
    ("A fabricated reference [S99].", "unbound_answer_references"),
    ("Malformed [S01] and [S1]", "unbound_answer_references"),
    ("Malformed [S0]", "unbound_answer_references"),
    ("", "answer_not_recorded"),
    (None, "answer_not_recorded"),
    ("x" * MAX_RECORDED_ANSWER_CHARS + " [S1]", "answer_over_bound"),
    ("😀" * 4000 + " [S1]", "answer_over_bound"),
])
def test_unavailable_unbound_or_oversized_answer_is_not_retained_or_exported(answer, status):
    retained = retain_recorded_answer(answer, ["S1", "S2"])
    assert retained.text is None and retained.status == status
    packet = _packet(answer)
    assert not packet["answer_included"] and packet["answer_status"] == status
    assert "answer" not in packet and verify_answer_packet(packet)


def test_too_many_full_recorded_refs_preserves_partial_excerpt_export():
    rows = _rows(MAX_PACKET_REFS + 1)
    packet = _packet("Recorded text [S1].", ["S1"], rows)
    assert packet["answer_status"] == "too_many_recorded_refs"
    assert "answer" not in packet and verify_answer_packet(packet)


def test_combined_byte_bound_omits_answer_not_truncates_it():
    # Excerpts fit alone; together with a bounded Unicode-heavy answer they do not.
    rows = _rows(16, snippet="é" * 500)
    answer = "é" * 3000 + " [S1]"
    packet = _packet(answer, rows=rows)
    assert packet["answer_status"] == "packet_byte_limit"
    assert not packet["answer_included"] and "answer" not in packet
    assert verify_answer_packet(packet)


def test_retention_metadata_cannot_override_reference_identity():
    packet = build_answer_packet(
        SCOPE, REVISION, PROFILE, _rows(), ["S1", "S2"], RecordedAnswer("bad [S99]", "available"),
    )
    assert not packet["answer_included"] and packet["answer_status"] == "unbound_answer_references"
    assert verify_answer_packet(packet)


def test_digest_and_shape_detect_answer_or_scope_tampering():
    packet = _packet("Grounded [S1] [S2].")
    for key, replacement in (
        ("answer", "Changed [S1]."), ("recorded_citation_count", 3), ("answer_status", "selected_refs_incomplete"),
        ("scope_fingerprint", "0" * 64),
    ):
        bad = deepcopy(packet)
        bad[key] = replacement
        assert not verify_answer_packet(bad)
    incomplete = _packet("Grounded [S1] [S2].", ["S1"])
    incomplete["answer"] = "Invented [S1]"
    assert not verify_answer_packet(incomplete)


def test_snapshot_budget_includes_optional_raw_answer_and_preserves_excerpt_if_it_cannot_fit():
    from lightstack.citation_inspection import CitationSnapshots

    citation = {"ref_id": "S1", "source": "report.pdf", "title": "Report", "snippet": "evidence", "locator": None}
    baseline = CitationSnapshots(max_bytes=10000)
    scope = baseline.publish(REVISION, [citation], profile_digest=PROFILE)
    assert baseline._turns[scope][-1] is None
    base_bytes = baseline._bytes

    constrained = CitationSnapshots(max_bytes=base_bytes + 80)
    answer = "x" * 400 + " [S1]."
    scope = constrained.publish(REVISION, [citation], profile_digest=PROFILE, recorded_answer=answer)
    assert constrained.get(scope, "S1", REVISION)["snippet"] == "evidence"
    omitted = constrained.packet(scope, ["S1"], REVISION, include_answer=True)
    assert omitted["answer_status"] == "answer_over_bound" and "answer" not in omitted
    assert constrained._bytes <= base_bytes + 80

    store = CitationSnapshots(max_bytes=base_bytes + 600)
    first = store.publish(REVISION, [citation], profile_digest=PROFILE, recorded_answer=answer)
    second = store.publish(REVISION, [citation], profile_digest=PROFILE, recorded_answer=answer)
    assert store.get(first, "S1", REVISION) is None
    full = store.packet(second, ["S1"], REVISION, include_answer=True)
    assert full["answer"] == answer and verify_answer_packet(full)
    assert store._bytes <= base_bytes + 600
