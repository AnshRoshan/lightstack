"""Explicit local packets use exact one-turn recorded excerpts without source paths."""

from __future__ import annotations

from copy import deepcopy

import pytest

from lightstack.evidence_packet import (
    MAX_PACKET_REFS,
    EvidencePacketError,
    build_evidence_packet,
    scope_fingerprint,
    verify_evidence_packet,
)

SCOPE, REVISION, PROFILE = "a" * 32, "ready:" + "b" * 32, "c" * 64


def _records():
    paths = ["/private/project/report.pdf", r"C:\Private\report.pdf", "/private/project/report.pdf",
             "https://example.invalid/private/path?token=secret", "upload:" + "d"*64 + "/upload.xlsx"]
    return {
        f"S{i+1}": {
            "ref_id": f"S{i+1}", "source": source, "title": "/private/title",
            "snippet": f"Exact recorded excerpt {i+1}", "locator": {"kind": "page", "page": i+1},
        }
        for i, source in enumerate(paths)
    }


def test_packet_only_selected_same_turn_rows_and_redacted_source_labels():
    packet = build_evidence_packet(SCOPE, REVISION, PROFILE, _records(), ["S5", "S3", "S1", "S2", "S4"])
    assert verify_evidence_packet(packet)
    assert packet["scope_fingerprint"] == scope_fingerprint(SCOPE) and packet["corpus_revision"] == REVISION
    assert SCOPE not in repr(packet) and "scope" not in packet
    assert packet["recorded_profile_digest"] == PROFILE
    rows = packet["evidence"]
    assert [row["ref_id"] for row in rows] == ["S1", "S2", "S3", "S4", "S5"]
    assert [row["source_display"] for row in rows] == ["report.pdf", "report.pdf", "report.pdf", "Source name redacted", "upload.xlsx"]
    assert [row["source_id"] for row in rows] == ["D1", "D2", "D1", "D3", "D4"]
    assert rows[0]["excerpt"] == "Exact recorded excerpt 1"
    assert rows[2]["locator"] == {"kind": "page", "page": 3}
    assert "/private/" not in repr(packet) and "Private\\\\" not in repr(packet)
    assert "example.invalid" not in repr(packet) and "token=secret" not in repr(packet)
    assert "answer" not in packet and "title" not in rows[0]
    assert "Recorded excerpt; original not checked" in packet["notice"]
    smaller = build_evidence_packet(SCOPE, REVISION, PROFILE, _records(), ["S2"])
    assert [row["ref_id"] for row in smaller["evidence"]] == ["S2"]
    assert verify_evidence_packet(smaller)


@pytest.mark.parametrize("refs", [[], ["S1", "S1"], ["S99"], ["../file"], ["S01"], ["S0"], [1], ["S1"] * 17])
def test_invalid_unknown_or_mixed_refs_cannot_form_packet(refs):
    with pytest.raises(EvidencePacketError):
        build_evidence_packet(SCOPE, REVISION, PROFILE, _records(), refs)


def test_corrupt_revision_profile_or_locator_fails_closed():
    with pytest.raises(EvidencePacketError):
        build_evidence_packet(SCOPE, "dirty:" + "b"*32, PROFILE, _records(), ["S1"])
    with pytest.raises(EvidencePacketError):
        build_evidence_packet(SCOPE, REVISION, "invalid", _records(), ["S1"])
    rows = _records()
    rows["S1"]["locator"] = {"kind": "page", "page": 0}
    with pytest.raises(EvidencePacketError):
        build_evidence_packet(SCOPE, REVISION, PROFILE, rows, ["S1"])


@pytest.mark.parametrize("field,value", [
    ("excerpt", "Changed excerpt"), ("locator", {"kind": "page", "page": 99}), ("source_display", "other.pdf"),
])
def test_digest_detects_tampered_excerpt_locator_or_label(field, value):
    packet = build_evidence_packet(SCOPE, REVISION, PROFILE, _records(), ["S1"])
    modified = deepcopy(packet)
    modified["evidence"][0][field] = value
    assert not verify_evidence_packet(modified)
    assert verify_evidence_packet(packet)


def test_digest_stable_order_and_size_bound():
    a = build_evidence_packet(SCOPE, REVISION, PROFILE, _records(), ["S2", "S1"])
    b = build_evidence_packet(SCOPE, REVISION, PROFILE, _records(), ["S1", "S2"])
    assert a == b
    rows = {
        f"S{i}": {"ref_id": f"S{i}", "source": "report.pdf", "snippet": "😀" * 1002}
        for i in range(1, MAX_PACKET_REFS + 1)
    }
    with pytest.raises(EvidencePacketError):
        build_evidence_packet(SCOPE, REVISION, PROFILE, rows, list(rows))
