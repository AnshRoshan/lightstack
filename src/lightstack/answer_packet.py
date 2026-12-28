"""Optional inclusion of an exact recorded terminal answer with its complete citation snapshot."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from secrets import compare_digest
from typing import Literal

from .evidence_packet import (
    MAX_PACKET_BYTES,
    MAX_PACKET_REFS,
    PACKET_NOTICE,
    PACKET_VERSION,
    EvidencePacketError,
    _canonical,
    build_evidence_packet,
    verify_evidence_packet,
)

ANSWER_PACKET_VERSION = "lightstack-recorded-answer/v1"
ANSWER_INCLUDED_NOTICE = (
    "Recorded terminal answer with its complete recorded citation snapshot. "
    "All recognized answer references are included; linkage is not factual verification or entailment. "
    "Recorded excerpt; original not checked. Answer and excerpts may contain sensitive content; review before sharing."
)
ANSWER_OMITTED_NOTICE = (
    "Partial evidence packet: the requested recorded answer is omitted. "
    "Selected recorded excerpts only, not a complete answer. "
    "Recorded excerpt; original not checked. Document excerpts may contain sensitive content; review before sharing."
)
MAX_RECORDED_ANSWER_CHARS = 8192
MAX_RECORDED_ANSWER_BYTES = 32 * 1024
_ANSWER_REF = re.compile(r"\[(S[0-9]+)\]")
_CANONICAL_REF = re.compile(r"S[1-9][0-9]{0,5}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
AnswerRetention = Literal[
    "available", "answer_not_recorded", "answer_over_bound",
    "unbound_answer_references", "too_many_recorded_refs",
]
_RETENTION_FAILURES = frozenset({
    "answer_not_recorded", "answer_over_bound", "unbound_answer_references", "too_many_recorded_refs",
})
_OMISSION_REASONS = _RETENTION_FAILURES | {"selected_refs_incomplete", "packet_byte_limit"}


@dataclass(frozen=True, slots=True)
class RecordedAnswer:
    text: str | None
    status: AnswerRetention


def _references(answer: str) -> set[str] | None:
    """Use the same bracketed reference grammar as grounded answer publication."""
    refs = set(_ANSWER_REF.findall(answer))
    if not refs or any(not _CANONICAL_REF.fullmatch(ref) for ref in refs):
        return None
    return refs


def retain_recorded_answer(answer: object, approved_refs: list[str]) -> RecordedAnswer:
    """Keep exact full text only if it can safely fit and is identity-linked."""
    if len(approved_refs) > MAX_PACKET_REFS:
        return RecordedAnswer(None, "too_many_recorded_refs")
    if not isinstance(answer, str) or not answer.strip():
        return RecordedAnswer(None, "answer_not_recorded")
    if len(answer) > MAX_RECORDED_ANSWER_CHARS or len(_canonical(answer)) > MAX_RECORDED_ANSWER_BYTES:
        return RecordedAnswer(None, "answer_over_bound")
    refs = _references(answer)
    if (
        refs is None or any(not isinstance(ref, str) or not _CANONICAL_REF.fullmatch(ref) for ref in approved_refs)
        or len(set(approved_refs)) != len(approved_refs) or not refs <= set(approved_refs)
    ):
        return RecordedAnswer(None, "unbound_answer_references")
    return RecordedAnswer(answer, "available")


def _seal(packet: dict) -> dict:
    packet.pop("packet_digest", None)
    packet["packet_digest"] = hashlib.sha256(_canonical(packet)).hexdigest()
    return packet


def build_answer_packet(
    scope: str, revision: str, profile_digest: str,
    recorded: dict[str, dict], selected_refs: list[str], answer: RecordedAnswer,
) -> dict:
    """The caller must pass the server-recorded answer, never client text."""
    packet = build_evidence_packet(scope, revision, profile_digest, recorded, selected_refs)
    packet["version"] = ANSWER_PACKET_VERSION
    packet["notice"] = ANSWER_OMITTED_NOTICE
    packet["answer_included"] = False
    packet["recorded_citation_count"] = len(recorded)
    # Recheck the retained answer against the exact rows; do not trust status
    # metadata alone, and never substitute newly generated or clipped text.
    if answer.status == "available":
        current = retain_recorded_answer(answer.text, list(recorded))
    else:
        current = RecordedAnswer(None, answer.status if answer.status in _RETENTION_FAILURES else "answer_not_recorded")
    if current.status != "available":
        packet["answer_status"] = current.status
    elif set(selected_refs) != set(recorded):
        packet["answer_status"] = "selected_refs_incomplete"
    else:
        packet["answer"] = current.text
        packet["answer_included"] = True
        packet["answer_status"] = "included"
        packet["notice"] = ANSWER_INCLUDED_NOTICE
        _seal(packet)
        if len(_canonical(packet)) <= MAX_PACKET_BYTES:
            return packet
        # Do not truncate a recorded answer. Return a clearly incomplete
        # excerpt-only packet if the combined payload cannot fit.
        packet.pop("answer")
        packet["answer_included"] = False
        packet["answer_status"] = "packet_byte_limit"
        packet["notice"] = ANSWER_OMITTED_NOTICE
    _seal(packet)
    if len(_canonical(packet)) > MAX_PACKET_BYTES:
        raise EvidencePacketError("Evidence packet exceeds the byte bound; select fewer references.", 413)
    return packet


def verify_answer_packet(packet: object) -> bool:
    """Verify the packet's canonical shape and identity linkage, not authenticity."""
    try:
        fields = {
            "version", "scope_fingerprint", "corpus_revision", "recorded_profile_digest", "notice",
            "integrity", "evidence", "packet_digest", "answer_included", "answer_status", "recorded_citation_count",
        }
        if not isinstance(packet, dict) or type(packet.get("answer_included")) is not bool:
            return False
        included = packet["answer_included"]
        if set(packet) != (fields | {"answer"} if included else fields):
            return False
        if (
            packet["version"] != ANSWER_PACKET_VERSION
            or not isinstance(packet["packet_digest"], str) or not _DIGEST.fullmatch(packet["packet_digest"])
            or type(packet["recorded_citation_count"]) is not int
            or not 1 <= packet["recorded_citation_count"] <= 100
        ):
            return False
        excerpt_packet = {key: value for key, value in packet.items() if key not in {
            "answer", "answer_included", "answer_status", "recorded_citation_count",
        }}
        excerpt_packet["version"] = PACKET_VERSION
        excerpt_packet["notice"] = PACKET_NOTICE
        if not verify_evidence_packet(_seal(excerpt_packet)):
            return False
        evidence = packet["evidence"]
        count = packet["recorded_citation_count"]
        if len(evidence) > count:
            return False
        if included:
            if (
                packet["notice"] != ANSWER_INCLUDED_NOTICE or packet["answer_status"] != "included"
                or count != len(evidence)
            ):
                return False
            recorded = retain_recorded_answer(packet["answer"], [row["ref_id"] for row in evidence])
            if recorded.status != "available":
                return False
        else:
            reason = packet["answer_status"]
            if packet["notice"] != ANSWER_OMITTED_NOTICE or reason not in _OMISSION_REASONS:
                return False
            if reason == "selected_refs_incomplete" and count <= len(evidence):
                return False
            if reason == "too_many_recorded_refs" and count <= MAX_PACKET_REFS:
                return False
            if reason == "packet_byte_limit" and count != len(evidence):
                return False
        if len(_canonical(packet)) > MAX_PACKET_BYTES:
            return False
        payload = {key: value for key, value in packet.items() if key != "packet_digest"}
        return compare_digest(packet["packet_digest"], hashlib.sha256(_canonical(payload)).hexdigest())
    except (ValueError, TypeError, UnicodeError, RecursionError):
        return False
