"""Local, bounded exports of recorded citation excerpts (not source files or answers)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from secrets import compare_digest

from .provenance import normalize_locator

PACKET_VERSION = "lightstack-recorded-evidence/v1"
PACKET_NOTICE = (
    "Partial evidence packet: selected recorded excerpts only, not a complete answer. "
    "Recorded excerpt; original not checked. Document excerpts may contain sensitive content; review before sharing."
)
MAX_PACKET_REFS = 16
MAX_PACKET_BYTES = 64 * 1024
_SCOPE = re.compile(r"[0-9a-f]{32}")
_REVISION = re.compile(r"ready:[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REF = re.compile(r"S[1-9][0-9]{0,5}")
_SOURCE_ID = re.compile(r"D[1-9][0-9]?")
_URI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:[/\\]")


class EvidencePacketError(ValueError):
    """A requested recorded evidence packet is invalid or exceeds its bounds."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


def _canonical(value: object) -> bytes:
    # Defined serialization for the content digest, independent of HTTP/UI
    # whitespace or Unicode rendering.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _safe_display(value: object) -> bool:
    return (
        isinstance(value, str) and 0 < len(value) <= 128
        and bool(value.strip()) and value not in (".", "..")
        and not any(char in "/\\:" or unicodedata.category(char).startswith("C") for char in value)
    )


def source_display(source: str) -> tuple[str, str]:
    """Return only a safe filename or a generic redacted label, never a path/URL."""
    if _URI.match(source) and not _WINDOWS_DRIVE.match(source):
        if not re.fullmatch(r"upload:[0-9a-f]{64}/[^/\\]+", source):
            return "Source name redacted", "redacted"
    leaf = source.replace("\\", "/").rsplit("/", 1)[-1]
    if not _safe_display(leaf):
        return "Source name redacted", "redacted"
    return leaf, "filename-only"


def canonical_refs(refs: object) -> list[str]:
    if (
        not isinstance(refs, list) or not 1 <= len(refs) <= MAX_PACKET_REFS
        or any(not isinstance(ref, str) or not _REF.fullmatch(ref) for ref in refs)
        or len(set(refs)) != len(refs)
    ):
        raise EvidencePacketError("Select distinct recorded citation references from one answer (at most 16).")
    return sorted(refs, key=lambda ref: int(ref[1:]))


def _scope_valid(scope: object, revision: object, profile: object) -> bool:
    return (
        isinstance(scope, str) and _SCOPE.fullmatch(scope) is not None
        and isinstance(revision, str) and _REVISION.fullmatch(revision) is not None
        and isinstance(profile, str) and _DIGEST.fullmatch(profile) is not None
    )


def scope_fingerprint(scope: str) -> str:
    """A packet identifier is not the live citation lookup capability."""
    if not isinstance(scope, str) or not _SCOPE.fullmatch(scope):
        raise EvidencePacketError("Recorded evidence scope is unavailable.")
    return hashlib.sha256(b"lightstack-evidence-turn/v1\0" + scope.encode("ascii")).hexdigest()


def build_evidence_packet(
    scope: str, revision: str, profile_digest: str,
    recorded: dict[str, dict], refs: list[str],
) -> dict:
    """Select server-recorded rows. No client-supplied passages or answer text."""
    selected = canonical_refs(refs)
    if not _scope_valid(scope, revision, profile_digest):
        raise EvidencePacketError("Recorded evidence scope is unavailable.")
    if not isinstance(recorded, dict) or len(recorded) > 100 or any(ref not in recorded for ref in selected):
        raise EvidencePacketError("One or more references are unavailable in this answer.")
    evidence = []
    local_sources: dict[str, str] = {}
    for ref in selected:
        citation = recorded[ref]
        if not isinstance(citation, dict) or citation.get("ref_id") != ref:
            raise EvidencePacketError("Recorded citation identity is invalid.")
        source, excerpt = citation.get("source"), citation.get("snippet")
        if not isinstance(source, str) or len(source) > 4096 or not isinstance(excerpt, str) or len(excerpt) > 1002:
            raise EvidencePacketError("Recorded citation exceeds evidence packet bounds.")
        location = normalize_locator(citation.get("locator"))
        if citation.get("locator") is not None and location is None:
            raise EvidencePacketError("Recorded citation location is invalid.")
        label, label_kind = source_display(source)
        # Packet-local grouping disambiguates identical filenames without
        # exposing a stable, guessable digest of the original filesystem path.
        source_id = local_sources.setdefault(source, f"D{len(local_sources) + 1}")
        evidence.append({
            "ref_id": ref, "source_id": source_id, "source_display": label,
            "source_display_kind": label_kind, "locator": location, "excerpt": excerpt,
        })
    packet = {
        "version": PACKET_VERSION, "scope_fingerprint": scope_fingerprint(scope), "corpus_revision": revision,
        "recorded_profile_digest": profile_digest, "notice": PACKET_NOTICE,
        "integrity": "sha256-canonical-json-v1 (not a signature)", "evidence": evidence,
    }
    packet["packet_digest"] = hashlib.sha256(_canonical(packet)).hexdigest()
    if len(_canonical(packet)) > MAX_PACKET_BYTES:
        raise EvidencePacketError("Evidence packet exceeds the byte bound; select fewer references.", 413)
    return packet


def verify_evidence_packet(packet: object) -> bool:
    """Verify v1 shape and content integrity, not external authenticity or entailment."""
    try:
        expected_keys = {
            "version", "scope_fingerprint", "corpus_revision", "recorded_profile_digest",
            "notice", "integrity", "evidence", "packet_digest",
        }
        if not isinstance(packet, dict) or set(packet) != expected_keys:
            return False
        if (
            packet["version"] != PACKET_VERSION or packet["notice"] != PACKET_NOTICE
            or packet["integrity"] != "sha256-canonical-json-v1 (not a signature)"
            or not isinstance(packet["scope_fingerprint"], str) or not _DIGEST.fullmatch(packet["scope_fingerprint"])
            or not isinstance(packet["corpus_revision"], str) or not _REVISION.fullmatch(packet["corpus_revision"])
            or not isinstance(packet["recorded_profile_digest"], str) or not _DIGEST.fullmatch(packet["recorded_profile_digest"])
            or not isinstance(packet["packet_digest"], str) or not _DIGEST.fullmatch(packet["packet_digest"])
        ):
            return False
        rows = packet["evidence"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_PACKET_REFS:
            return False
        row_keys = {"ref_id", "source_id", "source_display", "source_display_kind", "locator", "excerpt"}
        sources: dict[str, tuple[str, str]] = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != row_keys:
                return False
            if (
                not isinstance(row["source_id"], str) or not _SOURCE_ID.fullmatch(row["source_id"])
                or not _safe_display(row["source_display"])
                or row["source_display_kind"] not in ("filename-only", "redacted")
                or (row["source_display_kind"] == "redacted" and row["source_display"] != "Source name redacted")
                or not isinstance(row["excerpt"], str) or len(row["excerpt"]) > 1002
                or (row["locator"] is not None and normalize_locator(row["locator"]) != row["locator"])
            ):
                return False
            sid = row["source_id"]
            label = (row["source_display"], row["source_display_kind"])
            if sid not in sources and sid != f"D{len(sources) + 1}":
                return False
            if sources.setdefault(sid, label) != label:
                return False
        refs = [row["ref_id"] for row in rows]
        if canonical_refs(refs) != refs or len(_canonical(packet)) > MAX_PACKET_BYTES:
            return False
        payload = {key: value for key, value in packet.items() if key != "packet_digest"}
        actual = hashlib.sha256(_canonical(payload)).hexdigest()
        return compare_digest(packet["packet_digest"], actual)
    except (EvidencePacketError, ValueError, TypeError, UnicodeError, RecursionError):
        return False
