"""Ephemeral, answer-scoped copies of already disclosed citation evidence."""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from threading import Lock
from time import monotonic
from uuid import uuid4

from .answer_packet import RecordedAnswer, build_answer_packet, retain_recorded_answer
from .evidence_packet import build_evidence_packet, canonical_refs
from .provenance import normalize_locator

_SCOPE = re.compile(r"[0-9a-f]{32}")
_REF = re.compile(r"S[1-9][0-9]{0,5}")
_PROFILE = re.compile(r"[0-9a-f]{64}")


class CitationStale(Exception):
    """The answer belongs to a different corpus generation."""


class CitationSnapshots:
    def __init__(self, *, max_turns: int = 128, max_bytes: int = 2 * 1024 * 1024, ttl: float = 1800):
        self._turns: OrderedDict[str, tuple[float, str, str | None, bytes, bytes | None]] = OrderedDict()
        self._max_turns = max_turns
        self._max_bytes = max_bytes
        self._ttl = ttl
        self._bytes = 0
        self._lock = Lock()

    def _remove(self, scope: str) -> None:
        _, revision, profile, payload, answer_payload = self._turns.pop(scope)
        self._bytes -= len(scope) + len(revision) + len(profile or "") + len(payload) + len(answer_payload or b"")

    def _expire(self, now: float) -> None:
        # Entries remain in insertion order so expiration never needs a scan.
        while self._turns and next(iter(self._turns.values()))[0] <= now:
            self._remove(next(iter(self._turns)))

    def publish(
        self, revision: str, citations: object, *, profile_digest: str | None = None,
        recorded_answer: object = None,
    ) -> str | None:
        if not isinstance(citations, list) or not 1 <= len(citations) <= 100:
            return None
        if profile_digest is not None and (not isinstance(profile_digest, str) or not _PROFILE.fullmatch(profile_digest)):
            return None
        rows: dict[str, dict] = {}
        for citation in citations:
            if not isinstance(citation, dict):
                return None
            ref = citation.get("ref_id")
            if not isinstance(ref, str) or not _REF.fullmatch(ref) or ref in rows:
                return None
            if any(
                not isinstance(citation.get(key), str) or len(citation[key]) > limit
                for key, limit in (("source", 4096), ("title", 4096), ("snippet", 1002))
            ):
                return None
            rows[ref] = {
                "ref_id": ref, "source": citation["source"], "title": citation["title"],
                "snippet": citation["snippet"], "locator": normalize_locator(citation.get("locator")),
            }
        payload = json.dumps(rows, separators=(",", ":")).encode("ascii")
        scope = uuid4().hex
        if profile_digest is not None:
            # The exported marker binds the recorded profile to this turn
            # without making low-entropy config/argument digests enumerable.
            profile_digest = hashlib.sha256(
                b"lightstack-recorded-profile/v1\0" + scope.encode("ascii") + profile_digest.encode("ascii")
            ).hexdigest()
        size = len(scope) + len(revision) + len(profile_digest or "") + len(payload)
        if size > self._max_bytes:
            return None
        answer_payload = None
        if recorded_answer is not None:
            retained = retain_recorded_answer(recorded_answer, list(rows))
            encoded = json.dumps({"text": retained.text, "status": retained.status}, separators=(",", ":")).encode("ascii")
            if size + len(encoded) > self._max_bytes:
                encoded = json.dumps({"text": None, "status": "answer_over_bound"}, separators=(",", ":")).encode("ascii")
            if size + len(encoded) <= self._max_bytes:
                answer_payload = encoded
                size += len(encoded)
        with self._lock:
            now = monotonic()
            self._expire(now)
            while self._turns and (
                len(self._turns) >= self._max_turns or self._bytes + size > self._max_bytes
            ):
                self._remove(next(iter(self._turns)))
            self._turns[scope] = (now + self._ttl, revision, profile_digest, payload, answer_payload)
            self._bytes += size
        return scope

    def get(self, scope: str, ref: str, revision: str | None) -> dict | None:
        if not _SCOPE.fullmatch(scope) or not _REF.fullmatch(ref):
            return None
        with self._lock:
            self._expire(monotonic())
            row = self._turns.get(scope)
            if row is None:
                return None
            _, expected, _, payload, _ = row
            if revision != expected:
                self._remove(scope)
                raise CitationStale()
        return json.loads(payload).get(ref)

    def packet(
        self, scope: str, refs: list[str], revision: str | None, *, include_answer: bool = False,
    ) -> dict | None:
        """Resolve all selected rows from one immutable stored turn, never by global ref."""
        selected = canonical_refs(refs)
        if not isinstance(scope, str) or not _SCOPE.fullmatch(scope):
            return None
        with self._lock:
            self._expire(monotonic())
            row = self._turns.get(scope)
            if row is None:
                return None
            _, expected, profile, payload, answer_payload = row
            if expected != revision:
                self._remove(scope)
                raise CitationStale()
        records = json.loads(payload)
        if profile is None or any(ref not in records for ref in selected):
            return None
        if include_answer:
            retained = RecordedAnswer(**json.loads(answer_payload)) if answer_payload is not None else RecordedAnswer(None, "answer_not_recorded")
            return build_answer_packet(scope, expected, profile, records, selected, retained)
        return build_evidence_packet(scope, expected, profile, records, selected)

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()
            self._bytes = 0
