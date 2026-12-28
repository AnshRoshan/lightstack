"""Ephemeral, answer-scoped copies of already disclosed citation evidence."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from threading import Lock
from time import monotonic
from uuid import uuid4

from .provenance import normalize_locator

_SCOPE = re.compile(r"[0-9a-f]{32}")
_REF = re.compile(r"S[1-9][0-9]{0,5}")


class CitationStale(Exception):
    """The answer belongs to a different corpus generation."""


class CitationSnapshots:
    def __init__(self, *, max_turns: int = 128, max_bytes: int = 2 * 1024 * 1024, ttl: float = 1800):
        self._turns: OrderedDict[str, tuple[float, str, bytes]] = OrderedDict()
        self._max_turns = max_turns
        self._max_bytes = max_bytes
        self._ttl = ttl
        self._bytes = 0
        self._lock = Lock()

    def _remove(self, scope: str) -> None:
        _, revision, payload = self._turns.pop(scope)
        self._bytes -= len(scope) + len(revision) + len(payload)

    def _expire(self, now: float) -> None:
        # Entries remain in insertion order so expiration never needs a scan.
        while self._turns and next(iter(self._turns.values()))[0] <= now:
            self._remove(next(iter(self._turns)))

    def publish(self, revision: str, citations: object) -> str | None:
        if not isinstance(citations, list) or not 1 <= len(citations) <= 100:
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
        size = len(scope) + len(revision) + len(payload)
        if size > self._max_bytes:
            return None
        with self._lock:
            now = monotonic()
            self._expire(now)
            while self._turns and (
                len(self._turns) >= self._max_turns or self._bytes + size > self._max_bytes
            ):
                self._remove(next(iter(self._turns)))
            self._turns[scope] = (now + self._ttl, revision, payload)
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
            _, expected, payload = row
            if revision != expected:
                self._remove(scope)
                raise CitationStale()
        return json.loads(payload).get(ref)

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()
            self._bytes = 0
