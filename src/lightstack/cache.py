"""In-process retrieval evidence and persistent semantic answer caches.

Design (per production practice, e.g. Higress 2026):
- store question embedding + full answer payload in LanceDB
- lookup: cosine similarity above threshold (default 0.95)
- dynamic thresholding: questions with uncertainty markers ("maybe", "possibly",
  "do you think") require a stricter match (default 0.98) or bypass the cache
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from .provenance import normalize_locator
from .providers.embeddings import EmbeddingProvider, embed_for, role_space
from .types import RetrievedItem
from .utils import get_logger, now_iso

log = get_logger("lightstack.cache")


def _canonical_citations(citations: object) -> list[dict[str, Any]]:
    if not isinstance(citations, list) or not all(isinstance(c, dict) for c in citations):
        raise ValueError("invalid cached citations")
    return [{**c, "locator": normalize_locator(c.get("locator"))} for c in citations]

_UNCERTAINTY = re.compile(
    r"\b(maybe|possibly|perhaps|not sure|unsure|guess|think|might|could be|opinion)\b",
    re.IGNORECASE,
)


# A corpus writer marks the persistent revision before mutating indexes and
# again only after completing the operation. Interrupted/failed mutations
# conservatively bypass the cache. One index writer per root is still required.
def mark_corpus_revision(root: Path, *, ready: bool) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    value = f"{'ready' if ready else 'dirty'}:{uuid.uuid4().hex}"
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="ascii", dir=root, prefix=".cache-revision-", delete=False
        ) as stream:
            temp = Path(stream.name)
            stream.write(value)
        os.replace(temp, root / "cache-revision")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def corpus_cache_revision(root: Path) -> str | None:
    """Read a saved generation without reading source contents or contacting providers.

    Older roots have no marker and remain readable. Their completed manifest
    participates in the scope, but old unscoped cached answers are not reused.
    """
    try:
        marker = Path(root) / "cache-revision"
        revision = marker.read_text(encoding="ascii") if marker.exists() else "legacy"
        if revision != "legacy" and not re.fullmatch(r"ready:[0-9a-f]{32}", revision):
            return None
        manifest = Path(root) / "manifest.jsonl"
        digest = hashlib.sha256(manifest.read_bytes() if manifest.exists() else b"").hexdigest()
        # Do not publish a scope if a mutation started while reading the manifest.
        after = marker.read_text(encoding="ascii") if marker.exists() else "legacy"
        return f"{revision}:{digest}" if revision == after else None
    except (OSError, UnicodeError):
        return None


def ready_corpus_revision(root: Path) -> str | None:
    """Read the current direct-index generation, never accepting legacy or dirty roots."""
    try:
        with (Path(root) / "cache-revision").open(encoding="ascii") as stream:
            marker = stream.read(39)
        return marker if re.fullmatch(r"ready:[0-9a-f]{32}", marker) else None
    except (OSError, UnicodeError):
        return None


class RetrievalEvidenceCache:
    """Store detached retrieval snapshots, bounded by entry count and serialized bytes."""

    def __init__(self, max_entries: int, max_bytes: int):
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries: OrderedDict[str, bytes] = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def snapshot(self, key: str, items: list[RetrievedItem]) -> bytes | None:
        """Prepare an immutable candidate without admitting it to the cache."""
        if not items:
            return None
        remaining = self._max_bytes - len(key)
        data = bytearray(b"[")
        try:
            for index, item in enumerate(items):
                raw = asdict(item)
                raw["locator"] = normalize_locator(raw["locator"])
                # An oversized item cannot fit even before JSON's string escaping.
                if any(isinstance(value, str) and len(value) > remaining for value in raw.values()):
                    return None
                encoded = json.dumps(raw, separators=(",", ":"), allow_nan=False).encode("ascii")
                if len(data) + len(encoded) + bool(index) + 1 > remaining:
                    return None
                if index:
                    data.extend(b",")
                data.extend(encoded)
        except (TypeError, ValueError, RecursionError):
            return None
        data.extend(b"]")
        return bytes(data)

    def lookup(self, key: str) -> list[RetrievedItem] | None:
        with self._lock:
            payload = self._entries.get(key)
            if payload is None:
                return None
            self._entries.move_to_end(key)
        # Decode fresh objects (including locators) for every request.
        return [RetrievedItem(**row) for row in json.loads(payload)]

    def store(self, key: str, snapshot: bytes) -> None:
        size = len(key) + len(snapshot)
        if size > self._max_bytes:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= len(key) + len(previous)
            while self._entries and (
                len(self._entries) >= self._max_entries or self._bytes + size > self._max_bytes
            ):
                old_key, old_payload = self._entries.popitem(last=False)
                self._bytes -= len(old_key) + len(old_payload)
            self._entries[key] = snapshot
            self._bytes += size

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0


class SemanticCache:
    def __init__(
        self,
        root: Path,
        embeddings: EmbeddingProvider,
        threshold: float = 0.95,
        fuzzy_threshold: float = 0.98,
    ):
        self.dir = Path(root) / "qcache"
        self.embeddings = embeddings
        self.threshold = threshold
        self.fuzzy_threshold = fuzzy_threshold
        self._table = None
        self._table_lock = Lock()

    def _ensure_table(self):
        with self._table_lock:
            return self._open_table()

    def _open_table(self):
        if self._table is not None:
            return self._table
        import lancedb
        import pyarrow as pa

        db = lancedb.connect(str(self.dir))
        schema = pa.schema(
            [
                pa.field("question", pa.string()),
                pa.field("mode", pa.string()),
                pa.field("payload", pa.string()),
                pa.field("ts", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self.embeddings.dim)),
            ]
        )
        space = role_space(self.embeddings)
        table_name = "answers" if space is None else f"answers_role_{space}"
        self._table = db.create_table(table_name, schema=schema, mode="create", exist_ok=True)
        return self._table

    def _threshold_for(self, question: str) -> float:
        return self.fuzzy_threshold if _UNCERTAINTY.search(question or "") else self.threshold

    def lookup(self, question: str, mode: str = "auto") -> dict[str, Any] | None:
        try:
            if self.count() == 0:
                return None
            qvec = np.asarray(embed_for(self.embeddings, [question], "query")[0], dtype=np.float32)
            rows = (
                self._ensure_table()
                .search(qvec)
                .where("mode = '" + mode.replace("'", "''") + "'", prefilter=True)
                .limit(1)
                .to_list()
            )
            if not rows:
                return None
            row = rows[0]
            sim = 1.0 - float(row["_distance"]) / 2.0
            if not math.isfinite(sim) or sim < self._threshold_for(question):
                return None
            payload = json.loads(row["payload"])
            if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
                return None
            payload["citations"] = _canonical_citations(payload.get("citations", []))
            # A neighboring semantic query can refer to a different page or
            # spreadsheet row. Never reuse precise evidence across that gap.
            if any(c["locator"] is not None for c in payload["citations"]) and row["question"] != question:
                return None
            payload["cached"] = True
            payload["cache_similarity"] = round(sim, 4)
            log.info("semantic cache HIT sim=%.3f", sim)
            return payload
        except Exception as e:
            log.debug("cache lookup failed: %s", e)
            return None

    def store(
        self, question: str, mode: str, answer: str, citations: list[dict], steps: list[dict],
        *, confidence: float | None = None, manifest: dict[str, Any] | None = None,
    ) -> None:
        try:
            qvec = np.asarray(embed_for(self.embeddings, [question], "query")[0], dtype=np.float32)
            response: dict[str, Any] = {
                "answer": answer, "citations": _canonical_citations(citations), "steps": steps,
            }
            if confidence is not None:
                response["confidence"] = confidence
            if manifest is not None:
                response["manifest"] = manifest
            payload = json.dumps(response, ensure_ascii=False)
            self._ensure_table().add(
                [{"question": question, "mode": mode, "payload": payload, "ts": now_iso(), "vector": qvec}]
            )
        except Exception as e:
            log.debug("cache store failed: %s", e)

    def count(self) -> int:
        if self._table is None and not self.dir.exists():
            return 0
        try:
            return int(self._ensure_table().count_rows())
        except Exception:
            return 0

    def clear(self) -> None:
        self._table = None
        import shutil

        shutil.rmtree(self.dir, ignore_errors=True)
