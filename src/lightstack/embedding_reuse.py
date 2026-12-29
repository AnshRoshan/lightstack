"""Opt-in, bounded local content-addressed embeddings for ingestion only.

The caller must supply the validated existing index embedding-profile digest
and, when available, its known vector dimension. No raw chunk text or provider
configuration is persisted. The SQLite file still contains sensitive derived
vectors and content digests, so it belongs in the same private index root.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .errors import ProviderError
from .providers.embeddings import EmbeddingProvider, embed_for, role_space

MAX_BATCH_KEYS = 4096
MAX_TEXT_BYTES = 1024 * 1024
MAX_VECTOR_DIM = 65_536
CACHE_FILENAME = "embedding-reuse-v1.sqlite3"
DEFAULT_MAX_ENTRIES = 10_000
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_PROFILE = re.compile(r"[0-9a-f]{64}")
_DOMAIN = b"lightstack-embedding-reuse-v1\x00"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    entry_id INTEGER PRIMARY KEY,
    profile TEXT NOT NULL,
    content_key TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    vector BLOB NOT NULL,
    checksum TEXT NOT NULL,
    UNIQUE(profile, content_key, dimension)
)
"""


def _content_key(profile: str, text: str) -> str | None:
    try:
        data = text.encode("utf-8", errors="strict")
    except UnicodeError:
        return None
    if len(data) > MAX_TEXT_BYTES:
        return None
    return hashlib.sha256(_DOMAIN + bytes.fromhex(profile) + data).hexdigest()


def _checksum(key: str, dimension: int, blob: bytes) -> str:
    return hashlib.sha256(
        _DOMAIN + key.encode("ascii") + dimension.to_bytes(4, "big") + blob
    ).hexdigest()


def _checked_matrix(provider: EmbeddingProvider, texts: list[str], expected_dim: int | None) -> np.ndarray:
    try:
        matrix = np.asarray(embed_for(provider, texts, "document"), dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProviderError("embedding response is not a numeric matrix") from exc
    if (
        matrix.ndim != 2 or matrix.shape[0] != len(texts)
        or not matrix.shape[1] or (expected_dim is not None and matrix.shape[1] != expected_dim)
        or not np.isfinite(matrix).all()
    ):
        raise ProviderError("embedding response has invalid count, dimension, or values")
    provider_dim = getattr(provider, "dim", 0)
    if provider_dim and provider_dim != matrix.shape[1]:
        raise ProviderError("embedding response differs from the provider dimension")
    return matrix


def _decode(row: tuple | None, key: str, dimension: int) -> np.ndarray | None:
    if row is None:
        return None
    payload, checksum = row
    if (
        not isinstance(payload, bytes) or len(payload) != dimension * 4
        or checksum != _checksum(key, dimension, payload)
    ):
        return None
    vector = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
    return vector if np.isfinite(vector).all() else None


class EmbeddingReuseCache:
    """Best-effort SQLite cache; failure to cache never replaces valid embeddings.

    Eviction is oldest insertion first, not access-based, so pure hits are
    read-only. The vector payload and entry count are bounded; SQLite's database
    page cap also bounds metadata/index space. Transient rollback journals may
    add storage during a transaction. Calls over the key/text limits bypass the
    cache entirely. A still-unknown dimension cannot consume saved vectors;
    the provider must establish that dimension with a fresh result (or the
    caller must supply a validated existing index dimension). A declared
    model name or endpoint can still be mutable; users must reset/remove this
    cache when weights change under an unchanged profile.
    """

    def __init__(
        self, root: Path, *, max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ):
        if (
            type(max_entries) is not int or not 1 <= max_entries <= 100_000
            or type(max_bytes) is not int or not 4 <= max_bytes <= 1024 * 1024 * 1024
        ):
            raise ValueError("embedding reuse limits are out of range")
        self.path = Path(root) / CACHE_FILENAME
        self.max_entries = max_entries
        self.max_bytes = max_bytes

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(
                self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600,
            )
            os.close(fd)
        except FileExistsError:
            if not stat.S_ISREG(self.path.lstat().st_mode):
                raise OSError("embedding reuse cache must be a regular file") from None
        conn = sqlite3.connect(self.path, timeout=0.25)
        try:
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute("PRAGMA journal_mode=DELETE")
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("PRAGMA auto_vacuum=FULL")
            page_size = conn.execute("PRAGMA page_size").fetchone()[0]
            limit = self.max_bytes + self.max_entries * 512 + 256 * 1024
            conn.execute(f"PRAGMA max_page_count={max(64, limit // page_size)}")
            conn.execute(_SCHEMA)
            yield conn
        finally:
            conn.close()

    def _lookup(self, profile: str, keys: list[str], dimension: int) -> dict[str, np.ndarray]:
        if dimension > MAX_VECTOR_DIM or dimension * 4 > self.max_bytes:
            return {}
        result = {}
        try:
            with self._connect() as conn:
                # Verify changed limits before consuming old rows.
                total, size = conn.execute(
                    "SELECT count(*), coalesce(sum(length(vector)), 0) FROM entries"
                ).fetchone()
                if total > self.max_entries or size > self.max_bytes:
                    return {}
                for key in keys:
                    row = conn.execute(
                        "SELECT vector, checksum FROM entries "
                        "WHERE profile=? AND content_key=? AND dimension=?",
                        (profile, key, dimension),
                    ).fetchone()
                    vector = _decode(row, key, dimension)
                    if vector is not None:
                        result[key] = vector
        except (sqlite3.Error, OSError, TypeError, ValueError, OverflowError):
            # The index's embedding provider remains the authority.
            return {}
        return result

    def _save(self, profile: str, vectors: dict[str, np.ndarray], dimension: int) -> None:
        if not vectors or dimension > MAX_VECTOR_DIM:
            return
        entry_bytes = dimension * 4
        capacity = min(self.max_entries, self.max_bytes // entry_bytes)
        if not capacity:
            return
        items = list(vectors.items())[-capacity:]
        try:
            with self._connect() as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                for key, _ in items:
                    conn.execute(
                        "DELETE FROM entries WHERE profile=? AND content_key=? AND dimension=?",
                        (profile, key, dimension),
                    )
                count, size = conn.execute(
                    "SELECT count(*), coalesce(sum(length(vector)), 0) FROM entries"
                ).fetchone()
                last = None
                for entry_id, length in conn.execute(
                    "SELECT entry_id, length(vector) FROM entries ORDER BY entry_id"
                ):
                    if count + len(items) <= self.max_entries and size + entry_bytes * len(items) <= self.max_bytes:
                        break
                    count -= 1
                    size -= length
                    last = entry_id
                if last is not None:
                    conn.execute("DELETE FROM entries WHERE entry_id<=?", (last,))
                for key, vector in items:
                    blob = np.asarray(vector, dtype="<f4").tobytes()
                    conn.execute(
                        "INSERT INTO entries(profile, content_key, dimension, vector, checksum) VALUES (?, ?, ?, ?, ?)",
                        (profile, key, dimension, blob, _checksum(key, dimension, blob)),
                    )
        except (sqlite3.Error, OSError, TypeError, ValueError, OverflowError):
            return

    def embed(
        self, provider: EmbeddingProvider, texts: list[str], *, profile: str,
        expected_dim: int | None = None,
    ) -> np.ndarray:
        """Preserve original ordering, but embed each distinct cache miss once."""
        if not isinstance(profile, str) or not _PROFILE.fullmatch(profile):
            raise ValueError("embedding reuse requires the exact index embedding-profile SHA-256")
        actual_space = role_space(provider)
        if actual_space is not None and actual_space != profile:
            raise ProviderError("embedding reuse profile does not match the role-aware provider")
        provider_dim = getattr(provider, "dim", 0)
        if type(provider_dim) is not int or provider_dim < 0:
            raise ProviderError("invalid embedding provider dimension")
        if expected_dim is not None and (type(expected_dim) is not int or expected_dim <= 0):
            raise ProviderError("invalid expected embedding dimension")
        if expected_dim and provider_dim and expected_dim != provider_dim:
            raise ProviderError("embedding provider differs from the expected dimension")
        dimension = expected_dim or provider_dim or None
        if not texts:
            return np.zeros((0, dimension or 1), dtype=np.float32)
        if len(texts) > MAX_BATCH_KEYS:
            return _checked_matrix(provider, texts, dimension)

        # Preserve exact bytes, including case, line endings and whitespace.
        keys = [_content_key(profile, text) for text in texts]
        if any(key is None for key in keys):
            return _checked_matrix(provider, texts, dimension)
        distinct = dict(zip(keys, texts, strict=True))
        result = self._lookup(profile, list(distinct), dimension) if dimension is not None else {}
        missed = [key for key in distinct if key not in result]
        if missed:
            matrix = _checked_matrix(provider, [distinct[key] for key in missed], dimension)
            dimension = int(matrix.shape[1])
            fresh = dict(zip(missed, matrix, strict=True))
            result.update(fresh)
            self._save(profile, fresh, dimension)
        return np.stack([result[key] for key in keys]).astype(np.float32, copy=False)
