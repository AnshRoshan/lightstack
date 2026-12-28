"""Bounded read-only corpus publication admission; not cross-process atomicity."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from pathlib import Path
from threading import Lock

from .errors import LightStackError

_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_MANIFEST_ROWS = 5_000
_READY = re.compile(rb"ready:[0-9a-f]{32}")


class CorpusRecoveryRequired(LightStackError):
    code = "corpus_recovery_required"

    def __init__(self):
        super().__init__("The indexed corpus is incomplete or unverified; inspect it and repair or rebuild before retrieval.")


def _signature(path: Path) -> tuple[int, ...] | None:
    if path.is_symlink():
        raise CorpusRecoveryRequired()
    if not path.exists():
        return None
    if not path.is_file():
        raise CorpusRecoveryRequired()
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _bounded_read(path: Path, limit: int) -> bytes | None:
    before = _signature(path)
    if before is None:
        return None
    if before[2] > limit:
        raise CorpusRecoveryRequired()
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if not stat.S_ISREG(info.st_mode) or identity != before:
            raise CorpusRecoveryRequired()
        value = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
        final = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
    if len(value) > limit or len(value) != before[2] or final != before or _signature(path) != before:
        raise CorpusRecoveryRequired()
    return value


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CorpusRecoveryRequired()
        result[key] = value
    return result


def _reject_constant(_value):
    raise CorpusRecoveryRequired()


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise CorpusRecoveryRequired()
    return number


def _check_manifest(value: bytes) -> int:
    lines = value.splitlines()
    if len(lines) > _MAX_MANIFEST_ROWS:
        raise CorpusRecoveryRequired()
    paths: set[str] = set()
    ids: set[str] = set()
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=_unique_fields, parse_constant=_reject_constant, parse_float=_finite_float)
        if not isinstance(row, dict):
            raise CorpusRecoveryRequired()
        source, identity, chunks = row.get("path"), row.get("doc_id"), row.get("chunks")
        if (
            not isinstance(source, str) or not source.strip() or len(source) > 4096 or "\x00" in source or source in paths
            or not isinstance(identity, str) or not identity.strip() or len(identity) > 1024 or "\x00" in identity or identity in ids
            or type(chunks) is not int or chunks < 0
            or ("pending" in row and row["pending"] is not False)
            or ("retired_ids" in row and row["retired_ids"] != [])
            or any(key in row and type(row[key]) is not bool for key in ("graph_pending", "graph_stale", "graph_indexed"))
        ):
            raise CorpusRecoveryRequired()
        paths.add(source)
        ids.add(identity)
    return len(ids)


def _native_artifacts(root: Path) -> bool:
    for name in ("lexical", "vector"):
        path = root / name
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise CorpusRecoveryRequired()
        if path.exists() and any(path.iterdir()):
            return True
    return False


class CorpusPublicationGuard:
    """Cache only positive admission at one unchanged ready/legacy manifest signature.

    The service's in-process read/write gate is required. A separate writer
    process is unsupported; these checks are not a filesystem transaction.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = Lock()
        self._verified: tuple[bytes | None, tuple[int, ...]] | None = None

    def require(self) -> None:
        marker_path, manifest_path = self.root / "cache-revision", self.root / "manifest.jsonl"
        try:
            with self._lock:
                marker = _bounded_read(marker_path, 64)
                if marker is not None and _READY.fullmatch(marker) is None:
                    raise CorpusRecoveryRequired()
                signature = _signature(manifest_path)
                if signature is None:
                    # Fresh/reset empty roots may have neither manifest nor
                    # stores. Native artifacts without their journal are not
                    # authenticated by a marker.
                    if _native_artifacts(self.root):
                        raise CorpusRecoveryRequired()
                    self._verified = None
                elif self._verified != (marker, signature):
                    manifest = _bounded_read(manifest_path, _MAX_MANIFEST_BYTES)
                    if manifest is None:
                        raise CorpusRecoveryRequired()
                    row_count = _check_manifest(manifest)
                    if _signature(manifest_path) != signature:
                        raise CorpusRecoveryRequired()
                    if row_count == 0 and _native_artifacts(self.root):
                        raise CorpusRecoveryRequired()
                    # Do not cache empty admission; native artifacts could
                    # appear without the empty manifest signature changing.
                    self._verified = (marker, signature) if row_count else None
                if _bounded_read(marker_path, 64) != marker:
                    raise CorpusRecoveryRequired()
        except CorpusRecoveryRequired:
            self._verified = None
            raise
        except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
            self._verified = None
            raise CorpusRecoveryRequired() from None
