"""Bounded sidecar-free local SQLite read observations.

This helper never opens a filesystem SQLite connection and never performs
recovery. Writers remain unchanged. A stable, sidecar-free rollback-mode main
file is copied into memory; unstable or unqualified observations fail closed.
"""

from __future__ import annotations

import os
import sqlite3
import stat
from pathlib import Path

from .errors import LightStackError


class LocalSnapshotUnavailable(LightStackError):
    def __init__(self):
        super().__init__("Stable local SQLite observation unavailable.")


def _file_identity(info: os.stat_result, max_bytes: int) -> tuple:
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or not 100 <= info.st_size <= max_bytes
        or (os.name == "posix" and stat.S_IMODE(info.st_mode) & 0o077)
    ):
        raise LocalSnapshotUnavailable()
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def _no_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            path.with_name(path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        raise LocalSnapshotUnavailable()


def read_quiescent_rollback_bytes(path: Path, *, max_bytes: int) -> bytes:
    """Observe an existing bounded rollback-mode ledger without opening SQLite.

    SQLite can create WAL sidecars even with a read-only URI. We instead read
    the existing main file twice and only deserialize a stable rollback-mode
    observation into memory. Hot/unsettled journals, WAL, symlinks and changes
    fail closed; this is not an inter-process lock or crash-recovery guarantee.
    """
    path = Path(path)
    if type(max_bytes) is not int or not 100 <= max_bytes <= 16 * 1024 * 1024:
        raise LocalSnapshotUnavailable()
    try:
        if path.parent.is_symlink() or not path.parent.is_dir() or path.is_symlink():
            raise LocalSnapshotUnavailable()
        _no_sidecars(path)
        before = _file_identity(path.lstat(), max_bytes)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as stream:
            if _file_identity(os.fstat(stream.fileno()), max_bytes) != before:
                raise LocalSnapshotUnavailable()
            first = stream.read(max_bytes + 1)
            if (
                len(first) != before[3] or first[:16] != b"SQLite format 3\x00"
                or first[18:20] != b"\x01\x01"
                or _file_identity(os.fstat(stream.fileno()), max_bytes) != before
            ):
                raise LocalSnapshotUnavailable()
            _no_sidecars(path)
            stream.seek(0)
            if stream.read(max_bytes + 1) != first or _file_identity(os.fstat(stream.fileno()), max_bytes) != before:
                raise LocalSnapshotUnavailable()
        _no_sidecars(path)
        if _file_identity(path.lstat(), max_bytes) != before:
            raise LocalSnapshotUnavailable()
        return first
    except (OSError, ValueError, RuntimeError):
        raise LocalSnapshotUnavailable() from None


def deserialize_rollback_observation(
    data: bytes, *, max_bytes: int, check_same_thread: bool = True,
) -> sqlite3.Connection:
    """Open only an in-memory query-only SQLite copy; never create sidecars."""
    if (
        type(max_bytes) is not int or not 100 <= max_bytes <= 16 * 1024 * 1024
        or not isinstance(data, bytes) or not 100 <= len(data) <= max_bytes
        or data[:16] != b"SQLite format 3\x00" or data[18:20] != b"\x01\x01"
    ):
        raise LocalSnapshotUnavailable()
    connection = None
    try:
        connection = sqlite3.connect(":memory:", check_same_thread=check_same_thread)
        connection.deserialize(data)
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA temp_store=MEMORY")
        if [row[0] for row in connection.execute("PRAGMA quick_check(1)")] != ["ok"]:
            raise LocalSnapshotUnavailable()
        return connection
    except Exception:
        if connection is not None:
            connection.close()
        raise LocalSnapshotUnavailable() from None


def open_quiescent_rollback_snapshot(path: Path, *, max_bytes: int) -> sqlite3.Connection:
    """Bounded stable observation, no persistent database open or mutation."""
    return deserialize_rollback_observation(
        read_quiescent_rollback_bytes(path, max_bytes=max_bytes), max_bytes=max_bytes,
    )
