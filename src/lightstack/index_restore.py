"""Restore verified logical evidence into a new local index, never overwrite."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .cache import mark_corpus_revision
from .index_backup import (
    _FORMAT_V2,
    MAX_BACKUP_BYTES,
    MAX_METADATA_BYTES,
    MAX_ROW_BYTES,
    BackupError,
    _json,
    _lexical_rows,
    _manifest_members,
    _native_lexical_profile,
    _payload,
    _validate_membership,
    _validate_v2_evidence,
    _vector_rows,
    verify_index_backup,
)
from .index_doctor import inspect_index
from .publication_guard import CorpusPublicationGuard
from .stores.lexical import LEGACY_PROFILE, LexicalStore
from .stores.vector import VectorStore
from .writer_journal import _parse_rows, require_ready_writer_manifest

_ARCHIVE_LIMIT = MAX_BACKUP_BYTES + MAX_METADATA_BYTES + 4096
_BATCH_ROWS = 128
_BATCH_BYTES = 4 * 1024 * 1024


def _explicit_path(value: Path) -> Path:
    path = Path(value)
    if ".." in path.parts:
        raise BackupError("restore paths must be explicit and non-symlinked")
    path = path.absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise BackupError("restore paths must be explicit and non-symlinked")
    return path


def _inside_index(destination: Path) -> bool:
    # The archive intentionally does not store the old absolute index root.
    # Refuse creating a nested index inside a recognized existing index tree.
    for parent in destination.parents:
        if any((parent / name).exists() or (parent / name).is_symlink()
               for name in ("manifest.jsonl", "cache-revision", "graph.db")):
            return True
        if (parent / "lexical").is_dir() and (parent / "vector").is_dir():
            return True
    return False


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _snapshot_archive(source: Path, target: Path) -> None:
    """Copy an exact bounded regular file to a private immutable restore input."""
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > _ARCHIVE_LIMIT:
        raise BackupError("invalid or oversized local backup archive")
    fd = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as incoming:
        if _signature(os.fstat(incoming.fileno())) != _signature(before):
            raise BackupError("backup changed before restore verification")
        target_fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(target_fd, "wb") as staged:
            size = 0
            while chunk := incoming.read(1024 * 1024):
                size += len(chunk)
                if size > _ARCHIVE_LIMIT or size > before.st_size:
                    raise BackupError("backup changed or exceeded restore size limit")
                staged.write(chunk)
            if (
                size != before.st_size
                or _signature(os.fstat(incoming.fileno())) != _signature(before)
                or _signature(source.lstat()) != _signature(before)
            ):
                raise BackupError("backup changed during restore verification")
            staged.flush()
            os.fsync(staged.fileno())
    # The verifier and materializer only open this closed snapshot for reads.
    # On platforms with ordinary POSIX modes it contains no write bits.
    os.chmod(target, stat.S_IRUSR)


def _snapshot_fingerprint(path: Path) -> tuple[tuple[int, ...], str]:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > _ARCHIVE_LIMIT:
        raise BackupError("private restore snapshot is unavailable")
    if os.name == "posix" and before.st_mode & 0o222:
        raise BackupError("private restore snapshot is no longer read-only")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    digest = hashlib.sha256()
    size = 0
    with os.fdopen(fd, "rb") as stream:
        if _signature(os.fstat(stream.fileno())) != _signature(before):
            raise BackupError("private restore snapshot changed")
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            if size > _ARCHIVE_LIMIT or size > before.st_size:
                raise BackupError("private restore snapshot exceeded its verified size")
            digest.update(chunk)
        if (
            size != before.st_size or _signature(os.fstat(stream.fileno())) != _signature(before)
            or _signature(path.lstat()) != _signature(before)
        ):
            raise BackupError("private restore snapshot changed")
    return _signature(before), digest.hexdigest()


def _rows(stream):
    while line := stream.readline(MAX_ROW_BYTES + 1):
        if len(line) > MAX_ROW_BYTES or not line.endswith(b"\n"):
            raise BackupError("invalid backup row encoding")
        row = json.loads(line)
        if _json(row) + b"\n" != line:
            raise BackupError("noncanonical backup row")
        yield row


def _restore_member(root: Path, archive: zipfile.ZipFile, kind: str, max_bytes: int, *,
                    lexical_profile: str = LEGACY_PROFILE, manifest_rows: list[dict] | None = None):
    store = LexicalStore(root, profile=lexical_profile) if kind == "lexical" else VectorStore(root)
    batch: list[dict] = []
    size = 0

    def flush():
        nonlocal size
        if not batch:
            return
        if kind == "lexical":
            store.add(batch)
        else:
            rows = [{key: value for key, value in row.items() if key != "vector"} for row in batch]
            matrix = np.asarray([row["vector"] for row in batch], dtype=np.float32)
            store.add(rows, matrix)
        batch.clear()
        size = 0

    def write(encoded: bytes):
        nonlocal size
        if batch and (len(batch) >= _BATCH_ROWS or size + len(encoded) > _BATCH_BYTES):
            flush()
        batch.append(json.loads(encoded))
        size += len(encoded)

    with archive.open(f"{kind}.jsonl", "r") as source:
        result = _payload(_rows(source), kind, write, max_bytes=max_bytes, manifest_rows=manifest_rows)
    flush()
    if kind == "lexical" and manifest_rows is not None and result[0]["rows"] == 0:
        # V2 explicitly binds the persisted lexical schema even after deleting
        # all active chunks. An empty restore must retain that profile too.
        store._open()
    return result


def restore_index_backup(
    archive_path: Path, destination: Path, *, writers_stopped: bool = False,
) -> dict[str, Any]:
    """Create one fresh supported lexical/vector index from a verified local ZIP.

    The output never includes models, configuration, graph data or source
    files. The caller must explicitly confirm quiescence; this is not a
    global process lock. A failed restore is left isolated and dirty, never
    repaired automatically or made ready merely because writes completed.
    """
    if writers_stopped is not True:
        raise BackupError("stop all writers and explicitly confirm writers_stopped")
    source, target = _explicit_path(Path(archive_path)), _explicit_path(Path(destination))
    if target.exists() or target.is_symlink() or not target.parent.is_dir():
        raise BackupError("restore destination must be a new path in an existing directory")
    if source.is_relative_to(target) or target.is_relative_to(source) or _inside_index(target):
        raise BackupError("restore destination overlaps an existing index or backup")
    created_identity: tuple[int, int] | None = None
    attempted_ready = False

    def owns_target() -> bool:
        try:
            current = target.lstat()
            return stat.S_ISDIR(current.st_mode) and (current.st_dev, current.st_ino) == created_identity
        except OSError:
            return False

    try:
        with tempfile.TemporaryDirectory(prefix=".lightstack-restore-", dir=target.parent) as staging:
            snapshot = Path(staging) / "verified.zip"
            _snapshot_archive(source, snapshot)
            fingerprint = _snapshot_fingerprint(snapshot)
            report = verify_index_backup(snapshot)
            if _snapshot_fingerprint(snapshot) != fingerprint:
                raise BackupError("private restore snapshot changed after verification")
            with zipfile.ZipFile(snapshot, "r") as archive:
                metadata = json.loads(archive.read("backup.json"))
                manifest = archive.read("manifest.jsonl")
                format = metadata["format"]
                expected, manifest_rows = _manifest_members(manifest, format=format)
                rows_v2 = manifest_rows if format == _FORMAT_V2 else None
                lexical_profile = metadata["lexical_profile"] if rows_v2 is not None else LEGACY_PROFILE
                # Require the journal grammar this version of the reader and
                # writer actually admit, not merely the historical ZIP grammar.
                require_ready_writer_manifest(manifest)
                _parse_rows(manifest, {})
                for row in manifest_rows:
                    recorded = Path(row["path"])
                    if recorded.is_absolute():
                        # Use only the recorded lexical path, never resolve or
                        # open source files (which may no longer exist).
                        recorded = Path(os.path.abspath(recorded))
                        if target.is_relative_to(recorded) or recorded.is_relative_to(target):
                            raise BackupError("restore destination overlaps a recorded source path")

                # Exclusive mkdir is the no-overwrite publication boundary.
                # Unlike rename on some filesystems it cannot replace an empty directory.
                os.mkdir(target, mode=0o700)
                info = target.lstat()
                created_identity = (info.st_dev, info.st_ino)
                mark_corpus_revision(target, ready=False)
                with (target / "manifest.jsonl").open("xb") as journal:
                    journal.write(manifest)
                    journal.flush()
                    os.fsync(journal.fileno())

                observed: dict[str, str] = {}
                states = {}
                remaining = MAX_BACKUP_BYTES - len(manifest) - len(archive.read("cache-revision"))
                for kind in ("lexical", "vector"):
                    options = {"lexical_profile": lexical_profile, "manifest_rows": rows_v2} if rows_v2 is not None else {}
                    member, observed[kind], states[kind] = _restore_member(target, archive, kind, remaining, **options)
                    if _json(member) != _json(metadata["members"][f"{kind}.jsonl"]):
                        raise BackupError("verified archive member changed during restore")
                    remaining -= member["bytes"]
                _validate_membership(expected, states["lexical"], states["vector"])
                marker = archive.read("cache-revision")
                if rows_v2 is not None:
                    _validate_v2_evidence(rows_v2, states["lexical"], states["vector"], marker)
                if states["vector"]["dimension"] != metadata["dimension"]:
                    raise BackupError("restored vector dimension differs from verified backup")
            if _snapshot_fingerprint(snapshot) != fingerprint:
                raise BackupError("private restore snapshot changed during materialization")

            # Re-read the actual native stores. Their row order may differ, but
            # every canonical logical row (including vector values) must match.
            native_states = {}

            def lexical_rows(path):
                return _lexical_rows(path, profile=lexical_profile, strict=True) if rows_v2 is not None else _lexical_rows(path)

            def vector_rows(path):
                return _vector_rows(path, strict=True) if rows_v2 is not None else _vector_rows(path)

            for kind, rows in (("lexical", lexical_rows), ("vector", vector_rows)):
                member, digest, native_states[kind] = _payload(rows(target), kind, manifest_rows=rows_v2)
                if digest != observed[kind] or member["rows"] != metadata["members"][f"{kind}.jsonl"]["rows"]:
                    raise BackupError("rebuilt native index does not match verified logical rows")
            _validate_membership(expected, native_states["lexical"], native_states["vector"])
            if rows_v2 is not None:
                if _native_lexical_profile(target) != lexical_profile:
                    raise BackupError("rebuilt native lexical profile differs")
                _validate_v2_evidence(rows_v2, native_states["lexical"], native_states["vector"], marker)
            if native_states["vector"]["dimension"] != metadata["dimension"]:
                raise BackupError("rebuilt native vector dimension differs")
            diagnostic = inspect_index(target)
            if (
                not owns_target() or (target / "manifest.jsonl").read_bytes() != manifest
                or {finding["code"] for finding in diagnostic["findings"]} != {"publication_pending"}
                or _snapshot_fingerprint(snapshot) != fingerprint
            ):
                raise BackupError("rebuilt index failed pre-publication verification")
            # Never inherit a previous generation token. Publish a new ready
            # generation only after exact native projection and journal checks.
            attempted_ready = True
            mark_corpus_revision(target, ready=True)
            CorpusPublicationGuard(target).require()
            return {
                **report, "status": "restored", "destination": str(target),
                "verification": "exact restored logical rows, vector values, journal and native index identities; no authenticity or source freshness guarantee",
                "source_paths_opened": False, "active_index_changed": False,
            }
    except Exception as exc:
        if attempted_ready and created_identity is not None and owns_target():
            # Preserve the isolated destination for operator inspection.
            # In particular, never recursively delete or replace a path here.
            try:
                mark_corpus_revision(target, ready=False)
            except OSError:
                # The failed output remains a separate new destination;
                # never replace another path in an attempted recovery.
                pass
        if isinstance(exc, BackupError):
            raise
        raise BackupError("local index restore failed; no existing index was replaced") from exc
