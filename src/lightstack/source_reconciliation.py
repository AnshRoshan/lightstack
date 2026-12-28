"""Non-destructive, bounded source reconciliation against exact byte receipts.

Legacy manifest hashes describe extracted content, not file bytes. No model,
index mutation, file write, deletion, or inferred move participates.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from .errors import LightStackError

_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_MANIFEST_ROWS = 5000
_MAX_RELATIVE_PATH = 4096
_MARKER = re.compile(r"ready:[0-9a-f]{32}\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_CHUNK_BYTES = 64 * 1024


class ReconcileError(LightStackError):
    pass


@dataclass(frozen=True, slots=True)
class ScanLimits:
    max_files: int = 5000
    max_entries: int = 10_000
    max_depth: int = 32
    max_file_bytes: int = 50 * 1024 * 1024
    max_total_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        maxima = (
            (self.max_files, 5000), (self.max_entries, 10_000), (self.max_depth, 32),
            (self.max_file_bytes, 50 * 1024 * 1024), (self.max_total_bytes, 256 * 1024 * 1024),
        )
        if any(type(value) is not int or not 1 <= value <= maximum for value, maximum in maxima):
            raise ReconcileError("source reconciliation limits are outside supported bounds")


@dataclass(frozen=True, slots=True)
class SourceByteReceipt:
    size: int
    sha256: str

    def metadata(self) -> dict:
        return {"method": "source-bytes-v1", "bytes": self.size, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class SourceChange:
    relative_path: str
    status: Literal["unchanged", "new", "changed", "missing", "unknown"]
    document_id: str | None
    current: SourceByteReceipt | None
    previous: SourceByteReceipt | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ByteIdentityGroup:
    receipt: SourceByteReceipt
    current_paths: tuple[str, ...]
    previous_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Reconciliation:
    selected_root: str
    ready_marker: str
    changes: tuple[SourceChange, ...]
    byte_identity_groups: tuple[ByteIdentityGroup, ...]
    unscoped_prior_rows: int
    scanned_bytes: int

    def report(self) -> dict:
        value = asdict(self)
        value["counts"] = dict(Counter(row.status for row in self.changes))
        value["operation"] = "dry-run-only"
        value["byte_identity_scope"] = "equal SHA-256 and byte length; no move/copy/delete inferred"
        return value


def receipt_from_metadata(value: object) -> SourceByteReceipt | None:
    if not isinstance(value, dict) or set(value) != {"method", "bytes", "sha256"}:
        return None
    size, digest = value["bytes"], value["sha256"]
    if value["method"] != "source-bytes-v1" or type(size) is not int or size < 0 or size > 50 * 1024 * 1024:
        return None
    if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
        return None
    return SourceByteReceipt(size, digest)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ReconcileError("prior manifest has duplicate field names")
        result[key] = value
    return result


def _prior_rows(manifest: bytes, ready_marker: str) -> list[dict]:
    # The caller reads the same ready publication marker before and after its
    # stable manifest snapshot and rechecks it after this read-only operation.
    if not isinstance(ready_marker, str) or _MARKER.fullmatch(ready_marker) is None:
        raise ReconcileError("source reconciliation requires a committed publication snapshot")
    if not isinstance(manifest, bytes) or len(manifest) > _MAX_MANIFEST_BYTES:
        raise ReconcileError("prior manifest exceeds byte limit")
    rows = []
    paths: set[str] = set()
    ids: set[str] = set()
    try:
        lines = manifest.splitlines()
        if len(lines) > _MAX_MANIFEST_ROWS:
            raise ReconcileError("prior manifest exceeds row limit")
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=_pairs)
            if not isinstance(row, dict):
                raise ReconcileError("invalid prior manifest source row")
            path, doc_id, chunks = row.get("path"), row.get("doc_id"), row.get("chunks")
            if (
                not isinstance(path, str) or not path or path == "." or len(path) > _MAX_RELATIVE_PATH or "\x00" in path
                or not isinstance(doc_id, str) or not doc_id or len(doc_id) > 1024
                or path in paths or doc_id in ids or type(chunks) is not int or chunks < 0
                or ("pending" in row and row["pending"] is not False) or row.get("retired_ids")
            ):
                raise ReconcileError("invalid, duplicate or uncommitted prior source row")
            paths.add(path)
            ids.add(doc_id)
            rows.append(row)
    except (UnicodeError, ValueError, TypeError, RecursionError) as exc:
        raise ReconcileError("prior manifest could not be read safely") from exc
    return rows


def _signature(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _same(before: os.stat_result, after: os.stat_result) -> bool:
    return _signature(before) == _signature(after)


def _platform_check() -> None:
    # Never fall back to a Path.resolve + open sequence that can follow a
    # replaced symlink. Windows reparse-point support needs its own adapter.
    if (
        os.name != "posix" or not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY")
        or os.open not in os.supports_dir_fd or os.stat not in os.supports_dir_fd
        or os.stat not in os.supports_follow_symlinks or os.scandir not in os.supports_fd
    ):
        raise ReconcileError("safe descriptor-relative source scanning is unavailable on this platform")


def _absolute_root(selected_root: str | Path) -> Path:
    raw = Path(selected_root)
    if ".." in raw.parts:
        raise ReconcileError("select an explicit root without parent traversal")
    root = Path(os.path.abspath(raw))
    if root == root.parent or len(str(root)) > _MAX_RELATIVE_PATH:
        raise ReconcileError("select a bounded non-root source directory")
    return root


def _open_root(root: Path) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(root.anchor, flags)
    try:
        for part in root.parts[1:]:
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


class _Scanner:
    def __init__(self, limits: ScanLimits):
        self.limits = limits
        self.entries = 0
        self.bytes_read = 0
        self.receipts: dict[str, SourceByteReceipt] = {}
        self.root_device: int | None = None

    def _file(self, parent: int, name: str, info: os.stat_result, relative: str) -> None:
        if len(self.receipts) >= self.limits.max_files:
            raise ReconcileError("source file count exceeds bound")
        if info.st_size < 0 or info.st_size > self.limits.max_file_bytes:
            raise ReconcileError("source file exceeds byte limit")
        if self.bytes_read + info.st_size > self.limits.max_total_bytes:
            raise ReconcileError("source snapshot exceeds total byte limit")
        flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(name, flags, dir_fd=parent)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or not _same(info, opened):
                raise ReconcileError("source identity changed while opening")
            digest = hashlib.sha256()
            count = 0
            while True:
                # At expected EOF, read one byte to detect growth. Never
                # consume unbounded input if a file changes during scanning.
                amount = min(_CHUNK_BYTES, info.st_size - count + 1)
                data = os.read(fd, amount)
                if not data:
                    break
                count += len(data)
                if count > info.st_size:
                    raise ReconcileError("source changed while reading")
                digest.update(data)
            after = os.fstat(fd)
            named = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if count != info.st_size or not _same(opened, after) or not _same(after, named):
                raise ReconcileError("source identity changed during scan")
            self.receipts[relative] = SourceByteReceipt(count, digest.hexdigest())
            self.bytes_read += count
        finally:
            os.close(fd)

    def directory(self, fd: int, prefix: str = "", depth: int = 0) -> None:
        if depth > self.limits.max_depth:
            raise ReconcileError("source directory depth exceeds bound")
        before = os.fstat(fd)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        with os.scandir(fd) as entries:
            for entry in entries:
                self.entries += 1
                if self.entries > self.limits.max_entries:
                    raise ReconcileError("source directory entry count exceeds bound")
                relative = f"{prefix}/{entry.name}" if prefix else entry.name
                if len(relative) > _MAX_RELATIVE_PATH or any(ord(char) < 32 or ord(char) == 127 for char in relative):
                    raise ReconcileError("source relative path exceeds bound")
                info = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
                if self.root_device is not None and info.st_dev != self.root_device:
                    raise ReconcileError("source scan refuses filesystem crossings")
                if stat.S_ISLNK(info.st_mode):
                    raise ReconcileError("symbolic link inside selected source folder; scan refused")
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(entry.name, flags, dir_fd=fd)
                    try:
                        if not _same(info, os.fstat(child)):
                            raise ReconcileError("source directory changed while opening")
                        self.directory(child, relative, depth + 1)
                        after = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
                        if not _same(info, after):
                            raise ReconcileError("source directory changed during scan")
                    finally:
                        os.close(child)
                elif stat.S_ISREG(info.st_mode):
                    self._file(fd, entry.name, info, relative)
                else:
                    raise ReconcileError("non-regular entry inside selected source folder; scan refused")
        if not _same(before, os.fstat(fd)):
            raise ReconcileError("source directory changed during scan")


def scan_source_bytes(selected_root: str | Path, limits: ScanLimits | None = None) -> dict[str, SourceByteReceipt]:
    """Read every regular file under one explicitly selected local root."""
    _platform_check()
    root = _absolute_root(selected_root)
    scanner = _Scanner(limits or ScanLimits())
    try:
        fd = _open_root(root)
        try:
            original = os.fstat(fd)
            scanner.root_device = original.st_dev
            scanner.directory(fd)
            # Root may have been replaced while its old descriptor remained
            # open; re-open from the anchor and verify exact identity.
            check = _open_root(root)
            try:
                if not _same(original, os.fstat(check)):
                    raise ReconcileError("selected source root changed during scan")
            finally:
                os.close(check)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ReconcileError("selected source folder is inaccessible, changed or contains an unsafe path") from exc
    return dict(sorted(scanner.receipts.items()))


def _scoped_prior(root: Path, rows: list[dict]) -> tuple[dict[str, dict], int]:
    scoped = {}
    unscoped = 0
    for row in rows:
        raw = row["path"]
        if raw.startswith(("https://", "http://")):
            continue
        upload = re.fullmatch(r"upload:[0-9a-f]{64}/([^/\\]+)", raw)
        if upload:
            from .web.upload_staging import UploadError, validated_filename

            try:
                validated_filename(upload[1])
            except UploadError:
                pass  # malformed relative source remains unknown, not silently excluded
            else:
                continue
        path = Path(raw)
        if not path.is_absolute() or ".." in path.parts:
            unscoped += 1
            continue
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            continue
        if not relative or relative == "." or relative in scoped:
            raise ReconcileError("ambiguous committed source identity in selected root")
        scoped[relative] = row
    return scoped, unscoped


def compare_source_receipts(
    selected_root: str | Path, manifest: bytes, current: Mapping[str, SourceByteReceipt],
    *, ready_marker: str,
) -> Reconciliation:
    """Compare an already verified in-root byte scan against a prior receipt snapshot."""
    root = _absolute_root(selected_root)
    scoped, unscoped = _scoped_prior(root, _prior_rows(manifest, ready_marker))
    if not isinstance(current, Mapping) or len(current) > 5000:
        raise ReconcileError("invalid bounded current source receipt set")
    for path, receipt in current.items():
        if (
            not isinstance(path, str) or not path or path == "." or len(path) > _MAX_RELATIVE_PATH
            or Path(path).is_absolute() or ".." in Path(path).parts
            or Path(path).as_posix() != path or any(ord(char) < 32 or ord(char) == 127 for char in path)
            or not isinstance(receipt, SourceByteReceipt) or receipt_from_metadata(receipt.metadata()) != receipt
        ):
            raise ReconcileError("invalid current source receipt or relative identity")
    if sum(receipt.size for receipt in current.values()) > 256 * 1024 * 1024:
        raise ReconcileError("current source receipt set exceeds byte bound")
    changes = []
    old = {}
    for relative in sorted(set(scoped) | set(current)):
        prior = scoped.get(relative)
        receipt = current.get(relative)
        previous = receipt_from_metadata(prior.get("source_receipt")) if prior else None
        if previous is not None:
            old[relative] = previous
        doc_id = prior["doc_id"] if prior else None
        if receipt is None:
            status, reason = "missing", None
        elif prior is None:
            status, reason = ("unknown", "unscoped-prior-identities") if unscoped else ("new", None)
        elif previous is None:
            status, reason = "unknown", "prior-byte-identity-unavailable"
        elif receipt == previous:
            status, reason = "unchanged", None
        else:
            status, reason = "changed", None
        changes.append(SourceChange(relative, status, doc_id, receipt, previous, reason))
    current_groups: dict[SourceByteReceipt, list[str]] = defaultdict(list)
    old_groups: dict[SourceByteReceipt, list[str]] = defaultdict(list)
    for path, receipt in current.items():
        current_groups[receipt].append(path)
    for path, receipt in old.items():
        old_groups[receipt].append(path)
    groups = []
    for receipt, paths in current_groups.items():
        historical = old_groups.get(receipt, [])
        if len(set(paths + historical)) > 1:
            groups.append(ByteIdentityGroup(receipt, tuple(sorted(paths)), tuple(sorted(historical))))
    groups.sort(key=lambda group: (group.current_paths, group.previous_paths))
    return Reconciliation(
        str(root), ready_marker, tuple(changes), tuple(groups), unscoped,
        sum(receipt.size for receipt in current.values()),
    )


def reconcile_sources(
    selected_root: str | Path, manifest: bytes, *,
    ready_marker: str, limits: ScanLimits | None = None,
) -> Reconciliation:
    """No writes; caller owns stable committed manifest admission/publication recheck."""
    # Validate the prior snapshot before opening any selected source.
    _prior_rows(manifest, ready_marker)
    current = scan_source_bytes(selected_root, limits)
    return compare_source_receipts(selected_root, manifest, current, ready_marker=ready_marker)



def _read_regular_at(directory: int, name: str, limit: int) -> bytes:
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(name, flags, dir_fd=directory)
    try:
        initial = os.fstat(fd)
        if not stat.S_ISREG(initial.st_mode) or not 0 <= initial.st_size <= limit:
            raise ReconcileError("index snapshot file is unsupported or exceeds bound")
        result = bytearray()
        while len(result) <= limit:
            part = os.read(fd, min(_CHUNK_BYTES, limit - len(result) + 1))
            if not part:
                break
            result.extend(part)
        if (
            len(result) != initial.st_size or len(result) > limit
            or not _same(initial, os.fstat(fd))
            or not _same(initial, os.stat(name, dir_fd=directory, follow_symlinks=False))
        ):
            raise ReconcileError("index snapshot file changed while reading")
        return bytes(result)
    finally:
        os.close(fd)


def reconcile_index(
    index_root: str | Path, selected_root: str | Path, *, writers_stopped: bool,
    limits: ScanLimits | None = None,
) -> Reconciliation:
    """Inspect a stable committed manifest without creating a service or index.

    Stopped writers is an explicit operator precondition, not a filesystem lock.
    The report contains sensitive source-relative names and byte digests; keep local.
    """
    if writers_stopped is not True:
        raise ReconcileError("stop all index writers before reconciliation")
    _platform_check()
    index, source = _absolute_root(index_root), _absolute_root(selected_root)
    if index.is_relative_to(source) or source.is_relative_to(index):
        raise ReconcileError("source folder and managed index directory must not overlap")
    try:
        directory = _open_root(index)
        try:
            identity = os.fstat(directory)
            marker = _read_regular_at(directory, "cache-revision", 64).decode("ascii")
            manifest = _read_regular_at(directory, "manifest.jsonl", _MAX_MANIFEST_BYTES)
            if marker != _read_regular_at(directory, "cache-revision", 64).decode("ascii"):
                raise ReconcileError("index publication changed during inspection")
            report = reconcile_sources(source, manifest, ready_marker=marker, limits=limits)
            # Reopen from the anchor; no result if publication changed or root
            # was replaced while a descriptor stayed open.
            current = _open_root(index)
            try:
                if (
                    not _same(identity, os.fstat(current))
                    or marker != _read_regular_at(current, "cache-revision", 64).decode("ascii")
                    or manifest != _read_regular_at(current, "manifest.jsonl", _MAX_MANIFEST_BYTES)
                ):
                    raise ReconcileError("index publication changed during reconciliation")
            finally:
                os.close(current)
            return report
        finally:
            os.close(directory)
    except (OSError, UnicodeError) as exc:
        raise ReconcileError("committed index snapshot is inaccessible or invalid") from exc
