"""Capture exact local source bytes and parse the same private snapshot."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from collections.abc import Callable
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

from ..errors import LightStackError
from ..source_reconciliation import (
    ReconcileError,
    SourceByteReceipt,
    _open_root,
    _platform_check,
    _same,
)
from ..types import Document
from ..utils import new_doc_id, sha1

MAX_SOURCE_SNAPSHOT_BYTES = 50 * 1024 * 1024
_CHUNK = 64 * 1024


class SourceSnapshotError(LightStackError):
    def __init__(self, message: str, *, metadata: dict | None = None):
        super().__init__(message)
        if metadata is not None:
            self.metadata = metadata


def _stable_original(
    parent: int, source_fd: int, path: Path, expected: os.stat_result,
) -> None:
    if not _same(expected, os.fstat(source_fd)) or not _same(
        expected, os.stat(path.name, dir_fd=parent, follow_symlinks=False),
    ):
        raise SourceSnapshotError("original source changed during snapshot parsing")
    # Check all parent components from the root, not only the still-open
    # descriptor. A replaced directory cannot silently change source identity.
    check = _open_root(path.parent)
    try:
        a, b = os.fstat(parent), os.fstat(check)
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino) or not _same(
            expected, os.stat(path.name, dir_fd=check, follow_symlinks=False),
        ):
            raise SourceSnapshotError("original source path changed during snapshot parsing")
    finally:
        os.close(check)


def _copy_bytes(source_fd: int, path: Path, expected: os.stat_result) -> SourceByteReceipt:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    destination = os.open(path, flags, 0o600)
    digest = hashlib.sha256()
    count = 0
    try:
        while True:
            data = os.read(source_fd, min(_CHUNK, expected.st_size - count + 1))
            if not data:
                break
            count += len(data)
            if count > expected.st_size:
                raise SourceSnapshotError("original source grew during snapshot capture")
            digest.update(data)
            view = memoryview(data)
            while view:
                written = os.write(destination, view)
                if not written:
                    raise SourceSnapshotError("private source snapshot could not be written")
                view = view[written:]
        if count != expected.st_size:
            raise SourceSnapshotError("original source shrank during snapshot capture")
        # Parser receives a private, closed, read-only ordinary file with its
        # original basename, not a writable scratch or original source path.
        os.fchmod(destination, 0o400)
    finally:
        os.close(destination)
    return SourceByteReceipt(count, digest.hexdigest())


def _verify_copy(
    path: Path, expected: os.stat_result, receipt: SourceByteReceipt, expected_parent: os.stat_result,
) -> None:
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    parent = _open_root(path.parent)
    try:
        actual_parent = os.fstat(parent)
        if (actual_parent.st_dev, actual_parent.st_ino) != (expected_parent.st_dev, expected_parent.st_ino):
            raise SourceSnapshotError("private source snapshot directory was replaced by parser")
        fd = os.open(path.name, flags, dir_fd=parent)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or not _same(expected, opened):
                raise SourceSnapshotError("private source snapshot was modified by parser")
            digest = hashlib.sha256()
            size = 0
            while True:
                data = os.read(fd, min(_CHUNK, receipt.size - size + 1))
                if not data:
                    break
                size += len(data)
                if size > receipt.size:
                    raise SourceSnapshotError("private source snapshot changed during parser execution")
                digest.update(data)
            if (
                SourceByteReceipt(size, digest.hexdigest()) != receipt
                or not _same(expected, os.fstat(fd))
                or not _same(expected, os.stat(path.name, dir_fd=parent, follow_symlinks=False))
            ):
                raise SourceSnapshotError("private source snapshot was modified by parser")
        finally:
            os.close(fd)
    finally:
        os.close(parent)


def _contains_private_name(value: object, token: str, depth: int = 0) -> bool:
    """Reject accidental parser temp-path provenance, never rewrite source text."""
    if depth > 32:
        return True
    if isinstance(value, (str, Path)):
        return token in str(value)
    if isinstance(value, dict):
        return any(
            _contains_private_name(key, token, depth + 1) or _contains_private_name(item, token, depth + 1)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_private_name(item, token, depth + 1) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return any(_contains_private_name(getattr(value, field.name), token, depth + 1) for field in fields(value))
    return False


def _parse_private(
    parser: Callable[[Path], Document], private_path: Path, source: Path,
    absolute: Path, receipt: SourceByteReceipt,
) -> Document:
    expected_copy_id = new_doc_id(str(private_path))
    before = private_path.lstat()
    parent_before = private_path.parent.lstat()
    token = private_path.parent.name
    try:
        document = parser(private_path)
    except Exception as exc:
        # Never expose the staging directory or traceback. Preserve a safe
        # parser error message and structured coverage if it has no temp path.
        detail = str(exc) if isinstance(exc, LightStackError) else "parser failed"
        if token in detail:
            detail = "parser failed while reading private snapshot"
        metadata = getattr(exc, "metadata", None)
        safe = metadata if isinstance(metadata, dict) and not _contains_private_name(metadata, token) else None
        raise SourceSnapshotError(f"could not parse {source.name}: {detail}", metadata=safe) from None
    _verify_copy(private_path, before, receipt, parent_before)
    if (
        not isinstance(document, Document)
        or document.source != str(private_path)
        or document.id != expected_copy_id
        or document.title != source.stem
        or not isinstance(document.metadata, dict)
    ):
        raise SourceSnapshotError("captured parser returned inconsistent document identity")
    if any(_contains_private_name(value, token) for value in (document.text, document.metadata, document.segments)):
        raise SourceSnapshotError("captured parser returned private snapshot path in its evidence")
    metadata = {**document.metadata, "size": receipt.size, "source_receipt": receipt.metadata()}
    return replace(
        document,
        id="d" + sha1(str(absolute))[:20],
        source=str(source),
        title=source.stem,
        metadata=metadata,
    )


def capture_source_document(
    path: str | Path, parser: Callable[[Path], Document], *, max_file_bytes: int = MAX_SOURCE_SNAPSHOT_BYTES,
    on_captured: Callable[[SourceByteReceipt], None] | None = None,
) -> Document:
    """Parse only captured, verified bytes from one explicitly selected file.

    The injected callback must implement LightStack's ordinary parser contract
    and must not access the original path. This is an internal trusted callback,
    not an arbitrary user executable. The private temporary directory is removed
    before returning or raising. Never mutate the original or index.
    """
    try:
        _platform_check()
    except ReconcileError as exc:
        raise SourceSnapshotError(str(exc)) from None
    if type(max_file_bytes) is not int or not 1 <= max_file_bytes <= MAX_SOURCE_SNAPSHOT_BYTES:
        raise SourceSnapshotError("source snapshot byte limit is outside supported bounds")
    if on_captured is not None and not callable(on_captured):
        raise SourceSnapshotError("invalid trusted source snapshot callback")
    source = Path(path)
    if ".." in source.parts or not source.name:
        raise SourceSnapshotError("source must be an explicit regular file without parent traversal")
    absolute = Path(os.path.abspath(source))
    if absolute.anchor != "/" or len(str(absolute)) > 4096:
        raise SourceSnapshotError("source snapshot requires a bounded local path")
    try:
        parent = _open_root(absolute.parent)
        try:
            expected = os.stat(absolute.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(expected.st_mode):
                raise SourceSnapshotError("source snapshot requires a regular file, not a symlink or device")
            if expected.st_size < 0 or expected.st_size > max_file_bytes:
                raise SourceSnapshotError("source exceeds snapshot byte limit")
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
            source_fd = os.open(absolute.name, flags, dir_fd=parent)
            try:
                if not _same(expected, os.fstat(source_fd)):
                    raise SourceSnapshotError("original source changed while opening")
                with tempfile.TemporaryDirectory(prefix="lightstack-source-") as directory:
                    private_path = Path(directory).resolve(strict=True) / absolute.name
                    receipt = _copy_bytes(source_fd, private_path, expected)
                    _stable_original(parent, source_fd, absolute, expected)
                    if on_captured is not None:
                        on_captured(receipt)
                    document = _parse_private(parser, private_path, source, absolute, receipt)
                    _stable_original(parent, source_fd, absolute, expected)
                    return document
            finally:
                os.close(source_fd)
        finally:
            os.close(parent)
    except OSError:
        # OSError from private temp operations can include its filename.
        raise SourceSnapshotError(f"could not safely capture source {source.name}") from None


def capture_source_receipt(path: str | Path, *, max_file_bytes: int = MAX_SOURCE_SNAPSHOT_BYTES) -> SourceByteReceipt:
    """Hash one explicit regular local file with descriptor-relative checks.

    No parser, model, temporary copy or index write. A later run must capture
    and validate its own current private source snapshot again.
    """
    try:
        _platform_check()
    except ReconcileError as exc:
        raise SourceSnapshotError(str(exc)) from None
    if type(max_file_bytes) is not int or not 1 <= max_file_bytes <= MAX_SOURCE_SNAPSHOT_BYTES:
        raise SourceSnapshotError("source snapshot byte limit is outside supported bounds")
    raw = Path(path)
    if ".." in raw.parts or not raw.name:
        raise SourceSnapshotError("source must be an explicit regular file without parent traversal")
    source = Path(os.path.abspath(raw))
    if source.anchor != "/" or len(str(source)) > 4096:
        raise SourceSnapshotError("source receipt requires a bounded local path")
    try:
        parent = _open_root(source.parent)
        try:
            expected = os.stat(source.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(expected.st_mode) or not 0 <= expected.st_size <= max_file_bytes:
                raise SourceSnapshotError("source receipt requires a bounded regular file")
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(source.name, flags, dir_fd=parent)
            try:
                if not _same(expected, os.fstat(fd)):
                    raise SourceSnapshotError("source changed while opening")
                digest = hashlib.sha256()
                count = 0
                while True:
                    data = os.read(fd, min(_CHUNK, expected.st_size - count + 1))
                    if not data:
                        break
                    count += len(data)
                    if count > expected.st_size:
                        raise SourceSnapshotError("source grew during receipt capture")
                    digest.update(data)
                if count != expected.st_size:
                    raise SourceSnapshotError("source shrank during receipt capture")
                _stable_original(parent, fd, source, expected)
                return SourceByteReceipt(count, digest.hexdigest())
            finally:
                os.close(fd)
        finally:
            os.close(parent)
    except OSError:
        raise SourceSnapshotError("could not safely capture selected source receipt") from None
