"""Bounded, deterministic comparison of two explicitly selected local text files.

No model, parser conversion, embedding, index or network access. Coordinates
address original logical lines of each captured UTF-8 file; they are one-based
and inclusive. Byte hashes distinguish encoding and newline-only differences.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .errors import LightStackError

MAX_COMPARE_BYTES = 256 * 1024
MAX_COMPARE_LINES = 1500
MAX_COMPARE_HUNKS = 80
_MAX_TEXT_OUTPUT = 64 * 1024
_BINARY_FORMATS = frozenset({
    ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    ".png", ".jpg", ".jpeg", ".gif", ".tiff", ".bmp", ".zip",
})
_NEWLINE = re.compile(r"\r\n|\r|\n")


class CompareError(LightStackError):
    pass


@dataclass(frozen=True, slots=True)
class _Snapshot:
    identity: dict[str, Any]
    lines: list[str]


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _snapshot(file: str | Path) -> _Snapshot:
    path = Path(file)
    if path.suffix.lower() in _BINARY_FORMATS:
        raise CompareError("comparison supports plain UTF-8 text, not binary/document containers")
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise CompareError("comparison requires a regular file, not a symlink or device")
        if before.st_size > MAX_COMPARE_BYTES:
            raise CompareError(f"comparison input exceeds {MAX_COMPARE_BYTES} bytes")
        # Never follow an unexpected final symlink or block opening a replaced
        # FIFO. Windows provides regular-file lstat/fstat and binary read mode.
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or _signature(before) != _signature(opened):
                raise CompareError("comparison input changed while opening; retry")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(MAX_COMPARE_BYTES + 1)
            after = os.fstat(fd)
        finally:
            os.close(fd)
        if len(data) > MAX_COMPARE_BYTES:
            raise CompareError(f"comparison input exceeds {MAX_COMPARE_BYTES} bytes")
        if _signature(opened) != _signature(after) or len(data) != after.st_size:
            raise CompareError("comparison input changed while reading; retry")
    except CompareError:
        raise
    except (OSError, ValueError):
        raise CompareError("comparison input could not be read") from None

    return _decode_snapshot(path, data)


def _decode_snapshot(path: Path, data: bytes) -> _Snapshot:
    if path.suffix.lower() in _BINARY_FORMATS:
        raise CompareError("comparison supports plain UTF-8 text, not binary/document containers")
    if not isinstance(data, bytes) or len(data) > MAX_COMPARE_BYTES:
        raise CompareError(f"comparison input exceeds {MAX_COMPARE_BYTES} bytes")
    try:
        text = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        raise CompareError("comparison requires valid UTF-8 text") from None
    if any((ord(c) < 32 and c not in "\t\r\n") or 127 <= ord(c) <= 159 for c in text):
        raise CompareError("comparison input contains unsupported binary/control data")
    terminators = _NEWLINE.findall(text)
    final_newline = text.endswith(("\r", "\n"))
    lines = _NEWLINE.split(text) if text else []
    if final_newline:
        lines.pop()
    if len(lines) > MAX_COMPARE_LINES:
        raise CompareError(f"comparison input exceeds {MAX_COMPARE_LINES} lines")
    return _Snapshot(
        {
            "path": str(path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "byte_count": len(data),
            "line_count": len(lines),
            "utf8_bom": data.startswith(b"\xef\xbb\xbf"),
            "final_newline": final_newline,
            "line_endings": {
                "lf": terminators.count("\n"),
                "crlf": terminators.count("\r\n"),
                "cr": terminators.count("\r"),
            },
        },
        lines,
    )


def compare_files(old: str | Path, new: str | Path) -> dict[str, Any]:
    """Return exact snapshot identity and bounded changed-line hunks.

    An empty range has null start/end and an anchor (after how many original
    lines it occurs; zero means before line one). Old/new text lines exclude
    only newline characters and the optional UTF-8 BOM; byte-only differences
    remain visible in the SHA-256, BOM, and line-ending metadata.
    """
    return _compare_snapshots(_snapshot(old), _snapshot(new))


def compare_captured_text(old_path: Path, old_data: bytes, new_path: Path, new_data: bytes) -> dict[str, Any]:
    """Compare prevalidated explicitly captured bytes, without any filesystem reads."""
    return _compare_snapshots(_decode_snapshot(old_path, old_data), _decode_snapshot(new_path, new_data))


def _compare_snapshots(first: _Snapshot, second: _Snapshot) -> dict[str, Any]:
    identical = first.identity["sha256"] == second.identity["sha256"]
    matcher = SequenceMatcher(a=first.lines, b=second.lines, autojunk=False)
    counts = {"added": 0, "removed": 0, "hunks": 0}
    hunks = []
    truncated = False
    budget = _MAX_TEXT_OUTPUT
    for operation, i, j, k, m in matcher.get_opcodes():
        if operation == "equal":
            continue
        counts["added"] += m - k
        counts["removed"] += j - i
        counts["hunks"] += 1
        if len(hunks) >= MAX_COMPARE_HUNKS:
            truncated = True
            continue
        old_lines, new_lines = first.lines[i:j], second.lines[k:m]
        size = len(json.dumps([old_lines, new_lines], ensure_ascii=True))
        omitted = size > budget
        if omitted:
            truncated = True
        else:
            budget -= size
        hunks.append({
            "operation": operation,
            "old_start": i + 1 if j > i else None,
            "old_end": j if j > i else None,
            "old_after": i if i == j else None,
            "new_start": k + 1 if m > k else None,
            "new_end": m if m > k else None,
            "new_after": k if k == m else None,
            "old_lines": [] if omitted else old_lines,
            "new_lines": [] if omitted else new_lines,
            "content_omitted": omitted,
        })
    textual_changes = counts["hunks"] > 0
    return {
        "old": first.identity,
        "new": second.identity,
        "identical": identical,
        "textual_changes": textual_changes,
        "formatting_only": not identical and not textual_changes,
        "counts": counts,
        "hunks": hunks,
        "truncated": truncated,
    }
