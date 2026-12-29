"""Bounded read-only inventory of committed local source manifest records.

Only the trusted index root's fixed publication marker and manifest are read.
Original source paths are never opened, resolved, statted, or returned. Counts
and profile/receipt presence describe the committed manifest, not source
freshness, physical index qualification, or semantic extraction completeness.
"""
from __future__ import annotations

import json
import math
import os
import re
import stat
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .errors import LightStackError
from .pipeline import _native_pdf_coverage, _ocr_pdf_coverage, _office_coverage, _partial_extraction
from .source_reconciliation import receipt_from_metadata

MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_MANIFEST_ROWS = 5000
MAX_SOURCE_CHARS = 4096
MAX_DISPLAY_CHARS = 160
_MAX_CHUNKS = 10_000_000
_READY = re.compile(rb"ready:[0-9a-f]{32}")
_DOC_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_PROFILE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_EMBEDDING_PROFILE = re.compile(r"[0-9a-f]{64}")
_DIGEST_TEXT = re.compile(r"(?i)[0-9a-f]{40,64}")


class InventoryUnavailable(LightStackError):
    code = "source_inventory_unavailable"


def _signature(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_fixed(path: Path, max_bytes: int) -> bytes | None:
    """Read a bounded stable regular index file without following a final symlink."""
    try:
        before = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(before.st_mode) or before.st_size > max_bytes:
        raise InventoryUnavailable("Indexed source manifest exceeds supported bounds or is unavailable.")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or _signature(opened) != _signature(before):
            raise InventoryUnavailable("Indexed source publication changed; retry.")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(max_bytes + 1)
        after = os.fstat(fd)
        if (
            len(data) > max_bytes or len(data) != after.st_size
            or _signature(opened) != _signature(after) or _signature(path.lstat()) != _signature(before)
        ):
            raise InventoryUnavailable("Indexed source publication changed or exceeds bounds; retry.")
    finally:
        os.close(fd)
    return data


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InventoryUnavailable("Indexed source manifest has duplicate fields.")
        result[key] = value
    return result


def _reject_constant(_value: str):
    raise InventoryUnavailable("Indexed source manifest contains non-finite data.")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        _reject_constant(value)
    return parsed


def _empty_store_artifacts(root: Path) -> bool:
    # A successful reset writes a ready marker and removes the manifest. Do
    # not declare that state empty if native stores still contain artifacts.
    for name in ("lexical", "vector"):
        path = root / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode) or next(path.iterdir(), None) is not None:
            return False
    return True


def _basename(value: str) -> str:
    """Project display-only text; discard directories, host and query/fragment."""
    if "://" in value:
        try:
            value = urlsplit(value).path
        except ValueError:
            return ""
    value = unquote(value)
    value = value.split("?", 1)[0].split("#", 1)[0]
    value = value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    value = re.sub(r"^[A-Za-z]:", "", value)
    return value


def _display(value: object, default: str) -> str:
    if not isinstance(value, str) or not value:
        return default
    value = _basename(value)
    value = "".join(
        char for char in value
        if unicodedata.category(char) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
    )
    value = _DIGEST_TEXT.sub("[digest]", value)
    # Return plain bounded labels even for legacy metadata that contains markup.
    value = value.replace("<", "[").replace(">", "]").replace("&", "+")
    value = " ".join(value.split()).strip()
    if value in {"", ".", ".."}:
        return default
    return value if len(value) <= MAX_DISPLAY_CHARS else value[:MAX_DISPLAY_CHARS-1] + "…"


def _profile_state(row: dict, field: str, pattern: re.Pattern) -> str:
    if field not in row:
        return "unknown"
    value = row[field]
    return "recorded" if isinstance(value, str) and pattern.fullmatch(value) else "invalid"


def _receipt_state(row: dict) -> str:
    if "source_receipt" not in row:
        return "unknown"
    return "recorded" if receipt_from_metadata(row["source_receipt"]) is not None else "invalid"


def _extraction(row: dict) -> dict:
    if "extraction" not in row:
        return {"status": "unknown"}
    value = row["extraction"]
    if not isinstance(value, dict):
        return {"status": "invalid"}
    method = value.get("method")
    try:
        if method == "pdf-native":
            valid = _native_pdf_coverage(value.get("page_count"), value.get("textless_pages"), value.get("ocr_performed"))
        elif method == "pdf-selective-ocr":
            valid = _ocr_pdf_coverage(value)
        elif method in ("docx-native", "pptx-native"):
            valid = _office_coverage(method, value)
        else:
            valid = None
    except (ValueError, TypeError, KeyError):
        valid = None
    if valid is None or set(valid) != set(value):
        return {"status": "invalid"}
    result = {
        "status": "known_partial" if _partial_extraction(valid) else "no_known_gaps",
        "method": method,
        "ocr_performed": valid["ocr_performed"],
    }
    if method in ("pdf-native", "pdf-selective-ocr"):
        result.update(page_count=valid["page_count"], textless_page_count=len(valid["textless_pages"]))
    if method == "pdf-selective-ocr":
        for key in ("attempted", "recovered", "empty", "failed", "omitted"):
            result[f"ocr_{key}_page_count"] = len(valid[f"ocr_{key}_pages"])
        result["native_textless_page_count"] = len(valid["native_textless_pages"])
    if method in ("docx-native", "pptx-native"):
        result["unsupported_content"] = valid["unsupported_content"]
    if method == "docx-native":
        result["unlocated_sections"] = valid["unlocated_sections"]
    if method == "pptx-native":
        result.update(slide_count=valid["slide_count"], textless_slide_count=len(valid["textless_slides"]))
    return result


def _manifest_rows(data: bytes) -> list[dict[str, Any]]:
    lines = data.decode("utf-8", errors="strict").split("\n")
    if len(lines) > MAX_MANIFEST_ROWS + 1:
        raise InventoryUnavailable("Indexed source inventory exceeds the manifest row limit.")
    sources = []
    paths = set()
    ids = set()
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=_pairs, parse_constant=_reject_constant, parse_float=_finite_float)
        if not isinstance(row, dict):
            raise InventoryUnavailable("Indexed source manifest contains an invalid record.")
        path, doc_id, chunks = row.get("path"), row.get("doc_id"), row.get("chunks")
        if (
            not isinstance(path, str) or not path.strip() or len(path) > MAX_SOURCE_CHARS or "\x00" in path
            or path in paths or not isinstance(doc_id, str) or _DOC_ID.fullmatch(doc_id) is None or doc_id in ids
            or type(chunks) is not int or not 0 <= chunks <= _MAX_CHUNKS
            or ("pending" in row and row["pending"] is not False)
            or ("graph_pending" in row and row["graph_pending"] is not False)
            or ("retired_ids" in row and row["retired_ids"] != [])
        ):
            raise InventoryUnavailable("Indexed source manifest has invalid, duplicate or uncommitted identities.")
        if any(key in row and type(row[key]) is not bool for key in ("graph_stale", "graph_indexed")):
            raise InventoryUnavailable("Indexed source manifest has an invalid state.")
        paths.add(path)
        ids.add(doc_id)
        display = _display(path, "Indexed source")
        sources.append({
            "doc_id": doc_id,
            "display_name": display,
            "display_title": _display(row.get("title"), display),
            "declared_chunks": chunks,
            "index_profile": _profile_state(row, "profile", _PROFILE),
            "embedding_profile": _profile_state(row, "embedding_profile", _EMBEDDING_PROFILE),
            "source_receipt": _receipt_state(row),
            "extraction": _extraction(row),
        })
        if len(sources) > MAX_MANIFEST_ROWS:
            raise InventoryUnavailable("Indexed source inventory exceeds the manifest row limit.")
    return sorted(sources, key=lambda row: row["doc_id"])


def inspect_sources(root: Path, *, include_revision: bool = False) -> dict[str, Any]:
    """Return a sanitized manifest inventory only from an unchanged ready publication."""
    root = Path(root)
    try:
        if not stat.S_ISDIR(root.lstat().st_mode):
            raise InventoryUnavailable("Indexed source inventory requires a local index directory.")
        marker = _read_fixed(root / "cache-revision", 64)
        if marker is None or _READY.fullmatch(marker) is None:
            raise InventoryUnavailable("Indexed source inventory requires a ready corpus.")
        manifest = _read_fixed(root / "manifest.jsonl", MAX_MANIFEST_BYTES)
        if not manifest and not _empty_store_artifacts(root):
            raise InventoryUnavailable("Indexed source manifest is missing for existing index artifacts.")
        sources = _manifest_rows(manifest or b"")
        if not sources and not _empty_store_artifacts(root):
            raise InventoryUnavailable("Indexed source manifest is empty for existing index artifacts.")
        if (
            _read_fixed(root / "manifest.jsonl", MAX_MANIFEST_BYTES) != manifest
            or _read_fixed(root / "cache-revision", 64) != marker
            or (not sources and not _empty_store_artifacts(root))
        ):
            raise InventoryUnavailable("Indexed source publication changed; retry.")
    except InventoryUnavailable:
        raise
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
        raise InventoryUnavailable("Indexed source inventory could not be read safely.") from None
    return {
        **({"ready_revision": marker.decode("ascii")} if include_revision else {}),
        "scope": "committed_manifest_only",
        "state": "ready",
        "source_count": len(sources),
        "declared_chunk_count": sum(row["declared_chunks"] for row in sources),
        "known_partial_source_count": sum(row["extraction"]["status"] == "known_partial" for row in sources),
        "unknown_coverage_source_count": sum(row["extraction"]["status"] in {"unknown", "invalid"} for row in sources),
        "recorded_receipt_source_count": sum(row["source_receipt"] == "recorded" for row in sources),
        "sources": sources,
    }
