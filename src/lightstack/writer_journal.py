"""Bounded writer-side journal admission; recovery requires exact recorded intent."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path

from .errors import LightStackError
from .publication_guard import (
    _MAX_MANIFEST_BYTES,
    _MAX_MANIFEST_ROWS,
    CorpusRecoveryRequired,
    _bounded_read,
    _check_manifest,
    _native_artifacts,
    _reject_constant,
    _signature,
    _unique_fields,
)
from .utils import sha1

_MARKER = re.compile(rb"(ready|dirty):[0-9a-f]{32}")


class WriterRecoveryRequired(CorpusRecoveryRequired):
    def __init__(self):
        LightStackError.__init__(self, "The indexed corpus journal cannot safely admit writes; inspect it and plan recovery before changing the index.")


def _identity(value: object, maximum: int) -> bool:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum or "\x00" in value:
        return False
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeError:
        return False
    return True


def _lexical_canonical(source: str) -> str:
    # Only lexical normalization: no following symlinks or opening a source.
    return os.path.abspath(os.path.normpath(source))


def _recognized_file_id(source: str, doc_id: str) -> bool:
    # The existing parser ID invariant is d + sha1(resolved path)[:20].
    # Lexical normalization can prove this only when it exactly agrees; do
    # not guess a historical cwd, symlink target or moved file.
    return "://" not in source and doc_id == "d" + sha1(_lexical_canonical(source))[:20]


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not isfinite(parsed):
        raise WriterRecoveryRequired()
    return parsed


def _retry_map(sources: Sequence[tuple[str, str]]) -> dict[str, str]:
    if len(sources) > _MAX_MANIFEST_ROWS:
        raise WriterRecoveryRequired()
    result = {}
    ids: set[str] = set()
    for source, doc_id in sources:
        if not _identity(source, 4096) or not _identity(doc_id, 1024) or source in result or doc_id in ids:
            raise WriterRecoveryRequired()
        result[source] = doc_id
        ids.add(doc_id)
    return result


def _parse_rows(value: bytes, retries: dict[str, str]) -> dict[str, dict]:
    lines = value.splitlines()
    if len(lines) > _MAX_MANIFEST_ROWS:
        raise WriterRecoveryRequired()
    manifest: dict[str, dict] = {}
    by_id: dict[str, list[dict]] = defaultdict(list)
    retired_owners: dict[str, str] = {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(
            line, object_pairs_hook=_unique_fields, parse_constant=_reject_constant, parse_float=_finite_float,
        )
        if not isinstance(row, dict):
            raise WriterRecoveryRequired()
        source, doc_id = row.get("path"), row.get("doc_id")
        if not _identity(source, 4096) or not _identity(doc_id, 1024) or source in manifest:
            raise WriterRecoveryRequired()
        if any(key in row and type(row[key]) is not bool for key in (
            "pending", "graph_pending", "graph_stale", "graph_indexed",
        )):
            raise WriterRecoveryRequired()
        if any(key in row and not _identity(row[key], 4096) for key in (
            "hash", "profile", "embedding_profile", "graph_profile", "graph_projection",
        )):
            raise WriterRecoveryRequired()
        if "title" in row and not isinstance(row["title"], str):
            raise WriterRecoveryRequired()
        pending = row.get("pending") is True
        chunks = row.get("chunks")
        if "chunks" not in row:
            # A newly failed parser has not produced a chunk count. Permit
            # precisely the durable minimal failure intent written by pipeline.
            if not pending or set(row) != {"path", "doc_id", "pending"} or not _recognized_file_id(source, doc_id):
                raise WriterRecoveryRequired()
        elif type(chunks) is not int or chunks < 0:
            raise WriterRecoveryRequired()
        retired = row.get("retired_ids", [])
        if (
            not isinstance(retired, list) or len(retired) > _MAX_MANIFEST_ROWS
            or any(not _identity(previous, 1024) for previous in retired)
            or len(set(retired)) != len(retired) or doc_id in retired
            or (retired and not pending)
        ):
            raise WriterRecoveryRequired()
        for previous in retired:
            if previous in retired_owners:
                raise WriterRecoveryRequired()
            retired_owners[previous] = source
        manifest[source] = row
        by_id[doc_id].append(row)

    for doc_id, group in by_id.items():
        if len(group) == 1:
            continue
        pendings = [row for row in group if row.get("pending") is True]
        paths = {_lexical_canonical(row["path"]) for row in group}
        if (
            len(paths) != 1 or len(pendings) != 1
            or not all(_recognized_file_id(row["path"], doc_id) for row in group)
            or retries.get(pendings[0]["path"]) != doc_id
        ):
            # A crash during a legitimate relative/absolute alias replacement
            # may leave two rows; only its exact, proven pending retry may heal it.
            raise WriterRecoveryRequired()
    if retired_owners.keys() & by_id.keys():
        raise WriterRecoveryRequired()

    # Do not let another incoming source claim a still-retired identity or
    # move an identity while its old source is being independently replaced.
    for source, doc_id in retries.items():
        if doc_id in retired_owners and retired_owners[doc_id] != source:
            raise WriterRecoveryRequired()
        if any(row.get("pending") is True and row["path"] != source for row in by_id.get(doc_id, [])):
            raise WriterRecoveryRequired()
        if any(row["path"] != source and row["path"] in retries for row in by_id.get(doc_id, [])):
            raise WriterRecoveryRequired()
    return manifest


def load_writer_manifest(
    root: Path, *, retry_sources: Sequence[tuple[str, str]] = (),
) -> dict[str, dict]:
    """Read a stable, validated journal before provider work or index mutation.

    A valid pending replacement may be retried; unrelated valid ingestion may
    coexist with it but cannot publish ready while the pending intent remains.
    Dirty publication without a valid pending record is not automatically
    recoverable. No raw source inspection or repair is performed here.
    """
    root = Path(root)
    try:
        retries = _retry_map(retry_sources)
        if root.is_symlink() or (root.exists() and not root.is_dir()):
            raise WriterRecoveryRequired()
        marker_path, path = root / "cache-revision", root / "manifest.jsonl"
        marker = _bounded_read(marker_path, 64)
        if marker is not None and not _MARKER.fullmatch(marker):
            raise WriterRecoveryRequired()
        signature = _signature(path)
        value = _bounded_read(path, _MAX_MANIFEST_BYTES)
        manifest = _parse_rows(value or b"", retries)
        require_writer_capacity(manifest, tuple(retries))
        has_pending = any(row.get("pending") is True for row in manifest.values())
        if (
            (not manifest and _native_artifacts(root))
            or (marker is not None and marker.startswith(b"dirty:") and not has_pending)
            or (marker is not None and marker.startswith(b"ready:") and has_pending)
            or (marker is None and has_pending)
            or _signature(path) != signature or _bounded_read(marker_path, 64) != marker
        ):
            raise WriterRecoveryRequired()
        return manifest
    except WriterRecoveryRequired:
        raise
    except (CorpusRecoveryRequired, OSError, TypeError, ValueError, UnicodeError, RecursionError):
        raise WriterRecoveryRequired() from None


def require_writer_capacity(manifest: Mapping[str, dict], sources: Sequence[str]) -> None:
    """The pending journal includes old aliases until a replacement completes."""
    if len(set(manifest).union(sources)) > _MAX_MANIFEST_ROWS:
        raise WriterRecoveryRequired()


def encode_writer_manifest(manifest: Mapping[str, dict], *, reserve_bytes: int = 0) -> bytes:
    """Bound exactly the journal bytes the writer intends to publish."""
    if (
        len(manifest) > _MAX_MANIFEST_ROWS or type(reserve_bytes) is not int
        or not 0 <= reserve_bytes <= _MAX_MANIFEST_BYTES
    ):
        raise WriterRecoveryRequired()
    output = bytearray()
    try:
        for source, row in manifest.items():
            if not isinstance(row, dict) or row.get("path") != source:
                raise WriterRecoveryRequired()
            encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            if len(output) + len(encoded) + reserve_bytes > _MAX_MANIFEST_BYTES:
                raise WriterRecoveryRequired()
            output.extend(encoded)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise WriterRecoveryRequired() from None
    return bytes(output)


def require_ready_writer_manifest(encoded: bytes) -> None:
    """A ready publication must satisfy the same strict reader grammar."""
    try:
        if len(encoded) > _MAX_MANIFEST_BYTES:
            raise WriterRecoveryRequired()
        _check_manifest(encoded)
    except (CorpusRecoveryRequired, ValueError, TypeError, UnicodeError, RecursionError):
        raise WriterRecoveryRequired() from None
