"""Portable logical backup of committed local lexical/vector evidence.

The archive contains sensitive indexed text and source references, but not the
source files, configuration, conversations, caches, models, or old native
storage fragments. It is never uploaded. No restore operation is provided.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from .errors import LightStackError
from .index_doctor import (
    MAX_INDEX_ROWS,
    MAX_MANIFEST_BYTES,
    _manifest,
    _read,
    inspect_index,
)

MAX_BACKUP_BYTES = 128 * 1024 * 1024
MAX_ROW_BYTES = 512 * 1024
MAX_METADATA_BYTES = 64 * 1024
_FORMAT = "lightstack-logical-index/v1"
_PAYLOADS = ("manifest.jsonl", "cache-revision", "lexical.jsonl", "vector.jsonl")
_LEXICAL_FIELDS = ("id", "kind", "doc_id", "title", "body", "source", "meta")
_VECTOR_FIELDS = ("id", "doc_id", "ordinal", "title", "source", "text", "context", "meta", "vector")
_READY = re.compile(rb"ready:[0-9a-f]{32}")
_PROFILE = re.compile(r"[0-9a-f]{64}")
_MANIFEST_FIELDS = {
    "path", "doc_id", "hash", "profile", "embedding_profile", "title", "chunks", "ts",
    "extraction", "graph_indexed", "graph_profile", "graph_projection", "pending",
    "graph_pending", "graph_stale", "retired_ids",
}


class BackupError(LightStackError):
    """A backup was refused or could not be verified."""


def _json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _manifest_members(raw: bytes) -> tuple[dict[str, int], list[dict[str, Any]]]:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise BackupError("duplicate manifest field")
            result[key] = value
        return result

    for line in raw.splitlines():
        if line.strip():
            json.loads(line, object_pairs_hook=unique_pairs)
    expected, rows = _manifest(raw)
    if any(
        set(row) - _MANIFEST_FIELDS or row.get("pending") or row.get("retired_ids")
        or row.get("graph_pending") or row.get("graph_stale")
        for row in rows
    ):
        raise BackupError("unsupported or uncommitted backup manifest")
    if any(row.get("graph_indexed") is not False for row in rows):
        raise BackupError("v1 backup supports only lexical/vector indexes without graph data")
    profiles = {row.get("embedding_profile") for row in rows if row.get("chunks")}
    if len(profiles) > 1 or any(not isinstance(profile, str) or not _PROFILE.fullmatch(profile) for profile in profiles):
        raise BackupError("backup embedding profiles are mixed or unverified")
    return expected, rows


def _committed(root: Path) -> tuple[bytes, bytes, dict[str, int]]:
    if inspect_index(root)["status"] != "healthy":
        raise BackupError("index is not verified healthy; stop writers and inspect the index")
    marker = _read(root / "cache-revision", 64)
    raw = _read(root / "manifest.jsonl", MAX_MANIFEST_BYTES)
    if marker is None or raw is None or not _READY.fullmatch(marker):
        raise BackupError("committed publication marker unavailable")
    counts, _ = _manifest_members(raw)
    # Native graph storage can contain unreachable historical pages; remote
    # graphs are not local backup artifacts at all. Refuse instead of silently
    # omitting graph evidence in this initial logical format.
    if any(
        (root / name).exists() or (root / name).is_symlink()
        for name in ("graph.db", "graph.db-wal", "graph.db-shm", "graph.db-journal")
    ):
        raise BackupError("v1 backup supports only lexical/vector indexes without graph data")
    return marker, raw, counts


def _lexical_rows(root: Path):
    directory = root / "lexical"
    if not directory.exists():
        return
    import tantivy

    if not tantivy.Index.exists(str(directory)):
        return
    index = tantivy.Index.open(str(directory))
    from .stores.lexical import LEGACY_PROFILE, lexical_profile_for_schema

    if lexical_profile_for_schema(index.schema) != LEGACY_PROFILE:
        raise BackupError("v1 backup does not support this lexical index profile")
    searcher = index.searcher()
    count = searcher.num_docs
    if count > MAX_INDEX_ROWS:
        raise BackupError("lexical row limit exceeded")
    if count:
        hits = searcher.search(tantivy.Query.all_query(), limit=count).hits
        if len(hits) != count:
            raise BackupError("lexical snapshot changed")
        for _, address in hits:
            stored = searcher.doc(address)
            yield {key: stored.get_first(key) for key in _LEXICAL_FIELDS}


def _vector_rows(root: Path):
    directory = root / "vector"
    if not (directory / "chunks.lance").exists():
        return
    import lancedb

    table = lancedb.connect(str(directory)).open_table("chunks")
    expected = table.count_rows()
    if expected > MAX_INDEX_ROWS:
        raise BackupError("vector row limit exceeded")
    count = 0
    if expected:
        for batch in table.search().select(list(_VECTOR_FIELDS)).limit(expected).to_batches(batch_size=16):
            for row in batch.to_pylist():
                count += 1
                yield row
    if count != expected:
        raise BackupError("vector snapshot changed")


def _float32_exact(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and struct.unpack("<f", struct.pack("<f", value))[0] == value
    except (ValueError, OverflowError, struct.error):
        return False


def _validate_row(row: Any, kind: str, state: dict[str, Any]) -> None:
    fields = _LEXICAL_FIELDS if kind == "lexical" else _VECTOR_FIELDS
    if not isinstance(row, dict) or set(row) != set(fields):
        raise BackupError("invalid backup row fields")
    strings = set(fields) - {"ordinal", "vector"}
    if any(not isinstance(row[key], str) for key in strings):
        raise BackupError("invalid backup string fields")
    identity = row["id"], row["doc_id"]
    if any(not value or len(value) > 1024 for value in identity) or row["id"] in state["ids"]:
        raise BackupError("invalid or duplicate backup identity")
    state["ids"].add(row["id"])
    if kind == "lexical":
        if row["kind"] == "page":
            state["pages"].add(row["doc_id"])
        elif row["kind"] == "chunk":
            state["chunks"].add(identity)
            state["content"][identity] = hashlib.sha256(_json([row[key] for key in ("title", "source", "body", "meta")])).digest()
        else:
            raise BackupError("invalid lexical record kind")
    else:
        values = row["vector"]
        if (
            type(row["ordinal"]) is not int or row["ordinal"] < 0
            or not isinstance(values, list) or not 0 < len(values) <= 65_536
            or any(not _float32_exact(value) for value in values)
        ):
            raise BackupError("invalid vector backup value")
        if state["dimension"] not in (None, len(values)):
            raise BackupError("mixed vector dimensions")
        state["dimension"] = len(values)
        state["chunks"].add(identity)
        state["content"][identity] = hashlib.sha256(_json([row[key] for key in ("title", "source", "text", "meta")])).digest()


def _state() -> dict[str, Any]:
    return {"ids": set(), "chunks": set(), "pages": set(), "dimension": None, "content": {}}


def _validate_membership(expected: dict[str, int], lexical: dict[str, Any], vector: dict[str, Any]) -> None:
    counts = Counter({doc_id: count for doc_id, count in expected.items() if count})
    if (
        Counter(doc_id for _, doc_id in lexical["chunks"]) != counts
        or lexical["chunks"] != vector["chunks"]
        or lexical["content"] != vector["content"]
        or lexical["pages"] != set(counts)
    ):
        raise BackupError("logical backup identities or content do not match committed evidence")


def _payload(rows, kind, write=None, *, max_bytes: int = MAX_BACKUP_BYTES) -> tuple[dict[str, Any], str, dict[str, Any]]:
    digest = hashlib.sha256()
    logical_hashes = []
    state = _state()
    size = count = 0
    for row in rows:
        _validate_row(row, kind, state)
        encoded = _json(row) + b"\n"
        count += 1
        size += len(encoded)
        if count > MAX_INDEX_ROWS or len(encoded) > MAX_ROW_BYTES or size > max_bytes:
            raise BackupError("logical backup size limit exceeded")
        digest.update(encoded)
        logical_hashes.append(hashlib.sha256(encoded).digest())
        if write is not None:
            write(encoded)
    logical = hashlib.sha256(b"".join(sorted(logical_hashes))).hexdigest()
    return {"bytes": size, "sha256": digest.hexdigest(), "rows": count}, logical, state


def _member_info(data: bytes) -> dict[str, Any]:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def export_index_backup(root: Path, destination: Path, *, writers_stopped: bool = False) -> dict[str, Any]:
    """Write a new local ZIP only after a stable committed logical export.

    The caller must stop all index writers and close other indexing sessions.
    This is an explicit operator precondition, not an OS process lock. Check a
    second complete logical observation before publishing with no overwrite.
    """
    if writers_stopped is not True:
        raise BackupError("stop all writers and explicitly confirm writers_stopped")
    root, destination = Path(root), Path(destination)
    if root.is_symlink() or destination.exists() or destination.is_symlink():
        raise BackupError("backup source or destination unsupported; destination must not exist")
    root = root.resolve()
    parent = destination.parent.resolve()
    destination = parent / destination.name
    if not parent.is_dir() or destination.is_relative_to(root):
        raise BackupError("backup destination must be in an existing directory outside the index")
    temporary = None
    try:
        marker, manifest, expected = _committed(root)
        with tempfile.NamedTemporaryFile(dir=parent, prefix=".lightstack-backup-", delete=False) as stream:
            temporary = Path(stream.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("manifest.jsonl", manifest)
            archive.writestr("cache-revision", marker)
            members = {"manifest.jsonl": _member_info(manifest), "cache-revision": _member_info(marker)}
            if sum(member["bytes"] for member in members.values()) > MAX_BACKUP_BYTES:
                raise BackupError("logical backup size limit exceeded")
            observed = {}
            states = {}
            for kind, rows in (("lexical", _lexical_rows), ("vector", _vector_rows)):
                name = f"{kind}.jsonl"
                with archive.open(name, "w") as target:
                    members[name], observed[kind], states[kind] = _payload(
                        rows(root), kind, target.write,
                        max_bytes=MAX_BACKUP_BYTES - sum(member["bytes"] for member in members.values()),
                    )
                if sum(member["bytes"] for member in members.values()) > MAX_BACKUP_BYTES:
                    raise BackupError("logical backup size limit exceeded")
            _validate_membership(expected, states["lexical"], states["vector"])
            metadata = {"format": _FORMAT, "members": members, "dimension": states["vector"]["dimension"]}
            archive.writestr("backup.json", _json(metadata))
        # Independent second observation prevents publishing when a detectable
        # input change happened without updating the publication marker.
        if _committed(root)[:2] != (marker, manifest):
            raise BackupError("publication changed during backup")
        for kind, rows in (("lexical", _lexical_rows), ("vector", _vector_rows)):
            _, current, _ = _payload(rows(root), kind)
            if current != observed[kind]:
                raise BackupError("logical index changed during backup")
        if _committed(root)[:2] != (marker, manifest):
            raise BackupError("publication changed during backup")
        verification = verify_index_backup(temporary)
        # Link in the same directory atomically, without replacing a user file.
        # If this filesystem has no hardlinks, fail closed (no partial archive).
        os.link(temporary, destination)
        return verification
    except BackupError:
        raise
    except Exception as exc:
        raise BackupError("local index backup failed; no destination was published") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _parse_payload(stream, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    kind = name.removesuffix(".jsonl")
    state = _state()
    digest = hashlib.sha256()
    size = count = 0
    while line := stream.readline(MAX_ROW_BYTES + 1):
        if len(line) > MAX_ROW_BYTES or not line.endswith(b"\n"):
            raise BackupError("invalid backup row encoding")
        size += len(line)
        count += 1
        if size > MAX_BACKUP_BYTES or count > MAX_INDEX_ROWS:
            raise BackupError("logical backup size limit exceeded")
        row = json.loads(line)
        _validate_row(row, kind, state)
        if _json(row) + b"\n" != line:
            raise BackupError("noncanonical backup row")
        digest.update(line)
    return {"bytes": size, "sha256": digest.hexdigest(), "rows": count}, state


def _validate_zip_footer(path: Path) -> None:
    # Bound central-directory parsing before opening an untrusted archive.
    # v1 never emits split archives, ZIP64, comments, or extra trailing data.
    with path.open("rb") as stream:
        stream.seek(-22, os.SEEK_END)
        end = stream.read(22)
    signature, disk, central_disk, disk_count, total_count, size, offset, comment_size = struct.unpack("<4s4H2LH", end)
    if (
        signature != b"PK\x05\x06" or disk or central_disk or comment_size
        or disk_count != len(_PAYLOADS) + 1 or total_count != disk_count
        or size > MAX_METADATA_BYTES or offset + size + 22 != path.stat().st_size
    ):
        raise BackupError("invalid backup archive member layout or size")


def verify_index_backup(path: Path) -> dict[str, Any]:
    """Validate fixed ZIP entries, hashes, bounds and logical identities.

    This verifies internal consistency, not provenance/authenticity or
    restorability. It performs no extraction, storage mutation, or upload.
    """
    path = Path(path)
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BACKUP_BYTES + MAX_METADATA_BYTES + 4096:
            raise BackupError("invalid or oversized local backup archive")
        _validate_zip_footer(path)
        with zipfile.ZipFile(path, "r") as archive:
            infos = archive.infolist()
            if (
                len(infos) != len(_PAYLOADS) + 1
                or {member.filename for member in infos} != {*_PAYLOADS, "backup.json"}
                or any(
                    member.compress_type != zipfile.ZIP_STORED
                    or member.flag_bits & 1
                    or member.file_size < 0
                    or member.compress_size != member.file_size
                    or member.is_dir()
                    or (member.external_attr >> 16) & 0o170000 == 0o120000
                    for member in infos
                )
                or sum(member.file_size for member in infos if member.filename != "backup.json") > MAX_BACKUP_BYTES
                or archive.getinfo("backup.json").file_size > MAX_METADATA_BYTES
                or archive.getinfo("manifest.jsonl").file_size > MAX_MANIFEST_BYTES
                or archive.getinfo("cache-revision").file_size > 64
            ):
                raise BackupError("invalid backup archive member layout or size")
            raw_metadata = archive.read("backup.json")
            metadata = json.loads(raw_metadata)
            if (
                not isinstance(metadata, dict) or set(metadata) != {"format", "members", "dimension"}
                or _json(metadata) != raw_metadata
                or metadata["format"] != _FORMAT
                or not isinstance(metadata["members"], dict) or set(metadata["members"]) != set(_PAYLOADS)
            ):
                raise BackupError("invalid backup metadata")
            manifest = archive.read("manifest.jsonl")
            marker = archive.read("cache-revision")
            if not _READY.fullmatch(marker):
                raise BackupError("invalid backup publication marker")
            expected, _ = _manifest_members(manifest)
            actual = {"manifest.jsonl": _member_info(manifest), "cache-revision": _member_info(marker)}
            states = {}
            for kind in ("lexical", "vector"):
                name = f"{kind}.jsonl"
                with archive.open(name, "r") as source:
                    actual[name], states[kind] = _parse_payload(source, name)
            if _json(actual) != _json(metadata["members"]) or _json(metadata["dimension"]) != _json(states["vector"]["dimension"]):
                raise BackupError("backup member hashes, sizes or dimensions do not match")
            _validate_membership(expected, states["lexical"], states["vector"])
            return {
                "format": _FORMAT, "status": "verified", "sources": len(expected),
                "chunks": len(states["vector"]["chunks"]), "bytes": sum(member["bytes"] for member in actual.values()),
                "contains_sensitive_indexed_content": True, "graph_included": False,
                "verification": "internal file hashes and logical structure; no authenticity or restore guarantee",
            }
    except BackupError:
        raise
    except Exception as exc:
        raise BackupError("local backup is unreadable or structurally invalid") from exc
