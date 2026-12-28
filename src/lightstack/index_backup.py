"""Portable logical backup of committed local lexical/vector evidence.

The archive contains sensitive indexed text and source references, but not the
source files, configuration, conversations, caches, models, or old native
storage fragments. It is never uploaded. V2 also binds supported lexical schema
and validates present source receipts and certified raw Markdown references.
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
from .source_reconciliation import receipt_from_metadata
from .stores.lexical import LEGACY_PROFILE, UNICODE_PROFILE

MAX_BACKUP_BYTES = 128 * 1024 * 1024
MAX_ROW_BYTES = 512 * 1024
MAX_METADATA_BYTES = 64 * 1024
_FORMAT = "lightstack-logical-index/v1"
_FORMAT_V2 = "lightstack-logical-index/v2"
_SUPPORTED_PROFILES = {LEGACY_PROFILE, UNICODE_PROFILE}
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


def _manifest_members(raw: bytes, *, format: str = _FORMAT) -> tuple[dict[str, int], list[dict[str, Any]]]:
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
    fields = _MANIFEST_FIELDS | ({"source_receipt", "cross_reference"} if format == _FORMAT_V2 else set())
    if any(
        set(row) - fields or row.get("pending") or row.get("retired_ids")
        or row.get("graph_pending") or row.get("graph_stale")
        for row in rows
    ):
        raise BackupError("unsupported or uncommitted backup manifest")
    if any(row.get("graph_indexed") is not False for row in rows):
        raise BackupError("logical backup supports only lexical/vector indexes without graph data")
    profiles = {row.get("embedding_profile") for row in rows if row.get("chunks")}
    if len(profiles) > 1 or any(not isinstance(profile, str) or not _PROFILE.fullmatch(profile) for profile in profiles):
        raise BackupError("backup embedding profiles are mixed or unverified")
    if format == _FORMAT_V2:
        from .writer_journal import _parse_rows, require_ready_writer_manifest

        require_ready_writer_manifest(raw)
        _parse_rows(raw, {})
        if any("graph_profile" in row or "graph_projection" in row for row in rows):
            raise BackupError("v2 backup does not include graph projections")
        if any(not isinstance(row.get("title"), str) for row in rows):
            raise BackupError("v2 backup requires explicit source titles")
        if any("source_receipt" in row and receipt_from_metadata(row["source_receipt"]) is None for row in rows):
            raise BackupError("invalid source byte receipt in backup manifest")
        _certificate_ids(rows)
    return expected, rows


def _certificate_ids(rows: list[dict]) -> frozenset[str]:
    from .retrieval.certified_markdown import _certificates

    present = [row["cross_reference"] for row in rows if "cross_reference" in row]
    if not present:
        return frozenset()
    if any(not isinstance(cert, dict) or type(cert.get("bytes")) is not int for cert in present):
        raise BackupError("invalid cross-reference certificate in backup manifest")
    certificates = _certificates(rows)
    if certificates is None or len(certificates) != len(present):
        raise BackupError("invalid cross-reference certificate in backup manifest")
    return frozenset(certificates)


def _validate_v2_evidence(rows: list[dict], lexical: dict, vector: dict, marker: bytes) -> None:
    from .index_physical_coverage import inspect_physical_coverage
    from .retrieval.certified_markdown import bind_certified_markdown

    coverage = inspect_physical_coverage(rows, lexical["physical_pages"])
    counts = coverage["counts"]
    if counts is None or coverage["status"] == "mismatch" or counts["invalid_coverage_sources"] or counts["unknown_locator_sources"]:
        raise BackupError("v2 backup physical page membership is inconsistent or unverified")

    identities = _certificate_ids(rows)
    if not identities:
        return
    revision = marker.decode("ascii")
    projected = list(vector["certificate_rows"].values())
    if len(projected) != len(identities) or set(vector["certificate_rows"]) != identities:
        raise BackupError("certified cross-reference chunk is missing")
    if len(bind_certified_markdown(rows, projected, revision_before=revision, revision_after=revision)) != len(identities):
        raise BackupError("certified cross-reference content does not match exact indexed bytes")


def _committed(root: Path, *, format: str = _FORMAT) -> tuple[bytes, bytes, dict[str, int]]:
    if format == _FORMAT_V2:
        from .publication_guard import CorpusPublicationGuard, CorpusRecoveryRequired

        try:
            CorpusPublicationGuard(root).require()
        except CorpusRecoveryRequired:
            raise BackupError("index is not admitted by the current publication guard") from None
    if inspect_index(root)["status"] != "healthy":
        raise BackupError("index is not verified healthy; stop writers and inspect the index")
    marker = _read(root / "cache-revision", 64)
    raw = _read(root / "manifest.jsonl", MAX_MANIFEST_BYTES)
    if marker is None or raw is None or not _READY.fullmatch(marker):
        raise BackupError("committed publication marker unavailable")
    counts, _ = _manifest_members(raw, format=format)
    # Native graph storage can contain unreachable historical pages; remote
    # graphs are not local backup artifacts at all. Refuse instead of silently
    # omitting graph evidence in this initial logical format.
    if any(
        (root / name).exists() or (root / name).is_symlink()
        for name in ("graph.db", "graph.db-wal", "graph.db-shm", "graph.db-journal", "graph-invalidated")
    ):
        raise BackupError("logical backup supports only lexical/vector indexes without graph data")
    return marker, raw, counts


def _native_lexical_profile(root: Path) -> str:
    import tantivy

    from .stores.lexical import lexical_profile_for_schema

    directory = root / "lexical"
    if directory.is_symlink() or not directory.is_dir() or not tantivy.Index.exists(str(directory)):
        raise BackupError("v2 backup requires an existing supported lexical index profile")
    profile = lexical_profile_for_schema(tantivy.Index.open(str(directory)).schema)
    if profile not in _SUPPORTED_PROFILES:
        raise BackupError("v2 backup does not support this lexical index profile")
    return profile


def _lexical_rows(root: Path, *, profile: str = LEGACY_PROFILE, strict: bool = False):
    directory = root / "lexical"
    if not directory.exists():
        return
    import tantivy

    if not tantivy.Index.exists(str(directory)):
        return
    index = tantivy.Index.open(str(directory))
    from .stores.lexical import lexical_profile_for_schema

    if lexical_profile_for_schema(index.schema) != profile or profile not in _SUPPORTED_PROFILES:
        raise BackupError("backup does not support this lexical index profile")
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
            if strict:
                fields = stored.to_dict()
                if set(fields) != set(_LEXICAL_FIELDS) or any(
                    not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], str)
                    for values in fields.values()
                ):
                    raise BackupError("unsupported native lexical row field multiplicity")
            yield {key: stored.get_first(key) for key in _LEXICAL_FIELDS}


def _vector_rows(root: Path, *, strict: bool = False):
    directory = root / "vector"
    if not (directory / "chunks.lance").exists():
        return
    import lancedb

    table = lancedb.connect(str(directory)).open_table("chunks")
    if strict:
        import pyarrow as pa

        schema = table.schema
        if tuple(schema.names) != _VECTOR_FIELDS:
            raise BackupError("unsupported native vector row schema")
        for field in schema:
            if field.name == "vector":
                valid = pa.types.is_fixed_size_list(field.type) and field.type.value_type == pa.float32() and 0 < field.type.list_size <= 65_536
            else:
                valid = field.type == (pa.int32() if field.name == "ordinal" else pa.string())
            if not valid:
                raise BackupError("unsupported native vector row schema")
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
    manifest_by_id = state.get("manifest_by_id")
    if manifest_by_id is not None:
        # V2 admits only exact reconstructable Unicode strings and current
        # normalized locator encoding; historical or arbitrary metadata is not
        # silently promoted to a qualified modern archive.
        for key in strings:
            row[key].encode("utf-8", errors="strict")
        from .pipeline import _locator_meta

        meta = json.loads(row["meta"])
        if not isinstance(meta, dict) or row["meta"] != _locator_meta(meta.get("locator")):
            raise BackupError("unsupported v2 backup row provenance encoding")
        manifest_row = manifest_by_id.get(row["doc_id"])
        if manifest_row is None or row["source"] != manifest_row["path"] or row["title"] != manifest_row["title"]:
            raise BackupError("v2 backup row source or title differs from committed journal")
    if kind == "lexical":
        if row["kind"] == "page":
            state["pages"].add(row["doc_id"])
            if manifest_by_id is not None:
                from .index_physical_coverage import lexical_page_observation

                state["physical_pages"].append(lexical_page_observation(row["doc_id"], [row["meta"]]))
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
        if manifest_by_id is not None:
            if row["ordinal"] >= manifest_row["chunks"] or (row["doc_id"], row["ordinal"]) in state["ordinals"]:
                raise BackupError("v2 backup row ordinal differs from committed chunk counts")
            state["ordinals"].add((row["doc_id"], row["ordinal"]))
        if row["id"] in state.get("certificate_ids", ()):
            from .retrieval.cross_references import MAX_REGION_BYTES, MAX_SNAPSHOT_BYTES

            if row["meta"] != "{}":
                raise BackupError("certified backup row must retain exact file-level provenance")
            size = len(row["text"].encode("utf-8", errors="strict"))
            state["certificate_bytes"] += size
            if size > MAX_REGION_BYTES or state["certificate_bytes"] > MAX_SNAPSHOT_BYTES:
                raise BackupError("certified backup rows exceed bounded raw evidence")
            state["certificate_rows"][row["id"]] = {
                **{key: row[key] for key in ("id", "doc_id", "source", "title", "ordinal", "text")}, "locator": None,
            }
        state["chunks"].add(identity)
        state["content"][identity] = hashlib.sha256(_json([row[key] for key in ("title", "source", "text", "meta")])).digest()


def _state(manifest_rows: list[dict] | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {"ids": set(), "chunks": set(), "pages": set(), "dimension": None, "content": {}}
    if manifest_rows is not None:
        state.update(manifest_by_id={row["doc_id"]: row for row in manifest_rows}, ordinals=set(),
                     certificate_ids=_certificate_ids(manifest_rows), certificate_rows={}, certificate_bytes=0, physical_pages=[])
    return state


def _validate_membership(expected: dict[str, int], lexical: dict[str, Any], vector: dict[str, Any]) -> None:
    counts = Counter({doc_id: count for doc_id, count in expected.items() if count})
    if (
        Counter(doc_id for _, doc_id in lexical["chunks"]) != counts
        or lexical["chunks"] != vector["chunks"]
        or lexical["content"] != vector["content"]
        or lexical["pages"] != set(counts)
    ):
        raise BackupError("logical backup identities or content do not match committed evidence")


def _payload(rows, kind, write=None, *, max_bytes: int = MAX_BACKUP_BYTES, manifest_rows: list[dict] | None = None) -> tuple[dict[str, Any], str, dict[str, Any]]:
    digest = hashlib.sha256()
    logical_hashes = []
    state = _state(manifest_rows)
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


def export_index_backup(root: Path, destination: Path, *, writers_stopped: bool = False, version: int = 1) -> dict[str, Any]:
    """Write a new local ZIP only after a stable committed logical export.

    The caller must stop all index writers and close other indexing sessions.
    This is an explicit operator precondition, not an OS process lock. Check a
    second complete logical observation before publishing with no overwrite.
    """
    if writers_stopped is not True:
        raise BackupError("stop all writers and explicitly confirm writers_stopped")
    if type(version) is not int or version not in (1, 2):
        raise BackupError("unsupported logical backup format version")
    format = _FORMAT_V2 if version == 2 else _FORMAT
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
        marker, manifest, expected = _committed(root, format=format)
        profile = _native_lexical_profile(root) if version == 2 else LEGACY_PROFILE
        rows_v2 = _manifest_members(manifest, format=format)[1] if version == 2 else None

        def lexical_rows(path):
            return _lexical_rows(path, profile=profile, strict=True) if version == 2 else _lexical_rows(path)

        def vector_rows(path):
            return _vector_rows(path, strict=True) if version == 2 else _vector_rows(path)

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
            for kind, rows in (("lexical", lexical_rows), ("vector", vector_rows)):
                name = f"{kind}.jsonl"
                with archive.open(name, "w") as target:
                    members[name], observed[kind], states[kind] = _payload(
                        rows(root), kind, target.write,
                        max_bytes=MAX_BACKUP_BYTES - sum(member["bytes"] for member in members.values()),
                        manifest_rows=rows_v2,
                    )
                if sum(member["bytes"] for member in members.values()) > MAX_BACKUP_BYTES:
                    raise BackupError("logical backup size limit exceeded")
            _validate_membership(expected, states["lexical"], states["vector"])
            metadata = {"format": format, "members": members, "dimension": states["vector"]["dimension"]}
            if rows_v2 is not None:
                _validate_v2_evidence(rows_v2, states["lexical"], states["vector"], marker)
                metadata["lexical_profile"] = profile
            archive.writestr("backup.json", _json(metadata))
        # Independent second observation prevents publishing when a detectable
        # input change happened without updating the publication marker.
        if _committed(root, format=format)[:2] != (marker, manifest) or (version == 2 and _native_lexical_profile(root) != profile):
            raise BackupError("publication changed during backup")
        for kind, rows in (("lexical", lexical_rows), ("vector", vector_rows)):
            _, current, _ = _payload(rows(root), kind, manifest_rows=rows_v2)
            if current != observed[kind]:
                raise BackupError("logical index changed during backup")
        if _committed(root, format=format)[:2] != (marker, manifest) or (version == 2 and _native_lexical_profile(root) != profile):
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


def _parse_payload(stream, name: str, *, manifest_rows: list[dict] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    kind = name.removesuffix(".jsonl")
    state = _state(manifest_rows)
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
            format = metadata.get("format") if isinstance(metadata, dict) else None
            expected_fields = {"format", "members", "dimension"} | ({"lexical_profile"} if format == _FORMAT_V2 else set())
            if (
                not isinstance(metadata, dict) or set(metadata) != expected_fields
                or _json(metadata) != raw_metadata
                or format not in (_FORMAT, _FORMAT_V2)
                or (format == _FORMAT_V2 and metadata.get("lexical_profile") not in _SUPPORTED_PROFILES)
                or not isinstance(metadata["members"], dict) or set(metadata["members"]) != set(_PAYLOADS)
            ):
                raise BackupError("invalid backup metadata")
            manifest = archive.read("manifest.jsonl")
            marker = archive.read("cache-revision")
            if not _READY.fullmatch(marker):
                raise BackupError("invalid backup publication marker")
            expected, manifest_rows = _manifest_members(manifest, format=format)
            rows_v2 = manifest_rows if format == _FORMAT_V2 else None
            actual = {"manifest.jsonl": _member_info(manifest), "cache-revision": _member_info(marker)}
            states = {}
            for kind in ("lexical", "vector"):
                name = f"{kind}.jsonl"
                with archive.open(name, "r") as source:
                    actual[name], states[kind] = _parse_payload(source, name, manifest_rows=rows_v2)
            if _json(actual) != _json(metadata["members"]) or _json(metadata["dimension"]) != _json(states["vector"]["dimension"]):
                raise BackupError("backup member hashes, sizes or dimensions do not match")
            _validate_membership(expected, states["lexical"], states["vector"])
            report = {
                "format": format, "status": "verified", "sources": len(expected),
                "chunks": len(states["vector"]["chunks"]), "bytes": sum(member["bytes"] for member in actual.values()),
                "contains_sensitive_indexed_content": True, "graph_included": False,
                "verification": "internal file hashes and logical structure; no authenticity or restore guarantee",
            }
            if rows_v2 is not None:
                _validate_v2_evidence(rows_v2, states["lexical"], states["vector"], marker)
                report.update(lexical_profile=metadata["lexical_profile"],
                              source_receipts=sum("source_receipt" in row for row in rows_v2),
                              certified_cross_references=len(_certificate_ids(rows_v2)))
            return report
    except BackupError:
        raise
    except Exception as exc:
        raise BackupError("local backup is unreadable or structurally invalid") from exc
