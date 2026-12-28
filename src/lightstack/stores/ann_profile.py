"""Explicit owned IVF_FLAT/L2 derivative admission, exact search by default.

No query creates, refreshes, replaces, or optimizes a native index. A profile
only certifies a particular local derivative against one ready publication,
declared embedding space, table version, dimension and full row coverage.
Approximate recall or latency is not certified. The trusted service must hold
its existing operation gate around creation and retrieval.
"""
from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

from ..errors import StoreError
from ..publication_guard import CorpusRecoveryRequired, _bounded_read

ANN_INDEX_NAME = "lightstack_ivf_flat_v1"
ANN_PROFILE_FILENAME = "ann-profile-v1.json"
ANN_PROFILE = "ivf-flat-l2-v1"
MIN_ANN_ROWS = 4096
MAX_ANN_ROWS = 1_000_000
MAX_ANN_DIMENSION = 4096
MAX_PARTITIONS = 64
MIN_PROBES = 4
MAX_PROFILE_BYTES = 4096
MAX_LISTED_INDICES = 32
_READY = re.compile(r"ready:[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class AnnUnavailable(StoreError):
    code = "ann_unavailable"


@dataclass(frozen=True, slots=True)
class AnnDecision:
    use_ann: bool
    reason: str
    nprobes: int | None = None


@dataclass(frozen=True, slots=True)
class AnnCorpusScope:
    """Verified declared embedding space of the current local vector corpus."""

    embedding_profile: str
    dimension: int
    row_count: int
    revision: str


@dataclass(frozen=True, slots=True)
class _OwnedProfile:
    version: int
    profile: str
    index_name: str
    index_uuid: str
    column: str
    metric: str
    index_type: str
    corpus_revision: str
    embedding_profile: str
    dimension: int
    row_count: int
    table_version: int
    partitions: int
    nprobes: int


def profile_path(root: Path) -> Path:
    return Path(root) / "vector" / ANN_PROFILE_FILENAME


def _positive(value: object, maximum: int) -> bool:
    return type(value) is int and 1 <= value <= maximum


def _tuning(rows: int, dimension: int, partitions: int, nprobes: int) -> bool:
    return (
        _positive(rows, MAX_ANN_ROWS) and rows >= MIN_ANN_ROWS
        and _positive(dimension, MAX_ANN_DIMENSION)
        and _positive(partitions, MAX_PARTITIONS) and partitions >= MIN_PROBES
        and rows >= partitions * 16
        and _positive(nprobes, partitions) and nprobes >= MIN_PROBES
    )


def _ready_revision(root: Path) -> str | None:
    try:
        raw = _bounded_read(Path(root) / "cache-revision", 64)
        if raw is None:
            return None
        value = raw.decode("ascii", errors="strict")
        return value if _READY.fullmatch(value) else None
    except (CorpusRecoveryRequired, OSError, UnicodeError, ValueError):
        return None


def _private_vector_dir(root: Path) -> bool:
    try:
        return stat.S_ISDIR(Path(root).lstat().st_mode) and stat.S_ISDIR(
            (Path(root) / "vector").lstat().st_mode
        )
    except OSError:
        return False


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate ANN profile field")
        result[key] = value
    return result


def _load_profile(root: Path) -> _OwnedProfile | None:
    try:
        if not _private_vector_dir(root):
            return None
        raw = _bounded_read(profile_path(root), MAX_PROFILE_BYTES)
        if raw is None:
            return None
        data = json.loads(raw, object_pairs_hook=_pairs)
        if not isinstance(data, dict) or set(data) != set(_OwnedProfile.__dataclass_fields__):
            return None
        value = _OwnedProfile(**data)
        if (
            type(value.version) is not int or value.version != 1 or value.profile != ANN_PROFILE
            or value.index_name != ANN_INDEX_NAME or value.column != "vector"
            or value.metric != "l2" or value.index_type != "IVF_FLAT"
            or not isinstance(value.index_uuid, str) or _UUID.fullmatch(value.index_uuid) is None
            or not isinstance(value.corpus_revision, str) or _READY.fullmatch(value.corpus_revision) is None
            or not isinstance(value.embedding_profile, str) or _DIGEST.fullmatch(value.embedding_profile) is None
            or not _positive(value.table_version, 2**63-1)
            or not _tuning(value.row_count, value.dimension, value.partitions, value.nprobes)
        ):
            return None
        return value
    except (CorpusRecoveryRequired, OSError, ValueError, TypeError, RecursionError):
        return None


def _vector_indices(table) -> list:
    """Reject ambiguous native listings rather than guessing index ownership."""
    entries = list(islice(table.list_indices(), MAX_LISTED_INDICES + 1))
    if len(entries) > MAX_LISTED_INDICES:
        raise AnnUnavailable("Native vector index listing exceeds the supported bound.")
    result = []
    for entry in entries:
        columns = getattr(entry, "columns", None)
        if (
            not isinstance(columns, (list, tuple)) or not columns
            or any(not isinstance(column, str) or not column for column in columns)
        ):
            raise AnnUnavailable("Native vector index columns could not be verified.")
        if "vector" in columns:
            result.append(entry)
    return result


def _owned_index_uuid(table, rows: int) -> str | None:
    entries = _vector_indices(table)
    if len(entries) != 1:
        return None
    entry = entries[0]
    uuid = getattr(entry, "index_uuid", None)
    details = getattr(entry, "index_details", None)
    if (
        getattr(entry, "name", None) != ANN_INDEX_NAME
        or getattr(entry, "index_type", None) != "IvfFlat"
        or list(entry.columns) != ["vector"]
        or not isinstance(uuid, str) or _UUID.fullmatch(uuid) is None
        or type(getattr(entry, "num_indexed_rows", None)) is not int or entry.num_indexed_rows != rows
        or type(getattr(entry, "num_unindexed_rows", None)) is not int or entry.num_unindexed_rows != 0
        or not isinstance(details, dict) or details.get("metric_type") != "L2"
    ):
        return None
    stats = table.index_stats(ANN_INDEX_NAME)
    if (
        stats is None or getattr(stats, "index_type", None) != "IVF_FLAT"
        or getattr(stats, "distance_type", None) != "l2"
        or type(getattr(stats, "num_indexed_rows", None)) is not int or stats.num_indexed_rows != rows
        or type(getattr(stats, "num_unindexed_rows", None)) is not int or stats.num_unindexed_rows != 0
        or type(getattr(stats, "num_indices", None)) is not int or stats.num_indices != 1
    ):
        return None
    return uuid


def _table_shape(table) -> tuple[int, int, int]:
    if getattr(table, "name", None) != "chunks":
        raise AnnUnavailable("Unexpected native vector table.")
    dimension = table.schema.field("vector").type.list_size
    rows, version = table.count_rows(), table.version
    if (
        not _positive(rows, MAX_ANN_ROWS) or not _positive(dimension, MAX_ANN_DIMENSION)
        or not _positive(version, 2**63-1)
    ):
        raise AnnUnavailable("Native vector table is outside the ANN profile bounds.")
    return rows, dimension, version


def resolve_ann_corpus(root: Path, table) -> AnnCorpusScope:
    """Strict read-only local scope for SDK/CLI build and opted-in search.

    Require every nonempty committed manifest row to declare the same exact
    embedding profile; an old unknown profile is never promoted by guessing.
    Check current native row total and persisted fixed dimension without
    loading a provider or reading original files. Caller holds operation gate.
    """
    from ..writer_journal import load_writer_manifest

    try:
        if not _private_vector_dir(root):
            raise AnnUnavailable("ANN requires an existing local vector corpus.")
        revision = _ready_revision(root)
        if revision is None:
            raise AnnUnavailable("ANN requires a ready indexed corpus.")
        shape = _table_shape(table)
        rows, dimension, _version = shape
        metadata = _bounded_read(Path(root) / "vector" / "meta.json", 64 * 1024)
        if metadata is None:
            raise AnnUnavailable("ANN requires verified native vector metadata.")
        meta = json.loads(metadata, object_pairs_hook=_pairs)
        if not isinstance(meta, dict) or type(meta.get("dim")) is not int or meta["dim"] != dimension:
            raise AnnUnavailable("ANN native vector dimension is unknown or inconsistent.")
        manifest = load_writer_manifest(root)
        count, profile = 0, None
        for row in manifest.values():
            chunks = row.get("chunks")
            if row.get("pending", False) is not False or type(chunks) is not int or chunks < 0:
                raise AnnUnavailable("ANN requires committed document records.")
            if not chunks:
                continue
            declared = row.get("embedding_profile")
            if not isinstance(declared, str) or _DIGEST.fullmatch(declared) is None:
                raise AnnUnavailable("ANN requires a known embedding profile for every indexed document.")
            if profile is not None and profile != declared:
                raise AnnUnavailable("ANN cannot use mixed embedding profiles.")
            profile = declared
            count += chunks
            if count > MAX_ANN_ROWS:
                raise AnnUnavailable("ANN corpus exceeds the supported row limit.")
        if (
            profile is None or count != rows
            or _ready_revision(root) != revision or _table_shape(table) != shape
        ):
            raise AnnUnavailable("ANN corpus scope is incomplete or changed.")
        return AnnCorpusScope(profile, dimension, count, revision)
    except AnnUnavailable:
        raise
    except Exception:
        raise AnnUnavailable("ANN corpus scope could not be verified.") from None


def decide_ann(
    table, root: Path, *, enabled: bool = False, filtered: bool = False,
    embedding_profile: str | None = None, expected_dimension: int | None = None,
) -> AnnDecision:
    """Admit ANN only for a complete, unchanged explicit local owned profile."""
    if not enabled:
        return AnnDecision(False, "disabled")
    if filtered:
        return AnnDecision(False, "filtered_exact")
    if not isinstance(embedding_profile, str) or _DIGEST.fullmatch(embedding_profile) is None:
        return AnnDecision(False, "embedding_profile_unknown")
    value = _load_profile(root)
    if value is None:
        return AnnDecision(False, "profile_missing_or_invalid")
    if value.embedding_profile != embedding_profile:
        return AnnDecision(False, "embedding_profile_changed")
    if (
        expected_dimension is None or not _positive(expected_dimension, MAX_ANN_DIMENSION)
        or expected_dimension != value.dimension
    ):
        return AnnDecision(False, "dimension_unknown_or_changed")
    revision = _ready_revision(root)
    if revision is None or revision != value.corpus_revision:
        return AnnDecision(False, "publication_changed")
    try:
        shape = _table_shape(table)
        if shape != (value.row_count, value.dimension, value.table_version):
            return AnnDecision(False, "native_table_changed")
        if _owned_index_uuid(table, value.row_count) != value.index_uuid:
            return AnnDecision(False, "index_missing_or_incomplete")
        if _table_shape(table) != shape or _ready_revision(root) != revision:
            return AnnDecision(False, "publication_changed")
    except Exception:
        return AnnDecision(False, "native_index_unverified")
    return AnnDecision(True, "owned_profile_ready", value.nprobes)


def _write_profile(root: Path, value: _OwnedProfile) -> None:
    path = profile_path(root)
    if not _private_vector_dir(root) or path.exists() or path.is_symlink():
        raise AnnUnavailable("An existing or unavailable ANN profile was not overwritten.")
    raw = json.dumps(asdict(value), sort_keys=True, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_PROFILE_BYTES:
        raise AnnUnavailable("ANN profile exceeds its local bound.")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".ann-profile-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Single-owner service gate: no competing profile writer is supported.
        if path.exists() or path.is_symlink():
            raise AnnUnavailable("An existing ANN profile was not overwritten.")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_owned_ann(
    table, root: Path, *, embedding_profile: str, expected_dimension: int,
    partitions: int = 8, nprobes: int = 4,
) -> AnnDecision:
    """Explicitly create the named derivative; never replace a foreign index.

    Caller must establish ready corpus admission, existing embedding profile,
    and hold the service writer gate. If a build cannot publish its complete
    profile, the resulting derivative remains unqualified and queries exact.
    """
    if (
        not isinstance(embedding_profile, str) or _DIGEST.fullmatch(embedding_profile) is None
        or not _positive(expected_dimension, MAX_ANN_DIMENSION)
        or not _positive(partitions, MAX_PARTITIONS) or partitions < MIN_PROBES
        or not _positive(nprobes, partitions) or nprobes < MIN_PROBES
        or not _private_vector_dir(root)
    ):
        raise AnnUnavailable("ANN build requires the exact ready local embedding profile.")
    revision = _ready_revision(root)
    if revision is None:
        raise AnnUnavailable("ANN build requires a ready indexed corpus.")
    existing = decide_ann(
        table, root, enabled=True, embedding_profile=embedding_profile,
        expected_dimension=expected_dimension,
    )
    if existing.use_ann:
        prior = _load_profile(root)
        if prior is not None and prior.partitions == partitions and prior.nprobes == nprobes:
            return existing
        raise AnnUnavailable("Existing owned ANN tuning differs; no index was replaced.")
    try:
        if profile_path(root).exists() or profile_path(root).is_symlink() or _vector_indices(table):
            raise AnnUnavailable("An existing native ANN index or profile was not replaced.")
        rows, dimension, _version = _table_shape(table)
        if dimension != expected_dimension or not _tuning(rows, dimension, partitions, nprobes):
            raise AnnUnavailable("Native corpus size, dimension or ANN tuning is outside supported bounds.")
        from lancedb.index import IvfFlat

        table.create_index(
            "vector", config=IvfFlat(
                distance_type="l2", num_partitions=partitions, sample_rate=128, max_iterations=20,
            ),
            replace=False, name=ANN_INDEX_NAME,
        )
        after_rows, after_dimension, after_version = _table_shape(table)
        identity = _owned_index_uuid(table, rows)
        if (
            after_rows != rows or after_dimension != dimension or identity is None
            or _ready_revision(root) != revision
            or _table_shape(table) != (after_rows, after_dimension, after_version)
        ):
            raise AnnUnavailable("ANN derivative could not be fully verified; exact retrieval remains required.")
        _write_profile(root, _OwnedProfile(
            version=1, profile=ANN_PROFILE, index_name=ANN_INDEX_NAME, index_uuid=identity,
            column="vector", metric="l2", index_type="IVF_FLAT", corpus_revision=revision,
            embedding_profile=embedding_profile, dimension=dimension, row_count=rows,
            table_version=after_version, partitions=partitions, nprobes=nprobes,
        ))
        decision = decide_ann(
            table, root, enabled=True, embedding_profile=embedding_profile, expected_dimension=expected_dimension,
        )
        if not decision.use_ann:
            raise AnnUnavailable("ANN derivative profile could not be verified; exact retrieval remains required.")
        return decision
    except AnnUnavailable:
        raise
    except Exception:
        raise AnnUnavailable("ANN derivative creation failed; exact retrieval remains required.") from None


def prepare_vector_query(
    table, vector, root: Path, *, ann_enabled: bool = False, filtered: bool = False,
    embedding_profile: str | None = None, expected_dimension: int | None = None,
):
    """Build an L2 query; every unqualified route explicitly bypasses indexes."""
    decision = decide_ann(
        table, root, enabled=ann_enabled, filtered=filtered,
        embedding_profile=embedding_profile, expected_dimension=expected_dimension,
    )
    query = table.search(vector).distance_type("l2")
    if decision.use_ann:
        try:
            return query.nprobes(decision.nprobes), decision
        except Exception:
            decision = AnnDecision(False, "native_query_unverified")
            query = table.search(vector).distance_type("l2")
    # Never rely on LanceDB's implicit choice, even if a foreign ANN exists.
    return query.bypass_vector_index(), decision
