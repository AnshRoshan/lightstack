"""Bounded, local-only inspection of persisted lexical/vector index identity."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .index_chunk_evidence import ChunkEvidence
from .index_physical_coverage import (
    PhysicalPageRecord,
    finite_json_float,
    inspect_physical_coverage,
    lexical_page_observation,
    reject_json_constant,
    unique_json_object,
)

MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_MANIFEST_ROWS = 5_000
MAX_INDEX_ROWS = 10_000
MAX_STORE_ENTRIES = 20_000
_MARKER = re.compile(rb"(ready|dirty):[0-9a-f]{32}")
_PROFILE = re.compile(r"[0-9a-f]{64}")


def _read(path: Path, max_bytes: int) -> bytes | None:
    if path.is_symlink():
        raise ValueError("unexpected symlink")
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError("not a regular file")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("inspection limit")
    return data


def _local_tree(path: Path) -> None:
    """Do not follow symlinks or inspect an unbounded index tree."""
    pending = [path]
    count = 0
    while pending:
        entry = pending.pop()
        count += 1
        if count > MAX_STORE_ENTRIES:
            raise ValueError("inspection limit")
        if entry.is_symlink():
            raise ValueError("unexpected symlink")
        if entry.is_dir():
            for child in entry.iterdir():
                if count + len(pending) >= MAX_STORE_ENTRIES:
                    raise ValueError("inspection limit")
                pending.append(child)
        elif entry.exists() and not entry.is_file():
            raise ValueError("not a regular file")


def _manifest(data: bytes) -> tuple[dict[str, int], list[dict[str, Any]]]:
    lines = data.splitlines()
    if len(lines) > MAX_MANIFEST_ROWS:
        raise OverflowError("manifest row limit")
    counts: dict[str, int] = {}
    paths: set[str] = set()
    rows = []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(
            line, object_pairs_hook=unique_json_object,
            parse_constant=reject_json_constant, parse_float=finite_json_float,
        )
        if not isinstance(row, dict):
            raise ValueError("invalid manifest row")
        source, doc_id, chunks = row.get("path"), row.get("doc_id"), row.get("chunks")
        if (
            not isinstance(source, str) or not source or source in paths
            or not isinstance(doc_id, str) or not doc_id or len(doc_id) > 1024
            or doc_id in counts
            or (chunks is not None and (type(chunks) is not int or chunks < 0))
            or (chunks is None and row.get("pending") is not True)
        ):
            raise ValueError("invalid or duplicate manifest identity")
        for flag in ("pending", "graph_stale", "graph_pending", "graph_indexed"):
            if flag in row and type(row[flag]) is not bool:
                raise ValueError("invalid manifest state")
        paths.add(source)
        counts[doc_id] = chunks or 0
        rows.append(row)
    return counts, rows


def _lexical(root: Path, *, evidence: ChunkEvidence | None = None) -> tuple[int, list[tuple[str, str, str]] | None, list[PhysicalPageRecord] | None]:
    directory = root / "lexical"
    _local_tree(directory)
    if not directory.exists():
        return 0, [], []
    import tantivy

    if not tantivy.Index.exists(str(directory)):
        if any(directory.iterdir()):
            raise ValueError("unreadable lexical index")
        return 0, [], []
    index = tantivy.Index.open(str(directory))
    searcher = index.searcher()
    count = searcher.num_docs
    if count > MAX_INDEX_ROWS:
        return count, None, None
    if not count:
        return 0, [], []
    hits = searcher.search(tantivy.Query.all_query(), limit=count).hits
    if len(hits) != count:
        raise ValueError("inconsistent lexical read")
    rows = []
    pages = []
    for _, address in hits:
        doc = searcher.doc(address)
        values = [doc.get_all(field) for field in ("id", "doc_id", "kind")]
        if not all(len(value) == 1 and isinstance(value[0], str) and 0 < len(value[0]) <= 1024 for value in values):
            raise ValueError("invalid or ambiguous lexical identity")
        identity = [value[0] for value in values]
        rows.append(tuple(identity))
        if evidence is not None and evidence.available and identity[2] == "chunk":
            evidence.observe_lexical((identity[0], identity[1]), doc)
        if identity[2] == "page":
            pages.append(lexical_page_observation(identity[1], doc.get_all("meta")))
    return count, rows, pages


def _vector(root: Path, *, evidence: ChunkEvidence | None = None) -> tuple[int, list[tuple[str, str]] | None, bool]:
    directory = root / "vector"
    _local_tree(directory)
    if not (directory / "chunks.lance").exists():
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("unreadable vector index")
        return 0, [], True
    import lancedb

    table = lancedb.connect(str(directory)).open_table("chunks")
    count = table.count_rows()
    meta_bytes = _read(directory / "meta.json", 4096)
    meta = json.loads(meta_bytes) if meta_bytes else {}
    dimension = table.schema.field("vector").type.list_size
    meta_ok = (
        isinstance(meta, dict)
        and type(meta.get("dim")) is int
        and meta["dim"] == dimension > 0
    )
    if count > MAX_INDEX_ROWS:
        return count, None, meta_ok
    if not count:
        return 0, [], meta_ok
    rows = None
    if evidence is not None and evidence.available:
        rows = evidence.observe_vector(table, count)
    if rows is None:
        # Keep identity-only findings available even if the optional evidence
        # scan ran out of budget. No more evidence fields are read here.
        rows = []
        values = table.search().select(["id", "doc_id"]).limit(count).to_list()
        for row in values:
            identity = row["id"], row["doc_id"]
            if not all(isinstance(value, str) and 0 < len(value) <= 1024 for value in identity):
                raise ValueError("invalid vector identity")
            rows.append(identity)
    if len(rows) != count:
        raise ValueError("inconsistent vector read")
    return count, rows, meta_ok


def inspect_index(root: Path, *, verify_chunk_evidence: bool = False) -> dict[str, Any]:
    """Return bounded counts/state, without opening source paths or creating stores.

    Healthy means the checked manifest and bounded local index identities agreed
    during inspection. The optional chunk check compares exact stored text,
    title, source and locator metadata across lexical/vector chunks. Validated
    native PDF/PPT extraction coverage also has a bounded physical page/slide
    membership check. Neither source freshness,
    vector contents nor graph edges are verified. Stop other writers before
    inspecting; there is no global lock.
    """
    root = Path(root)
    evidence = ChunkEvidence() if verify_chunk_evidence else None
    findings: list[dict[str, str]] = []
    counts: dict[str, int | None] = {
        "manifest_sources": None,
        "expected_chunks": None,
        "lexical_records": None,
        "vector_chunks": None,
    }

    physical_coverage = inspect_physical_coverage([], None)

    def finding(code: str, severity: str) -> None:
        findings.append({"code": code, "severity": severity})

    def result() -> dict[str, Any]:
        comparison = None
        if evidence is not None:
            comparison = evidence.report(stable=not findings)
            if comparison["status"] == "mismatch":
                finding("chunk_evidence_projection_mismatch", "dirty")
            elif comparison["status"] == "unknown" and not findings:
                finding("chunk_evidence_projection_unverified", "unknown")
        status = (
            "dirty" if any(f["severity"] == "dirty" for f in findings)
            else "unknown" if findings
            else "healthy"
        )
        result = {
            "status": status,
            "counts": counts,
            "findings": findings,
            "scope": "local manifest, publication marker, lexical/vector chunk identities, page document membership, qualified PDF/PPT physical locations and vector dimension",
            "physical_coverage": physical_coverage,
            "not_checked": [
                "source freshness",
                "unqualified lexical page counts or locations" if physical_coverage["counts"] and physical_coverage["counts"]["qualified_sources"] else "lexical page counts or locations",
                "semantic extraction completeness", "vector values", "graph content", "model execution",
            ],
        }

        if comparison is not None:
            result["chunk_evidence"] = comparison
        return result

    if root.is_symlink() or not root.is_dir():
        finding("root_missing_or_unsupported", "unknown")
        return result()
    try:
        marker = _read(root / "cache-revision", 64)
        manifest = _read(root / "manifest.jsonl", MAX_MANIFEST_BYTES)
    except (OSError, ValueError):
        finding("publication_files_unreadable_or_oversized", "unknown")
        return result()
    if marker is None:
        finding("publication_marker_missing", "unknown")
    elif not _MARKER.fullmatch(marker):
        finding("publication_marker_invalid", "dirty")
    elif marker.startswith(b"dirty:"):
        finding("publication_pending", "dirty")

    expected = None
    rows = []
    if manifest is None:
        finding("manifest_missing", "unknown")
    else:
        try:
            expected, rows = _manifest(manifest)
        except OverflowError:
            finding("manifest_row_limit", "unknown")
        except (ValueError, TypeError, UnicodeError, RecursionError):
            finding("manifest_invalid", "dirty")
    if expected is not None:
        counts["manifest_sources"] = len(expected)
        counts["expected_chunks"] = sum(expected.values())
        if any(row.get("pending") for row in rows):
            finding("manifest_pending", "dirty")
        profiles = [row.get("embedding_profile") for row in rows if row.get("chunks") or row.get("pending")]
        validated = [profile for profile in profiles if isinstance(profile, str) and _PROFILE.fullmatch(profile)]
        if len(set(validated)) > 1:
            finding("embedding_profiles_mixed", "dirty")
        if len(validated) != len(profiles):
            finding("embedding_profiles_unverified", "unknown")
    if (root / "graph-invalidated").exists() or any(row.get("graph_pending") or row.get("graph_stale") for row in rows):
        finding("graph_rebuild_required", "dirty")

    lexical = vector = lexical_pages = None
    try:
        counts["lexical_records"], lexical, lexical_pages = _lexical(root, evidence=evidence)
    except Exception:
        finding("lexical_index_unreadable", "unknown")
    try:
        counts["vector_chunks"], vector, meta_ok = _vector(root, evidence=evidence)
        if not meta_ok:
            finding("vector_dimension_metadata_inconsistent", "dirty")
    except Exception:
        finding("vector_index_unreadable", "unknown")
    if (counts["lexical_records"] is not None and lexical is None) or (counts["vector_chunks"] is not None and vector is None):
        finding("index_identity_row_limit", "unknown")
    if manifest is None and (counts["lexical_records"] or counts["vector_chunks"]):
        finding("records_without_manifest", "dirty")

    if lexical is not None:
        lex_ids = Counter((identity, doc_id) for identity, doc_id, kind in lexical if kind == "chunk")
        pages = Counter(doc_id for _, doc_id, kind in lexical if kind == "page")
        if any(kind not in {"chunk", "page"} for _, _, kind in lexical):
            finding("lexical_kind_invalid", "dirty")
        if len({identity for identity, _, _ in lexical}) != len(lexical):
            finding("lexical_duplicate_identity", "dirty")
        if expected is not None:
            lex_counts = Counter(doc_id for _, doc_id in lex_ids)
            if lex_counts != Counter({doc_id: chunks for doc_id, chunks in expected.items() if chunks}):
                finding("lexical_manifest_chunk_mismatch", "dirty")
            if set(pages) != {doc_id for doc_id, chunks in expected.items() if chunks}:
                finding("lexical_manifest_page_mismatch", "dirty")
    else:
        lex_ids = None
    if vector is not None:
        vec_ids = Counter(vector)
        if len({identity for identity, _ in vector}) != len(vector):
            finding("vector_duplicate_identity", "dirty")
        if expected is not None and Counter(doc_id for _, doc_id in vector) != Counter({
            doc_id: chunks for doc_id, chunks in expected.items() if chunks
        }):
            finding("vector_manifest_chunk_mismatch", "dirty")
        if lex_ids is not None and lex_ids != vec_ids:
            finding("lexical_vector_identity_mismatch", "dirty")

    if expected is not None and lexical_pages is not None:
        physical_coverage = inspect_physical_coverage(rows, lexical_pages)

    try:
        if marker != _read(root / "cache-revision", 64) or manifest != _read(root / "manifest.jsonl", MAX_MANIFEST_BYTES):
            physical_coverage = inspect_physical_coverage([], None)
            finding("publication_changed_during_inspection", "unknown")
    except (OSError, ValueError):
        physical_coverage = inspect_physical_coverage([], None)
        finding("publication_changed_during_inspection", "unknown")
    if physical_coverage["status"] == "mismatch":
        finding("lexical_physical_membership_mismatch", "dirty")
    coverage_counts = physical_coverage["counts"]
    if coverage_counts and (coverage_counts["invalid_coverage_sources"] or coverage_counts["unknown_locator_sources"]):
        finding("lexical_physical_membership_unverified", "unknown")
    return result()
