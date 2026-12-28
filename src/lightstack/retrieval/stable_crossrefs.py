"""Read-only, bounded ready-revision integration for certified author links."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path

from ..source_reconciliation import (
    ReconcileError,
    _open_root,
    _platform_check,
    _prior_rows,
    _read_regular_at,
)
from ..types import RetrievedItem
from .certified_markdown import _byte_exact, _certificates, bind_certified_markdown
from .cross_references import (
    MAX_RANKED_ANCHORS,
    CrossReference,
    _target,
    expand_cross_references,
    observe_author_references,
)

AUTHOR_LINK_PROFILE = "certified-markdown-author-links-v1"
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_TARGETS = 16
_LOOKUP_BATCH = 4


def read_committed_reference_manifest(root: Path, revision: str) -> list[dict]:
    """Read only the bounded index manifest and ready marker, never sources."""
    _platform_check()
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ReconcileError("cross-reference manifest requires a canonical local index root")
    directory = _open_root(root)
    try:
        marker = _read_regular_at(directory, "cache-revision", 64).decode("ascii")
        if marker != revision:
            raise ReconcileError("cross-reference publication changed")
        raw = _read_regular_at(directory, "manifest.jsonl", _MAX_MANIFEST_BYTES)
        rows = _prior_rows(raw, marker)
        if _read_regular_at(directory, "cache-revision", 64).decode("ascii") != marker:
            raise ReconcileError("cross-reference publication changed")
        return rows
    finally:
        os.close(directory)


def expand_stable_author_links(
    ranked: Sequence[RetrievedItem],
    lookup_rows: Callable[[list[str]], list[dict]],
    read_manifest: Callable[[str], list[dict]],
    read_revision: Callable[[], str | None],
    *,
    expected_revision: str | None,
    already_delivered: Sequence[RetrievedItem] = (),
    on_degraded: Callable[[], None] | None = None,
) -> list[CrossReference]:
    """Read only exact ranked/linked candidate IDs, preserving duplicate detection."""
    if not ranked or expected_revision is None:
        return []

    def fail() -> list[CrossReference]:
        if on_degraded is not None:
            on_degraded()
        return []

    try:
        if read_revision() != expected_revision:
            return fail()
        manifest = read_manifest(expected_revision)
        certificates = _certificates(manifest)
        if certificates is None:
            return fail()
        if not certificates:
            return []
        by_source = {row["path"]: cid for cid, (row, _) in certificates.items()}
        ranked_ids = {item.chunk_id for item in ranked}
        delivered = ranked_ids | {item.chunk_id for item in already_delivered}
        sources = []
        targets = []
        for anchor in ranked[:MAX_RANKED_ANCHORS]:
            if anchor.chunk_id not in certificates:
                continue
            prior, receipt = certificates[anchor.chunk_id]
            if (
                anchor.doc_id != prior["doc_id"] or anchor.source != prior["path"]
                or anchor.title != prior["title"] or anchor.locator is not None
                or not _byte_exact(anchor.text, receipt)
            ):
                return fail()
            observed = observe_author_references(anchor.text, "markdown")
            direct = []
            for href in observed.links:
                destination = _target(anchor.source, href)
                target = by_source.get(destination[0]) if destination is not None else None
                if target is None or target in delivered:
                    continue
                if target not in targets:
                    if len(targets) >= _MAX_TARGETS:
                        continue
                    targets.append(target)
                direct.append(target)
            if direct:
                sources.append(anchor.chunk_id)
        if not targets:
            return []
        needed = list(dict.fromkeys([*sources, *targets]))
        rows = []
        for offset in range(0, len(needed), _LOOKUP_BATCH):
            batch = needed[offset:offset + _LOOKUP_BATCH]
            if read_revision() != expected_revision:
                return fail()
            values = lookup_rows(batch)
            if (
                not isinstance(values, (list, tuple)) or len(values) != len(batch)
                or any(not isinstance(row, dict) for row in values)
                or {row.get("id") for row in values} != set(batch)
            ):
                return fail()
            rows.extend(values)
        after = read_revision()
        # Full manifest identities were validated before selecting this subset.
        # Every selected certificate proves an entire document, so unrelated
        # omitted documents cannot hide a duplicate anchor within that target.
        subset = [certificates[cid][0] for cid in needed]
        regions = bind_certified_markdown(subset, rows, revision_before=expected_revision, revision_after=after)
        if not regions:
            return fail()
        result = expand_cross_references(ranked, regions, complete_snapshot=True)
        if read_revision() != expected_revision:
            return fail()
        return [entry for entry in result if entry.item.chunk_id not in delivered]
    except Exception:
        return fail()
