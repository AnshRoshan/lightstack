"""Operator-declared effective dates for explicitly retained indexed versions.

No timestamps inferred from files, no historical source storage, no old-body
recovery. A selection is an exact one-document filter under a ready revision;
declared dates describe the owner's selection rule, not source-entailment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from pathlib import Path

from .errors import LightStackError
from .metadata_filters import MetadataFilter
from .publication_guard import CorpusRecoveryRequired, _check_manifest
from .source_reconciliation import (
    ReconcileError,
    SourceByteReceipt,
    _prior_rows,
    receipt_from_metadata,
)

_METHOD = "source-version-family-v1"
_FAMILY_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z")
_DOC_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_READY = re.compile(r"ready:[0-9a-f]{32}\Z")
_MAX_VERSIONS = 64
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024


class AsOfUnavailable(LightStackError):
    pass


def _date(value: object) -> date | None:
    if not isinstance(value, str) or _ISO_DATE.fullmatch(value) is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class DeclaredVersion:
    document_id: str
    receipt: SourceByteReceipt
    effective_from: date
    effective_to: date | None

    def metadata(self) -> dict:
        return {
            "document_id": self.document_id,
            "source_receipt": self.receipt.metadata(),
            "effective_from": self.effective_from.isoformat(),
            "effective_to": self.effective_to.isoformat() if self.effective_to is not None else None,
        }


@dataclass(frozen=True, slots=True)
class VersionFamily:
    family_id: str
    versions: tuple[DeclaredVersion, ...]

    def metadata(self) -> dict:
        return {
            "method": _METHOD, "family_id": self.family_id,
            "versions": [version.metadata() for version in self.versions],
        }


@dataclass(frozen=True, slots=True)
class AsOfSelection:
    family_id: str
    requested_date: date
    version: DeclaredVersion
    ready_revision: str

    def metadata_filter(self) -> MetadataFilter:
        # Never broaden the scope or route to an agent choosing another version.
        return MetadataFilter(doc_ids=[self.version.document_id])

    def metadata(self) -> dict:
        return {
            "family_id": self.family_id,
            "as_of": self.requested_date.isoformat(),
            "selected_version": self.version.metadata(),
            "ready_revision": self.ready_revision,
            "selection_basis": "operator-declared-half-open-effective-date",
            "historical_retention": False,
        }


def version_family_from_metadata(value: object) -> VersionFamily:
    if (
        not isinstance(value, dict) or set(value) != {"method", "family_id", "versions"}
        or value["method"] != _METHOD
        or not isinstance(value["family_id"], str) or _FAMILY_ID.fullmatch(value["family_id"]) is None
        or not isinstance(value["versions"], list) or not 1 <= len(value["versions"]) <= _MAX_VERSIONS
    ):
        raise AsOfUnavailable("invalid bounded operator-declared version family")
    versions = []
    ids = set()
    for raw in value["versions"]:
        if not isinstance(raw, dict) or set(raw) != {"document_id", "source_receipt", "effective_from", "effective_to"}:
            raise AsOfUnavailable("each declared version needs exact identity, byte receipt and date interval")
        identity = raw["document_id"]
        receipt = receipt_from_metadata(raw["source_receipt"])
        start = _date(raw["effective_from"])
        end = _date(raw["effective_to"]) if raw["effective_to"] is not None else None
        if (
            not isinstance(identity, str) or _DOC_ID.fullmatch(identity) is None or identity in ids
            or receipt is None or receipt.size == 0
            or start is None or (raw["effective_to"] is not None and end is None)
            or (end is not None and start >= end)
        ):
            raise AsOfUnavailable("invalid or duplicate declared version identity/date interval")
        ids.add(identity)
        versions.append(DeclaredVersion(identity, receipt, start, end))
    versions.sort(key=lambda version: version.effective_from)
    for left, right in pairwise(versions):
        if left.effective_to is None or right.effective_from < left.effective_to:
            raise AsOfUnavailable("declared effective-date intervals overlap")
    return VersionFamily(value["family_id"], tuple(versions))


def resolve_family_as_of(
    family: VersionFamily, requested_date: str, manifest: bytes, *,
    revision_before: str | None, revision_after: str | None,
) -> AsOfSelection:
    """Select one explicit, current receipt-bound version for direct retrieval.

    Caller obtains a stable committed manifest and ready revision, performs
    only exact direct metadata-filtered retrieval, and rechecks the same
    publication before delivering results. This helper opens no files.
    """
    day = _date(requested_date)
    if day is None:
        raise AsOfUnavailable("select an explicit ISO calendar date (YYYY-MM-DD)")
    if not isinstance(family, VersionFamily):
        raise AsOfUnavailable("invalid operator-declared version family")
    try:
        if version_family_from_metadata(family.metadata()) != family:
            raise AsOfUnavailable("invalid operator-declared version family")
    except (TypeError, ValueError, AttributeError) as exc:
        raise AsOfUnavailable("invalid operator-declared version family") from exc
    if (
        not isinstance(revision_before, str) or _READY.fullmatch(revision_before) is None
        or revision_after != revision_before
        or not isinstance(manifest, bytes) or len(manifest) > _MAX_MANIFEST_BYTES
    ):
        raise AsOfUnavailable("committed version-family index snapshot is unavailable")
    try:
        _check_manifest(manifest)
        rows = _prior_rows(manifest, revision_before)
    except (ReconcileError, CorpusRecoveryRequired, ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise AsOfUnavailable("committed version-family index snapshot is unavailable") from exc
    by_id = {row["doc_id"]: row for row in rows}
    # A declaration is one exact complete family. Never silently shrink it
    # after a replacement, deletion, missing byte receipt or stale identity.
    for version in family.versions:
        row = by_id.get(version.document_id)
        if row is None:
            raise AsOfUnavailable("a declared version is no longer indexed")
        path = Path(row["path"])
        if (
            not path.is_absolute() or path.anchor != "/" or ".." in path.parts
            or path.as_posix() != row["path"] or row["chunks"] <= 0
            or receipt_from_metadata(row.get("source_receipt")) != version.receipt
        ):
            raise AsOfUnavailable("a declared version no longer matches its exact committed byte receipt")
    candidates = [
        version for version in family.versions
        if version.effective_from <= day and (version.effective_to is None or day < version.effective_to)
    ]
    if len(candidates) != 1:
        raise AsOfUnavailable("no declared indexed version covers the selected date")
    return AsOfSelection(family.family_id, day, candidates[0], revision_before)
