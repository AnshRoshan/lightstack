"""Explicit local source revision pins and receipt-bound text comparison.

Pins contain only metadata from a committed source receipt. No historical
source body, temporal index, inferred timestamp or automatic archive is kept.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .comparison import _BINARY_FORMATS, MAX_COMPARE_BYTES, CompareError, compare_captured_text
from .errors import LightStackError
from .publication_guard import CorpusRecoveryRequired, _check_manifest
from .source_reconciliation import (
    ReconcileError,
    SourceByteReceipt,
    _open_root,
    _pairs,
    _platform_check,
    _prior_rows,
    _read_regular_at,
    _same,
    receipt_from_metadata,
)

_PIN_METHOD = "source-revision-pin-v1"
_READY = re.compile(r"ready:[0-9a-f]{32}\Z")
_DOC_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024


class RevisionCompareError(LightStackError):
    pass


@dataclass(frozen=True, slots=True)
class RevisionPin:
    document_id: str
    ready_revision: str
    receipt: SourceByteReceipt

    def metadata(self) -> dict:
        return {
            "method": _PIN_METHOD,
            "document_id": self.document_id,
            "ready_revision": self.ready_revision,
            "source_receipt": self.receipt.metadata(),
        }


def pin_from_metadata(value: object) -> RevisionPin | None:
    if not isinstance(value, dict) or set(value) != {"method", "document_id", "ready_revision", "source_receipt"}:
        return None
    identity, revision = value["document_id"], value["ready_revision"]
    receipt = receipt_from_metadata(value["source_receipt"])
    if (
        value["method"] != _PIN_METHOD or not isinstance(identity, str) or _DOC_ID.fullmatch(identity) is None
        or not isinstance(revision, str) or _READY.fullmatch(revision) is None or receipt is None
    ):
        return None
    return RevisionPin(identity, revision, receipt)


def pin_committed_source(manifest: bytes, document_id: str, *, ready_revision: str) -> RevisionPin:
    """Return the current committed receipt, not an inferred historical version."""
    if not isinstance(document_id, str) or _DOC_ID.fullmatch(document_id) is None:
        raise RevisionCompareError("select an exact indexed document identifier")
    try:
        if not isinstance(manifest, bytes) or len(manifest) > _MAX_MANIFEST_BYTES:
            raise ReconcileError("prior manifest exceeds byte limit")
        _check_manifest(manifest)
        rows = _prior_rows(manifest, ready_revision)
    except (ReconcileError, CorpusRecoveryRequired, ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise RevisionCompareError("committed source revision is unavailable") from exc
    matches = [row for row in rows if row["doc_id"] == document_id]
    if len(matches) != 1:
        raise RevisionCompareError("exact indexed document is unavailable")
    row = matches[0]
    source = Path(row["path"])
    receipt = receipt_from_metadata(row.get("source_receipt"))
    if (
        not source.is_absolute() or ".." in source.parts or source.as_posix() != row["path"]
        or source.anchor != "/" or receipt is None
    ):
        raise RevisionCompareError("exact local source byte receipt is unavailable")
    pin = RevisionPin(document_id, ready_revision, receipt)
    if pin_from_metadata(pin.metadata()) != pin:
        raise RevisionCompareError("invalid source revision receipt")
    return pin


def read_committed_revision_pin(index_root: Path, document_id: str, *, writers_stopped: bool) -> RevisionPin:
    """Read only the fixed local committed index marker and manifest."""
    if writers_stopped is not True:
        raise RevisionCompareError("stop all index writers before pinning a source revision")
    try:
        _platform_check()
        root = Path(index_root)
        if not root.is_absolute() or ".." in root.parts or root == root.parent or len(str(root)) > 4096:
            raise RevisionCompareError("revision pin needs an explicit canonical local index root")
        directory = _open_root(root)
        try:
            identity = os.fstat(directory)
            marker = _read_regular_at(directory, "cache-revision", 64).decode("ascii")
            raw = _read_regular_at(directory, "manifest.jsonl", _MAX_MANIFEST_BYTES)
            pin = pin_committed_source(raw, document_id, ready_revision=marker)
            check = _open_root(root)
            try:
                if (
                    not _same(identity, os.fstat(check))
                    or _read_regular_at(check, "cache-revision", 64).decode("ascii") != marker
                    or _read_regular_at(check, "manifest.jsonl", _MAX_MANIFEST_BYTES) != raw
                ):
                    raise RevisionCompareError("committed source revision changed while pinning")
            finally:
                os.close(check)
            return pin
        finally:
            os.close(directory)
    except (OSError, UnicodeError, ReconcileError) as exc:
        raise RevisionCompareError("committed source revision could not be read safely") from exc


def _reject_constant(_value):
    raise ValueError("nonfinite revision pin metadata")


def read_revision_pin_file(file: str | Path) -> RevisionPin:
    """Read an explicitly supplied bounded local metadata pin; never its source."""
    path = Path(file)
    if ".." in path.parts or not path.name:
        raise RevisionCompareError("select an explicit local revision pin metadata file")
    absolute = Path(os.path.abspath(path))
    if absolute.anchor != "/" or len(str(absolute)) > 4096:
        raise RevisionCompareError("select a bounded local revision pin path")
    try:
        _platform_check()
        parent = _open_root(absolute.parent)
        try:
            before = os.fstat(parent)
            raw = _read_regular_at(parent, absolute.name, 4096)
            check = _open_root(absolute.parent)
            try:
                after = os.fstat(check)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise RevisionCompareError("revision pin metadata path changed while reading")
            finally:
                os.close(check)
        finally:
            os.close(parent)
        value = json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except (OSError, ReconcileError, ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise RevisionCompareError("revision pin metadata file is unavailable or invalid") from exc
    pin = pin_from_metadata(value)
    if pin is None:
        raise RevisionCompareError("revision pin metadata is invalid")
    return pin


def _read_explicit(file: str | Path, pin: RevisionPin) -> tuple[Path, bytes]:
    path = Path(file)
    if ".." in path.parts or not path.name:
        raise RevisionCompareError("select an explicit local revision file without parent traversal")
    absolute = Path(os.path.abspath(path))
    if absolute.anchor != "/" or len(str(absolute)) > 4096:
        raise RevisionCompareError("select a bounded local revision file")
    if path.suffix.lower() in _BINARY_FORMATS:
        raise RevisionCompareError("pinned comparison supports plain UTF-8 text, not binary/document containers")
    if pin.receipt.size > MAX_COMPARE_BYTES:
        raise RevisionCompareError("pinned revision exceeds local text comparison limit")
    try:
        parent = _open_root(absolute.parent)
        try:
            before = os.fstat(parent)
            data = _read_regular_at(parent, absolute.name, MAX_COMPARE_BYTES)
            check = _open_root(absolute.parent)
            try:
                after = os.fstat(check)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise RevisionCompareError("selected revision source path changed")
            finally:
                os.close(check)
        finally:
            os.close(parent)
    except (OSError, ReconcileError) as exc:
        raise RevisionCompareError("selected revision artifact is unavailable or unsafe") from exc
    if SourceByteReceipt(len(data), hashlib.sha256(data).hexdigest()) != pin.receipt:
        raise RevisionCompareError("selected file bytes do not match the explicit revision pin")
    return path, data


def compare_pinned_revisions(
    old_file: str | Path, new_file: str | Path, old_pin: RevisionPin, new_pin: RevisionPin,
) -> dict:
    """Compare two owner-selected local UTF-8 artifacts that match their pins.

    The pins are metadata receipts, not signed history or timestamps. Missing
    historical files are unavailable; only explicitly supplied exact bytes
    participate. No source is retained or indexed by this operation.
    """
    try:
        _platform_check()
    except ReconcileError as exc:
        raise RevisionCompareError(str(exc)) from None
    if (
        not isinstance(old_pin, RevisionPin) or pin_from_metadata(old_pin.metadata()) != old_pin
        or not isinstance(new_pin, RevisionPin) or pin_from_metadata(new_pin.metadata()) != new_pin
        or old_pin.document_id != new_pin.document_id
        or (old_pin.ready_revision == new_pin.ready_revision and old_pin.receipt != new_pin.receipt)
    ):
        raise RevisionCompareError("select valid explicit pins of the same indexed source")
    old_path, old_bytes = _read_explicit(old_file, old_pin)
    new_path, new_bytes = _read_explicit(new_file, new_pin)
    try:
        result = compare_captured_text(old_path, old_bytes, new_path, new_bytes)
    except CompareError as exc:
        raise RevisionCompareError(str(exc)) from None
    return {
        **result,
        "old_revision": old_pin.metadata(), "new_revision": new_pin.metadata(),
        "scope": "explicit-pinned-local-text-artifacts",
        "historical_retention": False,
    }
