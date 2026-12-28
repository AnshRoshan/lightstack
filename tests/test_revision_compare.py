"""Metadata-only source pins and exact explicitly supplied revision comparison."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from lightstack.revision_compare import (
    RevisionCompareError,
    RevisionPin,
    compare_pinned_revisions,
    pin_committed_source,
    pin_from_metadata,
    read_committed_revision_pin,
)
from lightstack.source_reconciliation import SourceByteReceipt

READY_OLD = "ready:" + "a" * 32
READY_NEW = "ready:" + "b" * 32


def pin(body, revision=READY_OLD, identity="d123"):
    return RevisionPin(identity, revision, SourceByteReceipt(len(body), hashlib.sha256(body).hexdigest()))


def manifest(source, revision_pin, *, receipt=True):
    row = {"path": str(source), "doc_id": revision_pin.document_id, "chunks": 1, "hash": "legacy-extracted"}
    if receipt:
        row["source_receipt"] = revision_pin.receipt.metadata()
    return json.dumps(row).encode("utf-8")


def test_pin_metadata_only_and_legacy_receipt_unknown(tmp_path):
    expected = pin(b"old")
    raw = manifest(tmp_path / "private.txt", expected)
    actual = pin_committed_source(raw, expected.document_id, ready_revision=READY_OLD)
    assert actual == expected
    serialized = json.dumps(actual.metadata())
    assert "private.txt" not in serialized and "old" not in serialized
    assert pin_from_metadata(actual.metadata()) == expected
    with pytest.raises(RevisionCompareError, match="byte receipt is unavailable"):
        pin_committed_source(manifest(tmp_path / "private.txt", expected, receipt=False), expected.document_id, ready_revision=READY_OLD)


@pytest.mark.parametrize("revision", ["legacy", "dirty:" + "a" * 32, "invalid"])
def test_uncommitted_source_cannot_be_pinned(tmp_path, revision):
    expected = pin(b"text")
    with pytest.raises(RevisionCompareError, match="committed"):
        pin_committed_source(manifest(tmp_path / "a.txt", expected), expected.document_id, ready_revision=revision)


@pytest.mark.skipif(os.name != "posix", reason="safe descriptor-relative local comparison")
def test_real_pinned_change_and_format_only_diffs_are_exact_without_retention(tmp_path):
    first = tmp_path / "previous.txt"
    second = tmp_path / "current.txt"
    old, new = b"Policy: 30 days\r\n", b"Policy: 60 days\n"
    first.write_bytes(old)
    second.write_bytes(new)
    paths_before = tuple(sorted(p.name for p in tmp_path.iterdir()))
    result = compare_pinned_revisions(first, second, pin(old), pin(new, READY_NEW))
    assert result["scope"] == "explicit-pinned-local-text-artifacts"
    assert result["historical_retention"] is False
    assert result["hunks"][0]["old_lines"] == ["Policy: 30 days"]
    assert result["hunks"][0]["new_lines"] == ["Policy: 60 days"]
    assert tuple(sorted(p.name for p in tmp_path.iterdir())) == paths_before
    second.write_bytes(b"Policy: 30 days\n")
    report = compare_pinned_revisions(first, second, pin(old), pin(second.read_bytes(), READY_NEW))
    assert report["formatting_only"] and not report["identical"]


@pytest.mark.skipif(os.name != "posix", reason="safe descriptor-relative local comparison")
def test_missing_or_changed_historical_artifact_cannot_be_inferred(tmp_path):
    first, second = tmp_path / "missing.txt", tmp_path / "new.txt"
    second.write_bytes(b"new")
    with pytest.raises(RevisionCompareError, match="unavailable"):
        compare_pinned_revisions(first, second, pin(b"old"), pin(b"new", READY_NEW))
    first.write_bytes(b"forged")
    with pytest.raises(RevisionCompareError, match="do not match"):
        compare_pinned_revisions(first, second, pin(b"old"), pin(b"new", READY_NEW))


@pytest.mark.skipif(os.name != "posix", reason="safe descriptor-relative local comparison")
def test_distinct_source_identity_and_symlink_ancestor_rejected(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    first, second = real / "old.txt", real / "new.txt"
    first.write_bytes(b"old")
    second.write_bytes(b"new")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(RevisionCompareError, match="same indexed source"):
        compare_pinned_revisions(first, second, pin(b"old"), pin(b"new", READY_NEW, "different"))
    with pytest.raises(RevisionCompareError, match="unsafe"):
        compare_pinned_revisions(link / "old.txt", second, pin(b"old"), pin(b"new", READY_NEW))


@pytest.mark.skipif(os.name != "posix", reason="safe descriptor-relative local pin")
def test_read_current_pin_only_from_stable_manifest_no_source_open(tmp_path):
    index = tmp_path / "index"
    index.mkdir()
    expected = pin(b"old")
    (index / "cache-revision").write_text(READY_OLD, encoding="ascii")
    (index / "manifest.jsonl").write_bytes(manifest(tmp_path / "never-existed.txt", expected))
    assert read_committed_revision_pin(index, expected.document_id, writers_stopped=True) == expected
    with pytest.raises(RevisionCompareError, match="stop all"):
        read_committed_revision_pin(index, expected.document_id, writers_stopped=False)
