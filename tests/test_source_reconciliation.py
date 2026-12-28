"""Bounded local source dry-run: exact bytes, no inferred rename or mutation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from lightstack.source_reconciliation import (
    ReconcileError,
    ScanLimits,
    SourceByteReceipt,
    compare_source_receipts,
    receipt_from_metadata,
    reconcile_sources,
    scan_source_bytes,
)

READY = "ready:" + "a" * 32


def receipt(body):
    return SourceByteReceipt(len(body), hashlib.sha256(body).hexdigest())


def manifest(rows):
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode("utf-8")


def prior(path, key, body=None):
    row = {"path": str(path), "doc_id": key, "chunks": 1, "hash": "legacy-content-hash"}
    if body is not None:
        row["source_receipt"] = receipt(body).metadata()
    return row


def test_statuses_and_duplicate_groups_without_rename_claim(tmp_path):
    rows = [
        prior(tmp_path / "unchanged.txt", "u", b"same"),
        prior(tmp_path / "changed.txt", "c", b"old"),
        prior(tmp_path / "missing.txt", "m", b"copy me"),
        prior(tmp_path / "legacy.txt", "l"),
        prior(tmp_path.parent / "outside.txt", "o", b"outside"),
    ]
    current = {
        "unchanged.txt": receipt(b"same"),
        "changed.txt": receipt(b"new contents"),
        "new.txt": receipt(b"copy me"),
        "new-copy.txt": receipt(b"copy me"),
        "legacy.txt": receipt(b"unproved"),
    }
    result = compare_source_receipts(tmp_path, manifest(rows), current, ready_marker=READY)
    assert {change.relative_path: change.status for change in result.changes} == {
        "unchanged.txt": "unchanged", "changed.txt": "changed", "missing.txt": "missing",
        "new.txt": "new", "new-copy.txt": "new", "legacy.txt": "unknown",
    }
    [group] = result.byte_identity_groups
    assert group.previous_paths == ("missing.txt",)
    assert group.current_paths == ("new-copy.txt", "new.txt")
    assert result.report()["operation"] == "dry-run-only"
    assert "outside" not in str(result.report()["changes"])


def test_legacy_extracted_hash_never_claimed_as_source_bytes(tmp_path):
    body = b"same extracted text"
    row = prior(tmp_path / "a.txt", "a")
    row["hash"] = hashlib.sha256(body).hexdigest()  # even shape match not enough
    report = compare_source_receipts(tmp_path, manifest([row]), {"a.txt": receipt(body)}, ready_marker=READY)
    assert report.changes[0].status == "unknown"
    assert report.changes[0].previous is None


def test_unscoped_relative_historical_identity_downgrades_new_claim(tmp_path):
    rows = [prior("a.txt", "a", b"known")]
    report = compare_source_receipts(tmp_path, manifest(rows), {"a.txt": receipt(b"known")}, ready_marker=READY)
    assert report.unscoped_prior_rows == 1
    assert report.changes[0].status == "unknown"
    assert report.changes[0].reason == "unscoped-prior-identities"


@pytest.mark.parametrize("value", [
    None, {"method": "other", "bytes": 1, "sha256": "a" * 64},
    {"method": "source-bytes-v1", "bytes": True, "sha256": "a" * 64},
    {"method": "source-bytes-v1", "bytes": 1, "sha256": "Z" * 64},
    {"method": "source-bytes-v1", "bytes": 1, "sha256": "a" * 64, "extra": "bad"},
])
def test_receipt_validation_fail_closed(value):
    assert receipt_from_metadata(value) is None


@pytest.mark.parametrize("ready", ["dirty:" + "a" * 32, "legacy", "ready:invalid"])
def test_noncommitted_snapshot_declined_before_source_read(tmp_path, ready):
    with pytest.raises(ReconcileError, match="committed publication"):
        reconcile_sources(tmp_path / "does-not-exist", b"", ready_marker=ready)


def test_duplicate_keys_and_pending_manifest_refused(tmp_path):
    bad = b'{"path":"a","path":"b","doc_id":"x","chunks":1}'
    with pytest.raises(ReconcileError):
        compare_source_receipts(tmp_path, bad, {}, ready_marker=READY)
    row = prior(tmp_path / "pending.txt", "p")
    row["pending"] = True
    with pytest.raises(ReconcileError, match="uncommitted"):
        compare_source_receipts(tmp_path, manifest([row]), {}, ready_marker=READY)


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative POSIX scanner")
def test_actual_file_bytes_and_nested_paths_no_mutation(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "a.md").write_bytes(b"a\r\n")
    (tmp_path / "nested" / "b.md").write_bytes(b"a\n")
    (tmp_path / "empty").write_bytes(b"")
    contents = scan_source_bytes(tmp_path)
    assert contents == {"a.md": receipt(b"a\r\n"), "empty": receipt(b""), "nested/b.md": receipt(b"a\n")}
    paths_before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    result = reconcile_sources(tmp_path, b"", ready_marker=READY)
    assert all(row.status == "new" for row in result.changes)
    assert result.scanned_bytes == 5
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == paths_before
    assert (tmp_path / "a.md").read_bytes() == b"a\r\n"


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative POSIX scanner")
def test_symlink_in_tree_or_root_ancestor_refuses_entire_scan(tmp_path):
    root = tmp_path / "selected"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "unselected.txt").write_bytes(b"must not read")
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ReconcileError, match="symbolic link"):
        scan_source_bytes(root)
    with pytest.raises(ReconcileError):
        scan_source_bytes(root / "link")


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative POSIX scanner")
def test_nonregular_fifo_not_opened(tmp_path):
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(ReconcileError, match="non-regular"):
        scan_source_bytes(tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative POSIX scanner")
@pytest.mark.parametrize("limits", [
    ScanLimits(max_files=1), ScanLimits(max_entries=1),
    ScanLimits(max_file_bytes=1), ScanLimits(max_total_bytes=2),
])
def test_actual_limits_fail_without_partial_report(tmp_path, limits):
    (tmp_path / "a").write_bytes(b"aa")
    (tmp_path / "b").write_bytes(b"bb")
    with pytest.raises(ReconcileError, match=r"bound|limit"):
        scan_source_bytes(tmp_path, limits)


@pytest.mark.parametrize("values", [
    {"max_files": 0}, {"max_depth": 99}, {"max_total_bytes": -1},
])
def test_invalid_scan_limit(values):
    with pytest.raises(ReconcileError):
        ScanLimits(**values)


def test_root_not_filesystem_or_parent_escape():
    with pytest.raises(ReconcileError):
        scan_source_bytes(Path("/"))
    with pytest.raises(ReconcileError):
        scan_source_bytes(Path("/selected/a/../b"))


def test_pure_receipt_comparison_rejects_unsafe_relative_identity(tmp_path):
    with pytest.raises(ReconcileError, match="invalid current source"):
        compare_source_receipts(tmp_path, b"", {"../outside": receipt(b"wrong")}, ready_marker=READY)


def test_cli_stable_committed_reconciliation_without_index_or_source_mutation(tmp_path):
    import hashlib
    import json

    from typer.testing import CliRunner

    from lightstack.cli import app
    from lightstack.source_reconciliation import reconcile_index

    folder, index = tmp_path / "source", tmp_path / "idx"
    folder.mkdir()
    index.mkdir()
    (folder / "same.md").write_bytes(b"unchanged")
    (folder / "changed.md").write_bytes(b"edited")
    (folder / "new.md").write_bytes(b"unchanged")
    (folder / "legacy.md").write_bytes(b"old extraction")
    marker = "ready:" + "a" * 32
    (index / "cache-revision").write_text(marker)

    def row(name, identity, data=None):
        result = {"path": str(folder / name), "doc_id": identity, "chunks": 1}
        if data is not None:
            result["source_receipt"] = {
                "method": "source-bytes-v1", "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        return result

    prior = [
        row("same.md", "same", b"unchanged"),
        row("changed.md", "changed", b"original"),
        row("missing.md", "missing", b"missing"),
        row("legacy.md", "legacy"),
        {"path": "upload:" + "b" * 64 + "/file.md", "doc_id": "upload", "chunks": 1},
    ]
    (index / "manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in prior))
    before = {str(p): p.read_bytes() for root in (index, folder) for p in root.iterdir()}
    report = reconcile_index(index, folder, writers_stopped=True).report()
    assert report["counts"] == {"changed": 1, "unknown": 1, "missing": 1, "new": 1, "unchanged": 1}
    assert report["unscoped_prior_rows"] == 0
    assert len(report["byte_identity_groups"]) == 1
    result = CliRunner().invoke(app, ["source-reconcile", str(folder), "--root", str(index), "--writers-stopped"])
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["counts"] == report["counts"]
    assert before == {str(p): p.read_bytes() for root in (index, folder) for p in root.iterdir()}


def test_reconcile_rejects_source_index_overlap_and_unconfirmed_writers(tmp_path):
    from lightstack.source_reconciliation import reconcile_index

    folder = tmp_path / "source"
    index = folder / ".lightstack"
    index.mkdir(parents=True)
    with pytest.raises(ReconcileError, match="overlap"):
        reconcile_index(index, folder, writers_stopped=True)
    with pytest.raises(ReconcileError, match="writers"):
        reconcile_index(index, folder, writers_stopped=False)


def test_reconcile_rejects_changed_manifest_after_scan(tmp_path, monkeypatch):
    from lightstack import source_reconciliation as mod

    folder, index = tmp_path / "source", tmp_path / "idx"
    folder.mkdir()
    index.mkdir()
    (folder / "a.txt").write_text("source")
    (index / "cache-revision").write_text("ready:" + "a" * 32)
    (index / "manifest.jsonl").write_text("")
    scan = mod.reconcile_sources

    def changing(*args, **kwargs):
        result = scan(*args, **kwargs)
        (index / "manifest.jsonl").write_text(" ")
        return result

    monkeypatch.setattr(mod, "reconcile_sources", changing)
    with pytest.raises(ReconcileError, match="publication changed"):
        mod.reconcile_index(index, folder, writers_stopped=True)
