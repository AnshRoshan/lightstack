"""Local explicit revision-pin and receipt-bound compare CLI, no provider setup."""

from __future__ import annotations

import hashlib
import json
import os

import pytest
from typer.testing import CliRunner

from lightstack import cli

pytestmark = pytest.mark.skipif(os.name != "posix", reason="safe local descriptor-relative revision operations")


def _publish(index, source, body, revision):
    (index / "cache-revision").write_text(revision, encoding="ascii")
    (index / "manifest.jsonl").write_text(json.dumps({
        "path": str(source), "doc_id": "d123", "chunks": 1,
        "source_receipt": {"method": "source-bytes-v1", "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()},
    }), encoding="utf-8")


def test_revision_pin_and_pinned_compare_cli_privately_explicit_without_model(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("revision commands must not initialize service")

    monkeypatch.setattr(cli, "_service", forbidden)
    runner = CliRunner()
    index = tmp_path / "index"
    index.mkdir()
    old_body, new_body = b"Policy: 30 days\n", b"Policy: 60 days\n"
    old, new = tmp_path / "previous.txt", tmp_path / "current.txt"
    old.write_bytes(old_body)
    new.write_bytes(new_body)
    _publish(index, new, old_body, "ready:" + "a" * 32)
    blocked = runner.invoke(cli.app, ["revision-pin", "d123", "--root", str(index)])
    assert blocked.exit_code != 0
    first = runner.invoke(cli.app, ["revision-pin", "d123", "--root", str(index), "--writers-stopped"])
    assert first.exit_code == 0, first.output
    first_metadata = json.loads(first.output)
    assert str(new) not in first.output and "Policy" not in first.output
    first_pin = tmp_path / "old-pin.json"
    first_pin.write_text(json.dumps(first_metadata), encoding="utf-8")
    _publish(index, new, new_body, "ready:" + "b" * 32)
    second = runner.invoke(cli.app, ["revision-pin", "d123", "--root", str(index), "--writers-stopped"])
    assert second.exit_code == 0, second.output
    second_pin = tmp_path / "new-pin.json"
    second_pin.write_text(second.output, encoding="utf-8")
    result = runner.invoke(cli.app, [
        "--config", str(tmp_path / "unused.yaml"), "compare-pinned", str(old), str(new),
        "--old-pin", str(first_pin), "--new-pin", str(second_pin),
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["scope"] == "explicit-pinned-local-text-artifacts"
    assert report["historical_retention"] is False
    assert report["hunks"][0]["old_lines"] == ["Policy: 30 days"]
    assert report["hunks"][0]["new_lines"] == ["Policy: 60 days"]
    old.write_bytes(b"mismatch")
    invalid = runner.invoke(cli.app, [
        "compare-pinned", str(old), str(new), "--old-pin", str(first_pin), "--new-pin", str(second_pin),
    ])
    assert invalid.exit_code != 0 and "do not match" in invalid.output


def test_pin_metadata_duplicate_or_symlink_file_declined(tmp_path):
    from lightstack.revision_compare import RevisionCompareError, read_revision_pin_file

    pin = tmp_path / "pin.json"
    pin.write_text('{"method":"source-revision-pin-v1","method":"duplicate"}', encoding="utf-8")
    with pytest.raises(RevisionCompareError, match="invalid"):
        read_revision_pin_file(pin)
    link = tmp_path / "link.json"
    link.symlink_to(pin)
    with pytest.raises(RevisionCompareError):
        read_revision_pin_file(link)
