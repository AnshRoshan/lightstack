"""Exercise the opt-in benchmark CLI and its scratch-only destination contract."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "bench_native_churn.py"


def _run(root: Path, cycles: int):
    return subprocess.run(  # noqa: S603 -- fixed local interpreter and benchmark script
        [sys.executable, str(_SCRIPT), "--root", str(root), "--cycles", str(cycles)],
        capture_output=True,
        text=True,
        check=False,
        timeout=40,
        env={**os.environ, "PYTHONPATH": str(_REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
    )


def test_fresh_native_churn_cli(tmp_path):
    target = tmp_path / "disposable"
    result = _run(target, 3)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["schema"] == "lightstack-native-churn/v1"
    assert report["cycles"] == 3 and report["verified_snapshots"] == 4
    for stage in ("initial", "final", "peak_observed"):
        assert report[stage]["lance"]["live_rows"] == 3
        assert report[stage]["tantivy"]["live_docs"] == 6
        assert report[stage]["lance"]["current_fragments"] >= 1
        assert report[stage]["tantivy"]["searchable_segments"] >= 1
        for native in ("lance", "tantivy"):
            assert report[stage][native]["regular_files"] >= 1
            assert report[stage][native]["apparent_file_bytes"] > 0
    assert (target / "vector" / "chunks.lance").is_dir()
    assert (target / "lexical" / "meta.json").is_file()
    assert str(tmp_path) not in result.stdout


@pytest.mark.parametrize("cycles", [0, 51])
def test_out_of_range_refuses_before_creating_destination(tmp_path, cycles):
    target = tmp_path / "uncreated"
    assert _run(target, cycles).returncode == 2
    assert not target.exists()


def test_existing_index_refused_without_mutating(tmp_path):
    target = tmp_path / "not-disposable"
    target.mkdir()
    marker = target / "operator-owned"
    marker.write_bytes(b"unchanged")
    assert _run(target, 1).returncode == 2
    assert list(target.iterdir()) == [marker]
    assert marker.read_bytes() == b"unchanged"


def test_symlink_parent_refused(tmp_path):
    actual = tmp_path / "actual"
    linked = tmp_path / "linked"
    actual.mkdir()
    try:
        linked.symlink_to(actual, target_is_directory=True)
    except OSError:
        pytest.skip("creating a directory symlink is unavailable")
    assert _run(linked / "uncreated", 1).returncode == 2
    assert not list(actual.iterdir())
