"""Exact comparison does not infer version differences with a model."""

import hashlib

import pytest

from lightstack.comparison import (
    MAX_COMPARE_BYTES,
    MAX_COMPARE_HUNKS,
    MAX_COMPARE_LINES,
    CompareError,
    compare_files,
)


def _files(tmp_path, old: bytes, new: bytes):
    a, b = tmp_path / "old.txt", tmp_path / "new.txt"
    a.write_bytes(old)
    b.write_bytes(new)
    return a, b


def test_exact_snapshots_and_changed_line_coordinates(tmp_path):
    old = b"Alpha\nOld amount: 10\nTail\n"
    new = b"Alpha\nNew amount: 12\nTail\n"
    a, b = _files(tmp_path, old, new)
    result = compare_files(a, b)
    assert result["old"]["sha256"] == hashlib.sha256(old).hexdigest()
    assert result["new"]["sha256"] == hashlib.sha256(new).hexdigest()
    assert result["counts"] == {"added": 1, "removed": 1, "hunks": 1}
    assert result["hunks"] == [{
        "operation": "replace", "old_start": 2, "old_end": 2, "old_after": None,
        "new_start": 2, "new_end": 2, "new_after": None,
        "old_lines": ["Old amount: 10"], "new_lines": ["New amount: 12"], "content_omitted": False,
    }]
    assert not result["identical"] and result["textual_changes"] and not result["truncated"]
    assert a.read_bytes() == old and b.read_bytes() == new


def test_identical_and_bytes_only_differences(tmp_path):
    a, b = _files(tmp_path, b"hello\r\nworld", b"hello\r\nworld")
    same = compare_files(a, b)
    assert same["identical"] and not same["textual_changes"] and same["hunks"] == []
    b.write_bytes(b"\xef\xbb\xbfhello\nworld\n")
    changed = compare_files(a, b)
    assert not changed["identical"] and changed["formatting_only"]
    assert changed["old"]["line_endings"]["crlf"] == 1
    assert changed["new"]["line_endings"]["lf"] == 2
    assert changed["new"]["utf8_bom"] and changed["new"]["final_newline"]


def test_insert_and_delete_at_empty_range_have_explicit_anchor(tmp_path):
    a, b = _files(tmp_path, b"", b"first\nsecond\n")
    added = compare_files(a, b)["hunks"][0]
    assert added["old_start"] is None and added["old_end"] is None and added["old_after"] == 0
    assert added["new_start"] == 1 and added["new_end"] == 2
    deleted = compare_files(b, a)["hunks"][0]
    assert deleted["new_start"] is None and deleted["new_end"] is None and deleted["new_after"] == 0
    assert deleted["old_start"] == 1 and deleted["old_end"] == 2


@pytest.mark.parametrize(
    ("invalid", "message"), [
        (b"x" * (MAX_COMPARE_BYTES + 1), "exceeds"),
        (b"x\n" * (MAX_COMPARE_LINES + 1), "lines"),
        (b"\xff", "UTF-8"),
        (b"\x00binary", "control"),
    ],
)
def test_refuses_unsupported_or_oversized_text(tmp_path, invalid, message):
    a, b = _files(tmp_path, b"old", invalid)
    with pytest.raises(CompareError, match=message):
        compare_files(a, b)


def test_refuses_binary_container_and_non_regular_file(tmp_path):
    a, b = _files(tmp_path, b"a", b"b")
    pdf = tmp_path / "example.pdf"
    pdf.write_bytes(b"container")
    with pytest.raises(CompareError, match="containers"):
        compare_files(a, pdf)
    with pytest.raises(CompareError, match="regular file"):
        compare_files(a, tmp_path)
    symlink = tmp_path / "symlink.txt"
    try:
        symlink.symlink_to(b)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(CompareError, match="symlink"):
        compare_files(a, symlink)


def test_repeated_lines_are_deterministic_and_large_excerpt_is_omitted(tmp_path):
    a, b = _files(tmp_path, b"x\n" * 100 + b"O" * 70000, b"x\n" * 100 + b"N" * 70000)
    result = compare_files(a, b)
    assert result == compare_files(a, b)
    assert result["counts"] == {"added": 1, "removed": 1, "hunks": 1}
    assert result["hunks"][0]["old_start"] == 101
    assert result["truncated"] and result["hunks"][0]["content_omitted"]
    assert result["hunks"][0]["old_lines"] == []

def test_hunk_limit_does_not_understate_total_changes(tmp_path):
    count = MAX_COMPARE_HUNKS + 7
    old = "".join(f"anchor {i}\nold {i}\n" for i in range(count)).encode("utf-8")
    new = "".join(f"anchor {i}\nnew {i}\n" for i in range(count)).encode("utf-8")
    a, b = _files(tmp_path, old, new)
    result = compare_files(a, b)
    assert result["truncated"]
    assert len(result["hunks"]) == MAX_COMPARE_HUNKS
    assert result["counts"] == {"added": count, "removed": count, "hunks": count}
    assert result["hunks"][-1]["old_start"] == 2 * MAX_COMPARE_HUNKS
