"""Exercise the source artifact checker on small, independently specified archives."""

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "check_sdist_contents.py"
ROOT = "fixture-0.1.0"
REQUIRED_PATHS = (
    "config.example.yaml",
    "config.offline.example.yaml",
    "docs/QUALIFICATION.md",
    "scripts/bench_ann_native.py",
    "scripts/bench_native_churn.py",
    "docs/NATIVE-CHURN.md",
    "scripts/bench_native_pdf.py",
    "uv.lock",
)


@pytest.mark.parametrize(
    ("case", "diagnostic"),
    [
        ("complete", None),
        ("missing", "missing: config.offline.example.yaml"),
        ("missing-lock", "missing: uv.lock"),
        ("duplicate", "not a unique non-empty regular file: config.offline.example.yaml"),
        ("symlink", "not a unique non-empty regular file: config.offline.example.yaml"),
        ("empty", "not a unique non-empty regular file: config.offline.example.yaml"),
        ("traversal", "path outside its source root"),
        ("absolute", "path outside its source root"),
        ("second-root", "expected one source root"),
    ],
)
def test_archive_contract(tmp_path, case, diagnostic):
    artifact = tmp_path / "artifact.tar.gz"
    target = "config.offline.example.yaml"

    with tarfile.open(artifact, "w:gz") as archive:

        def add(name, body=b"fixture"):
            member = tarfile.TarInfo(name)
            member.size = len(body)
            archive.addfile(member, io.BytesIO(body))

        for path in REQUIRED_PATHS:
            if (path == target and case == "missing") or (path == "uv.lock" and case == "missing-lock"):
                continue
            name = f"{ROOT}/{path}"
            if path == target and case == "symlink":
                member = tarfile.TarInfo(name)
                member.type = tarfile.SYMTYPE
                member.linkname = "config.example.yaml"
                archive.addfile(member)
            else:
                add(name, b"" if path == target and case == "empty" else b"fixture")

        if case == "duplicate":
            add(f"{ROOT}/{target}")
        elif case == "traversal":
            add(f"{ROOT}/../escape")
        elif case == "absolute":
            add("/outside")
        elif case == "second-root":
            add("other/file")

    result = subprocess.run(  # noqa: S603 -- fixed interpreter, local checker and owned fixture
        [sys.executable, str(CHECKER), str(artifact)],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if diagnostic is None:
        assert result.returncode == 0, result.stderr
        assert "PASS:" in result.stdout
    else:
        assert result.returncode == 2
        assert diagnostic in result.stderr
