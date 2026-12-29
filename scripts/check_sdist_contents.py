"""Check a locally built source archive for its documented qualification files."""

import argparse
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

REQUIRED = frozenset(
    {
        "config.example.yaml",
        "config.offline.example.yaml",
        "docs/QUALIFICATION.md",
        "scripts/bench_ann_native.py",
        "scripts/bench_native_churn.py",
        "docs/NATIVE-CHURN.md",
        "scripts/bench_native_pdf.py",
        "uv.lock",
    }
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local Hatch source distribution (.tar.gz)")
    args = parser.parse_args()

    roots: set[str] = set()
    counts: Counter[str] = Counter()
    invalid: set[str] = set()
    try:
        with tarfile.open(args.archive, mode="r:gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.is_absolute() or not path.parts or ".." in path.parts:
                    parser.error("archive contains a path outside its source root")
                roots.add(path.parts[0])
                relative = "/".join(path.parts[1:])
                if relative in REQUIRED:
                    counts[relative] += 1
                    if not member.isfile() or member.size == 0:
                        invalid.add(relative)
    except (OSError, EOFError, tarfile.TarError) as exc:
        parser.error(f"could not read source archive: {exc}")

    if len(roots) != 1:
        parser.error("expected one source root")
    missing = REQUIRED - counts.keys()
    invalid.update(path for path, count in counts.items() if count != 1)
    if missing or invalid:
        details = []
        if missing:
            details.append("missing: " + ", ".join(sorted(missing)))
        if invalid:
            details.append("not a unique non-empty regular file: " + ", ".join(sorted(invalid)))
        parser.error("; ".join(details))
    print("PASS: source archive includes the lockfile, both configs, qualification and churn guides, and native benchmarks.")


if __name__ == "__main__":
    main()
