"""Measure bounded synthetic LanceDB/Tantivy replacement churn without models.

Run in the installed checkout, selecting an absolute, nonexistent scratch root.
Only generated fixture rows are written. The new root is retained; this script
does not optimize, prune, migrate, or read an existing index.
"""
from __future__ import annotations

import argparse
import json
import stat
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

MIN_CYCLES = 1
MAX_CYCLES = 50
PROBE = "inventorystep"
LIVE_CHUNKS = 3


@dataclass(frozen=True)
class Record:
    document: str
    rev: int
    page: int
    repetitions: int
    vector: tuple[float, float]

    @property
    def source(self) -> str:
        return f"synthetic://{self.document}"

    @property
    def marker(self) -> str:
        return f"{self.document}marker{self.rev:03d}"

    def identity(self, kind: str) -> str:
        return f"{self.document}-{self.rev:03d}-{'chunk' if kind == 'vector' else kind}"

    def locator(self) -> dict:
        return {"kind": "page", "page": self.page}

    def row(self, kind: str) -> dict:
        text = " ".join([PROBE] * self.repetitions + ["fixture"] * (3 - self.repetitions) + [self.marker])
        base = {
            "id": self.identity(kind), "doc_id": self.document, "source": self.source,
            "title": "Owned synthetic document", "meta": json.dumps({"locator": self.locator()}),
        }
        return (
            {**base, "ordinal": 0, "text": text, "context": ""}
            if kind == "vector" else {**base, "kind": kind, "body": text}
        )


def rotating(revision: int) -> Record:
    # Its distance to [1, 0] changes across both fixed controls.
    return Record("alpha", revision, revision + 2, 3, ((0.8, 0.5, 0.2)[revision % 3], 0.0))


def new_root(path: Path) -> Path:
    if (
        not path.is_absolute() or ".." in path.parts or path == path.parent
        or not path.parent.is_dir() or path.parent.resolve(strict=True) != path.parent
    ):
        raise ValueError("choose a nonexistent absolute scratch directory below a canonical parent")
    # mkdir itself refuses an existing directory, file or dangling symlink.
    path.mkdir(mode=0o700, exist_ok=False)
    return path


def file_inventory(path: Path) -> dict:
    count = size = 0
    for entry in path.rglob("*"):
        metadata = entry.lstat()
        if stat.S_ISREG(metadata.st_mode):
            count += 1
            size += metadata.st_size
        elif not stat.S_ISDIR(metadata.st_mode):
            raise RuntimeError("unexpected non-regular native storage entry")
    return {"regular_files": count, "apparent_file_bytes": size}


def verify_projection(rows: list[dict], records: list[Record], kind: str, *, ranked: bool) -> None:
    def actual(row: dict) -> tuple:
        return (
            row["id"], row["doc_id"], row["source"],
            json.dumps(row["locator"], sort_keys=True),
        )

    got = [actual(row) for row in rows]
    expected = [
        (r.identity(kind), r.document, r.source, json.dumps(r.locator(), sort_keys=True))
        for r in records
    ]
    if (got if ranked else sorted(got)) != (expected if ranked else sorted(expected)):
        raise RuntimeError(f"exact {kind} identity/source/locator oracle disagrees")


def observe(root: Path, records: list[Record], retired: Record | None) -> dict:
    import numpy as np
    import tantivy

    from lightstack.provenance import locator_from_meta
    from lightstack.stores.lexical import LexicalStore
    from lightstack.stores.vector import VectorStore

    # Reopen the on-disk stores each time, not merely the writer's cached view.
    vector = VectorStore(root)
    lexical = LexicalStore(root)
    lexical.validate_profile()
    searcher = lexical._index.searcher()
    table = vector._open_existing()
    stats = table.stats()
    if stats["num_rows"] != LIVE_CHUNKS or stats["num_indices"] != 0 or searcher.num_docs != 2 * LIVE_CHUNKS:
        raise RuntimeError("native live counts or exact-profile invariant disagrees")
    raw = table.search().select(["id", "doc_id", "source", "meta"]).limit(LIVE_CHUNKS + 1).to_list()
    verify_projection(
        [{**row, "locator": locator_from_meta(row["meta"])} for row in raw],
        records, "vector", ranked=False,
    )
    census = [
        lexical._project(searcher.doc(addr).to_dict(), score)
        for score, addr in searcher.search(tantivy.Query.all_query(), limit=2 * LIVE_CHUNKS + 1).hits
    ]
    query_vector = np.asarray([1.0, 0.0], dtype=np.float32)
    # Independent squared-L2 oracle over the authored vectors,
    # not another query against the churned store.
    ranked = sorted(records, key=lambda r: (r.vector[0] - 1.0) ** 2 + r.vector[1] ** 2)
    verify_projection(vector.search(query_vector, top_k=LIVE_CHUNKS + 1), ranked, "vector", ranked=True)
    for kind in ("chunk", "page"):
        verify_projection([row for row in census if row["kind"] == kind], records, kind, ranked=False)
        # Identical title/field length with no ties: BM25 must order by
        # term frequency; exact score stability is intentionally not required.
        ranked = sorted(records, key=lambda r: -r.repetitions)
        verify_projection(
            lexical.search(PROBE, kind=kind, top_k=LIVE_CHUNKS + 1),
            ranked, kind, ranked=True,
        )
    verify_projection(lexical.search(records[0].marker, kind="chunk"), records[:1], "chunk", ranked=True)
    if retired is not None and (lexical.search(retired.marker) or vector.get_by_ids([retired.identity("vector")])):
        raise RuntimeError("retired synthetic identity remains retrievable")
    return {
        "lance": {
            **file_inventory(root / "vector"),
            "live_rows": stats["num_rows"],
            "current_fragments": stats["fragment_stats"]["num_fragments"],
            "native_table_bytes": stats["total_bytes"],
        },
        "tantivy": {
            **file_inventory(root / "lexical"),
            "live_docs": searcher.num_docs,
            "searchable_segments": searcher.num_segments,
        },
    }


def run(path: Path, cycles: int) -> dict:
    if type(cycles) is not int or not MIN_CYCLES <= cycles <= MAX_CYCLES:
        raise ValueError("cycles must be in 1..50")
    import lancedb
    import numpy as np
    import tantivy

    from lightstack.stores.lexical import LexicalStore
    from lightstack.stores.vector import VectorStore

    if lancedb.__version__ != "0.37.1":
        raise RuntimeError("fixture targets the locked LanceDB 0.37.1 native statistics API")
    root = new_root(path)
    lexical = LexicalStore(root)
    vector = VectorStore(root)
    controls = [
        Record("bravo", 0, 11, 2, (1.0, 0.35)),
        Record("charlie", 0, 12, 1, (1.0, 0.65)),
    ]

    def insert(records: list[Record]) -> None:
        lexical.add([r.row(kind) for r in records for kind in ("chunk", "page")])
        vector.add(
            [r.row("vector") for r in records],
            np.asarray([r.vector for r in records], dtype=np.float32),
        )

    current = rotating(0)
    insert([current, *controls])
    initial = observe(root, [current, *controls], None)
    final = initial
    peak = {name: dict(stats) for name, stats in initial.items()}
    started = perf_counter()
    for revision in range(1, cycles + 1):
        retired, current = current, rotating(revision)
        if lexical.delete_doc(retired.document) != 2:
            raise RuntimeError(f"cycle {revision}: exact lexical delete count disagrees")
        vector.delete_doc(retired.document)
        insert([current])
        try:
            final = observe(root, [current, *controls], retired)
        except RuntimeError as exc:
            raise RuntimeError(f"cycle {revision}: {exc}") from exc
        for name, stats in final.items():
            for key, value in stats.items():
                peak[name][key] = max(peak[name][key], value)
    return {
        "schema": "lightstack-native-churn/v1",
        "lancedb": lancedb.__version__,
        "tantivy": tantivy.__version__,
        "cycles": cycles,
        "verified_snapshots": cycles + 1,
        "elapsed_replace_and_verify_seconds": round(perf_counter() - started, 3),
        "initial": initial,
        "final": final,
        "peak_observed": peak,
        "scope": (
            "Synthetic local store operations and persisted exact rank oracles; no provider, "
            "publication/concurrent writer/crash test, compaction, or production performance claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="absolute new scratch directory; retained")
    parser.add_argument("--cycles", type=int, default=10, choices=range(MIN_CYCLES, MAX_CYCLES + 1))
    args = parser.parse_args()
    try:
        report = run(args.root, args.cycles)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"benchmark refused: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
