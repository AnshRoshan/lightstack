"""Guarded synthetic native LanceDB IVF_FLAT qualification (no model/provider/network).

Run from the checkout using its locked environment:
  PYTHONPATH=src python -B bench_ann.py --root /explicit/scratch/nonexistent-dir
No deletion, no index activation in the product, no default speed/semantic claims.
Creates only the explicit new root and child directories, which are intentionally retained.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

SEED = 20261229
N_QUERIES = 32
DIM = 64
TOP_K = 10
MIN_ROWS = 4096
MAX_ROWS = 16384
INDEX_NAME = "lightstack_ivf_flat_benchmark_v1"


def fresh_directory(raw: str) -> Path:
    raw_path = Path(raw)
    if not raw_path.is_absolute() or ".." in raw_path.parts or raw_path == raw_path.parent:
        raise ValueError("select an explicit absolute nonexistent scratch path")
    parent = raw_path.parent.resolve(strict=True)
    if parent != raw_path.parent or not parent.is_dir():
        raise ValueError("scratch parent must be an existing canonical directory")
    root = parent / raw_path.name
    if root.exists() or root.is_symlink():
        raise ValueError("benchmark refuses pre-existing destination")
    root.mkdir(mode=0o700, exist_ok=False)
    return root


def fixture(n):
    import numpy as np
    rng = np.random.default_rng(SEED)

    def normalize(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    centers = normalize(rng.normal(size=(16, DIM)))
    vectors = normalize(
        centers[rng.integers(0, 16, n)] + 0.18 * rng.normal(size=(n, DIM))
    ).astype("float32")
    queries, gold = [], []
    for i in range(N_QUERIES):
        c = i % 16
        q = normalize(
            centers[c] + (0.65 * centers[(c + 1) % 16] if i % 2 else 0)
            + 0.04 * rng.normal(size=DIM)
        ).astype("float32")
        ids = (2 * i, 2 * i + 1)
        vectors[list(ids)] = normalize(q + 0.025 * rng.normal(size=(2, DIM))).astype("float32")
        queries.append(q)
        gold.append({f"c{j:06d}" for j in ids})
    truth = []
    for query in queries:
        distance = np.sum((vectors - query) ** 2, axis=1)
        idx = np.argsort(distance, kind="stable")[:TOP_K]
        if len(np.unique(distance[idx])) != TOP_K:
            raise RuntimeError("fixture has unexpected exact nearest-neighbor ties")
        truth.append([f"c{j:06d}" for j in idx])
    return vectors, queries, gold, truth


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def bytes_on_disk(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def child(root, n, repeats):
    import lancedb
    import numpy as np
    from lancedb.index import IvfFlat

    from lightstack.stores.vector import VectorStore

    if lancedb.__version__ != "0.37.1":
        raise RuntimeError("this fixture is qualified only against the locked LanceDB 0.37.1 API")
    vectors, queries, gold, truth = fixture(n)
    store = VectorStore(root)
    started, cpu = perf_counter(), process_time()
    for start in range(0, n, 256):
        end = min(start + 256, n)
        rows = [
            {
                "id": f"c{i:06d}", "doc_id": f"d{i:06d}", "ordinal": 0,
                "title": f"Synthetic record {i}", "source": f"/synthetic/ann-{i}.md",
                "text": f"Owned fictional evidence record {i}.", "context": "",
                "meta": json.dumps({"locator": {"kind": "section", "section": f"record-{i}"}}),
            }
            for i in range(start, end)
        ]
        store.add(rows, vectors[start:end])
    if store.count() != n:
        raise RuntimeError("native corpus size differs")
    table = store._table  # Benchmark the same native table used by VectorStore.search.
    build_rows = {
        "seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu,
        "logical_rows": n, "disk_bytes": bytes_on_disk(root), "peak_rss": rss(),
    }
    if list(table.list_indices()):
        raise RuntimeError("fresh synthetic table unexpectedly has an index")

    def query_builder(q, probe):
        query = table.search(q).distance_type("l2")
        query = query.bypass_vector_index() if probe is None else query.nprobes(probe)
        return query.limit(TOP_K)

    index = None
    probe_options = [None]
    if n >= MIN_ROWS:
        partitions = min(32, max(8, n // 512))
        sample_rate = 128 if n <= 4096 else 256
        started, cpu = perf_counter(), process_time()
        table.create_index(
            "vector", config=IvfFlat(
                distance_type="l2", num_partitions=partitions,
                sample_rate=sample_rate, max_iterations=20,
            ),
            replace=False, name=INDEX_NAME,
        )
        elapsed, cpu_elapsed = perf_counter() - started, process_time() - cpu
        matches = [item for item in table.list_indices() if item.name == INDEX_NAME]
        if len(matches) != 1 or list(matches[0].columns) != ["vector"]:
            raise RuntimeError("created index could not be uniquely identified")
        stats = table.index_stats(INDEX_NAME)
        if (
            stats is None or stats.index_type != "IVF_FLAT" or stats.distance_type != "l2"
            or stats.num_indexed_rows != n or stats.num_unindexed_rows != 0
        ):
            raise RuntimeError("ANN index coverage or profile was not qualified")
        index = {
            "type": stats.index_type, "metric": stats.distance_type,
            "partitions": partitions, "sample_rate": sample_rate,
            "indexed": stats.num_indexed_rows, "unindexed": stats.num_unindexed_rows,
            "build_seconds": elapsed, "build_cpu_seconds": cpu_elapsed,
            "disk_bytes": bytes_on_disk(root), "peak_rss": rss(),
        }
        index["disk_delta_bytes"] = index["disk_bytes"] - build_rows["disk_bytes"]
        probe_options += sorted({1, 2, 4, partitions // 2, partitions})

    def label(probe):
        return "exact" if probe is None else f"ivf_flat_probes_{probe}"

    summary = {label(p): {"times": [], "cpu": [], "recall": [], "gold": [], "calls": 0} for p in probe_options}
    for probe in probe_options:
        entry = summary[label(probe)]
        q = query_builder(queries[0], probe)
        before = perf_counter()
        result = q.to_list()
        entry["first_query_ms_after_setup"] = 1000 * (perf_counter() - before)
        entry["calls"] += 1
        # Evidence of actual plan, not an unsupported assertion that index
        # stats necessarily prove execution used ANN. Never print local paths.
        plan = query_builder(queries[0], probe).explain_plan()
        entry["plan_mentions_ANN"] = "ANN" in plan.upper()
        entry["plan_mentions_IVF"] = "IVF" in plan.upper()
        if len(result) != TOP_K:
            raise RuntimeError("native query has wrong result count")
    rng = np.random.default_rng(SEED + 1)
    for _ in range(repeats):
        for case in rng.permutation(N_QUERIES):
            for mode_index in rng.permutation(len(probe_options)):
                probe = probe_options[int(mode_index)]
                entry = summary[label(probe)]
                started, cpu = perf_counter(), process_time()
                result = query_builder(queries[int(case)], probe).to_list()
                entry["times"].append(1000 * (perf_counter() - started))
                entry["cpu"].append(1000 * (process_time() - cpu))
                entry["calls"] += 1
                ids = [r["id"] for r in result]
                if len(ids) != TOP_K or len(set(ids)) != TOP_K:
                    raise RuntimeError("native query contains missing/duplicate result IDs")
                # Existing L2 score convention uses these original squared
                # vector distances. IVF_FLAT candidate distances must match.
                distances = np.asarray([r["_distance"] for r in result])
                chosen = np.asarray([int(identity[1:]) for identity in ids])
                expected_distance = np.sum((vectors[chosen] - queries[int(case)]) ** 2, axis=1)
                if not np.allclose(distances, expected_distance, atol=1e-5, rtol=1e-5):
                    raise RuntimeError("native distance does not match the independent squared-L2 oracle")
                if probe is None and ids != truth[int(case)]:
                    raise RuntimeError("exact Lance bypass disagrees with the independent NumPy oracle")
                entry["recall"].append(len(set(ids) & set(truth[int(case)])) / TOP_K)
                entry["gold"].append(gold[int(case)] <= set(ids))
    for entry in summary.values():
        times, cpu = entry.pop("times"), entry.pop("cpu")
        recalls, all_gold = entry.pop("recall"), entry.pop("gold")
        entry.update(
            observations=len(times), p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)),
            query_cpu_ms_sum=float(sum(cpu)), neighbor_recall_at_10=float(np.mean(recalls)),
            all_required_evidence_at_10=float(np.mean(all_gold)),
            all_required_hits=int(sum(all_gold)),
        )
    exact = summary["exact"]
    for entry in summary.values():
        entry["fixture_quality_threshold_met"] = (
            entry["neighbor_recall_at_10"] >= 0.95
            and entry["all_required_evidence_at_10"] >= exact["all_required_evidence_at_10"]
        )
    stale = None
    if index is not None:
        # Add an exact new record only AFTER timed queries. Report actual
        # coverage drift; never run fast_search or pretend it remains fully indexed.
        store.add([{
            "id": "cnew", "doc_id": "dnew", "ordinal": 0, "title": "New owned fixture",
            "source": "/synthetic/new.md", "text": "New fixture evidence", "context": "", "meta": "{}",
        }], np.asarray([queries[0]], dtype="float32"))
        after = table.index_stats(INDEX_NAME)
        stale = {
            "rows": store.count(), "indexed": after.num_indexed_rows if after else None,
            "unindexed": after.num_unindexed_rows if after else None,
            "fully_covered": bool(after and after.num_indexed_rows == store.count() and after.num_unindexed_rows == 0),
            "exact_new_top": query_builder(queries[0], None).to_list()[0]["id"] == "cnew",
        }
        if stale["fully_covered"] or not stale["exact_new_top"]:
            raise RuntimeError("post-add coverage/explicit exact control differs")
        # Highly selective metadata control, exact bypass, never ANN filter.
        scoped = table.search(queries[0]).distance_type("l2").bypass_vector_index().where(
            "doc_id = 'dnew'", prefilter=True
        ).limit(TOP_K).to_list()
        stale["exact_scoped_ids"] = [r["id"] for r in scoped]
        if stale["exact_scoped_ids"] != ["cnew"]:
            raise RuntimeError("exact metadata scope leaked outside the selection")
    return {
        "rows": n, "dimensions": DIM, "query_cases": N_QUERIES, "repeats": repeats,
        "rank_cutoff": TOP_K, "lancedb": lancedb.__version__, "numpy": np.__version__,
        "rss_unit": "bytes" if sys.platform == "darwin" else "KiB on Linux",
        "peak_rss_child_process": rss(), "thread_environment": {
            name: os.environ.get(name, "unset") for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "row_build": build_rows, "ann_index": index, "queries": summary, "post_add_control": stale,
        "scope": "synthetic vector-kernel/native-table fixture only; no real model, RAG correctness, cold disk, or production throughput claim",
    }


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="explicit nonexistent scratch directory; retained")
    p.add_argument("--sizes", default="256,4096,16384")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--child", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not 1 <= args.repeats <= 4:
        p.error("repeats must be 1-4")
    sizes = [args.child] if args.child is not None else [int(x) for x in args.sizes.split(",")]
    if not sizes or len(sizes) > 3 or len(set(sizes)) != len(sizes) or any(not 256 <= x <= MAX_ROWS for x in sizes):
        p.error("at most three distinct corpus sizes between 256 and 16384")
    return args, sizes


def main():
    args, sizes = parse()
    root = fresh_directory(args.root)
    if args.child is not None:
        print(json.dumps(child(root, args.child, args.repeats), allow_nan=False))
        return
    results = []
    for rows in sizes:
        command = [
            sys.executable, "-B", str(Path(__file__).resolve()), "--root", str(root / f"rows-{rows}"),
            "--child", str(rows), "--repeats", str(args.repeats),
        ]
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, timeout=240)  # noqa: S603
        results.append(json.loads(result.stdout))
    print(json.dumps({"benchmark": "lightstack-ann-native-v1", "results": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
