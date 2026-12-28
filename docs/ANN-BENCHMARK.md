# Native vector search experiment: exact versus IVF_FLAT

Measured on the local Linux x86_64 development environment using Python 3.13, LanceDB **0.37.1**, NumPy 2.4.6, 64-dimensional normalized synthetic vectors and deterministic seed `20261229`. No real embedding model, cloud service, user documents or hosted CI participated.

The fixture uses 16 synthetic clusters, 32 distinct held-out query cases, and two independent predeclared synthetic evidence targets per case. Each mode was measured twice per case (64 shuffled paired warm observations, not 64 independent cases), plus its first post-setup call. Both gold targets were in the independent NumPy exhaustive top ten for all 32 cases. The native exhaustive path matched the independently computed exact IDs and squared L2 distances.

| Corpus rows | Retrieval | p50 ms | p95 ms | Neighbor recall@10 | Both gold targets@10 |
|---:|---|---:|---:|---:|---:|
| 256 | exact only | 16.23 | 41.18 | 100% | 100% |
| 4,096 | exact | 22.06 | 63.55 | 100% | 100% |
| 4,096 | IVF_FLAT, 8 partitions, 1 probe | 16.79 | 38.94 | 99.38% | 100% |
| 4,096 | IVF_FLAT, 8 partitions, 4 probes | 17.19 | 42.73 | 100% | 100% |
| 16,384 | exact | 39.58 | 76.57 | 100% | 100% |
| 16,384 | IVF_FLAT, 32 partitions, 1 probe | 20.16 | 50.98 | 80.31% | 93.75% |
| 16,384 | IVF_FLAT, 32 partitions, 2 probes | 17.23 | 58.88 | 95.31% | 100% |
| 16,384 | IVF_FLAT, 32 partitions, 4 probes | 18.67 | 40.02 | 99.69% | 100% |
| 16,384 | IVF_FLAT, 32 partitions, 32 probes | 20.15 | 41.88 | 100% | 100% |

One probe failed the quality threshold at 16,384 rows: two of 32 distinct query cases lost at least one gold target. Four probes met this fixture's quality threshold (at least 95% mean exact-neighbor recall and no reduction in both-gold success). Its p50 was about 53% lower for the measured native table kernel only. This result is not a general speed or answer-accuracy claim.

Index build at 4,096 rows took 0.222 seconds and added 1,073,337 native-store bytes; at 16,384 rows it took 0.608 seconds and added 4,290,017 bytes. Whole-child peak RSS (including data build, index build and all modes) at 16,384 rows was 254,624 KiB; it is not a comparison of per-query memory.

Appending one new exact-neighbor record after each indexed run yielded one unindexed row. Exact L2 bypass returned it at rank one and an exact document prefilter returned only that record. Stale or incomplete ANN coverage should not be treated as qualified. Explicit exhaustive search is the safe default, even when a separately created index is present. Opt-in use should verify the owned index identity, profile and full coverage and fall back to exact once on execution failure. The native experiment does not measure application profile-admission overhead, prompt processing, provider latency, cold-disk throughput, or semantic RAG quality.

## Reproduce

The script creates only a new explicit disposable directory and retains the synthetic indexes. It refuses an existing destination; it does not activate or mutate a production index.

```sh
uv run --no-sync python -B scripts/bench_ann_native.py \
  --root /absolute/canonical/scratch/new-ann-benchmark \
  --sizes 256,4096,16384 --repeats 2
```

Use a Linux/POSIX environment with sufficient local disk and memory. The script emits measured wall/CPU time, index coverage and storage, nearest-neighbor parity, exact prefilter controls and all-required synthetic evidence retrieval. The plan's generic “ANN” substring is not proof of approximate execution; the IVF plan marker and explicit exact-bypass controls are used together with the oracle. Results vary with hardware, corpus geometry and configuration.

Primary API references: [LanceDB Python API](https://lancedb.github.io/lancedb/python/python/), [vector indexes](https://docs.lancedb.com/oss/v0-42-0/indexing/vector-index), [vector search](https://docs.lancedb.com/oss/v0-42-0/search/vector-search). The actual fixture uses the installed pinned version, not assumptions about newer APIs.
