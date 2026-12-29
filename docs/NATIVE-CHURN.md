# Native replacement churn fixture

This opt-in fixture addresses one piece of [#19](https://github.com/AnshRoshan/lightstack/issues/19):
can the two native storage kernels keep exact live results across repeated
replacements, and how do observable files and native fragments change?
It is not a maintenance command, recommendation to compact, or release gate.

## Reproduce locally

From a checkout with its locked Core dependencies already installed:

```sh
# Use your own canonical existing scratch parent and a new directory name.
PYTHONPATH=src RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B scripts/bench_native_churn.py --root /absolute/scratch/churn-50 --cycles 50
```

The destination must not exist. The script creates and retains it; it refuses
an existing directory/file, symlink destination, or noncanonical parent. The
default is 10 cycles; the bound is 1–50. Use disposable space only, never a user
index. No object storage, providers, model weights, source documents, or network
calls are needed. No manual optimize, prune, compaction or activation is run.

Three authored chunks and corresponding lexical pages are initially inserted.
Two controls remain fixed while one document's chunks/pages and fixed vectors
are replaced with one new revision each cycle. After each completed cycle the
native stores are reopened. The checks compare complete live IDs, source and
typed page locators against authored records, then compare lexical ranks to
unique term frequency at identical body length and vector ranks to independently
computed squared L2. The lexical marker and preceding retired ID are also
checked. The harness does not assert exact lexical score stability. No publication
journal or model query is exercised.

## One observed local run

LanceDB 0.37.1, Tantivy 0.26.0 (format v7), Linux, local disposable filesystem.
50 replacements plus the initial verification: **51/51 snapshots passed**;
5.646 seconds for replacement plus verification, excluding initial setup.

| Observed metric | Initial | Final | Highest sampled |
|---|---:|---:|---:|
| LanceDB live chunks | 3 | 3 | 3 |
| LanceDB current fragments | 1 | 2 | 2 |
| LanceDB native table bytes | 3,160 | 5,934 | 5,934 |
| LanceDB regular files | 7 | 258 | 258 |
| LanceDB apparent regular-file bytes | 5,158 | 225,084 | 225,084 |
| Tantivy live docs (chunks + pages) | 6 | 6 | 6 |
| Tantivy searchable segments | 5 | 5 | 5 |
| Tantivy regular files | 34 | 34 | 34 |
| Tantivy apparent regular-file bytes | 14,196 | 14,201 | 14,202 |

Current fragment and segment counts come from native queryable metadata.
Regular-file counts/bytes cover each store directory, including live and
retained files; apparent size is not allocated filesystem blocks, and native
table bytes are a distinct measure. High-water observations cover completed
snapshots, not transient peak or memory. File/merge counts and latency depend
on the native versions, scheduling and filesystem. The observed growth does
not establish leakage, expected growth for a real corpus or a safe cleanup
policy. Pressured disk, interruptions between stores, concurrent writers,
explicit recovery and maintenance on a provisioned target remain unqualified.
