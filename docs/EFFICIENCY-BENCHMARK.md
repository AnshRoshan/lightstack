# Offline efficiency benchmark

This is a measured, synthetic microbenchmark of the installed local retrieval implementation—not a production latency or quality claim. It compares real Tantivy and LanceDB retrieval with deterministic SHA-256 bag-of-words embeddings and scripted LLM responses. No model downloads, paid APIs or user index are used.

Run from the installed repository:

```sh
uv run --no-sync python -m lightstack.eval.bench --docs 24 --repeats 3 --k 3
```

Use an already provisioned local environment. The command creates and cleans up a temporary index; it refuses any nonempty supplied root through its library API. For more representative runs, vary document and query counts, record OS/CPU/versions, repeat whole runs, and compare exact revisions. Never compare timings across different machines as a product claim.

The emitted JSON contains:

- **Retrieval:** sequential and parallel hybrid retrieval execute the same complete query sequence against the same indexes. Both code paths are warmed; per-query order alternates. Report wall-clock p50/p95, synthetic exact-document hit rate, MRR, embedding/vector/lexical/LLM call counts, and exact pairs whose retrieved items match (including rank, score, source, text, and locator). Parallel timings can be slower; no speed target is assumed.
- **Evidence cache:** bypass, cold, and repeated exact-query service calls use the same corpus and disable semantic answer caching. Report actual retrieval and scripted synthesis calls, evidence-cache hit counts, wall-clock p50/p95, and equality of observed retrieval count/refs, final citations, answer and synthesis prompt. Warm repeats are **not scored as independent accuracy cases**, and still synthesize fresh answers.
- **Routing:** four explicit synthetic cases (exact identifier, greeting, comparison, general question) use a scripted classifier fallback. Report calls and observed route decisions with conservative fast rules off/on. These are regression probes, not an assessment of LLM judgment accuracy.

Quality comparison is meaningful only on the synthetic fixture and exact ranking parity. It does not establish quality on your documents, OCR, multilingual or provider-specific behavior. Provider latency, server contention, model loading, query mix, corpus diversity and index size can change results. The test suite checks deterministic parity and call counts; it intentionally does not set timing thresholds.

## Example measured local run

Synthetic 24-document, three-repeat, top-3 run on Linux x86_64 with Python 3.13.5, actual Tantivy/LanceDB stores and deterministic fake embeddings/scripted synthesis. Not a production-model or real workload benchmark.

| Measurement | Baseline | Optional path |
|---|---:|---:|
| Hybrid retrieval p50 (72 samples) | 21.30 ms sequential | 19.21 ms parallel |
| Hybrid retrieval p95 | 70.44 ms | 70.10 ms |
| Hit@3 / MRR | 1.0 / 1.0 | 1.0 / 1.0 |
| Exact sequential/parallel evidence parity | — | 72/72 pairs |
| Direct retrieval bypass p50/p95 | 11.34 / 18.77 ms | — |
| Cold evidence-cache p50/p95 | — | 14.95 / 25.11 ms |
| Warm exact-repeat p50/p95 (72 samples) | — | 0.57 / 1.31 ms |
| Warm exact-repeat retrieval/provider calls | — | 0 embedding/vector/lexical calls; 72 fresh scripted synthesis calls |
| Warm exact evidence parity | — | 72/72 pairs |
| Narrow routing classifier calls (4 probes) | 4 | 2 |

Parallel retrieval can be slower for already-fast stores; retain it as an opt-in setting. The evidence cache is bounded, in-memory, opt-in and exact-query, retains only eligible successful evidence, and does not reuse final answers. Warm-repeat observations are not scored as new accuracy samples. Provider-backed latency and quality require separate local qualification.
