# Optional local approximate vector search

LightStack uses exhaustive L2 vector search by default, even if an external
native vector index already exists. Exact is also required for all metadata-
filtered, collection, and revision-pinned retrieval. No query builds or
refreshes a native index.

For an explicitly opted-in, sufficiently large, committed local corpus:

```text
lightstack ann-status
lightstack ann-build --partitions 8 --nprobes 4
lightstack ann-status
```

Then set the following in your own configuration:

```yaml
index:
  ann_enabled: true
```

The build is a separate local operation; enabling the setting alone does not
create anything. Build and status do not load or invoke an embedding model, LLM,
or remote service. Build uses already indexed vectors, requires the ordinary
single-writer operation gate, and accepts only one exact declared embedding
profile across every nonempty committed manifest record. It refuses an
unknown native dimension, count discrepancy, dirty publication, absent
corpus, existing foreign vector index, or existing non-identical derivative.
A successful repeat with identical tuning is idempotent.

The supported experimental native profile is `IVF_FLAT`, L2 distance,
4,096 through 1,000,000 vectors, dimensions 1 through 4,096, 4 through 64
partitions, and at least four fixed probes (no more than partitions). Smaller
corpora remain exact. Approximation changes candidate selection, not the
citation model or downstream ranking contract. Recall and latency depend on
corpus, dimensions, hardware, and tuning. Measure them with representative
questions and exact evidence labels before choosing approximate search; a
synthetic native benchmark does not establish end-to-end application speed.

At query time, the actual embedding provider's declared identity and
established dimension must match the ready corpus, the owned local profile,
the exact native index type/column/name/UUID and L2 metric, and the entire
current indexed row count must be covered with no unindexed rows. Its native
table version and ready publication must be unchanged. A missing, unknown,
stale, foreign, incomplete, mixed, or unverified derivative falls back to
explicit exhaustive search. A failed or incomplete approximate query is
retried once exhaustively with the same embedding, without a second model
call. Filtered queries are always exhaustive. While the setting is enabled,
shared answer and evidence caches are bypassed for dense/hybrid/agentic
turns, including exact fallback, to avoid mixing different retrieval
candidate sets.

`ann-status` reports local derivative eligibility and a fixed fallback
reason, not the route of a particular query or a claim that a model has been
qualified. Actual provider identity is checked at retrieval. Exact fallback
records a fixed local log reason, without showing the embedding identity,
query, or native exception. Corpus recovery admission still applies.

Ingestion can invalidate a previously built derivative; stale indexes remain
unqualified and are never silently replaced or rebuilt. This version does not
offer a derivative-only replacement or automatic maintenance operation. An
explicit full index reset removes it as derived state along with other index
data. Logical backups contain live index evidence, not native ANN derivatives
or sidecars; a restored corpus is exact until explicitly qualified and built.
