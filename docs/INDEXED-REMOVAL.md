# Indexed-document removal preview

The current feature is an inspection and admission preview, **not a removal
command**. It never deletes or changes the index, manifest, graph, original
source, or retained conversation. It also does not authorize later deletion.

Use one exact opaque indexed document ID from the committed source inventory.
Stop every independent index writer before running the CLI:

```text
lightstack index-remove-preview DOCUMENT_ID --writers-stopped
lightstack index-remove-preview DOCUMENT_ID --expected-revision ready:EXACT_REVISION --writers-stopped
```

The SDK uses the service's existing in-process read gate:

```python
report = service.preview_indexed_removal(
    document_id,
    expected_revision=exact_ready_revision,
)
```

Independent writers must also be stopped; the local operation gate is not a
cross-process transaction.

The preview binds the current ready marker and strict committed manifest,
checks bounded native lexical and vector identities and their whole-corpus
membership (including page document membership), and projects the chosen
document's chunk/page counts plus remaining document/chunk counts. It never
reads original source files, emits raw filesystem paths, or returns document
text or source digests.

A preview can be `eligible_for_review` or `blocked`. Every preview explicitly
reports `removal_performed: false`. A syntactically valid ready marker alone
is not a removal capability. Blockers include missing, dirty, malformed or
changed publication; absent document; zero indexed chunks; last document or
last indexed evidence; inconsistent or oversized native identity inspection;
known unqualified physical membership; configured or retained graph state;
unscoped conversation/recall artifacts; or ingestion-job state requiring
review. An exact document ID in a saved collection blocks the preview even
if the collection picker is disabled or the collection is already stale.
`collection_impact` reports how many referencing definitions would newly
become stale and how many are stale already; it is null if unverified.
Collection names, IDs and other members are not returned. This check reads
only bounded, stable local collection definitions, without rewriting them.
A sidecar, malformed definition or changed store blocks review. The preview
checks fixed graph, memory and job artifact presence without opening their
content. An existing job ledger conservatively requires review even
if its jobs may already be terminal.

Actual removal requires a separately reviewed durable mutation and recovery
protocol. That protocol must recheck the exact revision while holding the
exclusive writer gate, mark the publication dirty before any native mutation,
verify the target absence and intact surviving membership before declaring
a new ready revision, and ensure old answer/evidence/citation snapshots are
not reused. Collections and revision-pinned queries must fail stale without
silently broadening. Current conversation/recall data has no precise corpus
or document scope; the preview does not silently erase it.

Removing current indexed membership would not itself erase original files,
historical traces, exported evidence packets, backups, or historical native
storage fragments. This preview makes no privacy-erasure, semantic-completeness,
graph-integrity, or vector-value claim.
