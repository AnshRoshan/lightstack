# Optional redacted operational receipts

Receipts are off unless explicitly requested for an individual SDK/CLI query.
They are aggregate local records, not answer correctness claims or complete
provider telemetry.

```sh
lightstack query "a local question" --mode lexical --receipt
lightstack receipts --root .lightstack --limit 10
```

SDK: use `LightStack.query(..., record_receipt=True)` or
`LightStack.stream_query(..., record_receipt=True)`. Exhaust or explicitly
close an opened stream. An unstarted generator creates nothing; closing
before a terminal event records an abandoned turn. The receipt-read command
does not instantiate a service, read raw trace files, or make model calls.

**Raw trace settings are separate.** The existing
`generation.trace_enabled` default is enabled and existing trace files contain
the query and raw events. `--receipt` does not automatically disable or
sanitize those traces. Set `generation.trace_enabled: false` in your local
configuration if you only want the new aggregate receipts; that setting does
not remove previously retained raw traces.

## What is retained

A receipt contains only allowed route and profile categories, elapsed stream
wall-clock time (which can include consumer pauses), bounded observed event,
tool, retrieval, verification and terminal citation counts, coarse cache and
degradation observations, outcome, and publication-marker relation. It never
stores query/answer text, document or citation identities, source paths,
snippets, trace or corpus IDs/hashes, model names or provider secrets. Cache
status remains unknown until a hit is actually observed; counts not explicitly
instrumented (including provider calls) are null rather than guessed.
`ready_unchanged` describes the observed ready markers, not proof of index
integrity; typed recovery-required outcomes are unverified. A completed
receipt means a terminal answer event was observed, not that its answer is
correct. Conflicting terminal events and failed observations remain incomplete.

In a single owner process, the app maintains a bounded atomic local
`operational-receipts-v1.json` snapshot in the selected index directory (64
latest receipts by default, at most 128 and 256 KiB under any supported store
configuration). Disabled queries do not read/write the receipt file. Reads
show existing sanitized records only. Any record/store validation or
persistence failure is logged generically and cannot replace the original
query result or exception. There is no remote telemetry, built-in upload or
cross-process locking guarantee.
