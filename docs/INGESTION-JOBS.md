# Explicit local ingestion jobs

This initial job workflow is intentionally local and synchronous. It does not
schedule background work, automatically replay files, contact an external
service, expose selected paths/digests to Studio, or persist upload capability
tokens. The existing UI upload path is separate.

The explicit source snapshot adapter currently requires a supported POSIX
descriptor-relative filesystem. Windows/reparse-point behavior is not
qualified and fails closed. Configure the local checkout with:

```yaml
mode: local
runtime:
  offline: true
index:
  capture_source_receipts: true
```

Provision your trusted local embedding model or explicitly configure a local
loopback embedding endpoint before executing a file. V1 job execution is
ordinary lexical/vector indexing only (no enrichment or graph extraction).
The queued profile digest binds the declared effective ingestion configuration;
it is not attestation that local model artifact bytes are immutable.

## Run explicitly

```sh
lightstack job-enqueue request_001 ./one.md ./two.pdf
lightstack job-status
lightstack job-run-next JOB_ID
lightstack job-run-next JOB_ID
```

Enqueue hashes only the explicit selected regular local files and persists a
bounded ordered intent; it never parses or invokes an embedding/LLM provider.
Repeating the same request identity with identical intent returns the same job,
not duplicate files. Different intent requires a new request identity.

Each run-next acquires the real service index writer gate, validates the
journal, captures the current selected bytes through a no-symlink private
snapshot, checks their exact queued digest and declared profile, and persists
the file as running before parsing that same snapshot or changing native
indexes. It executes **one file only**. A success requires observed ready reader
admission and the exact committed source receipt; this historical observation
is not proof of current readiness. Partial parser coverage is reported
separately, never described as full extraction. Between settled file boundaries
the job returns to queued (prior completed progress retained), allowing a
separate explicit invocation to claim the next file.

## Cancel, interrupt, review, retry

```sh
lightstack job-cancel JOB_ID
lightstack job-interrupt JOB_ID --previous-owner-stopped
lightstack job-review JOB_ID --publication-reviewed
lightstack job-retry JOB_ID new_request_002 --publication-reviewed
```

Cancellation only stops unstarted files. It cannot roll back an active file's
commit. If cancellation arrives during the last file, that file's actual
settlement determines the final state.

Opening/refreshing status never restarts a job. A running file from another
unconfirmed owner is not proof of a crash or failed commit; stop the previous
owner before explicitly marking the job interrupted. Dirty/unverified
attempts interrupt the pending queue and block later job execution until the
operator explicitly reviews publication. Review acknowledgement is only
ledger control, not a repair or readiness check. The actual writer guard
still rejects incompatible/unrelated pending intents. Inspect/repair the index
before continuing.

An explicit retry revalidates unchanged source-byte receipts and the declared
profile, creates a new linked job, and preserves the earlier job's progress
and outcome. Changed source bytes/profile need a new explicit intent, not
automatic retry. No replay occurs on reopening or enqueueing.

The private local SQLite ledger contains selected canonical paths, byte
digests and bounded status metadata (not source text/snippets, credentials,
raw configs or provider error messages). Keep its directory and CLI output
private. It supports at most 128 jobs, 64 files per job, 1024 retained files
and a 16 MiB database page budget; it refuses new work at capacity instead of
silently dropping receipts. The single-owner file commit workflow is not
cross-process native index locking. Do not run another index writer process
concurrently.

## Optional authenticated Studio status

Set `server.ingestion_job_status_enabled: true` and configure a private bearer
token, even on direct loopback. The Data pane's explicit Refresh recorded jobs
action reads a bounded local ledger observation. It returns only opaque job IDs,
recorded state, aggregate file progress and pending-review flags, never source
paths, bytes, digests, request IDs or private errors. No automatic polling,
execution, cancellation, retry, source read or readiness claim occurs. A
recorded running state does not prove the original executor is alive.

The endpoint allows one observation at a time and deserializes a stable existing
rollback-mode main file into a query-only in-memory SQLite copy. Missing,
corrupt, changing, WAL-mode or unsettled-journal files are unavailable rather
than initialized or recovered. The snapshot check cannot establish an
interprocess lock or prove crash recovery. Dirty publication still blocks normal
corpus queries independently. Studio interaction is source/API and synthetic
JavaScript tested; a real browser journey remains a separate local gate.
