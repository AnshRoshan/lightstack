# Explicit version families and pinned comparisons

LightStack does not infer a document's effective date from its filename, modification time, ingest time or newer-looking content. It does not retain previous source bodies automatically.

## Pin and compare artifacts

Enable `index.capture_source_receipts: true` on a supported POSIX system and explicitly ingest your files. A captured source receipt describes the exact bytes parsed for that committed revision, not a continuing freshness guarantee.

```sh
lightstack revision-pin DOCUMENT_ID --root .lightstack --writers-stopped > old-pin.json
# After explicitly preserving the old file and indexing a new version:
lightstack revision-pin DOCUMENT_ID --root .lightstack --writers-stopped > new-pin.json
lightstack compare-pinned old.txt new.txt --old-pin old-pin.json --new-pin new-pin.json
```

Both artifacts must be explicitly supplied and match their pins exactly. This narrow comparison supports bounded plain UTF-8 text, not binary containers. The pin is a local unsigned metadata receipt; it is not an authenticated historical archive.

## Declare effective dates

If you want answers for different policy dates, independently retain and index the relevant versions as separate documents. Obtain their exact committed document IDs and source receipts from their metadata pins. Write a private local JSON file like this, substituting the actual values from your pins:

```json
{
  "method": "source-version-family-v1",
  "family_id": "refund-policy",
  "versions": [
    {
      "document_id": "REPLACE_WITH_FIRST_DOCUMENT_ID",
      "source_receipt": {
        "method": "source-bytes-v1",
        "bytes": 42,
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
      },
      "effective_from": "2024-01-01",
      "effective_to": "2024-06-01"
    },
    {
      "document_id": "REPLACE_WITH_SECOND_DOCUMENT_ID",
      "source_receipt": {
        "method": "source-bytes-v1",
        "bytes": 43,
        "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
      },
      "effective_from": "2024-06-01",
      "effective_to": null
    }
  ]
}
```

Intervals are half-open: the first includes January 1 but not June 1. Dates are operator declarations, not inferred facts. Missing dates, overlapping intervals, changed byte receipts, deleted or incompletely indexed versions are refused. Each declared version must still match the current committed corpus.

With an explicitly configured strict offline runtime and an existing index:

```sh
lightstack query-as-of family.json 2024-05-01 "What is the refund period?" --mode lexical
```

The supported direct modes are lexical, vector and hybrid. Selection stays inside the same service read gate as retrieval, validates native selected-document counts, bypasses ordinary shared caches, sessions, raw traces, answer snapshots and agentic routing, and buffers output until the exact publication is rechecked. No broader corpus or alternate date is returned as a fallback.

Output includes local answer and citations; it may contain sensitive document content. Store the family and pin files privately. This is receipt-bound as-of selection among explicitly indexed retained versions, not automatic time travel, legal interpretation or an authenticated historical record.
