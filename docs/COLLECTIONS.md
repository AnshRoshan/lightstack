# Local named document collections

Collections are saved **retrieval scopes**, not access controls, document ownership, or immutable historical versions. They store a display name and up to sixteen exact indexed document IDs. They do not read source files, add documents, remove indexed documents, or change authorization.

Enable the feature explicitly in the local configuration:

```yaml
index:
  document_collections_enabled: true
```

Discover exact document IDs from the sanitized ready-corpus inventory:

```sh
lightstack --config lightstack.yaml sources
lightstack --config lightstack.yaml collection-create "Policy review" --doc-id dEXAMPLE_A --doc-id dEXAMPLE_B
lightstack --config lightstack.yaml collections
```

Use the returned opaque collection ID and current integer version. Choose a direct retrieval mode explicitly:

```sh
lightstack --config lightstack.yaml query "What approvals are required?" --mode hybrid --collection-id col_EXAMPLE --collection-version 1
```

Collection queries require lexical, vector, or hybrid retrieval. They do not use conversation history, answer/evidence caches, graph expansion, SQL, agentic or automatic mode. The service holds the same index operation read gate while resolving the definition, validating each member against the ready manifest and native index counts, and performing the filtered query. An unavailable, missing, or stale member causes the scope to fail rather than silently dropping documents.

Update with the complete replacement member list and the exact expected version:

```sh
lightstack --config lightstack.yaml collection-update col_EXAMPLE --version 1 --name "Policy review" --doc-id dEXAMPLE_A
lightstack --config lightstack.yaml collection-delete col_EXAMPLE --version 2
```

Deletion removes **only the saved definition**. It never deletes source files or their indexed evidence. Definitions persist across index reset and show stale membership until corrected or explicitly deleted. Re-indexing the same document ID uses its current indexed evidence; no historical-byte pin is implied.

The SDK exposes `LightStack.list_collections()`, `create_collection(name, doc_ids)`, `update_collection(collection_id, expected_version, name=..., doc_ids=...)`, and `delete_collection(collection_id, expected_version)`. Pass `collection_id` and `collection_version` to `query()` or `stream_query()` with an explicit direct mode. Invalid selections raise a typed collection error; there is no fallback to an unrestricted query. As with the index, the local service's operation gate assumes one owner process; cross-process index writers are not supported.

## Optional authenticated Studio picker

Set both `server.collection_picker_enabled: true` and
`index.document_collections_enabled: true`, and configure a private bearer token
(even for direct loopback). Manually refresh, choose a manifest-present collection,
activate that exact version, select lexical/vector/hybrid mode, and send a query.
The list exposes only display names, opaque IDs, versions and aggregate counts; it
does not modify definitions or expose member IDs or paths. No default selection,
automatic query, history, answer/evidence cache or competing metadata filter is
used. The direct query checks exact version and native membership under the local
operation gate; stale selection stays blocked until explicit reselection or clear.
Definition reads use a bounded stable rollback-mode SQLite byte observation in
memory, refusing WAL, sidecars, corrupt or changing files. Single-owner-process
assumption remains; this is not an ACL, a historical pin, or real-browser
qualification.
