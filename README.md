<div align="center">

# LightStack

**Better questions. Grounded answers.**

<img src="website/assets/evidence-folio.webp" width="660" alt="Original three-dimensional open evidence folio showing possible lexical, semantic, graph and SQL retrieval paths alongside fictional cited answer references">

A local-first document intelligence engine for Python. Search documents and explicitly connected databases, select retrieval strategies, and inspect evidence behind answers. Use it as a Python SDK (Core), local API/CLI (Server), or the bundled local web console (Studio).

[Architecture](docs/ARCHITECTURE.md) · [Installation](#install) · [Examples](#use) · [Documentation site source](website/index.html) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

</div>

---

LightStack reads supported documents (PDF, Word, PowerPoint, Excel, Markdown, code and web pages), builds lexical, vector and optional knowledge-graph search indexes, and can query registered SQL databases through a read-only tool. Choose a retrieval mode yourself or let the agent select and combine tools within a step budget.

The artwork is a conceptual illustration, not a real query, retrieval run or confidence measurement. Citations and configurable claim checks help examine the available evidence; they do not guarantee that an answer is correct.

> New to RAG? Start with **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**, which explains the flow and technical terms in simple English.

## The four ways it can find answers

| Retrieval path | Good at | Tech |
|---|---|---|
| **Keyword / "vectorless"** (pages + chunks) | exact names, error codes, IDs | BM25 via tantivy |
| **Vector** (meaning-based) | questions where your words don't appear verbatim | LanceDB + BGE embeddings |
| **Knowledge graph** | "how is X related to Y", multi-hop connections, corpus-wide themes | LLM-extracted entities/relations → SQLite (default) or Neo4j, with Louvain communities + summaries |
| **Your SQL databases** | numbers, records, aggregates | read-only text-to-SQL |

The agent (a ReAct-style loop: think → call tool → read result → repeat) picks tools per question, up to a hard step budget, and must answer with `[S1]`-style citations. Successful answers include a **confidence score** derived from evidence grading and citation coverage (and optionally claim-verification results). It is a heuristic, not a calibrated guarantee.

**Vertical presets** tune the whole stack for a domain — one line in `lightstack.yaml`:

```yaml
vertical: legal      # legal | medical | academic
```

Each preset adjusts chunking and injects domain answer discipline (verbatim clause quoting for legal, population/dosage caveats for medical, author-year attribution for academic).

**Eight retrieval modes** — pick per query with `--mode` / the UI dropdown / the API:

| mode | kind | what it does |
|---|---|---|
| `auto` | agentic | agent plans each hop, selects from the available tools |
| `agentic` | agentic | explicit full multi-hop ReAct loop |
| `hybrid` | direct | BM25 + dense fused via RRF, reranked — fast default |
| `vector` | direct | embeddings only |
| `lexical` | direct | vectorless BM25 only — exact terms/IDs |
| `graph` | direct | entity neighborhood walk |
| `global` | direct | corpus-wide themes from community summaries |
| `sql` | agentic | read-only text-to-SQL + chunk search |

Inspect them any time: `lightstack modes`, `GET /api/modes`, or the UI dropdown.

Three quality layers on top (all research-backed, see docs/ARCHITECTURE.md):

- **Evidence grading (CRAG)** — after every retrieval the system checks whether the results actually look relevant; if not, the agent is told to change strategy instead of forcing an answer from bad evidence.
- **Query decomposition** — compound questions ("compare X and Y") are split into sub-queries, searched in parallel, and fused.
- **Semantic cache** — eligible near-duplicate questions can reuse a previous answer from a vector cache (0.95 similarity; 0.98 when your question sounds uncertain). `--no-cache` bypasses it.

A semantic cache hit is scoped to the current persisted corpus revision, retrieval mode, effective top-k and answer-generation configuration. Older unscoped entries remain on disk but are not reused. Unchanged-file scans keep the revision; changed or forced indexing renews it, and incomplete indexing bypasses cache reuse. Session queries, SQL mode, and newly produced answers using live SQL/web or recalled conversation evidence do not enter the shared answer cache. Both streaming and non-streaming `--no-cache` queries bypass it. A single service coordinates concurrent queries and index mutations; use a single process/writer per root. Failed or pending updates bypass cache reuse. Known embedding provider/model/endpoint changes require a new index or explicit reset and complete reindex, even at the same vector dimension; older unprofiled rows are unverified. Graph evidence is withheld if an incompatible document change makes it stale; the current backend cannot reliably remove all document-owned historical graph relations, so reset and fully rebuild the graph before relying on it. This is not cross-process transactional isolation or a freshness guarantee for external systems.

## Install

```powershell
git clone https://github.com/AnshRoshan/lightstack.git
cd lightstack
uv sync --locked             # core: native parsers, indexes, API, CLI and Studio
```

Use the locked checkout above for development and qualification. Public PyPI's
[`lightstack` project](https://pypi.org/project/lightstack/) is unrelated; installing
by that name (even with a version pin) does not install this repository.

If distributing a local build, install a wheel built from the reviewed checkout
by its explicit file path. The wheel provides the runtime, not the top-level
starter configs, benchmark scripts or project lockfile. A source distribution
(`.tar.gz`) includes those files and [the qualification guide](docs/QUALIFICATION.md).
From the unpacked source archive, run `uv sync --offline --locked --no-dev` for
the locked core dependencies, once the compatible Python interpreter, build
backend and platform dependency artifacts have been provisioned locally. This
does not bundle dependency wheels or model files. An offline configuration does
not make dependency setup offline.

To verify the contents of a source distribution without installing or extracting it, run this
from the checkout (the build backend must already be cached for the offline build):

```sh
uv build --offline --sdist --out-dir dist
python scripts/check_sdist_contents.py dist/lightstack-0.1.0.tar.gz
```

Core does not install PyTorch, CUDA wheels, sentence-transformers or Docling. Add only the capabilities you need:

| Extra | Adds |
|---|---|
| `local` | in-process sentence-transformer embeddings and cross-encoder reranking |
| `office` | lightweight native Word and PowerPoint body-text extraction (no Torch/CUDA) |
| `documents` | optional Docling image conversion; does not enable OCR for native PDFs |
| `neo4j` | driver for the optional Neo4j graph backend; SQLite is built in |
| `all` | all four runtime extras (not developer tools) |

For example, `uv sync --locked --extra local --extra documents` selects both model and document runtimes. Include every desired extra when re-syncing; `uv sync` otherwise removes unselected extras. The `local` and `documents` extras can still pull large PyTorch/CUDA dependencies on Linux; model and parser resources are separate from installation.

Pick a mode in `lightstack.yaml` (copy from `config.example.yaml`):

- `local` — run `uv sync --locked --extra local` for the default in-process model configuration, or use the core-only configuration below. Answers use [Ollama](https://ollama.com) by default. Set `mode: local` explicitly before offline use.
- `hybrid` — the default configuration uses local embeddings/reranking (`--extra local`) and can send answer context to a configured cloud LLM (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`).
- `cloud` — model calls use external APIs; indexing stays local. The default cloud model configuration uses the core install.

For **core-only local operation**, point both model clients at your local Ollama server and explicitly disable in-process reranking. Replace the model names with ones already installed in Ollama and keep the endpoint on your machine:

```yaml
mode: local
runtime:
  offline: true
embedding:
  provider: openai-compatible
  base_url: http://127.0.0.1:11434/v1
  model: your-installed-embedding-model
  api_key_env: LIGHTSTACK_LOCAL_EMBEDDING_KEY
llm:
  provider: ollama
  base_url: http://127.0.0.1:11434/v1
  model: your-installed-chat-model
rerank:
  provider: none
```

Any OpenAI-compatible server (vLLM, LM Studio, Ollama `/v1`) works via `llm.base_url`.

## Use

This is v0.1.0 development source, not a published PyPI package. Run commands from the synchronized checkout with `.venv` activated, or prefix each `lightstack` command with `uv run --no-sync`.

```powershell
lightstack index ./docs --no-graph       # ordinary lexical/vector indexing, no answering LLM
lightstack index ./docs --graph          # explicitly request GraphRAG extraction (uses the LLM)
lightstack index ./docs --enrich        # + LLM context sentences per chunk (better recall)
lightstack crawl https://example.com    # index a website (same-domain, robots-aware)

lightstack query "How does hybrid retrieval fuse results?"
lightstack query "error CODE-4212 meaning" --mode lexical --no-cache
lightstack query "and its rate limits?" --session demo   # follow-up memory: 'its' resolves
lightstack watch ./docs                                  # re-index on change
lightstack bench --docs 50                               # throughput/latency/recall self-benchmark
lightstack serve                        # web console at http://127.0.0.1:8000
lightstack sessions                     # list conversation sessions
lightstack forget demo                  # forget a session's memory
lightstack modes                        # the 8-mode catalog
lightstack status                       # what's indexed
lightstack compare old.md new.md       # exact bounded local text comparison (no model)
lightstack eval my_golden.yaml          # measure hit-rate / MRR / faithfulness
```

The bundled Studio (`lightstack serve`) lets you index folders, explicitly crawl trusted sites, switch modes, chat and inspect evidence, without the CLI. A standalone overview site lives in `website/index.html` (open it directly in a browser; the artwork is local, with optional web fonts and a demo that can connect to your local server).

Register a database for the SQL tool (SQLite or PostgreSQL only; use dedicated read-only credentials and least privilege). The agent can inspect a bounded schema and run bounded read-only queries; at most 200 result rows are returned. PostgreSQL integration still needs live local qualification.

```powershell
lightstack db analytics "sqlite:///D:/data/analytics.db"
```

## Document provenance and comparison

Native PDF page text, complete bounded UTF-8 CSV records (header included in record numbering), native Word heading sections, PowerPoint slides, and cached XLSX cell ranges preserve one-based physical or logical source coordinates through lexical/vector/graph retrieval, citations, Studio and golden evaluation. Legacy sources explicitly remain file-level only. The local comparison command reads two explicit bounded UTF-8 regular files, returns exact hashes and line ranges, and does not invoke a model or index. It is not a version archive.

Install the Office extra with `uv sync --locked --extra office`. Word uses observed unique logical heading paths, never invented page numbers; preambles and ambiguous headings stay file-level. PowerPoint uses physical presentation order, not slide filenames. Body text and native tables are supported; drawings, dynamic fields, notes, revisions and other detected unsupported content are flagged as partial. Shape order is not a guarantee of visual reading order. No Office OCR is performed.

The local table arithmetic command reads an explicit CSV/XLSX file and returns exact decimal or rational results, source identity and participating locations, without a model or database:

```powershell
lightstack table-stat ./sales.xlsx --sheet Sales --range A1:D20 --column Revenue --operation SUM
```

Operations: COUNT, SUM, MIN, MAX, AVG. Blank cells are not zero. Formula cells (even cached), ambiguous/unsafe numeric values and incompatible declared units are rejected. For XLSX, this includes intersections with declared array, shared and data-table formula ranges, even when the formula starts outside the selection. Unsupported or ambiguous formula-range metadata is refused; this is not a formula engine and does not infer undeclared ranges. Unit assertions apply only to the selected rectangle; no currency conversion is performed. This is a CLI capability, not an automatic agent tool.

The Studio citation inspector retains an answer-scoped, immutable indexed excerpt (128 turns / 2 MiB / 30 min per process) for eligible queries. Historical [S1] references are bound to their original answer; changed committed corpora, expiration or reset make inspection unavailable. Original files are not reopened or checked for external edits. No arbitrary path reads, model calls or persistent evidence-snapshot storage are involved.

For local index diagnosis, run `lightstack index-doctor --root .lightstack` while writers are stopped. It checks bounded manifest, marker and existing index identities/counts, reports healthy/dirty/unknown, and makes no repairs or source/model calls. Healthy means the scoped structural checks passed. Where validated native PDF, selective OCR PDF, or native PowerPoint extraction metadata is present, `physical_coverage` compares observed stored lexical page/slide membership with exact physical ordinals minus recorded residual textless locations. Known divergence is dirty; ambiguous supported metadata or unknown locators is unknown. Legacy, Word and other unqualified formats remain nested coverage unknown without failing unrelated structural checks. This is not source/semantic extraction completeness, graph-row, vector-value, source-freshness, or concurrent-writer verification.

If citations appear inconsistent between keyword and vector results, stop writers and run
`lightstack index-doctor --root .lightstack --verify-chunk-evidence`. This optional read-only
check pairs chunk IDs and document IDs, and compares the exact stored title, source label,
text and serialized locator metadata in Tantivy and LanceDB. It reports only counts:
a differing field makes the result dirty, and an unstable, ambiguous or incomplete scan
cannot report a match. The default check still reads only identities and structural metadata
from the vector store. Input limits are 512 KiB per compared field and 64 MiB total across
both projections, in addition to the existing row limits; these are not peak memory bounds.
Neither mode reads the original files or verifies the numeric embeddings, that a locator is
correct in the original document, or that both stores could not contain the same wrong text.


Local logical backup (v1): stop every index writer and close other indexing sessions, then run `lightstack index-backup --root .lightstack --writers-stopped ../my-index-backup.zip`; verify it with `lightstack index-backup-verify ../my-index-backup.zip`. This bounded export (128 MiB payload, 10,000 rows per store) includes only current committed legacy-profile lexical/vector evidence and the committed manifest. Graph data, Unicode/table lexical profiles, dirty/unverified roots, and newer manifest fields outside v1 (including source-byte receipts and cross-reference certificates) are refused. It does not copy historical storage fragments, raw configuration, conversations, model files or derived caches. The unencrypted ZIP still contains sensitive indexed text, vectors and source references: keep it in a protected local location. For modern receipt-bound archives, use `--version 2` explicitly: v2 supports known legacy/Unicode NFC lexical profiles and validates any present source-byte receipts and exact certified raw Markdown link metadata against the indexed records. It refuses table profiles and graph evidence, and excludes jobs, caches and ANN derivatives. Raw logical rows and float32 values are retained; known NFC derived fields are rebuilt deterministically, not arbitrary postings or scores. Neither version proves source authenticity or freshness. A second observation checks that the logical contents and publication marker stayed stable; stopping writers is an operator precondition, not an OS lock. Verification checks internal hashes and structure (not authenticity, source freshness, or restorability). The backup destination must not exist and its filesystem must support atomic hardlinks.

Restore a verified v1/v2 archive locally with `lightstack index-backup-restore ../my-index-backup.zip ../restored-index --writers-stopped`. The destination must not exist, even if empty; symlinked and overlapping index/source paths are refused. Restore rebuilds the supported recorded lexical profile (v1 is legacy) and vector table from exact logical rows, verifies every reconstructed row and vector, and only then publishes a fresh ready marker. An interrupted restore remains a separate dirty or empty directory for inspection; no automatic repair or deletion occurs. No files are read from the original source paths, and no provider, graph, or network operation is performed. The active index/configuration is never switched: explicitly configure the separate restored root and matching embedding and reported lexical profile after inspection. There is no upload operation for backups and no authenticity or source-freshness guarantee.


Optional `embedding.reuse_enabled: true` stores a bounded local SQLite cache keyed by exact embedding input, declared embedding profile and vector dimension. It is ingestion-only, validates finite vectors, and stores derived vector values but not raw text. Reset if model weights change under an unchanged model alias; this is not artifact attestation. Resetting the index removes this cache. In an actual local 100-page synthetic PDF fixture with a deterministic non-semantic embedding provider, editing one page reduced embedding inputs from 100 to 1. All persisted vector bytes and 36 query/mode rank-and-locator comparisons matched a full fresh rebuild; this measures reuse correctness, not real-model speed.

`index.lexical_profile: unicode-nfc-v1` is an opt-in combining-mark-aware lexical analyzer with NFC derived searchable fields. Raw text and exact identifier lookup remain unchanged. A mismatched persisted schema requires explicit reset/reindex; the default remains `legacy-v1`. This is not universal multilingual segmentation (CJK/Thai dictionary segmentation remains unqualified). The separate opt-in `unicode-table-v1` profile additionally indexes observed XLSX sheet names and low-boost header ranking hints. CSV uses a documented first complete unique textual record convention; XLSX requires an explicitly declared table and matching observed header cells. Raw row evidence and exact locators are unchanged; a header-only hit is a ranking hint, not proof of column meaning. Cite the actual header separately. Ambiguous/mixed rows receive no table header context.

Optional `rerank.max_candidates` (2–1000) limits the expensive ranked prefix per invocation, not an entire agent turn; preserves the original tail and exact original ranking on degradation. `agent.diverse_evidence: true` uses bounded, rank-only selection to deprioritize provably redundant evidence at the same observed locator while preserving distinct passages. Both are opt-in quality/latency tradeoffs.

Studio file staging is disabled by default. Enable `server.uploads_enabled` with strict offline runtime policy for explicit file selection/drop, stage, then index approval. Upload limits are configurable. A private, exclusive staging directory is cleaned on normal shutdown; after a crash the operator must stop all servers and inspect/clear the managed staging area before enabling uploads again. Duplicate exact bytes and filename share indexed identity; changed bytes are separate indexed documents. The initial upload path does not perform graph extraction or enrichment.

## Compare retrieval profiles locally

Run a paired retrieval-only matrix over one **unchanged, healthy, ready index**. Stop all writers first and configure `mode: local` plus `runtime.offline: true`. The experiment file uses opaque unique case IDs and exact indexed chunk/document identities (an optional structured locator can further qualify an expected passage):

```yaml
cases:
  - id: case_001
    question: "your local test question"
    expected:
      - doc_id: exact-indexed-document-id
        chunk_id: exact-indexed-chunk-id
        # locator: {kind: page, page: 2}
```

```powershell
# Compare two lexical profiles without loading any model:
lightstack retrieval-experiment ./experiment.yaml --profile lexical --profile lexical_diverse --baseline lexical --writers-stopped

# All seven retrieval variants require a preprovisioned in-process local embedding model:
lightstack retrieval-experiment ./experiment.yaml --writers-stopped
```

The persisted lexical profile may be `legacy-v1`, `unicode-nfc-v1`, or `unicode-table-v1`; all variants use the same qualified index configuration. The default report is aggregate JSON only: hit-rate, first relevant reciprocal rank, all-labeled-evidence recall, all-evidence success, paired quality deltas against the declared baseline and separate p50/p95 latency observations. It contains no case IDs, prompts, evidence IDs, source paths, snippets or source hashes. Up to 64 cases, 32 expected identities per case and a cutoff of 64 are supported; stale labels, invalid profiles, changed revisions or degraded/incomplete runs fail instead of producing selectively reported scores. Lexical-only variants do not access embeddings; dense variants accept only offline in-process embeddings (no remote or local API calls). There is no answer generation, judge, reranking or automated quality claim. Timings are mixed warm/cold observations, not a speed guarantee.

## Score multi-evidence golden annotations

The separate local `score-evidence` command reads one explicit, bounded JSON annotation bundle (up to 2 MiB). It scores supplied labels and observations without opening an index, retrieving documents, generating answers, contacting a model, or invoking a judge. The existing `lightstack eval` golden format is unchanged.

```powershell
lightstack score-evidence ./tests/fixtures/multi_evidence_v1.json
```

The bundled example contains 30 fictional owned annotated cases; a real evaluation requires your own labeled expectations and observed retrieval/citation/outcome records. Use `dataset.schema: lightstack-multi-evidence/v1`, `dataset.cases`, and an exactly corresponding `observations` list. A case has a unique opaque `id`, `question`, explicit `no_answer`, required evidence `groups` (each with an `id` and `any_of` alternatives) and optional `claims` labels. Evidence alternatives use exact `scope: source` with a source identity or `scope: chunk` with both document and chunk IDs. Optional canonical `locator` qualifies the identity. Each observation has the matching `id`, ordered `retrieved`, `citations`, explicit `outcome` (`answered`, `abstained`, `failed`, or `unscored`) and optionally populated `claim_states` mapping. See the fixture for the exact JSON structure.

Each distinct observed passage can satisfy at most one required group. Requirement recall and MRR use the number of scored required groups; unknown identity-scope groups are counted separately. All-required recall uses cases whose complete coverage is determinable (including definite failures). An expected exact locator that is absent or wrong on an otherwise comparable source/chunk is a **miss**, not a match; when an observation lacks the source or chunk identity needed to compare its label at all, that label may remain unscored. Citation precision uses only comparable citations, with unscored citations counted separately. Abstention accuracy uses explicitly answered/abstained no-answer cases; failed/unscored outcomes are not silently scored. Missing claim annotations stay unscored, and structural evidence coverage is not semantic correctness. The default JSON report contains only counts, aggregate metrics and diagnosis categories, never query text, case/evidence IDs, source paths, citation snippets or raw claims.

Explicit metadata filters are available for lexical, vector or hybrid retrieval only. Select exact indexed document IDs and optionally a validated observed location range in Studio. The scoped query is stateless and bypasses shared answer/evidence caches; partial or inconsistent native prefilter scope is refused instead of silently post-filtering a top-k. These are retrieval predicates, not authorization/ACLs.

`agent.batch_probe_embeddings: true` batches validated decomposed retrieval probes before worker execution, preserving the existing independent lexical paths and fusion. Invalid attempted batches degrade to lexical-only without retrying each embedding; evidence is marked degraded. `agent.hierarchical_context: true` (direct lexical/vector/hybrid only) requires a configured prompt budget and stable ready generation. It adds separately labeled, exactly verified indexed neighbor/parent context only after ranked evidence and history fit, with bounded claims/bytes. Exact identifiers, filtered queries, degraded or unstable corpora bypass expansion. No agent-tool expansion or inferred parent location.

Opt-in `agent.query_expansion: true` accepts at most two strictly additive variants from the existing auto classifier response for eligible stateless hybrid/vector retrieval. Original ranked evidence is protected and variant-only citations cannot authorize an answer; accepted variants bypass shared caches and use no extra reranker calls. This is exploratory lexical anchoring, not semantic equivalence. Literal, scoped, history, dirty, and degraded routes bypass expansion.

Opt-in `agent.requirement_ledger: true` records exact planned probes, failed/degraded retrieval and only the actually delivered citation associations for that tool observation. Grading and prompt-budget trimming remove withheld associations. Coverage means retrieval-hit coverage, not semantic entailment; operational progress exposes aggregate counts only.

For staged uploads, the explicit Preview action runs only the local parser and chunker and shows bounded actual samples, counts, and extraction gaps. Optional preview binding rechecks exact staged bytes/profile and normalized extraction/chunk projection before indexing; changed receipts are refused before index mutation. A preview is not a guarantee that embeddings or indexing will succeed, and no automatic indexing occurs. Preview output limits are not peak-memory limits.

The local `source-reconcile ./documents --root .lightstack --writers-stopped` command is a dry run only. Select one bounded source folder (outside the managed index) and stop all index writers; it safely scans regular file bytes and compares SHA-256/length against committed byte receipts. Legacy extracted hashes are not byte identity and are reported unknown. To capture exact byte receipts for future file ingests, explicitly enable `index.capture_source_receipts: true`. A private ephemeral read-only copy with the original filename is parsed and verified; exact byte SHA/length are committed with that parsed snapshot, not presumed current forever. Reingestion without capture removes the old receipt instead of claiming stale identity. This optional POSIX path adds local temporary I/O and is not qualified on Windows. Missing, new and equal-byte candidates never trigger moves, merges or deletion. The report includes sensitive paths and hashes; keep it local. POSIX descriptor-relative nofollow scanning is currently qualified; unsupported platforms refuse rather than downgrade. Directory/file checks are not OS-wide snapshot isolation; device-crossing checks do not establish same-device mount isolation.

Exact exhaustive L2 retrieval remains the default. The optional local ANN profile uses an explicitly built and qualified IVF_FLAT derivative; filtered, stale or unqualified queries use exact retrieval. See [configuration and limits](docs/ANN.md) and [measured synthetic native-index benchmark](docs/ANN-BENCHMARK.md). Native index timings are not end-to-end service latency.

An interrupted ingestion can leave lexical and vector stores at different stages. All corpus-dependent query modes now refuse an explicit dirty/invalid publication, pending/retired or malformed bounded journal, or native store artifacts without their manifest, before invoking a model or retrieval. Empty and well-formed legacy roots without a marker retain compatibility, not a new ready-generation guarantee. Use status/index-doctor or `lightstack index-recovery-plan --root .lightstack --writers-stopped` for bounded read-only recommendations, and explicit source retry or a separate rebuild; no automatic repair, reset, or marker flip. Admission also refuses ambiguous or malformed writer journals before initializing models or mutating native stores; a failed native clear retains the original journal and dirty marker. This gate relies on a single owning service and does not provide inter-process or power-loss transactional isolation.

Optional `server.source_inventory_enabled: true` exposes an authenticated, manual-refresh Studio source picker built only from the committed ready manifest. It displays validated opaque document IDs, sanitized name/title, declared counts and extraction/receipt status, never raw source paths or digests; selecting a document ID creates no query and does not broaden existing filters. This is a retrieval convenience, not an ACL or source-freshness proof.

The citation inspector can explicitly download a bounded local JSON evidence packet for selected same-turn recorded excerpts. The packet contains only selected exact ref/locator/snippet and redacted source display, a recorded revision/profile fingerprint and a canonical integrity SHA-256. It does not contain the answer, original files, or live inspector capability. Recorded excerpts may themselves contain sensitive text: review before sharing. The SHA detects modification, not signer/original-file authenticity; expired or unavailable scopes cannot export.

For aggregate operational diagnostics, explicitly pass `lightstack query "..." --receipt` or SDK `record_receipt=True`; inspect with `lightstack receipts --root .lightstack`. See [operational receipts](docs/OPERATIONAL-RECEIPTS.md). Existing raw trace behavior is separate; set `generation.trace_enabled: false` if you want only opt-in aggregate receipts.

For authored links, opt in to `index.capture_source_receipts`, `index.capture_cross_references` and `agent.author_linked_context`, then explicitly reingest. Only small local UTF-8 Markdown that is byte-for-byte identical to one complete indexed chunk can qualify. Resolve literal authored links/anchors to exact current certified indexed rows, within spare prompt budget, without opening files or fetching URLs. Unqualified/normalized/split/ambiguous documents remain unavailable, no inferred anchor slug or section location; linked material alone never substitutes for ranked source evidence. This is narrow, optional direct retrieval, not a universal document graph.

Use `lightstack indexed-table-stat DOC_ID --revision ready:<revision> --column Amount --operation SUM` for deterministic local CSV/XLSX arithmetic from the exact current source-byte receipt. Both native stores must agree on the exact selected located chunk membership. Captured bytes must match; no source fallback, model call or index mutation. This does not prove every participating cell was indexed.

`lightstack index-remove-preview DOC_ID --writers-stopped` is read-only and reports explicit blockers, current membership and future removal prerequisites; optional `--expected-revision` binds the requested generation. It does not delete or authorize removal, inspect the original file or promise privacy erasure. See [removal preview and recovery prerequisites](docs/INDEXED-REMOVAL.md).

Use `lightstack lookup-quote DOC_ID "literal phrase" --revision ready:<revision> --kind chunk` for exact Unicode code-point spans within one selected, current indexed document. Choose chunk or page records explicitly; every overlapping match within the complete bounded stored scope is returned, or the command refuses. It never opens original files, calls a model, normalizes text, joins records or proves original source completeness. Offsets refer to stored record bodies, which can overlap or be truncated.

Studio: enable `server.quote_lookup_enabled` and `server.source_inventory_enabled` **and** configure a bearer token on a trusted local instance. Refresh the indexed source picker, select a document, then enter the literal quote and select its record kind. The authenticated `POST /api/quotes/lookup` requires `document_id`, the selected inventory's `ready_revision`, `quote` and `record_kind`. It returns stored-record IDs, locator and half-open Unicode codepoint spans, never surrounding text or the source path. A stale, dirty, unprovable or over-budget scan refuses rather than returning partial or broadened results. Treat the token as permission to check any known indexed document, not a per-document ACL; locator labels can contain sensitive document text.

Studio optionally supports an explicitly activated exact collection version for direct queries and a separate read-only recorded local ingestion job view. Both default off, require configured bearer authentication even on loopback, and use manual refresh without automatic queries, mutation, or polling. See [collections](docs/COLLECTIONS.md) and [ingestion jobs](docs/INGESTION-JOBS.md).

For explicit version comparisons, `lightstack revision-pin DOC_ID --root .lightstack --writers-stopped` emits metadata-only current committed byte proof. Retain the old artifact and pin yourself; after reingest, `lightstack compare-pinned old.txt new.txt --old-pin old-pin.json --new-pin new-pin.json` verifies both exact byte identities and computes bounded deterministic plain UTF-8 line changes. No automatic copy/archive or timestamp inference. With an explicit local version-family JSON declaring nonoverlapping ISO effective intervals and separately retained/indexed versions, `lightstack query-as-of family.json 2024-05-01 "question" --mode lexical` selects one receipt-bound current indexed version and runs strict offline direct retrieval with no cache, session, trace, or broader route. Missing/gap/stale version evidence is unavailable, not inferred history. See [version-family format and pinned comparison examples](docs/VERSION-FAMILIES.md).

Full-answer evidence packets are optional twice: explicitly record this turn's accepted bounded final answer, then explicitly include it when exporting. All recorded citations must be selected and every answer reference bound; otherwise omit the entire answer and label the output incomplete. Excerpt-only remains default. No persistent answer storage is added by packet export.

SDK nonstream and CLI query failures now report failure rather than returning an empty successful answer or exit zero. Clarifications remain explicit questions, not completed answers. Browser query requests reject unsupported scope fields rather than silently widening retrieval.

## Run the tests

```powershell
uv sync --locked --extra dev --extra office
uv run --no-sync pytest tests/ -q     # core and native Office tests; no model downloads
```

Covers: chunker, parsers, crawler extraction, lexical store, vector store, graph store round-trips, entity extraction + caching, communities, graph search, agent loop (tool calls, streaming, step budget, error surfacing), tool executor + citation registry, evidence grader, query decomposition, semantic cache (hit/miss/uncertainty/mode-scoping), config resolution, enricher caching, full ingestion pipeline (index → skip unchanged → re-index on change → reset), web API (status, SSE query stream, indexing endpoint, UI serving).

## Offline operation and local Studio

For asymmetric retrieval models, see [explicit local query/document encodings](docs/EMBEDDING-ROLES.md). The existing symmetric encoding is still the default.

For a local-first starter with no cloud fallback and no required local model Python extras, copy `config.offline.example.yaml` to a new local configuration and replace both model names with exact IDs already provisioned on your trusted loopback server. No model pull, endpoint probe or runtime qualification is performed by the starter. The general `config.example.yaml` retains its hybrid-mode example.

Local mode uses local embeddings and an Ollama model. Explicit `runtime.offline: true` requires `mode: local`: model endpoints must be explicit loopback URLs, configured local models must be pre-provisioned trusted directories with configuration, tokenizer and safetensors artifacts, and cloud providers, remote databases/graph, web crawling, agent URL fetch and Docling conversion are refused. Use `lightstack runtime-doctor` to inspect configured static readiness without loading models or probing endpoints. Model endpoint readiness and model execution are not proven by static artifact checks. This application policy is not an operating-system network firewall; run a trusted local model server. Native Office is available with the optional lightweight extra. Pre-provision resources before disconnecting. LightStack does not automatically fetch the tiktoken vocabulary: if the exact local cl100k_base vocabulary is absent or invalid, token budgeting uses a conservative UTF-8 byte upper bound. Set `LIGHTSTACK_TOKENIZER_FILE` to an existing correct local vocabulary file if you want exact cl100k token counts. Changing tokenizer or embedding profiles can require re-indexing. Outside strict offline policy, cloud/hybrid modes, explicit website crawl, or a remote database can make authorized network requests; they are not offline operation. Never expose a tokenless service behind a proxy that rewrites the peer or Host to loopback.

For explicit local visual evidence, run `lightstack inspect-pdf-layout ./scan.pdf 1` on one textless physical PDF page. It captures the selected file bytes and reports observed Tesseract word boxes in exact raster pixels, not PDF coordinates or certified reading order. Native text pages are not OCRed. This inspection does not modify the index or establish semantic OCR accuracy; output may contain sensitive recognized text.

For a native text layer, opt in with `lightstack inspect-pdf-layout ./report.pdf 2 --native-text-boxes`. The report distinguishes PDFium's unrotated canvas character boxes from OCR raster word boxes, with the physical page, crop/media intersection, and observed display rotation. This is an observation of PDF text objects, not a visibility check or an inferred table, reading order, or index alignment. Generated separators and whitespace are excluded; unlocated characters are counted, never assigned a guessed or clipped box. Pages beyond the inspection cap are omitted. Use only on explicitly selected files: the local JSON can include their text.

Run `lightstack score-citation-fidelity ./tests/fixtures/citation_fidelity_v1.json` to audit literal excerpts against independently supplied extracted spans. See [citation fidelity](docs/CITATION-FIDELITY.md); unsupported and unlabeled locations are distinct from scored mismatches, and semantic accuracy is not inferred. For a local capability and verification checklist, see [qualification and feature map](docs/QUALIFICATION.md), including `python -m lightstack.qualification --config lightstack.yaml --synthetic`. No real model/browser run is implied by static or synthetic checks.

Local queries return a terminal answer and checked citation references; unqualified model drafts, raw tool arguments and raw results are not streamed as progress. Verification may withhold an answer when claims have insufficient evidence. Confidence is a heuristic, not a probability or a correctness guarantee. Native text PDFs preserve physical page numbers, CSV indexes complete bounded logical records, and XLSX uses cached cell values with exact sheet/row/cell ranges. Word and PowerPoint use observed section and slide locators, with known extraction gaps shown. Native textless PDF pages are reported explicitly. Opt-in `ocr.enabled: true` uses a locally installed Tesseract and explicitly provisioned language data only on pages without native text. Pixel/page/document budgets bound work; a per-page subprocess timeout does not preempt synchronous native PDFium rendering. OCR text preserves physical page identity, and attempted/recovered/empty/failed/omitted outcomes are distinct. A recovery is not a correctness or empty-page guarantee; layout and real-world OCR accuracy remain unqualified. No page or coordinate is guessed from a filename or snippet.

Optional `llm.context_window_tokens` estimates a total request budget for LLM calls, including serialized messages, tool schemas, and the actual completion reserve requested by each call. Main agent and direct synthesis selection still withholds complete evidence rows and history turns before sending oversized requests; the provider boundary also guards auxiliary calls such as classification, grading, verification and enrichment. Requests that exceed the estimate are refused before delegation (auxiliary callers may then use their existing fallback or abstention behavior). The conservative UTF-8 envelope estimate is not an authoritative provider tokenizer/template measurement or a live context-window qualification.

## Deploy with Docker (local only by default)

```bash
# Set a unique local bearer token before starting the container.
# Supply your own secret with LIGHTSTACK_AUTH_TOKEN in your environment.
docker compose up --build  # Studio on http://127.0.0.1:8000
# Or opt into an image with selected extras:
docker compose build --build-arg LIGHTSTACK_EXTRAS="local documents" lightstack
docker compose up --no-build
```

The default image contains the core runtime only. Mount your edited configuration at `/app/lightstack.yaml` (read-only) in a Compose override before indexing or querying. Model endpoints must be reachable from inside the container; the container's `127.0.0.1` is not the host. To use the bundled Neo4j service, include `neo4j` in `LIGHTSTACK_EXTRAS`, set a unique `NEO4J_PASSWORD`, set `graph.backend: neo4j` and `graph.uri: bolt://neo4j:7687` in the mounted configuration, then use `docker compose --profile neo4j up --no-build`.

Compose publishes ports to loopback only. A configured bearer is required for operational endpoints even on loopback. A token is mandatory for remote, container, and reverse-proxy use; use TLS for remote access. Same-origin Studio needs no CORS configuration. If you explicitly intend to allow another browser origin, set its exact origin in `server.cors_origins` and authenticate every operational request. The optional hosted website does not get automatic access to the local server. Website crawling is an explicit network operation for a trusted operator, not a hardened general-purpose fetch proxy.

## Project layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a guided tour of every file and both pipelines (document-in, question-out).

## Roadmap

- Knowledge-strip refinement of retrieved context (CRAG §4.4)
- Per-hop evaluation in the harness (attribute failures to agent steps)
- Late chunking / ColBERT-style multi-vector scoring
