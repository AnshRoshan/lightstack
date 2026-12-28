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
uv sync                      # everything: docling, lancedb, tantivy, embeddings
uv sync --extra neo4j        # only if you want Neo4j instead of the built-in graph
```

Pick a mode in `lightstack.yaml` (copy from `config.example.yaml`):

- `local` — can run offline after model setup. Needs [Ollama](https://ollama.com) running for the answering LLM.
- `hybrid` — local search/indexing, cloud LLM for answers (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`). Best quality/cost balance.
- `cloud` — everything via API.

Any OpenAI-compatible server (vLLM, LM Studio, Ollama `/v1`) works via `llm.base_url`.

## Use

This is v0.1.0 development source, not a published PyPI package. Run commands from a cloned and synchronized checkout.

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

Native PDF page text, complete bounded UTF-8 CSV records (header included in record numbering), and cached XLSX cell ranges preserve one-based physical or logical source coordinates through lexical/vector/graph retrieval, citations, Studio and golden evaluation. Legacy sources explicitly remain file-level only. The local comparison command reads two explicit bounded UTF-8 regular files, returns exact hashes and line ranges, and does not invoke a model or index. It is not a version archive.

## Run the tests

```powershell
uv sync --extra dev
uv run pytest tests/ -q     # run the current hermetic test suite
```

Covers: chunker, parsers, crawler extraction, lexical store, vector store, graph store round-trips, entity extraction + caching, communities, graph search, agent loop (tool calls, streaming, step budget, error surfacing), tool executor + citation registry, evidence grader, query decomposition, semantic cache (hit/miss/uncertainty/mode-scoping), config resolution, enricher caching, full ingestion pipeline (index → skip unchanged → re-index on change → reset), web API (status, SSE query stream, indexing endpoint, UI serving).

## Offline operation and local Studio

Local mode uses local embeddings and an Ollama model. Pre-provision the model weights, OCR/parser resources and optional tokenizer vocabulary yourself before going offline; document conversion or local model libraries can otherwise require initial setup. LightStack does not automatically fetch the tiktoken vocabulary: if the exact local cl100k_base vocabulary is absent or invalid, token budgeting uses a conservative UTF-8 byte upper bound. Set `LIGHTSTACK_TOKENIZER_FILE` to an existing correct local vocabulary file if you want exact cl100k token counts. Changing tokenizer or embedding profiles can require re-indexing. Cloud/hybrid modes, explicit website crawl, or a remote database can make authorized network requests; they are not offline operation. Never expose a tokenless service behind a proxy that rewrites the peer or Host to loopback.

Local queries return a terminal answer and checked citation references; unqualified model drafts, raw tool arguments and raw results are not streamed as progress. Verification may withhold an answer when claims have insufficient evidence. Confidence is a heuristic, not a probability or a correctness guarantee. Native text PDFs preserve physical page numbers, CSV indexes complete bounded logical records, and XLSX uses cached cell values with exact sheet/row/cell ranges. Textless PDF pages are reported explicitly; OCR, layout-aware parsing and real-world extraction accuracy still need qualification. No page or coordinate is guessed from a filename or snippet.

## Deploy with Docker (local only by default)

```bash
# Set a unique local bearer token before starting the container.
# Supply your own secret with LIGHTSTACK_AUTH_TOKEN in your environment.
docker compose up --build  # Studio on http://127.0.0.1:8000
# For the optional Neo4j profile, also set a unique NEO4J_PASSWORD,
# configure graph.backend and graph.uri, and use the same password in LightStack.
docker compose --profile neo4j up
```

Compose publishes ports to loopback only. A configured bearer is required for operational endpoints even on loopback. A token is mandatory for remote, container, and reverse-proxy use; use TLS for remote access. Same-origin Studio needs no CORS configuration. If you explicitly intend to allow another browser origin, set its exact origin in `server.cors_origins` and authenticate every operational request. The optional hosted website does not get automatic access to the local server. Website crawling is an explicit network operation for a trusted operator, not a hardened general-purpose fetch proxy.

## Project layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a guided tour of every file and both pipelines (document-in, question-out).

## Roadmap

- Knowledge-strip refinement of retrieved context (CRAG §4.4)
- Per-hop evaluation in the harness (attribute failures to agent steps)
- Late chunking / ColBERT-style multi-vector scoring
