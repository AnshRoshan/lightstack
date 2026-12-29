# Local acceptance and feature map

LightStack's native source-level checks, independently labeled fixed fixtures, and actual runtime acceptance are different evidence. A passing test suite is not a claim that a particular LLM, model artifact, browser, OS, document layout, or private workload is production-qualified. The checks below do not require hosted CI or cloud services. Use a pre-provisioned checkout/environment; do not download models or browser bundles as part of a test.

For issue-by-issue implementation evidence and remaining work, see the dated [issue coverage map](ISSUE-COVERAGE.md). It is not an issue closure or release-readiness decision.

## 1. Explicit offline preflight

From an already installed environment, select your local configuration explicitly: For a loopback-only starter, use `config.offline.example.yaml` with the exact model IDs already provisioned locally; the general example is hybrid and intentionally fails the strict offline preflight. The starter itself is not a runtime or network-isolation guarantee.

```sh
python -m lightstack.qualification --config lightstack.yaml
python -m lightstack.qualification --config lightstack.yaml --synthetic
```

Neither command contacts a provider endpoint, runs a browser, or reads your index. The first only checks strict offline policy, module discovery, configured model artifacts, known executable names on PATH, and optionally nonempty OCR language data in an explicitly set `TESSDATA_PREFIX`. It does not import or load model weights, execute the OCR binary, scan browser cache directories, determine GPU suitability, prove the native runtime loads, or establish network isolation. A locally installed browser outside PATH may not be detected. A missing browser or optional Office package is listed, not treated as a blocker to core native operation. Configured OCR with a missing executable or missing explicit language-data path is blocked. The report omits credentials, configured endpoints, and filesystem paths. The existing `lightstack runtime-doctor` provides a narrower provider-focused inspection.

The optional second command also creates an owned disposable synthetic corpus and actually runs the native CSV/XLSX parser, ingestion pipeline, LanceDB/Tantivy persistence, exact lexical page/chunk retrieval, a negative query, and index doctor. It uses 20 independently specified exact source/row labels across distinct fictional inventory and expense-approval tables. It reports top-1 exact-location matches, not semantic RAG quality; real embedding/reranking/LLM providers are not used (fixed test vectors, lexical retrieval only). No user documents participate. Both example commands return nonzero on a blocked static preflight, and the second also returns nonzero if any synthetic check fails. Preflight-only still means **unverified runtime**; successful synthetic execution does not turn that status into production readiness.

## 2. Reusable independent source-level checks

Run these from the checkout with installed development dependencies (`office` extra for the Office cases; local Tesseract/language data for the explicit OCR fixture). `python -m pytest` in the installed environment avoids a package synchronization/download. Optional-runtime skips are not passed tests; review the skip reasons.

```sh
python -m pytest -q -ra tests/
node tests/web_ui_console.cjs
# Optional real loopback HTTP journey (no model, no browser):
python tests/studio_live_http.py
ruff check src tests scripts/bench_native_pdf.py scripts/bench_ann_native.py
```

For focused work, start with the smallest owning area below and then run the relevant cross-boundary tests before merging. The final full suite should be repeated in the intended target environment. Test commands below are independent of implementation instructions and reuse actual disposable local indexes where relevant.

| Area | Main implementation surfaces | Focused test files (under `tests/`) | Actual local qualification still required |
|---|---|---|---|
| Native document parsing / exact locations | `ingestion/parsers.py`, `native_office.py`, `pdf_ocr.py`, `chunker.py`, `provenance.py` | `test_precise_ingestion_locations.py`, `test_native_office.py`, `test_pdf_ocr_parser.py`, `test_provenance_service.py` | Representative real scanned/layout-heavy PDFs, mixed languages, actual Office files; measure exact observed locations and known unsupported content. |
| Local artifact policy / prompt bounds | `runtime_policy.py`, `providers/`, `prompt_budget.py` | `test_qualification.py`, `test_offline_runtime_policy.py`, `test_offline_tokenizer.py`, `test_prompt_budget.py`, `test_provider_prompt_budget.py` | Actual trusted embedding/reranking/LLM model initialization, context boundary, no network outside the operator-approved local endpoint, cold/warm resource use. |
| Exact, hybrid, filtered retrieval | `stores/lexical.py`, `stores/vector.py`, `retrieval/` | `test_retrieval_provenance.py`, `test_unicode_lexical.py`, `test_table_header_context.py`, `test_filtered_retrieval.py`, `test_parallel_hybrid.py`, `test_ann_integration.py` | Real held-out queries across private domains; exact source/locator recall and ANN versus exhaustive baseline. |
| Answer grounding, evidence and scope | `agent/`, `citation_inspection.py`, `answer_packet.py`, `evidence_packet.py`, `document_collections.py` | `test_agent_safety.py`, `test_citation_inspection.py`, `test_evidence_packet_api.py`, `test_answer_packet_api.py`, `test_collection_integration.py`, `test_requirement_ledger.py` | Human-rated supported claims, refusal on missing/conflicting evidence, no evidence/citation leakage across selected scopes; selected real model and browser. |
| Publication, retry, deletion, backup | `pipeline.py`, `writer_journal.py`, `publication_guard.py`, `ingestion_jobs.py`, `index_doctor.py`, `index_backup.py`, `index_restore.py` | `test_ingestion_reliability.py`, `test_abrupt_publication.py`, `test_writer_journal.py`, `test_ingestion_job_runner.py`, `test_index_physical_coverage.py`, `test_index_backup.py`, `test_index_restore.py`, `test_recovery_plan.py` | Disposable actual index on target filesystem/OS; crash/restart, replacement and storage recovery. No automatic repair or migration of user corpus. |
| Revision and source tracking | `source_reconciliation.py`, `source_inventory.py`, `version_family.py`, `revision_compare.py`, `as_of_query.py` | `test_source_snapshot.py`, `test_source_reconciliation.py`, `test_source_inventory_api.py`, `test_version_family.py`, `test_revision_compare.py`, `test_as_of_query.py` | Compare real selected versions and source receipts, confirm what cannot be inferred from missing/changed source data. |
| Evaluation / operational evidence | `eval/`, `operational_receipts.py` | `test_multi_evidence.py`, `test_experiment_matrix.py`, `test_score_calibration.py`, `test_eval_honesty.py`, `test_receipt_integration.py` | Independent gold dataset including absent/conflicting evidence and multiple required facts, measured latency/recall/claim support on real model and target hardware. |
| Studio, auth, uploads and privacy | `web/app.py`, `web/static/index.html` | `test_web_api.py`, `test_web_ui_runtime.py`, `test_upload_api.py`, `test_upload_preview.py`, `test_service_boundaries.py` | Real browser journeys, keyboard/mobile viewport, focus order, accessibility, authentication/session failure, upload and byte integrity. Node console test is a synthetic DOM/transport harness, not a browser. |

For example, after changing exact physical-location extraction:

```sh
python -m pytest -q -ra tests/test_precise_ingestion_locations.py tests/test_pdf_ocr_parser.py tests/test_native_office.py tests/test_index_physical_coverage.py tests/test_provenance_service.py
```

Keep tests for supported behavior. Retire tests only with genuinely removed behavior; add a permanent test for recurring defects. Do not weaken checks to get a green run.

Additional focused checks for optional evidence features:

```sh
python -m pytest -q -ra tests/test_embedding_roles.py tests/test_pdf_native_layout_inspection.py tests/test_index_chunk_evidence.py tests/test_table_arithmetic.py tests/test_indexed_table_stat.py
```

The [embedding role profile](EMBEDDING-ROLES.md) requires an installed trusted immutable Sentence Transformers bundle and at least 50 held-out queries across separate disposable generic and role-aware indexes. A declared artifact revision is not a verification of model bytes. No automatic enablement is justified by encoder-spy tests. `inspect-pdf-layout FILE PAGE --native-text-boxes` observes PDFium native text-layer geometry, not visual appearance, reading order or table recognition. Check exact authored regions and unsupported cases in representative local documents. For an independently stopped disposable index, `lightstack index-doctor --root PATH --verify-chunk-evidence` is an optional bounded text/locator parity check, not vector, source or graph authenticity verification. For arithmetic, compare explicit literal cells with deliberately ambiguous formula-derived selections; the latter must be refused.


## 3. Synthetic resource and quality baselines

```sh
python scripts/bench_native_pdf.py --pages 1000 --lines 28
python -m lightstack.eval.bench --docs 24 --repeats 3 --k 3
```

See [research/native PDF results](RESEARCH-AND-PERFORMANCE.md), [efficiency benchmarks](EFFICIENCY-BENCHMARK.md) and [ANN experiment](ANN-BENCHMARK.md) for exact scope and reproduction. These measure real native operations on generated documents with synthetic provider inputs. Do not compare absolute latency across machines, or count repeated queries as independent accuracy labels. For a local native ANN experiment, use only a new explicitly selected disposable destination (see the ANN reproduction command); it writes synthetic indexes and must not target an active root.

See [native replacement churn](NATIVE-CHURN.md) for the opt-in 50-cycle exact-location and rank fixture using a new scratch root. It does not exercise publication, recovery, or real corpus maintenance.

`lightstack score-evidence`, `lightstack retrieval-experiment` and `lightstack score-calibration` accept bounded local annotated inputs. Review the corresponding fixture schema and docs before use. Their aggregate scoring does not prove semantic truth, automatic confidence calibration, or authenticity of supplied annotations.

## 4. Explicit real-app acceptance (operator's local machine)

These are deliberately separate from preflight/source tests because they require provisioned resources or actual browser interaction.

A browser-only upload and preview smoke can run with the installed Core and no
model server. Copy the offline starter, select a new disposable absolute index
root, enable uploads, and set a fresh access token privately. Serve on loopback.
Status does not initialize model providers or optional stores, even with cache,
recall, and memory enabled. Known-empty counts are zero; existing but unopened
optional stores report `null` rather than a guessed count. Already-open local
stores are counted, while remote graph counts are not probed. The Studio
displays missing observations as “not observed”. A disabled or stale graph
remains withheld. This is not a provider availability check. Status does
not open optional stores as a side effect or prepare them for clearing.
The existing index reset is not a privacy-erasure operation: unopened
conversation, recall, and answer-cache records may remain on disk; old
answer-cache rows are distinguished by the changed corpus revision.
Stage a fictional CSV containing the header `name,value` and rows `first,10`
and `second,20`. Verify that protected access is refused without the token, the
preview reports exact row 2 with `first` and says it is not indexed, and the file
remains staged until explicitly discarded. Check visible keyboard focus and that
preview/discard remain reachable at a 320 CSS-pixel viewport. Do not select Index
or Ask; this journey does not qualify model inference or full accessibility.

For the subsequent real-model test, use the
[optional seven-request diagnostic](model_diagnostic.md) to separate retrieval
misses, prompt-budget omissions, generation errors and citation mismatches. Its
Ollama-specific check disables cloud features in the actual test provider process
and separately requires blocking outbound network access while preserving
loopback. No model run or network isolation is proven by preflight.

1. Provision the locked needed extras, exact local models/tokenizer (trusted artifact source), and Tesseract/OCR languages if selected. Keep network access off or independently constrained to the required loopback service. Complete preflight; resolve blockers without enabling cloud fallback. Record installed versions and target hardware privately.
2. Choose a **disposable** new index root and a small authorized private corpus with predeclared expected source, location, answer or abstention labels. Include at least one each of valid PDF/Office/table source, a genuinely unsupported/missing location, conflicting evidence, and a multi-evidence question relevant to your use. Do not include secrets in fixtures or diagnostics.
3. Initialize the selected local embedding/reranking and generation providers explicitly. Index the corpus; compare known locations and residual pages using index doctor, exact lexical retrieval, and the same expected labels. Compare actual dense/hybrid versus exact lexical baseline without changing the corpus or model parameters between runs. Measure cold/warm latency, memory, source/locator recall, supported answers, and unknown/abstention counts. Never infer answer quality from index health.
4. Open Studio on loopback with intended auth and upload settings. Exercise sign-in/access refusal, preview and explicit indexing, source filtering, fresh and historical citation inspection, evidence/answer packet export, safe refusal after dirty publication, keyboard/focus and narrow viewport. Record screenshots or short recordings of **synthetic** or explicitly approved non-sensitive content; do not include tokens, private paths, raw document text or credentials. Inspect browser/network logs against the intended local-only boundary.
5. With the same disposable root, exercise interrupted writes/restart, explicit retry/reconcile, read-only diagnosis, backup verification and restore into a separate empty destination. Confirm stale data is not served and the active root is not silently modified or switched. Keep original user corpus unchanged.
6. Review evidence per feature: acceptance labels, actual command/fixture version, test outcomes including skips, measured metrics, operator-observed screenshots where applicable, known unsupported conditions, and explicit next action. Merge only reviewed changes; no hosted CI/CD or public release is required by these instructions.

Record failures and limitations as distinct from untested items. Do not mark a real-runtime gate passed from presence checks, mocks, skipped tests, source inspection, or synthetic benchmark data alone.
