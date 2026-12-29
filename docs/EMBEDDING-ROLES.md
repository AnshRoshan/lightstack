# Choosing query and document encodings (opt-in)

LightStack uses the existing symmetric encoder unless you explicitly select
role-based encodings. Select this only for a trusted local Sentence Transformers
bundle with a verified, immutable revision covering the weights, tokenizer,
pooling, truncation settings and saved model configuration. No remote APIs,
automatic downloads, model-name-to-prompt guesses or automatic reindex are used
by this option. This requires the task-aware Sentence Transformers API introduced
in v5 (the locked local extra provides it); older generic adapters are not
silently substituted. Keep using a separate **new, disposable index** to compare profiles.

Within a local, offline configuration:

```yaml
embedding:
  provider: sentence-transformers
  model: /absolute/path/to/provisioned/model
  roles:
    artifact_revision: "<64 lowercase hex digits identifying your verified bundle>"
    query_prompt: "query: "
    document_prompt: "passage: "
```

The prompt literals above illustrate the [multilingual E5-small model
card](https://huggingface.co/intfloat/multilingual-e5-small), **not** a general
recommendation. Both strings are required. For a model that needs no instructions
(such as the [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3)), omit
`roles` entirely for the unchanged baseline; explicit empty prompts are also
supported when independently comparing task-aware encoding. LightStack hands
raw input and one explicit prompt to `encode_query` or `encode_document`.
It adds no prefix itself, never strips matching text authored by the user,
and does not select saved prompts implicitly. Ingestion (including reuse)
is document-side; dense searches and batched probes are query-side. Stored
questions and their lookup in recall and answer caches are **both query-side**.

The opt-in identity includes the configured model path, caller-declared bundle
revision, installed Sentence Transformers release, both verbatim role prompts
and task names, artifact-defined pooling/truncation, and normalization policy.
This **does not hash or attest the model files on disk**. Do not replace bundle
contents under the same declared revision. A known different or missing profile
on nonempty indexed evidence refuses dense lookup or new indexing. Question
stores use profile-specific tables. Existing symmetric tables are not erased or
reused, and old manifests keep their previous handling in symmetric mode.

## Independently qualify before selecting a default

Use the same already installed model and held-out questions (at least 50), same
corpus, settings and cutoff; index the generic and role-aware variants into
separate disposable roots. Use the retrieval experiment and golden-evidence
commands documented in [local acceptance](QUALIFICATION.md). Compare exact
source/locator recall, all-required evidence, p50/p95 query latency and peak
RSS on the same machine. Include multilingual, single-fact, multi-evidence
and absent-answer cases. Keep raw questions/documents private; distinguish
no-answer records from missing positive evidence and do not count unscored
cases as correct. Automated tests use an encoder spy with real native stores,
not actual model inference or evidence of a ranking or speed improvement.
