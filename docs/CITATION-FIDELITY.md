# Local citation excerpt fidelity audit

Use an independently annotated bundle of expected extracted text spans and observed
citation records to check whether literal cited excerpts appear inside their stated
source locations. This is complementary to [multi-evidence and claim annotations](../README.md#score-multi-evidence-golden-annotations)
and [score calibration](CALIBRATION.md): it measures **literal excerpt fidelity,
not correctness or semantic entailment**.

```sh
uv run --no-sync lightstack score-citation-fidelity ./tests/fixtures/citation_fidelity_v1.json
```

The bundled data is synthetic and owned, intentionally containing errors and
unknowns. Its metrics qualify the evaluator's behavior, not the actual model or
production corpus. A separate regression fixture uses actual CSV parsing,
chunking, local native indexes and citation projection with deterministic
provider doubles and independently authored expected text/coordinates.

## Bundle

The JSON object uses `schema: lightstack-citation-fidelity/v1`, equal
`reference_profile` and `observed_profile` (64 lowercase hexadecimal
characters), `references`, and `turns`. Choose an opaque profile fingerprint
representing the same exact corpus snapshot and extraction/index/chunk projection
for both sets. Matching fingerprints are a **caller declaration**, not verification;
independently establish provenance, parser version, options and scope yourself.

Each reference contains an exact `source` string (the full indexed source
identity, not a basename or display title), a canonical `locator` recorded by
the expected extraction, and a nonempty array of independently annotated
literal `segments`. Use exact extracted text, not merely content that appears
visually similar or a model-generated paraphrase. Supply a single reference row
per source+locator, with separate spans grouped as segments rather than joined.
The closed supported locator schema is the same as the application's canonical
page, slide, section, worksheet cell range and CSV logical-record/cell range;
range equality is exact and inclusive, not arbitrary overlap.

Each observed turn has a unique opaque `id`, an explicit `outcome`
(`answered`, `abstained`, `failed`, `unscored`) and `citations`. Each
citation uses its same-turn `ref_id` (`S1`, `S2`, …), exact `source`,
`locator` (possibly null), `snippet`, and optionally `title` (ignored for
matching). The evaluator accepts the existing application's citation projection,
does not interpret raw document paths, and never reads referenced files. Capture
all intended turns and citations, including unsuccessful or missing outcomes;
do not filter failures out to improve the reported rates. Reuse of a ref ID
across turns is normal; duplicate refs within one turn are rejected.

## Metrics and limits

A match requires the literal excerpt, case and Unicode sensitive, to be a
contiguous substring of one supplied span at the exact source and locator. A
native 300- or 400-character display prefix followed by the exact ` …` suffix
is separately counted when the prefix has an actual continuation in the span.
No fuzzy matching, whitespace normalization, arbitrary ellipsis, span
concatenation, basename guessing or overlapping locator inference.

For each locator kind and overall, the report includes total citations, compared
at labeled locations, unscored, matched, literal fidelity (matched/compared),
comparison coverage (compared/total), and explicit status counts. Empty
denominators are null. Distinct outcomes are:

- `literal_match` or `display_truncated_match`: literal match or known display prefix.
- `different_labeled_location`: the asserted location is labeled but lacks the
  excerpt while another location of the same source has a match.
- `excerpt_not_in_labeled_span`: asserted location is labeled but no literal
  match was found in its supplied spans or other labeled locations.
- `excerpt_at_other_labeled_location`: asserted location itself is **unlabeled**;
  a match elsewhere is diagnostic only, not a scored mismatch.
- `unlabeled_source`, `unlabeled_location`, `missing_locator`,
  `invalid_locator`, and `missing_excerpt`: unscored.

The report also counts matches nonunique across labeled locations of the same
source, repeated exact source+locator+snippet within one turn with distinct refs,
and all outcome counts and turns with no citations. Counts are per observed
citation, not independent samples; repeated evidence is not independent proof.
No raw source strings, text, IDs, profile descriptor or coordinates are printed.
Only the supplied labeled spans are examined, so a mismatch is not proof about
unlabeled areas or original file bytes; a match is not assurance that an answer
uses the excerpt appropriately.

A 2 MiB explicit regular local JSON file, up to 128 labeled locations and 16
segments per location (8192 chars each), 128 turns, 32 citations per turn, 512
citations overall and an aggregate 1 Mi character budget keep the evaluator
bounded. It does not open an index, read the referenced sources, change runtime
configuration, invoke a model, download files or activate a policy. No
statistical, semantic, original-byte or production-quality guarantee is made.
