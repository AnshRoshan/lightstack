# Local score calibration experiments

LightStack's current runtime confidence remains an **uncalibrated heuristic**.
BM25, transformed vector distance, reciprocal-rank fusion (RRF), and answer
heuristic scores are different quantities, not interchangeable probabilities.
Ranking-only reranking preserves the underlying stored score; a hybrid
single-leg fallback retains that leg's score origin.

The standalone developer command measures an explicitly supplied local binary
label fixture for one declared score origin, exact profile and target:

```sh
uv run --no-sync lightstack score-calibration ./tests/fixtures/score_calibration_v1.json
```

The bundled fixture contains **100 synthetic, owned annotations** (50 training,
50 held out); it tests the evaluator and is not measured application or model
calibration. A real calibration experiment needs independently labeled cases for
the complete and unchanged effective score configuration.

## Fixture and admission

Use JSON with `schema: lightstack-score-calibration/v1`, a `profile` mapping,
and separate `training` / `heldout` lists. The profile contains `origin`
(`bm25`, `dense_distance_transform`, `rrf`, or `answer_evidence_heuristic`),
`profile_id` (an exact opaque SHA-256 descriptor fingerprint), and `target`
(`exact_evidence_success` or `annotated_answer_correctness`).

Each row contains a unique opaque `id`, a source/cluster `group`, the exact
same `profile`, a finite `raw_score`, and explicit binary `correct` label.
Both IDs and groups must be disjoint between splits. At least 25 labels are
required per split, with at least five of each class and sufficient distinct
training scores; a measured held-out sample requires at least 25 in-support
labels and both classes. Disjoint IDs alone do not prove a real-world dataset
has no semantic leakage: define groups carefully and do not tune on held-out
labels.

The Python helper `make_score_profile` fingerprints an explicit scalar
descriptor of all effective scoring configuration. Include relevant index,
model, algorithm, routing and reranking identities/versions; changing origin,
configuration or label target invalidates an existing fit. The helper cannot
infer whether a caller-supplied descriptor is complete.

## Metrics and interpretation

The evaluator fits monotone isotonic regression (PAV) **only on training
labels**. Unknown profiles and scores outside observed training support remain
uncalibrated; there is no extrapolation. It reports measured held-out Brier
score, 10 equal-width reliability bins (with empty bins explicitly unscored),
and ECE over scored held-out labels. Fixed threshold risk/coverage uses all
held-out cases in the coverage denominator, including unsupported scores; risk
is the empirical incorrect-label rate of accepted, calibrated cases. These
observations are not a statistical guarantee under distribution shift.

The command reads a regular explicit local fixture of at most 2 MiB; it never
loads runtime configuration, opens an index, invokes a model, creates an
artifact file, or installs the learned curve into the application. Its JSON
output contains aggregate metrics, counts and an opaque profile fingerprint,
not input labels, scores, IDs, groups, or descriptor contents. Reliability
bins describe empirical outcomes, not proof of semantic correctness.
