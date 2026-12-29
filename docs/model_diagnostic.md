# Optional seven-request local model diagnostic

Use this only after the existing [local qualification](QUALIFICATION.md) can run with
already provisioned models. It is a diagnostic, not a benchmark or a reason to change
default ranking. It uses only owned fictional data and cannot score prose automatically.

## Prepare one controlled local session

- Use the same model build, context and output budgets, prompt template and generation
  settings across cases. Disable answer/evidence cache and do not use an active index.
- If using Ollama, use a separate disposable server with already available local models.
  [Disable cloud on the Ollama process](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)
  with `OLLAMA_NO_CLOUD=1` (or its server config equivalent), restart that test instance,
  and confirm `Ollama cloud disabled: true` for the installed version. A local
  [Ollama API can otherwise use cloud models](https://docs.ollama.com/api/openai-compatibility#local-server-usage).
  Independently block non-loopback egress for both processes, preserving their loopback
  link. Do not restart or alter a shared provider or use private documents to test this.
- Emit the fixture from the pinned installed checkout:
  `python -m lightstack.eval.model_diagnostic > fixture.json`. Each row has a filename,
  heading, and literal text. Make six Markdown files with the heading and text from
  the rows other than `changed`, and index them into a disposable root. Map actual
  exact source identities and section locators to fictional row IDs; do not infer a
  row from answer prose, output rank, or an ambiguous title.

## Observe and annotate

1. Ask the fixture question once through the normal application. Independently
   observe the exact rows returned by retrieval and surviving in the final model request.
2. At an already instrumented local generation boundary, replay the six exact rows in
   the fixture’s beginning, middle, and end orders. Only reorder the two adjacent gold
   rows relative to the distractors; retain each row’s exact text, assigned reference,
   and metadata. Verify the actual final payload in memory, not just intended input.
3. Replay the two gold rows alone, distractors alone, and revised gold rows alone. Use
   the changed source identity in the final case, not the old ref. If replay does not
   faithfully retain the app template, label it `generator-only`. If replay is not
   available, leave this diagnostic unrun, not passed. Never use the diagnostic to
   inject synthetic references into an app response or user citation.

Create a JSON file with `schema: "lightstack-model-diagnostic/v1"`,
`scope: "app-template"` or `"generator-only"`, `controls_verified` (boolean, true
only after checking settings, row contents/references, and payload comparability),
and `runs` with all seven keys in the fixture's `orders`. Each value has:

```json
{
  "retrieved": ["limit", "cutoff"],
  "packed": ["limit", "cutoff"],
  "outcome": "answered",
  "claims": {"return_days": 17, "cutoff": "15:40"},
  "citations": {
    "return_days": {"source": "policy-cedar.md", "locator": {"kind": "section", "section": "Limit"}},
    "cutoff": {"source": "calendar-cedar.md", "locator": {"kind": "section", "section": "Cutoff"}}
  }
}
```

Use `retrieved: null` for replays. Use the exact observed row order for `packed`,
without guessing or silently dropping unknown rows. Label explicit refusal
`abstained`, execution error `failed`, and otherwise `answered`. Record missing
or unresolvable claims/citations as `null` and all four as null on failures/refusals.
Map exact observed source labels to these fictional filenames only when the identity
is unambiguous; a named source in the answer is not an app citation. Normalize an
observed unambiguous 24-hour cutoff to HH:MM in local time, and only annotate
`return_days` as a number if the response actually states **business** days.

Run `python -m lightstack.eval.model_diagnostic observations.json`. The report
contains only case and outcome labels and flags. For each normal-run claim, it
separates missing retrieval from dropped evidence, wrong generation and wrong citation.
It labels an unmatched replay payload or unverified controls incomparable and
checks abstention separately. This is manual evidence attribution, not automatic
verification of the running model or proof of a causal effect from evidence position.
Do not store full payloads, provider credentials or document text in run evidence.
