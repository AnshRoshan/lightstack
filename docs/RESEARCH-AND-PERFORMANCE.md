# Research and performance

LightStack prefers reproducible quality-versus-cost measurements over unqualified performance claims. Source locations and evidence integrity are part of retrieval acceptance, not optional presentation details.

## Research directions

- [Learning to Route (arXiv:2510.02388v2)](https://arxiv.org/html/2510.02388v2) motivates selecting structured or unstructured retrieval based on observed task needs.
- [Know Before You Fetch (arXiv:2606.29959v2)](https://arxiv.org/html/2606.29959v2) cautions that the extra cost of a confidence probe may outweigh retrieval savings. Keep routing inexpensive, and measure it against a simple fixed-depth policy.
- [Proximity (arXiv:2503.05530v3)](https://arxiv.org/html/2503.05530v3) motivates bounded reuse of retrieved evidence rather than assuming paraphrased questions need identical final answers.
- [TeaRAG (arXiv:2511.05385v2)](https://arxiv.org/html/2511.05385v2) studies parallel semantic/graph retrieval and compact knowledge evidence. Its trained-model and benchmark results do not establish LightStack performance.

These papers identify experiments to run, not performance guarantees. Compare retrieval accuracy, locator accuracy, model calls, latency and memory with identical inputs and appropriate held-out datasets. Do not enable network providers during offline synthetic tests.

## Reproducible native PDF text extraction

From the source checkout:

```sh
PYTHONPATH=src uv run --no-sync python scripts/bench_native_pdf.py --pages 1000 --lines 28
```

The benchmark generates an owned synthetic text-layer PDF and invokes native PDF extraction in a fresh subprocess. It checks all 1,000 physical page locators and known text markers. It reports elapsed wall time and process peak RSS where the platform supports it, with explicit fixture and runtime information.

A Linux x86_64 development run using Python 3.13.5 and PDFium 5.13.0 extracted the 1,000-page, 2.42 MB synthetic fixture in **1.75 s** with **36.6 MiB peak RSS** (20.25 MiB baseline). This is a single synthetic file-mode measurement, excluding OCR, embeddings, graph extraction, indexing and model generation. It is not an end-to-end, real-document accuracy, or cross-system benchmark.

## Native PDF layout observation fixture

```sh
PYTHONPATH=src python -m pytest -q tests/test_pdf_native_layout_inspection.py
```

The fixture authors a four-region, two-column page, then repeats it on a rotated page with a non-zero crop origin. It labels regions and character strings before extraction and checks source-canvas box ownership independently of PDFium's emitted order. A cropped-out column is not returned or clipped into plausible boxes. The tests also exercise the opt-in CLI, character limit, and document-time omission. This is a deterministic geometry fixture, not a test of reading-order recovery, visible-text detection, table recognition, or accuracy on real PDFs.

## Golden evaluation

Use `lightstack eval` with your own labeled document and locator cases. A missing label remains unscored. A locator match requires the same retrieved item to match its source and exact canonical location. The optional judge checks the observed citation snippets, not arbitrary model confidence.
