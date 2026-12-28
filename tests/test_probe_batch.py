"""Offline exact multi-probe batch mapping and actual local rank parity."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import numpy as np
import pytest

from lightstack.errors import ProviderError
from lightstack.providers.embeddings import EmbeddingProvider
from lightstack.retrieval.probe_batch import prepare_probe_embeddings
from lightstack.retrieval.vector_rag import hybrid_search, rrf
from lightstack.stores.lexical import LexicalStore
from lightstack.stores.vector import VectorStore


class CountingProvider(EmbeddingProvider):
    dim = 3
    name = "probe-fixture"

    def __init__(self):
        self.calls = []
        self.threads = []

    def embed(self, texts):
        self.calls.append(list(texts))
        self.threads.append(get_ident())
        rows = []
        for text in texts:
            if text == "invoice":
                vec = [1, 0, 0]
            elif text == "approval":
                vec = [0, 1, 0]
            else:
                vec = np.frombuffer(hashlib.sha256(text.encode()).digest()[:3], dtype=np.uint8)
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


def test_default_and_out_of_bounds_keep_original_provider_without_calls():
    provider = CountingProvider()
    for probes, enabled in (
        (["invoice", "approval"], False),
        ([], True), (["invoice"], True), (["invoice", "invoice"], True),
        (["1", "2", "3", "4", "5"], True),
        (["invoice", " "], True), (["invoice", "x"*513], True),
        (["invoice", "\ud800"], True),
    ):
        assert prepare_probe_embeddings(provider, probes, enabled=enabled) is provider
    assert not provider.calls


def test_unique_exact_strings_batch_once_and_map_in_any_request_order():
    provider = CountingProvider()
    texts = ["invoice", " invoice", "invoice", "Invoice"]
    prepared = prepare_probe_embeddings(provider, texts, enabled=True, expected_dim=3)
    assert prepared is not provider and prepared.dim == 3
    assert provider.calls == [["invoice", " invoice", "Invoice"]]
    original = prepared.embed(["invoice", " invoice", "Invoice"])
    reordered = prepared.embed(["Invoice", "invoice", " invoice"])
    assert np.array_equal(reordered, original[[2, 0, 1]])
    assert not np.array_equal(original[0], original[1])
    assert prepared.embed([]).shape == (0, 3)
    with pytest.raises(ProviderError, match="exact prepared probe"):
        prepared.embed(["invoice "])
    with pytest.raises(ProviderError, match="request limit"):
        prepared.embed(["invoice"]*5)
    assert len(provider.calls) == 1


def test_probes_are_detached_and_threadsafe():
    provider = CountingProvider()
    prepared = prepare_probe_embeddings(provider, ["invoice", "approval"], enabled=True)
    mutable = prepared.embed(["invoice"])
    mutable[:] = -9
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda text: prepared.embed([text])[0], ("invoice", "approval", "invoice")))
    assert np.array_equal(rows[0], [1, 0, 0])
    assert np.array_equal(rows[1], [0, 1, 0])
    assert np.array_equal(rows[2], rows[0])
    assert provider.calls == [["invoice", "approval"]]


@pytest.mark.parametrize("output", [
    np.zeros((1, 3)), np.zeros((3, 3)), np.zeros((2, 4)), np.zeros((2, 0)),
    np.array([[0, 1, 2], [0, np.nan, 1]]),
    np.array([[0, 1, 2], [0, np.inf, 1]]),
    np.array([[0, 1, 2], [0, 1e308, 1]], dtype=np.float64),
    np.zeros((2, 3), dtype=np.complex64),
    np.full((2, 3), "1"),
    np.full((2, 3), True), np.zeros(6),
])
def test_invalid_batch_never_contributes_partial_rows(output, monkeypatch):
    provider = CountingProvider()
    genuine = provider.embed

    def embed(texts):
        if len(texts) > 1:
            provider.calls.append(list(texts))
            return output
        return genuine(texts)

    monkeypatch.setattr(provider, "embed", embed)
    selected = prepare_probe_embeddings(provider, ["invoice", "approval"], enabled=True)
    assert selected is not provider
    for query in ("invoice", "approval"):
        with pytest.raises(ProviderError, match="batch unavailable"):
            selected.embed([query])
    assert provider.calls == [["invoice", "approval"]]


def test_failure_cannot_retry_provider_and_no_raw_text_in_log(monkeypatch, caplog):
    provider = CountingProvider()
    original = provider.embed
    sensitive = "fictional sensitive probe literal"

    def embed(texts):
        if len(texts) > 1:
            provider.calls.append(list(texts))
            raise RuntimeError(sensitive)
        return original(texts)

    monkeypatch.setattr(provider, "embed", embed)
    selected = prepare_probe_embeddings(provider, ["invoice", sensitive], enabled=True)
    assert selected is not provider
    assert sensitive not in caplog.text
    with pytest.raises(ProviderError, match="batch unavailable"):
        selected.embed(["invoice"])
    assert provider.calls == [["invoice", sensitive]]


def test_expected_dimension_and_provider_dimension_mismatch_bypass():
    provider = CountingProvider()
    assert prepare_probe_embeddings(provider, ["invoice", "approval"], enabled=True, expected_dim=4) is provider
    assert not provider.calls
    provider.dim = 0
    prepared = prepare_probe_embeddings(provider, ["invoice", "approval"], enabled=True, expected_dim=3)
    assert prepared is not provider and prepared.dim == 3


def test_provider_dimension_discovered_must_agree(monkeypatch):
    provider = CountingProvider()
    provider.dim = 0

    def embed(texts):
        provider.dim = 9
        return np.zeros((2, 3), dtype=np.float32)

    monkeypatch.setattr(provider, "embed", embed)
    selected = prepare_probe_embeddings(provider, ["invoice", "approval"], enabled=True)
    assert selected is not provider
    with pytest.raises(ProviderError, match="batch unavailable"):
        selected.embed(["invoice"])


def _local_stores(tmp_path):
    vector = VectorStore(tmp_path)
    lexical = LexicalStore(tmp_path)
    rows = []
    for name, page, text in (
        ("invoice", 1, "The invoice must be attached."),
        ("approval", 2, "Approval requires a signature."),
        ("general", 3, "The process has supporting documents."),
    ):
        rows.append({
            "id": name, "doc_id": "document", "source": "manual.pdf", "title": name,
            "text": text, "ordinal": page-1, "context": "",
            "meta": json.dumps({"locator": {"kind": "page", "page": page}}),
        })
    matrix = np.array([[0.99, 0.1, 0.02], [0.2, 0.95, 0.1], [0.3, 0.4, 0.85]], dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    vector.add(rows, matrix)
    lexical.add([{**row, "kind": "chunk", "body": row["text"]} for row in rows])
    return vector, lexical


def test_actual_local_store_per_probe_and_rrf_results_unchanged_with_batch(tmp_path):
    vector, lexical = _local_stores(tmp_path)
    probes = ["invoice", "approval"]
    plain = CountingProvider()
    reference = [hybrid_search(plain, vector, lexical, query, top_k=3) for query in probes]
    assert plain.calls == [["invoice"], ["approval"]]

    batched = CountingProvider()
    prepared = prepare_probe_embeddings(batched, probes, enabled=True, expected_dim=3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = list(pool.map(
            lambda query: hybrid_search(prepared, vector, lexical, query, top_k=3),
            probes,
        ))
    assert actual == reference
    assert rrf(actual) == rrf(reference)
    assert actual[0][0].locator == {"kind": "page", "page": 1}
    assert actual[1][0].locator == {"kind": "page", "page": 2}
    assert batched.calls == [["invoice", "approval"]]
    # All provider work occurred before workers used immutable vectors.
    assert batched.threads == [get_ident()]


def _decompose_llm(*probes):
    from conftest import FakeLLM

    return FakeLLM([{"content": json.dumps({"sub_queries": probes})}])


def test_real_planner_batch_opt_in_preserves_fused_evidence(tmp_path):
    from lightstack.agent.planner import decomposed_search

    vector, lexical = _local_stores(tmp_path)
    baseline = CountingProvider()
    before = decomposed_search(
        _decompose_llm("invoice", "approval"), baseline, vector, lexical, "review evidence",
        top_k=3,
    )
    assert sorted(baseline.calls) == [["approval"], ["invoice"]]
    batched = CountingProvider()
    after = decomposed_search(
        _decompose_llm("invoice", "approval"), batched, vector, lexical, "review evidence",
        top_k=3, batch_probe_embeddings=True,
    )
    assert before == after
    assert batched.calls == [["invoice", "approval"]]


def test_failed_batch_planner_uses_lexical_evidence_and_reports_degraded_once(tmp_path, monkeypatch):
    from lightstack.agent.planner import decomposed_search

    vector, lexical = _local_stores(tmp_path)
    provider = CountingProvider()

    def bad_batch(texts):
        provider.calls.append(list(texts))
        return np.array([[1, 0, 0], [0, np.nan, 0]], dtype=np.float32)

    monkeypatch.setattr(provider, "embed", bad_batch)
    degraded = []
    used, hits = decomposed_search(
        _decompose_llm("invoice", "approval"), provider, vector, lexical, "review evidence",
        top_k=3, batch_probe_embeddings=True, on_degraded=lambda: degraded.append(True),
    )
    assert used == ["invoice", "approval"]
    assert [item.chunk_id for item in hits] == ["invoice", "approval"]
    assert [item.locator for item in hits] == [{"kind":"page", "page":1}, {"kind":"page", "page":2}]
    assert provider.calls == [["invoice", "approval"]]
    assert degraded == [True]


def test_single_or_zero_capacity_planner_does_not_add_batch_call(tmp_path):
    from lightstack.agent.planner import decomposed_search

    vector, lexical = _local_stores(tmp_path)
    provider = CountingProvider()
    decomposed_search(
        _decompose_llm("invoice"), provider, vector, lexical, "invoice",
        batch_probe_embeddings=True,
    )
    assert provider.calls == [["invoice"]]
    provider.calls.clear()
    _, hits = decomposed_search(
        _decompose_llm("invoice", "approval"), provider, vector, lexical, "none",
        top_k=0, batch_probe_embeddings=True,
    )
    assert hits == [] and provider.calls == []


def test_tool_executor_preserves_citations_and_uses_one_batch(tmp_path):
    from lightstack.agent.tools import ToolContext, make_executor

    vector, lexical = _local_stores(tmp_path)
    provider = CountingProvider()
    ctx = ToolContext(
        embeddings=provider, vector_store=vector, lexical_store=lexical,
        llm=_decompose_llm("invoice", "approval"), batch_probe_embeddings=True,
    )
    result = json.loads(make_executor(ctx)("decomposed_search", {"question": "review evidence"}))
    assert result["sub_queries"] == ["invoice", "approval"]
    assert result["results"] and all(item["ref"] for item in result["results"])
    assert {citation.locator["page"] for citation in ctx.citations.values() if citation.locator} >= {1, 2}
    assert provider.calls == [["invoice", "approval"]]
    assert not ctx.retrieval_degraded


def test_batch_setting_scopes_answer_cache_but_not_direct_evidence_cache(app_config):
    from lightstack.cache import mark_corpus_revision
    from lightstack.service import LightStack

    app_config.cache.evidence_enabled = True
    svc = LightStack(app_config)
    mark_corpus_revision(svc.root, ready=True)
    previous_answer = svc._cache_mode("agentic", 3)
    previous_evidence = svc._evidence_key("literal", "lexical", 3)
    assert previous_answer is not None and previous_evidence is not None
    svc.cfg.agent.batch_probe_embeddings = True
    assert svc._cache_mode("agentic", 3) != previous_answer
    assert svc._evidence_key("literal", "lexical", 3) == previous_evidence
