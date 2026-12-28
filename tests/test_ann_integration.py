"""Actual VectorStore/SDK/CLI ANN adoption, search fallback and cache isolation."""

from __future__ import annotations

import json
from unittest.mock import Mock

import numpy as np
import pytest
from conftest import FakeEmbeddings, FakeLLM
from lancedb.index import IvfFlat
from typer.testing import CliRunner

from lightstack import cli
from lightstack.cache import mark_corpus_revision
from lightstack.config import AppConfig
from lightstack.metadata_filters import MetadataFilter
from lightstack.pipeline import embedding_profile
from lightstack.publication_guard import CorpusRecoveryRequired
from lightstack.service import LightStack, ServiceBusy
from lightstack.stores import vector as vector_module
from lightstack.stores.ann_profile import ANN_INDEX_NAME, AnnUnavailable, profile_path
from lightstack.stores.vector import VectorStore

ROWS = 4096
DIMENSION = 8


class CountingEmbeddings(FakeEmbeddings):
    def __init__(self, vector):
        super().__init__(dim=len(vector))
        self.vector = vector
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return np.asarray([self.vector for _ in texts], dtype=np.float32)


@pytest.fixture
def corpus(app_config):
    app_config.index.ann_enabled = True
    app_config.rerank.provider = "none"
    app_config.agent.evidence_grading = False
    app_config.agent.memory_turns = 0
    app_config.agent.recall_enabled = False
    svc = LightStack(app_config)
    matrix = np.random.default_rng(9127).normal(size=(ROWS, DIMENSION)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    provider = CountingEmbeddings(matrix[40])
    svc._embeddings = provider
    svc._llm = FakeLLM([{"content": "The indexed record [S1]."}] * 10)
    profile = embedding_profile(svc.cfg, provider)
    sources = [str(svc.root / "source-a.md"), str(svc.root / "source-b.md")]
    rows = []
    for i in range(ROWS):
        source = sources[i % 2]
        rows.append({
            "id": str(i), "doc_id": "doc-a" if i % 2 == 0 else "doc-b", "ordinal": i,
            "title": "Record", "source": source, "text": "Indexed record with local evidence.",
            "context": "", "meta": "{}",
        })
    svc.vector.add(rows, matrix)
    (svc.root / "manifest.jsonl").write_text("\n".join(
        json.dumps({"path": source, "doc_id": doc_id, "chunks": ROWS // 2, "embedding_profile": profile})
        for source, doc_id in zip(sources, ("doc-a", "doc-b"), strict=True)
    ))
    mark_corpus_revision(svc.root, ready=True)
    return svc, provider, matrix


def _trace_query(monkeypatch):
    seen = []
    original = vector_module.prepare_vector_query

    def observed(*args, **kwargs):
        query, decision = original(*args, **kwargs)
        seen.append((decision, "ivf" in query.explain_plan().lower(), np.copy(args[1])))
        return query, decision

    monkeypatch.setattr(vector_module, "prepare_vector_query", observed)
    return seen


def test_exact_default_config_and_foreign_index_ignored_in_real_vectorstore(corpus, monkeypatch):
    svc, provider, matrix = corpus
    assert AppConfig().index.ann_enabled is False
    exact = VectorStore(svc.root)
    baseline = exact.search(matrix[40], top_k=10)
    table = exact._open_existing()
    table.create_index("vector", config=IvfFlat(distance_type="cosine", num_partitions=8), name="foreign")
    seen = _trace_query(monkeypatch)
    assert exact.search(matrix[40], top_k=10) == baseline
    assert seen[0][0].reason == "disabled" and not seen[0][1]
    assert provider.calls == 0
    assert [index.name for index in table.list_indices()] == ["foreign"]
    with pytest.raises(AnnUnavailable):
        svc.build_ann()


def test_sdk_explicit_build_status_does_not_load_providers_and_holds_write_gate(corpus, monkeypatch):
    svc, provider, _matrix = corpus
    table = svc.vector._open_existing()
    version = table.version
    svc._embeddings = None
    svc._llm = None
    monkeypatch.setattr("lightstack.service.make_embedding_provider", Mock(side_effect=AssertionError("no initialize")))
    monkeypatch.setattr("lightstack.service.make_llm_provider", Mock(side_effect=AssertionError("no initialize")))
    first = svc.ann_status()
    assert first["enabled"] and not first["derivative_ready"]
    assert first["reason"] == "profile_missing_or_invalid"
    assert not profile_path(svc.root).exists()
    with svc._operation():
        with pytest.raises(ServiceBusy):
            svc.build_ann()
    report = svc.build_ann()
    assert report == svc.ann_status()
    assert report == {
        "enabled": True, "derivative_ready": True, "reason": "owned_profile_ready",
        "derivative_reason": "owned_profile_ready", "nprobes": 4,
        "provider_identity": "checked_at_query", "scope": "unfiltered_dense_only",
    }
    assert table.version > version
    version = table.version
    assert svc.build_ann() == report and table.version == version
    assert provider.calls == 0
    assert svc._embeddings is None and svc._llm is None


def test_actual_sdk_query_opt_in_uses_ann_without_cache_or_extra_embedding(corpus, monkeypatch):
    svc, provider, _matrix = corpus
    svc.build_ann()
    svc.cfg.cache.enabled = True
    svc.cfg.cache.evidence_enabled = True
    seen = _trace_query(monkeypatch)

    def forbidden(*_args, **_kwargs):
        pytest.fail("ANN turn must not use a shared answer or evidence cache")

    monkeypatch.setattr(LightStack, "cache", property(forbidden))
    monkeypatch.setattr(svc, "_get_evidence_cache", forbidden)
    result = svc.query("record", mode="vector", top_k=3)
    assert result.citations
    assert provider.calls == 1
    assert len(seen) == 1 and seen[0][0].use_ann and seen[0][1]
    assert np.array_equal(seen[0][2], provider.vector)
    mark_corpus_revision(svc.root, ready=True)
    result = svc.query("record", mode="vector", top_k=3)
    assert result.citations and provider.calls == 2
    assert seen[1][0].reason == "publication_changed" and not seen[1][1]


def test_actual_scoped_retrieval_is_exact_with_owned_derivative(corpus, monkeypatch):
    svc, _provider, matrix = corpus
    svc.build_ann()
    seen = _trace_query(monkeypatch)
    rows = svc.vector.search(matrix[40], top_k=10, metadata_filter=MetadataFilter(doc_ids=["doc-b"]))
    assert seen[0][0].reason == "filtered_exact" and not seen[0][1]
    assert all(row["doc_id"] == "doc-b" for row in rows)
    oracle = sorted((np.linalg.norm(v - matrix[40]) ** 2, i) for i, v in enumerate(matrix) if i % 2)
    assert [row["id"] for row in rows] == [str(i) for _, i in oracle[:10]]


@pytest.mark.parametrize("failure", ["raises", "short", "duplicate", "nonfinite", "bad_field"])
def test_ann_execution_failure_retries_exact_once_same_embedding(corpus, monkeypatch, caplog, failure):
    svc, provider, _matrix = corpus
    svc.build_ann()
    original = vector_module.prepare_vector_query
    seen = []

    class DamagedQuery:
        def __init__(self, query):
            self.query = query

        def limit(self, value):
            self.query = self.query.limit(value)
            return self

        def to_list(self):
            if failure == "raises":
                raise RuntimeError("internal native error, not user-visible")
            rows = self.query.to_list()
            if failure == "short":
                return rows[:1]
            if failure == "duplicate":
                rows[1] = rows[0]
            if failure == "nonfinite":
                rows[0]["_distance"] = float("nan")
            if failure == "bad_field":
                rows[0]["source"] = None
            return rows

    def inject(*args, **kwargs):
        query, decision = original(*args, **kwargs)
        seen.append((decision, np.copy(args[1]), "ivf" in query.explain_plan().lower()))
        return (DamagedQuery(query) if decision.use_ann else query), decision

    monkeypatch.setattr(vector_module, "prepare_vector_query", inject)
    with caplog.at_level("INFO"):
        answer = svc.query("record", mode="vector", top_k=3)
    assert answer.citations and provider.calls == 1
    assert len(seen) == 2
    assert seen[0][0].use_ann and seen[0][2]
    assert seen[1][0].reason == "disabled" and not seen[1][2]
    assert np.array_equal(seen[0][1], seen[1][1])
    assert "native_query_failed_or_incomplete" in caplog.text
    assert "internal native error" not in caplog.text


def test_unverified_current_provider_or_manifest_never_uses_ann(corpus, monkeypatch):
    svc, provider, matrix = corpus
    svc.build_ann()
    seen = _trace_query(monkeypatch)
    svc._embeddings = None
    assert svc.vector.search(matrix[40], top_k=3)[0]["id"] == "40"
    assert seen[-1][0].reason == "embedding_profile_unknown" and not seen[-1][1]
    svc._embeddings = provider
    manifest = svc.root / "manifest.jsonl"
    rows = [json.loads(row) for row in manifest.read_text().splitlines()]
    rows[0].pop("embedding_profile")
    manifest.write_text("\n".join(json.dumps(row) for row in rows))
    assert svc.vector.search(matrix[40], top_k=3)[0]["id"] == "40"
    assert seen[-1][0].reason == "disabled" and not seen[-1][1]
    assert not svc.ann_status()["derivative_ready"]


def test_cli_ann_status_and_build_fixed_json_no_provider_calls(corpus, monkeypatch):
    svc, provider, _matrix = corpus
    monkeypatch.setattr(cli, "_service", lambda _: svc)
    run = CliRunner()
    result = run.invoke(cli.app, ["ann-status"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["derivative_ready"] is False
    result = run.invoke(cli.app, ["ann-build", "--partitions", "8", "--nprobes", "4"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["derivative_ready"] is True
    assert provider.calls == 0 and not svc._llm.calls
    result = run.invoke(cli.app, ["ann-build", "--nprobes", "1"])
    assert result.exit_code == 2
    mark_corpus_revision(svc.root, ready=False)
    result = run.invoke(cli.app, ["ann-status"])
    assert result.exit_code == 2
    with pytest.raises(CorpusRecoveryRequired):
        svc.build_ann()


def test_reset_removes_owned_derivative_and_profile(corpus):
    svc, provider, _matrix = corpus
    svc.build_ann()
    table = svc.vector._open_existing()
    assert table.index_stats(ANN_INDEX_NAME).num_indexed_rows == ROWS
    svc.reset()
    assert not profile_path(svc.root).exists()
    assert not svc.ann_status()["derivative_ready"]
    assert provider.calls == 0


def test_current_config_disable_forces_exact_on_existing_store(corpus, monkeypatch):
    svc, _provider, matrix = corpus
    svc.build_ann()
    observed = _trace_query(monkeypatch)
    store = svc.vector
    store.search(matrix[40], 3)
    assert observed[-1][0].use_ann
    svc.cfg.index.ann_enabled = False
    assert svc.vector is store
    report = svc.ann_status()
    assert report["derivative_ready"] and report["reason"] == "disabled"
    store.search(matrix[40], 3)
    assert observed[-1][0].reason == "disabled" and not observed[-1][1]
    svc.cfg.index.ann_enabled = True
    store.search(matrix[40], 3)
    assert observed[-1][0].use_ann
