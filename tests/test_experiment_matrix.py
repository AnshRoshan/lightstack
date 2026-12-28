"""Real local index profiles, synthetic offline embedder, no model/network calls."""

from __future__ import annotations

import json

import pytest
from conftest import FakeEmbeddings

from lightstack.eval import experiment_matrix
from lightstack.eval.experiment_matrix import (
    MatrixError,
    load_experiment_cases,
    run_experiment_matrix,
    validate_cases,
)
from lightstack.providers.embeddings import SentenceTransformerEmbeddings
from lightstack.service import LightStack


@pytest.fixture
def indexed(app_config, tmp_path):
    app_config.runtime.offline = True

    class LocalFixtureModel:
        def encode(self, texts, **kwargs):
            return FakeEmbeddings().embed(texts)

    service = LightStack(app_config)
    provider = SentenceTransformerEmbeddings(service.cfg.embedding.model, offline=True)
    provider._model = LocalFixtureModel()
    provider.dim = 64
    service._embeddings = provider
    first = tmp_path / "PRIVATE_SOURCE_FILENAME.md"
    first.write_text("PRIVATE_QUERY_MARKER alpha policy retention. " * 25)
    second = tmp_path / "PRIVATE_SECOND_FILENAME.md"
    second.write_text("Beta authorization release approval. " * 25)
    assert service.ingest([first, second], with_graph=False).indexed == 2
    rows = service.vector._open_existing().search().to_list()
    first_chunk = next(row for row in rows if "PRIVATE_SOURCE_FILENAME" in row["source"])
    second_chunk = next(row for row in rows if "PRIVATE_SECOND_FILENAME" in row["source"])
    first.unlink()
    second.unlink()
    cases = [
        {
            "id": "OPAQUE_ID_1", "question": "PRIVATE_QUERY_MARKER alpha policy retention",
            "expected": [{"chunk_id": first_chunk["id"], "doc_id": first_chunk["doc_id"]}],
        },
        {
            "id": "OPAQUE_ID_2", "question": "beta authorization release approval",
            "expected": [{"chunk_id": second_chunk["id"], "doc_id": second_chunk["doc_id"]}],
        },
    ]
    return service, cases


def test_matrix_uses_actual_profiles_and_redacts_report(indexed, monkeypatch):
    service, cases = indexed

    def forbidden():
        raise AssertionError("answering LLM called")

    monkeypatch.setattr(LightStack, "llm", property(lambda _: forbidden()))
    report = run_experiment_matrix(service, cases, top_k=4)
    assert report["status"] == "complete" and report["same_ready_revision_verified"]
    assert report["cases"] == 2
    assert set(report["profiles"]) == set(experiment_matrix.PROFILES)
    for row in report["profiles"].values():
        assert row["completed_cases"] == 2
        assert row["metrics"]["recall"] == 1
        assert row["metrics"]["all_evidence"] == 1
        assert row["latency_ms"]["p95_nearest_rank"] >= 0
    assert not any(report["profiles"]["hybrid_serial"]["paired_delta_vs_baseline"].values())
    encoded = json.dumps(report)
    for case in cases:
        assert case["id"] not in encoded and case["question"] not in encoded
        for evidence in case["expected"]:
            assert evidence["doc_id"] not in encoded and evidence["chunk_id"] not in encoded
    assert "PRIVATE_SOURCE_FILENAME" not in encoded and "PRIVATE_QUERY_MARKER" not in encoded


def test_lexical_only_matrix_avoids_embeddings(indexed, monkeypatch):
    service, cases = indexed

    def forbidden():
        raise AssertionError("embedding property touched for lexical-only experiment")

    monkeypatch.setattr(LightStack, "embeddings", property(lambda _: forbidden()))
    result = run_experiment_matrix(
        service, cases, variants=["lexical", "lexical_diverse"], baseline="lexical", top_k=4,
    )
    assert result["status"] == "complete"


def test_all_evidence_recall_distinct_from_any_hit():
    from lightstack.types import RetrievedItem

    expected = [
        {"chunk_id": "c1", "doc_id": "d1", "locator": None},
        {"chunk_id": "c2", "doc_id": "d2", "locator": None},
    ]
    actual = experiment_matrix._metrics([RetrievedItem(chunk_id="c1", doc_id="d1")], expected, 2)
    assert actual == {"hit": 1.0, "reciprocal_rank": 1.0, "recall": 0.5, "all_evidence": 0.0}


def test_case_validation_and_file_roundtrip(indexed, tmp_path):
    _, cases = indexed
    path = tmp_path / "matrix.yaml"
    path.write_text(json.dumps({"cases": cases}))
    assert validate_cases(load_experiment_cases(path)) == validate_cases(cases)
    with pytest.raises(MatrixError, match="duplicate"):
        validate_cases([cases[0], cases[0]])
    duplicate = {**cases[0], "expected": [cases[0]["expected"][0]] * 2}
    with pytest.raises(MatrixError, match="duplicate"):
        validate_cases([duplicate])


def test_expected_identity_must_exist(indexed):
    service, cases = indexed
    cases[0]["expected"][0]["chunk_id"] = "not-in-index"
    with pytest.raises(MatrixError, match="absent"):
        run_experiment_matrix(service, cases)


def test_remote_embedding_configuration_refused_before_retrieval(indexed):
    service, cases = indexed
    service.cfg.embedding.provider = "openai-compatible"
    with pytest.raises(MatrixError, match="in-process"):
        run_experiment_matrix(service, cases)


def test_degraded_profile_refuses_partial_matrix(indexed, monkeypatch):
    service, cases = indexed

    def fail(*args, on_degraded, **kwargs):
        on_degraded()
        return []

    monkeypatch.setattr(experiment_matrix, "hybrid_search", fail)
    with pytest.raises(MatrixError, match="incomplete matrix"):
        run_experiment_matrix(service, cases)


def test_revision_change_refuses_partial_matrix(indexed, monkeypatch):
    service, cases = indexed
    original = experiment_matrix._retrieve

    def changed(*args, **kwargs):
        items = original(*args, **kwargs)
        (service.root / "cache-revision").write_text("ready:" + "c" * 32)
        return items

    monkeypatch.setattr(experiment_matrix, "_retrieve", changed)
    with pytest.raises(MatrixError, match="corpus changed"):
        run_experiment_matrix(service, cases)


def test_duplicate_mapping_fields_refused(tmp_path):
    path = tmp_path / "duplicates.yaml"
    path.write_text("cases: []\ncases: []\n")
    with pytest.raises(MatrixError, match="duplicate experiment mapping"):
        load_experiment_cases(path)


def test_cli_lexical_experiment_redacted_and_no_writer_refusal(indexed, tmp_path):
    from typer.testing import CliRunner

    from lightstack.cli import app
    from lightstack.config import save_config

    service, cases = indexed
    config = tmp_path / "local.yaml"
    save_config(service.cfg, config)
    path = tmp_path / "golden.yaml"
    path.write_text(json.dumps({"cases": cases}))
    args = [
        "--config", str(config), "retrieval-experiment", str(path), "--profile", "lexical",
        "--profile", "lexical_diverse", "--baseline", "lexical", "--top-k", "4",
    ]
    runner = CliRunner()
    refused = runner.invoke(app, args)
    assert refused.exit_code == 1
    assert "writers" in refused.output
    accepted = runner.invoke(app, [*args, "--writers-stopped"])
    assert accepted.exit_code == 0, accepted.output
    report = json.loads(accepted.stdout)
    assert report["dense_provider"] == "not used"
    assert report["status"] == "complete" and "PRIVATE_QUERY_MARKER" not in accepted.stdout


def test_cli_missing_index_never_creates_root(tmp_path):
    from typer.testing import CliRunner

    from lightstack.cli import app

    root = tmp_path / "absent-index"
    config = tmp_path / "cfg.yaml"
    config.write_text(f"mode: local\nruntime: {{offline: true}}\nindex: {{root: '{root}'}}\n")
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [{"id": "c1", "question": "q", "expected": [{"chunk_id": "c", "doc_id": "d"}]}]}))
    result = CliRunner().invoke(app, [
        "--config", str(config), "retrieval-experiment", str(path), "--writers-stopped",
    ])
    assert result.exit_code != 0
    assert not root.exists()


def test_actual_table_profile_matrix_preserves_qualified_row_identity(app_config, tmp_path):
    from lightstack.provenance import locator_from_meta
    from lightstack.stores.lexical import TABLE_PROFILE

    app_config.runtime.offline = True
    app_config.index.lexical_profile = TABLE_PROFILE
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    path = tmp_path / "private-table.csv"
    path.write_text("Customer,Revenue\nAcme,12500\nBeta,18000\n")
    assert service.ingest([path], with_graph=False).indexed == 1
    rows = service.vector._open_existing().search().to_list()
    row = next(entry for entry in rows if entry["text"] == "Acme | 12500")
    locator = locator_from_meta(row["meta"])
    assert locator["start_row"] == 2
    path.unlink()
    cases = [{
        "id": "table_case",
        "question": "Revenue",
        "expected": [{"chunk_id": row["id"], "doc_id": row["doc_id"], "locator": locator}],
    }]
    report = run_experiment_matrix(
        service, cases, variants=["lexical", "lexical_diverse"], baseline="lexical", top_k=8,
    )
    assert report["lexical_index_profile"] == TABLE_PROFILE
    assert report["status"] == "complete"
    assert all(profile["metrics"]["all_evidence"] == 1 for profile in report["profiles"].values())
    output = json.dumps(report)
    assert "private-table.csv" not in output and "12500" not in output


@pytest.mark.parametrize("variants,baseline", [
    (["lexical", "lexical_diverse"], "lexical"),
    (["dense", "hybrid_serial"], "hybrid_serial"),
])
def test_exact_only_matrix_rejects_ann_before_provider_or_retrieval(indexed, monkeypatch, variants, baseline):
    service, cases = indexed
    service.cfg.index.ann_enabled = True

    def forbidden(*_args, **_kwargs):
        pytest.fail("ANN-enabled exact matrix must refuse before component access")

    monkeypatch.setattr(LightStack, "embeddings", property(forbidden))
    monkeypatch.setattr(LightStack, "lexical", property(forbidden))
    monkeypatch.setattr(experiment_matrix, "_retrieve", forbidden)
    with pytest.raises(MatrixError, match="requires exact retrieval"):
        run_experiment_matrix(service, cases, variants=variants, baseline=baseline)


def test_ann_enabled_during_preparation_refuses_before_retrieval(indexed, monkeypatch):
    service, cases = indexed
    original = experiment_matrix._check_expected

    def changed(*args):
        original(*args)
        service.cfg.index.ann_enabled = True

    def forbidden(*_args, **_kwargs):
        pytest.fail("changed ANN setting must refuse preparation")

    monkeypatch.setattr(experiment_matrix, "_check_expected", changed)
    monkeypatch.setattr(experiment_matrix, "_retrieve", forbidden)
    with pytest.raises(MatrixError, match="requires exact retrieval"):
        run_experiment_matrix(service, cases)


def test_ann_enabled_during_variant_refuses_complete_matrix(indexed, monkeypatch):
    service, cases = indexed
    original = experiment_matrix._retrieve
    calls = 0

    def changed(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        service.cfg.index.ann_enabled = True
        return result

    monkeypatch.setattr(experiment_matrix, "_retrieve", changed)
    with pytest.raises(MatrixError, match="requires exact retrieval"):
        run_experiment_matrix(service, cases)
    assert calls == 1


def test_ann_enabled_during_aggregation_refuses_result(indexed, monkeypatch):
    service, cases = indexed
    original = experiment_matrix._aggregate

    def changed(*args):
        value = original(*args)
        service.cfg.index.ann_enabled = True
        return value

    monkeypatch.setattr(experiment_matrix, "_aggregate", changed)
    with pytest.raises(MatrixError, match="requires exact retrieval"):
        run_experiment_matrix(service, cases)
