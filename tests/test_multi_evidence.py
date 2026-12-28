"""Owned synthetic annotations plus actual local retrieval for multi-evidence metrics."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from conftest import FakeEmbeddings

from lightstack.eval.multi_evidence import MultiEvidenceError, score_multi_evidence
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.service import LightStack


def _fixture():
    return json.loads((Path(__file__).parent / "fixtures/multi_evidence_v1.json").read_text())


def _dataset(case):
    return {"schema": "lightstack-multi-evidence/v1", "cases": [case]}


def _case(groups, *, claims=None):
    return {"id": "opaque_case", "question": "private question", "groups": groups, "claims": claims or [], "no_answer": False}


def _group(key, *labels):
    return {"id": key, "any_of": list(labels)}


def _source(source, page=None):
    return {"scope": "source", "source": source, **({"locator": {"kind": "page", "page": page}} if page else {})}


def _obs(retrieved, citations, *, outcome="answered", states=None):
    return {"id": "opaque_case", "retrieved": retrieved, "citations": citations, "outcome": outcome, "claim_states": states or {}}


def test_thirty_owned_fixtures_distinguish_diagnostic_categories_without_raw_fields():
    fixture = _fixture()
    report = score_multi_evidence(fixture["dataset"], fixture["observations"])
    assert report["counts"]["cases"] == 30
    assert report["diagnoses"]["missing_retrieval"] == 5
    assert report["diagnoses"]["synthesis_miss"] == 5
    assert report["diagnoses"]["correct_abstention"] == 5
    assert report["diagnoses"]["incorrect_answer"] == 5
    assert report["diagnoses"]["synthesis_unscored"] == 5
    assert report["diagnoses"]["complete_labeled_evidence"] == 5
    assert report["metrics"]["requirement_recall"] == 0.875
    assert report["metrics"]["all_required_recall"] == 0.75
    assert report["metrics"]["citation_precision"] == 1.0
    assert report["metrics"]["abstention_accuracy"] == 0.5
    assert report["counts"]["claim_unscored"] == 10
    serialized = json.dumps(report)
    for case in fixture["dataset"]["cases"]:
        assert case["question"] not in serialized and case["id"] not in serialized
    assert "fictional-policy-" not in serialized


def test_exact_locator_and_distinct_assignment_not_aggregate_hit():
    groups = [
        _group("a", _source("exact.pdf")),
        _group("b", _source("exact.pdf", 2)),
    ]
    correct = {"source": "exact.pdf", "locator": {"kind": "page", "page": 2}}
    wrong = {"source": "wrong-exact.pdf", "locator": {"kind": "page", "page": 2}}
    view = _obs([correct, wrong], [correct, wrong])
    report = score_multi_evidence(_dataset(_case(groups)), [view])
    assert report["metrics"]["requirement_recall"] == 0.5
    assert report["metrics"]["all_required_recall"] == 0.0
    assert report["metrics"]["citation_precision"] == 0.5
    assert report["diagnoses"]["missing_retrieval"] == 1


def test_augmenting_assignment_matches_alternatives_without_double_counting():
    groups = [_group("a", _source("a.pdf"), _source("b.pdf")), _group("b", _source("a.pdf", 2))]
    a = {"source": "a.pdf", "locator": {"kind": "page", "page": 2}}
    b = {"source": "b.pdf"}
    report = score_multi_evidence(_dataset(_case(groups)), [_obs([a, b], [a, b])])
    assert report["metrics"]["requirement_recall"] == 1.0
    assert report["metrics"]["requirement_mrr"] == 0.75
    assert report["metrics"]["all_required_recall"] == 1.0


def test_source_only_citation_cannot_prove_chunk_identity_and_remains_unscored():
    groups = [_group("a", {"scope": "chunk", "doc_id": "d", "chunk_id": "c"})]
    retrieval = {"source": "private-source.pdf", "doc_id": "d", "chunk_id": "c"}
    citation = {"source": "private-source.pdf"}
    claims = [{"id": "claim_a", "statement": "private expected fact", "groups": ["a"]}]
    report = score_multi_evidence(
        _dataset(_case(groups, claims=claims)), [_obs([retrieval], [citation], states={"claim_a": "supported"})],
    )
    assert report["metrics"]["citation_precision"] is None
    assert report["counts"]["citation_unscored"] == 1
    assert report["diagnoses"]["synthesis_unscored"] == 1


def test_actual_local_native_retrieval_multiple_required_documents(app_config, tmp_path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    first = tmp_path / "one.md"
    first.write_text("Control requirement access alpha.")
    second = tmp_path / "two.md"
    second.write_text("Control requirement approval beta.")
    assert service.ingest([first, second], with_graph=False).indexed == 2
    groups = [_group("a", _source(str(first))), _group("b", _source(str(second)))]
    items = search_chunks(service.lexical, "control requirement", top_k=8)
    retrieved = [
        {"source": item.source, "doc_id": item.doc_id, "chunk_id": item.chunk_id, "locator": item.locator}
        for item in items
    ]
    report = score_multi_evidence(_dataset(_case(groups)), [_obs(retrieved, [], outcome="unscored")])
    assert report["metrics"]["all_required_recall"] == 1.0
    assert report["metrics"]["requirement_mrr"] == 0.75
    assert report["diagnoses"]["outcome_unscored"] == 1


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "duplicate_group", "duplicate_label", "bad_scope", "locator"])
def test_malformed_or_incomplete_labels_fail_closed(mutation):
    fixture = _fixture()
    dataset, observations = copy.deepcopy(fixture["dataset"]), copy.deepcopy(fixture["observations"])
    case = dataset["cases"][0]
    if mutation == "missing":
        observations.pop()
    elif mutation == "duplicate":
        observations[1]["id"] = observations[0]["id"]
    elif mutation == "duplicate_group":
        case["groups"][1]["id"] = case["groups"][0]["id"]
    elif mutation == "duplicate_label":
        case["groups"][1]["any_of"] = case["groups"][0]["any_of"]
    elif mutation == "bad_scope":
        case["groups"][0]["any_of"][0]["scope"] = []
    else:
        case["groups"][0]["any_of"][0]["locator"] = {"kind": "page", "page": 0}
    with pytest.raises(MultiEvidenceError):
        score_multi_evidence(dataset, observations)


def test_partial_source_reference_cannot_double_count_full_location():
    groups = [_group("a", _source("doc.pdf")), _group("b", _source("doc.pdf", 2))]
    ambiguous = [{"source": "doc.pdf"}, {"source": "doc.pdf", "locator": {"kind": "page", "page": 2}}]
    with pytest.raises(MultiEvidenceError, match="ambiguous duplicate"):
        score_multi_evidence(_dataset(_case(groups)), [_obs(ambiguous, [])])


def test_missing_locator_is_miss_but_missing_identity_scope_unscored():
    groups = [_group("required", _source("doc.pdf", 2))]
    source_only = {"source": "doc.pdf"}
    chunk_only = {"doc_id": "d", "chunk_id": "c"}
    missing_location = score_multi_evidence(
        _dataset(_case(groups)), [_obs([source_only], [source_only])],
    )
    assert missing_location["metrics"]["requirement_recall"] == 0.0
    assert missing_location["metrics"]["citation_precision"] == 0.0
    assert missing_location["counts"]["retrieval_unscored_groups"] == 0
    unknown_source = score_multi_evidence(
        _dataset(_case(groups)), [_obs([chunk_only], [chunk_only])],
    )
    assert unknown_source["metrics"]["requirement_recall"] is None
    assert unknown_source["metrics"]["all_required_recall"] is None
    assert unknown_source["metrics"]["citation_precision"] is None
    assert unknown_source["counts"]["retrieval_unscored_groups"] == 1
    assert unknown_source["counts"]["citation_unscored"] == 1


def test_cli_fixture_exact_aggregate_without_configuration_or_service(monkeypatch):
    from typer.testing import CliRunner

    from lightstack.cli import app

    def forbidden(*args, **kwargs):
        raise AssertionError("scoring annotations attempted to load index or runtime")

    monkeypatch.setattr("lightstack.config.load_config", forbidden)
    monkeypatch.setattr("lightstack.service.LightStack", forbidden)
    path = Path(__file__).parent / "fixtures/multi_evidence_v1.json"
    expected = _fixture()
    run = CliRunner().invoke(app, ["score-evidence", str(path)])
    assert run.exit_code == 0, run.output
    assert json.loads(run.stdout) == score_multi_evidence(expected["dataset"], expected["observations"])
    assert "fictional-policy-" not in run.stdout and "owned_case_01" not in run.stdout


@pytest.mark.parametrize("raw", [
    b'{"dataset":{},"dataset":{},"observations":[]}',
    b'{"dataset":{"schema":NaN},"observations":[]}',
    b'{"dataset":{},"observations":[],"raw_secret": "PRIVATE_SENTINEL"}',
    b"malformed PRIVATE_SENTINEL",
])
def test_cli_malformed_bundles_are_redacted(tmp_path, raw):
    from typer.testing import CliRunner

    from lightstack.cli import app

    bundle = tmp_path / "candidate.json"
    bundle.write_bytes(raw)
    result = CliRunner().invoke(app, ["score-evidence", str(bundle)])
    assert result.exit_code == 1
    assert "PRIVATE_SENTINEL" not in result.output


def test_cli_size_bound_and_symlink_refusal(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from lightstack.cli import app

    bundle = tmp_path / "big.json"
    bundle.write_bytes(b"01234567890")
    monkeypatch.setattr("lightstack.eval.multi_evidence.MAX_FIXTURE_BYTES", 10)
    runner = CliRunner()
    assert runner.invoke(app, ["score-evidence", str(bundle)]).exit_code == 1
    link = tmp_path / "link.json"
    try:
        link.symlink_to(bundle)
    except OSError:
        pytest.skip("symlink creation not permitted")
    assert runner.invoke(app, ["score-evidence", str(link)]).exit_code == 1
