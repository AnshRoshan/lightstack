"""Owned split fixtures and measured reliability; no live model calibration."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from conftest import FakeEmbeddings
from typer.testing import CliRunner

from lightstack.cli import app
from lightstack.eval.calibration import (
    CalibrationError,
    fit_calibration,
    make_score_profile,
    retrieval_score_origin,
)
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.retrieval.vector_rag import hybrid_search, semantic_search
from lightstack.service import LightStack

_FIXTURE = Path(__file__).parent / "fixtures/score_calibration_v1.json"


def _fixture():
    return json.loads(_FIXTURE.read_text())


def test_owned_training_and_heldout_have_measured_bins_and_no_raw_report():
    data = _fixture()
    curve, report = fit_calibration(data)
    assert report["status"] == "heldout_measured_not_activated"
    assert report["training_cases"] == report["heldout_cases"] == report["heldout_scored"] == 50
    assert report["heldout_unscored"] == 0
    assert 0 <= report["brier"] <= 1 and 0 <= report["ece"] <= 1
    assert len(report["reliability_bins"]) == 10
    assert sum(row["count"] for row in report["reliability_bins"]) == 50
    assert report["risk_coverage"][0]["coverage"] == 1.0
    assert report["raw_score_is_probability"] is False
    encoded = json.dumps(report)
    assert "raw_score" not in encoded.replace("raw_score_is_probability", "")
    for sample in [*data["training"], *data["heldout"]]:
        assert sample["id"] not in encoded and sample["group"] not in encoded
    predictions = [curve.predict(curve.profile, point / 100) for point in range(101)]
    assert all(p is not None for p in predictions)
    assert predictions == sorted(predictions)


def _known_dataset(low=0.0, high=1.0):
    profile = make_score_profile("answer_evidence_heuristic", "annotated_answer_correctness", {"algorithm": "known"})
    groups = {}
    for name in ("training", "heldout"):
        groups[name] = [
            {
                "id": f"{name}_{i}", "group": f"group_{name}_{i}", "profile": profile.as_dict(),
                "raw_score": low + (high - low) * i / 24, "correct": i >= 12,
            }
            for i in range(25)
        ]
    return {"schema": "lightstack-score-calibration/v1", "profile": profile.as_dict(), **groups}


def test_exact_known_reliability_metrics():
    _, report = fit_calibration(_known_dataset())
    assert report["brier"] == report["ece"] == 0
    assert report["reliability_bins"][0]["count"] == 12
    assert report["reliability_bins"][-1]["count"] == 13
    assert report["reliability_bins"][4]["count"] == 0
    assert report["reliability_bins"][4]["mean_probability"] is None
    assert report["risk_coverage"][1]["accepted"] == 13
    assert report["risk_coverage"][1]["coverage"] == 0.52
    assert report["risk_coverage"][1]["empirical_risk"] == 0


def test_heldout_labels_do_not_affect_fit():
    data = _known_dataset()
    curve_a, report_a = fit_calibration(data)
    for row in data["heldout"]:
        row["correct"] = not row["correct"]
    curve_b, report_b = fit_calibration(data)
    assert curve_a.blocks == curve_b.blocks
    assert report_a["brier"] == 0 and report_b["brier"] == 1
    assert report_a["ece"] == 0 and report_b["ece"] == 1


def test_outside_support_is_never_extrapolated_and_coverage_keeps_unknown():
    data = _known_dataset(0.1, 0.9)
    for index, score in enumerate((0.0, 1.0)):
        row = copy.deepcopy(data["heldout"][index])
        row.update(id=f"extra_{index}", group=f"group_extra_{index}", raw_score=score)
        data["heldout"].append(row)
    curve, report = fit_calibration(data)
    assert curve.predict(curve.profile, 0.0) is None
    assert curve.predict(curve.profile, 1.0) is None
    assert curve.predict(curve.profile, float("nan")) is None
    assert curve.predict(curve.profile, True) is None
    assert report["heldout_unscored"] == 2
    assert report["risk_coverage"][0]["coverage"] == round(25 / 27, 6)


def test_profile_origin_target_or_configuration_change_needs_new_curve():
    curve, _ = fit_calibration(_known_dataset())
    profiles = [
        make_score_profile("rrf", "annotated_answer_correctness", {"algorithm": "known"}),
        make_score_profile("answer_evidence_heuristic", "exact_evidence_success", {"algorithm": "known"}),
        make_score_profile("answer_evidence_heuristic", "annotated_answer_correctness", {"algorithm": "new"}),
    ]
    assert curve.predict(curve.profile, 0.5) is not None
    assert all(curve.predict(profile, 0.5) is None for profile in profiles)
    assert len({profile.profile_id for profile in [curve.profile, *profiles]}) == 4


@pytest.mark.parametrize("mutation", [
    "case_overlap", "group_overlap", "duplicate", "mixed_profile", "mixed_origin",
    "mixed_target", "too_small", "one_class", "insufficient_distinct", "outside_support",
    "bad_score", "missing_label",
])
def test_invalid_or_insufficient_dataset_fails_closed(mutation):
    data = _known_dataset()
    if mutation == "case_overlap":
        data["heldout"][0]["id"] = data["training"][0]["id"]
    elif mutation == "group_overlap":
        data["heldout"][0]["group"] = data["training"][0]["group"]
    elif mutation == "duplicate":
        data["heldout"][1]["id"] = data["heldout"][0]["id"]
    elif mutation == "mixed_profile":
        data["heldout"][0]["profile"] = {**data["profile"], "profile_id": "0" * 64}
    elif mutation == "mixed_origin":
        data["heldout"][0]["profile"] = {**data["profile"], "origin": "rrf"}
    elif mutation == "mixed_target":
        data["heldout"][0]["profile"] = {**data["profile"], "target": "exact_evidence_success"}
    elif mutation == "too_small":
        data["training"].pop()
    elif mutation == "one_class":
        for row in data["training"]:
            row["correct"] = True
    elif mutation == "insufficient_distinct":
        for row in data["training"]:
            row["raw_score"] = 0.5
    elif mutation == "outside_support":
        for row in data["training"]:
            row["raw_score"] = 0.2 + row["raw_score"] * 0.6
    elif mutation == "bad_score":
        data["training"][0]["raw_score"] = 1.5
    else:
        data["training"][0].pop("correct")
    with pytest.raises(CalibrationError):
        fit_calibration(data)


def test_native_retrieval_score_origins_are_distinct(app_config, tmp_path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    path = tmp_path / "fictional.md"
    path.write_text("Native exact policy evidence about retention and approval.")
    assert service.ingest([path], with_graph=False).indexed == 1
    lexical = search_chunks(service.lexical, "policy evidence", top_k=4)
    dense = semantic_search(service.embeddings, service.vector, "policy evidence", top_k=4)
    hybrid = hybrid_search(service.embeddings, service.vector, service.lexical, "policy evidence", top_k=4)
    assert lexical and dense and hybrid
    assert {retrieval_score_origin(item.origin) for item in lexical} == {"bm25"}
    assert {retrieval_score_origin(item.origin) for item in dense} == {"dense_distance_transform"}
    assert {retrieval_score_origin(item.origin) for item in hybrid} == {"rrf"}
    assert retrieval_score_origin("graph") is None


def test_bm25_above_one_is_raw_score_not_a_probability():
    data = _known_dataset()
    profile = make_score_profile("bm25", "exact_evidence_success", {"algorithm": "test-bm25"}).as_dict()
    data["profile"] = profile
    for row in [*data["training"], *data["heldout"]]:
        row["profile"] = profile
        row["raw_score"] *= 8
    curve, report = fit_calibration(data)
    assert report["raw_score_is_probability"] is False
    assert curve.predict(curve.profile, 7.0) is not None


def test_cli_fixture_is_redacted_without_runtime_loading(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("calibration attempted runtime or configuration access")

    monkeypatch.setattr("lightstack.config.load_config", forbidden)
    monkeypatch.setattr("lightstack.service.LightStack", forbidden)
    result = CliRunner().invoke(app, ["score-calibration", str(_FIXTURE)])
    assert result.exit_code == 0, result.output
    _, expected = fit_calibration(_fixture())
    assert json.loads(result.stdout) == expected


@pytest.mark.parametrize("raw", [
    b'{"schema":"PRIVATE_TOKEN","schema":"duplicate"}',
    b'{"schema":Infinity}',
    b"invalid PRIVATE_TOKEN",
])
def test_cli_malformed_fixture_error_redacted(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_bytes(raw)
    result = CliRunner().invoke(app, ["score-calibration", str(path)])
    assert result.exit_code == 1
    assert "PRIVATE_TOKEN" not in result.output


def test_cli_file_bounds_and_symlink_refusal(tmp_path, monkeypatch):
    path = tmp_path / "large.json"
    path.write_bytes(b"123456")
    monkeypatch.setattr("lightstack.eval.calibration.MAX_FIXTURE_BYTES", 5)
    runner = CliRunner()
    assert runner.invoke(app, ["score-calibration", str(path)]).exit_code == 1
    link = tmp_path / "link.json"
    try:
        link.symlink_to(path)
    except OSError:
        pytest.skip("symlink creation not permitted")
    assert runner.invoke(app, ["score-calibration", str(link)]).exit_code == 1
