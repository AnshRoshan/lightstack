"""Fixed gold CSV locations across the real native index and both eval tools.

Retrieval evidence is measured; answer/citation outcomes are never inferred
from retrieval alone. The injected controls test the scorer, not generation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeEmbeddings

from lightstack.eval import experiment_matrix
from lightstack.eval.multi_evidence import score_multi_evidence
from lightstack.provenance import locator_from_meta
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.service import LightStack
from lightstack.stores.lexical import TABLE_PROFILE

_FIXTURE = Path(__file__).parent / "fixtures" / "native_retrieval_acceptance_v1.json"


def _locator(row: int) -> dict:
    return {"kind": "csv", "start_row": row, "end_row": row, "start_col": 1, "end_col": 2}


@pytest.fixture
def golden_native(app_config, tmp_path):
    fixture = json.loads(_FIXTURE.read_text())
    app_config.runtime.offline = True
    app_config.index.lexical_profile = TABLE_PROFILE
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    paths = {name: tmp_path / name for name in fixture["documents"]}
    for name, content in fixture["documents"].items():
        paths[name].write_text(content, encoding="utf-8")
    assert service.ingest(list(paths.values()), with_graph=False).indexed == len(paths)
    rows = service.vector._open_existing().search().to_list()

    # Resolve volatile chunk/doc IDs using a predeclared literal source and
    # locator, never a search result or the text that ranks for a query.
    matrix = []
    cases = []
    for case in fixture["cases"]:
        expected = []
        groups = []
        for n, (name, row) in enumerate(case["required"]):
            locator = _locator(row)
            matches = [
                entry for entry in rows
                if entry["source"] == str(paths[name]) and locator_from_meta(entry["meta"]) == locator
            ]
            assert len(matches) == 1, (name, row)
            identity = {"doc_id": matches[0]["doc_id"], "chunk_id": matches[0]["id"], "locator": locator}
            expected.append(identity)
            groups.append({"id": f"fact{n}", "any_of": [
                {"scope": "source", "source": str(paths[name]), "locator": locator},
            ]})
        if expected:
            matrix.append({"id": case["id"], "question": case["question"], "expected": expected})
        cases.append({
            "id": case["id"], "question": case["question"],
            "no_answer": not groups, "groups": groups, "claims": [],
        })
    for path in paths.values():
        path.unlink()
    # Reopen persisted native stores. No source files or models are needed
    # by either the matrix or the independent location scorer.
    reopened = LightStack(app_config)
    return reopened, matrix, {"schema": "lightstack-multi-evidence/v1", "cases": cases}


def _rows(items):
    return [
        {"doc_id": item.doc_id, "chunk_id": item.chunk_id, "source": item.source, "locator": item.locator}
        for item in items
    ]


@pytest.mark.parametrize("cutoff,expected_all,expected_recall", [(1, 0.5, 0.75), (3, 1.0, 1.0)])
def test_native_fixed_gold_paired_matrix_and_requirements(
    golden_native, monkeypatch, cutoff, expected_all, expected_recall,
):
    service, matrix, dataset = golden_native
    def forbidden(*_args, **_kwargs):
        pytest.fail("lexical acceptance must not call either model")
    monkeypatch.setattr(LightStack, "llm", property(forbidden))
    monkeypatch.setattr(LightStack, "embeddings", property(forbidden))

    captured = {}
    original = experiment_matrix._retrieve

    def capture(svc, variant, question, top_k, on_degraded):
        items = original(svc, variant, question, top_k, on_degraded)
        captured[variant, question] = _rows(items)
        return items

    monkeypatch.setattr(experiment_matrix, "_retrieve", capture)
    marker = (service.root / "cache-revision").read_bytes()
    variants = ["lexical", "lexical_diverse"]
    report = experiment_matrix.run_experiment_matrix(
        service, matrix, variants=variants, baseline="lexical", top_k=cutoff,
    )
    assert report["cases"] == 6 and report["same_ready_revision_verified"]
    for variant in variants:
        metrics = report["profiles"][variant]["metrics"]
        assert metrics["hit"] == 1
        assert metrics["all_evidence"] == expected_all
        assert metrics["recall"] == expected_recall

        observations = []
        for case in dataset["cases"]:
            if case["no_answer"]:
                retrieved = _rows(search_chunks(
                    service.lexical, case["question"], top_k=cutoff,
                    diverse_evidence=variant == "lexical_diverse",
                ))
                assert retrieved == []
            else:
                retrieved = captured[variant, case["question"]]
            observations.append({
                "id": case["id"], "retrieved": retrieved, "citations": [],
                "outcome": "unscored", "claim_states": {},
            })

        score = score_multi_evidence(dataset, observations)
        assert score["counts"]["required_groups"] == 9
        assert score["counts"]["retrieved_groups"] == (6 if cutoff == 1 else 9)
        assert score["metrics"]["all_required_recall"] == expected_all
        assert score["metrics"]["requirement_recall"] == (0.666667 if cutoff == 1 else 1.0)
        assert score["metrics"]["abstention_accuracy"] is None
        assert score["metrics"]["citation_precision"] is None
        assert score["counts"]["no_answer_cases"] == 2
        assert score["counts"]["no_answer_scored"] == 0

        # Explicit synthetic scorer controls, not observed answering behavior.
        for case, observation in zip(dataset["cases"], observations, strict=True):
            if case["no_answer"]:
                observation["outcome"] = "abstained" if case["id"] == "absent" else "answered"
        controls = score_multi_evidence(dataset, observations)
        assert controls["metrics"]["abstention_accuracy"] == 0.5
        assert controls["diagnoses"]["correct_abstention"] == 1
        assert controls["diagnoses"]["incorrect_answer"] == 1

        # A correct source at a wrong required location must lose credit.
        positive = next(item for item in observations if item["id"] == "renewal")
        positive["retrieved"][0] = {**positive["retrieved"][0], "locator": _locator(3)}
        wrong = score_multi_evidence(dataset, observations)
        assert wrong["counts"]["retrieved_groups"] == score["counts"]["retrieved_groups"] - 1

        encoded = json.dumps([report, score, controls, wrong])
        for case in dataset["cases"]:
            assert case["question"] not in encoded
            for group in case["groups"]:
                assert group["any_of"][0]["source"] not in encoded

    assert (service.root / "cache-revision").read_bytes() == marker
