"""Contract checks for the manual fictional model diagnostic."""

import json

import pytest

from lightstack.eval.model_diagnostic import DiagnosticError, fixture, score, score_file


def _observations():
    spec = fixture()
    runs = {}
    for name, order in spec["orders"].items():
        rows = list(order if order is not None else spec["orders"]["beginning"])
        abstained = name == "distractor_only"
        claims = {
            "return_days": None if abstained else 23 if name == "changed" else 17,
            "cutoff": None if abstained else "15:40",
        }
        citations = {}
        for field, row_id in zip(
            claims, ("changed" if name == "changed" else "limit", "cutoff"), strict=True
        ):
            row = spec["rows"][row_id]
            citations[field] = (
                None
                if abstained
                else {
                    "source": row["source"],
                    "locator": row["locator"],
                }
            )
        runs[name] = {
            "retrieved": rows.copy() if order is None else None,
            "packed": rows,
            "outcome": "abstained" if abstained else "answered",
            "claims": claims,
            "citations": citations,
        }
    return {
        "schema": spec["schema"],
        "scope": "app-template",
        "controls_verified": True,
        "runs": runs,
    }


def test_controlled_cases_work_and_preserve_evidence_identity():
    spec = fixture()
    orders = [spec["orders"][key] for key in ("beginning", "middle", "end")]
    assert all(sorted(order) == sorted(orders[0]) for order in orders)
    assert [order.index("limit") for order in orders] == [0, 2, 4]
    result = score(_observations())
    assert result["runs"]["distractor_only"] == {"status": "pass"}
    for name in spec["orders"].keys() - {"distractor_only"}:
        assert [x["status"] for x in result["runs"][name]["claims"].values()] == ["pass", "pass"]
    assert ".md" not in json.dumps(result)


@pytest.mark.parametrize(
    ("retrieved", "packed", "expected"),
    [
        (["cutoff"], ["cutoff"], "retrieval-miss"),
        (["limit", "cutoff"], ["cutoff"], "packing-drop"),
        (["limit", "cutoff"], ["limit", "cutoff"], "generation-mismatch"),
    ],
)
def test_first_missing_stage_attribution(retrieved, packed, expected):
    data = _observations()
    normal = data["runs"]["normal"]
    normal.update(retrieved=retrieved, packed=packed)
    normal["claims"]["return_days"] = None
    normal["citations"]["return_days"] = None
    assert score(data)["runs"]["normal"]["claims"]["return_days"]["status"] == expected


def test_exact_citation_and_changed_value_scored_separately():
    data = _observations()
    data["runs"]["gold_only"]["citations"]["return_days"]["locator"]["section"] = "Old limit"
    data["runs"]["changed"]["claims"]["return_days"] = 17
    data["runs"]["changed"]["citations"]["return_days"] = {
        "source": "policy-cedar.md",
        "locator": {"kind": "section", "section": "Limit"},
    }
    results = score(data)["runs"]
    assert results["gold_only"]["claims"]["return_days"] == {
        "status": "citation-mismatch",
        "exact_value": True,
        "exact_citation": False,
    }
    assert results["changed"]["claims"]["return_days"]["status"] == "generation-mismatch"
    assert not results["changed"]["claims"]["return_days"]["exact_citation"]


def test_distractor_nonabstention_and_incomparable_rows_are_distinct():
    data = _observations()
    data["runs"]["distractor_only"]["outcome"] = "answered"
    data["runs"]["middle"]["packed"].reverse()
    result = score(data)["runs"]
    assert result["distractor_only"]["status"] == "abstention-failed"
    assert result["middle"]["status"] == "incomparable"
    data["controls_verified"] = False
    assert all(x["status"] == "incomparable" for x in score(data)["runs"].values())


@pytest.mark.parametrize(
    ("case", "field", "value"),
    [
        ("normal", "packed", ["unknown"]),
        ("normal", "retrieved", ["cutoff"]),
        ("normal", "retrieved", ["limit", "limit"]),
        ("end", "retrieved", []),
        ("middle", "claims", {"return_days": True, "cutoff": None}),
        ("changed", "citations", {"return_days": {"source": "x", "locator": {}}, "cutoff": None}),
        ("gold_only", "outcome", "abstained"),
    ],
)
def test_rejects_invalid_observations(case, field, value):
    data = _observations()
    data["runs"][case][field] = value
    with pytest.raises(DiagnosticError):
        score(data)


@pytest.mark.parametrize(
    "data",
    [
        '{"scope":"app-template","scope":"generator-only"}',
        '{"a":NaN}',
        "{" * 1000,
        " " * 32_769,
    ],
)
def test_rejects_malformed_or_oversized_file(tmp_path, data):
    path = tmp_path / "observations.json"
    path.write_text(data)
    with pytest.raises(DiagnosticError):
        score_file(path)
