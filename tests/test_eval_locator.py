"""Exact structured source provenance in golden-set retrieval metrics."""

from types import SimpleNamespace

import pytest
import yaml

from lightstack.eval import harness
from lightstack.types import RetrievedItem


def _golden(tmp_path, cases):
    path = tmp_path / "locator-golden.yaml"
    path.write_text(yaml.safe_dump({"cases": cases}), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def fake_profile_guard(monkeypatch):
    from lightstack import pipeline

    monkeypatch.setattr(pipeline, "assert_embedding_profile", lambda *args: None)


_service = SimpleNamespace(root=None, cfg=None, embeddings=None, vector=None, lexical=None, reranker=None)
_PAGE = {"kind": "page", "page": 3}
_CELL = {
    "kind": "sheet", "sheet": "Q4", "start_row": 2, "end_row": 5, "start_col": 26, "end_col": 28,
}


def test_locator_hits_require_the_matching_source_and_exact_coordinates(tmp_path, monkeypatch):
    rows = {
        "hit": [
            RetrievedItem(source="other.pdf", locator=_PAGE),
            RetrievedItem(source="target.pdf", locator=_PAGE),
        ],
        "wrong": [
            RetrievedItem(source="target.pdf", locator={"kind": "page", "page": 4}),
            RetrievedItem(source="other.pdf", locator=_PAGE),
        ],
        "missing": [
            RetrievedItem(source="target.pdf"),
            RetrievedItem(source="target.pdf", locator={"kind": "page", "page": True}),
        ],
        "source missing": [RetrievedItem(source="other.pdf", locator=_PAGE)],
        "no label": [RetrievedItem(source="target.pdf", locator=_PAGE)],
    }
    monkeypatch.setattr(harness, "hybrid_search", lambda _e, _v, _l, q, **kw: rows[q])
    cases = [
        {"question": q, "expected_docs": ["target.pdf"], "expected_locator": _PAGE}
        for q in ("hit", "wrong", "missing", "source missing")
    ]
    cases.append({"question": "no label", "expected_docs": ["target.pdf"]})
    report = harness.run_eval(_service, _golden(tmp_path, cases))
    assert report["locator_labeled_cases"] == 4
    assert report["locator_hit_rate"] == 0.25
    assert report["locator_mrr"] == 0.125
    assert report["locator_source_missing_cases"] == 1
    assert report["locator_missing_cases"] == 1
    assert report["locator_wrong_cases"] == 1


def test_cell_match_requires_exact_sheet_name_and_both_range_bounds(tmp_path, monkeypatch):
    wrong_sheet = {**_CELL, "sheet": "q4"}
    wrong_end = {**_CELL, "end_col": 29}
    rows = [
        RetrievedItem(source="data.xlsx", locator=wrong_sheet),
        RetrievedItem(source="data.xlsx", locator=wrong_end),
        RetrievedItem(source="data.xlsx", locator=_CELL),
    ]
    monkeypatch.setattr(harness, "hybrid_search", lambda *a, **kw: rows)
    report = harness.run_eval(_service, _golden(tmp_path, [
        {"question": "cells", "expected_docs": ["data.xlsx"], "expected_locator": _CELL}
    ]), k=2)
    assert report["locator_hit_rate"] == 0.0
    assert report["locator_wrong_cases"] == 1
    report = harness.run_eval(_service, _golden(tmp_path, [
        {"question": "cells", "expected_docs": ["data.xlsx"], "expected_locator": _CELL}
    ]), k=3)
    assert report["locator_hit_rate"] == 1.0
    assert report["locator_mrr"] == 0.333


def test_unlabeled_locator_is_unscored(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "hybrid_search", lambda *a, **kw: [])
    report = harness.run_eval(_service, _golden(tmp_path, [{"question": "q", "expected_locator": None}]))
    assert report["locator_labeled_cases"] == 0
    assert report["locator_hit_rate"] is None and report["locator_mrr"] is None
    assert report["locator_missing_cases"] == 0


@pytest.mark.parametrize("bad", [
    {"kind": "page", "page": True},
    {"kind": "page", "page": 0},
    {"kind": "page", "page": 1, "slide": 1},
    {"kind": "section", "section": ""},
    {"kind": "sheet", "sheet": "Q4", "start_row": 8, "end_row": 2, "start_col": 1, "end_col": 1},
    ["page", 1],
])
def test_invalid_locator_labels_fail_closed(tmp_path, bad):
    path = _golden(tmp_path, [{"question": "q", "expected_docs": ["doc"], "expected_locator": bad}])
    with pytest.raises(ValueError, match="expected_locator"):
        harness._load_golden(path)


def test_locator_label_requires_expected_source(tmp_path):
    path = _golden(tmp_path, [{"question": "q", "expected_locator": _PAGE}])
    with pytest.raises(ValueError, match="requires expected_docs"):
        harness._load_golden(path)
