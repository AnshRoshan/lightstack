"""Closed metadata filter validation and exact observed location semantics."""

import pytest
from pydantic import ValidationError

from lightstack.metadata_filters import FilterUnavailable, MetadataFilter, eligible_ids


@pytest.mark.parametrize("payload", [
    {}, {"doc_ids": ["x' OR TRUE"]}, {"doc_ids": ["../source"]}, {"doc_ids": ["x", "x"]},
    {"source": "/private/path"}, {"source_kind": "file"},
    {"locator": {"kind": "page", "start": 1}}, {"locator": {"kind": "page", "start": "1", "end": 2}},
    {"locator": {"kind": "page", "start": True, "end": 2}},
    {"locator": {"kind": "page", "start": 2, "end": 1}},
    {"locator": {"kind": "section", "start": 1, "end": 2}},
    {"locator": {"kind": "slide", "column_start": 1, "column_end": 2}},
    {"locator": {"kind": "sheet", "start": 1, "end": 1048577}},
    {"locator": {"kind": "sheet", "label": "x\ny"}},
    {"locator": {"kind": "csv", "label": "x"}},
])
def test_typed_filter_rejects_paths_expressions_and_invalid_ranges(payload):
    with pytest.raises(ValidationError):
        MetadataFilter.model_validate(payload)


def test_exact_doc_and_locator_conditions_are_and_combined():
    metadata_filter = MetadataFilter.model_validate({
        "doc_ids": ["beta", "alpha"], "locator": {"kind": "page", "start": 2, "end": 5},
    })
    assert metadata_filter.doc_ids == ["alpha", "beta"]
    row = {"doc_id": "alpha", "source": "/local/fixture.pdf", "locator": {"kind": "page", "page": 4}}
    assert metadata_filter.matches(row)
    assert not metadata_filter.matches({**row, "doc_id": "gamma"})
    assert not metadata_filter.matches({**row, "locator": {"kind": "slide", "slide": 4}})
    assert not metadata_filter.matches({**row, "locator": {"kind": "page", "page": 6}})
    assert not metadata_filter.matches({**row, "locator": {"kind": "page", "page": "4"}})
    assert not metadata_filter.matches({**row, "meta": "{}"})


def test_table_location_matches_observed_inclusive_overlap_and_exact_sheet():
    metadata_filter = MetadataFilter.model_validate({
        "locator": {"kind": "sheet", "label": "Q4", "start": 5, "end": 6, "column_start": 3, "column_end": 4},
    })
    location = {"kind": "sheet", "sheet": "Q4", "start_row": 1, "end_row": 5, "start_col": 2, "end_col": 3}
    assert metadata_filter.matches({"locator": location})
    assert not metadata_filter.matches({"locator": {**location, "sheet": "q4"}})
    assert not metadata_filter.matches({"locator": {**location, "end_row": 4}})
    assert not metadata_filter.matches({"locator": {**location, "end_col": 2}})


def test_metadata_scan_must_be_complete_and_eligible_set_bounded(monkeypatch):
    from lightstack import metadata_filters as mod

    metadata_filter = MetadataFilter.model_validate({"locator": {"kind": "page"}})
    rows = [{"id": f"chunk{i}", "locator": {"kind": "page", "page": i + 1}} for i in range(4)]
    monkeypatch.setattr(mod, "MAX_METADATA_SCAN", 3)
    with pytest.raises(FilterUnavailable):
        eligible_ids(rows, metadata_filter)
    monkeypatch.setattr(mod, "MAX_METADATA_SCAN", 4)
    monkeypatch.setattr(mod, "MAX_ELIGIBLE_CHUNKS", 3)
    with pytest.raises(FilterUnavailable):
        eligible_ids(rows, metadata_filter)
    assert eligible_ids(rows[:3], metadata_filter) == ["chunk0", "chunk1", "chunk2"]
    assert eligible_ids([{"id": "unknown", "locator": None}], metadata_filter) == []
    with pytest.raises(FilterUnavailable):
        eligible_ids([rows[0], rows[0]], metadata_filter)
