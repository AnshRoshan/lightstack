from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from conftest import FakeEmbeddings, FakeLLM

from lightstack.eval.citation_fidelity import (
    MAX_FIXTURE_BYTES,
    MAX_SEGMENT_CHARS,
    MAX_SEGMENTS_PER_LOCATION,
    SCHEMA,
    CitationFidelityError,
    score_citation_fidelity,
    score_citation_fidelity_file,
)
from lightstack.ingestion.parsers import parse_file
from lightstack.service import LightStack
from lightstack.utils import truncate

PROFILE = "4" * 64
SOURCE = "/fictional/reference.pdf"
PAGE = {"kind": "page", "page": 1}
PAGE2 = {"kind": "page", "page": 2}
SLIDE = {"kind": "slide", "slide": 3}
SECTION = {"kind": "section", "section": "Coverage > limits"}
SHEET = {
    "kind": "sheet", "sheet": "Revenue", "start_row": 2, "end_row": 2,
    "start_col": 1, "end_col": 3,
}
CSV = {**{key: value for key, value in SHEET.items() if key != "sheet"}, "kind": "csv"}


def _reference(source, locator, *segments):
    return {"source": source, "locator": locator, "segments": list(segments)}


def _citation(number, source, locator, snippet, **kwargs):
    return {"ref_id": f"S{number}", "source": source, "locator": locator,
            "snippet": snippet, **kwargs}


def _bundle(references=None, citations=None):
    return {
        "schema": SCHEMA, "reference_profile": PROFILE, "observed_profile": PROFILE,
        "references": references if references is not None else [
            _reference(SOURCE, PAGE, "alpha stable phrase", "unjoined first"),
            _reference(SOURCE, PAGE2, "beta stable phrase"),
        ],
        "turns": [{"id": "answer-1", "outcome": "answered", "citations": citations or []}],
    }


def test_exact_fidelity_per_format_and_private_aggregate():
    fixture = _bundle(
        references=[
            _reference(SOURCE, PAGE, "Private alpha", "repeat marker"),
            _reference(SOURCE, PAGE2, "Private beta", "repeat marker"),
            _reference("/fictional/reference.pptx", SLIDE, "Presentation title"),
            _reference("/fictional/reference.docx", SECTION, "Exact wording café"),
            _reference("/fictional/reference.xlsx", SHEET, "Product | 500 | Q1"),
            _reference("/fictional/reference.csv", CSV, "Widget | 200 | Q2"),
        ],
        citations=[
            _citation(1, SOURCE, PAGE, "Private alpha"),
            _citation(2, SOURCE, PAGE, "Private beta"),  # elsewhere, labeled target
            _citation(3, SOURCE, PAGE, "repeat marker"),  # matched but nonunique
            _citation(4, "/fictional/reference.pptx", SLIDE, "title"),
            _citation(5, "/fictional/reference.docx", SECTION, "wording café"),
            _citation(6, "/fictional/reference.xlsx", SHEET, "500 | Q1"),
            _citation(7, "/fictional/reference.csv", CSV, "200 | Q2"),
            _citation(8, "/fictional/reference.docx", SECTION, "wording cafe\u0301"),
            _citation(9, SOURCE, None, "Private alpha"),
            _citation(10, SOURCE, {"kind": "page", "page": True}, "Private alpha"),
            _citation(11, SOURCE, PAGE, ""),
            _citation(12, "/other/reference.pdf", PAGE, "Private alpha", title=SOURCE),
            _citation(13, SOURCE, {"kind": "page", "page": 3}, "Private beta"),
            _citation(14, SOURCE, {"kind": "page", "page": 4}, "unknown"),
        ],
    )
    report = score_citation_fidelity(fixture)
    total = report["overall"]
    assert total["citations"] == 14
    assert total["compared_at_labeled_location"] == 8
    assert total["matched"] == 6
    assert total["matched_nonunique_across_labeled_locations"] == 1
    assert total["literal_fidelity"] == 0.75
    assert total["labeled_comparison_coverage"] == 0.571429
    assert total["statuses"] == {
        "literal_match": 6, "display_truncated_match": 0, "different_labeled_location": 1,
        "excerpt_at_other_labeled_location": 1, "excerpt_not_in_labeled_span": 1, "unlabeled_source": 1, "unlabeled_location": 1,
        "missing_locator": 1, "invalid_locator": 1, "missing_excerpt": 1,
    }
    for kind in ("slide", "sheet", "csv"):
        assert report["by_locator_kind"][kind]["literal_fidelity"] == 1
    assert report["by_locator_kind"]["section"]["literal_fidelity"] == 0.5
    assert report["by_locator_kind"]["invalid"]["literal_fidelity"] is None
    exported = json.dumps(report)
    for private in (SOURCE, "Private alpha", PROFILE, "answer-1", "Revenue", "S1"):
        assert private not in exported


def test_truncation_only_for_native_display_boundary_and_actual_continuation():
    long = "A" * 300 + "B" * 100 + "C"
    fixture = _bundle(
        [_reference(SOURCE, PAGE, long, "Q" * 300, "literal ellipsis …")],
        [
            _citation(1, SOURCE, PAGE, truncate(long, 300)),
            _citation(2, SOURCE, PAGE, truncate(long, 400)),
            _citation(3, SOURCE, PAGE, truncate(long, 299)),
            _citation(4, SOURCE, PAGE, "Q" * 300 + " …"),
            _citation(5, SOURCE, PAGE, "literal ellipsis …"),
            _citation(6, SOURCE, PAGE, "A" * 300 + "..."),
            _citation(7, SOURCE, PAGE, "A" * 300 + " … fabricated"),
        ],
    )
    report = score_citation_fidelity(fixture)["overall"]
    assert report["statuses"]["display_truncated_match"] == 2
    assert report["statuses"]["literal_match"] == 1
    assert report["statuses"]["excerpt_not_in_labeled_span"] == 4


def test_no_join_across_spans_no_substitute_locator_range():
    fixture = _bundle(
        [
            _reference(SOURCE, PAGE, "alpha", "beta"),
            _reference("/fictional/revenue.xlsx", SHEET, "rows of interest"),
        ],
        [
            _citation(1, SOURCE, PAGE, "alpha beta"),
            _citation(2, "/fictional/revenue.xlsx", {**SHEET, "end_row": 3}, "rows of interest"),
        ],
    )
    report = score_citation_fidelity(fixture)["overall"]
    assert report["compared_at_labeled_location"] == 1
    assert report["statuses"]["excerpt_at_other_labeled_location"] == 1
    assert report["statuses"]["excerpt_not_in_labeled_span"] == 1
    assert report["matched"] == 0


def test_turn_scoped_repeated_refs_and_empty_answers_are_visible():
    fixture = _bundle(citations=[_citation(1, SOURCE, PAGE, "alpha")])
    fixture["turns"] += [
        {"id": "answer-2", "outcome": "answered", "citations": []},
        {"id": "abstention", "outcome": "abstained", "citations": [_citation(1, SOURCE, PAGE2, "beta")]},
        {"id": "failure", "outcome": "failed", "citations": []},
        {"id": "unscored", "outcome": "unscored", "citations": []},
    ]
    report = score_citation_fidelity(fixture)
    assert report["turn_outcomes"] == {"answered": 2, "abstained": 1, "failed": 1, "unscored": 1}
    assert report["turns_without_citations"] == {"answered": 1, "abstained": 0, "failed": 1, "unscored": 1}
    assert report["overall"]["matched"] == 2
    empty = score_citation_fidelity(_bundle())
    assert empty["overall"]["literal_fidelity"] is None
    assert empty["overall"]["labeled_comparison_coverage"] is None
    assert empty["turns_without_citations"]["answered"] == 1


def test_duplicate_exact_citations_separate_refs_visible_without_cross_turn_dedup():
    fixture = _bundle(citations=[
        _citation(1, SOURCE, PAGE, "alpha"),
        _citation(2, SOURCE, PAGE, "alpha"),
    ])
    fixture["turns"].append({
        "id": "second-turn", "outcome": "answered",
        "citations": [_citation(1, SOURCE, PAGE, "alpha")],
    })
    report = score_citation_fidelity(fixture)["overall"]
    assert report["citations"] == report["matched"] == 3
    assert report["repeated_exact_citations_with_distinct_refs"] == 1


@pytest.mark.parametrize("mutation", [
    lambda data: data.update(schema="unknown"),
    lambda data: data.update(observed_profile="8" * 64),
    lambda data: data.update(reference_profile=True, observed_profile=True),
    lambda data: data["references"].append(copy.deepcopy(data["references"][0])),
    lambda data: data["references"][0].update(locator=None),
    lambda data: data["references"][0].update(locator={"kind": "section", "section": "\ud800"}),
    lambda data: data["references"][0].update(segments=["same", "same"]),
    lambda data: data["references"][0].update(segments=["" for _ in range(MAX_SEGMENTS_PER_LOCATION + 1)]),
    lambda data: data["references"][0].update(segments=["x" * (MAX_SEGMENT_CHARS + 1)]),
    lambda data: data["references"][0].update(segments=["\ud800"]),
    lambda data: data["turns"].append(copy.deepcopy(data["turns"][0])),
    lambda data: data["turns"][0].update(outcome="truth"),
    lambda data: data["turns"][0]["citations"].append(copy.deepcopy(data["turns"][0]["citations"][0])),
    lambda data: data["turns"][0]["citations"][0].update(ref_id="S01"),
    lambda data: data["turns"][0]["citations"][0].update(arbitrary_path="/private"),
    lambda data: data["turns"][0]["citations"][0].update(snippet="\ud800"),
])
def test_strict_bundle_validation(mutation):
    fixture = _bundle(citations=[_citation(1, SOURCE, PAGE, "alpha")])
    mutation(fixture)
    with pytest.raises(CitationFidelityError):
        score_citation_fidelity(fixture)


def test_total_text_and_observation_limits_fail_closed():
    segments = [str(i).ljust(MAX_SEGMENT_CHARS, "X") for i in range(MAX_SEGMENTS_PER_LOCATION)]
    fixture = _bundle([
        _reference(SOURCE, {"kind": "page", "page": index + 1}, *segments)
        for index in range(9)
    ])
    with pytest.raises(CitationFidelityError, match="text budget"):
        score_citation_fidelity(fixture)
    fixture = _bundle()
    fixture["turns"] = [
        {"id": f"case-{i}", "outcome": "answered", "citations": [
            _citation(j + 1, SOURCE, PAGE, "alpha") for j in range(32)
        ]} for i in range(17)
    ]
    with pytest.raises(CitationFidelityError, match="observation limit"):
        score_citation_fidelity(fixture)


def test_bundled_synthetic_fixture_is_explicitly_partial():
    path = Path(__file__).parent / "fixtures" / "citation_fidelity_v1.json"
    result = score_citation_fidelity_file(path)
    assert result["overall"]["citations"] == 10
    assert result["overall"]["matched"] == 5
    assert result["overall"]["unscored"] == 3
    assert result["overall"]["compared_at_labeled_location"] == 7
    assert result["overall"]["literal_fidelity"] == 0.714286
    assert result["overall"]["labeled_comparison_coverage"] == 0.7
    assert result["turns_without_citations"]["answered"] == 1


def test_local_fixture_reader_duplicate_nonfinite_size_and_symlink(tmp_path):
    path = tmp_path / "fixture.json"
    data = _bundle(citations=[_citation(1, SOURCE, PAGE, "alpha")])
    path.write_text(json.dumps(data), encoding="utf-8")
    assert score_citation_fidelity_file(path) == score_citation_fidelity(data)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(CitationFidelityError, match="regular local file"):
        score_citation_fidelity_file(link)
    path.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
    with pytest.raises(CitationFidelityError, match="duplicate"):
        score_citation_fidelity_file(path)
    path.write_text('{"data":NaN}', encoding="utf-8")
    with pytest.raises(CitationFidelityError, match="non-finite"):
        score_citation_fidelity_file(path)
    path.write_bytes(b" " * (MAX_FIXTURE_BYTES + 1))
    with pytest.raises(CitationFidelityError, match="size"):
        score_citation_fidelity_file(path)


def test_real_csv_parser_index_retrieval_and_answer_against_independent_reference(app_config, tmp_path):
    # Actual CSV parsing, chunking, local Tantivy/LanceDB and citation projection.
    # Literal expected text and locator are independently authored, not copied
    # from parser/index/answer output. Providers are deterministic test doubles.
    path = tmp_path / "budget.csv"
    path.write_text("product,amount\nquartz,729\nindigo,451\n", encoding="utf-8")
    doc = parse_file(path, offline=True)
    app_config.generation.verify_answers = False
    app_config.agent.evidence_grading = False
    app_config.agent.query_intelligence = False
    app_config.rerank.provider = "none"
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": "The quartz amount is 729. [S1]"}])
    assert svc.pipeline.index_documents([doc], with_graph=False).indexed == 1
    result = svc.query("quartz", mode="lexical", use_cache=False)
    assert len(result.citations) == 1
    location = {"kind": "csv", "start_row": 2, "end_row": 2, "start_col": 1, "end_col": 2}
    fixture = _bundle(
        [_reference(doc.source, location, "quartz | 729")],
        [asdict(citation) for citation in result.citations],
    )
    assert score_citation_fidelity(fixture)["overall"]["literal_fidelity"] == 1
    fixture["turns"][0]["citations"][0]["locator"] = {**location, "end_col": 3}
    report = score_citation_fidelity(fixture)["overall"]
    assert report["literal_fidelity"] is None
    assert report["statuses"]["excerpt_at_other_labeled_location"] == 1
