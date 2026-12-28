"""Exact hierarchy evidence stays separate from the ranked retrieval list."""

from __future__ import annotations

import json
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest

from lightstack.cache import mark_corpus_revision
from lightstack.metadata_filters import MetadataFilter
from lightstack.prompt_budget import PromptBudget
from lightstack.retrieval.hierarchical import (
    MAX_ADDITIONS,
    MAX_ANCHORS,
    expand_indexed_context,
    expand_stable_context,
)
from lightstack.service import LightStack
from lightstack.stores.lexical import LexicalStore
from lightstack.stores.vector import VectorStore
from lightstack.types import Document, DocumentSegment, RetrievedItem

_PAGE = {"kind": "page", "page": 2}


def _anchor(**kw):
    values = dict(chunk_id="anchor", doc_id="doc", source="guide.pdf", title="Guide",
                  text="This is the original evidence.", locator=dict(_PAGE), score=0.42)
    values.update(kw)
    return RetrievedItem(**values)


def _row(item, ordinal=7, **kw):
    values = dict(id=item.chunk_id, doc_id=item.doc_id, source=item.source, title=item.title,
                  text=item.text, locator=item.locator, ordinal=ordinal)
    values.update(kw)
    return values


def _parent(item, **kw):
    values = _row(item, id="segment", kind="page", text="Earlier fact. " + item.text + " Later fact.")
    values.update(kw)
    return values


def test_disabled_and_unlocated_do_not_read_stores():
    anchors, neighbors, parents = Mock(), Mock(), Mock()
    assert expand_indexed_context([_anchor()], anchors, neighbors, parents) == []
    assert expand_indexed_context([_anchor(locator=None)], anchors, neighbors, parents, enabled=True) == []
    assert not anchors.mock_calls and not neighbors.mock_calls and not parents.mock_calls


def test_exact_adjacent_and_unique_containing_parent_keep_anchor_unchanged():
    item = _anchor()
    before = asdict(item)
    anchors = Mock(return_value=[_row(item)])
    neighbors = Mock(return_value=[
        _row(item, 6, id="prev", text="Adjacent chunk", locator={"kind": "page", "page": 1}),
        _row(item, 8, id="next", text="Next text"),
    ])
    parents = Mock(return_value=[_parent(item)])
    added = expand_indexed_context([item], anchors, neighbors, parents, enabled=True)
    assert [(a.relation, a.item.chunk_id, a.item.origin) for a in added] == [
        ("previous", "prev", "context"), ("next", "next", "context"), ("parent", "segment", "context"),
    ]
    assert [a.item.locator for a in added] == [{"kind": "page", "page": 1}, _PAGE, _PAGE]
    assert all(a.anchor_id == item.chunk_id for a in added)
    assert asdict(item) == before
    anchors.assert_called_once_with(["anchor"])
    neighbors.assert_called_once_with("doc", "guide.pdf", [6, 8])
    parents.assert_called_once_with("doc", "guide.pdf", _PAGE)


@pytest.mark.parametrize("change", [
    {"source": "other.pdf"}, {"text": "changed"}, {"doc_id": "wrong"}, {"locator": None},
    {"ordinal": True}, {"locator": {"kind": "page", "page": 5}},
])
def test_mismatched_anchor_fails_closed_before_any_expansion(change):
    item = _anchor()
    neighbors, parents, degraded = Mock(), Mock(), Mock()
    assert not expand_indexed_context(
        [item], lambda _: [_row(item, **change)], neighbors, parents,
        enabled=True, on_degraded=degraded,
    )
    assert not neighbors.mock_calls and not parents.mock_calls
    degraded.assert_called_once_with()


def test_cross_document_wrong_direction_and_ambiguous_parent_are_not_cited():
    item = _anchor()
    def neighbors(*_):
        return [
            _row(item, 6, id="wrong-doc", doc_id="foreign", text="foreign"),
            _row(item, 8, id="backwards", locator={"kind": "page", "page": 1}, text="wrong direction"),
        ]

    def parents(*_):
        return [_parent(item), _parent(item, id="ambiguous")]
    assert not expand_indexed_context([item], lambda _: [_row(item)], neighbors, parents, enabled=True)


@pytest.mark.parametrize("location,other", [
    ({"kind": "section", "section": "Chapter A"}, {"kind": "section", "section": "Chapter B"}),
    ({"kind": "sheet", "sheet": "Data", "start_row": 1, "end_row": 2, "start_col": 1, "end_col": 2},
     {"kind": "sheet", "sheet": "Data", "start_row": 3, "end_row": 4, "start_col": 1, "end_col": 2}),
])
def test_logical_locations_allow_only_the_same_observed_scope(location, other):
    item = _anchor(locator=location)
    found = expand_indexed_context(
        [item], lambda _: [_row(item)], lambda *_: [
            _row(item, 6, id="different", locator=other, text="outside"),
            _row(item, 8, id="same", text="inside"),
        ], enabled=True,
    )
    assert [entry.item.chunk_id for entry in found] == ["same"]
    assert found[0].item.locator == location


def test_bounded_lookups_byte_cap_and_ranked_duplicate_exclusion():
    rank = [_anchor(chunk_id=f"a{i}") for i in range(8)]
    anchors = Mock(return_value=[_row(item, i * 3 + 1) for i, item in enumerate(rank[:MAX_ANCHORS])])
    def neighbors(_doc, _source, ordinals):
        return [_row(rank[0], n, id=f"n{n}", text="whole text") for n in ordinals]
    result = expand_indexed_context(rank, anchors, neighbors, enabled=True)
    assert len(result) <= MAX_ADDITIONS
    anchors.assert_called_once_with([item.chunk_id for item in rank[:MAX_ANCHORS]])
    assert not expand_indexed_context(rank, anchors, neighbors, enabled=True, max_extra_bytes=20)
    assert not expand_indexed_context(rank, anchors,
                                      lambda *_: [_row(rank[1], 0)], enabled=True)


def test_lookup_outage_signals_degradation_without_replacing_anchor():
    item = _anchor()
    mark = Mock()
    failed = Mock(side_effect=RuntimeError("offline"))
    assert not expand_indexed_context([item], lambda _: [_row(item)], failed, enabled=True, on_degraded=mark)
    mark.assert_called_once_with()


def test_real_persisted_rows_supply_exact_provenance_without_file_access(tmp_path):
    item = _anchor()
    neighbors = [
        _row(item, 6, id="previous", text="Previous fact."),
        _row(item, 8, id="following", text="Following fact.", locator={"kind": "page", "page": 3}),
    ]
    rows = [_row(item), *neighbors]
    vector, lexical = VectorStore(tmp_path), LexicalStore(tmp_path)
    vector.add([
        {**{key: value for key, value in row.items() if key != "locator"},
         "context": "", "meta": json.dumps({"locator": row["locator"]})}
        for row in rows
    ], np.ones((3, 2), dtype=np.float32))
    parent = _parent(item)
    lexical.add([{**parent, "body": parent["text"], "meta": json.dumps({"locator": _PAGE})}])
    result = expand_indexed_context(
        [item], vector.context_anchors, vector.context_neighbors,
        lexical.context_parents, enabled=True,
    )
    assert [(r.relation, r.item.chunk_id, r.item.locator) for r in result] == [
        ("previous", "previous", _PAGE),
        ("next", "following", {"kind": "page", "page": 3}),
        ("parent", "segment", _PAGE),
    ]


def test_actual_store_accessors_quote_literal_source_and_leave_ambiguity_visible(tmp_path):
    item = _anchor(doc_id="Owner's guide", source="Owner's guide.pdf")
    wrong = _row(item, 6, id="foreign", source="other.pdf")
    good = _row(item, 6, id="previous", text="previous")
    rows = [_row(item), _row(item), wrong, good]
    vector, lexical = VectorStore(tmp_path), LexicalStore(tmp_path)
    vector.add([
        {**{key: value for key, value in row.items() if key != "locator"},
         "context": "", "meta": json.dumps({"locator": row["locator"]})}
        for row in rows
    ], np.ones((4, 2), dtype=np.float32))
    assert len(vector.context_anchors([item.chunk_id])) == 2
    assert [row["id"] for row in vector.context_neighbors(item.doc_id, item.source, [6])] == ["previous"]
    for row in [_parent(item), _parent(item, id="second"), _parent(item, id="wrong", source="other.pdf")]:
        lexical.add([{**row, "body": row["text"], "meta": json.dumps({"locator": _PAGE}, sort_keys=True)}])
    assert {r["id"] for r in lexical.context_parents(item.doc_id, item.source, _PAGE)} == {"segment", "second"}
    assert not expand_indexed_context(
        [item], vector.context_anchors, vector.context_neighbors, lexical.context_parents, enabled=True,
    )


def test_unstable_revision_withholds_all_supplements_and_dirty_root_skips_lookup():
    item = _anchor()
    anchor = Mock(return_value=[_row(item)])
    neighbors = Mock(return_value=[_row(item, 6, id="previous", text="previous")])
    parents = Mock(return_value=[])
    read_revision = Mock(side_effect=["ready:a", "ready:b"])
    mark = Mock()
    assert not expand_stable_context(
        [item], anchor, neighbors, parents, enabled=True,
        expected_revision="ready:a", read_revision=read_revision, on_degraded=mark,
    )
    mark.assert_called_once_with()
    anchor.assert_called_once()
    assert not expand_stable_context(
        [item], anchor, neighbors, parents, enabled=True,
        expected_revision=None, read_revision=read_revision, on_degraded=mark,
    )
    assert anchor.call_count == 1


def _live_service(config, answers):
    from conftest import FakeEmbeddings, FakeLLM

    config.agent.evidence_grading = False
    config.rerank.provider = "none"
    config.cache.enabled = False
    config.llm.context_window_tokens = 8192
    config.llm.max_tokens = 512
    service = LightStack(config)
    service._embeddings = FakeEmbeddings()
    service._llm = FakeLLM([{"content": answer} for answer in answers])
    segments = [
        DocumentSegment("Prior verified instruction.", {"kind": "page", "page": 1}),
        DocumentSegment("Unique needle CODE-4321 is here.", {"kind": "page", "page": 2}),
        DocumentSegment("Following maintenance fact.", {"kind": "page", "page": 3}),
    ]
    doc = Document("doc", "guide.pdf", "Guide", "\n".join(s.text for s in segments), segments=segments)
    assert service.pipeline.index_documents([doc], with_graph=False).indexed == 1
    return service


def test_real_direct_expansion_preserves_base_citation_and_adds_only_spare_context(app_config):
    service = _live_service(app_config, ["Baseline [S1].", "Expanded [S1][S2][S3]."])
    baseline = list(service.stream_query("needle", mode="lexical", top_k=1, use_cache=False))
    assert baseline[-1]["citations"][0]["locator"] == _PAGE
    service.cfg.agent.hierarchical_context = True
    varied = list(service.stream_query("needle", mode="lexical", top_k=1, use_cache=False))
    retrieval = next(e for e in varied if e["type"] == "retrieval")
    assert retrieval["ranked_count"] == 1 and retrieval["supplemental_count"] == 2
    assert varied[-1]["citations"][0] == baseline[-1]["citations"][0]
    assert [c["locator"]["page"] for c in varied[-1]["citations"]] == [2, 1, 3]
    assert "Supplemental indexed context:" in service.llm.calls[-1][0]["content"]
    assert PromptBudget.from_config(service.cfg.llm).fits(service.llm.calls[-1])
    assert len(service.llm.calls) == 2


@pytest.mark.parametrize("case", ["no-budget", "dirty", "filtered", "exact", "degraded"])
def test_direct_expansion_bypassed_when_scope_or_baseline_disallows_it(app_config, monkeypatch, case):
    service = _live_service(app_config, ["Baseline [S1]."])
    service.cfg.agent.hierarchical_context = True
    spy = Mock(side_effect=AssertionError("context lookup must not be attempted"))
    monkeypatch.setattr(service.vector, "context_anchors", spy)
    options = {}
    mode, question = "lexical", "needle"
    if case == "no-budget":
        service.cfg.llm.context_window_tokens = None
    elif case == "dirty":
        mark_corpus_revision(service.root, ready=False)
        embedding_spy = Mock(side_effect=AssertionError("dirty corpus must not invoke embeddings"))
        monkeypatch.setattr(service.embeddings, "embed", embedding_spy)
    elif case == "filtered":
        options["metadata_filter"] = MetadataFilter(doc_ids=["doc"])
    elif case == "exact":
        service.cfg.agent.fast_routing = True
        service.cfg.agent.query_intelligence = True
        mode, question = "auto", "CODE-4321"
    else:
        original = service._retrieve_direct
        def degrade(q, m, k, callback, **kw):
            callback()
            return original(q, m, k, callback, **kw)
        monkeypatch.setattr(service, "_retrieve_direct", degrade)
    events = list(service.stream_query(question, mode=mode, top_k=1, use_cache=False, **options))
    assert not spy.mock_calls
    assert not any(e.get("hierarchy_profile") for e in events)
    if case == "dirty":
        assert events[-1]["type"] == "done" and events[-1]["error_code"] == "corpus_recovery_required"
        assert not events[-1]["citations"] and not service.llm.calls and not embedding_spy.mock_calls
        return
    assert events[-1]["error"] is None and len(events[-1]["citations"]) == 1


def test_revision_change_during_direct_expansion_discards_all_supplements(app_config, monkeypatch):
    service = _live_service(app_config, ["Baseline [S1]."])
    service.cfg.agent.hierarchical_context = True
    original = service.vector.context_neighbors

    def mutate(*args):
        result = original(*args)
        mark_corpus_revision(service.root, ready=True)
        return result

    monkeypatch.setattr(service.vector, "context_neighbors", mutate)
    events = list(service.stream_query("needle", mode="lexical", top_k=1, use_cache=False))
    assert not any(e.get("hierarchy_profile") for e in events)
    assert events[-1]["retrieval_degraded"] and len(events[-1]["citations"]) == 1


def test_supplement_never_displaces_ranked_evidence_at_exact_budget_limit(app_config):
    service = _live_service(app_config, ["Baseline [S1].", "Baseline [S1]."])
    service.cfg.llm.context_window_tokens = 4096
    baseline = list(service._stream_direct("needle", "lexical", 1))
    budget = PromptBudget.from_config(service.cfg.llm)
    spare = budget.context_window_tokens - budget.completion_reserve - budget.estimate(service.llm.calls[-1])
    assert spare > 0
    service.cfg.agent.hierarchical_context = True
    expanded = list(service._stream_direct("needle" + "x" * spare, "lexical", 1, search_query="needle"))
    assert expanded[-1]["citations"] == baseline[-1]["citations"]
    assert not any(event.get("hierarchy_profile") for event in expanded)
    assert expanded[-1]["error"] is None and not expanded[-1].get("retrieval_degraded")
    assert budget.fits(service.llm.calls[-1])
