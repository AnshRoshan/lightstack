"""Bounded local graph ranking must prefer query-linked evidence to insertion order."""

import json

import numpy as np
import pytest

from lightstack.graphrag.search import format_local_context, local_search
from lightstack.stores.graph.sqlite_graph import SQLiteGraphStore
from lightstack.stores.vector import VectorStore
from lightstack.types import ChunkExtraction, ExtractedEntity, ExtractedRelation


def _add(graph, rows, cid, entities, relations, *, locator=None):
    graph.upsert_extraction(
        ChunkExtraction(
            entities=[ExtractedEntity(name) for name in entities],
            relationships=[ExtractedRelation(source, target, predicate) for source, target, predicate in relations],
        ),
        cid, "doc-" + cid,
    )
    rows.append({
        "id": cid, "doc_id": "doc-" + cid, "source": cid + ".txt", "ordinal": 0, "title": cid,
        "text": " ; ".join([*entities, *(predicate for _, _, predicate in relations)]),
        "context": "", "meta": json.dumps({"locator": locator}),
    })


@pytest.mark.parametrize(
    ("predicate", "query_term", "distractor"),
    [
        ("supplies", "supplies", "oversupplies"),
        ("ÉTABLIT", "e\u0301tablit", "préétablit"),
    ],
)
def test_query_related_late_relation_beats_hub_noise_before_candidate_cap(
    tmp_path, predicate, query_term, distractor,
):
    graph = SQLiteGraphStore(tmp_path / "graph")
    vector = VectorStore(tmp_path / "vec")
    rows = []
    try:
        # The desired relation is inserted last, beyond the old 400-edge cap.
        # Whole-word matching excludes substring distractions before fanout.
        for i in range(410):
            cid = f"noise-{i:03d}"
            target = f"Topic {i:03d}"
            _add(graph, rows, cid, ["Alpha", target], [("Alpha", target, distractor)])
        locator = {"kind": "page", "page": 17}
        _add(
            graph, rows, "relevant", ["Alpha", "Beta"], [("Alpha", "Beta", predicate)],
            locator=locator,
        )
        vector.add(rows, np.ones((len(rows), 2), dtype=np.float32))
        query = f"Alpha {query_term}?"
        context, items = local_search(graph, vector, query, top_k=1)
        assert [item.chunk_id for item in items] == ["relevant"]
        assert items[0].locator == locator
        assert f"RELATION: Alpha -[{predicate}]-> Beta" in context
        assert graph.neighborhood(query)["chunk_ids"][0] == "relevant"
    finally:
        graph.close()


def test_seed_coverage_preserves_evidence_without_an_extracted_relationship(tmp_path):
    graph = SQLiteGraphStore(tmp_path / "graph")
    vector = VectorStore(tmp_path / "vec")
    rows = []
    try:
        # A source mentioning both queried entities is itself evidence, even
        # if its extractor found no relation. Many unrelated direct edges
        # must not force that source outside the candidate cap.
        for i in range(45):
            target = f"Topic {i:03d}"
            _add(graph, rows, f"noise-{i:03d}", ["Alpha", target], [("Alpha", target, "mentions")])
        _add(graph, rows, "direct-co-mention", ["Alpha", "Beta"], [])
        vector.add(rows, np.ones((len(rows), 2), dtype=np.float32))
        _, items = local_search(graph, vector, "Alpha Beta", top_k=1)
        assert [item.chunk_id for item in items] == ["direct-co-mention"]
        assert items[0].locator is None
        assert graph.neighborhood("Alpha Beta")["chunk_ids"][0] == "direct-co-mention"
    finally:
        graph.close()


def test_graph_expansion_has_a_hard_hop_bound(tmp_path):
    graph = SQLiteGraphStore(tmp_path / "graph")
    rows = []
    try:
        for i in range(6):
            source = "Start" if i == 0 else f"Hop {i}"
            target = f"Hop {i + 1}"
            _add(graph, rows, f"edge-{i}", [source, target], [(source, target, "leads")])
        neighborhood = graph.neighborhood("Start", max_hops=999)
        assert neighborhood["chunk_ids"] == ["edge-0", "edge-1", "edge-2"]
        assert all(node["name"] not in {"Hop 4", "Hop 5", "Hop 6"} for node in neighborhood["entities"])
    finally:
        graph.close()


def test_tied_evidence_is_ranked_by_stable_id_not_insertion_order(tmp_path):
    graph = SQLiteGraphStore(tmp_path / "graph")
    rows = []
    try:
        _add(graph, rows, "b", ["Alpha", "Beta"], [("Alpha", "Beta", "supplies")])
        _add(graph, rows, "a", ["Alpha", "Gamma"], [("Alpha", "Gamma", "supplies")])
        neighborhood = graph.neighborhood("Alpha supplies")
        assert neighborhood["chunk_ids"] == ["a", "b"]
        assert [rel["chunk_id"] for rel in neighborhood["relations"]] == ["a", "b"]
    finally:
        graph.close()


def test_ranked_relations_precede_incidental_descriptions_in_model_context():
    neighborhood = {
        "seeds": [{"id": "a"}],
        "entities": [
            {"id": "a", "name": "Alpha", "type": "entity", "description": "query anchor"},
            {"id": "b", "name": "Beta", "type": "entity", "description": "neighbor detail"},
        ],
        "relations": [{"src": "a", "dst": "b", "rel": "supplies"}],
    }
    context = format_local_context(neighborhood)
    assert context.index("query anchor") < context.index("RELATION:") < context.index("neighbor detail")
