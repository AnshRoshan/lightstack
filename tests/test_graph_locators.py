"""Graph retrieval projects original indexed source locations, not inferred ones."""

import json

import numpy as np

from lightstack.graphrag.search import global_search, local_search
from lightstack.stores.graph.sqlite_graph import SQLiteGraphStore
from lightstack.stores.vector import VectorStore
from lightstack.types import ChunkExtraction, ExtractedEntity, ExtractedRelation, LLMResult


def test_graph_retrieval_preserves_each_chunk_location(tmp_path):
    graph = SQLiteGraphStore(tmp_path / "graph")
    vector = VectorStore(tmp_path / "vector")
    sources = [
        ("c1", "d1", "notes.pdf", {"kind": "page", "page": 7}),
        ("c2", "d2", "accounts.xlsx", {"kind": "sheet", "sheet": "Summary", "start_row": 12,
                                       "end_row": 19, "start_col": 1, "end_col": 3}),
        ("c3", "d3", "old.pdf", {"kind": "page", "page": 0}),
        ("c4", "d4", "legacy.md", None),
    ]
    rows = []
    for cid, did, filename, locator in sources:
        graph.upsert_extraction(
            ChunkExtraction(
                entities=[ExtractedEntity("Alpha"), ExtractedEntity("Beta")],
                relationships=[ExtractedRelation("Alpha", "Beta", "contains")],
            ),
            cid, did,
        )
        rows.append({
            "id": cid, "doc_id": did, "source": filename, "ordinal": 0, "title": filename,
            "text": f"Alpha contains Beta, source {filename}", "context": "",
            "meta": json.dumps({"locator": locator}) if locator is not None else "{}",
        })
    vector.add(rows, np.eye(len(rows), dtype=np.float32))
    try:
        _, items = local_search(graph, vector, "alpha", top_k=4)
        found = {item.chunk_id: item for item in items}
        assert set(found) == {"c1", "c2", "c3", "c4"}
        assert found["c1"].locator == sources[0][3]
        assert found["c2"].locator == sources[1][3]
        assert found["c3"].locator is None
        assert found["c4"].locator is None
        assert found["c1"].source == "notes.pdf"
        assert found["c2"].source == "accounts.xlsx"
        assert all(item.origin == "graph" for item in items)
    finally:
        graph.close()


def test_global_summary_does_not_claim_precise_location(tmp_path):
    class SummaryLLM:
        def chat(self, *_args, **_kwargs):
            return LLMResult(content="A general overview.")
    graph = SQLiteGraphStore(tmp_path / "graph")
    try:
        graph.save_communities([{
            "member_ids": ["example"],
            "summary": "Page 7 contains the results.",
            "keywords": ["results"],
            "locator": {"kind": "page", "page": 7},
        }])
        _, items = global_search(graph, SummaryLLM(), "results")
        assert len(items) == 1
        assert items[0].origin == "community"
        assert items[0].locator is None
    finally:
        graph.close()
