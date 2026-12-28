"""Graph evidence must remain attributable to the provider input that produced it."""

import json
from types import SimpleNamespace

import pytest

from lightstack.errors import ProviderError
from lightstack.graphrag.extract import extract_chunks, extraction_key
from lightstack.graphrag.search import local_search
from lightstack.stores.graph.sqlite_graph import SQLiteGraphStore
from lightstack.types import Chunk, ChunkExtraction, ExtractedEntity, ExtractedRelation, LLMResult


class Responses:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        value = next(self.outputs)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, LLMResult) else SimpleNamespace(content=value)


def graph_json(name):
    return json.dumps({"entities": [{"name": name}] if name else [], "relationships": []})


def chunk(body, title=""):
    return Chunk("c", "doc", 0, body, metadata={"title": title})


@pytest.fixture
def store(tmp_path):
    graph = SQLiteGraphStore(tmp_path)
    yield graph
    graph.close()


def test_distinct_input_with_shared_intro_and_different_titles(store):
    chunks = [chunk("a" * 512 + tail, title) for tail, title in [("x", "A"), ("y", "A"), ("y", "B")]]
    llm = Responses([graph_json("first"), graph_json("second"), graph_json("third")])
    expected = ["first", "second", "third"]
    for _ in range(2):
        result = extract_chunks(llm, chunks, cache=store, model_name="model-a", workers=1)
        assert [r.entities[0].name for r in result] == expected
    assert llm.calls == 3
    assert extraction_key(chunks[0], "model-a") != extraction_key(chunks[0], "model-b")


def test_same_rendered_prompt_coalesces_but_results_are_independent(store):
    chunks = [chunk("x" * 6100 + tail) for tail in ("one", "two")]
    llm = Responses([graph_json("same")])
    result = extract_chunks(llm, chunks, cache=store, workers=2)
    assert llm.calls == 1
    result[0].entities.clear()
    assert result[1].entities[0].name == "same"


@pytest.mark.parametrize("bad", [TimeoutError(), "not JSON", '{"entities":[]}'])
def test_failure_is_retried_but_valid_empty_is_cached(store, bad):
    item = chunk("no entity")
    llm = Responses([bad, graph_json("")])
    for _ in range(3):
        assert extract_chunks(llm, [item], cache=store)[0] == ChunkExtraction()
    assert llm.calls == 2


def test_malformed_persisted_record_is_replaced(store):
    item = chunk("A useful source")
    store.cache_put(extraction_key(item, "a"), "not JSON")
    llm = Responses([graph_json("source")])
    assert extract_chunks(llm, [item], cache=store, model_name="a")[0].entities[0].name == "source"


def test_multitoken_seed_and_human_readable_evidence(store):
    store.upsert_extraction(
        ChunkExtraction(
            entities=[ExtractedEntity("Alpha suite"), ExtractedEntity("Example project"), ExtractedEntity("Alpha")],
            relationships=[ExtractedRelation("Alpha suite", "Example project", "contains")],
        ),
        "c1", "d1",
    )
    neighborhood = store.neighborhood("alpha suite", limit=1, max_hops=2)
    assert [x["name"] for x in neighborhood["seeds"]] == ["Alpha suite"]
    assert neighborhood["chunk_ids"] == ["c1"]
    assert len(neighborhood["relations"]) == 1
    assert store.neighborhood("unused_%")["seeds"] == []
    context, _ = local_search(store, None, "alpha suite")
    assert "RELATION: Alpha suite -[contains]-> Example project" in context


def test_failed_community_refresh_keeps_last_complete_snapshot(store):
    previous = [{"summary": "known summary", "member_ids": ["e1"], "keywords": ["known"]}]
    store.save_communities(previous)
    with pytest.raises(TypeError):
        store.save_communities([{"summary": "partial"}, {"keywords": [object()]}])
    assert [c["summary"] for c in store.community_summaries()] == ["known summary"]


def test_failed_chunk_write_rolls_back_previous_entities(store):
    import sqlite3

    extraction = ChunkExtraction(entities=[ExtractedEntity("Valid"), ExtractedEntity("Invalid")])
    extraction.entities[-1].description = object()
    with pytest.raises(sqlite3.ProgrammingError):
        store.upsert_extraction(extraction, "c", "d")
    store.cache_put("unrelated", "value")
    assert store.stats()["entities"] == 0


def test_strict_indexing_retries_only_failed_extractions(store):
    chunks = [chunk("ok"), chunk("failed")]
    llm = Responses([graph_json("known"), TimeoutError(), graph_json("")])
    with pytest.raises(ProviderError, match="extraction incomplete"):
        extract_chunks(llm, chunks, cache=store, workers=1, require_complete=True)
    first, second = extract_chunks(llm, chunks, cache=store, workers=1, require_complete=True)
    assert first.entities[0].name == "known"
    assert second == ChunkExtraction()
    assert llm.calls == 3

@pytest.mark.parametrize(
    "bad_payload", [
        '{"entities":[{}],"relationships":[]}',
        '{"entities":[{"name":null}],"relationships":[]}',
        '{"entities":[42],"relationships":[]}',
        '{"entities":[],"relationships":[{}]}',
        '{"entities":[{"name":"Alpha"}],"relationships":[{"source":"Alpha","target":"Missing"}]}',
    ],
)
def test_reject_nonempty_lists_without_usable_evidence(store, bad_payload):
    item = chunk("A source")
    llm = Responses([bad_payload, graph_json("")])
    with pytest.raises(ProviderError, match="extraction incomplete"):
        extract_chunks(llm, [item], cache=store, require_complete=True)
    assert store.cache_get(extraction_key(item, "?")) is None
    for _ in range(2):
        assert extract_chunks(llm, [item], cache=store, require_complete=True)[0] == ChunkExtraction()
    assert llm.calls == 2


@pytest.mark.parametrize("reason", ["length", "content_filter", "tool_calls"])
def test_complete_json_from_incomplete_provider_turn_does_not_poison_cache(store, reason):
    item = chunk("Another source")
    llm = Responses([LLMResult(content=graph_json("premature"), finish_reason=reason), graph_json("valid")])
    with pytest.raises(ProviderError, match="extraction incomplete"):
        extract_chunks(llm, [item], cache=store, require_complete=True)
    assert store.cache_get(extraction_key(item, "?")) is None
    assert extract_chunks(llm, [item], cache=store, require_complete=True)[0].entities[0].name == "valid"


def test_tolerates_mixed_invalid_entities_and_relations_when_both_lists_have_usable_evidence(store):
    item = chunk("Relationships across a source")
    llm = Responses([json.dumps({
        "entities": [{"name": "Alpha"}, {"name": "Beta"}, {"name": None}],
        "relationships": [
            {"source": "Alpha", "target": "Beta", "relation": "contains"},
            {"source": "Alpha", "target": "Missing"},
        ],
    })])
    result = extract_chunks(llm, [item], cache=store, require_complete=True)[0]
    assert [e.name for e in result.entities] == ["Alpha", "Beta"]
    assert len(result.relationships) == 1
