"""Exact stored document positions survive local retrieval without guessing."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import tantivy

from lightstack.retrieval.lexical_rag import search_chunks, search_pages
from lightstack.retrieval.vector_rag import hybrid_search, rrf, semantic_search
from lightstack.stores.lexical import LexicalStore
from lightstack.stores.vector import VectorStore
from lightstack.types import RetrievedItem


def _meta(locator):
    return json.dumps({"locator": locator})


def _lex_row(key, meta, kind="chunk"):
    return {
        "id": key,
        "kind": kind,
        "doc_id": "doc",
        "title": "fixture",
        "body": "shared evidence needle",
        "source": "/fictional/guide.pdf",
        "meta": meta,
    }


def _vector_row(row):
    return {
        "id": row["id"],
        "doc_id": row["doc_id"],
        "ordinal": 0,
        "title": row["title"],
        "source": row["source"],
        "text": row["body"],
        "context": "",
        "meta": row["meta"],
    }


def _ram_lexical():
    # Real Tantivy schema, writer and reader; avoids a tempdir only for the lexical engine.
    store = object.__new__(LexicalStore)
    store._profile = "legacy-v1"
    store._index = tantivy.Index(store._schema())
    return store


class _Embedding:
    def embed(self, _texts):
        return np.array([[1.0, 0.0]], dtype=np.float32)


class _Reverse:
    def rerank(self, _query, items, **_kwargs):
        return list(reversed(items))


def test_real_tantivy_projects_valid_legacy_and_invalid_locations():
    lexical = _ram_lexical()
    locator = {"kind": "page", "page": 4}
    lexical.add([
        _lex_row("c literal: id", _meta(locator)),
        _lex_row("legacy", "{}"),
        _lex_row("invalid", _meta({"kind": "page", "page": 0})),
        _lex_row("malformed", "not-json"),
        _lex_row("whole-document", "{}", kind="page"),
    ])
    assert {hit.chunk_id: hit.locator for hit in search_chunks(lexical, "needle")} == {
        "c literal: id": locator, "legacy": None, "invalid": None, "malformed": None,
    }
    pages = search_pages(lexical, "needle")
    assert len(pages) == 1 and pages[0].chunk_id == "whole-document"
    assert pages[0].locator is None
    assert lexical.get_by_ids(["not-a-stored-id", "c literal: id"])[0]["locator"] == locator
    assert lexical.search("needle", kind="unknown-kind") == []


def test_real_vector_and_hybrid_preserve_location_and_legacy_none(tmp_path):
    locator = {"kind": "page", "page": 2}
    rows = [
        _lex_row("answer", _meta(locator)),
        _lex_row("legacy", "{}"),
        _lex_row("invalid", _meta({"kind": "page", "page": -1})),
    ]
    lexical = _ram_lexical()
    lexical.add(rows)
    vector = VectorStore(tmp_path)
    vector.add([_vector_row(row) for row in rows], np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32))
    actual = VectorStore(tmp_path)
    assert {row["id"]: row["locator"] for row in actual.get_by_ids(["answer", "legacy", "invalid"])} == {
        "answer": locator, "legacy": None, "invalid": None,
    }
    dense = semantic_search(_Embedding(), actual, "needle", top_k=3, reranker=_Reverse())
    fused = hybrid_search(_Embedding(), actual, lexical, "needle", top_k=3, reranker=_Reverse())
    for hits in (dense, fused):
        assert {hit.chunk_id: hit.locator for hit in hits} == {
            "answer": locator, "legacy": None, "invalid": None,
        }


def _item(locator, **kwargs):
    defaults = {
        "chunk_id": "chunk", "doc_id": "doc", "source": "guide.pdf",
        "text": "the same exact evidence", "title": "guide", "origin": "vector",
        "locator": locator,
    }
    defaults.update(kwargs)
    return RetrievedItem(**defaults)


def test_rrf_uses_matching_explicit_position_or_withholds_disagreement():
    a = _item({"kind": "page", "page": 2})
    absent = _item(None, origin="lexical")
    agrees = _item({"kind": "page", "page": 2}, origin="lexical")
    contradicts = _item({"kind": "page", "page": 3}, origin="lexical")
    assert rrf([[absent], [a]])[0].locator == a.locator
    fused = rrf([[a], [agrees]])[0]
    assert fused.locator == a.locator and fused.locator is not a.locator
    assert rrf([[a, contradicts], [agrees]])[0].locator is None
    assert rrf([[a], [contradicts]])[0].locator is None
    for different in (replace(absent, source="other.pdf"), replace(absent, text="different text")):
        assert rrf([[a], [different]])[0].locator is None
    disputed = rrf([[a], [contradicts]])[0]
    assert rrf([[disputed], [agrees]])[0].locator is None
    assert a.locator == {"kind": "page", "page": 2}


def test_rrf_keeps_distinct_anonymous_locations_when_identity_unavailable():
    a = _item({"kind": "page", "page": 2}, chunk_id="")
    b = _item({"kind": "page", "page": 9}, chunk_id="")
    assert [item.locator for item in rrf([[a, b]])] == [a.locator, b.locator]
