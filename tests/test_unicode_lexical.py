"""Opt-in Unicode lexical search preserves raw source and strict identifiers."""

from __future__ import annotations

import json
import unicodedata

import pytest
import tantivy

from lightstack.agent.query_intel import matches_exact_identifier
from lightstack.errors import StoreError
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.stores.lexical import (
    LEGACY_PROFILE,
    UNICODE_PROFILE,
    LexicalStore,
    lexical_profile_for_schema,
)

_WORD_PAIRS = [
    ("कानून", "कानान"),
    ("नीति", "नीता"),
    ("सुरक्षा", "सुरक्षी"),
    ("प्रवेश", "प्रवेशी"),
    ("अधिकार", "अधिकारिक"),
    ("আইন", "আইনী"),
    ("নিরাপত্তা", "নিরাপত্তী"),
    ("নীতি", "নীতা"),
    ("ภาษาไทย", "ภาษาไทยดี"),
    ("عَرَبِيّ", "عربي"),
]


def row(key, text, *, kind="chunk", title="", locator=None):
    return {
        "id": key, "kind": kind, "doc_id": key.split("-")[0], "title": title,
        "body": text, "source": "original.pdf",
        "meta": json.dumps({"locator": locator}) if locator else "{}",
    }


@pytest.mark.parametrize(("query", "decoy"), _WORD_PAIRS)
def test_unicode_words_keep_marks_and_reject_partial_tokens(tmp_path, query, decoy):
    store = LexicalStore(tmp_path, profile=UNICODE_PROFILE)
    locator = {"kind": "page", "page": 7}
    source = row("target", f"{query} section", title="exact", locator=locator)
    store.add([row("noise", (decoy + " ") * 8), source])
    hits = search_chunks(store, query, top_k=10)
    assert [hit.chunk_id for hit in hits] == ["target"]
    assert hits[0].text == source["body"]
    assert hits[0].locator == locator


@pytest.mark.parametrize("canonical", ["café", "Ångström", "Ελλάδα", "한글"])
def test_normalized_derived_fields_match_without_rewriting_source(tmp_path, canonical):
    original = unicodedata.normalize("NFD", canonical)
    store = LexicalStore(tmp_path, profile=UNICODE_PROFILE)
    store.add([row("a", original, title=original)])
    for query in (canonical, original):
        hit = search_chunks(store, query, top_k=1)[0]
        assert hit.text == hit.title == original
    assert store.get_by_ids(["a"])[0]["text"] == original
    assert lexical_profile_for_schema(store._open().schema) == UNICODE_PROFILE


@pytest.mark.parametrize(("original", "changed"), [(LEGACY_PROFILE, UNICODE_PROFILE), (UNICODE_PROFILE, LEGACY_PROFILE)])
@pytest.mark.parametrize("nonempty", [False, True])
def test_profile_mismatch_requires_explicit_reset_even_if_empty(tmp_path, original, changed, nonempty):
    first = LexicalStore(tmp_path, profile=original)
    if nonempty:
        first.add([row("x", "original text")])
    else:
        first._open()
    other = LexicalStore(tmp_path, profile=changed)
    with pytest.raises(StoreError, match="explicit reset and re-index"):
        other.validate_profile()
    with pytest.raises(StoreError, match="lexical profile mismatch"):
        other.search("original")
    with pytest.raises(StoreError, match="lexical profile mismatch"):
        other.add([row("overwrite", "must not be written")])
    assert first.count() == int(nonempty)
    if nonempty:
        assert first.get_by_ids(["x"])[0]["text"] == "original text"


@pytest.mark.parametrize("profile", [LEGACY_PROFILE, UNICODE_PROFILE])
def test_ascii_identifier_candidates_keep_exact_raw_boundary_validation(tmp_path, profile):
    store = LexicalStore(tmp_path, profile=profile)
    store.add([
        row("wrong-1", "CODE-42120"),
        row("wrong-2", "CODE 4212"),
        row("wrong-3", "PREFIX-CODE-4212"),
        row("right", "CODE-4212"),
    ])
    candidates = store.search_identifier_candidates("CODE-4212", top_k=10)
    retained = [item["id"] for item in candidates if matches_exact_identifier("CODE-4212", item["text"])]
    assert retained == ["right"]
    assert store.search_identifier_candidates("CODE-42120", top_k=10)
    assert store.search_identifier_candidates("invalid identifier", top_k=10) == []


def test_reopen_registers_analyzer_and_page_filter_stays_exact(tmp_path):
    first = LexicalStore(tmp_path, profile=UNICODE_PROFILE)
    first.add([row("page-1", "कानून", kind="page"), row("chunk-1", "कानून", locator={"kind": "page", "page": 2})])
    reopened = LexicalStore(tmp_path, profile=UNICODE_PROFILE)
    reopened.validate_profile()
    assert [x["id"] for x in reopened.search("कानून", kind="chunk")] == ["chunk-1"]
    reopened.add([row("added-1", "নিরাপত্তা")])
    assert [x["id"] for x in reopened.search("নিরাপত্তা")] == ["added-1"]
    reopened.delete_doc("chunk")
    assert reopened.search("कानून", kind="chunk") == []
    assert [x["id"] for x in reopened.search("कानून", kind="page")] == ["page-1"]


@pytest.mark.parametrize("profile", [LEGACY_PROFILE, UNICODE_PROFILE])
def test_validation_without_index_does_not_create_artifacts(tmp_path, profile):
    store = LexicalStore(tmp_path, profile=profile)
    store.validate_profile()
    assert not store.dir.exists()
    assert store.count() == 0


def test_unknown_schema_never_admitted(tmp_path):
    store = LexicalStore(tmp_path)
    store.dir.mkdir()
    b = tantivy.SchemaBuilder()
    b.add_text_field("body")
    index = tantivy.Index(b.build(), path=str(store.dir))
    index.writer().commit()
    assert lexical_profile_for_schema(index.schema) is None
    with pytest.raises(StoreError, match="index=unknown"):
        store.validate_profile()


@pytest.mark.parametrize("profile", ["unicode", "auto", ""])
def test_unknown_profile_rejected(tmp_path, profile):
    with pytest.raises(ValueError, match="unsupported lexical profile"):
        LexicalStore(tmp_path, profile=profile)


def test_service_profile_mismatch_before_ingest_or_query_cache(app_config, tmp_path):
    from conftest import FakeEmbeddings, FakeLLM

    from lightstack.cache import corpus_cache_revision
    from lightstack.service import LightStack

    source = tmp_path / "unicode.md"
    source.write_text("प्राप्ति क्रमांक १२३", encoding="utf-8")
    app_config.graph.enabled = False
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([source], with_graph=False).indexed == 1
    revision = corpus_cache_revision(svc.root)
    # Reopening with a different index profile must not mutate the prior corpus
    # or allow an old cached answer or model call to bypass the gate.
    other_cfg = app_config.model_copy(deep=True)
    other_cfg.index.lexical_profile = UNICODE_PROFILE
    other = LightStack(other_cfg)
    other._embeddings = FakeEmbeddings()
    other._llm = FakeLLM([])
    source.write_text("new text", encoding="utf-8")
    with pytest.raises(StoreError, match="lexical profile mismatch"):
        other.ingest([source], with_graph=False)
    events = list(other.stream_query("प्राप्ति", mode="lexical"))
    assert events[0]["code"] == "lexical_profile_mismatch"
    assert corpus_cache_revision(svc.root) == revision
    other.reset()
    assert other.ingest([source], with_graph=False).indexed == 1
    assert other.lexical.profile == UNICODE_PROFILE
