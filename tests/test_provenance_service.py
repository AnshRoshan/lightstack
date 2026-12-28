"""Exact locator persistence across the actual local indexes, service and cache."""

from conftest import FakeEmbeddings, FakeLLM

from lightstack.cache import SemanticCache
from lightstack.provenance import locator_from_meta
from lightstack.retrieval.lexical_rag import search_chunks, search_pages
from lightstack.service import LightStack
from lightstack.types import Document, DocumentSegment

_ALPHA = "Alpha dossier chronicled uniquely as tungsten."
_BETA = "Beta dossier features a violet monograph."


def _doc(*, page=2):
    return Document(
        "fixtureid", "local-fixture.pdf", "Fixture", _ALPHA + "\n\n" + _BETA,
        segments=[
            DocumentSegment(text=_ALPHA, locator={"kind": "page", "page": 1}),
            DocumentSegment(text=_BETA, locator={"kind": "page", "page": page}),
        ],
    )


def _service(app_config):
    app_config.generation.verify_answers = False
    app_config.agent.evidence_grading = False
    app_config.agent.query_intelligence = False
    app_config.rerank.provider = "none"
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([
        {"content": "The dossier has a monograph [S1]."},
        {"content": "The revised dossier has a monograph [S1]."},
    ])
    return svc


def test_indexed_locator_roundtrip_for_lexical_and_vector(app_config):
    svc = _service(app_config)
    assert svc.pipeline.index_documents([_doc()], with_graph=False).indexed == 1
    pages = search_pages(svc.lexical, "monograph")
    assert pages[0].locator == {"kind": "page", "page": 2}
    assert _ALPHA not in pages[0].text and pages[0].doc_id == "fixtureid"
    chunks = search_chunks(svc.lexical, "monograph")
    assert chunks[0].locator == pages[0].locator
    row = svc.vector.get_by_ids([chunks[0].chunk_id])[0]
    assert locator_from_meta(row["meta"]) == pages[0].locator
    assert svc.pipeline.index_documents([_doc()], with_graph=False).skipped == 1
    page_id = pages[0].chunk_id
    assert svc.pipeline.index_documents([_doc()], with_graph=False, force=True).indexed == 1
    assert search_pages(svc.lexical, "monograph")[0].chunk_id == page_id


def test_locator_change_reindexes_and_retires_old_cache(app_config):
    svc = _service(app_config)
    doc = _doc()
    assert svc.pipeline.index_documents([doc], with_graph=False).indexed == 1
    first = svc.query("monograph", mode="lexical")
    assert first.citations[0].locator == {"kind": "page", "page": 2}
    cached = list(svc.stream_query("monograph", mode="lexical"))[-1]
    assert cached["cached"] and cached["citations"][0]["locator"] == first.citations[0].locator

    # Identical joined text, but the actual segment location has moved.
    assert svc.pipeline.index_documents([_doc(page=7)], with_graph=False).indexed == 1
    new_answer = list(svc.stream_query("monograph", mode="lexical"))[-1]
    assert not new_answer.get("cached")
    assert new_answer["citations"][0]["locator"] == {"kind": "page", "page": 7}
    assert all(p.locator["page"] != 2 for p in search_pages(svc.lexical, "monograph"))


def test_legacy_doc_and_unqualified_cache_location_never_invented(app_config, tmp_path):
    svc = _service(app_config)
    doc = Document("legacyid", "legacy.md", "Legacy", "A local legacy record.", metadata={"locator": {"kind": "page", "page": 44}})
    assert svc.pipeline.index_documents([doc], with_graph=False).indexed == 1
    assert search_pages(svc.lexical, "legacy")[0].locator is None
    assert search_chunks(svc.lexical, "legacy")[0].locator is None

    cache = SemanticCache(tmp_path / "oldcache", FakeEmbeddings())
    cache.store("record one", "legacy", "old", [{"ref_id": "S1"}], [])
    assert cache.lookup("record one", "legacy")["citations"][0]["locator"] is None


def test_located_cache_requires_exact_question(tmp_path):
    cache = SemanticCache(tmp_path, FakeEmbeddings(), threshold=0.0)
    citation = {"ref_id": "S1", "locator": {"kind": "page", "page": 1}}
    cache.store("Which page one?", "fixture", "old", [citation], [])
    assert cache.lookup("Which page one?", "fixture")["citations"][0]["locator"] == citation["locator"]
    assert cache.lookup("Which page two?", "fixture") is None



def test_partial_native_pdf_coverage_is_visible_and_persisted(app_config, monkeypatch):
    from fastapi.testclient import TestClient

    from lightstack.utils import load_jsonl
    from lightstack.web.app import create_app

    svc = _service(app_config)
    doc = _doc(page=3)
    doc.metadata = {
        "format": "pdf", "page_count": 3, "textless_pages": [2], "ocr_performed": False,
    }
    first = svc.pipeline.index_documents([doc], with_graph=False)
    assert first.indexed == 1 and first.partial_sources == 1
    assert first.textless_pdf_pages == 1 and "OCR was not performed" in first.summary()
    row = load_jsonl(svc.root / "manifest.jsonl")[0]
    assert row["extraction"] == {
        "method": "pdf-native", "page_count": 3, "textless_pages": [2], "ocr_performed": False,
    }
    repeat = svc.pipeline.index_documents([doc], with_graph=False)
    assert repeat.skipped == 1 and repeat.partial_sources == 1

    # The extracted text remains identical but a trailing textless native page
    # appeared; coverage and the revision must reflect that change.
    doc.metadata.update({"page_count": 4, "textless_pages": [2, 4]})
    updated = svc.pipeline.index_documents([doc], with_graph=False)
    assert updated.indexed == 1 and updated.textless_pdf_pages == 2
    assert svc.status()["known_partial_sources"] == 1
    assert svc.status()["known_textless_pdf_pages"] == 2

    monkeypatch.setattr(svc, "ingest", lambda *_args, **_kwargs: updated)
    http = TestClient(create_app(svc), base_url="http://localhost", client=("127.0.0.1", 50000))
    response = http.post("/api/index", json={"paths": ["private-fixture.pdf"], "graph": False})
    assert response.status_code == 200
    body = response.json()
    assert body["partial_sources"] == 1 and body["textless_pdf_pages"] == 2
    assert "OCR was not performed" in body["warnings"][0]
    assert "private-fixture.pdf" not in response.text and "local-fixture.pdf" not in response.text


def test_malformed_stored_pdf_coverage_is_unknown_not_complete(tmp_path):
    import json

    from lightstack.pipeline import known_partial_extraction

    manifest = tmp_path / "manifest.jsonl"
    legacy = {"doc_id": "legacy"}
    manifest.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    assert known_partial_extraction(tmp_path) == (0, 0)

    valid = {
        "method": "pdf-native", "page_count": 4, "textless_pages": [2, 3], "ocr_performed": False,
    }
    row = {"doc_id": "fixture", "extraction": valid}
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    assert known_partial_extraction(tmp_path) == (1, 2)
    for malformed in (
        {**valid, "page_count": True},
        {**valid, "textless_pages": [True]},
        {**valid, "textless_pages": [5]},
        {**valid, "textless_pages": [2, 2]},
        {**valid, "ocr_performed": True},
    ):
        manifest.write_text(json.dumps({**row, "extraction": malformed}) + "\n", encoding="utf-8")
        assert known_partial_extraction(tmp_path) == (None, None)


def test_native_office_partial_coverage_and_exact_revision(app_config):
    from lightstack.utils import load_jsonl

    svc = _service(app_config)
    doc = _doc(page=3)
    doc.source = "native-fixture.pptx"
    doc.segments[0].locator = {"kind": "slide", "slide": 1}
    doc.segments[1].locator = {"kind": "slide", "slide": 3}
    doc.metadata = {
        "format": "pptx", "ocr_performed": False, "slide_count": 3,
        "textless_slides": [2], "unsupported_content": ["non-text-slide-shapes"],
    }
    result = svc.pipeline.index_documents([doc], with_graph=False)
    assert result.indexed == 1 and result.partial_sources == 1 and result.textless_pdf_pages == 0
    assert "Office content" in result.warnings[0]
    assert svc.status()["known_partial_sources"] == 1
    assert svc.status()["known_textless_pdf_pages"] == 0
    row = load_jsonl(svc.root / "manifest.jsonl")[0]
    assert row["extraction"]["textless_slides"] == [2]
    assert search_pages(svc.lexical, "monograph")[0].locator == {"kind": "slide", "slide": 3}
    # A trailing blank slide changes coverage even if extracted text is unchanged.
    doc.metadata.update(slide_count=4, textless_slides=[2, 4])
    changed = svc.pipeline.index_documents([doc], with_graph=False)
    assert changed.indexed == 1
    assert load_jsonl(svc.root / "manifest.jsonl")[0]["extraction"]["textless_slides"] == [2, 4]
