"""Physical membership uses actual local lexical rows, not source reconstruction."""

from __future__ import annotations

import json

import pytest
import tantivy
from conftest import FakeEmbeddings
from test_index_doctor import tree_bytes
from test_precise_ingestion_locations import _pdf

from lightstack.index_physical_coverage import (
    PhysicalPageRecord,
    inspect_physical_coverage,
    lexical_page_observation,
)
from lightstack.service import LightStack


def _pdf_row(**changes):
    return {
        "doc_id": "private-id", "path": "private-source", "chunks": 2,
        "extraction": {"method": "pdf-native", "page_count": 3, "textless_pages": [2], "ocr_performed": False},
        **changes,
    }


def _page(n, kind="page", doc="private-id"):
    return PhysicalPageRecord(doc, (kind, n))


def _stored(root):
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    index = tantivy.Index.open(str(root / "lexical"))
    searcher = index.searcher()
    pages = []
    for _, address in searcher.search(tantivy.Query.all_query(), limit=searcher.num_docs).hits:
        doc = searcher.doc(address)
        if doc.get_first("kind") == "page":
            pages.append(lexical_page_observation(doc.get_first("doc_id"), doc.get_all("meta")))
    return rows, pages


def _ingest(app_config, path):
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    assert service.ingest([path], with_graph=False).indexed == 1
    path.unlink()
    return service


def test_actual_native_pdf_membership_read_only_after_source_removed(app_config, tmp_path):
    pytest.importorskip("pypdfium2")
    path = tmp_path / "private-ledger.pdf"
    path.write_bytes(_pdf(["First page policy", "", "Third page policy"]))
    service = _ingest(app_config, path)
    before = tree_bytes(service.root)
    rows, locations = _stored(service.root)
    report = inspect_physical_coverage(rows, locations)
    assert report["status"] == "match"
    counts = report["counts"]
    assert counts["recorded_physical_locations"] == 3
    assert counts["recorded_residual_locations"] == 1
    assert counts["matched_present_locations"] == 2
    assert counts["observed_page_records"] == 2
    assert "private-ledger" not in json.dumps(report)
    assert rows[0]["doc_id"] not in json.dumps(report)
    assert tree_bytes(service.root) == before


def test_actual_native_powerpoint_membership_preserves_residual_slide(app_config, tmp_path):
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches

    path = tmp_path / "private-deck.pptx"
    presentation = pptx.Presentation()
    for content in ("First", "", "Third"):
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        if content:
            slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1)).text = content
    presentation.save(path)
    service = _ingest(app_config, path)
    rows, locations = _stored(service.root)
    assert {page.locator for page in locations} == {("slide", 1), ("slide", 3)}
    report = inspect_physical_coverage(rows, locations)
    assert report["status"] == "match"
    assert report["counts"]["recorded_residual_locations"] == 1
    assert report["counts"]["matched_present_locations"] == 2


def test_actual_pdf_ocr_recovered_location_is_expected_not_residual(app_config, tmp_path):
    from test_selective_pdf_ocr import mixed_pdf

    from lightstack.ingestion import pdf_ocr

    if not pdf_ocr.shutil.which("tesseract"):
        pytest.skip("local Tesseract not installed")
    path = tmp_path / "private-scan.pdf"
    path.write_bytes(mixed_pdf())
    app_config.ocr.enabled = True
    service = _ingest(app_config, path)
    rows, locations = _stored(service.root)
    if not rows[0]["extraction"]["ocr_recovered_pages"]:
        pytest.skip("local OCR recovery fixture unavailable")
    assert rows[0]["extraction"]["ocr_recovered_pages"] == [2]
    report = inspect_physical_coverage(rows, locations)
    assert report["status"] == "match"
    assert report["counts"]["recorded_residual_locations"] == 1
    assert report["counts"]["expected_present_locations"] == 2


@pytest.mark.parametrize(("records", "key", "value"), [
    ([_page(1), _page(2)], "unexpected_page_records", 1),
    ([_page(1), _page(1)], "duplicate_page_records", 1),
    ([_page(1)], "missing_present_locations", 1),
    ([_page(1), _page(3), _page(4)], "unexpected_page_records", 1),
    ([_page(1), _page(3, "slide")], "unexpected_page_records", 1),
    ([_page(1), PhysicalPageRecord("private-id", None, True)], "unexpected_page_records", 1),
])
def test_exact_membership_not_just_count(records, key, value):
    report = inspect_physical_coverage([_pdf_row()], records)
    assert report["status"] == "mismatch"
    assert report["counts"][key] == value


@pytest.mark.parametrize("raw", [None, [], ["{}"], ["{"] , ["x" * 4097],
    ['{"locator":{"kind":"page","page":true}}'],
    ['{"locator":{"kind":"page","page":1,"page":3}}'],
    ['{"locator":{"kind":"page","page":3}}', '{}'],
])
def test_unqualified_locator_does_not_guess_replacement(raw):
    record = lexical_page_observation("private-id", raw)
    assert record.locator is None
    report = inspect_physical_coverage([_pdf_row()], [_page(1), record])
    assert report["status"] == "unknown"
    assert report["counts"]["unknown_locator_sources"] == 1
    assert report["counts"]["unknown_locator_records"] == 1
    assert report["counts"]["missing_present_locations"] == 0


def test_word_legacy_ambiguous_manifest_not_inferred_from_page_count():
    rows = [_pdf_row(), {"doc_id": "word", "chunks": 2, "extraction": {
        "method": "docx-native", "unlocated_sections": 2, "unsupported_content": [], "ocr_performed": False,
    }}, {"doc_id": "legacy", "chunks": 3}, _pdf_row(doc_id="invalid", extraction={
        "method": "pdf-native", "page_count": 3, "ocr_performed": False, "textless_pages": [2, 2],
    })]
    report = inspect_physical_coverage(rows, [_page(1), _page(3), _page(1, doc="word"), _page(2, doc="legacy")])
    assert report["status"] == "unknown"
    assert report["counts"]["matched_sources"] == 1
    assert report["counts"]["unknown_sources"] == 3
    assert report["counts"]["invalid_coverage_sources"] == 1
    assert report["counts"]["unsupported_or_missing_sources"] == 2
    assert report["counts"]["recorded_physical_locations"] == 3


def test_missing_bounded_or_unbound_observation_is_unknown(monkeypatch):
    assert inspect_physical_coverage([_pdf_row()], None)["counts"] is None
    assert inspect_physical_coverage([_pdf_row()], [_page(1, doc="other")])["counts"] is None
    assert inspect_physical_coverage([_pdf_row(), _pdf_row()], [_page(1)])['counts'] is None
    monkeypatch.setattr("lightstack.index_physical_coverage._MAX_PAGE_ROWS", 1)
    assert inspect_physical_coverage([_pdf_row()], [_page(1), _page(3)])["counts"] is None


def test_actual_equal_count_native_lexical_location_corruption_is_detected(app_config, tmp_path):
    path = tmp_path / "private.pdf"
    path.write_bytes(_pdf(["First actual page", "", "Third actual page"]))
    service = _ingest(app_config, path)
    index = tantivy.Index.open(str(service.root / "lexical"))
    searcher = index.searcher()
    observations = []
    for _, address in searcher.search(tantivy.Query.all_query(), limit=searcher.num_docs).hits:
        doc = searcher.doc(address)
        if doc.get_first("kind") == "page":
            observations.append(doc.to_dict())
    wrong = next(doc for doc in observations if json.loads(doc["meta"][0])["locator"]["page"] == 3)
    writer = index.writer()
    writer.delete_documents_by_term("id", wrong["id"][0])
    writer.add_document(tantivy.Document(**{**wrong, "meta": ['{"locator":{"kind":"page","page":2}}']}))
    writer.commit()
    writer.wait_merging_threads()
    before = tree_bytes(service.root)
    rows, pages = _stored(service.root)
    report = inspect_physical_coverage(rows, pages)
    assert report["status"] == "mismatch"
    assert report["counts"]["expected_present_locations"] == report["counts"]["observed_page_records"] == 2
    assert report["counts"]["missing_present_locations"] == report["counts"]["unexpected_page_records"] == 1
    assert tree_bytes(service.root) == before


def test_doctor_qualified_membership_and_native_corruption(app_config, tmp_path):
    from lightstack.index_doctor import inspect_index

    path = tmp_path / "real.pdf"
    path.write_bytes(_pdf(["First actual page", "", "Third actual page"]))
    service = _ingest(app_config, path)
    before = tree_bytes(service.root)
    report = inspect_index(service.root)
    assert report["status"] == "healthy"
    assert report["physical_coverage"]["status"] == "match"
    assert tree_bytes(service.root) == before
    index = tantivy.Index.open(str(service.root / "lexical"))
    searcher = index.searcher()
    for _, address in searcher.search(tantivy.Query.all_query(), limit=searcher.num_docs).hits:
        doc = searcher.doc(address)
        if doc.get_first("kind") == "page" and json.loads(doc.get_first("meta"))["locator"]["page"] == 3:
            wrong = doc.to_dict()
            break
    writer = index.writer()
    writer.delete_documents_by_term("id", wrong["id"][0])
    writer.add_document(tantivy.Document(**{**wrong, "meta": ["{}"]}))
    writer.commit()
    writer.wait_merging_threads()
    report = inspect_index(service.root)
    assert report["status"] == "unknown"
    assert report["physical_coverage"]["status"] == "unknown"
    assert {finding["code"] for finding in report["findings"]} == {"lexical_physical_membership_unverified"}
    writer = index.writer()
    writer.delete_documents_by_term("id", wrong["id"][0])
    writer.add_document(tantivy.Document(**{**wrong, "meta": ['{"locator":{"kind":"page","page":2}}']}))
    writer.commit()
    writer.wait_merging_threads()
    before = tree_bytes(service.root)
    report = inspect_index(service.root)
    assert report["status"] == "dirty"
    assert report["physical_coverage"]["status"] == "mismatch"
    assert {finding["code"] for finding in report["findings"]} == {"lexical_physical_membership_mismatch"}
    assert tree_bytes(service.root) == before


@pytest.mark.parametrize("invalid", ['"page_count":3,"page_count":4', '"page_count":NaN', '"page_count":Infinity', '"page_count":1e99999'])
def test_doctor_manifest_strict_duplicate_nonfinite_nested_grammar(tmp_path, invalid):
    from lightstack.index_doctor import inspect_index

    root = tmp_path / "index"
    root.mkdir()
    (root / "cache-revision").write_text("ready:" + "a" * 32)
    (root / "manifest.jsonl").write_text(
        '{"path":"private","doc_id":"private","chunks":0,"extraction":{'
        + invalid + ',"textless_pages":[],"method":"pdf-native","ocr_performed":false}}\n'
    )
    report = inspect_index(root)
    assert report["status"] == "dirty"
    assert {finding["code"] for finding in report["findings"]} == {"manifest_invalid"}
    assert report["physical_coverage"]["counts"] is None


def test_doctor_qualified_observation_discarded_if_publication_changes(app_config, tmp_path, monkeypatch):
    from lightstack import index_doctor

    path = tmp_path / "fixture.pdf"
    path.write_bytes(_pdf(["Physical page"]))
    service = _ingest(app_config, path)
    real = index_doctor._read
    seen = 0

    def read(path, limit):
        nonlocal seen
        data = real(path, limit)
        if path.name == "cache-revision":
            seen += 1
            if seen > 1:
                return b"ready:" + b"f" * 32
        return data

    monkeypatch.setattr(index_doctor, "_read", read)
    report = index_doctor.inspect_index(service.root)
    assert report["status"] == "unknown"
    assert report["physical_coverage"]["counts"] is None
    assert {finding["code"] for finding in report["findings"]} == {"publication_changed_during_inspection"}


def test_pending_intent_is_not_committed_physical_coverage_or_invalid_metadata():
    report = inspect_physical_coverage([_pdf_row(pending=True)], [_page(1)])
    assert report["status"] == "unknown"
    assert report["counts"]["pending_sources"] == 1
    assert report["counts"]["invalid_coverage_sources"] == 0
    assert report["counts"]["qualified_sources"] == 0
