"""Strict writer admission stops unknown publication state before any mutation."""

from __future__ import annotations

import hashlib
import json
from unittest.mock import Mock

import pytest

from lightstack.cache import mark_corpus_revision, ready_corpus_revision
from lightstack.service import LightStack
from lightstack.types import Document
from lightstack.utils import new_doc_id
from lightstack.writer_journal import (
    WriterRecoveryRequired,
    encode_writer_manifest,
    load_writer_manifest,
    require_ready_writer_manifest,
)


def _row(source="a.md", doc_id="a", **fields):
    return {"path": source, "doc_id": doc_id, "chunks": 1, **fields}


def _write(root, rows, *, ready=True):
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    mark_corpus_revision(root, ready=ready)


def _snapshot(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize("rows", [
    [_row(), _row(doc_id="other")],
    [_row(), _row("b.md")],
    [_row(chunks=True)], [_row(chunks=-1)], [_row(pending="yes")],
    [_row(embedding_profile={"fake": "value"})], [_row(graph_projection=False)],
    [_row(retired_ids=["old"])], [_row(pending=True, retired_ids=["a"])],
    [_row(pending=True, retired_ids=["old", "old"])],
    [_row(pending=True, retired_ids=["old"]), _row("b.md", "old")],
    [_row(pending=True, retired_ids=["old"]), _row("b.md", "b", pending=True, retired_ids=["old"])],
])
def test_ambiguous_or_malformed_journal_never_admits(tmp_path, rows):
    _write(tmp_path, rows, ready=False)
    before = _snapshot(tmp_path)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("value", [
    '{"path":"a","doc_id":"a","chunks":1,"chunks":2}',
    '{"path":"a","doc_id":"a","chunks":1,"extra":1e9999}',
    '{"path":"a","doc_id":"a","chunks":1,"extra":NaN}',
    '{"path":"\\ud800","doc_id":"a","chunks":1}',
])
def test_duplicate_json_fields_nonfinite_and_invalid_utf8_rejected(tmp_path, value):
    (tmp_path / "manifest.jsonl").write_text(value + "\n")
    mark_corpus_revision(tmp_path, ready=True)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path)


def test_dirty_without_exact_pending_intent_cannot_be_certified_by_unrelated_write(tmp_path):
    _write(tmp_path, [_row()], ready=False)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path, retry_sources=[("b.md", "b")])
    _write(tmp_path, [_row(pending=True)], ready=True)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path, retry_sources=[("a.md", "a")])


@pytest.mark.parametrize("manifest", [None, ""])
def test_no_journal_native_artifacts_rejected_even_with_ready_marker(tmp_path, manifest):
    (tmp_path / "vector").mkdir()
    (tmp_path / "vector" / "unknown").touch()
    if manifest is not None:
        (tmp_path / "manifest.jsonl").write_text(manifest)
    mark_corpus_revision(tmp_path, ready=True)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path, retry_sources=[("b.md", "b")])


def test_valid_pending_and_retired_intent_can_retry_but_not_move_identity(tmp_path):
    row = _row(pending=True, retired_ids=["old"])
    _write(tmp_path, [row], ready=False)
    assert load_writer_manifest(tmp_path, retry_sources=[("a.md", "a")]) == {"a.md": row}
    assert load_writer_manifest(tmp_path, retry_sources=[("b.md", "b")]) == {"a.md": row}
    for request in [("b.md", "old"), ("b.md", "a")]:
        with pytest.raises(WriterRecoveryRequired):
            load_writer_manifest(tmp_path, retry_sources=[request])
    (tmp_path / "cache-revision").unlink()
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path, retry_sources=[("a.md", "a")])


def test_minimal_parser_failure_is_exact_recognized_intent(tmp_path):
    source = str(tmp_path / "source.md")
    row = {"path": source, "doc_id": new_doc_id(source), "pending": True}
    _write(tmp_path, [row], ready=False)
    assert load_writer_manifest(tmp_path) == {source: row}
    _write(tmp_path, [{**row, "doc_id": "guessed"}], ready=False)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path)


def test_only_explicit_pending_retry_of_recognized_lexical_alias_group_admits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = str(tmp_path / "a.md")
    doc_id = new_doc_id(source)
    rows = [_row("a.md", doc_id), _row(source, doc_id, pending=True)]
    _write(tmp_path / "index", rows, ready=False)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path / "index", retry_sources=[("other.md", "other")])
    assert len(load_writer_manifest(tmp_path / "index", retry_sources=[(source, doc_id)])) == 2


def test_prospective_journal_bounds_and_ready_grammar():
    row = _row()
    assert require_ready_writer_manifest(encode_writer_manifest({"a.md": row})) is None
    with pytest.raises(WriterRecoveryRequired):
        require_ready_writer_manifest(encode_writer_manifest({"a.md": {**row, "pending": True}}))
    with pytest.raises(WriterRecoveryRequired):
        encode_writer_manifest({str(i): _row(str(i), str(i)) for i in range(5001)})
    with pytest.raises(WriterRecoveryRequired):
        encode_writer_manifest({"a.md": {**row, "unknown": "x" * (8 * 1024 * 1024)}})
    with pytest.raises(WriterRecoveryRequired):
        encode_writer_manifest({"a.md": row}, reserve_bytes=8 * 1024 * 1024)


def test_existing_and_incoming_row_union_cannot_exceed_readable_journal(tmp_path):
    _write(tmp_path, [_row(str(i), str(i)) for i in range(5000)])
    before = _snapshot(tmp_path)
    with pytest.raises(WriterRecoveryRequired):
        load_writer_manifest(tmp_path, retry_sources=[("new", "new")])
    assert _snapshot(tmp_path) == before


def _service(config):
    from conftest import FakeEmbeddings

    service = LightStack(config)
    service._embeddings = FakeEmbeddings()
    return service


def _doc(doc_id, source, text):
    return Document(doc_id, source, source, text)


def test_actual_partial_native_write_preserves_dirty_until_exact_reopened_retry(app_config, monkeypatch):
    first = _service(app_config)
    old = _doc("old", "a.md", "Original evidence.")
    revised = _doc("new", "a.md", "Revised evidence.")
    unrelated = _doc("other", "b.md", "Separate evidence.")
    assert first.pipeline.index_documents([old], with_graph=False).indexed == 1
    original_add = first.pipeline.vector.add
    failure = Mock(side_effect=RuntimeError("fixture native write refused"))
    monkeypatch.setattr(first.pipeline.vector, "add", failure)
    assert first.pipeline.index_documents([revised], with_graph=False).failed == 1
    journal = load_writer_manifest(first.root)
    assert journal["a.md"]["pending"] and journal["a.md"]["retired_ids"] == ["old"]
    assert ready_corpus_revision(first.root) is None
    monkeypatch.setattr(first.pipeline.vector, "add", original_add)

    reopened = _service(app_config)
    assert reopened.pipeline.index_documents([unrelated], with_graph=False).indexed == 1
    assert ready_corpus_revision(reopened.root) is None
    assert load_writer_manifest(reopened.root)["a.md"]["pending"]
    assert list(reopened.stream_query("evidence", mode="lexical", use_cache=False))[-1]["error_code"] == "corpus_recovery_required"
    assert reopened.pipeline.index_documents([revised], with_graph=False).indexed == 1
    committed = load_writer_manifest(reopened.root)
    assert ready_corpus_revision(reopened.root) is not None
    assert all(not row.get("pending") and not row.get("retired_ids") for row in committed.values())
    assert reopened.vector.count() == 2


def test_malformed_service_journal_refuses_before_provider_or_native_dir_and_preserves_bytes(app_config, tmp_path, monkeypatch):
    from lightstack.web.upload_staging import StagedUpload

    src = tmp_path / "fixture.md"
    src.write_text("A local fixture.")
    service = LightStack(app_config)
    (service.root / "manifest.jsonl").write_text('{"path":"x","doc_id":"x","chunks":1,"chunks":2}\n')
    mark_corpus_revision(service.root, ready=True)
    before = _snapshot(service.root)
    constructor = Mock(side_effect=AssertionError("provider must not be initialized"))
    parse = Mock(side_effect=AssertionError("source must not be parsed"))
    crawl = Mock(side_effect=AssertionError("network must not be contacted"))
    upload_parse = Mock(side_effect=AssertionError("staged source must not be parsed"))
    monkeypatch.setattr("lightstack.service.make_embedding_provider", constructor)
    monkeypatch.setattr("lightstack.pipeline.parse_file", parse)
    monkeypatch.setattr("lightstack.pipeline._crawl", crawl)
    monkeypatch.setattr("lightstack.web.upload_preview.parse_upload_document", upload_parse)
    with pytest.raises(WriterRecoveryRequired):
        service.ingest([src])
    with pytest.raises(WriterRecoveryRequired):
        service.ingest_url("https://invalid.example/")
    with pytest.raises(WriterRecoveryRequired):
        _ = service.pipeline
    service.cfg.runtime.offline = True
    upload = StagedUpload("fixture", src.name, src, src.stat().st_size, hashlib.sha256(src.read_bytes()).hexdigest())
    with pytest.raises(WriterRecoveryRequired):
        service.index_uploaded_paths([upload])
    assert service._pipeline is None and service._embeddings is None and service._vector is None
    assert not constructor.mock_calls and not parse.mock_calls and not crawl.mock_calls and not upload_parse.mock_calls
    assert _snapshot(service.root) == before


def test_exact_identical_inputs_deduplicate_but_conflicting_source_or_identity_refuses(app_config, monkeypatch):
    service = _service(app_config)
    item = _doc("fixture", "a.md", "Same exact evidence.")
    result = service.pipeline.index_documents([item, item], with_graph=False)
    assert result.indexed == 1 and result.skipped == 1
    before = _snapshot(service.root)
    embed = Mock(side_effect=AssertionError("ambiguous inputs must not invoke embeddings"))
    monkeypatch.setattr(service.embeddings, "embed", embed)
    for conflict in [
        _doc("fixture", "a.md", "Conflicting evidence."),
        _doc("different", "a.md", "Same exact evidence."),
        _doc("fixture", "different.md", "Same exact evidence."),
    ]:
        with pytest.raises(WriterRecoveryRequired):
            service.pipeline.index_documents([item, conflict], with_graph=False)
    assert not embed.mock_calls and _snapshot(service.root) == before


@pytest.mark.parametrize("first_failure", ["parse", "native"])
def test_service_exact_alias_recovery_and_repeated_parse_failure(app_config, tmp_path, monkeypatch, first_failure):
    """Reopen on the public service path after a canonical legacy alias is interrupted."""
    from lightstack.index_doctor import inspect_index
    from lightstack.ingestion.parsers import parse_file

    monkeypatch.chdir(tmp_path)
    a, b, unselected = (tmp_path / name for name in ("source.md", "retained.md", "unselected.md"))
    a.write_text("Original fictional value.")
    b.write_text("Independent survivor fact.")
    unselected.write_text("Unselected document.")
    first = _service(app_config)
    # Legacy relative identity is generated by the actual parser.
    legacy = parse_file(a.relative_to(tmp_path))
    assert legacy.source == a.name and legacy.id == new_doc_id(str(a))
    assert first.pipeline.index_documents([legacy, parse_file(b)], with_graph=False).indexed == 2
    b_id = new_doc_id(str(b))
    before_vectors = first.vector._open_existing().search().where(f"doc_id = '{b_id}'").limit(10).to_list()
    before_lexical = first.lexical.search("survivor", kind="chunk", top_k=10)
    a.write_text("Revised fictional value.")
    original_bytes = {p: p.read_bytes() for p in (a, b, unselected)}

    def refused(path, **kwargs):
        if path == a:
            raise ValueError("fictional parse refusal")
        return parse_file(path, **kwargs)

    if first_failure == "parse":
        monkeypatch.setattr("lightstack.pipeline.parse_file", refused)
        assert first.ingest([a], with_graph=False).failed == 1
    else:
        add = first.pipeline.vector.add
        monkeypatch.setattr(first.pipeline.vector, "add", Mock(side_effect=RuntimeError("fictional native failure")))
        assert first.ingest([a], with_graph=False).failed == 1
        monkeypatch.setattr(first.pipeline.vector, "add", add)

    def assert_pending():
        rows = load_writer_manifest(first.root, retry_sources=[(str(a), legacy.id)])
        assert set(rows) == {str(a), a.name, str(b)}
        assert [path for path, row in rows.items() if row.get("pending")] == [str(a)]
        assert ready_corpus_revision(first.root) is None

    assert_pending()
    before_retry = _snapshot(first.root)
    unopened = LightStack(app_config)
    constructor = Mock(side_effect=AssertionError("unselected recovery must not initialize a provider"))
    monkeypatch.setattr("lightstack.service.make_embedding_provider", constructor)
    with pytest.raises(WriterRecoveryRequired):
        unopened.ingest([unselected], with_graph=False)
    with pytest.raises(WriterRecoveryRequired):
        _ = unopened.pipeline
    assert not constructor.mock_calls and _snapshot(first.root) == before_retry

    # Repeated selected parser failure must preserve one pending alias, never
    # convert the old committed alias into a second independent pending row.
    reopened = _service(app_config)
    monkeypatch.setattr("lightstack.pipeline.parse_file", refused)
    assert reopened.ingest([a], with_graph=False).failed == 1
    assert_pending()
    assert list(reopened.stream_query("value", mode="lexical", use_cache=False))[-1]["error_code"] == "corpus_recovery_required"

    # Restart again; exact selected retry must retire the old alias and retain
    # exact survivor native rows, then re-admit queries at a new ready revision.
    final = _service(app_config)
    monkeypatch.setattr("lightstack.pipeline.parse_file", parse_file)
    assert final.ingest([a], with_graph=False).indexed == 1
    assert ready_corpus_revision(final.root) is not None
    committed = load_writer_manifest(final.root)
    assert set(committed) == {str(a), str(b)}
    assert not any(row.get("pending") or row.get("retired_ids") for row in committed.values())
    assert final.vector._open_existing().search().where(f"doc_id = '{b_id}'").limit(10).to_list() == before_vectors
    assert final.lexical.search("survivor", kind="chunk", top_k=10)[0]["id"] == before_lexical[0]["id"]
    assert final.lexical.search("revised", kind="chunk", top_k=10)
    assert not final.lexical.search("original", kind="chunk", top_k=10)
    assert inspect_index(final.root, verify_chunk_evidence=True)["status"] == "healthy"
    assert {p: p.read_bytes() for p in (a, b, unselected)} == original_bytes
    assert final.ingest([a], with_graph=False).skipped == 1
    assert final.vector.count() == 2


def test_parse_failed_alias_with_graph_is_withheld_then_stale_after_replacement(app_config, tmp_path, monkeypatch):
    from conftest import FakeLLM

    from lightstack.ingestion.parsers import parse_file
    from lightstack.pipeline import graph_snapshot_stale
    from lightstack.types import ChunkExtraction, ExtractedEntity

    monkeypatch.chdir(tmp_path)
    app_config.graph.enabled = True
    app_config.graph.community_summaries = False

    def extract(_llm, chunks, **_kwargs):
        return [ChunkExtraction(entities=[ExtractedEntity("fictional entity")]) for _ in chunks]

    monkeypatch.setattr("lightstack.pipeline.extract_chunks", extract)
    source = tmp_path / "source.md"
    source.write_text("Previous graph evidence.")
    first = _service(app_config)
    first._llm = FakeLLM([])
    legacy = parse_file(source.relative_to(tmp_path))
    assert first.pipeline.index_documents([legacy], with_graph=True).indexed == 1
    assert first.graph.stats()["entities"] == 1
    assert not graph_snapshot_stale(first.root)

    source.write_text("Changed fictional evidence.")
    monkeypatch.setattr("lightstack.pipeline.parse_file", Mock(side_effect=ValueError("fixture failure")))
    assert first.ingest([source], with_graph=False).failed == 1
    rows = load_writer_manifest(first.root, retry_sources=[(str(source), legacy.id)])
    assert rows[legacy.source]["graph_pending"] is True
    assert not rows[legacy.source].get("pending")
    assert rows[str(source)] == {"path": str(source), "doc_id": legacy.id, "pending": True}
    assert graph_snapshot_stale(first.root)
    assert ready_corpus_revision(first.root) is None

    # A real local SQLite graph must not be extended or certified by plain
    # lexical/vector recovery after the original content changes.
    reopened = _service(app_config)
    monkeypatch.setattr("lightstack.pipeline.parse_file", parse_file)
    result = reopened.ingest([source], with_graph=False)
    assert result.indexed == 1 and result.graph_stale
    assert ready_corpus_revision(reopened.root) is not None
    assert graph_snapshot_stale(reopened.root)
    answer = list(reopened.stream_query("fictional entity", mode="graph", use_cache=False))[-1]
    assert answer["abstained"] is True and answer["citations"] == []
    assert "rebuilt" in answer["answer"]
    final = load_writer_manifest(reopened.root)
    assert list(final) == [str(source)] and final[str(source)]["graph_stale"] is True
    assert reopened.graph.stats()["entities"] == 1
