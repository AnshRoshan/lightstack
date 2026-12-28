"""Local ingestion correctness without a provider or a real graph backend."""

from __future__ import annotations

import json

import pytest
from conftest import FakeEmbeddings, FakeLLM

from lightstack.cache import corpus_cache_revision
from lightstack.config import ChunkingConfig
from lightstack.errors import LightStackError
from lightstack.ingestion import chunker, parsers
from lightstack.ingestion.enricher import Enricher
from lightstack.pipeline import (
    IngestionPipeline,
    assert_embedding_profile,
    graph_snapshot_stale,
)
from lightstack.stores.vector import VectorStore
from lightstack.types import Chunk, ChunkExtraction, Document, ExtractedEntity


class MemoryStore:
    def __init__(self):
        self.rows = {}
        self.fail_add = False
        self.fail_validate = False

    def validate_profile(self):
        pass

    def validate_batch(self, count, vectors):
        if self.fail_validate or len(vectors) != count:
            raise ValueError("fictional incompatible embedding batch")
        return vectors

    def delete_doc(self, doc_id):
        self.rows = {key: row for key, row in self.rows.items() if row["doc_id"] != doc_id}

    def add(self, rows, _vectors=None):
        if self.fail_add:
            raise RuntimeError("fictional write error")
        self.rows.update((row["id"], row) for row in rows)


def _pipeline(config, graph=None):
    return IngestionPipeline(
        config, FakeEmbeddings(), FakeLLM([]), MemoryStore(), MemoryStore(), graph
    )


def _doc(key, text="Fictional indexed content, unique to this fixture.", source=None):
    return Document(id=f"d{key}", source=source or f"{key}.md", title=key, text=text)


def test_force_is_scoped_and_empty_revision_removes_old_content(app_config):
    pipeline = _pipeline(app_config)
    a, b = _doc("a"), _doc("b")
    assert pipeline.index_documents([a, b]).indexed == 2
    assert pipeline.index_documents([a], force=True).indexed == 1
    assert set(pipeline._load_manifest()) == {a.source, b.source}
    assert pipeline.index_documents([b]).skipped == 1

    assert pipeline.index_documents([_doc("a", "")]).indexed == 1
    assert {row["doc_id"] for row in pipeline.vector.rows.values()} == {b.id}
    assert {row["doc_id"] for row in pipeline.lexical.rows.values()} == {b.id}
    assert pipeline._load_manifest()[a.source]["chunks"] == 0
    assert pipeline.index_documents([_doc("a", "")]).skipped == 1


def test_failed_source_is_durable_until_that_source_is_repaired(app_config):
    pipeline = _pipeline(app_config)
    root = app_config.resolved_root()
    a, b = _doc("a"), _doc("b")
    assert pipeline.index_documents([a]).indexed == 1
    assert corpus_cache_revision(root) is not None
    pipeline.vector.fail_add = True
    revised = _doc("a", "Fictional fresh revision.")
    assert pipeline.index_documents([revised]).failed == 1
    assert pipeline._load_manifest()[a.source]["pending"] is True

    reopened = IngestionPipeline(
        app_config, pipeline.embeddings, pipeline.llm, pipeline.lexical, pipeline.vector, None
    )
    reopened.vector.fail_add = False
    assert reopened.index_documents([b]).indexed == 1
    assert corpus_cache_revision(root) is None
    assert reopened._load_manifest()[a.source]["pending"] is True
    assert reopened.index_documents([revised]).indexed == 1
    assert corpus_cache_revision(root) is not None
    assert all(not row.get("pending") for row in reopened._load_manifest().values())


def test_incompatible_embeddings_leave_previous_rows_untouched(app_config):
    pipeline = _pipeline(app_config)
    assert pipeline.index_documents([_doc("a")]).indexed == 1
    previous_vectors = pipeline.vector.rows.copy()
    previous_lexical = pipeline.lexical.rows.copy()
    pipeline.vector.fail_validate = True
    result = pipeline.index_documents([_doc("a", "New fictional source.")])
    assert result.failed == 1
    assert pipeline.vector.rows == previous_vectors
    assert pipeline.lexical.rows == previous_lexical
    assert pipeline._load_manifest()["a.md"]["pending"] is True


def test_reindex_on_profile_change_and_canonical_alias_replacement(app_config):
    pipeline = _pipeline(app_config)
    a = _doc("a")
    assert pipeline.index_documents([a]).indexed == 1
    canonical = _doc("a", a.text, "/fictional/a.md")
    assert pipeline.index_documents([canonical]).indexed == 1
    assert list(pipeline._load_manifest()) == [canonical.source]
    assert pipeline.index_documents([canonical]).skipped == 1
    app_config.chunking.size = 320
    assert pipeline.index_documents([canonical]).indexed == 1


def test_same_dimension_embedding_model_change_refused_before_ingest_and_query(app_config):
    pipeline = _pipeline(app_config)
    pipeline.embeddings.model_name = "fixture-model-a"
    assert pipeline.index_documents([_doc("a")]).indexed == 1
    root = app_config.resolved_root()
    assert_embedding_profile(root, app_config, pipeline.embeddings)
    before_manifest = pipeline.manifest_path.read_bytes()
    before_revision = corpus_cache_revision(root)
    before_vectors = pipeline.vector.rows.copy()

    pipeline.embeddings.model_name = "fixture-model-b"
    with pytest.raises(LightStackError, match="embedding profile differs"):
        assert_embedding_profile(root, app_config, pipeline.embeddings)
    with pytest.raises(LightStackError, match="embedding profile differs"):
        pipeline.index_documents([_doc("b")])
    with pytest.raises(LightStackError, match="embedding profile differs"):
        pipeline.index_documents([_doc("a")], force=True)
    assert pipeline.manifest_path.read_bytes() == before_manifest
    assert corpus_cache_revision(root) == before_revision
    assert pipeline.vector.rows == before_vectors


def test_legacy_unknown_profile_is_not_claimed_and_empty_sources_do_not_bind(app_config):
    pipeline = _pipeline(app_config)
    a = _doc("a")
    assert pipeline.index_documents([a]).indexed == 1
    manifest = pipeline._load_manifest()
    manifest[a.source].pop("embedding_profile")
    manifest[a.source].pop("profile")
    pipeline._save_manifest(manifest)
    pipeline.embeddings.model_name = "later-fixture-model"
    assert_embedding_profile(app_config.resolved_root(), app_config, pipeline.embeddings)
    assert pipeline.index_documents([a]).skipped == 1
    assert "embedding_profile" not in pipeline._load_manifest()[a.source]

    assert pipeline.index_documents([_doc("a", "")]).indexed == 1
    pipeline.embeddings.model_name = "another-fixture-model"
    assert_embedding_profile(app_config.resolved_root(), app_config, pipeline.embeddings)
    assert pipeline.index_documents([_doc("b")]).indexed == 1


def test_effective_openai_compatible_endpoint_participates_in_embedding_profile(app_config):
    class CompatibleFixture(FakeEmbeddings):
        name = "openai-compatible"

        def __init__(self, endpoint):
            super().__init__()
            from types import SimpleNamespace

            self.model_name = "same-fictional-name"
            self.base_url = None  # the client resolved its effective endpoint
            self.client = SimpleNamespace(base_url=endpoint)

    pipeline = _pipeline(app_config)
    first = CompatibleFixture("https://embedding-a.example.invalid/v1/")
    pipeline.embeddings = first
    assert pipeline.index_documents([_doc("a")]).indexed == 1
    root = app_config.resolved_root()
    assert_embedding_profile(root, app_config, CompatibleFixture("https://embedding-a.example.invalid/v1"))
    with pytest.raises(LightStackError, match="embedding profile differs"):
        assert_embedding_profile(
            root, app_config, CompatibleFixture("https://embedding-b.example.invalid/v1/")
        )
    assert "example.invalid" not in pipeline.manifest_path.read_text()


def test_manifest_failed_publish_preserves_last_complete_file(app_config, monkeypatch):
    pipeline = _pipeline(app_config)
    assert pipeline.index_documents([_doc("a")]).indexed == 1
    previous = pipeline.manifest_path.read_bytes()

    def fail_replace(*_args):
        raise OSError("fictional rename refusal")

    monkeypatch.setattr("lightstack.pipeline.os.replace", fail_replace)
    with pytest.raises(OSError, match="rename refusal"):
        pipeline._save_manifest({"b": {"path": "b", "doc_id": "db"}})
    assert pipeline.manifest_path.read_bytes() == previous
    assert not list(pipeline.manifest_path.parent.glob(".manifest-*"))


def test_graph_replacement_stays_stale_across_successful_non_graph_ingest(
    app_config, monkeypatch
):
    class RecordingGraph:
        def __init__(self):
            self.calls = 0

        def upsert_extraction(self, _extraction, _chunk_id, _doc_id):
            self.calls += 1

    def extract(_llm, chunks, **_kwargs):
        return [ChunkExtraction(entities=[ExtractedEntity("fictional entity")]) for _ in chunks]

    monkeypatch.setattr("lightstack.pipeline.extract_chunks", extract)
    app_config.graph.community_summaries = False
    graph = RecordingGraph()
    pipeline = _pipeline(app_config, graph)
    root = app_config.resolved_root()
    a = _doc("a")
    assert pipeline.index_documents([a], with_graph=True).indexed == 1
    assert graph.calls > 0 and not graph_snapshot_stale(root)
    previous = graph.calls
    revised = _doc("a", "Another fictional text.")
    result = pipeline.index_documents([revised], with_graph=True)
    assert result.indexed == 1 and result.graph_stale
    assert graph.calls == previous
    assert graph_snapshot_stale(root)
    assert pipeline.index_documents([_doc("b")], with_graph=False).indexed == 1
    assert graph_snapshot_stale(root)
    assert pipeline.index_documents([revised], with_graph=True, force=True).graph_stale


def test_legacy_graph_replacement_requires_rebuild_even_when_text_matches(app_config):
    class ExistingGraph:
        @staticmethod
        def stats():
            return {"entities": 1, "relations": 0, "communities": 0}

    pipeline = _pipeline(app_config)
    source = _doc("legacy")
    assert pipeline.index_documents([source]).indexed == 1
    manifest = pipeline._load_manifest()
    for name in ("profile", "graph_indexed", "title"):
        manifest[source.source].pop(name)
    pipeline._save_manifest(manifest)
    pipeline.graph = ExistingGraph()
    assert pipeline.index_documents([source], force=True, with_graph=True).graph_stale
    assert graph_snapshot_stale(app_config.resolved_root())


def test_graph_invalidation_survives_an_empty_manifest(app_config):
    root = app_config.resolved_root()
    root.mkdir()
    (root / "graph-invalidated").touch()
    assert graph_snapshot_stale(root)
    assert _pipeline(app_config).index_documents([_doc("a")]).graph_stale
    assert graph_snapshot_stale(root)


def test_parse_failure_stays_pending_until_that_file_is_read(app_config, tmp_path, monkeypatch):
    a = tmp_path / "unreadable.md"
    a.write_text("First fictional source.", encoding="utf-8")
    b = tmp_path / "ok.md"
    b.write_text("Independent fictional source.", encoding="utf-8")
    pipeline = _pipeline(app_config)
    assert pipeline.ingest_paths([a]).indexed == 1

    def parse(path):
        if path == a:
            raise parsers.ParseError("fixture parse refusal")
        return parsers.parse_file(path)

    monkeypatch.setattr("lightstack.pipeline.parse_file", parse)
    result = pipeline.ingest_paths([a, b])
    assert result.indexed == 1 and result.failed == 1
    assert pipeline._load_manifest()[str(a)]["pending"] is True
    assert corpus_cache_revision(app_config.resolved_root()) is None
    monkeypatch.setattr("lightstack.pipeline.parse_file", parsers.parse_file)
    assert pipeline.ingest_paths([a]).indexed == 1
    assert corpus_cache_revision(app_config.resolved_root()) is not None


def test_reopened_vector_store_replaces_and_removes_exact_rows(app_config):
    root = app_config.resolved_root()
    old = _doc("a")
    pipeline = IngestionPipeline(
        app_config, FakeEmbeddings(), FakeLLM([]), MemoryStore(), VectorStore(root), None
    )
    assert pipeline.index_documents([old]).indexed == 1
    reopened = IngestionPipeline(
        app_config, pipeline.embeddings, pipeline.llm, pipeline.lexical, VectorStore(root), None
    )
    result = reopened.index_documents([_doc("a", "Brand-new fictional evidence.")])
    assert result.indexed == 1 and reopened.vector.count() == result.chunks
    reopened.vector = VectorStore(root)
    assert reopened.index_documents([_doc("a", "")]).indexed == 1
    assert reopened.vector.count() == 0


def test_strict_graph_extraction_preflight_does_not_delete_previous_rows(
    app_config, monkeypatch
):
    pipeline = _pipeline(app_config)
    assert pipeline.index_documents([_doc("a")]).indexed == 1
    previous_vectors = pipeline.vector.rows.copy()
    previous_lexical = pipeline.lexical.rows.copy()
    pipeline.graph = object()

    def extract(_llm, _chunks, **kwargs):
        assert kwargs["require_complete"] is True
        raise RuntimeError("fixture incomplete extraction")

    monkeypatch.setattr("lightstack.pipeline.extract_chunks", extract)
    result = pipeline.index_documents([_doc("a", "Replacement fictional source.")], with_graph=True)
    assert result.failed == 1 and result.graph_stale
    assert pipeline.vector.rows == previous_vectors and pipeline.lexical.rows == previous_lexical
    assert graph_snapshot_stale(app_config.resolved_root())


def test_local_scan_prunes_hidden_subdirs_and_makes_identity_canonical(tmp_path):
    (tmp_path / ".notes").mkdir()
    (tmp_path / ".notes" / "hidden.md").write_text("not scanned", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    file = tmp_path / "docs" / "visible.md"
    file.write_text("indexed", encoding="utf-8")
    assert parsers.collect_files([tmp_path, file], recursive=True) == [file.resolve()]


def test_explicit_parse_size_limit_and_complete_csv(tmp_path, monkeypatch):
    file = tmp_path / "many.csv"
    file.write_text(
        "\ufeffid,value\n" + "".join(f"{i},fixture-{i}\n" for i in range(1, 152)),
        encoding="utf-8",
    )
    doc = parsers.parse_file(file)
    assert "columns: id, value | rows: 151" in doc.text
    assert "100 | fixture-100" in doc.text and "151 | fixture-151" in doc.text
    assert doc.segments[-1].locator["start_row"] == 152
    monkeypatch.setattr(parsers, "MAX_FILE_BYTES", 4)
    with pytest.raises(parsers.ParseError, match="exceeds"):
        parsers.parse_file(file)
    assert not parsers.collect_files([file])


def test_long_unbroken_text_has_no_missing_characters_and_exact_embed_budget(monkeypatch):
    monkeypatch.setattr(chunker, "token_count", len)
    doc = Document(
        "dlong",
        "/trusted/a.md",
        "Long title " * 500,
        "αβγδε" * 200,
        {"title": "metadata override", "source": "wrong source"},
    )
    chunks = chunker.chunk_document(doc, ChunkingConfig(size=64, overlap=0, min_size=0))
    assert len(chunks) > 1
    assert "".join(c.text for c in chunks) == doc.text
    assert all(c.n_tokens == len(c.embed_text) <= 64 for c in chunks)
    assert all(c.metadata["source"] == doc.source and c.metadata["title"] == doc.title for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_nested_fence_markers_keep_code_heading(monkeypatch):
    monkeypatch.setattr(chunker, "token_count", len)
    doc = _doc("example", "# Section\n````txt\n```\n# code heading\n````\n# Next\ntext")
    blocks = chunker.split_blocks(doc.text)
    assert [block.heading for block in blocks] == ["Section", "Next"]
    assert "# code heading" in blocks[0].text


def test_enrichment_key_tracks_full_prompt_and_deduplicates_same_work(app_config):
    llm = FakeLLM([{"content": "An invented context."}])
    enricher = Enricher(llm, app_config.index)
    doc = _doc("example")
    a = Chunk("c1", doc.id, 0, "x" * 600 + " alpha")
    b = Chunk("c2", doc.id, 1, "x" * 600 + " beta")
    same = Chunk("c3", doc.id, 2, a.text)
    assert enricher._key(doc, a) != enricher._key(doc, b)
    old = enricher._key(doc, a)
    llm.model = "fictional-new-model"
    assert enricher._key(doc, a) != old
    enricher.enrich(doc, [a, same])
    assert len(llm.calls) == 1
    assert a.context == same.context == "An invented context."
    rows = [json.loads(line) for line in enricher.cache_path.read_text().splitlines()]
    assert len(rows) == 1


def test_plain_indexing_does_not_construct_llm_or_graph(app_config):
    calls = []

    def unavailable():
        calls.append("called")
        raise AssertionError("plain ingestion must not load optional providers")

    pipeline = IngestionPipeline(
        app_config,
        FakeEmbeddings(),
        None,
        MemoryStore(),
        MemoryStore(),
        None,
        llm_factory=unavailable,
        graph_factory=unavailable,
    )
    assert pipeline.index_documents([_doc("a")], with_graph=False).indexed == 1
    assert pipeline.index_documents([_doc("a")], with_graph=False, force=True).indexed == 1
    assert not calls
    assert pipeline.llm is None and pipeline.graph is None


def test_requested_lazy_graph_and_llm_are_resolved_once(app_config, monkeypatch):
    calls = []

    class RecordingGraph:
        @staticmethod
        def upsert_extraction(*_args):
            pass

    def llm_factory():
        calls.append("llm")
        return FakeLLM([])

    def graph_factory():
        calls.append("graph")
        return RecordingGraph()

    def extract(_llm, chunks, **_kwargs):
        return [ChunkExtraction(entities=[ExtractedEntity("fictional entity")]) for _ in chunks]

    app_config.graph.community_summaries = False
    monkeypatch.setattr("lightstack.pipeline.extract_chunks", extract)
    pipeline = IngestionPipeline(
        app_config,
        FakeEmbeddings(),
        None,
        MemoryStore(),
        MemoryStore(),
        None,
        llm_factory=llm_factory,
        graph_factory=graph_factory,
    )
    assert pipeline.index_documents([_doc("a")], with_graph=True).indexed == 1
    assert pipeline.index_documents([_doc("b")], with_graph=True).indexed == 1
    assert calls == ["graph", "llm"]
    # Mere lexical-only re-index of identical inputs must not invalidate the
    # existing graph just because no graph-generation profile was requested.
    assert pipeline.index_documents([_doc("a")], with_graph=False, force=True).indexed == 1
    assert not graph_snapshot_stale(app_config.resolved_root())
