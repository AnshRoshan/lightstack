"""Cache scope tests using invented documents and deterministic fake models."""

from __future__ import annotations

from types import SimpleNamespace

from conftest import FakeEmbeddings, FakeLLM
from typer.testing import CliRunner

from lightstack.cache import corpus_cache_revision, mark_corpus_revision
from lightstack.cli import app
from lightstack.service import LightStack


def _svc(config, answers):
    config.rerank.provider = "none"  # these offline fixtures exercise cache scope, not reranking
    svc = LightStack(config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([{"content": a} for a in answers])
    return svc


def _query(svc, **kwargs):
    events = list(svc.stream_query("fixture catalog question", mode="lexical", **kwargs))
    return events[0].get("cached", False), events[-1]["answer"]


def _index(svc, tmp_path):
    doc = tmp_path / "fictional.md"
    doc.write_text("Initial fictional catalog content. " * 40, encoding="utf-8")
    assert svc.ingest([doc], with_graph=False).indexed == 1
    return doc


def test_legacy_entry_and_different_retrieval_settings_are_not_shared(app_config, tmp_path):
    svc = _svc(app_config, ["new scope", "different k", "changed config"])
    _index(svc, tmp_path)
    svc.cache.store("fixture catalog question", "lexical", "legacy response", [], [])
    assert _query(svc, top_k=3) == (False, "new scope")
    assert _query(svc, top_k=3) == (True, "new scope")
    assert _query(svc, top_k=7) == (False, "different k")
    assert _query(svc, top_k=7) == (True, "different k")
    svc.cfg.llm.temperature = 0.7
    assert _query(svc, top_k=7) == (False, "changed config")
    assert svc.cache.lookup("fixture catalog question", mode="lexical")["answer"] == "legacy response"


def test_completed_corpus_updates_persist_across_services_and_unchanged_scan_keeps_cache(app_config, tmp_path):
    svc = _svc(app_config, ["original answer"])
    doc = _index(svc, tmp_path)
    assert _query(svc) == (False, "original answer")
    before = corpus_cache_revision(svc.root)
    assert svc.ingest([doc], with_graph=False).skipped == 1
    assert corpus_cache_revision(svc.root) == before
    assert _query(svc) == (True, "original answer")
    doc.write_text("Revised fictional catalog content. " * 40, encoding="utf-8")
    assert svc.ingest([doc], with_graph=False).indexed == 1
    assert corpus_cache_revision(svc.root) != before
    reopened = _svc(app_config, ["updated answer", "forced answer"])
    assert _query(reopened) == (False, "updated answer")
    assert _query(reopened) == (True, "updated answer")
    revision = corpus_cache_revision(svc.root)
    assert reopened.ingest([doc], with_graph=False, force=True).indexed == 1
    assert corpus_cache_revision(svc.root) != revision
    assert _query(reopened) == (False, "forced answer")


def test_sessions_bypass_both_shared_cache_reads_and_writes(app_config, tmp_path):
    svc = _svc(app_config, ["shared response", "session A", "session B", "bypass response"])
    _index(svc, tmp_path)
    assert _query(svc) == (False, "shared response")
    assert svc.cache.count() == 1
    assert _query(svc, session_id="fictional-a") == (False, "session A")
    assert _query(svc, session_id="fictional-b") == (False, "session B")
    assert svc.cache.count() == 1
    assert _query(svc) == (True, "shared response")
    result = svc.query("fixture catalog question", mode="lexical", use_cache=False)
    assert result.text == "bypass response"
    assert _query(svc) == (True, "shared response")


def test_dirty_or_changed_revision_never_publishes_an_answer_under_a_new_generation(app_config, tmp_path):
    svc = _svc(app_config, ["during update", "after update"])
    _index(svc, tmp_path)
    before = corpus_cache_revision(svc.root)
    stream = svc.stream_query("fixture catalog question", mode="lexical")
    for event in stream:
        if event["type"] == "answer":
            mark_corpus_revision(svc.root, ready=False)
            assert corpus_cache_revision(svc.root) is None
            assert svc._cache_mode("lexical", None) is None
            mark_corpus_revision(svc.root, ready=True)
            break
    list(stream)
    assert corpus_cache_revision(svc.root) != before
    assert svc.cache.count() == 0
    assert _query(svc) == (False, "after update")


def test_cli_non_stream_no_cache_passes_explicit_bypass(monkeypatch):
    from lightstack import cli

    calls = []

    def query(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text="Fictional output", citations=[])

    monkeypatch.setattr(cli, "_service", lambda *_: SimpleNamespace(query=query))
    result = CliRunner().invoke(app, ["query", "fictional", "--no-stream", "--no-cache"])
    assert result.exit_code == 0, result.output
    assert "Fictional output" in result.output
    assert calls[0]["use_cache"] is False


def test_failed_index_attempt_marks_cache_unavailable_until_a_successful_mutation(app_config, tmp_path, monkeypatch):
    svc = _svc(app_config, ["prior answer", "after repair"])
    doc = _index(svc, tmp_path)
    assert _query(svc) == (False, "prior answer")
    original_add = svc.vector.add

    def fail_add(*args, **kwargs):
        raise RuntimeError("fictional write failure")

    doc.write_text("Revised fictional catalog content. " * 40, encoding="utf-8")
    monkeypatch.setattr(svc.vector, "add", fail_add)
    assert svc.ingest([doc], with_graph=False).failed == 1
    assert corpus_cache_revision(svc.root) is None
    assert svc._cache_mode("lexical", None) is None
    calls = len(svc.llm.calls)
    unavailable = list(svc.stream_query("fixture catalog question", mode="lexical"))
    assert unavailable[-1]["error_code"] == "corpus_recovery_required"
    assert not unavailable[-1]["citations"] and len(svc.llm.calls) == calls
    monkeypatch.setattr(svc.vector, "add", original_add)
    assert svc.ingest([doc], with_graph=False).indexed == 1
    assert _query(svc) == (False, "after repair")


def test_reset_from_fresh_service_changes_generation_even_if_old_cache_was_not_opened(app_config, tmp_path):
    svc = _svc(app_config, ["before reset"])
    _index(svc, tmp_path)
    assert _query(svc) == (False, "before reset")
    before = corpus_cache_revision(svc.root)
    old_mode = svc._cache_mode("lexical", None)
    fresh = _svc(app_config, ["after reset"])
    assert fresh._cache is None
    fresh.reset()
    assert corpus_cache_revision(fresh.root) != before
    assert fresh._cache_mode("lexical", None) != old_mode
    assert _query(fresh)[0] is False
