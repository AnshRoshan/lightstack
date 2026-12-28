"""Abrupt process exit at concrete publication boundaries on disposable stores.

The child exits without Python cleanup, after synchronous calls have returned.
These fixtures exercise process interruption, not power loss or fsync guarantees.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import FakeEmbeddings

from lightstack.cache import ready_corpus_revision
from lightstack.config import AppConfig
from lightstack.index_doctor import inspect_index
from lightstack.recovery_plan import plan_index_recovery
from lightstack.service import ALL_MODES, LightStack
from lightstack.types import Document
from lightstack.writer_journal import WriterRecoveryRequired, load_writer_manifest

_CRASH = 79
_STAGES = ("pending-journal", "vector-written", "before-ready")
_OLD = Document("old", "fictional-a.md", "Old title", "Oldword original evidence.")
_NEW = Document("new", "fictional-a.md", "New title", "Newword revised evidence.")
_OTHER = Document("other", "fictional-b.md", "Other title", "Otherword retained evidence.")


def _service(root: Path, *, embed=True) -> LightStack:
    cfg = AppConfig(mode="local")
    cfg.index.root = str(root)
    cfg.graph.enabled = False
    cfg.runtime.offline = True
    cfg.generation.trace_enabled = False
    service = LightStack(cfg)
    if embed:
        service._embeddings = FakeEmbeddings()
    return service


def _crash_child(root: Path, stage: str) -> None:
    service = _service(root)
    pipeline = service.pipeline
    assert pipeline.index_documents([_OLD, _OTHER], with_graph=False).indexed == 2
    assert ready_corpus_revision(root) is not None
    if stage == "pending-journal":
        original = pipeline._save_manifest

        def save_then_exit(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(_CRASH)

        pipeline._save_manifest = save_then_exit
    elif stage == "vector-written":
        original_add = pipeline.vector.add

        def add_then_exit(*args, **kwargs):
            original_add(*args, **kwargs)
            os._exit(_CRASH)

        pipeline.vector.add = add_then_exit
    elif stage == "before-ready":
        from lightstack.pipeline import mark_corpus_revision

        def stop_ready(root, *, ready):
            if ready:
                os._exit(_CRASH)
            return mark_corpus_revision(root, ready=ready)

        # The final committed manifest has already been saved and checked.
        with patch("lightstack.pipeline.mark_corpus_revision", stop_ready):
            pipeline.index_documents([_NEW], with_graph=False)
        raise AssertionError("ready boundary was not reached")
    else:
        raise AssertionError("unknown fixture boundary")
    pipeline.index_documents([_NEW], with_graph=False)
    raise AssertionError("interruption hook was not reached")


def _snapshot(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def _reopen_child(root: Path, stage: str) -> None:
    # A new process must refuse all relevant query routes before opening a
    # provider or store. No fake provider is installed until actual retry.
    service = _service(root, embed=False)
    before = _snapshot(root)
    with (
        patch("lightstack.service.make_embedding_provider", side_effect=AssertionError("provider opened")) as embed,
        patch("lightstack.service.make_llm_provider", side_effect=AssertionError("LLM opened")) as llm,
    ):
        for mode in sorted(ALL_MODES):
            events = list(service.stream_query("Newword", mode=mode, use_cache=False))
            assert [event["type"] for event in events] == ["error", "done"], (mode, events)
            assert events[-1]["error_code"] == "corpus_recovery_required"
            assert not events[-1]["answer"] and not events[-1]["citations"]
        assert not embed.mock_calls and not llm.mock_calls
    assert service._embeddings is None and service._llm is None
    assert service._vector is None and service._lexical is None
    assert _snapshot(root) == before

    if stage == "before-ready":
        with pytest.raises(WriterRecoveryRequired):
            load_writer_manifest(root, retry_sources=[(_NEW.source, _NEW.id)])
        with patch("lightstack.service.make_embedding_provider", side_effect=AssertionError("provider opened")) as embed:
            with pytest.raises(WriterRecoveryRequired):
                _ = service.pipeline
            with pytest.raises(WriterRecoveryRequired):
                service.ingest([])
            assert not embed.mock_calls
        assert _snapshot(root) == before
        plan = plan_index_recovery(root, writers_stopped=True)
        assert plan["status"] == "recovery_required"
        assert plan["writer_intent"]["state"] == "unverified_or_missing"
        assert not plan["writer_intent"]["explicit_retry_candidate"]
        assert "prepare_replacement_index" in {action["code"] for action in plan["actions"]}
        assert not plan["automatic_repair"] and not plan["marker_changes"]
        assert ready_corpus_revision(root) is None
        return

    plan = plan_index_recovery(root, writers_stopped=True)
    assert plan["writer_intent"]["state"] == "validated_pending"
    assert plan["writer_intent"]["explicit_retry_candidate"]
    assert not plan["automatic_repair"]
    assert _snapshot(root) == before
    journal = load_writer_manifest(root)
    assert journal[_NEW.source]["doc_id"] == _NEW.id
    assert journal[_NEW.source]["pending"] is True
    assert journal[_NEW.source]["retired_ids"] == [_OLD.id]
    assert not journal[_OTHER.source].get("pending")
    # Reopen the actual native stores before retry. Their mismatch after the
    # one-store boundary is observable, not fabricated by the fake model.
    service._embeddings = FakeEmbeddings()
    lexical = service.lexical
    vector = service.vector
    if stage == "pending-journal":
        assert lexical.search("Oldword") and not lexical.search("Newword")
        assert vector.count() == 2
    else:
        assert not lexical.search("Oldword") and not lexical.search("Newword")
        assert vector.count() == 2
        rows = vector.context_neighbors(_NEW.id, _NEW.source, [0])
        assert len(rows) == 1 and rows[0]["text"] == _NEW.text
    assert lexical.search("Otherword")
    assert service.pipeline.index_documents([_NEW], with_graph=False).indexed == 1
    assert ready_corpus_revision(root) is not None
    committed = load_writer_manifest(root)
    assert set(committed) == {_NEW.source, _OTHER.source}
    assert committed[_NEW.source]["doc_id"] == _NEW.id
    assert all(not row.get("pending") and not row.get("retired_ids") for row in committed.values())
    assert vector.count() == 2
    assert not lexical.search("Oldword") and lexical.search("Newword") and lexical.search("Otherword")
    assert not vector.context_neighbors(_OLD.id, _OLD.source, [0])
    assert len(vector.context_neighbors(_NEW.id, _NEW.source, [0])) == 1
    assert len(vector.context_neighbors(_OTHER.id, _OTHER.source, [0])) == 1
    assert inspect_index(root)["status"] == "healthy"


def _child(action: str, root: Path, stage: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 -- executable self and fixed fixture args
        [sys.executable, str(Path(__file__).resolve()), action, str(root), stage],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        text=True, capture_output=True, timeout=90, check=False,
    )


@pytest.mark.parametrize("stage", _STAGES)
def test_abrupt_interruption_before_publication(tmp_path, stage):
    root = tmp_path / "index"
    crashed = _child("crash", root, stage)
    assert crashed.returncode == _CRASH, crashed.stdout + crashed.stderr
    assert (root / "cache-revision").read_text().startswith("dirty:")
    reopened = _child("reopen", root, stage)
    assert reopened.returncode == 0, reopened.stdout + reopened.stderr
    assert (ready_corpus_revision(root) is None) == (stage == "before-ready")


if __name__ == "__main__":
    action, root, stage = sys.argv[1:]
    if action == "crash":
        _crash_child(Path(root), stage)
    elif action == "reopen":
        _reopen_child(Path(root), stage)
    else:
        raise AssertionError("unknown fixture action")
