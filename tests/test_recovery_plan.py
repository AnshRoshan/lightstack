"""Recovery plans are diagnostic only and never edit publication state."""

from __future__ import annotations

import hashlib
import json
from unittest.mock import Mock

from lightstack.cache import mark_corpus_revision
from lightstack.recovery_plan import plan_index_recovery
from lightstack.service import LightStack
from lightstack.types import Document


def _snapshot(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def _live_index(config):
    from conftest import FakeEmbeddings

    service = LightStack(config)
    service._embeddings = FakeEmbeddings()
    doc = Document("fixture", "fixture.pdf", "Fixture", "The local verified recipe.")
    assert service.pipeline.index_documents([doc], with_graph=False).indexed == 1
    return service.root


def test_without_writer_confirmation_plan_does_not_inspect(monkeypatch, tmp_path):
    inspect = Mock(side_effect=AssertionError("must not inspect a potentially active writer"))
    monkeypatch.setattr("lightstack.recovery_plan.inspect_index", inspect)
    plan = plan_index_recovery(tmp_path)
    assert plan["actions"][0]["code"] == "stop_writers"
    assert not inspect.mock_calls and not plan["automatic_repair"]
    assert not list(tmp_path.iterdir())


def test_dirty_native_index_returns_manual_rebuild_plan_without_changing_bytes(app_config):
    root = _live_index(app_config)
    mark_corpus_revision(root, ready=False)
    before = _snapshot(root)
    plan = plan_index_recovery(root, writers_stopped=True)
    assert plan["status"] == "recovery_required" and not plan["publication_admission_passed"]
    assert [a["code"] for a in plan["actions"]] == [
        "preserve_original", "prepare_replacement_index", "validate_replacement",
    ]
    assert not plan["automatic_repair"] and not plan["marker_changes"] and not plan["source_paths_opened"]
    assert _snapshot(root) == before


def test_healthy_index_does_not_recommend_rebuild(app_config):
    root = _live_index(app_config)
    before = _snapshot(root)
    plan = plan_index_recovery(root, writers_stopped=True)
    assert plan["status"] == "no_recovery_indicated" and plan["publication_admission_passed"]
    assert [a["code"] for a in plan["actions"]] == ["verify_sources_separately"]
    assert _snapshot(root) == before


def test_duplicate_manifest_fields_trigger_recovery_even_if_inspection_looks_healthy(app_config):
    root = _live_index(app_config)
    manifest = root / "manifest.jsonl"
    value = manifest.read_text()
    manifest.write_text(value.replace('"doc_id":', '"doc_id":"duplicate", "doc_id":', 1))
    before = _snapshot(root)
    plan = plan_index_recovery(root, writers_stopped=True)
    assert plan["status"] == "recovery_required" and not plan["publication_admission_passed"]
    assert any(x["code"] == "prepare_replacement_index" for x in plan["actions"])
    assert _snapshot(root) == before


def test_unstable_diagnostic_requires_repeat_not_rebuild(monkeypatch, tmp_path):
    monkeypatch.setattr("lightstack.recovery_plan.inspect_index", lambda _: {
        "status": "unknown", "findings": [{"code": "publication_changed_during_inspection", "severity": "unknown"}],
    })
    plan = plan_index_recovery(tmp_path, writers_stopped=True)
    assert [a["code"] for a in plan["actions"]] == ["preserve_original", "repeat_quiescent_inspection"]
    assert not list(tmp_path.iterdir())


def test_recovery_plan_cli_is_read_only_and_requires_writer_confirmation(app_config):
    from typer.testing import CliRunner

    from lightstack.cli import app

    root = _live_index(app_config)
    mark_corpus_revision(root, ready=False)
    before = _snapshot(root)
    cli = CliRunner()
    unconfirmed = cli.invoke(app, ["index-recovery-plan", "--root", str(root)])
    assert unconfirmed.exit_code == 0
    assert json.loads(unconfirmed.output)["actions"][0]["code"] == "stop_writers"
    confirmed = cli.invoke(app, ["index-recovery-plan", "--root", str(root), "--writers-stopped"])
    assert confirmed.exit_code == 0
    plan = json.loads(confirmed.output)
    assert plan["status"] == "recovery_required" and not plan["automatic_repair"]
    assert _snapshot(root) == before


def test_cli_recovery_plan_does_not_create_missing_root(tmp_path):
    import json

    from typer.testing import CliRunner

    from lightstack.cli import app

    root = tmp_path / "missing"
    result = CliRunner().invoke(app, ["index-recovery-plan", "--root", str(root)])
    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["operation"] == "read-only-recovery-plan"
    assert report["automatic_repair"] is False
    assert not root.exists()
