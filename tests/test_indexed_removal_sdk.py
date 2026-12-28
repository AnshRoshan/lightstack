"""Explicit SDK/CLI preview surfaces; no removal operation or root creation."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
from test_indexed_removal_preview import _indexed, _tree
from typer.testing import CliRunner

from lightstack import indexed_removal
from lightstack.cache import ready_corpus_revision
from lightstack.cli import app
from lightstack.config import AppConfig, save_config
from lightstack.service import ServiceBusy


def test_sdk_preview_holds_read_gate_without_provider_or_source_work(app_config, tmp_path, monkeypatch):
    svc, rows = _indexed(app_config, tmp_path)
    original = indexed_removal.preview_indexed_removal
    checks = []

    def guarded(*args, **kwargs):
        with pytest.raises(ServiceBusy):
            svc.reset()
        checks.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(indexed_removal, "preview_indexed_removal", guarded)
    svc._embeddings = None
    svc._llm = None
    monkeypatch.setattr("lightstack.service.make_embedding_provider", Mock(side_effect=AssertionError("no model")))
    monkeypatch.setattr("lightstack.service.make_llm_provider", Mock(side_effect=AssertionError("no model")))
    before = _tree(svc.root)
    report = svc.preview_indexed_removal(rows[0]["doc_id"], expected_revision=ready_corpus_revision(svc.root))
    assert checks == [True]
    assert report["state"] == "eligible_for_review" and not report["removal_performed"]
    assert _tree(svc.root) == before
    assert svc._embeddings is None and svc._llm is None
    # The preview is read-only and releases its gate.
    with svc._operation(write=True):
        pass


def test_cli_exact_preview_and_explicit_stopped_writer_requirement(app_config, tmp_path):
    svc, rows = _indexed(app_config, tmp_path)
    cfg = tmp_path / "preview.yaml"
    save_config(svc.cfg, cfg)
    args = ["--config", str(cfg), "index-remove-preview", rows[0]["doc_id"]]
    runner = CliRunner()
    before = _tree(svc.root)
    rejected = runner.invoke(app, args)
    assert rejected.exit_code != 0
    assert "stable local inspection scope" in rejected.output or "writers" in rejected.output.lower()
    accepted = runner.invoke(app, [
        *args, "--expected-revision", ready_corpus_revision(svc.root), "--writers-stopped",
    ])
    assert accepted.exit_code == 0, accepted.output
    report = json.loads(accepted.stdout)
    assert report["state"] == "eligible_for_review" and not report["removal_performed"]
    assert str(svc.root) not in accepted.stdout and rows[0]["path"] not in accepted.stdout
    blocked = runner.invoke(app, [*args, "--expected-revision", "ready:" + "a" * 32, "--writers-stopped"])
    assert blocked.exit_code != 0
    assert json.loads(blocked.stdout)["blockers"] == ["expected_revision_changed"]
    assert _tree(svc.root) == before


def test_cli_absent_root_remains_absent(tmp_path):
    root = tmp_path / "absent"
    cfg = AppConfig(mode="local")
    cfg.graph.enabled = False
    cfg.index.root = str(root)
    path = tmp_path / "preview-empty.yaml"
    save_config(cfg, path)
    result = CliRunner().invoke(app, [
        "--config", str(path), "index-remove-preview", "exact-id", "--writers-stopped",
    ])
    assert result.exit_code != 0
    assert json.loads(result.stdout)["blockers"] == ["local_index_root_unavailable"]
    assert not root.exists()


@pytest.mark.parametrize("missing", [True, False])
def test_cli_invalid_config_fixed_error_and_no_root_creation(tmp_path, missing):
    cfg = tmp_path / "PRIVATE_CONFIG_NAME.yaml"
    if not missing:
        cfg.write_text("graph: {enabled: {malformed: true}}\n")
    result = CliRunner().invoke(app, [
        "--config", str(cfg), "index-remove-preview", "exact-id", "--writers-stopped",
    ])
    assert result.exit_code == 2
    assert "configuration is unavailable" in result.output
    assert "PRIVATE_CONFIG_NAME" not in result.output
    assert not (tmp_path / ".lightstack").exists()
