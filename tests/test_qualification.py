"""The qualification preflight must never masquerade as live runtime proof."""

from __future__ import annotations

import json

from lightstack import qualification
from lightstack.config import AppConfig


def config(tmp_path):
    cfg = AppConfig(mode="local")
    cfg.runtime.offline = True
    cfg.embedding.provider = "openai-compatible"
    cfg.embedding.base_url = "http://127.0.0.1:5000/v1"
    cfg.rerank.provider = "none"
    cfg.index.root = str(tmp_path / "must-not-create-index")
    return cfg


def test_preflight_no_real_runtime_or_browser_claim(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "_available", lambda _: True)
    monkeypatch.setattr(qualification.shutil, "which", lambda _: "/secret/path/bin")
    cfg = config(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sensitive-test-key")
    cfg.server.auth_token = "sensitive-test-token"
    report = qualification.inspect_qualification(cfg)
    assert report["status"] == "preflight-only"
    assert not report["runtime_qualified"]
    assert report["checks"]["runtime_embedding"]["status"] == "unverified"
    assert report["checks"]["runtime_llm"]["status"] == "unverified"
    assert report["checks"]["browser"]["status"] == "executable-on-path"
    serialized = json.dumps(report)
    assert "/secret/path/bin" not in serialized and "127.0.0.1" not in serialized
    assert "sensitive-test-key" not in serialized and "sensitive-test-token" not in serialized
    assert not cfg.resolved_root().exists()


def test_disabled_or_invalid_offline_config_is_blocked(tmp_path):
    cfg = config(tmp_path)
    cfg.runtime.offline = False
    report = qualification.inspect_qualification(cfg)
    assert "runtime_policy" in report["blockers"]
    assert report["checks"]["runtime_policy"]["status"] == "not-enabled"
    cfg.runtime.offline = True
    cfg.embedding.base_url = "https://private-unauthorized-host.test"
    report = qualification.inspect_qualification(cfg)
    assert report["status"] == "blocked"
    assert report["checks"]["runtime_policy"]["status"] == "invalid"
    assert "private-unauthorized-host" not in json.dumps(report)


def test_optional_and_required_prerequisites_distinct(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "_available", lambda name: name not in {"docx", "pptx", "playwright", "tantivy"})
    monkeypatch.setattr(qualification.shutil, "which", lambda _: None)
    cfg = config(tmp_path)
    report = qualification.inspect_qualification(cfg)
    assert report["blockers"] == ["core_modules"]
    assert report["checks"]["core_modules"]["missing"] == ["tantivy"]
    assert report["checks"]["office_modules"]["status"] == "optional-missing"
    assert report["checks"]["browser"]["status"] == "not-found-on-path"
    cfg.ocr.enabled = True
    report = qualification.inspect_qualification(cfg)
    assert "ocr_binary" in report["blockers"]


def test_explicit_ocr_artifact_presence_not_engine_readiness(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "_available", lambda _: True)
    monkeypatch.setattr(qualification.shutil, "which", lambda _: "/owned/tesseract")
    monkeypatch.setenv("TESSDATA_PREFIX", str(tmp_path))
    cfg = config(tmp_path)
    cfg.ocr.enabled = True
    cfg.ocr.language = "eng+deu"
    (tmp_path / "eng.traineddata").write_bytes(b"not a real artifact")
    report = qualification.inspect_qualification(cfg)
    assert report["checks"]["ocr_language_data"]["status"] == "missing-at-configured-path"
    assert "ocr_language_data" in report["blockers"]
    (tmp_path / "deu.traineddata").write_bytes(b"not a real artifact")
    report = qualification.inspect_qualification(cfg)
    assert report["checks"]["ocr_language_data"]["status"] == "artifacts-present"
    assert report["status"] == "preflight-only" and not report["runtime_qualified"]
    cfg.ocr.language = "../../unexpected"
    assert qualification.inspect_qualification(cfg)["checks"]["ocr_language_data"]["status"] == "invalid"


def test_real_synthetic_native_index_exact_independent_locations_no_providers(monkeypatch):
    from lightstack import service

    def forbidden(*args, **kwargs):
        raise AssertionError("real provider initialization forbidden")

    for factory in ("make_embedding_provider", "make_llm_provider", "make_reranker"):
        monkeypatch.setattr(service, factory, forbidden)
    report = qualification.synthetic_qualification()
    assert report["status"] == "synthetic-structural-pass"
    assert all(report["checks"].values())
    assert report["independent_expected_location_cases"] == 20
    assert report["page_top1_exact_locations"] == report["chunk_top1_exact_locations"] == 20
    assert report["real_provider_calls"] == 0
    assert not report["browser_launched"]
    assert "fixture.csv" not in json.dumps(report)


def test_main_refuses_unreadable_config_and_never_reports_raw_path(tmp_path, capsys):
    result = qualification.main(["--config", str(tmp_path / "secret.yml")])
    assert result == 1
    output = capsys.readouterr().out
    assert "secret.yml" not in output
    assert json.loads(output)["blockers"] == ["configuration_unreadable_or_invalid"]


def test_cli_synthetic_is_explicit_and_failure_is_not_a_pass(tmp_path, monkeypatch, capsys):
    path = tmp_path / "local.yml"
    path.write_text("mode: local\nruntime:\n  offline: true\nembedding:\n  provider: openai-compatible\n  base_url: http://127.0.0.1:5000/v1\nrerank:\n  provider: none\n")
    monkeypatch.setattr(qualification, "_available", lambda _: True)
    invoked = []

    def failed():
        invoked.append(1)
        raise ValueError("private error contents")

    monkeypatch.setattr(qualification, "synthetic_qualification", failed)
    assert qualification.main(["--config", str(path)]) == 0
    assert not invoked
    assert json.loads(capsys.readouterr().out)["status"] == "preflight-only"
    assert qualification.main(["--config", str(path), "--synthetic"]) == 1
    output = capsys.readouterr().out
    assert invoked == [1]
    assert "private error contents" not in output
    assert json.loads(output)["synthetic"]["status"] == "failed"


def test_offline_starter_is_explicit_local_no_cloud_fallback(monkeypatch):
    from pathlib import Path

    from lightstack.config import load_config

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-not-a-real-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-not-a-real-key")
    monkeypatch.delenv("LIGHTSTACK_AUTH_TOKEN", raising=False)
    cfg = load_config(Path(__file__).parents[1] / "config.offline.example.yaml").resolve_providers()
    assert cfg.mode == "local" and cfg.runtime.offline
    assert cfg.embedding.provider == "openai-compatible" and cfg.llm.provider == "ollama"
    assert cfg.embedding.base_url == cfg.llm.base_url == "http://127.0.0.1:11434/v1"
    assert cfg.embedding.api_key_env == "LIGHTSTACK_LOCAL_EMBEDDING_KEY"
    assert cfg.rerank.provider == "none" and not cfg.graph.enabled
    assert not cfg.cache.enabled and not cfg.generation.trace_enabled
    assert cfg.index.root == ".lightstack-offline" and not cfg.databases
    assert cfg.server.host == "127.0.0.1" and cfg.server.auth_token is None
    assert not cfg.server.uploads_enabled and not cfg.server.collection_picker_enabled
    assert not cfg.server.ingestion_job_status_enabled
