"""Offline policy must reject unsupported paths before resource work."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lightstack.agent.tools import ToolContext, make_executor
from lightstack.config import AppConfig
from lightstack.errors import ConfigError, ProviderError
from lightstack.ingestion import parsers
from lightstack.providers.embeddings import SentenceTransformerEmbeddings
from lightstack.providers.reranker import CrossEncoderReranker
from lightstack.runtime_policy import inspect_runtime, require_local_endpoint
from lightstack.service import LightStack


def offline_config() -> AppConfig:
    cfg = AppConfig(mode="local")
    cfg.runtime.offline = True
    return cfg


@pytest.mark.parametrize("endpoint", [
    None, "https://example.test/v1", "http://127.0.0.1.example.test/v1",
    "http://localhost@external.test", "http://127.0.0.1:0/v1",
    "http://127.0.0.1/v1?redirect=external", "ftp://127.0.0.1",
])
def test_remote_endpoints_rejected(endpoint):
    with pytest.raises(ConfigError, match="loopback"):
        require_local_endpoint(endpoint)


@pytest.mark.parametrize("endpoint", ["http://localhost:11434/v1", "http://127.0.0.1/v1", "http://[::1]:1234/v1"])
def test_loopback_endpoints_accepted(endpoint):
    require_local_endpoint(endpoint)


def test_offline_config_refuses_cloud_and_remote_databases(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-env")
    cfg = offline_config()
    assert cfg.resolve_providers().llm.provider == "ollama"
    cfg.mode = "cloud"
    with pytest.raises(ConfigError, match="mode: local"):
        cfg.resolve_providers()
    cfg = offline_config()
    cfg.llm.provider = "openai"
    with pytest.raises(ConfigError, match="local LLM"):
        cfg.resolve_providers()
    cfg = offline_config()
    cfg.databases["remote"] = "postgresql://fake@external.test/db"
    with pytest.raises(ConfigError, match="SQLite"):
        cfg.resolve_providers()


def test_missing_artifacts_before_import_or_construction(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    for call in (
        lambda: SentenceTransformerEmbeddings(str(tmp_path / "absent"), offline=True).embed(["text"]),
        lambda: CrossEncoderReranker(str(tmp_path / "absent"), offline=True).rerank("x", [SimpleNamespace(text="y")]),
    ):
        with pytest.raises(ProviderError, match="offline model artifacts unavailable"):
            call()


def test_model_constructors_force_offline_parameters(monkeypatch, tmp_path):
    calls = []

    class Model:
        def __init__(self, path, **kwargs):
            calls.append((path, kwargs))

        def get_sentence_embedding_dimension(self):
            return 1

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model, CrossEncoder=Model))
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"fake model")
    (tmp_path / "tokenizer.json").write_text("{}")
    SentenceTransformerEmbeddings(str(tmp_path), offline=True)._ensure()
    CrossEncoderReranker(str(tmp_path), offline=True)._ensure()
    assert len(calls) == 2
    for path, options in calls:
        assert Path(path) == tmp_path
        assert options["local_files_only"] is True
        assert options["trust_remote_code"] is False
        assert options["model_kwargs"] == {"use_safetensors": True}


def test_missing_shard_or_tokenizer_refused_before_model_load(tmp_path):
    from lightstack.runtime_policy import local_model_directory

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"k":"model-00001.safetensors"}}')
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ProviderError, match="offline model artifacts unavailable"):
        local_model_directory(str(tmp_path))
    (tmp_path / "model-00001.safetensors").write_bytes(b"weights")
    assert local_model_directory(str(tmp_path)) == tmp_path
    (tmp_path / "tokenizer.json").unlink()
    with pytest.raises(ProviderError, match="offline model artifacts unavailable"):
        local_model_directory(str(tmp_path))


def test_readiness_is_static_and_never_claims_endpoint_verified(monkeypatch):
    monkeypatch.setattr("lightstack.runtime_policy.find_spec", lambda _: None)
    cfg = offline_config()
    report = inspect_runtime(cfg)
    assert report["offline"] is True
    assert report["checks"]["embedding"]["status"] == "missing"
    assert report["checks"]["llm"]["status"] == "unverified"
    assert report["checks"]["docling"]["status"] == "disabled"
    assert "fake-env" not in str(report)


def test_offline_rich_images_refuse_docling_before_initialization(tmp_path, monkeypatch):
    image = tmp_path / "scan.png"
    image.write_bytes(b"image fixture")

    def forbidden():
        raise AssertionError("offline Docling initialization")

    monkeypatch.setattr(parsers, "_get_docling", forbidden)
    with pytest.raises(parsers.ParseError, match="offline runtime"):
        parsers.parse_file(image, offline=True)


def test_offline_explicit_web_tool_refuses_even_authorized_url():
    context = ToolContext(offline=True)
    url = "https://example.test/doc"
    result = make_executor(context, fetch_targets=[url])("fetch_url", {"url": url})
    assert "disabled by the offline runtime policy" in result


def test_offline_model_http_client_rejects_proxy_and_cloud_credentials(monkeypatch):
    from lightstack.providers.embeddings import OpenAICompatEmbeddings
    from lightstack.providers.llm import make_llm_provider

    clients = []
    requests = []

    def fake_transport(**kwargs):
        clients.append(kwargs)
        return object()

    def fake_openai(**kwargs):
        requests.append(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(
        OpenAI=fake_openai, DefaultHttpxClient=fake_transport,
    ))
    monkeypatch.setenv("OPENAI_API_KEY", "fake-provider-key")
    cfg = offline_config()
    cfg.llm.provider = "openai-compatible"
    cfg.llm.base_url = "http://127.0.0.1:11434/v1"
    make_llm_provider(cfg.llm, offline=True)
    OpenAICompatEmbeddings("fake", cfg.llm.base_url, "OPENAI_API_KEY", offline=True)
    assert clients == [{"trust_env": False, "follow_redirects": False}] * 2
    assert [r["api_key"] for r in requests] == ["not-needed", "not-needed"]


def test_service_offline_provider_flags_are_passed(tmp_path, monkeypatch):
    cfg = offline_config()
    cfg.index.root = str(tmp_path)
    captured = []

    def factory(*args, **kwargs):
        captured.append(kwargs.get("offline"))
        return object()

    monkeypatch.setattr("lightstack.service.make_embedding_provider", factory)
    monkeypatch.setattr("lightstack.service.make_llm_provider", factory)
    monkeypatch.setattr("lightstack.service.make_reranker", factory)
    service = LightStack(cfg)
    assert service.embeddings and service.llm and service.reranker
    assert captured == [True, True, True]


def test_runtime_doctor_cli_static_loopback(tmp_path):
    import json

    from typer.testing import CliRunner

    from lightstack.cli import app

    config = tmp_path / "local.yaml"
    config.write_text(
        "mode: local\nruntime: {offline: true}\n"
        "embedding: {provider: openai-compatible, model: local, base_url: 'http://127.0.0.1:11434/v1'}\n"
        "llm: {provider: ollama, model: local, base_url: 'http://127.0.0.1:11434/v1'}\n"
        "rerank: {provider: none}\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["--config", str(config), "runtime-doctor"])
    assert result.exit_code == 0, result.stdout
    report = json.loads(result.stdout)
    assert report["offline"] is True
    assert report["checks"]["embedding"]["status"] == "unverified"
    assert report["checks"]["llm"]["status"] == "unverified"
    assert report["checks"]["docling"]["status"] == "disabled"


@pytest.mark.parametrize(("installed_version", "status", "exit_code"), [
    ("3.0.0", "missing", 1),
    ("4.1.1+local", "missing", 1),
    ("5.0.0", "artifacts-present", 0),
    ("6.0.0", "artifacts-present", 0),
    ("5.0.0rc1", "unverified", 0),
    ("malformed", "unverified", 0),
    (None, "unverified", 0),
])
def test_runtime_doctor_role_metadata_without_model_import(
    tmp_path, monkeypatch, installed_version, status, exit_code,
):
    import json
    from importlib import metadata

    from typer.testing import CliRunner

    from lightstack import runtime_policy
    from lightstack.cli import app

    def version(name):
        assert name == "sentence-transformers"
        if installed_version is None:
            raise metadata.PackageNotFoundError(name)
        return installed_version

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(runtime_policy, "find_spec", lambda _: object())
    # Only static presence is represented; these are not valid model files.
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"fictional")
    cfg = tmp_path / "runtime.yaml"
    cfg.write_text(
        f"mode: local\nruntime: {{offline: true}}\n"
        f"embedding:\n  provider: sentence-transformers\n  model: '{tmp_path}'\n"
        f"  roles: {{artifact_revision: '{'a'*64}', query_prompt: 'query: ', document_prompt: 'passage: '}}\n"
        f"rerank: {{provider: cross-encoder, model: '{tmp_path}'}}\n"
        "llm: {provider: ollama, model: fixture}\n",
        encoding="utf-8",
    )
    # A model import cannot work even if find_spec has reported discoverability.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    result = CliRunner().invoke(app, ["--config", str(cfg), "runtime-doctor"])
    assert result.exit_code == exit_code, result.stdout
    report = json.loads(result.stdout)
    assert report["checks"]["embedding"]["status"] == status
    assert report["checks"]["rerank"]["status"] == "artifacts-present"
    assert report["checks"]["llm"]["status"] == "unverified"
    assert str(tmp_path) not in result.stdout
    # Missing artifacts must remain missing even when version metadata is
    # unknown; symmetric legacy config must not depend on role metadata.
    (tmp_path / "tokenizer.json").unlink()
    result = CliRunner().invoke(app, ["--config", str(cfg), "runtime-doctor"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["checks"]["embedding"]["status"] == "missing"
    assert "directory" in json.loads(result.stdout)["checks"]["embedding"]["detail"]
