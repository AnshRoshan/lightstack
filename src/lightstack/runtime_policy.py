"""Opt-in offline artifact policy. Readiness is static, not model qualification."""

from __future__ import annotations

import ipaddress
import json
import re
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from .errors import ConfigError, ProviderError


def require_local_endpoint(value: str | None) -> None:
    """Allow only an explicitly configured loopback origin, never a remote fallback."""
    try:
        url = urlsplit(value or "")
        host = url.hostname or ""
        loopback = host == "localhost"
        if not loopback:
            loopback = ipaddress.ip_address(host).is_loopback
        valid = (
            url.scheme in {"http", "https"}
            and loopback
            and url.port != 0
            and url.username is None
            and url.password is None
            and not url.query
            and not url.fragment
            and not any(c.isspace() or ord(c) < 32 for c in (value or ""))
        )
    except ValueError:
        valid = False
    if not valid:
        raise ConfigError("offline runtime requires explicit loopback model endpoints")


def _present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _weights_present(path: Path) -> bool:
    if _present(path / "model.safetensors"):
        return True
    index = path / "model.safetensors.index.json"
    if not _present(index) or index.stat().st_size > 1024 * 1024:
        return False
    try:
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            return False
        shards = set(mapping.values())
        return all(
            isinstance(shard, str)
            and shard.endswith(".safetensors")
            and Path(shard).name == shard
            and _present(path / shard)
            for shard in shards
        )
    except (ValueError, TypeError, KeyError):
        return False


def local_model_directory(model: str) -> Path:
    """Check a trusted, preprovisioned standard Transformers safetensors directory."""
    try:
        path = Path(model).expanduser().resolve(strict=True)
        if (
            path.is_dir()
            and _present(path / "config.json")
            and _weights_present(path)
            and (
                any(_present(path / file) for file in ("tokenizer.json", "tokenizer.model", "vocab.txt", "spiece.model", "sentencepiece.bpe.model"))
                or (_present(path / "vocab.json") and _present(path / "merges.txt"))
            )
        ):
            return path
    except (OSError, ValueError, RuntimeError):
        pass
    raise ProviderError(
        "offline model artifacts unavailable; provision a trusted local model directory "
        "with config.json, tokenizer files and complete safetensors weights, and configure its path"
    )


def validate_offline(cfg) -> None:
    if not cfg.runtime.offline:
        return
    if cfg.mode.lower() != "local":
        raise ConfigError("offline runtime requires mode: local")
    if cfg.embedding.provider == "openai-compatible":
        require_local_endpoint(cfg.embedding.base_url)
    elif cfg.embedding.provider != "sentence-transformers":
        raise ConfigError("offline runtime requires local embeddings")
    if cfg.llm.provider not in {"ollama", "openai-compatible"}:
        raise ConfigError("offline runtime requires a local LLM")
    require_local_endpoint(cfg.llm.base_url)
    if cfg.rerank.provider not in {"none", "noop", "cross-encoder"}:
        raise ConfigError("offline runtime requires local or disabled reranking")
    if cfg.graph.enabled and cfg.graph.backend != "sqlite":
        raise ConfigError("offline runtime supports only the embedded SQLite graph")
    if cfg.databases:
        from sqlalchemy.engine import make_url

        try:
            valid = all(
                make_url(dsn).drivername in {"sqlite", "sqlite+pysqlite"}
                and not make_url(dsn).host
                for dsn in cfg.databases.values()
            )
        except Exception:
            valid = False
        if not valid:
            raise ConfigError("offline runtime supports only local SQLite database URLs")


def _installed(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _role_api_readiness() -> dict[str, str]:
    """Check ordinary installed release metadata, not the actual encoder API."""
    try:
        value = metadata.version("sentence-transformers")
    except (metadata.PackageNotFoundError, OSError, ValueError):
        value = None
    # Match ordinary final release numbers and optional local build tags.
    # Prereleases, unusual schemes and malformed/missing metadata cannot
    # establish API availability; do not import the package to investigate.
    release = re.fullmatch(
        r"(0|[1-9][0-9]{0,8})(?:\.[0-9]{1,9}){1,3}(?:\+[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*)?",
        value,
    ) if isinstance(value, str) and len(value) <= 128 else None
    if release is None:
        return {"status": "unverified", "detail": "Role-aware encoder release metadata unavailable or unverified; actual API availability and execution not checked."}
    if int(release.group(1)) < 5:
        return {"status": "missing", "detail": "Role-aware embeddings require the task-aware API introduced in Sentence Transformers v5; provision the locked local extra."}
    return {"status": "artifacts-present", "detail": "Directory checks and declared task-aware release metadata passed; actual encoder API and model execution not verified."}


def inspect_runtime(config) -> dict:
    """Read-only capability report; no provider import, model load, or socket probe."""
    cfg = config.resolve_providers()
    checks: dict[str, dict[str, str]] = {}
    for name, component in (("embedding", cfg.embedding), ("rerank", cfg.rerank)):
        if component.provider in {"sentence-transformers", "cross-encoder"}:
            if not all(_installed(dep) for dep in ("torch", "sentence_transformers")):
                checks[name] = {"status": "missing", "detail": "Install the locked local extra before offline use."}
            elif cfg.runtime.offline:
                try:
                    local_model_directory(component.model)
                except ProviderError:
                    checks[name] = {"status": "missing", "detail": "Provision a trusted local safetensors directory and configure its path."}
                else:
                    if name == "embedding" and component.roles is not None:
                        checks[name] = _role_api_readiness()
                        continue
                    checks[name] = {"status": "artifacts-present", "detail": "Directory checks passed; weights/tokenizer/model execution not verified."}
            else:
                checks[name] = {"status": "unverified", "detail": "Local model loading may require initial provisioning."}
        elif component.provider in {"none", "noop"}:
            checks[name] = {"status": "disabled", "detail": "Configured off."}
        else:
            checks[name] = {"status": "unverified", "detail": "Configured endpoint/model not contacted."}
    checks["llm"] = {"status": "unverified", "detail": "Configured endpoint/model not contacted."}
    checks["docling"] = (
        {"status": "disabled", "detail": "Offline rich-image conversion is not qualified; native document parsing is unaffected."}
        if cfg.runtime.offline
        else {"status": "unverified", "detail": "Optional Docling install and model resources must be provisioned separately."}
    )
    return {"offline": cfg.runtime.offline, "checks": checks}
