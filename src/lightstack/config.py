"""Configuration: YAML + env, with provider resolution per stack mode."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

from .errors import ConfigError
from .utils import get_logger

log = get_logger("lightstack.config")

DEFAULT_OLLAMA_BASE = "http://localhost:11434/v1"
DEFAULT_LOCAL_EMBED = "BAAI/bge-small-en-v1.5"
DEFAULT_CLOUD_EMBED = "text-embedding-3-small"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class EmbeddingRoles(BaseModel):
    """Explicit local profile; the operator pins the complete trusted artifact bundle."""
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    # A declaration, not a verification of the bytes currently on disk.
    artifact_revision: str = Field(pattern=r"^[0-9a-f]{64}$", min_length=64, max_length=64)
    query_prompt: str = Field(max_length=512)
    document_prompt: str = Field(max_length=512)


class EmbeddingConfig(BaseModel):
    roles: EmbeddingRoles | None = None

    provider: str = "auto"
    model: str = "auto"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    batch_size: int = 64
    reuse_enabled: bool = False
    reuse_max_entries: int = Field(default=10_000, ge=1, le=100_000)
    reuse_max_bytes: int = Field(default=64 * 1024 * 1024, ge=4, le=1024 * 1024 * 1024)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        values = handler(self)
        if self.roles is None:
            # Preserve pre-role cache, staged-job and configuration identity.
            values.pop("roles", None)
        return values


class LLMConfig(BaseModel):
    provider: str = "auto"
    model: str = "auto"
    base_url: str | None = None
    temperature: float = 0.2
    max_tokens: int = 2048
    context_window_tokens: int | None = Field(default=None, ge=256, le=2_000_000)


class RerankConfig(BaseModel):
    provider: str = "auto"
    model: str = DEFAULT_RERANK_MODEL
    max_candidates: int | None = Field(default=None, ge=2, le=1000)


class ChunkingConfig(BaseModel):
    size: int = 512
    overlap: int = 64
    min_size: int = 80


class GraphConfig(BaseModel):
    enabled: bool = True
    backend: str = "sqlite"
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password_env: str = "NEO4J_PASSWORD"
    community_summaries: bool = True
    max_hops: int = 2
    workers: int = 3


class AgentConfig(BaseModel):
    max_steps: int = 8
    top_k: int = 8
    evidence_grading: bool = True  # CRAG-style check after each retrieval tool
    evidence_grader: str = "heuristic"  # heuristic | llm
    strip_refinement: bool = True  # keep only query-relevant sentences from graded evidence
    memory_turns: int = 3  # conversation turns remembered per session (0 disables memory)
    recall_enabled: bool = True  # past Q&A becomes retrievable via the recall_memory tool
    query_intelligence: bool = True  # adaptive routing: classify before retrieval (mode=auto)
    fast_routing: bool = False  # conservative no-LLM routing for narrowly recognized questions
    parallel_hybrid: bool = False  # overlap independent dense and lexical retrieval legs
    diverse_evidence: bool = False  # defer literal redundancy at the same observed location
    batch_probe_embeddings: bool = False  # one bounded embedding call for decomposed probes
    requirement_ledger: bool = False  # exact per-probe retained evidence, not entailment
    hierarchical_context: bool = False  # direct indexed supplements; requires a configured prompt budget
    author_linked_context: bool = False  # certified local Markdown one-hop supplements
    query_expansion: bool = False  # additive variants returned by the existing auto classifier


class CacheConfig(BaseModel):
    enabled: bool = True
    threshold: float = 0.95
    fuzzy_threshold: float = 0.98
    evidence_enabled: bool = False
    evidence_max_entries: int = Field(default=64, ge=1, le=1024)
    evidence_max_bytes: int = Field(default=4 * 1024 * 1024, ge=1, le=64 * 1024 * 1024)


class IndexConfig(BaseModel):
    root: str = ".lightstack"
    lexical_profile: Literal["legacy-v1", "unicode-nfc-v1", "unicode-table-v1"] = "legacy-v1"
    capture_source_receipts: bool = False  # opt-in verified native source byte snapshot
    capture_cross_references: bool = False  # narrow complete raw Markdown certificates; requires source receipts
    document_collections_enabled: bool = False  # explicit local retrieval definitions, not ACLs
    ann_enabled: bool = Field(default=False, strict=True)  # explicit qualified local IVF_FLAT derivative; exact by default


class GenerationConfig(BaseModel):
    verify_answers: bool = True  # atomic-claim verification pass after generation
    abstain_threshold: float = 0.5  # supported_ratio below this -> abstain instead of guessing
    trace_enabled: bool = True
    trace_keep: int = 200  # number of trace files retained


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    auth_token: str | None = None  # when set, operational API endpoints require Bearer auth
    cors_origins: list[str] = Field(default_factory=list, max_length=16)
    max_request_bytes: int = Field(default=256 * 1024, ge=1024, le=1024 * 1024)
    uploads_enabled: bool = False
    quote_lookup_enabled: bool = Field(default=False, strict=True)  # exact stored locations; bearer required
    source_inventory_enabled: bool = False  # authenticated display-only manifest inventory
    collection_picker_enabled: bool = Field(default=False, strict=True)  # explicit bearer-authenticated Studio scopes
    ingestion_job_status_enabled: bool = Field(default=False, strict=True)  # explicit bearer-authenticated recorded jobs
    upload_max_file_bytes: int = Field(default=50 * 1024 * 1024, ge=1, le=50 * 1024 * 1024)
    upload_max_total_bytes: int = Field(default=256 * 1024 * 1024, ge=1, le=512 * 1024 * 1024)
    upload_max_files: int = Field(default=64, ge=1, le=64)

    @field_validator("cors_origins")
    @classmethod
    def _validate_origins(cls, values: list[str]) -> list[str]:
        for value in values:
            if any(char.isspace() or ord(char) < 33 for char in value):
                raise ValueError("cors_origins must contain exact HTTP(S) origins")
            try:
                parsed = urlsplit(value)
                valid = (
                    parsed.scheme in {"http", "https"}
                    and parsed.hostname not in {None, "*"}
                    and parsed.port != 0
                    and parsed.username is None
                    and parsed.password is None
                    and value == f"{parsed.scheme}://{parsed.netloc}"
                )
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("cors_origins must contain exact HTTP(S) origins")
        return values


VERTICAL_PRESETS: dict[str, dict] = {
    # domain-tuned defaults; override anything in lightstack.yaml afterwards
    "legal": {
        "chunking": {"size": 384, "overlap": 48, "min_size": 60},
        "prompt_appendix": (
            "DOMAIN: legal documents. Quote operative clause language verbatim when it matters. "
            "Cite section numbers, statute identifiers and defined terms exactly as written. "
            "Distinguish binding text from recitals and commentary."
        ),
    },
    "medical": {
        "chunking": {"size": 512, "overlap": 96, "min_size": 80},
        "prompt_appendix": (
            "DOMAIN: medical research. Always surface population, intervention and dosage details "
            "when present. Flag uncertainty and study limitations explicitly. Never merge findings "
            "from different studies without attribution."
        ),
    },
    "academic": {
        "chunking": {"size": 640, "overlap": 96, "min_size": 80},
        "prompt_appendix": (
            "DOMAIN: academic papers. Preserve author-year attribution for every claim. "
            "Distinguish established results from hypotheses and from the authors' speculation. "
            "Note dataset and methodology names exactly."
        ),
    },
}


class RuntimeConfig(BaseModel):
    offline: bool = False


class OcrConfig(BaseModel):
    enabled: bool = False
    language: str = Field(default="eng", pattern=r"^[a-zA-Z0-9_]{1,32}(?:\+[a-zA-Z0-9_]{1,32}){0,3}$")
    dpi: int = Field(default=220, ge=96, le=300, strict=True)
    max_pages: int = Field(default=12, ge=1, le=100, strict=True)
    max_pixels: int = Field(default=8_000_000, ge=1, le=16_000_000, strict=True)
    max_total_pixels: int = Field(default=48_000_000, ge=1, le=160_000_000, strict=True)
    page_timeout: float = Field(default=12, ge=0.1, le=30)
    document_timeout: float = Field(default=90, ge=0.1, le=300)

    def options(self):
        if not self.enabled:
            return None
        from .ingestion.pdf_ocr import OcrOptions

        return OcrOptions(**self.model_dump(exclude={"enabled"}))


class AppConfig(BaseModel):
    mode: str = "hybrid"
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    vertical: str | None = None  # legal | medical | academic — applies domain presets
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    databases: dict[str, str] = Field(default_factory=dict)
    index: IndexConfig = Field(default_factory=IndexConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def resolved_root(self, base: Path | None = None) -> Path:
        p = Path(self.index.root)
        if not p.is_absolute():
            p = (base or Path.cwd()) / p
        return p

    def resolve_providers(self) -> AppConfig:
        """Fill in 'auto' choices based on mode + environment."""
        mode = self.mode.lower()
        if self.runtime.offline and mode != "local":
            raise ConfigError("offline runtime requires mode: local")
        if mode not in {"local", "cloud", "hybrid"}:
            raise ConfigError(f"mode must be local|cloud|hybrid, got {self.mode!r}")

        emb = self.embedding.model_copy()
        llm = self.llm.model_copy()
        rr = self.rerank.model_copy()

        openai_key = bool(os.environ.get("OPENAI_API_KEY"))
        anthropic_key = bool(os.environ.get("ANTHROPIC_API_KEY"))

        if mode == "local":
            if emb.provider == "auto":
                emb.provider = "sentence-transformers"
            if emb.model == "auto":
                emb.model = DEFAULT_LOCAL_EMBED
            if rr.provider == "auto":
                rr.provider = "cross-encoder"
            if llm.provider == "auto":
                llm.provider = "ollama"
                llm.base_url = llm.base_url or DEFAULT_OLLAMA_BASE
                if llm.model == "auto":
                    llm.model = "llama3.1"
        elif mode == "cloud":
            if emb.provider == "auto":
                emb.provider = "openai-compatible"
                emb.base_url = emb.base_url or "https://api.openai.com/v1"
            if emb.model == "auto":
                emb.model = DEFAULT_CLOUD_EMBED
            if rr.provider == "auto":
                rr.provider = "none"
            if llm.provider == "auto":
                if openai_key:
                    llm.provider, llm.model = "openai", (
                        llm.model if llm.model != "auto" else "gpt-4o-mini"
                    )
                elif anthropic_key:
                    llm.provider, llm.model = "anthropic", (
                        llm.model if llm.model != "auto" else "claude-sonnet-4-20250514"
                    )
                else:
                    raise ConfigError(
                        "cloud mode needs OPENAI_API_KEY or ANTHROPIC_API_KEY in the environment"
                    )
        else:
            if emb.provider == "auto":
                emb.provider = "sentence-transformers"
            if emb.model == "auto":
                emb.model = DEFAULT_LOCAL_EMBED
            if rr.provider == "auto":
                rr.provider = "cross-encoder"
            if llm.provider == "auto":
                if openai_key:
                    llm.provider, llm.model = "openai", (
                        llm.model if llm.model != "auto" else "gpt-4o-mini"
                    )
                elif anthropic_key:
                    llm.provider, llm.model = "anthropic", (
                        llm.model if llm.model != "auto" else "claude-sonnet-4-20250514"
                    )
                else:
                    llm.provider = "ollama"
                    llm.base_url = llm.base_url or DEFAULT_OLLAMA_BASE
                    if llm.model == "auto":
                        llm.model = "llama3.1"

        if llm.provider == "ollama":
            llm.base_url = llm.base_url or DEFAULT_OLLAMA_BASE
            if llm.model == "auto":
                llm.model = "llama3.1"

        if emb.roles is not None and (not self.runtime.offline or emb.provider != "sentence-transformers"):
            raise ConfigError("embedding roles require offline local sentence-transformers")

        out = self.model_copy()
        out.embedding, out.llm, out.rerank = emb, llm, rr

        if self.vertical:
            if self.vertical not in VERTICAL_PRESETS:
                raise ConfigError(
                    f"unknown vertical {self.vertical!r}; valid: {sorted(VERTICAL_PRESETS)}"
                )
            preset = VERTICAL_PRESETS[self.vertical]
            out.chunking = out.chunking.model_copy(update=preset["chunking"])

        from .runtime_policy import validate_offline

        validate_offline(out)
        return out


def load_config(path: str | Path | None = None) -> AppConfig:
    data: dict[str, Any] = {}
    if path is None:
        for candidate in ("lightstack.yaml", "lightstack.yml"):
            p = Path(candidate)
            if p.exists():
                path = p
                break
    if path is not None and Path(path).exists():
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            raise ConfigError(f"invalid YAML in {path}: {e}") from e
    elif path is not None:
        raise ConfigError(f"config file not found: {path}")

    cfg = AppConfig(**data)
    # container/CI overrides via environment
    if os.environ.get("LIGHTSTACK_AUTH_TOKEN"):
        cfg.server.auth_token = os.environ["LIGHTSTACK_AUTH_TOKEN"]
    return cfg


def save_config(cfg: AppConfig, path: str | Path) -> None:
    Path(path).write_text(
        yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
