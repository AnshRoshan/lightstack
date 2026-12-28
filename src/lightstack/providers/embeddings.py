"""Embedding providers: local sentence-transformers or any OpenAI-compatible API."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..config import EmbeddingConfig
from ..errors import ProviderError
from ..runtime_policy import local_model_directory, require_local_endpoint
from ..utils import get_logger

log = get_logger("lightstack.embeddings")


def _normalized_matrix(values, count: int, expected_dim: int) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProviderError("embedding response is not a numeric matrix") from exc
    if (
        arr.ndim != 2
        or arr.shape[0] != count
        or arr.shape[1] == 0
        or (expected_dim and expected_dim != arr.shape[1])
        or not np.isfinite(arr).all()
    ):
        raise ProviderError("embedding response has invalid count, dimension, or values")
    # Accumulate in float64 to avoid overflow for finite float32 inputs.
    norms = np.linalg.norm(arr.astype(np.float64), axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


class EmbeddingProvider(ABC):
    name: str = "base"
    dim: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return (n, dim) float32 L2-normalized matrix."""


class SentenceTransformerEmbeddings(EmbeddingProvider):
    name = "sentence-transformers"

    def __init__(self, model_name: str, batch_size: int = 64, *, offline: bool = False):
        if batch_size <= 0:
            raise ProviderError("embedding batch_size must be positive")
        self.model_name = model_name
        self.offline = offline
        self.batch_size = batch_size
        self._model = None
        self.dim = 0

    def _ensure(self):
        if self._model is None:
            model = str(local_model_directory(self.model_name)) if self.offline else self.model_name
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ProviderError(
                    "Local embeddings unavailable; run 'uv sync --locked --extra local' "
                    "in the LightStack checkout or configure a local OpenAI-compatible embedding endpoint"
                ) from e
            device = "cuda" if torch.cuda.is_available() else "cpu"
            log.info("loading embedding model %s on %s …", self.model_name, device)
            options = {"local_files_only": True, "trust_remote_code": False, "model_kwargs": {"use_safetensors": True}} if self.offline else {}
            self._model = SentenceTransformer(model, device=device, **options)
            self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        self._ensure()
        vecs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 128,
        )
        return _normalized_matrix(vecs, len(texts), self.dim)


class OpenAICompatEmbeddings(EmbeddingProvider):
    name = "openai-compatible"

    def __init__(self, model: str, base_url: str | None, api_key_env: str, batch_size: int = 64, *, offline: bool = False):
        import os

        if batch_size <= 0:
            raise ProviderError("embedding batch_size must be positive")
        self.model_name = model
        self.base_url = base_url
        api_key = (os.environ.get(api_key_env) if not offline or api_key_env != "OPENAI_API_KEY" else None) or "not-needed"
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ProviderError(f"openai package missing: {e}") from e
        options = {}
        if offline:
            require_local_endpoint(base_url)
            from openai import DefaultHttpxClient

            options["http_client"] = DefaultHttpxClient(trust_env=False, follow_redirects=False)
        self.client = OpenAI(base_url=base_url, api_key=api_key, **options)
        self.batch_size = batch_size
        self.dim = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:32000] for t in texts[i : i + self.batch_size]]
            resp = self.client.embeddings.create(model=self.model_name, input=batch)
            indexed: dict[int, list[float]] = {}
            for row in resp.data:
                index = row.index
                if type(index) is not int or not 0 <= index < len(batch) or index in indexed:
                    raise ProviderError("embedding response has invalid or duplicate batch indices")
                indexed[index] = row.embedding
            if len(indexed) != len(batch):
                raise ProviderError("embedding response is missing batch indices")
            out.extend(indexed[index] for index in range(len(batch)))
        arr = _normalized_matrix(out, len(texts), self.dim)
        if self.dim == 0:
            self.dim = int(arr.shape[1])
            log.info("embedding dim=%d via %s", self.dim, self.model_name)
        return arr


def make_embedding_provider(cfg: EmbeddingConfig, *, offline: bool = False) -> EmbeddingProvider:
    if cfg.provider == "sentence-transformers":
        return SentenceTransformerEmbeddings(cfg.model, cfg.batch_size, offline=offline)
    if cfg.provider == "openai-compatible":
        return OpenAICompatEmbeddings(cfg.model, cfg.base_url, cfg.api_key_env, cfg.batch_size, offline=offline)
    raise ProviderError(f"unknown embedding provider: {cfg.provider}")
