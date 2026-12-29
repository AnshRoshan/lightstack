"""Optional per-request batching of exact decomposed retrieval probes.

This is an ephemeral embedding adapter, not a cache or a new retrieval path.
The existing embedding-provider contract returns matrix rows in input order;
provider-specific response index validation remains in that provider. No
vector is assigned by score, fuzzy query matching, or response text.
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np

from ..errors import ProviderError
from ..providers.embeddings import EmbeddingProvider, embed_for
from ..utils import get_logger

log = get_logger("lightstack.probe_batch")
MAX_PROBES = 4
MAX_PROBE_CHARS = 512
MAX_VECTOR_DIM = 65_536


class _PreparedProbeEmbeddings(EmbeddingProvider):
    """Immutable, strict mapping from exact probe strings to validated vectors."""

    name = "prepared-probe-batch"

    def __init__(self, probes: list[str], matrix: np.ndarray):
        self.dim = int(matrix.shape[1])
        rows = {}
        for probe, row in zip(probes, matrix, strict=True):
            vec = np.array(row, dtype=np.float32, copy=True)
            vec.setflags(write=False)
            rows[probe] = vec
        self._rows = MappingProxyType(rows)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        if len(texts) > MAX_PROBES:
            raise ProviderError("prepared probe batch exceeds the request limit")
        try:
            return np.stack([self._rows[text] for text in texts])
        except (KeyError, TypeError):
            raise ProviderError("requested text was not an exact prepared probe") from None


class _UnavailableProbeBatch(EmbeddingProvider):
    """The only failed-batch result: no automatic repeat provider requests."""

    name = "unavailable-probe-batch"

    def embed(self, texts: list[str]) -> np.ndarray:
        raise ProviderError("prepared probe batch unavailable")


def _dimension(value: object) -> bool:
    return type(value) is int and 0 <= value <= MAX_VECTOR_DIM


def prepare_probe_embeddings(
    provider: EmbeddingProvider, probes: list[str], *,
    enabled: bool = False, expected_dim: int | None = None,
) -> EmbeddingProvider:
    """Use one validated multi-probe embed call when explicitly enabled.

    Disabled, single, oversized, or invalid plans keep the existing provider
    without calling it here. An attempted failed/invalid batch contributes
    no rows and cannot retry the provider: each probe's ordinary hybrid
    retrieval reports dense unavailability and falls back to lexical evidence.
    Because the matrix contract is ordered, equal strings alone share a row.
    """
    if not enabled or not 2 <= len(probes) <= MAX_PROBES:
        return provider
    if any(not isinstance(q, str) or not q.strip() or len(q) > MAX_PROBE_CHARS for q in probes):
        return provider
    try:
        for probe in probes:
            probe.encode("utf-8", errors="strict")
    except UnicodeError:
        return provider
    distinct = list(dict.fromkeys(probes))
    if len(distinct) < 2:
        return provider

    attempted = False
    try:
        declared = getattr(provider, "dim", 0)
        if (
            not _dimension(declared)
            or (expected_dim is not None and (not _dimension(expected_dim) or expected_dim == 0))
            or (declared and expected_dim and declared != expected_dim)
        ):
            return provider
        dimension = expected_dim or declared or None
        attempted = True
        raw = np.asarray(embed_for(provider, distinct, "query"))
        # Do not accept complex, textual, boolean or object values as a
        # float32 matrix. This is stricter only for the optional shortcut.
        if raw.dtype.kind not in "iuf":
            raise ProviderError("prepared probe batch is not a real numeric matrix")
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = np.asarray(raw, dtype=np.float32)
        if (
            matrix.ndim != 2 or matrix.shape[0] != len(distinct)
            or not 1 <= matrix.shape[1] <= MAX_VECTOR_DIM
            or (dimension is not None and matrix.shape[1] != dimension)
            or not np.isfinite(matrix).all()
        ):
            raise ProviderError("prepared probe batch has invalid count, dimension, or values")
        actual = getattr(provider, "dim", 0)
        if not _dimension(actual) or (actual and actual != matrix.shape[1]):
            raise ProviderError("prepared probe batch differs from provider dimension")
        return _PreparedProbeEmbeddings(distinct, matrix)
    except Exception as exc:
        # Never emit probe strings, provider diagnostics or partial mappings.
        if attempted:
            log.warning("probe embedding batch unavailable (%s); lexical fallback only", type(exc).__name__)
            return _UnavailableProbeBatch()
        return provider
