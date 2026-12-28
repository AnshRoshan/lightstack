"""Content-addressed ingestion embeddings, using a real local SQLite cache."""

import hashlib
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from lightstack.config import AppConfig
from lightstack.embedding_reuse import EmbeddingReuseCache
from lightstack.errors import ProviderError
from lightstack.pipeline import embedding_profile
from lightstack.providers.embeddings import EmbeddingProvider


class CountingProvider(EmbeddingProvider):
    name = "counting"

    def __init__(self, model="stable", dim=4, *, disclose=True, endpoint=None):
        self.model_name = model
        self.base_url = endpoint
        self.actual_dim = dim
        self.dim = dim if disclose else 0
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        self.dim = self.actual_dim
        return np.array([
            np.frombuffer(hashlib.sha256(text.encode("utf-8")).digest(), dtype=np.uint8)
            [:self.dim].astype(np.float32) / 255
            for text in texts
        ], dtype=np.float32)


def _profile(provider):
    return embedding_profile(AppConfig(), provider)


def _cache(path):
    return EmbeddingReuseCache(path, max_entries=20, max_bytes=4096)


def _count(path: Path):
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT count(*), coalesce(sum(length(vector)),0) FROM entries").fetchone()


def test_exact_byte_ordered_hits_across_cache_instances(tmp_path):
    provider = CountingProvider()
    profile = _profile(provider)
    first = _cache(tmp_path).embed(provider, ["a", "b", "a"], profile=profile)
    assert provider.calls == [["a", "b"]]
    reopened = _cache(tmp_path)
    duplicate_hits = reopened.embed(provider, ["b", "a", "b"], profile=profile)
    assert np.array_equal(duplicate_hits, first[[1, 0, 1]])
    assert len(provider.calls) == 1
    changed = reopened.embed(provider, ["a", "A", "a ", "a\r\n", "a\n"], profile=profile)
    assert provider.calls[-1] == ["A", "a ", "a\r\n", "a\n"]
    assert np.array_equal(changed[0], first[0])
    assert _count(reopened.path) == (6, 6 * 16)


def test_profile_model_and_endpoint_isolation(tmp_path):
    cache = _cache(tmp_path)
    first = CountingProvider("model-1", endpoint="http://localhost:1234")
    second = CountingProvider("model-2", endpoint="http://localhost:1234")
    third = CountingProvider("model-1", endpoint="http://localhost:5678")
    for provider in (first, second, third):
        cache.embed(provider, ["identical"], profile=_profile(provider))
        assert provider.calls == [["identical"]]
    assert _count(cache.path) == (3, 48)


def test_dimension_unknown_never_consumes_prior_hits_without_index_dimension(tmp_path):
    cache = _cache(tmp_path)
    first = CountingProvider()
    profile = _profile(first)
    expected = cache.embed(first, ["known"], profile=profile)
    fresh_process = CountingProvider(disclose=False)
    actual = cache.embed(fresh_process, ["known"], profile=profile)
    assert fresh_process.calls == [["known"]]
    assert np.array_equal(actual, expected)
    cache.embed(fresh_process, ["known"], profile=profile)
    assert len(fresh_process.calls) == 1
    index_bound = CountingProvider(disclose=False)
    actual = cache.embed(index_bound, ["known"], profile=profile, expected_dim=4)
    assert index_bound.calls == []
    assert np.array_equal(actual, expected)


def test_dimension_isolation_even_for_same_declared_profile(tmp_path):
    cache = _cache(tmp_path)
    first, second = CountingProvider(dim=4), CountingProvider(dim=8)
    profile = _profile(first)
    cache.embed(first, ["x"], profile=profile)
    assert cache.embed(second, ["x"], profile=profile).shape == (1, 8)
    assert second.calls == [["x"]]
    with pytest.raises(ProviderError, match="expected dimension"):
        cache.embed(second, ["x"], profile=profile, expected_dim=4)
    assert _count(cache.path)[0] == 2


def test_eviction_and_byte_limit(tmp_path):
    provider = CountingProvider()
    profile = _profile(provider)
    cache = EmbeddingReuseCache(tmp_path, max_entries=3, max_bytes=32)
    cache.embed(provider, ["1", "2", "3"], profile=profile)
    assert _count(cache.path) == (2, 32)
    cache.embed(provider, ["2", "3"], profile=profile)
    assert provider.calls == [["1", "2", "3"]]
    cache.embed(provider, ["1"], profile=profile)
    assert provider.calls[-1] == ["1"]
    assert _count(cache.path) == (2, 32)


def test_no_raw_chunk_text_persisted(tmp_path):
    provider = CountingProvider()
    cache = _cache(tmp_path)
    text = "Private source receipt identifier ABC-943256789"
    cache.embed(provider, [text], profile=_profile(provider))
    database = cache.path.read_bytes()
    assert text.encode() not in database
    assert provider.model_name.encode() not in database
    if os.name == "posix":
        assert cache.path.stat().st_mode & 0o777 == 0o600


def test_tampered_cache_rows_recomputed(tmp_path):
    cache = _cache(tmp_path)
    provider = CountingProvider()
    profile = _profile(provider)
    first = cache.embed(provider, ["x"], profile=profile)
    with sqlite3.connect(cache.path) as conn:
        conn.execute("UPDATE entries SET vector=?", (np.zeros(4, dtype="<f4").tobytes(),))
    second = cache.embed(provider, ["x"], profile=profile)
    assert np.array_equal(first, second)
    assert provider.calls == [["x"], ["x"]]


def test_corrupt_database_or_symlink_is_best_effort(tmp_path):
    cache = _cache(tmp_path)
    provider = CountingProvider()
    cache.path.write_bytes(b"corrupt-database")
    cache.embed(provider, ["x"], profile=_profile(provider))
    assert provider.calls == [["x"]]
    cache.path.unlink()
    target = tmp_path / "untouched"
    target.write_bytes(b"do not change")
    cache.path.symlink_to(target)
    cache.embed(provider, ["x"], profile=_profile(provider))
    assert provider.calls == [["x"], ["x"]]
    assert target.read_bytes() == b"do not change"


@pytest.mark.parametrize("matrix", [
    np.zeros((0, 4)), np.zeros((2, 4)), np.zeros((1, 3)),
    np.array([[float("nan")] * 4]), np.array([[float("inf")] * 4]),
    np.array([1, 2, 3, 4]), np.zeros((1, 0)),
])
def test_invalid_provider_matrix_cannot_poison_cache(tmp_path, matrix, monkeypatch):
    provider = CountingProvider()
    cache = _cache(tmp_path)
    monkeypatch.setattr(provider, "embed", lambda texts: matrix)
    with pytest.raises(ProviderError):
        cache.embed(provider, ["x"], profile=_profile(provider))
    assert _count(cache.path)[0] == 0


def test_invalid_profile_and_empty_batch(tmp_path):
    cache = _cache(tmp_path)
    provider = CountingProvider()
    for profile in ("", "raw-provider-setting", "A"*64):
        with pytest.raises(ValueError, match="SHA-256"):
            cache.embed(provider, ["x"], profile=profile)
    assert cache.embed(provider, [], profile=_profile(provider)).shape == (0, 4)
    assert provider.calls == [] and not cache.path.exists()


def test_cache_over_budget_bypass_does_not_change_provider_result(tmp_path, monkeypatch):
    import lightstack.embedding_reuse as module
    provider = CountingProvider()
    cache = _cache(tmp_path)
    profile = _profile(provider)
    monkeypatch.setattr(module, "MAX_BATCH_KEYS", 1)
    results = cache.embed(provider, ["x", "x"], profile=profile)
    assert results.shape == (2, 4) and provider.calls == [["x", "x"]]
    assert not cache.path.exists()
    monkeypatch.setattr(module, "MAX_TEXT_BYTES", 1)
    cache.embed(provider, ["two"], profile=profile)
    assert provider.calls[-1] == ["two"] and not cache.path.exists()


def test_cache_readonly_hits_are_detached(tmp_path):
    provider = CountingProvider()
    cache = _cache(tmp_path)
    profile = _profile(provider)
    first = cache.embed(provider, ["x"], profile=profile)
    first[:] = -1
    actual = cache.embed(provider, ["x"], profile=profile)
    assert np.all(actual >= 0) and provider.calls == [["x"]]


def test_lowered_cache_limits_do_not_consume_oversized_old_cache(tmp_path):
    provider = CountingProvider()
    profile = _profile(provider)
    previous = _cache(tmp_path)
    previous.embed(provider, ["a", "b", "c"], profile=profile)
    limited = EmbeddingReuseCache(tmp_path, max_entries=1, max_bytes=16)
    limited.embed(provider, ["c"], profile=profile)
    assert provider.calls[-1] == ["c"]
    assert _count(limited.path) == (1, 16)
    limited.embed(provider, ["c"], profile=profile)
    assert len(provider.calls) == 2


def test_locked_cache_falls_back_to_provider(tmp_path):
    provider = CountingProvider()
    cache = _cache(tmp_path)
    profile = _profile(provider)
    first = cache.embed(provider, ["x"], profile=profile)
    lock = sqlite3.connect(cache.path)
    try:
        lock.execute("BEGIN EXCLUSIVE")
        actual = cache.embed(provider, ["x"], profile=profile)
    finally:
        lock.rollback()
        lock.close()
    assert np.array_equal(first, actual)
    assert provider.calls == [["x"], ["x"]]


def test_correctly_checksummed_nonfinite_row_is_not_reused(tmp_path):
    from lightstack.embedding_reuse import _checksum

    provider = CountingProvider()
    cache = _cache(tmp_path)
    profile = _profile(provider)
    first = cache.embed(provider, ["x"], profile=profile)
    with sqlite3.connect(cache.path) as conn:
        key = conn.execute("SELECT content_key FROM entries").fetchone()[0]
        blob = np.full(4, np.nan, dtype="<f4").tobytes()
        conn.execute("UPDATE entries SET vector=?, checksum=?", (blob, _checksum(key, 4, blob)))
    actual = cache.embed(provider, ["x"], profile=profile)
    assert provider.calls == [["x"], ["x"]]
    assert np.array_equal(first, actual)


def _same_named_files(tmp_path):
    paths = []
    for folder in ("first", "second"):
        path = tmp_path / folder / "receipt.md"
        path.parent.mkdir()
        path.write_text("The invoice must contain the approved amount and receipt number.", encoding="utf-8")
        paths.append(path)
    return paths


def test_default_ingestion_does_not_create_cache_or_skip_provider_calls(app_config, tmp_path):
    from lightstack.service import LightStack

    app_config.embedding.reuse_enabled = False
    provider = CountingProvider()
    svc = LightStack(app_config)
    svc._embeddings = provider
    first, second = _same_named_files(tmp_path)
    assert svc.ingest([first], with_graph=False).indexed == 1
    assert svc.ingest([second], with_graph=False).indexed == 1
    assert len(provider.calls) == 2 and provider.calls[0] == provider.calls[1]
    assert not EmbeddingReuseCache(svc.root).path.exists()


def test_opt_in_real_ingestion_reuses_across_distinct_sources_and_restarts(app_config, tmp_path):
    from lightstack.service import LightStack

    app_config.embedding.reuse_enabled = True
    first, second = _same_named_files(tmp_path)
    provider = CountingProvider()
    svc = LightStack(app_config)
    svc._embeddings = provider
    first_stats = svc.ingest([first], with_graph=False)
    assert first_stats.indexed == 1 and first_stats.chunks == 1 and provider.calls
    cache_path = EmbeddingReuseCache(svc.root).path
    assert cache_path.exists()

    # A fresh process would know the persisted vector dimension but not the
    # lazy provider dimension until its first provider call.
    restarted = LightStack(app_config)
    cold = CountingProvider(disclose=False)
    restarted._embeddings = cold
    second_stats = restarted.ingest([second], with_graph=False)
    assert second_stats.indexed == 1 and second_stats.chunks == 1
    assert cold.calls == []
    assert restarted.vector.count() == 2
    assert restarted.lexical.count() >= 4

    # Force rebuilds the current evidence index without paying for a stable,
    # identical embedding twice; changed exact chunk bytes cannot hit.
    forced = restarted.ingest([second], with_graph=False, force=True)
    assert forced.indexed == 1 and cold.calls == []
    second.write_text("Updated invoice policy requires an independent review.", encoding="utf-8")
    updated = restarted.ingest([second], with_graph=False)
    assert updated.indexed == 1 and len(cold.calls) == 1
    assert restarted.vector.count() == 2
    assert _count(cache_path) == (2, 32)


def test_cache_reset_removes_derivatives_even_if_setting_was_disabled(app_config, tmp_path):
    from lightstack.service import LightStack

    app_config.embedding.reuse_enabled = True
    svc = LightStack(app_config)
    svc._embeddings = CountingProvider()
    source, _ = _same_named_files(tmp_path)
    assert svc.ingest([source], with_graph=False).indexed == 1
    cache = EmbeddingReuseCache(svc.root)
    assert cache.path.exists()
    sidecars = [cache.path.with_name(cache.path.name + suffix) for suffix in ("-journal", "-wal", "-shm")]
    for path in sidecars:
        path.write_bytes(b"fictional leftover cache artifact")

    changed = app_config.model_copy(deep=True)
    changed.embedding.reuse_enabled = False
    restarted = LightStack(changed)
    restarted.reset()
    assert not cache.path.exists() and not any(path.exists() for path in sidecars)
    assert restarted.vector.count() == 0 and restarted.lexical.count() == 0
