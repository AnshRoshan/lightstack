"""Explicit local embedding roles through native ingestion, retrieval and question stores."""
import hashlib
import json

import numpy as np
import pytest
from pydantic import ValidationError

from lightstack.cache import SemanticCache
from lightstack.config import AppConfig, EmbeddingConfig, EmbeddingRoles
from lightstack.embedding_reuse import EmbeddingReuseCache
from lightstack.errors import ConfigError, LightStackError, ProviderError
from lightstack.memory import RecallStore
from lightstack.pipeline import assert_embedding_profile, embedding_profile
from lightstack.providers.embeddings import (
    SentenceTransformerEmbeddings,
    embed_for,
    make_embedding_provider,
)
from lightstack.retrieval.probe_batch import prepare_probe_embeddings
from lightstack.retrieval.vector_rag import semantic_search
from lightstack.service import LightStack


def roles(**kwargs):
    return EmbeddingRoles(**{
        "artifact_revision": "a"*64, "query_prompt": "query: ",
        "document_prompt": "passage: ", **kwargs,
    })


class RecordingModel:
    """Reference fixture, not a model or a semantic quality claim."""
    def __init__(self):
        self.calls = []

    def record(self, name, texts, options):
        self.calls.append((name, list(texts), options.copy()))
        return np.asarray([[3 if "cedar" in text else 0, 0 if "cedar" in text else 5] for text in texts])

    def encode(self, texts, **options):
        return self.record("generic", texts, options)

    def encode_query(self, texts, **options):
        return self.record("query", texts, options)

    def encode_document(self, texts, **options):
        return self.record("document", texts, options)


def svc(tmp_path, profile, reuse=False):
    cfg = AppConfig(mode="local")
    cfg.index.root = str(tmp_path / "index")
    cfg.graph.enabled = False
    cfg.rerank.provider = "none"
    cfg.runtime.offline = True
    cfg.embedding.model = "/fictional/trusted/bundle"
    cfg.embedding.roles = profile
    cfg.embedding.reuse_enabled = reuse
    service = LightStack(cfg)
    provider = service.embeddings
    provider._model, provider.dim = RecordingModel(), 2
    return service


@pytest.mark.parametrize("reuse", [False, True])
def test_real_stores_ingestion_query_and_batch_roles(tmp_path, reuse):
    service = svc(tmp_path, roles(), reuse=reuse)
    provider = service.embeddings
    source = tmp_path / "local.md"
    source.write_text("cedar grew here.", encoding="utf-8")
    assert service.ingest([source], with_graph=False).indexed == 1
    calls = provider._model.calls
    assert len(calls) == 1
    kind, rows, opts = calls[0]
    assert kind == "document" and len(rows) == 1
    assert rows == ["[local]\ncedar grew here."]
    assert opts["prompt"] == "passage: " and "prompt_name" not in opts
    if reuse:
        service.ingest([source], force=True, with_graph=False)
        assert len(calls) == 1

    assert semantic_search(provider, service.vector, "cedar", top_k=1)[0].text == "cedar grew here."
    assert calls[-1][0:2] == ("query", ["cedar"]) and calls[-1][2]["prompt"] == "query: "
    probes = prepare_probe_embeddings(provider, ["other", "cedar", "other"], enabled=True)
    assert calls[-1][0:2] == ("query", ["other", "cedar"])
    assert calls[-1][2]["prompt"] == "query: "
    np.testing.assert_array_equal(probes.embed(["cedar", "other"]), [[1, 0], [0, 1]])
    assert len(calls) == 3
    with pytest.raises(ProviderError, match="explicit"):
        provider.embed(["untagged"])


def test_empty_explicit_prompts_and_source_prefix_are_preserved(tmp_path):
    provider = svc(tmp_path, roles(query_prompt="", document_prompt="")).embeddings
    for role in ("query", "document"):
        embed_for(provider, ["query: authored text"], role)
        name, exact, kwargs = provider._model.calls[-1]
        assert name == role and exact == ["query: authored text"] and kwargs["prompt"] == ""


def test_query_to_query_memory_and_cache_survive_reopen_but_never_cross_profiles(tmp_path):
    def stores(profile):
        provider = svc(tmp_path, profile).embeddings
        return provider, SemanticCache(tmp_path, provider), RecallStore(tmp_path, provider)
    provider, cache, recall = stores(roles())
    cache.store("cedar", "same-scope", "answer", [], [])
    recall.add("session", "cedar", "answer")
    assert [call[:2] for call in provider._model.calls] == [("query", ["cedar"])] * 2
    assert all(c[2]["prompt"] == "query: " for c in provider._model.calls)
    provider, cache, recall = stores(roles())
    assert cache.lookup("cedar", "same-scope")["answer"] == "answer"
    assert recall.search("cedar", session="session")[0]["answer"] == "answer"
    assert [call[:2] for call in provider._model.calls] == [("query", ["cedar"])] * 2
    for other in (None, roles(query_prompt="ask: "), roles(artifact_revision="b"*64)):
        provider, cache, recall = stores(other)
        assert cache.lookup("cedar", "same-scope") is None
        assert recall.search("cedar", session="session") == []
        assert not provider._model.calls


@pytest.mark.parametrize("other", [
    None, roles(query_prompt="ask: "), roles(document_prompt="doc: "), roles(artifact_revision="b"*64),
])
def test_known_profile_mismatch_refuses_before_provider_or_native_changes(tmp_path, other):
    first = svc(tmp_path, roles())
    source = tmp_path / "paper.md"
    source.write_text("cedar grant", encoding="utf-8")
    assert first.ingest([source]).indexed == 1
    marker = (first.root / "cache-revision").read_bytes()
    second = svc(tmp_path, other)
    events = list(second.stream_query("cedar grant?", mode="vector", use_cache=False))
    assert any(e.get("type") == "error" and "profile" in e["message"] for e in events)
    with pytest.raises(LightStackError, match="profile"):
        second.ingest([source], force=True)
    assert not second.embeddings._model.calls
    assert (first.root / "cache-revision").read_bytes() == marker
    assert first.vector.count() == 1


def test_unknown_legacy_vector_profile_blocked_only_for_opt_in(tmp_path):
    service = svc(tmp_path, roles())
    manifest = service.root / "manifest.jsonl"
    manifest.write_text(json.dumps({"chunks": 1}) + "\n")
    with pytest.raises(LightStackError, match="profile"):
        assert_embedding_profile(service.root, service.cfg, service.embeddings)
    legacy = svc(tmp_path, None)
    assert_embedding_profile(legacy.root, legacy.cfg, legacy.embeddings)


def test_legacy_default_serialization_profile_and_input_unchanged(tmp_path):
    service = svc(tmp_path, None)
    provider = service.embeddings
    assert type(provider) is SentenceTransformerEmbeddings
    assert "roles" not in service.cfg.embedding.model_dump()
    assert "roles" not in json.loads(service.cfg.model_dump_json())["embedding"]
    expected = {"version": 1, "provider": "sentence-transformers", "model": provider.model_name, "endpoint": None}
    assert embedding_profile(service.cfg, provider) == hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    for kind in ("query", "document"):
        embed_for(provider, [" unmodified "], kind)
        event = provider._model.calls[-1]
        assert event[0:2] == ("generic", [" unmodified "]) and "prompt" not in event[2]


def test_mismatched_live_configuration_and_unsupported_adapters_refused(tmp_path):
    s = svc(tmp_path, roles())
    s.cfg.embedding.roles = roles(document_prompt="changed")
    with pytest.raises(LightStackError, match="active provider"):
        embedding_profile(s.cfg, s.embeddings)
    for provider, offline in [("sentence-transformers", False), ("openai-compatible", True)]:
        c = EmbeddingConfig(provider=provider, roles=roles())
        with pytest.raises(ProviderError, match="offline local"):
            make_embedding_provider(c, offline=offline)
        cfg = AppConfig(mode="local", embedding=c)
        cfg.runtime.offline = offline
        with pytest.raises(ConfigError, match="offline local"):
            cfg.resolve_providers()


@pytest.mark.parametrize("bad", [
    {"artifact_revision": "main"}, {"query_prompt": 1}, {"document_prompt": "x"*513}, {"extra_prompt": "x"},
])
def test_invalid_profile_rejected(bad):
    with pytest.raises(ValidationError):
        roles(**bad)

def test_reuse_wrong_supplied_profile_cannot_consume_stored_vectors(tmp_path):
    first = svc(tmp_path, roles())
    second = svc(tmp_path, roles(query_prompt="changed"))
    profile = embedding_profile(first.cfg, first.embeddings)
    cache = EmbeddingReuseCache(tmp_path)
    cache.embed(first.embeddings, ["cedar"], profile=profile, expected_dim=2)
    with pytest.raises(ProviderError, match="does not match"):
        cache.embed(second.embeddings, ["cedar"], profile=profile, expected_dim=2)
    assert not second.embeddings._model.calls

@pytest.mark.parametrize("role", ["query", "document"])
@pytest.mark.parametrize("missing", ["encode_query", "encode_document"])
def test_role_encoder_missing_or_noncallable_refused_without_generic_fallback(tmp_path, role, missing):
    provider = svc(tmp_path, roles()).embeddings

    class LegacyOrPartialModel(RecordingModel):
        pass

    setattr(LegacyOrPartialModel, missing, None)
    provider._model = LegacyOrPartialModel()
    with pytest.raises(ProviderError, match="introduced in v5"):
        embed_for(provider, ["cedar"], role)
    assert not provider._model.calls
