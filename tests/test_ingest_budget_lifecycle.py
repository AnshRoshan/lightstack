"""A reused service must enforce the current budget on new enrichment work."""

import pytest
from conftest import FakeLLM

from lightstack.service import LightStack


@pytest.mark.parametrize("initial_window", [None, 8192])
def test_reused_ingest_pipeline_observes_new_enrichment_budget(
    app_config, fake_embeddings, tmp_path, initial_window,
):
    app_config.runtime.offline = True
    app_config.llm.context_window_tokens = initial_window
    service = LightStack(app_config)
    service._embeddings = fake_embeddings
    provider = FakeLLM([])
    service._llm = provider

    def ingest(label):
        # Distinct file and text: neither unchanged-file skipping nor a cached
        # enrichment can explain why the provider was (or wasn't) reached.
        source = tmp_path / f"{label}.txt"
        source.write_text(f"Offline {label} evidence. " * 5, encoding="utf-8")
        result = service.ingest([source], enrich=True, with_graph=False)
        assert result.indexed == 1

    ingest("before")
    assert len(provider.calls) == 1
    service.cfg.llm.context_window_tokens = 256
    ingest("tightened")
    assert len(provider.calls) == 1  # enrichment fallback indexed the raw text
    service.cfg.llm.context_window_tokens = 8192
    ingest("relaxed")
    assert len(provider.calls) == 2
    assert "relaxed" in provider.calls[-1][0]["content"]
