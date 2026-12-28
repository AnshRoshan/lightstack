"""Stable author-link expansion and actual opted-in ingestion/retrieval."""

from __future__ import annotations

from unittest.mock import Mock

from test_certified_markdown import READY, records

from lightstack.retrieval.stable_crossrefs import AUTHOR_LINK_PROFILE, expand_stable_author_links


def test_only_ranked_and_authored_target_ids_are_fetched():
    a, row_a, item_a = records("/docs/a.md", "[go](b.md#x)")
    b, row_b, item_b = records("/docs/b.md", '<a id="x"></a> target')
    c, row_c, _ = records("/docs/c.md", "unrelated")
    rows = {row["id"]: row for row in (row_a, row_b, row_c)}
    read = Mock(side_effect=lambda ids: [rows[cid] for cid in ids])
    result = expand_stable_author_links(
        [item_a], read, lambda _: [a, b, c], lambda: READY, expected_revision=READY,
    )
    assert [entry.item.chunk_id for entry in result] == [item_b.chunk_id]
    read.assert_called_once_with([row_a["id"], row_b["id"]])
    read.reset_mock()
    assert expand_stable_author_links(
        [item_a], read, lambda _: [a, b, c], lambda: READY,
        expected_revision=READY, already_delivered=[item_b],
    ) == []
    read.assert_not_called()


def test_duplicate_preserving_lookup_and_changed_revision_decline():
    a, row_a, item_a = records("/docs/a.md", "[go](b.md#x)")
    b, row_b, _ = records("/docs/b.md", '<a id="x"></a> target')
    degraded = Mock()
    assert expand_stable_author_links(
        [item_a], lambda ids: [row_a, row_a], lambda _: [a, b], lambda: READY,
        expected_revision=READY, on_degraded=degraded,
    ) == []
    degraded.assert_called_once()
    degraded.reset_mock()
    changed = iter([READY, READY, "ready:" + "b" * 32])
    assert expand_stable_author_links(
        [item_a], lambda ids: [row_a, row_b], lambda _: [a, b], lambda: next(changed),
        expected_revision=READY, on_degraded=degraded,
    ) == []
    degraded.assert_called_once()


def test_actual_direct_author_link_opt_in_and_original_rank_required(app_config, tmp_path, monkeypatch):
    import json

    from conftest import FakeEmbeddings, FakeLLM

    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    docs = tmp_path / "docs"
    docs.mkdir()
    guide, rules = docs / "guide.md", docs / "rules.md"
    guide.write_text("Guide lookup entry [details](rules.md#refund)", encoding="utf-8")
    rules.write_text('<a id="refund"></a> Refund terms are thirty days.', encoding="utf-8")
    app_config.index.capture_source_receipts = True
    app_config.index.capture_cross_references = True
    app_config.agent.author_linked_context = True
    app_config.agent.evidence_grading = False
    app_config.rerank.provider = "none"  # this fixture tests native ranking, not unavailable local models
    app_config.llm.context_window_tokens = 4096
    app_config.llm.max_tokens = 128
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    service._llm = FakeLLM([
        {"content": "The guide points to the terms [S1], which say thirty days [S2]."},
        {"content": "Thirty days [S2]."},
        {"content": "Guide [S1] and terms [S2]."},
        {"content": "Guide [S1]."},
    ])
    stats = service.ingest([guide, rules], with_graph=False)
    assert stats.indexed == 2
    rows = load_jsonl(service.root / "manifest.jsonl")
    assert all("cross_reference" in row for row in rows)
    events = list(service.stream_query("Guide lookup entry", mode="lexical", top_k=1, use_cache=False))
    retrieval = next(event for event in events if event["type"] == "retrieval")
    assert retrieval["author_link_profile"] == AUTHOR_LINK_PROFILE
    assert retrieval["author_linked_count"] == 1 and retrieval["ranked_count"] == 1
    assert "Author-linked indexed context" in service._llm.calls[0][0]["content"]
    done = events[-1]
    assert any(citation["source"] == str(rules) and citation["locator"] is None for citation in done["citations"])
    events = list(service.stream_query("Guide lookup entry", mode="lexical", top_k=1, use_cache=False))
    assert events[-1]["abstained"] is True
    # Simulate observed external journal drift without a marker change while a
    # buffered model result is in progress. No stale linked evidence escapes.
    manifest = service.root / "manifest.jsonl"
    original = manifest.read_bytes()
    stream = service._llm.stream

    def unstable(*args, **kwargs):
        pending = load_jsonl(manifest)
        pending[0]["pending"] = True
        manifest.write_text("".join(json.dumps(row) + "\n" for row in pending))
        yield from stream(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(service._llm, "stream", unstable)
        events = list(service.stream_query("Guide lookup entry", mode="lexical", top_k=1, use_cache=False))
    assert events[-1]["error_code"] == "corpus_recovery_required"
    assert events[-1]["citations"] == [] and not events[-1]["answer"]
    manifest.write_bytes(original)
    service.cfg.index.capture_cross_references = False
    assert service.ingest([guide, rules], with_graph=False).indexed == 2
    assert all("cross_reference" not in row for row in load_jsonl(service.root / "manifest.jsonl"))
    events = list(service.stream_query("Guide lookup entry", mode="lexical", top_k=1, use_cache=False))
    retrieval = next(event for event in events if event["type"] == "retrieval")
    assert "author_link_profile" not in retrieval
