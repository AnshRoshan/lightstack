"""Exact probe/evidence associations, without conflating hits and entailment."""

import copy
import hashlib
import json
from dataclasses import replace

import pytest

from lightstack.agent.requirement_ledger import (
    ProbeObservation,
    build_requirement_ledger,
    project_retrieval_payload,
    restrict_requirement_ledger,
    validate_requirement_plan,
)
from lightstack.agent.tools import ToolContext
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.retrieval.vector_rag import rrf
from lightstack.stores.lexical import LexicalStore
from lightstack.types import RetrievedItem


def _item(name, **kwargs):
    values = {
        "chunk_id": name, "doc_id": "guide", "source": "guide.pdf", "title": "Guide",
        "text": f"Evidence about {name}.", "origin": "lexical", "score": 0.5,
        "locator": {"kind": "page", "page": 2},
    }
    values.update(kwargs)
    return RetrievedItem(**values)


def _rows(ledger):
    return {row["query"]: row for row in ledger["requirements"]}


def test_exact_probe_mapping_per_requirement_and_global_coverage():
    a, b, c = (_item(name) for name in ("invoice", "approval", "shared"))
    ledger = build_requirement_ledger(
        ["invoice", "approval"],
        [
            ProbeObservation("invoice", [a, c, a]),
            ProbeObservation("approval", [b, c], degraded=True),
        ],
        [(c, "S1"), (a, "S2"), (b, "S3"), (a, "S2")],
    )
    rows = _rows(ledger)
    assert rows["invoice"]["requirement_id"] == "R1"
    assert rows["invoice"]["query_sha256"] == hashlib.sha256(b"invoice").hexdigest()
    assert rows["invoice"]["retained_refs"] == ["S1", "S2"]
    assert rows["invoice"]["raw_hit_count"] == 3
    assert rows["invoice"]["identified_unique_hits"] == 2
    assert rows["approval"]["retained_refs"] == ["S1", "S3"]
    assert rows["approval"]["degraded"]
    assert ledger["meaning"] == "retrieval_hits_only_not_entailment"
    assert ledger["coverage"] == {
        "total_requirements": 2, "requirements_with_retained_hits": 2,
        "requirements_without_retained_hits": 0, "degraded_requirements": 1,
        "all_have_retained_hits": True,
    }
    assert "entailment" not in rows["invoice"]


def test_missing_no_hits_failed_and_withheld_are_not_observed():
    a = _item("not-selected")
    ledger = build_requirement_ledger(
        ["missing", "empty", "failed", "withheld"],
        [
            ProbeObservation("empty", []),
            ProbeObservation("failed", None),
            ProbeObservation("withheld", [a]),
        ],
        [],
    )
    rows = _rows(ledger)
    assert rows["missing"]["status"] == "unattempted" and rows["missing"]["degraded"]
    assert rows["empty"]["status"] == "no_hits" and not rows["empty"]["degraded"]
    assert rows["failed"]["status"] == "failed" and rows["failed"]["degraded"]
    assert rows["withheld"]["status"] == "withheld" and rows["withheld"]["identified_unique_hits"] == 1
    assert ledger["coverage"]["requirements_without_retained_hits"] == 4


def test_fusion_score_origin_change_not_identity_change_but_conflict_withheld():
    a = _item("shared")
    repeated = replace(a, origin="vector", score=0.9)
    fused = rrf([[a], [repeated]])[0]
    ledger = build_requirement_ledger(
        ["one", "two"], [ProbeObservation("one", [a]), ProbeObservation("two", [repeated])],
        [(fused, "S1")],
    )
    assert all(row["retained_refs"] == ["S1"] for row in ledger["requirements"])

    conflicting = replace(a, locator={"kind": "page", "page": 7})
    fused_conflict = rrf([[a], [conflicting]])[0]
    assert fused_conflict.locator is None
    ledger = build_requirement_ledger(
        ["one", "two"], [ProbeObservation("one", [a]), ProbeObservation("two", [conflicting])],
        [(fused_conflict, "S1")],
    )
    assert ledger["coverage"]["requirements_without_retained_hits"] == 2


@pytest.mark.parametrize("change", [
    {"source": "different.pdf"}, {"doc_id": "other"},
    {"title": "changed"}, {"text": "changed body"},
    {"locator": {"kind": "page", "page": 3}},
])
def test_distinct_source_body_or_location_never_reassigned_to_another_probe(change):
    original = _item("literal")
    changed = replace(original, **change)
    ledger = build_requirement_ledger(
        ["probe-one", "probe-two"],
        [ProbeObservation("probe-one", [original]), ProbeObservation("probe-two", [changed])],
        [(original, "S1")],
    )
    assert [row["retained_refs"] for row in ledger["requirements"]] == [["S1"], []]


def test_same_reference_label_for_different_evidence_is_withheld():
    a, b = _item("a"), _item("b")
    ledger = build_requirement_ledger(
        ["one", "two"],
        [ProbeObservation("one", [a]), ProbeObservation("two", [b])],
        [(a, "S1"), (b, "S1"), (a, "S2")],
    )
    assert [row["retained_refs"] for row in ledger["requirements"]] == [["S2"], []]


def test_bounds_and_unidentified_hits_explicitly_counted():
    known = _item("known")
    unidentified = _item("unknown", source="")
    too_long = _item("huge", text="X" * 20_000)
    hits = [known, unidentified, too_long] + [known] * 100
    ledger = build_requirement_ledger(
        ["requirement"], [ProbeObservation("requirement", hits)], [(known, "S1")],
    )
    row = ledger["requirements"][0]
    assert row["raw_hit_count"] == 103 and row["scanned_hit_count"] == 100
    assert row["unscanned_hit_count"] == 3 and row["unidentified_hit_count"] == 2
    assert row["identified_unique_hits"] == 1 and row["retained_refs"] == ["S1"]


@pytest.mark.parametrize("queries", [
    [], ["a", "a"], ["", "b"], ["a", "b"*513],
    ["a", "b", "c", "d", "e"], ["a\x00"], ["\ud800"], ["x"*2049], "abc",
])
def test_invalid_or_duplicate_requirements_refused(queries):
    with pytest.raises(ValueError):
        build_requirement_ledger(queries, [], [])


def test_exact_unicode_query_identity_not_normalized():
    one, two = "café", "cafe\u0301"
    ledger = build_requirement_ledger([one, two], [], [])
    rows = ledger["requirements"]
    assert rows[0]["query"] == one and rows[1]["query"] == two
    assert rows[0]["query_sha256"] != rows[1]["query_sha256"]


def test_unplanned_or_duplicate_observation_refused():
    with pytest.raises(ValueError):
        build_requirement_ledger(["one"], [ProbeObservation("another", [])], [])
    with pytest.raises(ValueError):
        build_requirement_ledger(["one"], [ProbeObservation("one", []), ProbeObservation("one", [])], [])
    with pytest.raises(ValueError):
        build_requirement_ledger(["one"], [ProbeObservation("one", "not a hit list")], [])
    with pytest.raises(ValueError):
        build_requirement_ledger(["one"], [], [(_item("a"), "not-ref")])


def test_projected_coverage_recomputed_after_grader_withholds_refs():
    a, b = _item("a"), _item("b")
    ledger = build_requirement_ledger(
        ["one", "two"],
        [ProbeObservation("one", [a]), ProbeObservation("two", [b], degraded=True)],
        [(a, "S1"), (b, "S2")],
    )
    before = copy.deepcopy(ledger)
    projected = restrict_requirement_ledger(ledger, {"S2"})
    assert ledger == before
    assert [row["status"] for row in projected["requirements"]] == ["withheld", "observed"]
    assert projected["coverage"]["requirements_with_retained_hits"] == 1
    assert projected["coverage"]["degraded_requirements"] == 1
    assert restrict_requirement_ledger(projected, {"S1", "S2"}) == projected


@pytest.mark.parametrize("tamper", ["query", "status", "ref", "counts", "coverage", "extra"])
def test_projection_rejects_invalid_ledger(tamper):
    a = _item("a")
    ledger = build_requirement_ledger(["one"], [ProbeObservation("one", [a])], [(a, "S1")])
    row = ledger["requirements"][0]
    if tamper == "query":
        row["query"] = "changed"
    elif tamper == "status":
        row["status"] = "entailed"
    elif tamper == "ref":
        row["retained_refs"] = ["S1", "S1"]
    elif tamper == "counts":
        row["identified_unique_hits"] = 0
    elif tamper == "coverage":
        ledger["coverage"]["requirements_with_retained_hits"] = 10
    else:
        row["entails"] = True
    with pytest.raises(ValueError):
        restrict_requirement_ledger(ledger, {"S1"})


def test_actual_persisted_lexical_hits_and_registered_citation_associations(tmp_path):
    store = LexicalStore(tmp_path)
    a, b = _item("invoice"), _item("approval", locator={"kind": "page", "page": 7})
    store.add([
        {
            "id": hit.chunk_id, "doc_id": hit.doc_id, "source": hit.source,
            "title": hit.title, "body": hit.text, "kind": "chunk",
            "meta": json.dumps({"locator": hit.locator}),
        }
        for hit in (a, b)
    ])
    invoice = search_chunks(LexicalStore(tmp_path), "invoice", top_k=5)
    approval = search_chunks(LexicalStore(tmp_path), "approval", top_k=5)
    assert [item.chunk_id for item in invoice] == ["invoice"]
    assert [item.chunk_id for item in approval] == ["approval"]
    selected = rrf([invoice, approval])
    ctx = ToolContext()
    delivered = [(item, ctx.register(item)) for item in selected]
    ledger = build_requirement_ledger(
        ["invoice", "approval"], [ProbeObservation("invoice", invoice), ProbeObservation("approval", approval)],
        delivered,
    )
    by_ref = {citation.ref_id: citation for citation in ctx.citations.values()}
    for query, page in (("invoice", 2), ("approval", 7)):
        row = _rows(ledger)[query]
        assert len(row["retained_refs"]) == 1
        assert by_ref[row["retained_refs"][0]].locator == {"kind": "page", "page": page}



def test_plan_and_payload_projection_preserve_exact_queries_and_only_visible_refs():
    assert validate_requirement_plan([" exact ", "Exact"]) == [" exact ", "Exact"]
    a, b = _item("a"), _item("b")
    ledger = build_requirement_ledger(
        ["one", "two"], [ProbeObservation("one", [a]), ProbeObservation("two", [b])],
        [(a, "S1"), (b, "S2")],
    )
    payload = {
        "sub_queries": ["one", "two"],
        "results": [{"ref": "S1", "text": a.text}, {"ref": "S2", "text": b.text}],
        "requirement_ledger": ledger,
    }
    selected = [payload["results"][1]]
    projected = project_retrieval_payload(payload, selected)
    assert projected["results"] == selected
    assert projected["requirement_ledger"]["requirements"][0]["status"] == "withheld"
    assert projected["requirement_ledger"]["requirements"][1]["retained_refs"] == ["S2"]
    assert project_retrieval_payload(payload["results"], selected) == selected


def test_opt_in_exact_citation_registry_prevents_cross_observation_body_aliasing():
    first = _item("same-id", text="First exact source body.")
    second = replace(first, text="Conflicting source body.")
    legacy = ToolContext()
    assert legacy.register(first) == legacy.register(second)

    scoped = ToolContext(requirement_ledger=True)
    assert scoped.register(first) == "S1"
    assert scoped.register(second) == "S2"
    assert scoped.register(replace(first, origin="hybrid", score=9)) == "S1"
    scoped.reset_evidence()
    assert scoped.register(second) == "S1"


def test_formatter_only_associates_emitted_refs_and_reserves_whole_ledger():
    from lightstack.agent.planner import format_decomposed

    probes = [name * 512 for name in "abcd"]
    items = [
        _item(f"row-{i}", source="s"*510, title="t"*195, text=("x"*705) + str(i))
        for i in range(49)
    ]
    items.insert(1, replace(items[0]))
    observations = [ProbeObservation(query, items) for query in probes]
    ctx = ToolContext(requirement_ledger=True)
    encoded = format_decomposed(probes, items, ctx.register, requirements=(probes, observations))
    payload = json.loads(encoded)
    refs = [row["ref"] for row in payload["results"]]
    assert len(encoded) <= 12_000
    assert 0 < len(refs) < len(items) and len(refs) == len(set(refs)) == len(ctx.citations)
    assert all(row["retained_refs"] == refs for row in payload["requirement_ledger"]["requirements"])
    assert payload["requirement_ledger"]["requirements"][0]["identified_unique_hits"] == 49


def _decomposition_turns(*probes, final="The retrieved evidence is available [S1]."):
    from test_prompt_budget import Script

    from lightstack.types import LLMResult, ToolCall

    return Script(
        LLMResult(tool_calls=[ToolCall("decompose-call", "decomposed_search", {"question": "compare"})]),
        LLMResult(json.dumps({"sub_queries": probes})),
        LLMResult(final),
    )


def test_real_batched_decomposition_agent_preserves_ledger_and_redacted_coverage(tmp_path):
    from test_probe_batch import CountingProvider, _local_stores

    from lightstack.agent.runner import AgentRunner

    vector, lexical = _local_stores(tmp_path)
    provider = CountingProvider()
    llm = _decomposition_turns("invoice", "approval")
    ctx = ToolContext(
        llm=llm, embeddings=provider, vector_store=vector, lexical_store=lexical,
        max_steps=2, requirement_ledger=True, batch_probe_embeddings=True,
    )
    events = list(AgentRunner(llm, ctx).run("compare", mode="agentic", stream=False))
    assert provider.calls == [["invoice", "approval"]]
    tool_payload = json.loads(llm.calls[-1][0][-1]["content"])
    ledger = tool_payload["requirement_ledger"]
    assert [row["query"] for row in ledger["requirements"]] == ["invoice", "approval"]
    assert ledger["coverage"]["requirements_with_retained_hits"] == 2
    receipt = next(event for event in events if event["type"] == "tool_end")
    assert receipt["requirement_coverage"] == ledger["coverage"]
    assert "query" not in json.dumps(receipt) and "retained_refs" not in json.dumps(receipt)
    assert "invoice" not in json.dumps(receipt) and "approval" not in json.dumps(receipt)
    assert events[-1]["steps"][0]["requirement_coverage"] == ledger["coverage"]
    assert events[-1]["error"] is None


def test_grader_row_removal_projects_requirement_ledger_before_next_model_call(monkeypatch):
    from types import SimpleNamespace

    from lightstack.agent.runner import AgentRunner

    first, second = _item("invoice"), _item("approval", locator={"kind": "page", "page": 7})
    monkeypatch.setattr(
        "lightstack.agent.planner.hybrid_search",
        lambda _e, _v, _l, q, **kwargs: [first] if q == "invoice" else [second],
    )
    llm = _decomposition_turns("invoice", "approval", final="Only the retained evidence [S2].")
    ctx = ToolContext(
        llm=llm, requirement_ledger=True, max_steps=2,
        grader=SimpleNamespace(
            grade=lambda *_: {"action": "correct"}, refine=lambda _, hits: [hits[1]],
        ),
    )
    events = list(AgentRunner(llm, ctx).run("compare", mode="agentic", stream=False))
    payload = json.loads(llm.calls[-1][0][-1]["content"])
    rows = _rows(payload["requirement_ledger"])
    assert rows["invoice"]["status"] == "withheld" and rows["invoice"]["retained_refs"] == []
    assert rows["approval"]["retained_refs"] == ["S2"]
    assert [row["ref"] for row in payload["results"]] == ["S2"]
    assert [citation["ref_id"] for citation in events[-1]["citations"]] == ["S2"]
    assert events[-1]["steps"][0]["requirement_coverage"]["requirements_without_retained_hits"] == 1


def test_prompt_budget_whole_row_trim_projects_ledger_and_citations(monkeypatch):
    from test_prompt_budget import Script

    from lightstack.agent.runner import AgentRunner
    from lightstack.prompt_budget import PromptBudget
    from lightstack.types import LLMResult, ToolCall

    llm = Script(
        LLMResult(tool_calls=[ToolCall("tool-call", "decomposed_search", {"question": "compare"})]),
        LLMResult("The affordable retained evidence [S2]."),
    )
    ctx = ToolContext(requirement_ledger=True, max_steps=2, prompt_budget=PromptBudget(8192, 1024))

    def execute(*args):
        first = _item("a", text="x"*6000)
        second = _item("b", text="small evidence")
        delivered = [(first, ctx.register(first)), (second, ctx.register(second))]
        ledger = build_requirement_ledger(
            ["one", "two"], [ProbeObservation("one", [first]), ProbeObservation("two", [second])],
            delivered,
        )
        return json.dumps({
            "sub_queries": ["one", "two"],
            "results": [{"ref": ref, "text": item.text} for item, ref in delivered],
            "requirement_ledger": ledger,
        })

    monkeypatch.setattr("lightstack.agent.runner.make_executor", lambda *a, **kw: execute)
    events = list(AgentRunner(llm, ctx).run("compare", mode="agentic", stream=False))
    assert events[-1]["error"] is None and events[-1]["retrieval_degraded"]
    payload = json.loads(llm.calls[-1][0][-1]["content"])
    ledger = payload["requirement_ledger"]
    assert [row["ref"] for row in payload["results"]] == ["S2"]
    assert [row["retained_refs"] for row in ledger["requirements"]] == [[], ["S2"]]
    assert ledger["coverage"]["requirements_without_retained_hits"] == 1
    assert [citation["ref_id"] for citation in events[-1]["citations"]] == ["S2"]
    assert events[-1]["steps"][0]["requirement_coverage"] == ledger["coverage"]


@pytest.mark.parametrize("other_evidence", [False, True])
def test_budget_withholds_all_requirement_rows_but_retains_coverage(monkeypatch, other_evidence):
    from test_prompt_budget import Script

    from lightstack.agent.runner import AgentRunner
    from lightstack.prompt_budget import PromptBudget
    from lightstack.providers.budgeted_llm import BudgetedLLMProvider
    from lightstack.types import LLMResult, ToolCall

    calls = [ToolCall("decompose", "decomposed_search", {"question": "gold"})]
    if other_evidence:
        calls.insert(0, ToolCall("other", "search_chunks", {"query": "unrelated"}))
    responses = [LLMResult(tool_calls=calls)]
    if other_evidence:
        responses.append(LLMResult("Only unrelated evidence [S1]."))
    delegate = Script(*responses)
    llm = BudgetedLLMProvider(delegate, 8192)
    ctx = ToolContext(requirement_ledger=True, max_steps=2, prompt_budget=PromptBudget(8192, 1024))

    def execute(name, args):
        if name == "search_chunks":
            item = _item("other", text="Unrelated evidence")
            return json.dumps([{"ref": ctx.register(item), "text": item.text}])
        item = _item("gold", text="x" * 7500)
        ref = ctx.register(item)
        ledger = build_requirement_ledger(["gold"], [ProbeObservation("gold", [item])], [(item, ref)])
        return json.dumps({
            "results": [{"ref": ref, "text": item.text}],
            "requirement_ledger": ledger,
        })

    monkeypatch.setattr("lightstack.agent.runner.make_executor", lambda *a, **kw: execute)
    events = list(AgentRunner(llm, ctx).run("compare", mode="agentic", stream=False))
    receipt = next(event for event in events if event["type"] == "tool_end" and event["name"] == "decomposed_search")
    coverage = receipt["requirement_coverage"]
    assert receipt["status"] == "failed"
    assert coverage["total_requirements"] == 1
    assert coverage["requirements_with_retained_hits"] == 0
    assert coverage["requirements_without_retained_hits"] == 1
    assert not coverage["all_have_retained_hits"]
    assert events[-1]["retrieval_degraded"]
    assert events[-1]["steps"][-1]["requirement_coverage"] == coverage
    if not other_evidence:
        assert events[-1]["error_code"] == "insufficient_prompt_budget"
        assert not events[-1]["citations"] and len(delegate.calls) == 1
    else:
        assert len(delegate.calls) == 2
        payload = json.loads(delegate.calls[-1][0][-1]["content"])
        assert payload["results"] == []
        assert payload["requirement_ledger"]["coverage"] == coverage
        row = payload["requirement_ledger"]["requirements"][0]
        assert row["status"] == "withheld" and row["retained_refs"] == []
        assert row["identified_unique_hits"] == 1
        assert [c["ref_id"] for c in events[-1]["citations"]] == ["S1"]


def test_all_failed_probes_preserve_failed_requirements_without_grading(monkeypatch):
    from types import SimpleNamespace

    from lightstack.agent.runner import AgentRunner

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic failed probe")

    monkeypatch.setattr("lightstack.agent.planner.hybrid_search", fail)
    llm = _decomposition_turns("first", "second", final="No evidence.")
    ctx = ToolContext(
        llm=llm, max_steps=2, requirement_ledger=True,
        grader=SimpleNamespace(grade=lambda *_: pytest.fail("failed retrieval must not invoke grader")),
    )
    events = list(AgentRunner(llm, ctx).run("compare", mode="agentic", stream=False))
    ledger = json.loads(llm.calls[-1][0][-1]["content"])["requirement_ledger"]
    assert [row["status"] for row in ledger["requirements"]] == ["failed", "failed"]
    assert ledger["coverage"]["degraded_requirements"] == 2
    assert events[-1]["retrieval_degraded"] and not events[-1]["citations"]
    assert next(event for event in events if event["type"] == "tool_end")["status"] == "failed"


def test_reranker_cannot_invent_probe_association_after_snapshot(monkeypatch):
    from lightstack.agent.planner import decomposed_search, format_decomposed

    first, second = _item("a"), _item("b")
    monkeypatch.setattr(
        "lightstack.agent.planner.hybrid_search",
        lambda _e, _v, _l, q, **kwargs: [first] if q == "first" else [second],
    )

    class MutatingReranker:
        def rerank(self, query, items, **kwargs):
            items[0].text = "Not what the probe retrieved."
            return items

    from conftest import FakeLLM

    llm = FakeLLM([{"content": json.dumps({"sub_queries": ["first", "second"]})}])
    captured = []
    used, hits = decomposed_search(
        llm, None, None, None, "compare", reranker=MutatingReranker(),
        on_probe_observations=lambda plan, observations: captured.append((plan, observations)),
    )
    output = json.loads(format_decomposed(used, hits, ToolContext(requirement_ledger=True).register,
                                          requirements=captured[0]))
    assert output["requirement_ledger"]["requirements"][0]["status"] == "withheld"


def test_requirement_setting_defaults_off_and_scopes_answer_cache(app_config):
    from conftest import FakeEmbeddings, FakeLLM

    from lightstack.cache import mark_corpus_revision
    from lightstack.service import LightStack

    app_config.agent.evidence_grading = False
    app_config.rerank.provider = "none"
    app_config.cache.evidence_enabled = True
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    svc._llm = FakeLLM([])
    assert not svc._tool_context(3).requirement_ledger
    mark_corpus_revision(svc.root, ready=True)
    answer_key = svc._cache_mode("agentic", 3)
    evidence_key = svc._evidence_key("direct", "lexical", 3)
    svc.cfg.agent.requirement_ledger = True
    assert svc._tool_context(3).requirement_ledger
    assert svc._cache_mode("agentic", 3) != answer_key
    assert svc._evidence_key("direct", "lexical", 3) == evidence_key


def test_actual_failed_batch_ledger_marks_both_lexical_requirements_degraded(tmp_path, monkeypatch):
    import numpy as np
    from test_probe_batch import CountingProvider, _local_stores

    from lightstack.agent.runner import AgentRunner

    vector, lexical = _local_stores(tmp_path)
    provider = CountingProvider()

    def invalid_batch(texts):
        provider.calls.append(list(texts))
        return np.array([[1, 0, 0], [0, np.nan, 0]], dtype=np.float32)

    monkeypatch.setattr(provider, "embed", invalid_batch)
    llm = _decomposition_turns("invoice", "approval")
    ctx = ToolContext(
        embeddings=provider, vector_store=vector, lexical_store=lexical, llm=llm,
        max_steps=2, requirement_ledger=True, batch_probe_embeddings=True,
    )
    done = list(AgentRunner(llm, ctx).run("compare", mode="agentic", stream=False))[-1]
    ledger = json.loads(llm.calls[-1][0][-1]["content"])["requirement_ledger"]
    assert provider.calls == [["invoice", "approval"]]
    assert all(row["status"] == "observed" and row["degraded"] for row in ledger["requirements"])
    assert ledger["coverage"]["degraded_requirements"] == 2 and done["retrieval_degraded"]


def test_invalid_model_requirement_is_never_executed_and_falls_back_to_original(monkeypatch):
    from conftest import FakeLLM

    from lightstack.agent.planner import decomposed_search

    seen = []
    captured = []

    def search(_e, _v, _l, query, **kwargs):
        seen.append(query)
        return [_item("actual")]

    monkeypatch.setattr("lightstack.agent.planner.hybrid_search", search)
    llm = FakeLLM([{"content": json.dumps({"sub_queries": ["bad\x00probe", "never execute"]})}])
    queries, _hits = decomposed_search(
        llm, None, None, None, "exact original question",
        on_probe_observations=lambda plan, observations: captured.append((plan, observations)),
    )
    assert seen == queries == captured[0][0] == ["exact original question"]
    assert captured[0][1][0].query == "exact original question"


def test_malformed_ledger_projection_fails_closed_and_removes_new_refs():
    from lightstack.agent.runner import _observe
    from lightstack.types import ToolCall

    ctx = ToolContext(requirement_ledger=True)
    item = _item("literal")

    def execute(*args):
        ref = ctx.register(item)
        ledger = build_requirement_ledger(["one"], [ProbeObservation("one", [item])], [(item, ref)])
        ledger["requirements"][0]["retained_refs"] = ["S999"]
        return json.dumps({"results": [{"ref": ref, "text": item.text}], "requirement_ledger": ledger})

    # Replace the forged ref in a way that breaks the ledger's cardinality
    # consistency, so no partially valid-looking association can survive.
    def malformed(*args):
        payload = json.loads(execute(*args))
        payload["requirement_ledger"]["requirements"][0]["retained_refs"] = ["S999", "S998"]
        return json.dumps(payload)

    observation, status = _observe(ctx, malformed, ToolCall("t", "decomposed_search", {"question": "one"}))
    assert status == "failed" and ctx.retrieval_degraded and not ctx.citations
    assert json.loads(observation) == {"error": "invalid requirement evidence observation"}


def test_planner_snapshot_capped_but_raw_result_count_not_fabricated(monkeypatch):
    from conftest import FakeLLM

    from lightstack.agent.planner import decomposed_search
    from lightstack.errors import ToolError

    calls = []
    items = [_item(f"hit-{i}") for i in range(103)]

    def search(*args, **kwargs):
        return items

    monkeypatch.setattr("lightstack.agent.planner.hybrid_search", search)
    llm = FakeLLM([{"content": json.dumps({"sub_queries": ["one"]})}])
    used, selected = decomposed_search(
        llm, None, None, None, "one", top_k=10,
        on_probe_observations=lambda plan, observations: calls.append((plan, observations)),
    )
    plan, observations = calls[0]
    assert used == ["one"] and len(selected) == 10
    assert len(observations[0].hits) == 100 and observations[0].raw_hit_count == 103
    row = build_requirement_ledger(plan, observations, [])["requirements"][0]
    assert row["raw_hit_count"] == 103 and row["unscanned_hit_count"] == 3
    with pytest.raises(ToolError):
        decomposed_search(llm, None, None, None, "one", top_k=51,
                          on_probe_observations=lambda *_: None)
    assert len(llm.calls) == 1
