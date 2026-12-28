"""Context estimates, whole evidence selection and fail-closed agent turns."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from lightstack.agent.runner import AgentRunner
from lightstack.agent.tools import ToolContext
from lightstack.config import LLMConfig
from lightstack.prompt_budget import PromptBudget, PromptBudgetError
from lightstack.service import LightStack
from lightstack.types import LLMResult, RetrievedItem, ToolCall


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, tools=None, max_tokens=2048, **_):
        self.calls.append((deepcopy(messages), deepcopy(tools or []), max_tokens))
        return next(self.responses)


def _lookup(call_id):
    return LLMResult(tool_calls=[ToolCall(call_id, "search_chunks", {"query": "needle", "top_k": 8})])


def _executor(ctx, result_lengths):
    def execute(*_):
        lengths = next(result_lengths)
        rows = []
        for index, length in enumerate(lengths):
            item = RetrievedItem(chunk_id=f"doc-{ctx._counter}-{index}", source="fixture",
                                 title="Evidence", text="x" * length, locator={"kind": "page", "page": 2})
            rows.append({"ref": ctx.register(item), "text": item.text, "source": item.source})
        return json.dumps(rows)
    return execute


@pytest.mark.parametrize("window", [4096, 8192])
def test_context_estimate_counts_unicode_tools_and_reserves_completion(window):
    budget = PromptBudget(window, 512)
    messages = [{"role": "user", "content": "QUESTION " + "😀漢字" * 20}]
    payload = [{"function": {"name": "fake", "parameters": {"description": "A" * 400}}}]
    assert budget.estimate(messages) >= len(messages[0]["content"].encode("utf-8"))
    assert budget.estimate(messages, payload) > budget.estimate(messages)
    assert budget.fits(messages, payload)
    assert budget.metadata()["accounting"] == "conservative-utf8-envelope-estimate"
    assert not budget.fits([{"role": "user", "content": "😀" * window}], payload)


def test_config_is_opt_in_and_invalid_reserve_rejected():
    assert PromptBudget.from_config(LLMConfig()) is None
    cfg = LLMConfig(context_window_tokens=4096, max_tokens=512)
    assert PromptBudget.from_config(cfg) == PromptBudget(4096, 512)
    with pytest.raises(PromptBudgetError):
        PromptBudget(4096, 4096)


def test_whole_segment_selection_preserves_rank_and_never_truncates_unicode():
    budget = PromptBudget(4096, 512)
    segments = ["first", "漢" * 3000, "last"]
    def render(selected):
        return [{"role": "user", "content": "question\n" + "\n".join(selected)}]
    assert budget.select_segments(segments, render) == ["first", "last"]


def test_mandatory_prompt_overflow_returns_typed_error_before_model():
    llm = Script()
    ctx = ToolContext(max_steps=1, prompt_budget=PromptBudget(4096, 512))
    done = list(AgentRunner(llm, ctx).run("漢" * 4096, stream=False))[-1]
    assert done["error_code"] == "insufficient_prompt_budget"
    assert done["retrieval_degraded"] and not done["citations"] and not llm.calls


def test_agent_withholds_whole_oversized_rows_and_citation_refs(monkeypatch):
    llm = Script(_lookup("call-a"), LLMResult("The fact [S2]."))
    ctx = ToolContext(max_steps=2, prompt_budget=PromptBudget(8192, 1024))
    monkeypatch.setattr("lightstack.agent.runner.make_executor",
                        lambda *_args, **_kwargs: _executor(ctx, iter([[6000, 150]])))
    events = list(AgentRunner(llm, ctx).run("needle", mode="lexical", stream=False))
    done = events[-1]
    assert done["error"] is None and done["retrieval_degraded"]
    assert [c["ref_id"] for c in done["citations"]] == ["S2"]
    observation = json.loads(llm.calls[1][0][-1]["content"])
    assert [row["ref"] for row in observation] == ["S2"]
    assert len(observation[0]["text"]) == 150
    assert all(ctx.prompt_budget.fits(m, t) and reserve == 1024 for m, t, reserve in llm.calls)


def test_agent_without_any_fitting_evidence_stops_without_second_call(monkeypatch):
    llm = Script(_lookup("call-a"))
    ctx = ToolContext(max_steps=2, prompt_budget=PromptBudget(8192, 1024))
    monkeypatch.setattr("lightstack.agent.runner.make_executor",
                        lambda *_args, **_kwargs: _executor(ctx, iter([[7500]])))
    done = list(AgentRunner(llm, ctx).run("needle", mode="lexical", stream=False))[-1]
    assert done["error_code"] == "insufficient_prompt_budget"
    assert not done["citations"] and len(llm.calls) == 1


def test_overlarge_tool_transcript_stops_before_tool_execution(monkeypatch):
    request = ToolCall("oversize", "search_chunks", {"query": "漢" * 1800})
    llm = Script(LLMResult(tool_calls=[request]))
    ctx = ToolContext(max_steps=2, prompt_budget=PromptBudget(8192, 1024))
    monkeypatch.setattr("lightstack.agent.runner.make_executor",
                        lambda *_a, **_kw: pytest.fail("tool IO without room for required transcript"))
    done = list(AgentRunner(llm, ctx).run("needle", mode="lexical", stream=False))[-1]
    assert done["error_code"] == "insufficient_prompt_budget" and len(llm.calls) == 1


def test_multihop_prompt_keeps_complete_tool_pairs_and_trims_old_history(monkeypatch):
    llm = Script(_lookup("call-a"), _lookup("call-b"), LLMResult("Both [S1][S2]."))
    ctx = ToolContext(max_steps=3, prompt_budget=PromptBudget(8192, 512))
    monkeypatch.setattr("lightstack.agent.runner.make_executor",
                        lambda *_args, **_kwargs: _executor(ctx, iter([[500], [500]])))
    history = [
        {"role": "user", "content": "old question " + "漢" * 2500},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "recent question"},
        {"role": "assistant", "content": "recent answer"},
    ]
    done = list(AgentRunner(llm, ctx).run("current", mode="lexical", stream=False, history=history))[-1]
    assert done["error"] is None and len(done["citations"]) == 2
    assert len(llm.calls) == 3
    for messages, tools, reserve in llm.calls:
        assert ctx.prompt_budget.fits(messages, tools) and reserve == 512
        assert all("old answer" not in str(m) for m in messages)
    assert "recent question" in str(llm.calls[0][0])
    assert [m["tool_call_id"] for m in llm.calls[-1][0] if m["role"] == "tool"] == ["call-a", "call-b"]


def test_direct_4k_prompt_keeps_whole_selected_evidence_and_registers_only_delivered_refs(app_config, monkeypatch):
    from conftest import FakeLLM

    app_config.llm.context_window_tokens = 4096
    app_config.llm.max_tokens = 512
    app_config.agent.evidence_grading = False
    svc = LightStack(app_config)
    svc._llm = FakeLLM([{"content": "The kept fact [S1]."}])
    too_big = RetrievedItem(chunk_id="bad", source="withheld.pdf", text="漢" * 3000)
    kept = RetrievedItem(chunk_id="good", source="included.pdf", text="x" * 2600 + "FINAL")
    monkeypatch.setattr(svc, "_retrieve_direct", lambda *_: ([too_big, kept], []))
    events = list(svc.stream_query("what?", mode="lexical", use_cache=False))
    assert next(event for event in events if event["type"] == "start")["prompt_budget"]["completion_reserve"] == 512
    done = events[-1]
    assert done["error"] is None and done["retrieval_degraded"]
    assert [c["source"] for c in done["citations"]] == ["included.pdf"]
    prompt = svc._llm.calls[0]
    assert "FINAL" in prompt[0]["content"] and "withheld.pdf" not in prompt[0]["content"]
    assert PromptBudget.from_config(app_config.llm).fits(prompt)


def test_no_fitting_direct_evidence_fails_before_generation(app_config, monkeypatch):
    from conftest import FakeLLM

    app_config.llm.context_window_tokens = 4096
    app_config.llm.max_tokens = 512
    svc = LightStack(app_config)
    svc._llm = FakeLLM([])
    too_big = RetrievedItem(chunk_id="bad", source="withheld.pdf", text="x" * 6000)
    monkeypatch.setattr(svc, "_retrieve_direct", lambda *_: ([too_big], []))
    done = list(svc.stream_query("what?", mode="lexical", use_cache=False))[-1]
    assert done["error_code"] == "insufficient_prompt_budget" and not done["citations"]
    assert not svc._llm.calls
