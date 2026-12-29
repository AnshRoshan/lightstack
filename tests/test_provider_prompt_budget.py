"""Actual provider call boundary, including auxiliary prompts and stream lifecycle."""

from __future__ import annotations

import pytest

from lightstack.errors import ProviderError
from lightstack.prompt_budget import PromptBudget, PromptBudgetError
from lightstack.providers.budgeted_llm import BudgetedLLMProvider, enforce_prompt_budget
from lightstack.providers.llm import LLMProvider, StreamDelta, read_stream_result
from lightstack.types import LLMResult


class SpyLLM(LLMProvider):
    name = "fixture"
    model = "fixture-model"

    def __init__(self):
        self.calls = []
        self.result = LLMResult(content="fixture", finish_reason="stop")
        self.flow = iter([StreamDelta(kind="result", result=self.result)])
        self.failure = None

    def chat(self, messages, tools=None, temperature=0.2, max_tokens=2048):
        self.calls.append(("chat", messages, tools, temperature, max_tokens))
        if self.failure:
            raise self.failure
        return self.result

    def stream(self, messages, tools=None, temperature=0.2, max_tokens=2048):
        self.calls.append(("stream", messages, tools, temperature, max_tokens))
        if self.failure:
            raise self.failure
        return self.flow


def test_actual_completion_reserve_not_main_default_and_identity_passthrough():
    delegate = SpyLLM()
    messages = [{"role": "user", "content": "Small auxiliary request"}]
    window = PromptBudget(4096, 8).estimate(messages) + 8
    model = enforce_prompt_budget(delegate, window)
    assert model.name == delegate.name and model.model == delegate.model
    assert model.chat(messages, temperature=0.0, max_tokens=8) is delegate.result
    assert delegate.calls == [("chat", messages, None, 0.0, 8)]
    with pytest.raises(PromptBudgetError):
        model.chat(messages, max_tokens=9)
    with pytest.raises(PromptBudgetError):
        model.chat(messages)  # actual default reserve 2048, not an invented 8
    assert len(delegate.calls) == 1


@pytest.mark.parametrize("method", ["chat", "stream"])
def test_exact_serialized_messages_unicode_and_tools_can_block_before_delegate(method):
    delegate = SpyLLM()
    model = BudgetedLLMProvider(delegate, 512)
    messages = [{"role": "user", "content": "é😀" * 120}]
    with pytest.raises(PromptBudgetError):
        getattr(model, method)(messages, max_tokens=8)
    schemas = [{"type": "function", "function": {"name": "fixture", "description": "x" * 1000}}]
    with pytest.raises(PromptBudgetError):
        getattr(model, method)([{"role": "user", "content": "small"}], tools=schemas, max_tokens=8)
    assert delegate.calls == []


def test_stream_returns_original_iterator_and_terminal_result_without_consuming():
    delegate = SpyLLM()
    model = BudgetedLLMProvider(delegate, 4096)
    messages = [{"role": "user", "content": "stream"}]
    tools = [{"type": "function", "function": {"name": "fixture"}}]
    flow = model.stream(messages, tools=tools, temperature=0.7, max_tokens=30)
    assert flow is delegate.flow
    assert delegate.calls == [("stream", messages, tools, 0.7, 30)]
    assert delegate.calls[0][1] is not messages and delegate.calls[0][2] is not tools
    assert read_stream_result(flow).content == "fixture"
    assert len(delegate.calls) == 1


def test_deferred_stream_cannot_observe_caller_mutation_after_budget_check():
    class Deferred(SpyLLM):
        def stream(self, messages, tools=None, temperature=0.2, max_tokens=2048):
            self.calls.append(("stream", messages, tools, temperature, max_tokens))
            yield StreamDelta(kind="result", result=self.result)

    delegate = Deferred()
    model = BudgetedLLMProvider(delegate, 512)
    messages = [{"role": "user", "content": "small"}]
    tools = [{"type": "function", "function": {"name": "fixture", "description": "small"}}]
    flow = model.stream(messages, tools=tools, max_tokens=8)
    assert delegate.calls == []
    messages[0]["content"] = "x" * 10000
    tools[0]["function"]["description"] = "y" * 10000
    assert read_stream_result(flow).content == "fixture"
    assert delegate.calls[0][1][0]["content"] == "small"
    assert delegate.calls[0][2][0]["function"]["description"] == "small"
    assert len(delegate.calls) == 1


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), "\ud800"])
def test_nonfinite_or_invalid_unicode_envelope_never_delegates(value):
    delegate = SpyLLM()
    model = BudgetedLLMProvider(delegate, 4096)
    with pytest.raises(PromptBudgetError):
        model.chat([{"role": "user", "content": value}], max_tokens=8)
    with pytest.raises(PromptBudgetError):
        model.stream([{"role": "user", "content": "fixture"}], tools=[{"invalid": value}], max_tokens=8)
    assert not delegate.calls


@pytest.mark.parametrize("invalid", [True, False, 0, -1, 5.5, "8", 1000])
def test_invalid_or_oversized_actual_completion_reserve_fails_closed(invalid):
    delegate = SpyLLM()
    model = BudgetedLLMProvider(delegate, 512)
    with pytest.raises(PromptBudgetError):
        model.chat([{"role": "user", "content": "fixture"}], max_tokens=invalid)
    assert not delegate.calls


def test_unserializable_messages_fail_before_delegate_and_provider_errors_remain_typed():
    delegate = SpyLLM()
    model = BudgetedLLMProvider(delegate, 4096)
    with pytest.raises(PromptBudgetError):
        model.chat([{"role": "user", "content": object()}], max_tokens=8)
    assert not delegate.calls
    delegate.failure = ProviderError("fixture provider failure")
    with pytest.raises(ProviderError) as exc:
        model.chat([{"role": "user", "content": "fixture"}], max_tokens=8)
    assert exc.value is delegate.failure


def test_opt_out_and_idempotent_rewrap_do_not_stack_or_duplicate_requests():
    delegate = SpyLLM()
    assert enforce_prompt_budget(delegate, None) is delegate
    model = enforce_prompt_budget(delegate, 2000)
    assert enforce_prompt_budget(model, 2000) is model
    resized = enforce_prompt_budget(model, 4000)
    assert resized is not model and resized._delegate is delegate
    assert enforce_prompt_budget(resized, None) is delegate
    resized.chat([{"role": "user", "content": "fixture"}], max_tokens=8)
    assert len(delegate.calls) == 1


def test_classifier_grader_and_verifier_auxiliary_calls_never_reach_provider_when_over_budget():
    from lightstack.agent.query_intel import classify
    from lightstack.agent.verifier import extract_claims
    from lightstack.config import AgentConfig
    from lightstack.retrieval.evaluator import EvidenceGrader
    from lightstack.types import RetrievedItem

    delegate = SpyLLM()
    model = BudgetedLLMProvider(delegate, 256)
    # Their existing safe fallback/abstention behavior remains; it cannot
    # silently send an overflowing auxiliary request around the boundary.
    classify(model, "Compare two documents " * 100, cfg=AgentConfig())
    grade = EvidenceGrader(grader="llm", llm=model).grade(
        "fixture question", [RetrievedItem(text="evidence " * 200)],
    )
    assert grade["action"] == "ambiguous"
    assert extract_claims(model, "A claim [S1].") == []
    assert delegate.calls == []


def test_default_factory_and_injected_service_provider_are_guarded_idempotently(app_config, monkeypatch):
    from lightstack.agent.query_intel import classify
    from lightstack.agent.verifier import extract_claims
    from lightstack.config import AgentConfig, LLMConfig
    from lightstack.providers import llm as llm_module
    from lightstack.retrieval.evaluator import EvidenceGrader
    from lightstack.service import LightStack
    from lightstack.types import RetrievedItem

    delegate = SpyLLM()
    monkeypatch.setattr(llm_module, "OpenAICompatLLM", lambda *args, **kwargs: delegate)
    cfg = LLMConfig(provider="ollama", model="fixture", context_window_tokens=256)
    created = llm_module.make_llm_provider(cfg)
    assert isinstance(created, BudgetedLLMProvider) and created.model == delegate.model
    with pytest.raises(PromptBudgetError):
        created.chat([{"role":"user", "content":"x"*1000}], max_tokens=8)
    cfg.context_window_tokens = None
    assert llm_module.make_llm_provider(cfg) is delegate

    svc = LightStack(app_config)
    svc._llm = delegate
    svc.cfg.llm.context_window_tokens = 256
    model = svc.llm
    assert isinstance(model, BudgetedLLMProvider) and model is svc.llm
    classify(model, "Compare documents " * 100, cfg=AgentConfig())
    assert EvidenceGrader(grader="llm", llm=model).grade(
        "fixture question", [RetrievedItem(text="evidence " * 200)],
    )["action"] == "ambiguous"
    assert extract_claims(svc.llm, "A claim [S1]") == []
    assert not delegate.calls
    svc.cfg.llm.context_window_tokens = 4096
    assert svc.llm is not model
    assert svc.llm.chat([{"role":"user", "content":"fixture"}], max_tokens=8) is delegate.result
    assert len(delegate.calls) == 1
    svc.cfg.llm.context_window_tokens = None
    assert svc.llm is delegate


def test_service_verified_answer_abstains_when_auxiliary_claim_request_cannot_fit(app_config, monkeypatch):
    from conftest import FakeLLM

    from lightstack.service import LightStack
    from lightstack.types import RetrievedItem

    app_config.llm.context_window_tokens = 1024
    app_config.llm.max_tokens = 64
    app_config.cache.enabled = False
    app_config.agent.evidence_grading = False
    app_config.generation.verify_answers = True
    app_config.rerank.provider = "none"
    svc = LightStack(app_config)
    delegate = FakeLLM([{"content":"Fixture evidence [S1]."}])
    svc._llm = delegate
    monkeypatch.setattr(svc, "_retrieve_direct", lambda *_args, **_kwargs: ([
        RetrievedItem(doc_id="d1", chunk_id="c1", source="fixture.txt", title="Fixture", text="Fixture evidence"),
    ], []))
    events = list(svc.stream_query("fixture", mode="lexical", use_cache=False))
    done = events[-1]
    assert done["type"] == "done" and done["abstained"]
    assert len(delegate.calls) == 1  # synthesis only; claim extraction refused


def _anthropic_transport_fixture():
    """Actual provider conversion; no SDK import, credentials or HTTP."""
    from types import SimpleNamespace

    from lightstack.providers.llm import AnthropicLLM

    class Transport:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")], stop_reason="end_turn")

    transport = Transport()
    model = AnthropicLLM.__new__(AnthropicLLM)
    model.name = "anthropic"
    model.model = "fixture"
    model.client = SimpleNamespace(messages=transport)
    return model, transport


@pytest.mark.parametrize("method", ["chat", "stream"])
def test_anthropic_conversion_expansion_checked_at_actual_transport_boundary(method):
    delegate, transport = _anthropic_transport_fixture()
    messages = [{"role": "user", "content": "Use the fixture tool."}]
    # Valid alternating assistant calls and tool results; Anthropic's nested
    # result envelopes and fallback tool schema add bytes after conversion.
    for i in range(8):
        messages.extend([
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"toolu_{i}", "type": "function", "function": {"name": "fixture", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": f"toolu_{i}", "content": "Some evidence."},
        ])
    tools = [{"type": "function", "function": {"name": "fixture"}}]
    reserve = 8
    # This request exactly fits the old generic guard. Independently inspect
    # the actual converted payload sent with a larger budget before refusal.
    generic = PromptBudget(10000, reserve).estimate(messages, tools)
    roomy = BudgetedLLMProvider(delegate, 10000)
    assert roomy.chat(messages, tools=tools, max_tokens=reserve).content == "ok"
    wire = transport.calls.pop()
    assert wire["messages"][-1]["content"] == [{
        "type": "tool_result", "tool_use_id": "toolu_7", "content": "Some evidence.",
    }]
    assert wire["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    with pytest.raises(PromptBudgetError):
        small = BudgetedLLMProvider(delegate, generic + reserve)
        output = getattr(small, method)(messages, tools=tools, max_tokens=reserve)
        if method == "stream":
            list(output)
    assert not transport.calls
