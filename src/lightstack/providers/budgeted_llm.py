"""Provider-boundary context guard for opt-in local prompt budget estimates."""

from __future__ import annotations

import json
from collections.abc import Iterator

from ..prompt_budget import PromptBudget, PromptBudgetError
from ..types import LLMResult
from .llm import AnthropicLLM, LLMProvider, StreamDelta


class BudgetedLLMProvider(LLMProvider):
    """Guard every chat/stream call before delegation, including auxiliary calls.

    This uses the same conservative serialized-envelope estimate as main
    prompt selection. It is not the provider's tokenizer or context guarantee.
    """

    def __init__(self, delegate: LLMProvider, context_window_tokens: int):
        if type(context_window_tokens) is not int or context_window_tokens <= 1:
            raise PromptBudgetError()
        self._delegate = delegate
        self.context_window_tokens = context_window_tokens

    @property
    def name(self) -> str:
        return self._delegate.name

    def __getattr__(self, name):
        # Preserve provider identity/model and diagnostic attributes without
        # allocating a second provider or issuing an additional request.
        return getattr(self._delegate, name)

    def _guarded_snapshot(self, messages, tools, max_tokens):
        # Auxiliary calls use their own requested completion size, not the
        # configured main-generation default.
        if (
            type(max_tokens) is not int or max_tokens <= 0
            or not isinstance(messages, (list, tuple))
            or not (tools is None or isinstance(tools, (list, tuple)))
        ):
            raise PromptBudgetError()
        try:
            budget = PromptBudget(self.context_window_tokens, max_tokens)
            # A provider's stream may defer reading its arguments until the
            # generator is first consumed. Measure and delegate the SAME
            # detached JSON-compatible snapshot, not mutable caller objects.
            encoded = json.dumps(
                {"messages": messages, "tools": tools},
                ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
            snapshot = json.loads(encoded)
            detached_messages = snapshot["messages"]
            detached_tools = snapshot["tools"]
            budget.require(detached_messages, detached_tools or ())
            # Anthropic expands generic tool messages/schema defaults into
            # provider-specific blocks. Guard that projection too, using
            # the exact detached inputs later consumed by chat/stream.
            if isinstance(self._delegate, AnthropicLLM):
                payload = self._delegate._prompt_payload(detached_messages, detached_tools)
                budget.require_provider_payload(payload)
            return detached_messages, detached_tools
        except PromptBudgetError:
            raise
        except (TypeError, ValueError, KeyError, UnicodeError, RecursionError, OverflowError) as exc:
            # An unaccountable serialized envelope is never sent.
            raise PromptBudgetError() from exc

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None,
        temperature: float = 0.2, max_tokens: int = 2048,
    ) -> LLMResult:
        messages, tools = self._guarded_snapshot(messages, tools, max_tokens)
        return self._delegate.chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)

    def stream(
        self, messages: list[dict], tools: list[dict] | None = None,
        temperature: float = 0.2, max_tokens: int = 2048,
    ) -> Iterator[StreamDelta]:
        messages, tools = self._guarded_snapshot(messages, tools, max_tokens)
        # Return the delegate's original iterator, including its close
        # semantics and terminal events; do not consume or retry it here.
        return self._delegate.stream(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)


def enforce_prompt_budget(provider: LLMProvider, context_window_tokens: int | None) -> LLMProvider:
    """Identity-preserving opt-out and idempotent opt-in, including config changes."""
    if isinstance(provider, BudgetedLLMProvider):
        if provider.context_window_tokens == context_window_tokens:
            return provider
        provider = provider._delegate
    if context_window_tokens is None:
        return provider
    return BudgetedLLMProvider(provider, context_window_tokens)
