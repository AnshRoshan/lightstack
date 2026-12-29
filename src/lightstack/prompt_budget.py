"""Opt-in local estimates for provider-specific context and completion budgets."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from .errors import ProviderError
from .utils import token_count

_T = TypeVar("_T")


class PromptBudgetError(ProviderError):
    code = "insufficient_prompt_budget"

    def __init__(self):
        super().__init__("Insufficient prompt budget for this request; narrow the question or configure a larger context.")


@dataclass(frozen=True)
class PromptBudget:
    """A conservative estimate, not a guarantee about a remote model's tokenizer or template."""

    context_window_tokens: int
    completion_reserve: int

    def __post_init__(self) -> None:
        if not 0 < self.completion_reserve < self.context_window_tokens:
            raise PromptBudgetError()

    @classmethod
    def from_config(cls, llm_cfg) -> PromptBudget | None:
        window = getattr(llm_cfg, "context_window_tokens", None)
        return cls(window, llm_cfg.max_tokens) if window is not None else None

    def estimate(self, messages: Sequence[dict], tools: Sequence[dict] = ()) -> int:
        envelope = json.dumps({"messages": list(messages), "tools": list(tools)}, ensure_ascii=False,
                              separators=(",", ":"))
        # The local tokenizer is not necessarily the provider's model tokenizer.
        # Include serialized framing, UTF-8 and extra template overhead instead
        # of assuming the model uses the local tokenizer.
        estimate = max(token_count(envelope), len(envelope.encode("utf-8", errors="replace")))
        return estimate + 64 + 12 * len(messages) + 16 * len(tools)

    def require_provider_payload(self, payload: dict) -> None:
        """Check converted prompt-bearing API fields in addition to generic input."""
        envelope = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        count = len(payload["messages"]) + int(bool(payload.get("system")))
        tools = len(payload.get("tools", ()))
        estimate = max(token_count(envelope), len(envelope.encode("utf-8"))) + 64 + 12 * count + 16 * tools
        if estimate + self.completion_reserve > self.context_window_tokens:
            raise PromptBudgetError()

    def fits(self, messages: Sequence[dict], tools: Sequence[dict] = ()) -> bool:
        return self.estimate(messages, tools) + self.completion_reserve <= self.context_window_tokens

    def metadata(self) -> dict[str, int | str]:
        """Expose the configured estimate method, never provider-exact counts."""
        return {
            "context_window_tokens": self.context_window_tokens,
            "completion_reserve": self.completion_reserve,
            "accounting": "conservative-utf8-envelope-estimate",
        }

    def require(self, messages: Sequence[dict], tools: Sequence[dict] = ()) -> None:
        if not self.fits(messages, tools):
            raise PromptBudgetError()

    def select_segments(
        self,
        segments: Sequence[_T],
        render_messages: Callable[[list[_T]], Sequence[dict]],
        tools: Sequence[dict] = (),
    ) -> list[_T]:
        """Fit ranked whole segments, keeping order; oversized segments are omitted."""
        selected: list[_T] = []
        self.require(render_messages(selected), tools)
        for segment in segments:
            candidate = [*selected, segment]
            if self.fits(render_messages(candidate), tools):
                selected = candidate
        return selected
