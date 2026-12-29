"""LLM providers with a unified chat/stream + tool-calling interface.

OpenAICompatLLM covers OpenAI, Ollama (/v1), LM Studio, vLLM, any OpenAI-style server.
AnthropicLLM covers Claude with tool use.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ..errors import ProviderError
from ..runtime_policy import require_local_endpoint
from ..types import LLMResult, ToolCall
from ..utils import get_logger

log = get_logger("lightstack.llm")


@dataclass(slots=True)
class StreamDelta:
    kind: str  # "text" | "result"
    text: str = ""
    result: LLMResult | None = None


def read_stream_result(flow: Iterator[StreamDelta], *, max_chars: int = 60_000) -> LLMResult:
    """Collect bounded draft deltas privately until the provider's terminal event."""
    parts: list[str] = []
    size = 0
    try:
        for delta in flow:
            if delta.kind == "text" and delta.text:
                size += len(delta.text)
                if size > max_chars:
                    raise ProviderError("model response exceeded limit")
                parts.append(delta.text)
            elif delta.kind == "result" and delta.result is not None:
                result = delta.result
                content = result.content if result.content is not None else "".join(parts)
                if len(content) > max_chars:
                    raise ProviderError("model response exceeded limit")
                return LLMResult(
                    content=content, tool_calls=result.tool_calls, finish_reason=result.finish_reason,
                )
    finally:
        close = getattr(flow, "close", None)
        if callable(close):
            close()
    raise ProviderError("model stream ended without a terminal result")


def tools_to_openai(tools: list[dict]) -> list[dict]:
    return tools


def tools_to_anthropic(tools: list[dict]) -> list[dict]:
    return [
        {
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
        }
        for t in tools
    ]


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResult: ...

    @abstractmethod
    def stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Iterator[StreamDelta]: ...


class OpenAICompatLLM(LLMProvider):
    def __init__(self, model: str, base_url: str | None, api_key: str, provider_name: str, *, offline: bool = False):
        from openai import OpenAI

        self.name = provider_name
        self.model = model
        options = {}
        if offline:
            require_local_endpoint(base_url)
            from openai import DefaultHttpxClient

            options["http_client"] = DefaultHttpxClient(trust_env=False, follow_redirects=False)
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", **options)

    def chat(self, messages, tools=None, temperature=0.2, max_tokens=2048) -> LLMResult:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools or None,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            raise ProviderError(f"{self.name} chat failed: {e}") from e
        msg = resp.choices[0].message
        calls = [
            ToolCall(id=c.id, name=c.function.name, arguments=_safe_json(c.function.arguments))
            for c in (msg.tool_calls or [])
        ]
        return LLMResult(content=msg.content, tool_calls=calls, finish_reason=resp.choices[0].finish_reason or "incomplete")

    def stream(self, messages, tools=None, temperature=0.2, max_tokens=2048) -> Iterator[StreamDelta]:
        try:
            flow = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools or None,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
        except Exception as e:
            raise ProviderError(f"{self.name} stream failed: {e}") from e

        content_parts: list[str] = []
        calls_by_index: dict[int, dict] = {}
        finish = "incomplete"
        try:
            for chunk in flow:
                if not chunk.choices:
                    continue
                ch = chunk.choices[0]
                if ch.finish_reason:
                    finish = ch.finish_reason
                delta = ch.delta
                if delta is None:
                    continue
                if delta.content:
                    content_parts.append(delta.content)
                    yield StreamDelta(kind="text", text=delta.content)
                for tc in delta.tool_calls or []:
                    slot = calls_by_index.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["args"] += tc.function.arguments
        finally:
            close = getattr(flow, "close", None)
            if callable(close):
                close()

        calls = [
            ToolCall(id=s["id"] or f"call_{i}", name=s["name"], arguments=_safe_json(s["args"]))
            for i, s in sorted(calls_by_index.items())
        ]
        yield StreamDelta(
            kind="result",
            result=LLMResult(content="".join(content_parts) or None, tool_calls=calls, finish_reason=finish),
        )


class AnthropicLLM(LLMProvider):
    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY"):
        import os

        from anthropic import Anthropic

        self.name = "anthropic"
        self.model = model
        key = os.environ.get(api_key_env)
        if not key:
            raise ProviderError(f"missing {api_key_env} for anthropic")
        self.client = Anthropic(api_key=key)

    # -- message conversion -------------------------------------------------
    @staticmethod
    def _convert(messages: list[dict]) -> tuple[str | None, list[dict]]:
        system_parts: list[str] = []
        out: list[dict] = []
        for m in messages:
            role, content = m["role"], m.get("content")
            if role == "system":
                if content:
                    system_parts.append(content)
                continue
            if role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m["tool_call_id"],
                                "content": str(content),
                            }
                        ],
                    }
                )
                continue
            if role == "assistant" and m.get("tool_calls"):
                blocks: list[dict] = []
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    blocks.append(
                        {"type": "tool_use", "id": tc["id"], "name": fn.get("name", ""), "input": args}
                    )
                out.append({"role": "assistant", "content": blocks})
                continue
            out.append({"role": role, "content": content or ""})
        return ("\n\n".join(system_parts) or None), out

    @staticmethod
    def _parse_response(resp) -> LLMResult:
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        stop = {"end_turn": "stop", "tool_use": "tool_calls", "stop_sequence": "stop"}
        return LLMResult(
            content="".join(texts) or None,
            tool_calls=calls,
            finish_reason=stop.get(resp.stop_reason, resp.stop_reason or "incomplete"),
        )

    # -- API ----------------------------------------------------------------
    def _prompt_payload(self, messages, tools=None) -> dict[str, Any]:
        """Exact prompt-bearing fields, shared by the budget guard and transport."""
        system, msgs = self._convert(messages)
        payload: dict[str, Any] = {"messages": msgs}
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = tools_to_anthropic(tools)
        return payload

    def chat(self, messages, tools=None, temperature=0.2, max_tokens=2048) -> LLMResult:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self._prompt_payload(messages, tools),
        }
        try:
            resp = self.client.messages.create(**kwargs)
        except Exception as e:
            raise ProviderError(f"anthropic chat failed: {e}") from e
        return self._parse_response(resp)

    def stream(self, messages, tools=None, temperature=0.2, max_tokens=2048) -> Iterator[StreamDelta]:
        result = self.chat(messages, tools, temperature, max_tokens)
        if result.content:
            yield StreamDelta(kind="text", text=result.content)
        yield StreamDelta(kind="result", result=result)


def _safe_json(s: str | None) -> dict:
    if not s:
        return {}
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        return {}


def make_llm_provider(cfg, *, offline: bool = False) -> LLMProvider:
    """cfg: resolved LLMConfig."""
    import os

    from .budgeted_llm import enforce_prompt_budget

    if offline and cfg.provider not in {"ollama", "openai-compatible"}:
        raise ProviderError("offline runtime requires a local LLM")
    if cfg.provider in ("openai", "openai-compatible"):
        base = cfg.base_url or ("https://api.openai.com/v1" if cfg.provider == "openai" else None)
        key = os.environ.get("OPENAI_API_KEY") if (cfg.provider == "openai" or "api.openai.com" in (base or "")) else os.environ.get("OPENAI_API_KEY", "not-needed")
        provider = OpenAICompatLLM(cfg.model, base, "not-needed" if offline else key, provider_name=cfg.provider, offline=offline)
    elif cfg.provider == "ollama":
        provider = OpenAICompatLLM(cfg.model, cfg.base_url or "http://localhost:11434/v1", "ollama", provider_name="ollama", offline=offline)
    elif cfg.provider == "anthropic":
        provider = AnthropicLLM(cfg.model)
    else:
        raise ProviderError(f"unknown llm provider: {cfg.provider}")
    return enforce_prompt_budget(provider, getattr(cfg, "context_window_tokens", None))
