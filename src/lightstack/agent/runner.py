"""Bounded agentic retrieval with metadata-only progress."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import asdict, replace
from typing import Any

from ..errors import ProviderError
from ..prompt_budget import PromptBudget, PromptBudgetError
from ..provenance import normalize_locator
from ..types import Answer, Citation, LLMResult, RetrievedItem, ToolCall
from ..utils import get_logger, truncate
from .prompts import build_system_prompt
from .requirement_ledger import project_retrieval_payload
from .tools import RETRIEVAL_TOOLS, ToolContext, make_executor, tools_for_mode, validate_tool_args
from .verifier import ground_answer

log = get_logger("lightstack.agent")
_MAX_CALLS = 4
_MAX_TEXT = 60_000
_MAX_OBSERVATION = 12_000
_URL = re.compile(r"""(?<![\w:/])https?://[^\s<>"'`]+""", re.IGNORECASE)
_CALL_ID = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_]{1,64}\Z")
_CONVERSATIONAL_PROMPT = (
    "Respond briefly to a greeting or thanks. No tools or evidence are available. "
    "If asked for a factual answer, ask a focused follow-up instead of guessing."
)


def _read_turn(llm, messages: list[dict], tools: list[dict], stream: bool,
               budget: PromptBudget | None = None) -> LLMResult:
    kwargs = {"max_tokens": budget.completion_reserve} if budget is not None else {}
    if budget is not None:
        budget.require(messages, tools)
    if not stream:
        result = llm.chat(messages, tools=tools or None, **kwargs)
        if len(result.content or "") > _MAX_TEXT:
            raise ProviderError("model response exceeded limit")
        return result
    parts: list[str] = []
    size = 0
    flow = llm.stream(messages, tools=tools or None, **kwargs)
    try:
        for delta in flow:
            if delta.kind == "text" and delta.text:
                size += len(delta.text)
                if size > _MAX_TEXT:
                    raise ProviderError("model response exceeded limit")
                parts.append(delta.text)
            elif delta.kind == "result" and delta.result is not None:
                result = delta.result
                content = result.content if result.content is not None else "".join(parts)
                if len(content) > _MAX_TEXT:
                    raise ProviderError("model response exceeded limit")
                # Earlier deltas can be provisional text from a tool-call turn.
                return LLMResult(content=content, tool_calls=result.tool_calls, finish_reason=result.finish_reason)
    finally:
        close = getattr(flow, "close", None)
        if callable(close):
            close()
    raise ProviderError("model stream ended without a terminal result")


def _observe(ctx: ToolContext, execute, call: ToolCall) -> tuple[str, str]:
    prior = set(ctx.citations)
    observation = execute(call.name, call.arguments)
    allowed: set[str] | None = None
    verified_snippets: dict[str, str] = {}
    status = "ok"
    if len(observation) <= _MAX_OBSERVATION:
        try:
            parsed = json.loads(observation)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and "error" in parsed:
            status, allowed = "failed", set()
        else:
            status = "empty" if parsed == [] else "ok"
            rows = parsed if isinstance(parsed, list) else parsed.get("results") if isinstance(parsed, dict) else None
            if call.name in RETRIEVAL_TOOLS and isinstance(rows, list):
                # Location is owned by the registered citation, not the
                # observation text or a later model/grader response.
                by_citation = {citation.ref_id: citation for citation in ctx.citations.values()}
                projected = []
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    ref = row.get("ref")
                    if not isinstance(ref, str) or ref not in by_citation:
                        continue
                    citation = by_citation[ref]
                    entry = {key: value for key, value in row.items() if key != "locator"}
                    entry.update(source=truncate(citation.source, 512), title=truncate(citation.title, 200))
                    locator = normalize_locator(by_citation[ref].locator)
                    if locator is not None:
                        entry["locator"] = locator
                    projected.append(entry)
                rows = projected
                allowed = {entry["ref"] for entry in projected}
                try:
                    parsed = project_retrieval_payload(parsed, rows)
                    observation = json.dumps(parsed, ensure_ascii=False)
                    status = "empty" if not rows else status
                    if (
                        call.name == "decomposed_search" and not rows and isinstance(parsed, dict)
                        and "requirement_ledger" in parsed
                        and all(row["status"] == "failed" for row in parsed["requirement_ledger"]["requirements"])
                    ):
                        status = "failed"
                except ValueError:
                    # An invalid ledger must never survive as stale evidence.
                    ctx.mark_degraded()
                    observation = '{"error":"invalid requirement evidence observation"}'
                    status, allowed, rows = "failed", set(), None
            if (
                ctx.grader is not None and status != "failed"
                and call.name in RETRIEVAL_TOOLS and isinstance(rows, list)
            ):
                try:
                    items = [
                        RetrievedItem(
                            chunk_id=row["ref"], source=row.get("source", ""), title=row.get("title", ""),
                            text=row.get("text", ""), score=float(row.get("score", 0.0)),
                            origin=row.get("origin", "tool"),
                            locator=normalize_locator(row.get("locator")),
                        )
                        for row in rows if isinstance(row, dict) and isinstance(row.get("ref"), str)
                    ]
                    query = call.arguments.get("query") or call.arguments.get("question") or ""
                    verdict = ctx.grader.grade(query, items)
                    ctx.last_verdict = verdict["action"]
                    if ctx.last_verdict == "correct" and ctx.strip_refinement:
                        refined = ctx.grader.refine(query, items)
                        by_ref = {item.chunk_id: item for item in refined}
                        if by_ref and set(by_ref).issubset({item.chunk_id for item in items}):
                            refined_rows = [
                                {**row, "text": by_ref[row["ref"]].text}
                                for row in rows if isinstance(row, dict) and row.get("ref") in by_ref
                            ]
                            payload = project_retrieval_payload(parsed, refined_rows)
                            encoded = json.dumps(payload, ensure_ascii=False)
                            allowed = set(by_ref)
                            verified_snippets = {ref: item.text for ref, item in by_ref.items()}
                            rows, parsed, observation = refined_rows, payload, encoded
                    if verdict.get("hint"):
                        observation += "\n\n" + str(verdict["hint"])[:500]
                except Exception:
                    log.debug("optional evidence grading failed")
    if len(observation) > _MAX_OBSERVATION:
        observation = '{"error":"observation too large; retry with fewer results"}'
        status, allowed = "failed", set()
    if allowed is not None:
        # Do not publish labels for new evidence withheld from the model.
        for key in set(ctx.citations) - prior:
            citation = ctx.citations[key]
            if citation.ref_id not in allowed:
                del ctx.citations[key]
            elif citation.ref_id in verified_snippets:
                ctx.citations[key] = replace(citation, snippet=truncate(verified_snippets[citation.ref_id], 300))
    return observation, status


_WITHHELD = '{"error":"evidence withheld: insufficient prompt budget"}'
_UNAUTHORIZED = '{"error":"tool was not authorized for this turn or its arguments were invalid"}'


def _fit_observation(
    budget: PromptBudget, messages: list[dict], index: int, observation: str,
    tools: list[dict],
) -> tuple[str, set[str] | None]:
    """Return a whole fitting observation; a ref set means only those rows survived."""
    def render(content: str) -> list[dict]:
        messages[index]["content"] = content
        return messages

    if budget.fits(render(observation), tools):
        return observation, None
    # Structured retrieval can be trimmed only by complete ranked rows. Never
    # chop arbitrary JSON or guess which citations a text slice represented.
    try:
        parsed, _end = json.JSONDecoder().raw_decode(observation)
    except (ValueError, RecursionError):
        parsed = None
    rows = parsed if isinstance(parsed, list) else parsed.get("results") if isinstance(parsed, dict) else None
    if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
        def payload(selected: list[dict]) -> str:
            return json.dumps(project_retrieval_payload(parsed, selected), ensure_ascii=False)

        try:
            if budget.fits(render(payload([])), tools):
                kept = budget.select_segments(rows, lambda selected: render(payload(selected)), tools)
                # If every row is withheld, a fitting validated ledger can
                # still distinguish retrieved-but-omitted from absent evidence.
                if kept or (isinstance(parsed, dict) and "requirement_ledger" in parsed):
                    refs = {row["ref"] for row in kept if isinstance(row.get("ref"), str)}
                    return payload(kept), refs
        except ValueError:
            # Malformed ledger metadata is never retained through budgeting.
            log.debug("invalid requirement observation withheld by prompt budget")
    render(_WITHHELD)
    budget.require(messages, tools)
    return _WITHHELD, set()


def _requirement_receipt(observation: str) -> dict[str, Any]:
    """Expose only validated counts, never exact probes/refs, in progress events."""
    try:
        parsed, _end = json.JSONDecoder().raw_decode(observation)
        if not isinstance(parsed, dict) or "requirement_ledger" not in parsed:
            return {}
        rows = parsed.get("results")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return {}
        projected = project_retrieval_payload(parsed, rows)
        return {"requirement_coverage": projected["requirement_ledger"]["coverage"]}
    except (ValueError, KeyError, TypeError, RecursionError):
        return {}


class AgentRunner:
    def __init__(self, llm, ctx: ToolContext):
        self.llm = llm
        self.ctx = ctx

    def run(
        self,
        question: str,
        mode: str = "auto",
        stream: bool = True,
        history: list[dict] | None = None,
        search_query: str | None = None,
        vertical: str | None = None,
        *,
        conversational: bool = False,
    ) -> Iterator[dict[str, Any]]:
        self.ctx.reset_evidence()
        # A rewritten query, earlier turn or model argument cannot authorize a URL.
        targets = set(_URL.findall(question))
        unavailable: set[str] = set()
        if not targets or self.ctx.offline:
            unavailable.add("fetch_url")
        if self.ctx.graph_store is None:
            unavailable.update(("graph_search", "community_overview"))
        if self.ctx.sql_catalog is None:
            unavailable.update(("describe_database", "sql_query"))
        if self.ctx.recall_store is None or not self.ctx.recall_session:
            unavailable.add("recall_memory")
        all_tools = [
            t for t in tools_for_mode(mode) if t["function"]["name"] not in unavailable
        ] if not conversational else []
        databases = getattr(self.ctx.sql_catalog, "databases", None)
        if isinstance(databases, dict):
            names = sorted(
                n for n in databases if isinstance(n, str) and 1 <= len(n) <= 128
                and n == n.strip() and n.isprintable()
            )
            if 0 < len(names) <= 32:
                for tool in all_tools:
                    fn = tool["function"]
                    if fn["name"] in {"describe_database", "sql_query"}:
                        fn["parameters"]["properties"]["database"]["enum"] = names
        messages: list[dict] = [{
            "role": "system",
            "content": _CONVERSATIONAL_PROMPT if conversational else build_system_prompt(vertical),
        }]
        historical = [
            {"role": turn["role"], "content": turn["content"]}
            for turn in history or []
            if turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str)
        ]
        messages.extend(historical)
        history_count = len(historical)
        budget = self.ctx.prompt_budget

        def fit_history(tools: list[dict]) -> None:
            nonlocal history_count
            if budget is None:
                return
            # Keep newest complete turns where possible, never trim the current
            # question or silently remove mandatory system/tool framing.
            while history_count and not budget.fits(messages, tools):
                delete = 2 if history_count >= 2 and messages[1]["role"] == "user" and messages[2]["role"] == "assistant" else 1
                del messages[1:1 + delete]
                history_count -= delete
            budget.require(messages, tools)
        user_content = question
        if search_query and search_query != question:
            user_content += f"\n\n(standalone search query: {search_query})"
        messages.append({"role": "user", "content": user_content})
        steps: list[dict] = []
        answer_text = ""
        error = None
        error_code = None
        max_steps = 1 if conversational else max(0, min(self.ctx.max_steps, 32))
        yield {
            "type": "start", "mode": mode,
            "tools": [t["function"]["name"] for t in all_tools], "max_steps": max_steps,
            **({"prompt_budget": budget.metadata()} if budget is not None else {}),
        }

        try:
            execute = None
            for step in range(1, max_steps + 1):
                tools = [] if step == max_steps else all_tools
                offered = {t["function"]["name"] for t in tools}
                fit_history(tools)
                result = _read_turn(self.llm, messages, tools, stream, budget)
                pending = result.tool_calls
                if not pending:
                    if result.finish_reason != "stop":
                        error = "model did not complete an answer"
                    else:
                        answer_text = result.content or ""
                    break
                if not tools:
                    error = "model requested tools when none were available"
                    break
                if result.finish_reason not in {"stop", "tool_calls", "function_call"}:
                    error = "model did not complete its tool requests"
                    break
                if len(pending) > _MAX_CALLS or any(
                    not isinstance(c.id, str) or not _CALL_ID.fullmatch(c.id)
                    or not isinstance(c.name, str) or not _TOOL_NAME.fullmatch(c.name)
                    for c in pending
                ) or len({c.id for c in pending}) != len(pending):
                    messages.append({
                        "role": "user",
                        "content": "Invalid tool batch. Request at most four tools with distinct IDs.",
                    })
                    continue
                checked: list[tuple[ToolCall, bool]] = []
                for request in pending:
                    args = validate_tool_args(request.name, request.arguments, self.ctx.top_k) if request.name in offered else None
                    if request.name == "fetch_url" and args is not None and args["url"] not in targets:
                        args = None
                    checked.append((ToolCall(request.id, request.name, args or {}), args is not None))
                messages.append({
                    "role": "assistant", "content": None,
                    "tool_calls": [
                        {"id": call.id, "type": "function", "function": {
                            "name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        }}
                        for call, _ in checked
                    ],
                })
                next_tools = [] if step + 1 == max_steps else all_tools
                observation_start = len(messages)
                if budget is not None:
                    # Reserve a complete tool response for every call ID before
                    # performing any tool I/O. The next model turn includes the
                    # exact tool schema (or none for the final answer).
                    messages.extend(
                        {"role": "tool", "tool_call_id": call.id, "content": _WITHHELD if allowed else _UNAUTHORIZED}
                        for call, allowed in checked
                    )
                    fit_history(next_tools)
                    observation_start = len(messages) - len(checked)
                any_withheld = False
                for offset, (call, allowed) in enumerate(checked):
                    if allowed:
                        if execute is None:
                            execute = make_executor(self.ctx, fetch_targets=targets)
                        yield {"type": "tool_start", "step": step, "name": call.name}
                        prior = dict(self.ctx.citations) if budget is not None else {}
                        observation, status = _observe(self.ctx, execute, call)
                        if budget is not None:
                            observation, refs = _fit_observation(
                                budget, messages, observation_start + offset, observation, next_tools,
                            )
                            if refs is not None:
                                any_withheld = True
                                self.ctx.mark_degraded()
                                for key, citation in list(self.ctx.citations.items()):
                                    if citation.ref_id not in refs:
                                        if key in prior:
                                            self.ctx.citations[key] = prior[key]
                                        else:
                                            del self.ctx.citations[key]
                                if not refs and (
                                    observation == _WITHHELD
                                    or (call.name == "decomposed_search" and self.ctx.requirement_ledger)
                                ):
                                    status = "failed"
                        receipt = (
                            _requirement_receipt(observation)
                            if self.ctx.requirement_ledger and call.name == "decomposed_search" else {}
                        )
                        yield {"type": "tool_end", "step": step, "name": call.name, "status": status,
                               "preview": {"ok": "Evidence checked", "empty": "No evidence", "failed": "Tool failed"}[status],
                               **receipt}
                        steps.append({"step": step, "tool": call.name, "status": status, **receipt})
                    else:
                        observation = _UNAUTHORIZED
                    if budget is None:
                        messages.append({"role": "tool", "tool_call_id": call.id, "content": observation})
                    else:
                        messages[observation_start + offset]["content"] = observation
                if budget is not None:
                    budget.require(messages, next_tools)
                    if any_withheld and not self.ctx.citations:
                        raise PromptBudgetError()
            else:
                error = f"step budget exhausted ({max_steps})"
        except PromptBudgetError as exc:
            self.ctx.mark_degraded()
            self.ctx.citations.clear()
            error, error_code = str(exc), exc.code
        except ProviderError:
            log.warning("agent provider failed or returned an incomplete turn")
            error = "model request failed or returned an incomplete turn"
        except Exception:
            log.warning("agent turn could not be completed")
            error = "agent could not complete the request"

        citations = list(self.ctx.citations.values())
        abstained = False
        if not error and not conversational:
            answer_text, citations, abstained = ground_answer(answer_text, citations)
        elif not error and not answer_text.strip():
            answer_text = "(no answer produced)"
        if error:
            answer_text = ""
            yield {"type": "error", "message": error, **({"code": error_code} if error_code else {})}

        yield {
            "type": "done", "answer": answer_text, "citations": [asdict(c) for c in citations],
            "steps": steps, "error": error, "abstained": abstained,
            "retrieval_degraded": self.ctx.retrieval_degraded,
            **({"error_code": error_code} if error_code else {}),
        }


def collect_answer(llm, ctx: ToolContext, question: str, mode: str = "auto") -> Answer:
    for event in AgentRunner(llm, ctx).run(question, mode=mode, stream=False):
        if event["type"] == "done":
            return Answer(
                text=event.get("answer", ""), citations=[Citation(**c) for c in event.get("citations", [])],
                steps=event.get("steps", []),
            )
    return Answer(text="")
