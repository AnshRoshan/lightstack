"""Exact location provenance through the real agent tool boundary, offline."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from lightstack.agent.runner import AgentRunner
from lightstack.agent.tools import ToolContext
from lightstack.agent.verifier import verify_claims
from lightstack.types import Citation, LLMResult, RetrievedItem, ToolCall


class Script:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.messages = []

    def chat(self, messages, tools=None, **kwargs):
        self.messages.append(messages.copy())
        return next(self.turns)


def evidence(page: int) -> RetrievedItem:
    return RetrievedItem(
        chunk_id="same-id", doc_id="fixture", source="manual.pdf", title="Manual",
        text=f"Fact on page {page}.", origin="lexical",
        locator={"kind": "page", "page": page},
    )


def retrieval(name="search_chunks", **args):
    return LLMResult(tool_calls=[ToolCall("read", name, args)])


class TestAgentLocators(TestCase):
    def test_same_source_distinct_locations_survive_real_tool_and_answer(self):
        items = [evidence(2), evidence(8), replace(evidence(11), locator={
            "kind": "page", "page": 11, "file_url": "file:///not-authorized",
        })]
        llm = Script(retrieval(query="facts"), LLMResult("First [S1]. Second [S2]. Third [S3]."))
        with patch("lightstack.retrieval.lexical_rag.search_chunks", return_value=items):
            events = list(AgentRunner(llm, ToolContext()).run("facts", stream=False))
        done = events[-1]
        assert not done["abstained"]
        expected = [{"kind": "page", "page": 2}, {"kind": "page", "page": 8}, None]
        assert [citation["locator"] for citation in done["citations"]] == expected
        tool_rows = json.loads(llm.messages[-1][-1]["content"])
        assert [row.get("locator") for row in tool_rows] == expected
        assert "file_url" not in json.dumps(events) and "file_url" not in json.dumps(tool_rows)
        assert all("locator" not in event for event in events[:-1])

    def test_refinement_cannot_override_location(self):
        observed = []

        def grade(query, hits):
            observed.extend(hit.locator for hit in hits)
            return {"action": "correct"}

        def refine(query, hits):
            return [replace(hits[0], text="Refined fact.", locator={"kind": "page", "page": 999})]

        ctx = ToolContext(grader=SimpleNamespace(grade=grade, refine=refine))
        llm = Script(retrieval(query="fact"), LLMResult("Known [S1]."))
        with patch("lightstack.retrieval.lexical_rag.search_chunks", return_value=[evidence(2)]):
            done = list(AgentRunner(llm, ctx).run("fact", stream=False))[-1]
        expected = {"kind": "page", "page": 2}
        assert observed == [expected]
        assert done["citations"][0]["locator"] == expected
        assert done["citations"][0]["snippet"] == "Refined fact."
        assert json.loads(llm.messages[-1][-1]["content"])[0]["locator"] == expected

    def test_model_tool_argument_cannot_supply_location(self):
        llm = Script(
            retrieval(query="fact", locator={"kind": "page", "page": 999}),
            LLMResult("Unseen fact [S1]."),
        )
        with patch("lightstack.retrieval.lexical_rag.search_chunks") as search:
            done = list(AgentRunner(llm, ToolContext()).run("fact", stream=False))[-1]
        search.assert_not_called()
        assert done["abstained"] and not done["citations"]

    def test_decomposition_preserves_locations(self):
        llm = Script(retrieval("decomposed_search", question="compare"), LLMResult("Compare [S1][S2]."))
        with patch("lightstack.agent.planner.decomposed_search", return_value=(["one", "two"], [evidence(2), evidence(8)])):
            done = list(AgentRunner(llm, ToolContext()).run("compare", stream=False))[-1]
        expected = [{"kind": "page", "page": 2}, {"kind": "page", "page": 8}]
        assert [citation["locator"] for citation in done["citations"]] == expected
        assert [row["locator"] for row in json.loads(llm.messages[-1][-1]["content"])["results"]] == expected

    def test_verifier_receives_trusted_location_and_ignores_invented_fields(self):
        locator = {"kind": "page", "page": 2}
        citation = Citation("S1", "manual.pdf", "Manual", "fact", locator=locator)
        llm = Script(
            LLMResult('{"claims":[{"claim":"fact","refs":["S1"]}]}'),
            LLMResult('{"results":[{"claim":"fact","verdict":"supported","locator":{"kind":"page","page":999}}]}'),
        )
        manifest = verify_claims(llm, "Fact [S1].", [citation])
        payload = json.loads(llm.messages[-1][-1]["content"])
        assert payload["evidence"]["S1"]["locator"] == locator
        assert manifest["supported_ratio"] == 1.0
        assert "locator" not in manifest["claims"][0]
        assert citation.locator == locator
