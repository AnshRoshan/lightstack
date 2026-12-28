"""Offline agent authorization, evidence and verifier regressions."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import ClassVar
from unittest import TestCase
from unittest.mock import patch

from lightstack.agent.planner import decomposed_search
from lightstack.agent.query_intel import classify
from lightstack.agent.runner import AgentRunner
from lightstack.agent.tools import ToolContext, make_executor, validate_tool_args
from lightstack.agent.verifier import ground_answer, maybe_abstain, verify_claims
from lightstack.errors import ToolError
from lightstack.types import Citation, LLMResult, RetrievedItem, ToolCall


class Script:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.offers = []
        self.messages = []

    def chat(self, messages, tools=None, **kwargs):
        self.messages.append(messages.copy())
        self.offers.append([item["function"]["name"] for item in (tools or [])])
        return next(self.turns)

    def stream(self, messages, tools=None, **kwargs):
        turn = self.chat(messages, tools, **kwargs)
        if turn.content:
            yield SimpleNamespace(kind="text", text=turn.content)
        yield SimpleNamespace(kind="result", result=turn)


def call(name="search_chunks", /, ident="call_1", **args):
    return ToolCall(ident, name, args)


def lookup(query="known"):
    return LLMResult(tool_calls=[call(query=query)])


def fake_executor(ctx, seen, oversized=False):
    def execute(name, args):
        seen.append((name, args))
        ref = ctx.register(RetrievedItem(
            chunk_id="fixture", source="fixture.md", title="Fixture", text="Known evidence.",
        ))
        return "x" * 12001 if oversized else json.dumps([{"ref": ref, "text": "Known evidence."}])

    return execute


class TestAgentSafety(TestCase):
    def test_private_turn_text_and_tool_payloads_are_not_progress(self):
        private = LLMResult("provisional private text", [call(query="private query")])
        llm = Script(private, LLMResult("Known evidence [S1]."))
        seen = []
        with patch("lightstack.agent.runner.make_executor", side_effect=lambda ctx, **kw: fake_executor(ctx, seen)):
            events = list(AgentRunner(llm, ToolContext()).run("question", stream=True))
        assert [e["type"] for e in events] == ["start", "tool_start", "tool_end", "done"]
        assert "provisional private" not in json.dumps(events)
        assert "private query" not in json.dumps(events)
        assert "Known evidence" not in json.dumps(events[:-1])
        assert events[-1]["answer"] == "Known evidence [S1]."
        assert len(seen) == 1

    def test_unadvertised_and_final_turn_calls_never_execute(self):
        llm = Script(LLMResult(tool_calls=[call("sql_query", database="local", sql="SELECT 1")]), lookup())
        with patch("lightstack.agent.runner.make_executor") as executor:
            events = list(AgentRunner(llm, ToolContext(sql_catalog=object(), max_steps=2)).run(
                "question", mode="lexical", stream=False,
            ))
        executor.assert_not_called()
        assert llm.offers[-1] == []
        assert not any(e["type"] == "tool_start" for e in events)
        assert "none were available" in events[-1]["error"]
        assert events[-1]["answer"] == ""

    def test_invalid_batches_never_partially_execute(self):
        for batch in (
            [call(query="q", ident=f"call_{i}") for i in range(5)],
            [call(query="one"), call(query="two")],
        ):
            llm = Script(LLMResult(tool_calls=batch), LLMResult("uncited draft"))
            with patch("lightstack.agent.runner.make_executor") as executor:
                done = list(AgentRunner(llm, ToolContext(max_steps=2)).run("question", stream=False))[-1]
            executor.assert_not_called()
            assert done["abstained"] and "uncited draft" not in done["answer"]

    def test_current_literal_url_only_not_history_or_rewrite(self):
        anchored = "https://docs.example.org/approved"
        other = "https://other.example.org/wrong"
        llm = Script(
            LLMResult(tool_calls=[
                call("fetch_url", ident="old_url", url=other),
                call("fetch_url", ident="current_url", url=anchored),
            ]),
            LLMResult("Known evidence [S1]."),
        )
        seen = []
        with patch("lightstack.agent.runner.make_executor", side_effect=lambda ctx, **kw: fake_executor(ctx, seen)):
            done = list(AgentRunner(llm, ToolContext()).run(
                f"Read {anchored}", history=[{"role": "user", "content": f"Read {other}"}],
                search_query=f"Retrieve {other}", stream=False,
            ))[-1]
        assert "fetch_url" in llm.offers[0]
        assert seen == [("fetch_url", {"url": anchored})]
        assert not done["abstained"]
        unanchored = Script(LLMResult(tool_calls=[call("fetch_url", url=other)]), LLMResult("draft"))
        with patch("lightstack.agent.runner.make_executor") as executor:
            list(AgentRunner(unanchored, ToolContext()).run("question", search_query=other, stream=False))
        executor.assert_not_called()
        assert "fetch_url" not in unanchored.offers[0]

    def test_executor_refuses_fetch_before_dependency_import(self):
        execute = make_executor(ToolContext())
        result = execute("fetch_url", {"url": "https://docs.example.org/fixture"})
        assert "not authorized" in json.loads(result)["error"]

    def test_top_k_and_input_types_are_bounded(self):
        assert validate_tool_args("search_chunks", {"query": "q", "top_k": 25}, 5) == {"query": "q", "top_k": 5}
        for invalid in (True, 0, -1, 51, 4.0, "4"):
            assert validate_tool_args("search_chunks", {"query": "q", "top_k": invalid}, 5) is None
        assert validate_tool_args("search_chunks", {"query": "x" * 2049}, 5) is None
        assert validate_tool_args("search_chunks", {"query": "q", "unknown": "x"}, 5) is None

    def test_reused_context_never_reuses_old_citations(self):
        ctx = ToolContext()
        with patch("lightstack.agent.runner.make_executor", side_effect=lambda cur, **kw: fake_executor(cur, [])):
            first = AgentRunner(Script(lookup(), LLMResult("Known evidence [S1].")), ctx)
            assert not list(first.run("first?", stream=False))[-1]["abstained"]
        done = list(AgentRunner(Script(LLMResult("Old evidence [S1].")), ctx).run("second?", stream=False))[-1]
        assert done["abstained"] and done["citations"] == []
        assert "Old evidence" not in done["answer"]

    def test_unseen_oversized_result_has_no_citation(self):
        llm = Script(lookup(), LLMResult("Unseen evidence [S1]."))
        with patch("lightstack.agent.runner.make_executor", side_effect=lambda ctx, **kw: fake_executor(ctx, [], True)):
            events = list(AgentRunner(llm, ToolContext()).run("question", stream=False))
        assert events[-1]["abstained"] and events[-1]["citations"] == []
        assert events[-2]["status"] == "failed"

    def test_unterminated_stream_does_not_expose_partial_answer(self):
        class BrokenStream:
            def stream(self, *args, **kwargs):
                yield SimpleNamespace(kind="text", text="Partial unverified claim [S1].")

        events = list(AgentRunner(BrokenStream(), ToolContext()).run("question"))
        assert events[-1]["error"] and events[-1]["answer"] == ""
        assert "Partial unverified" not in json.dumps(events)

    def test_conversational_branch_cannot_execute_tools(self):
        llm = Script(LLMResult(tool_calls=[call("fetch_url", url="https://docs.example.org/")]))
        with patch("lightstack.agent.runner.make_executor") as executor:
            done = list(AgentRunner(llm, ToolContext()).run(
                "hello https://docs.example.org/", stream=False, conversational=True,
            ))[-1]
        executor.assert_not_called()
        assert llm.offers == [[]] and done["error"]

    def test_schema_metadata_is_lazy_scoped_and_citable(self):
        seen = []

        def describe(name):
            seen.append(name)
            return 'DATABASE fixture: "items quoted"("item id" INTEGER)'

        catalog = SimpleNamespace(
            databases={"fixture": "never expose this connection string"}, schema_digest=describe,
        )
        llm = Script(
            LLMResult(tool_calls=[call("describe_database", database="fixture")]),
            LLMResult('The table is "items quoted" [S1].'),
        )
        stream = AgentRunner(llm, ToolContext(sql_catalog=catalog)).run("what tables?", mode="sql")
        assert next(stream)["type"] == "start" and seen == []
        done = list(stream)[-1]
        assert seen == ["fixture"]
        assert done["citations"][0]["source"] == "database:fixture/schema"
        assert '"item id"' in done["citations"][0]["snippet"]
        assert "connection string" not in json.dumps(done)

    def test_sql_result_gets_exact_distinct_evidence(self):
        catalog = SimpleNamespace(query=lambda database, sql: f"{database} fixture count: 7")
        ctx = ToolContext(sql_catalog=catalog)
        llm = Script(
            LLMResult(tool_calls=[
                call("sql_query", ident="first", database="fixtures", sql="SELECT 7"),
                call("sql_query", ident="second", database="fixtures", sql="SELECT 1+6"),
            ]),
            LLMResult("The count is 7 [S1][S2]."),
        )
        done = list(AgentRunner(llm, ctx).run("count fixtures", mode="sql", stream=False))[-1]
        assert [c["ref_id"] for c in done["citations"]] == ["S1", "S2"]
        assert all(c["source"] == "database:fixtures" and "count: 7" in c["snippet"] for c in done["citations"])
        assert "SELECT" not in json.dumps(done)

    def test_recall_tool_fails_closed_and_filters_returned_session(self):
        seen = []

        def search(query, top_k, *, session):
            seen.append(session)
            return [
                {"session": "other", "answer": "not mine", "question": "q", "similarity": 1.0},
                {"session": "mine", "answer": "mine", "question": "q", "similarity": 0.8},
            ]

        ctx = ToolContext(recall_store=SimpleNamespace(search=search))
        execute = make_executor(ctx)
        assert "error" in json.loads(execute("recall_memory", {"query": "q"}))
        assert seen == []
        ctx.recall_session = "mine"
        hits = json.loads(execute("recall_memory", {"query": "q"}))
        assert seen == ["mine"]
        assert hits == [{"answer": "mine", "question": "q", "similarity": 0.8}]

    def test_refined_evidence_preserves_origin_and_exact_snippet(self):
        ctx = ToolContext()
        seen = []

        def grade(query, items):
            seen.extend(item.origin for item in items)
            return {"action": "correct"}

        ctx.grader = SimpleNamespace(
            grade=grade, refine=lambda query, items: [replace(items[0], text="Retained statement.")]
        )

        def factory(cur, **kwargs):
            def retrieve(name, args):
                ref = cur.register(RetrievedItem(source="fixture.md", text="Discarded and retained."))
                return json.dumps([{"ref": ref, "origin": "vector", "text": "Discarded and retained."}])

            return retrieve

        llm = Script(LLMResult(tool_calls=[call("semantic_search", query="q")]), LLMResult("Known [S1]."))
        with patch("lightstack.agent.runner.make_executor", side_effect=factory):
            done = list(AgentRunner(llm, ctx).run("q", stream=False))[-1]
        assert seen == ["vector"]
        assert done["citations"][0]["snippet"] == "Retained statement."

    def test_decomposition_keeps_successful_probe_but_not_all_failed(self):
        planned = LLMResult('{"sub_queries":["working", "unavailable"]}')
        item = RetrievedItem(chunk_id="c1", text="evidence")

        def search(*args, **kwargs):
            if args[3] == "working":
                return [item]
            raise RuntimeError("synthetic unavailable")

        degraded = []
        with patch("lightstack.agent.planner.hybrid_search", side_effect=search):
            used, hits = decomposed_search(
                Script(planned), None, None, None, "compare", on_degraded=lambda: degraded.append(True),
            )
        assert used == ["working"] and hits == [item] and degraded == [True]
        with patch("lightstack.agent.planner.hybrid_search", side_effect=RuntimeError):
            with self.assertRaises(ToolError):
                decomposed_search(Script(planned), None, None, None, "compare")


class TestClassificationOutput(TestCase):
    def test_only_declared_types_and_fields_can_reach_route_events(self):
        payload = {
            "intent": {"hidden": "private"}, "complexity": "simple", "ambiguity": "none",
            "needs_clarification": "false", "clarifying_question": "not authorized",
            "suggested_mode": "sql", "top_k": True, "provider_diagnostic": "private payload",
        }
        out = classify(Script(LLMResult(json.dumps(payload))), "find the evidence")
        assert out == {
            "intent": "factual", "complexity": "simple", "ambiguity": "none",
            "needs_clarification": False, "clarifying_question": None, "suggested_mode": "hybrid", "top_k": 5,
        }

    def test_actual_bool_and_bounded_question_are_projected(self):
        payload = {
            "intent": "factual", "needs_clarification": True, "clarifying_question": " Which document? ",
            "suggested_mode": "lexical", "top_k": 45,
        }
        out = classify(Script(LLMResult(json.dumps(payload))), "which policy?")
        assert out["needs_clarification"] and out["clarifying_question"] == "Which document?"
        assert out["top_k"] == 20 and out["suggested_mode"] == "lexical"


class TestVerificationIntegrity(TestCase):
    sources: ClassVar[list[Citation]] = [Citation("S1", "first.md", "First", "Source one."), Citation("S2", "second.md", "Second", "Source two.")]

    def test_unknown_reference_never_passes(self):
        valid, refs, abstained = ground_answer("Fact [S1].", self.sources)
        assert valid == "Fact [S1]." and not abstained and [c.ref_id for c in refs] == ["S1"]
        invalid, _, abstained = ground_answer("False reference [S1][S999].", self.sources)
        assert abstained and "False reference" not in invalid

    def test_uncited_and_unjudged_claims_are_counted(self):
        claims = {"claims": [
            {"claim": "One.", "refs": ["S1"]}, {"claim": "Two.", "refs": ["S2"]},
            {"claim": "Three.", "refs": []}, {"claim": "Four.", "refs": ["S3"]},
        ]}
        verdicts = {"results": [
            {"claim": "One.", "verdict": "supported"}, {"claim": "Three.", "verdict": "supported"},
            {"claim": "Four.", "verdict": "supported"},
        ]}
        answer = "One [S1]. Two [S2]. Three. Four."
        verifier = Script(LLMResult(json.dumps(claims)), LLMResult(json.dumps(verdicts)), LLMResult('{"results":[]}'))
        manifest = verify_claims(verifier, answer, self.sources)
        assert manifest["supported_ratio"] == 0.25
        assert [c["verdict"] for c in manifest["claims"]] == ["supported", "unverified", "unsupported", "unsupported"]
        assert maybe_abstain(answer, manifest, 0.5)[1]
        assert [set(json.loads(turn[-1]["content"])["evidence"]) for turn in verifier.messages[1:]] == [{"S1"}, {"S2"}]

    def test_duplicate_verdict_never_counts_as_supported(self):
        llm = Script(
            LLMResult('{"claims":[{"claim":"One.","refs":["S1"]}]}'),
            LLMResult('{"results":[{"claim":"One.","verdict":"supported"},{"claim":"One.","verdict":"unsupported"}]}'),
        )
        manifest = verify_claims(llm, "One [S1].", self.sources)
        assert manifest["claims"][0]["verdict"] == "unverified"
        assert manifest["supported_ratio"] == 0.0

    def test_truncated_claim_extraction_withholds(self):
        result = LLMResult('{"claims":[{"claim":"Incomplete","refs":["S1"]}]}', finish_reason="length")
        manifest = verify_claims(Script(result), "Candidate [S1].", self.sources)
        assert manifest["status"] == "unavailable"
        assert maybe_abstain("Candidate [S1].", manifest, 0.5)[1]
