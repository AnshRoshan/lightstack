"""Golden-set retrieval metrics and optional citation-snippet grounding judge.

The judge checks only citation snippets returned with the answer, not the full
generation context. It is an uncalibrated proxy, not proof of correctness.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from rich.console import Console
from rich.table import Table

from ..provenance import normalize_locator
from ..retrieval.vector_rag import hybrid_search
from ..utils import get_logger

if TYPE_CHECKING:
    from ..service import LightStack

log = get_logger("lightstack.eval")
console = Console()

JUDGE_PROMPT = """Rate how well the CITED SNIPPETS support the ANSWER on 0-5
(5 = every claim supported by the snippets, 0 = contradicted or unsupported).
Only these snippets are available; this is not the full generation context.
Reply with ONLY one integer from 0 to 5.

CITED SNIPPETS:
{context}

ANSWER:
{answer}"""


def _load_golden(path: Path) -> list[dict[str, Any]]:
    """Read a golden set and reject malformed labels, never silently drop cases."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("cases")
    if not isinstance(data, list):
        raise ValueError("golden set must be a list or a mapping containing a cases list")
    cases = []
    for index, case in enumerate(data, 1):
        if not isinstance(case, dict):
            raise ValueError(f"case {index}: expected a mapping")
        question = case.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"case {index}: question must be a non-empty string")
        normalized = dict(case)
        normalized["question"] = question.strip()
        for field in ("expected_docs", "expected_keywords"):
            values = case.get(field, [])
            if not isinstance(values, list) or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ValueError(f"case {index}: {field} must be a list of non-empty strings")
            normalized[field] = [value.strip().casefold() for value in values]
        judge = case.get("judge", False)
        if not isinstance(judge, bool):
            raise ValueError(f"case {index}: judge must be true or false")
        normalized["judge"] = judge
        expected_locator = case.get("expected_locator")
        if expected_locator is not None:
            expected_locator = normalize_locator(expected_locator)
            if expected_locator is None:
                raise ValueError(f"case {index}: expected_locator must be a valid structured locator")
            if not normalized["expected_docs"]:
                raise ValueError(f"case {index}: expected_locator requires expected_docs")
        normalized["expected_locator"] = expected_locator
        cases.append(normalized)
    return cases


def _judge_score(content: str | None) -> int | None:
    """Accept only the requested 0-5 integer, never digits embedded in prose."""
    if not isinstance(content, str) or re.fullmatch(r"\s*[0-5]\s*", content) is None:
        return None
    return int(content.strip())


def run_eval(service: LightStack, golden_path: str | Path, k: int = 8) -> dict[str, Any]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("retrieval cutoff k must be a positive integer")
    cases = _load_golden(Path(golden_path))
    if not cases:
        raise ValueError(f"no eval cases found in {golden_path}")

    # Fail closed if the current embedder differs from the indexed profile.
    from ..pipeline import assert_embedding_profile

    if service.lexical is not None:
        service.lexical.validate_profile()
    assert_embedding_profile(service.root, service.cfg, service.embeddings)

    hits = 0
    mrr_sum = 0.0
    doc_cases = 0
    keyword_cases = 0
    keyword_passes = 0
    judge_requested = 0
    degraded_cases = 0
    locator_cases = 0
    locator_hits = 0
    locator_mrr_sum = 0.0
    locator_source_missing = 0
    locator_missing = 0
    faith_scores: list[int] = []
    rows: list[tuple[str, int | None, bool | None, str, int | None]] = []

    for case in cases:
        question = case["question"]
        expected_docs = case["expected_docs"]
        expected_keywords = case["expected_keywords"]
        expected_locator = case["expected_locator"]
        degraded = False

        def mark_degraded() -> None:
            nonlocal degraded
            degraded = True

        items = hybrid_search(
            service.embeddings, service.vector, service.lexical, question, top_k=k,
            reranker=service.reranker, on_degraded=mark_degraded,
            diverse_evidence=getattr(getattr(service.cfg, "agent", None), "diverse_evidence", False),
        )[:k]
        degraded_cases += int(degraded)

        rank = None
        if expected_docs:
            doc_cases += 1
            for i, item in enumerate(items, start=1):
                hay = f"{item.source} {item.title}".casefold()
                if any(expected in hay for expected in expected_docs):
                    rank = i
                    break
            if rank is not None:
                hits += 1
                mrr_sum += 1.0 / rank

        keyword_ok = None
        if expected_keywords:
            keyword_cases += 1
            joined = " ".join(item.text.casefold() for item in items)
            keyword_ok = all(keyword in joined for keyword in expected_keywords)
            keyword_passes += int(keyword_ok)

        locator_label = "-"
        if expected_locator is not None:
            locator_cases += 1
            source_candidates = [
                (i, normalize_locator(getattr(item, "locator", None)))
                for i, item in enumerate(items, start=1)
                if any(expected in f"{item.source} {item.title}".casefold() for expected in expected_docs)
            ]
            locator_rank = next(
                (i for i, locator in source_candidates if locator == expected_locator), None
            )
            if locator_rank is not None:
                locator_hits += 1
                locator_mrr_sum += 1 / locator_rank
                locator_label = f"rank {locator_rank}"
            elif not source_candidates:
                locator_source_missing += 1
                locator_label = "source missing"
            elif not any(loc is not None for _, loc in source_candidates):
                locator_missing += 1
                locator_label = "file-level only"
            else:
                locator_label = "wrong locator"

        faith = None
        if case["judge"]:
            judge_requested += 1
            try:
                # Judge only the citations returned by this uncached hybrid answer;
                # a separate retrieval can contain unrelated evidence.
                answer = service.query(question, mode="hybrid", top_k=k, use_cache=False)
                if answer.text.strip() and answer.citations:
                    context = "\n\n".join(
                        f"[{citation.ref_id}] {citation.snippet}" for citation in answer.citations[:6]
                        if citation.snippet.strip()
                    )
                    if context:
                        result = service.llm.chat(
                            [{"role": "user", "content": JUDGE_PROMPT.format(
                                context=context, answer=answer.text
                            )}],
                            temperature=0.0, max_tokens=8,
                        )
                        faith = _judge_score(result.content)
            except Exception as exc:
                log.warning("citation-snippet judge failed: %s", exc)
            if faith is not None:
                faith_scores.append(faith)
        rows.append((question, rank, keyword_ok, locator_label, faith))

    n = len(cases)
    report = {
        "cases": n,
        "retrieval_degraded_cases": degraded_cases,
        "retrieval_labeled_cases": doc_cases,
        "hit_rate": round(hits / doc_cases, 3) if doc_cases else None,
        "mrr": round(mrr_sum / doc_cases, 3) if doc_cases else None,
        "locator_labeled_cases": locator_cases,
        "locator_hit_rate": round(locator_hits / locator_cases, 3) if locator_cases else None,
        "locator_mrr": round(locator_mrr_sum / locator_cases, 3) if locator_cases else None,
        "locator_source_missing_cases": locator_source_missing,
        "locator_missing_cases": locator_missing,
        "locator_wrong_cases": locator_cases - locator_hits - locator_source_missing - locator_missing,
        "keyword_labeled_cases": keyword_cases,
        "keyword_pass_rate": round(keyword_passes / keyword_cases, 3) if keyword_cases else None,
        "judge_requested": judge_requested,
        "judge_scored": len(faith_scores),
        "judge_unscored": judge_requested - len(faith_scores),
        # Backward-compatible key; the score is a cited-snippet proxy, not full context.
        "faithfulness_avg": round(sum(faith_scores) / len(faith_scores), 2) if faith_scores else None,
    }

    table = Table(title=f"Eval - {n} cases @ k={k}")
    table.add_column("question", max_width=50, overflow="fold")
    table.add_column("first-good-rank")
    table.add_column("keywords")
    table.add_column("exact retrieval locator")
    table.add_column("cited-snippet judge (0-5)")
    for question, rank, keyword_ok, locator_label, faith in rows:
        keyword_label = "-" if keyword_ok is None else ("pass" if keyword_ok else "FAIL")
        table.add_row(
            question, str(rank) if rank else "-", keyword_label, locator_label,
            str(faith) if faith is not None else "-",
        )
    console.print(table)
    summary = Table(title="Summary (judge is a cited-snippet proxy)")
    summary.add_column("metric", style="bold")
    summary.add_column("value")
    for key, value in report.items():
        summary.add_row(key, str(value) if value is not None else "not scored")
    console.print(summary)
    return report
