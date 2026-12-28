"""CRAG-style evidence grader: judges whether retrieved evidence supports answering.

Actions (Yan et al., 2024 — Corrective RAG):
  correct     -> strong evidence present; proceed
  ambiguous   -> some possibly-relevant evidence; proceed with caution
  incorrect   -> nothing relevant; the agent should change strategy

Two graders:
  heuristic (default, free): uses finite, normalized dense retrieval scores;
          BM25, RRF and arbitrary reranker scores are not comparable evidence.
  llm: one cheap LLM judgment over the concatenated snippets.

Also implements CRAG §4.4 knowledge-strip refinement: when a retrieval grades
"correct", chunks are split into sentence strips and only the query-relevant
strips are kept — fewer noise tokens reach the generator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any

from ..providers.llm import LLMProvider
from ..providers.reranker import Reranker, rerank_or_original
from ..types import RetrievedItem
from ..utils import get_logger, truncate

log = get_logger("lightstack.grader")

HINTS = {
    "correct": "",
    "ambiguous": (
        "EVIDENCE CHECK: ambiguous — results may be only partly relevant. "
        "Verify they actually answer the question before citing."
    ),
    "incorrect": (
        "EVIDENCE CHECK: insufficient — results look irrelevant. Try different "
        "keywords, another tool (graph_search, community_overview, sql_query), "
        "or tell the user what information is missing instead of guessing."
    ),
}

_LLM_JUDGE_PROMPT = """Rate how well the CONTEXT answers the QUESTION, 0-10.
0 = completely unrelated, 10 = directly and fully answers it.
Reply with ONLY the integer.

QUESTION: {question}

CONTEXT:
{context}"""

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class _Strip:
    """A sentence and its original position in the retrieved passage."""

    item_index: int
    sentence_index: int
    text: str


class EvidenceGrader:
    def __init__(
        self,
        grader: str = "heuristic",
        llm: LLMProvider | None = None,
        reranker: Reranker | None = None,
        upper: float = 0.5,
        lower: float = 0.2,
        min_items: int = 1,
    ):
        self.grader = grader
        self.llm = llm
        self.reranker = reranker
        self.upper = upper
        self.lower = lower
        self.min_items = min_items

    def grade(self, question: str, items: list[RetrievedItem]) -> dict[str, Any]:
        if not items or len(items) < self.min_items:
            return {"action": "incorrect", "score": 0.0, "hint": HINTS["incorrect"]}

        if self.grader == "llm" and self.llm is not None:
            return self._grade_llm(question, items)
        return self._grade_heuristic(items)

    def refine(self, question: str, items: list[RetrievedItem], max_strips: int = 12) -> list[RetrievedItem]:
        """CRAG §4.4 knowledge-strip refinement. Returns items rebuilt from only
        their query-relevant sentences; falls back to the input unchanged when
        no cross-encoder is available."""
        if (
            self.reranker is None
            or getattr(self.reranker, "name", None) == "none"
            or not items
            or max_strips <= 0
        ):
            return items
        strips: list[_Strip] = []
        for item_index, item in enumerate(items[:6]):
            # Limit the optional reranker work per item; source text is unchanged.
            selected = 0
            for sentence_index, sentence in enumerate(_SENTENCE_SPLIT.split(item.text)):
                sentence = sentence.strip()
                if len(sentence) > 30:
                    strips.append(_Strip(item_index, sentence_index, sentence))
                    selected += 1
                    if selected == 24:
                        break
        if len(strips) <= max_strips:
            return items
        ranked = rerank_or_original(self.reranker, question, strips)
        if ranked is strips:
            return items
        kept: dict[int, list[str]] = {}
        for strip in sorted(ranked[:max_strips], key=lambda s: (s.item_index, s.sentence_index)):
            kept.setdefault(strip.item_index, []).append(strip.text)
        return [
            replace(item, text=" … ".join(kept[index]))
            for index, item in enumerate(items)
            if index in kept
        ] or items

    # -- heuristic -----------------------------------------------------------
    def _grade_heuristic(self, items: list[RetrievedItem]) -> dict[str, Any]:
        # Ranking logits and BM25/RRF scores do not share the dense [0,1] scale.
        # Do not run a second model call or turn those scores into confidence.
        vec_scores = [
            item.score
            for item in items
            if item.origin == "vector" and isfinite(item.score) and 0.0 <= item.score <= 1.0
        ]
        if not vec_scores:
            return {"action": "ambiguous", "score": None, "hint": HINTS["ambiguous"]}
        top = max(vec_scores)

        if top >= self.upper:
            action = "correct"
        elif top < self.lower:
            action = "incorrect"
        else:
            action = "ambiguous"
        return {"action": action, "score": round(top, 4), "hint": HINTS[action]}

    # -- llm -----------------------------------------------------------------
    def _grade_llm(self, question: str, items: list[RetrievedItem]) -> dict[str, Any]:
        context = "\n\n".join(f"[{i.snippet(400)}]" for i in items[:6])
        try:
            result = self.llm.chat(
                [{"role": "user", "content": _LLM_JUDGE_PROMPT.format(question=question, context=truncate(context, 6000))}],
                temperature=0.0,
                max_tokens=8,
            )
            raw = (result.content or "").strip()
            if not re.fullmatch(r"(?:10|[0-9])", raw):
                return {"action": "ambiguous", "score": None, "hint": HINTS["ambiguous"]}
            score = int(raw) / 10.0
        except Exception as e:
            log.warning("llm grader unavailable (%s); falling back to ambiguous", type(e).__name__)
            return {"action": "ambiguous", "score": None, "hint": HINTS["ambiguous"]}
        if score >= 0.7:
            action = "correct"
        elif score < 0.3:
            action = "incorrect"
        else:
            action = "ambiguous"
        return {"action": action, "score": score, "hint": HINTS[action]}
