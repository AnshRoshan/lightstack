"""LLM-based entity/relation extraction from chunks (GraphRAG indexing stage)."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict

from ..errors import ProviderError
from ..types import Chunk, ChunkExtraction, ExtractedEntity, ExtractedRelation
from ..utils import get_logger, sha1, truncate

log = get_logger("lightstack.graphrag.extract")

VALID_TYPES = {"person", "organization", "place", "event", "concept", "technology", "product", "date", "metric", "other"}

PROMPT = """Extract entities and relationships from the text below for a knowledge graph.

Rules:
- entities: 3-12 items. name is the canonical short name. type must be one of: {types}.
- relationships: 2-15 items connecting ONLY the extracted entities, using source/target names exactly as extracted.
- descriptions: one factual sentence each, grounded in the text.
- If no entities or relationships are grounded in the text, use empty arrays. Never invent evidence to meet a count.
- Reply with ONLY a JSON object, no markdown fences:

{{"entities": [{{"name": "...", "type": "...", "description": "..."}}],
  "relationships": [{{"source": "...", "target": "...", "relation": "verb_phrase", "description": "..."}}]}}

TITLE: {title}
TEXT:
{text}"""


def _parse_json_loose(raw: str) -> dict | None:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None


def _normalize(data: dict) -> ChunkExtraction:
    out = ChunkExtraction()
    seen_names: set[str] = set()
    for e in data.get("entities", [])[:20]:
        if not isinstance(e, dict):
            continue
        raw_name = e.get("name")
        if not isinstance(raw_name, str):
            continue
        name = raw_name.strip()
        if not name or len(name) > 120:
            continue
        etype = str(e.get("type", "other")).strip().lower()
        if etype not in VALID_TYPES:
            etype = "other"
        seen_names.add(name.lower())
        out.entities.append(
            ExtractedEntity(name=name, type=etype, description=str(e.get("description", "")).strip())
        )
    for r in data.get("relationships", [])[:25]:
        if not isinstance(r, dict):
            continue
        raw_src, raw_dst = r.get("source"), r.get("target")
        if not isinstance(raw_src, str) or not isinstance(raw_dst, str):
            continue
        src, dst = raw_src.strip(), raw_dst.strip()
        if not src or not dst or src.lower() not in seen_names or dst.lower() not in seen_names:
            continue
        if src.lower() == dst.lower():
            continue
        relation = r.get("relation", "related_to")
        if not isinstance(relation, str) or not relation.strip():
            continue
        out.relationships.append(
            ExtractedRelation(
                source=src,
                target=dst,
                relation=relation.strip()[:80],
                description=str(r.get("description", "")).strip(),
            )
        )
    return out


def _prompt(chunk: Chunk) -> str:
    return PROMPT.format(
        types=", ".join(sorted(VALID_TYPES)),
        title=chunk.metadata.get("title", ""),
        text=truncate(chunk.text, 6000),
    )


def _read_extraction(raw: str) -> ChunkExtraction | None:
    """An empty graph is valid; an absent/malformed extraction is not evidence."""
    if not isinstance(raw, str):
        return None
    data = _parse_json_loose(raw)
    if not isinstance(data, dict):
        return None
    if not all(isinstance(data.get(k), list) for k in ("entities", "relationships")):
        return None
    ext = _normalize(data)
    # A nonempty list that yielded no usable entries is not a verified
    # empty list. Retry rather than finishing the document with missing evidence.
    if (data["entities"] and not ext.entities) or (data["relationships"] and not ext.relationships):
        return None
    return ext


def _request_extraction(llm, chunk: Chunk) -> ChunkExtraction | None:
    try:
        response = llm.chat(
            [{"role": "user", "content": _prompt(chunk)}], temperature=0.0, max_tokens=1500
        )
        if getattr(response, "finish_reason", "stop") != "stop" or getattr(response, "tool_calls", None):
            return None
        return _read_extraction(response.content or "")
    except Exception as exc:
        log.warning("extraction unavailable for chunk %s (%s)", chunk.id, type(exc).__name__)
        return None


def extract_from_chunk(llm, chunk: Chunk) -> ChunkExtraction:
    return _request_extraction(llm, chunk) or ChunkExtraction()


def extraction_key(chunk: Chunk, model_name: str) -> str:
    # Version the normalization contract as well as the exact provider input. Chunk IDs
    # and text prefixes do not identify the evidence seen by the model.
    return sha1(json.dumps(["graph-extraction/v3", model_name, _prompt(chunk)], ensure_ascii=False))


def extract_chunks(
    llm, chunks: list[Chunk], cache=None, workers: int = 3, model_name: str = "?",
    *, require_complete: bool = False,
) -> list[ChunkExtraction]:
    results: list[ChunkExtraction | None] = [None] * len(chunks)
    # Identical prompts can share work when caching is requested, even within one batch.
    pending: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        key = extraction_key(chunk, model_name) if cache is not None else str(i)
        if key not in pending and cache is not None:
            raw = cache.cache_get(key)
            if raw:
                ext = _read_extraction(raw)
                if ext is not None:
                    results[i] = ext
                    continue
        pending.setdefault(key, []).append(i)

    def run(group: tuple[str, list[int]]) -> tuple[str, list[int], ChunkExtraction | None]:
        key, positions = group
        return key, positions, _request_extraction(llm, chunks[positions[0]])

    if pending:
        log.info("extracting %d distinct prompts (%d workers)", len(pending), workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, positions, ext in pool.map(run, pending.items()):
                if ext is None:
                    continue  # fail soft for this run, but retry next time
                if cache is not None:
                    cache.cache_put(key, json.dumps(asdict(ext), ensure_ascii=False))
                for index, j in enumerate(positions):
                    results[j] = deepcopy(ext) if index else ext
    if require_complete and any(ext is None for ext in results):
        raise ProviderError("graph extraction incomplete; retry indexing before using graph evidence")
    return [ext if ext is not None else ChunkExtraction() for ext in results]
