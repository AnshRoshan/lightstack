"""Structure-aware chunking: heading paths, code fences, token budgets, overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import ChunkingConfig
from ..provenance import normalize_locator
from ..types import Chunk, Document
from ..utils import chunk_id, get_logger, token_count

log = get_logger("lightstack.chunk")

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(slots=True)
class Block:
    text: str
    heading: str


def split_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    headings: dict[int, str] = {}
    fence: str | None = None
    para: list[str] = []
    cur_heading = ""

    def flush_para():
        nonlocal para
        joined = "\n".join(para).strip()
        if joined:
            blocks.append(Block(text=joined, heading=cur_heading))
        para = []

    for line in text.splitlines():
        stripped = line.strip()
        marker = _FENCE.match(line)
        if fence:
            para.append(line)
            if marker:
                run, rest = marker.groups()
                if run[0] == fence[0] and len(run) >= len(fence) and not rest.strip():
                    fence = None
                    flush_para()
            continue
        if marker:
            flush_para()
            fence = marker.group(1)
            para.append(line)
            continue
        m = _HEADING.match(stripped)
        if m:
            flush_para()
            level = len(m.group(1))
            headings[level] = m.group(2).strip()
            for deeper in [k for k in headings if k > level]:
                del headings[deeper]
            cur_heading = " > ".join(headings[k] for k in sorted(headings))
            continue
        if not stripped:
            flush_para()
            continue
        para.append(line)
    flush_para()
    return blocks


def _fit_prefix(text: str, fits, window: int) -> int:
    """Return a bounded prefix satisfying the actual tokenizer predicate."""
    hi = min(len(text), window)
    if fits(text[:hi]):
        return hi
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(text[:mid]):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _hard_split(
    text: str, max_tokens: int, overlap_tokens: int, prefix: str = ""
) -> list[str]:
    """Split long unbroken text and code without changing or dropping characters."""
    def fits(body: str) -> bool:
        return token_count(f"{prefix}\n{body}" if prefix else body) <= max_tokens

    parts: list[str] = []
    cursor = 0
    window = max_tokens * 16
    while cursor < len(text):
        # Bound work per chunk even for large punctuation-free blocks.
        end = cursor + _fit_prefix(text[cursor : cursor + window], fits, window)
        if end == cursor:
            raise ValueError("chunk size is too small to store the source text")
        if end < len(text):
            # Prefer a reasonable whitespace/line boundary, but never depend on it.
            floor = cursor + (end - cursor) // 2
            boundary = max(text.rfind("\n", floor, end), text.rfind(" ", floor, end))
            if boundary > cursor and fits(text[cursor : boundary + 1]):
                end = boundary + 1
        parts.append(text[cursor:end])
        if end == len(text):
            break
        next_cursor = end
        if overlap_tokens:
            # Walk only a small suffix, and guarantee progress even if the
            # entire current window fits within the configured overlap.
            floor = cursor + max(1, (end - cursor) // 2)
            suffix = text[max(floor, end - overlap_tokens * 16) : end]
            keep = _fit_prefix(
                suffix[::-1], lambda rev: token_count(rev[::-1]) <= overlap_tokens, len(suffix)
            )
            next_cursor = end - keep
            # Overlap is best-effort: it must leave room for fresh source text.
            if next_cursor < end and not fits(text[next_cursor : end + 1]):
                next_cursor = end
        cursor = next_cursor
    return parts


def chunk_document(doc: Document, cfg: ChunkingConfig) -> list[Chunk]:
    if cfg.size <= 0 or cfg.overlap < 0 or cfg.overlap >= cfg.size or cfg.min_size < 0:
        raise ValueError("chunk size must be positive and overlap must be smaller than size")
    chunks: list[Chunk] = []
    if doc.segments:
        # A parser-observed physical segment is independent of every other
        # segment. Even short chunks may not merge across that boundary.
        for segment in doc.segments:
            locator = normalize_locator(segment.locator)
            chunks.extend(
                _chunk_blocks(
                    doc, cfg, [Block(text=segment.text, heading="")], locator, len(chunks)
                )
            )
    else:
        chunks = _chunk_blocks(doc, cfg, split_blocks(doc.text), None, 0)
    log.debug("chunked %s into %d chunks", doc.source, len(chunks))
    return chunks


def _chunk_blocks(
    doc: Document,
    cfg: ChunkingConfig,
    blocks: list[Block],
    locator: dict | None,
    start_ordinal: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    prefixes: dict[str, str] = {}

    def context(heading: str) -> str:
        if heading not in prefixes:
            label = f"[{doc.title} > {heading}]" if heading else f"[{doc.title}]"
            budget = cfg.size // 4
            length = _fit_prefix(label, lambda text: token_count(text) <= budget, cfg.size * 4)
            prefixes[heading] = label[:length]
        return prefixes[heading]

    def measure(body: str, heading: str) -> int:
        prefix = context(heading)
        return token_count(f"{prefix}\n{body}" if prefix else body)

    def emit(body: str, heading: str):
        body = body.strip()
        if not body:
            return
        tokens = measure(body, heading)
        if tokens > cfg.size:
            # Stripping whitespace can change token boundaries. Re-split based
            # on the actual body instead of emitting an oversized chunk.
            for piece in _hard_split(body, cfg.size, 0, context(heading)):
                if piece.strip() and measure(piece.strip(), heading) > cfg.size:
                    raise ValueError("chunk cannot fit the configured token budget")
                emit(piece, heading)
            return
        prev = chunks[-1] if chunks else None
        if prev is not None and tokens < cfg.min_size and prev.metadata["heading"] == heading:
            combined = f"{prev.text}\n\n{body}"
            if measure(combined, heading) <= cfg.size:
                prev.text = combined
                prev.n_tokens = measure(combined, heading)
                prev.id = chunk_id(prev.doc_id, prev.ordinal, prev.text)
                return
        ordinal = start_ordinal + len(chunks)
        # Unlocated/legacy inputs must not gain a precision claim from
        # generic document metadata. Only validated parser segments carry it.
        metadata = {key: value for key, value in doc.metadata.items() if key != "locator"}
        metadata.update(source=doc.source, title=doc.title, heading=heading)
        if locator is not None:
            metadata["locator"] = dict(locator)
        chunks.append(
            Chunk(
                id=chunk_id(doc.id, ordinal, body),
                doc_id=doc.id,
                ordinal=ordinal,
                text=body,
                context=context(heading),
                metadata=metadata,
                n_tokens=tokens,
            )
        )

    buf: list[str] = []
    buf_heading = ""
    for block in blocks:
        if buf and block.heading != buf_heading:
            emit("\n\n".join(buf), buf_heading)
            buf = []
        if measure(block.text, block.heading) > cfg.size:
            if buf:
                emit("\n\n".join(buf), buf_heading)
                buf = []
            for piece in _hard_split(block.text, cfg.size, cfg.overlap, context(block.heading)):
                emit(piece, block.heading)
            continue
        if buf and measure("\n\n".join([*buf, block.text]), block.heading) > cfg.size:
            emit("\n\n".join(buf), buf_heading)
            tail: list[str] = []
            for prev in reversed(buf):
                candidate = [prev, *tail]
                if (
                    token_count("\n\n".join(candidate)) > cfg.overlap
                    or measure("\n\n".join([*candidate, block.text]), block.heading) > cfg.size
                ):
                    break
                tail = candidate
            buf = tail
        if not buf:
            buf_heading = block.heading
        buf.append(block.text)
    if buf:
        emit("\n\n".join(buf), buf_heading)
    return chunks
