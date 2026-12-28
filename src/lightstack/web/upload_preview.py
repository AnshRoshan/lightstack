"""Bounded dry-run of the same local parsing and chunking used for upload indexing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from secrets import compare_digest

from ..config import AppConfig
from ..ingestion.chunker import chunk_document
from ..pipeline import _document_content_hash, _native_extraction, _partial_extraction
from ..provenance import normalize_locator
from ..stores.lexical import TABLE_PROFILE
from ..types import Chunk, Document
from ..utils import sha1, tokenizer_profile
from .upload_staging import StagedUpload, UploadError

MAX_PREVIEW_FILE_BYTES = 8 * 1024 * 1024
MAX_PREVIEW_TEXT_CHARS = 512 * 1024
MAX_PREVIEW_CHUNKS = 4096
MAX_PREVIEW_SEGMENTS = 4096
MAX_PREVIEW_SAMPLES = 8
MAX_SAMPLE_CHARS = 240


def parse_upload_document(path: Path, source: str, cfg: AppConfig) -> Document:
    """Use exact upload parser policy and virtual source identity; no model/index."""
    if not cfg.runtime.offline:
        raise UploadError(409, "Staged document parsing requires offline runtime policy.")
    from ..ingestion.parsers import parse_file

    kwargs = {"offline": True}
    ocr = cfg.ocr.options()
    if ocr is not None:
        kwargs["ocr_options"] = ocr
    if cfg.index.lexical_profile == TABLE_PROFILE:
        kwargs["table_headers"] = True
    doc = parse_file(path, **kwargs)
    doc.id, doc.source = "d" + sha1(source)[:20], source
    return doc


def preview_profile_binding(upload: StagedUpload, cfg: AppConfig) -> str:
    """Bind the exact staged bytes, lease token, and current parse/chunk profile."""
    payload = {
        "version": 1, "upload_id": upload.token, "bytes": upload.size,
        "digest": upload.digest, "filename": upload.filename,
        "offline": cfg.runtime.offline, "ocr": cfg.ocr.model_dump(mode="json"),
        "chunking": cfg.chunking.model_dump(mode="json"),
        "lexical_profile": cfg.index.lexical_profile, "tokenizer": tokenizer_profile(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _check_limits(upload: StagedUpload, cfg: AppConfig) -> None:
    if not cfg.runtime.offline:
        raise UploadError(409, "Preview requires offline runtime policy.")
    if upload.size > MAX_PREVIEW_FILE_BYTES:
        raise UploadError(413, "This file exceeds the preview size limit; indexing remains a separate action.")
    if not 32 <= cfg.chunking.size <= 8192 or not 0 <= cfg.chunking.overlap < cfg.chunking.size:
        raise UploadError(422, "The configured chunking limits are unsupported for bounded preview.")


def _bounded_chunks(doc: Document, cfg: AppConfig) -> tuple[list[Chunk], int]:
    characters = sum(len(segment.text) for segment in doc.segments) if doc.segments else len(doc.text)
    if (
        characters > MAX_PREVIEW_TEXT_CHARS or len(doc.text) > MAX_PREVIEW_TEXT_CHARS
        or len(doc.segments) > MAX_PREVIEW_SEGMENTS
    ):
        raise UploadError(413, "Extracted document exceeds the preview text or segment limit.")
    chunks = chunk_document(doc, cfg.chunking)
    if len(chunks) > MAX_PREVIEW_CHUNKS:
        raise UploadError(413, "This document exceeds the preview chunk count limit.")
    return chunks, characters


def _receipt(profile: str, doc: Document, chunks: list[Chunk]) -> str:
    """Bind the actual parsed content, provenance and complete selected chunk plan."""
    digest = hashlib.sha256()

    def add(value):
        data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    add([
        profile, doc.id, doc.source, doc.title, _document_content_hash(doc),
        _native_extraction(doc), _coverage(doc),
    ])
    for chunk in chunks:
        add([
            chunk.id, chunk.ordinal, chunk.text, chunk.context, chunk.n_tokens,
            normalize_locator(chunk.metadata.get("locator")),
        ])
    return digest.hexdigest()


def validate_preview_binding(upload: StagedUpload, cfg: AppConfig, doc: Document, expected: str) -> None:
    """Check an optional receipt before indexing the already parsed exact document."""
    try:
        _check_limits(upload, cfg)
        profile = preview_profile_binding(upload, cfg)
        chunks, _ = _bounded_chunks(doc, cfg)
        current = _receipt(profile, doc, chunks)
        if (
            preview_profile_binding(upload, cfg) != profile
            or not isinstance(expected, str) or not compare_digest(current, expected)
        ):
            raise ValueError("preview mismatch")
    except Exception as exc:
        raise UploadError(409, "The staged preview no longer matches the current extraction or profile; request preview again.") from exc


def _coverage(doc: Document) -> dict:
    extraction = _native_extraction(doc)
    if extraction is None:
        return {"known_partial": None, "method": None}
    result = {"known_partial": _partial_extraction(extraction), "method": extraction["method"]}
    for field in ("page_count", "slide_count", "unlocated_sections"):
        if field in extraction:
            result[field] = extraction[field]
    for field in (
        "textless_pages", "textless_slides", "ocr_attempted_pages", "ocr_recovered_pages",
        "ocr_empty_pages", "ocr_failed_pages", "ocr_omitted_pages",
    ):
        if field in extraction:
            result[field] = len(extraction[field])
    if extraction.get("unsupported_content"):
        result["unsupported_content"] = extraction["unsupported_content"]
    if "ocr_performed" in extraction:
        result["ocr_performed"] = extraction["ocr_performed"]
    return result


def preview_staged_upload(upload: StagedUpload, cfg: AppConfig) -> dict:
    """Preview a trusted claimed upload without a provider, index, or durable output."""
    _check_limits(upload, cfg)
    profile = preview_profile_binding(upload, cfg)
    try:
        doc = parse_upload_document(upload.path, upload.source, cfg)
        chunks, characters = _bounded_chunks(doc, cfg)
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError(422, "This staged file could not be parsed and chunked for preview.") from exc
    if preview_profile_binding(upload, cfg) != profile:
        raise UploadError(409, "The parse or chunking profile changed; request preview again.")
    binding = _receipt(profile, doc, chunks)
    observed = {
        json.dumps(loc, sort_keys=True)
        for segment in doc.segments if segment.text.strip() and (loc := normalize_locator(segment.locator)) is not None
    }
    located = 0
    samples = []
    for chunk in chunks:
        loc = normalize_locator(chunk.metadata.get("locator"))
        if loc is not None and json.dumps(loc, sort_keys=True) not in observed:
            loc = None
        located += loc is not None
        if len(samples) < MAX_PREVIEW_SAMPLES:
            samples.append({
                "ordinal": chunk.ordinal, "tokens": chunk.n_tokens, "characters": len(chunk.text),
                "locator": loc, "excerpt": chunk.text[:MAX_SAMPLE_CHARS],
                "excerpt_truncated": len(chunk.text) > MAX_SAMPLE_CHARS,
            })
    return {
        **upload.public(), "preview_binding": binding, "indexed": False,
        "scope": "parse-and-chunk-only", "source_characters": characters,
        "observed_segments": len(doc.segments), "chunks": len(chunks),
        "located_chunks": located, "unlocated_chunks": len(chunks) - located,
        "chunk_tokens": sum(chunk.n_tokens for chunk in chunks),
        "coverage": _coverage(doc), "samples": samples, "sample_count": len(samples),
    }
