"""Ingestion pipeline: parse → chunk → enrich → embed → index (lexical+vector) → graph."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .cache import mark_corpus_revision
from .config import AppConfig
from .errors import LightStackError, ProviderError
from .graphrag.communities import build_communities
from .graphrag.extract import extract_chunks
from .ingestion.chunker import chunk_document
from .ingestion.crawler import crawl as _crawl
from .ingestion.enricher import Enricher
from .ingestion.parsers import MAX_PDF_PAGES, collect_files, parse_file
from .provenance import normalize_locator
from .providers.embeddings import EmbeddingProvider, embed_for, role_space
from .providers.llm import LLMProvider
from .source_reconciliation import SourceByteReceipt, receipt_from_metadata
from .stores.graph.base import GraphStore
from .stores.lexical import LEGACY_PROFILE, TABLE_PROFILE, LexicalStore
from .stores.vector import VectorStore
from .types import Document
from .utils import get_logger, load_jsonl, new_doc_id, now_iso, sha1, tokenizer_profile
from .writer_journal import (
    WriterRecoveryRequired,
    encode_writer_manifest,
    load_writer_manifest,
    require_ready_writer_manifest,
    require_writer_capacity,
)

log = get_logger("lightstack.pipeline")

_LEXICAL_PAGE_CHARS = 100_000
_PARTIAL_PDF_WARNING = "PDF pages without native text were not indexed; OCR was not performed."
_PARTIAL_OFFICE_WARNING = "Some Office content or slides could not be extracted as native text; OCR was not performed."
_OFFICE_WARNINGS = frozenset({
    "drawings-or-embedded-objects", "revision-or-structured-content", "dynamic-fields",
    "notes-comments-or-headers", "equations", "alternate-content", "spanned-cell-content",
    "non-text-slide-shapes", "notes-or-comments",
})


def _native_pdf_coverage(count: object, textless: object, ocr: object) -> dict | None:
    if ocr is not False or type(count) is not int or not 1 <= count <= MAX_PDF_PAGES:
        return None
    if not isinstance(textless, list) or len(textless) > count or any(
        type(page) is not int or not 1 <= page <= count for page in textless
    ):
        return None
    if len(set(textless)) != len(textless):
        return None
    return {
        "method": "pdf-native",
        "page_count": count,
        "textless_pages": sorted(textless),
        "ocr_performed": False,
    }


_OCR_STATUS_FIELDS = (
    "native_textless_pages", "textless_pages", "ocr_attempted_pages", "ocr_recovered_pages",
    "ocr_empty_pages", "ocr_failed_pages", "ocr_omitted_pages",
)
_OCR_REASONS = {
    "ocr_omissions": {"page-limit", "time-limit", "invalid-page-dimensions", "pixel-limit", "local-artifact-unavailable"},
    "ocr_failures": {"render-format", "render-error", "time-limit", "engine-error", "output-limit", "invalid-output"},
}


def _ocr_pdf_coverage(meta: dict) -> dict | None:
    count = meta.get("page_count")
    if type(count) is not int or not 1 <= count <= MAX_PDF_PAGES or type(meta.get("ocr_performed")) is not bool:
        return None
    groups: dict[str, set[int]] = {}
    for key in _OCR_STATUS_FIELDS:
        pages = meta.get(key)
        if (
            not isinstance(pages, list) or len(pages) > count
            or any(type(page) is not int or not 1 <= page <= count for page in pages)
            or len(set(pages)) != len(pages)
        ):
            return None
        groups[key] = set(pages)
    native, residual, attempted, recovered, empty, failed, omitted = (groups[key] for key in _OCR_STATUS_FIELDS)
    if (
        attempted != recovered | empty | failed or native != attempted | omitted
        or residual != native - recovered
        or len(native) != sum(map(len, (recovered, empty, failed, omitted)))
        or meta["ocr_performed"] != bool(attempted)
    ):
        return None
    result = {"method": "pdf-selective-ocr", "page_count": count, "ocr_performed": bool(attempted)}
    result.update({key: sorted(pages) for key, pages in groups.items()})
    for key, allowed in _OCR_REASONS.items():
        reasons = meta.get(key)
        if not isinstance(reasons, dict) or not set(reasons) <= allowed:
            return None
        target = omitted if key == "ocr_omissions" else failed
        seen: set[int] = set()
        normalized = {}
        for label, pages in reasons.items():
            if (
                not isinstance(pages, list) or not pages or len(pages) > count
                or any(type(page) is not int or page not in target for page in pages)
                or len(set(pages)) != len(pages) or seen.intersection(pages)
            ):
                return None
            seen.update(pages)
            normalized[label] = sorted(pages)
        if seen != target:
            return None
        result[key] = normalized
    return result


def _office_coverage(method: str, meta: dict) -> dict | None:
    if meta.get("ocr_performed") is not False:
        return None
    unsupported = meta.get("unsupported_content")
    if (
        not isinstance(unsupported, list) or len(unsupported) > len(_OFFICE_WARNINGS)
        or any(not isinstance(x, str) or x not in _OFFICE_WARNINGS for x in unsupported)
        or len(set(unsupported)) != len(unsupported)
    ):
        return None
    result = {"method": method, "ocr_performed": False, "unsupported_content": sorted(unsupported)}
    if method == "docx-native":
        count = meta.get("unlocated_sections")
        if type(count) is not int or not 0 <= count <= 50_000:
            return None
        result["unlocated_sections"] = count
    elif method == "pptx-native":
        count, textless = meta.get("slide_count"), meta.get("textless_slides")
        if (
            type(count) is not int or not 1 <= count <= 2000
            or not isinstance(textless, list) or len(textless) > count
            or any(type(x) is not int or not 1 <= x <= count for x in textless)
            or len(set(textless)) != len(textless)
        ):
            return None
        result.update(slide_count=count, textless_slides=sorted(textless))
    else:
        return None
    return result


def _native_extraction(doc: Document) -> dict | None:
    """Publish only bounded, parser-observed native extraction coverage."""
    meta = doc.metadata
    if meta.get("format") == "pdf":
        if "native_textless_pages" in meta:
            return _ocr_pdf_coverage(meta)
        return _native_pdf_coverage(
            meta.get("page_count"), meta.get("textless_pages"), meta.get("ocr_performed"),
        )
    if meta.get("format") in ("docx", "pptx"):
        return _office_coverage(meta["format"] + "-native", meta)
    return None


def _partial_extraction(extraction: dict) -> bool:
    # A document-level locator is not missing text. Only actual known omitted
    # content or textless physical pages/slides count as partial extraction.
    return bool(
        extraction.get("textless_pages") or extraction.get("textless_slides")
        or extraction.get("unsupported_content")
    )


def known_partial_extraction(root: Path) -> tuple[int | None, int | None]:
    """Count known gaps in stored source records, not completeness of all sources."""
    try:
        rows = load_jsonl(Path(root) / "manifest.jsonl")
        counts: dict[str, int] = {}
        for row in rows:
            if "extraction" not in row:
                continue  # legacy extraction coverage is unknown
            extraction = row["extraction"]
            if not isinstance(extraction, dict):
                return None, None
            method = extraction.get("method")
            if method == "pdf-native":
                normalized = _native_pdf_coverage(
                    extraction.get("page_count"), extraction.get("textless_pages"), extraction.get("ocr_performed"),
                )
            elif method == "pdf-selective-ocr":
                normalized = _ocr_pdf_coverage(extraction)
            elif method in ("docx-native", "pptx-native"):
                normalized = _office_coverage(method, extraction)
            else:
                return None, None
            doc_id = row["doc_id"]
            if normalized is None or set(normalized) != set(extraction) or not isinstance(doc_id, str) or not doc_id:
                return None, None
            if _partial_extraction(normalized):
                counts[doc_id] = max(counts.get(doc_id, 0), len(normalized.get("textless_pages", [])))
        return len(counts), sum(counts.values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, None


def _document_content_hash(doc: Document) -> str:
    """A changed segment boundary or location is changed indexed evidence."""
    if not doc.segments:
        # Keep legacy whole-document unchanged scans compatible.
        return sha1(doc.text)
    # Hash each body separately rather than duplicating large extracted
    # text in the canonical identity serialization.
    identity = ["segment-provenance/v2", sha1(doc.text), [
        [sha1(segment.text), normalize_locator(segment.locator)] for segment in doc.segments
    ], _native_extraction(doc)]
    if any(segment.header_context is not None for segment in doc.segments):
        identity.append([
            sha1(json.dumps(segment.header_context.metadata(), ensure_ascii=False, sort_keys=True))
            if segment.header_context is not None else None for segment in doc.segments
        ])
    return sha1(json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _locator_meta(value: object) -> str:
    locator = normalize_locator(value)
    return json.dumps({"locator": locator}, ensure_ascii=False, sort_keys=True) if locator is not None else "{}"


def _table_search_fields(segment) -> dict[str, str]:
    locator = normalize_locator(segment.locator)
    if locator is None or locator["kind"] not in {"csv", "sheet"}:
        return {}
    search = locator.get("sheet", "")
    meta = {}
    context = segment.header_context
    if context is not None:
        header = context.locator
        if (
            header and header["kind"] == locator["kind"]
            and header.get("sheet") == locator.get("sheet")
            and header["end_row"] < locator["start_row"]
            and locator["start_col"] <= header["start_col"] <= header["end_col"] <= locator["end_col"]
        ):
            search += ("\n" if search else "") + context.search_text
            meta = context.metadata()
    return {"header_search": search, "header_meta": json.dumps(meta, ensure_ascii=False, sort_keys=True)} if search else {}


def _lexical_pages(doc: Document, *, table_headers: bool = False) -> list[dict[str, str]]:
    """Index bounded actual source segments, not guessed page numbers."""
    pages = []
    common = {"kind": "page", "doc_id": doc.id, "title": doc.title, "source": doc.source}
    for ordinal, segment in enumerate(doc.segments):
        locator = normalize_locator(segment.locator)
        if locator is None or not segment.text.strip():
            continue
        identity = json.dumps([doc.id, ordinal, locator], sort_keys=True, separators=(",", ":"))
        pages.append({
            **common,
            "id": "p" + sha1(identity),
            "body": segment.text[:_LEXICAL_PAGE_CHARS],
            "meta": _locator_meta(locator),
            **(_table_search_fields(segment) if table_headers else {}),
        })
    if pages:
        return pages
    body = doc.text or "\n\n".join(segment.text for segment in doc.segments)
    return [{**common, "id": doc.id, "body": body[:_LEXICAL_PAGE_CHARS], "meta": "{}"}]


def embedding_profile(cfg: AppConfig, embeddings: EmbeddingProvider) -> str:
    """Bind an index to its declared embedding space without loading the model."""
    endpoint = getattr(embeddings, "base_url", cfg.embedding.base_url)
    if embeddings.name == "sentence-transformers":
        endpoint = None  # this provider does not use the API endpoint
    # The OpenAI client can resolve a default endpoint through environment
    # configuration. Include that effective URL, but only persist its digest.
    if embeddings.name == "openai-compatible":
        endpoint = getattr(getattr(embeddings, "client", None), "base_url", endpoint)
    identity = {
        "version": 1,
        "provider": embeddings.name,
        "model": getattr(embeddings, "model_name", cfg.embedding.model),
        "endpoint": str(endpoint).rstrip("/") if endpoint else None,
    }
    role_key = role_space(embeddings)
    if role_key is not None or cfg.embedding.roles is not None:
        if (
            role_key is None or not cfg.runtime.offline or cfg.embedding.provider != "sentence-transformers"
            or cfg.embedding.roles != embeddings.roles or cfg.embedding.model != embeddings.model_name
        ):
            raise LightStackError("Configured embedding roles do not match the active provider.")
        return role_key  # versioned across backend, artifact, tasks, prompts and encoding policy
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def _assert_embedding_profile(rows, expected: str, *, require_known: bool = False) -> None:
    for row in rows:
        if not isinstance(row, dict):
            raise LightStackError("Cannot verify the embedding profile: invalid index manifest.")
        # Completed empty source records hold no vector evidence. Pending
        # records are conservative because a previous write may have started.
        if not row.get("pending") and row.get("chunks") == 0:
            continue
        known = row.get("embedding_profile")
        if (require_known or known is not None) and known != expected:
            raise LightStackError(
                "The embedding profile differs from this corpus. "
                "Use a new index root or explicitly reset and re-index all sources."
            )


def assert_embedding_profile(root: Path, cfg: AppConfig, embeddings: EmbeddingProvider) -> None:
    """Refuse known mixed/mismatched embedding spaces; legacy rows remain unverified."""
    try:
        rows = load_jsonl(Path(root) / "manifest.jsonl")
    except (OSError, ValueError) as e:
        raise LightStackError("Cannot verify the embedding profile: unreadable index manifest.") from e
    _assert_embedding_profile(rows, embedding_profile(cfg, embeddings), require_known=role_space(embeddings) is not None)


def graph_snapshot_stale(root: Path) -> bool:
    """Withhold graph evidence while publication is pending or a rebuild is required."""
    root = Path(root)
    try:
        return (root / "graph-invalidated").exists() or any(
            row.get("graph_stale") or row.get("graph_pending")
            for row in load_jsonl(root / "manifest.jsonl")
        )
    except (OSError, UnicodeError, ValueError, AttributeError):
        return True


@dataclass
class IngestStats:
    files_seen: int = 0
    indexed: int = 0
    skipped: int = 0
    failed: int = 0
    chunks: int = 0
    entities: int = 0
    relations: int = 0
    communities: int = 0
    graph_stale: bool = False
    errors: list[str] = field(default_factory=list)
    partial_sources: int = 0
    textless_pdf_pages: int = 0
    ocr_attempted_pdf_pages: int = 0
    ocr_recovered_pdf_pages: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [
            f"files={self.files_seen}",
            f"indexed={self.indexed}",
            f"skipped={self.skipped}",
            f"chunks={self.chunks}",
        ]
        if self.entities:
            parts.append(f"entities={self.entities}")
        if self.relations:
            parts.append(f"relations={self.relations}")
        if self.communities:
            parts.append(f"communities={self.communities}")
        if self.failed:
            parts.append(f"FAILED={self.failed}")
        if self.graph_stale:
            parts.append("GRAPH_STALE")
        if self.partial_sources:
            parts.append(f"partial_sources={self.partial_sources} textless_pdf_pages={self.textless_pdf_pages}")
            parts.extend(self.warnings)
        if self.ocr_attempted_pdf_pages:
            parts.append(f"ocr_attempted_pdf_pages={self.ocr_attempted_pdf_pages} ocr_recovered_pdf_pages={self.ocr_recovered_pdf_pages}")
        return " ".join(parts)


class IngestionPipeline:
    def __init__(
        self,
        cfg: AppConfig,
        embeddings: EmbeddingProvider,
        llm: LLMProvider | None,
        lexical: LexicalStore,
        vector: VectorStore,
        graph: GraphStore | None,
        *,
        llm_factory: Callable[[], LLMProvider] | None = None,
        graph_factory: Callable[[], GraphStore | None] | None = None,
    ):
        self.cfg = cfg
        self.embeddings = embeddings
        self.llm = llm
        self.lexical = lexical
        self.vector = vector
        self.graph = graph
        self._llm_factory = llm_factory if llm is None else None
        self._llm_window = cfg.llm.context_window_tokens
        self._graph_factory = graph_factory
        self.manifest_path = cfg.resolved_root() / "manifest.jsonl"

    def _require_llm(self) -> LLMProvider:
        window = self.cfg.llm.context_window_tokens
        # The service factory owns the budget wrapper as well as the provider.
        # Re-resolve on a budget change, not for every chunk or plain ingest.
        if self._llm_factory is not None and (self.llm is None or window != self._llm_window):
            self.llm = self._llm_factory()
            self._llm_window = window
        if self.llm is None:
            raise ProviderError("An LLM is required for graph extraction or enrichment.")
        return self.llm

    def _get_graph(self) -> GraphStore | None:
        if self.graph is None and self._graph_factory is not None:
            self.graph = self._graph_factory()
        return self.graph

    def _legacy_graph_may_exist(self) -> bool:
        # Never initialize a backend merely to inspect a legacy source during
        # plain indexing. Old rows cannot prove per-document graph ownership.
        return (
            self.graph is not None
            or (self.cfg.resolved_root() / "graph.db").exists()
            or self.cfg.graph.backend == "neo4j"
        )

    # -- manifest ------------------------------------------------------------
    def _load_manifest(self) -> dict[str, dict]:
        return {row["path"]: row for row in load_jsonl(self.manifest_path)}

    def _save_manifest(self, manifest: dict[str, dict], *, encoded: bytes | None = None) -> bytes:
        """Atomically publish the journal without truncating the previous manifest."""
        payload = encoded if encoded is not None else encode_writer_manifest(manifest)
        directory = self.manifest_path.parent
        directory.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=directory, prefix=".manifest-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.manifest_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return payload

    def _index_profile(self, enrich: bool, with_graph: bool) -> str:
        """Scope unchanged-file skips to options that affect indexed evidence."""
        config = {
            "version": 3,
            "chunking": self.cfg.chunking.model_dump(),
            "tokenizer": tokenizer_profile(),
            "embedding": embedding_profile(self.cfg, self.embeddings),
            "enrich": enrich,
            "graph": with_graph,
        }
        if self.cfg.index.lexical_profile != LEGACY_PROFILE:
            config["lexical_profile"] = self.cfg.index.lexical_profile
        if self.cfg.index.capture_cross_references:
            config["cross_reference_profile"] = "complete-utf8-markdown-chunk-v1"
        if enrich or with_graph:
            llm = self._require_llm()
            config["llm"] = {
                "provider": llm.name,
                "model": getattr(llm, "model", self.cfg.llm.model),
                "endpoint": self.cfg.llm.base_url,
            }
        if with_graph:
            config["graph_options"] = {
                "backend": self.cfg.graph.backend,
                "communities": self.cfg.graph.community_summaries,
            }
        return sha1(json.dumps(config, sort_keys=True))

    def _graph_projection(self) -> str:
        return sha1(
            json.dumps(
                {"chunking": self.cfg.chunking.model_dump(), "tokenizer": tokenizer_profile()},
                sort_keys=True,
            )
        )

    def _graph_profile(self) -> str:
        llm = self._require_llm()
        return sha1(
            json.dumps(
                {
                    "version": 3,
                    "chunking": self.cfg.chunking.model_dump(),
                    "tokenizer": tokenizer_profile(),
                    "backend": self.cfg.graph.backend,
                    "provider": llm.name,
                    "model": getattr(llm, "model", self.cfg.llm.model),
                    "endpoint": self.cfg.llm.base_url,
                },
                sort_keys=True,
            )
        )

    # -- indexing ------------------------------------------------------------
    def index_documents(
        self,
        docs: list[Document],
        enrich: bool = False,
        with_graph: bool | None = None,
        force: bool = False,
        *,
        parse_failures: list[tuple[Path, str]] | None = None,
        _captured_receipts: dict[str, SourceByteReceipt] | None = None,
    ) -> IngestStats:
        parse_failures = parse_failures or []
        failure_sources = [str(path) for path, _ in parse_failures]
        # The staged-upload path intentionally deduplicates identical
        # documents. Do not collapse two different observations sharing an
        # input path/identity, or move one ID between two simultaneous inputs.
        unique_inputs: dict[str, Document] = {}
        for doc in docs:
            if not isinstance(doc.source, str) or not isinstance(doc.id, str):
                raise WriterRecoveryRequired()
            previous = unique_inputs.get(doc.source)
            if previous is not None and previous != doc:
                raise WriterRecoveryRequired()
            unique_inputs[doc.source] = doc
        if len(set(failure_sources)) != len(failure_sources) or set(failure_sources).intersection(unique_inputs):
            raise WriterRecoveryRequired()
        # Validate the durable journal *before* model, graph or native writes.
        retries = [(doc.source, doc.id) for doc in unique_inputs.values()]
        # Parse failure is still an explicit selected-file retry. Preserve
        # its existing durable intent rather than making it impossible to
        # reopen an otherwise recognized alias group.
        retries.extend((source, new_doc_id(source)) for source in failure_sources)
        manifest = load_writer_manifest(self.cfg.resolved_root(), retry_sources=retries)
        require_writer_capacity(manifest, [*unique_inputs, *failure_sources])
        self.lexical.validate_profile()
        stats = IngestStats(
            files_seen=len(docs) + len(parse_failures),
            failed=len(parse_failures),
            errors=[message for _, message in parse_failures],
        )
        with_graph = self.cfg.graph.enabled if with_graph is None else with_graph
        vector_profile = embedding_profile(self.cfg, self.embeddings)
        _assert_embedding_profile(manifest.values(), vector_profile, require_known=role_space(self.embeddings) is not None)
        graph_stale = (self.cfg.resolved_root() / "graph-invalidated").exists() or any(
            row.get("graph_stale") for row in manifest.values()
        )
        use_graph = with_graph and not graph_stale and self._get_graph() is not None
        profile = self._index_profile(enrich, use_graph)
        graph_projection = self._graph_projection()
        graph_profile = self._graph_profile() if use_graph else None
        legacy_evidence: bool | None = None
        paths_by_id: dict[str, set[str]] = {}
        for path, row in manifest.items():
            paths_by_id.setdefault(row["doc_id"], set()).add(path)

        # A stable id can have appeared in an older manifest under a relative alias.
        # Plan only the final occurrence, as both indexes use the id for replacement.
        by_source = {doc.source: doc for doc in docs}
        by_id = {doc.id: doc for doc in by_source.values()}
        stats.skipped = len(docs) - len(by_id)
        pending: list[tuple[Document, dict, set[str]]] = []
        planned_crossrefs: dict[str, dict] = {}
        for doc in by_id.values():
            extraction = _native_extraction(doc)
            if extraction and extraction["method"] == "pdf-selective-ocr":
                stats.ocr_attempted_pdf_pages += len(extraction["ocr_attempted_pages"])
                stats.ocr_recovered_pdf_pages += len(extraction["ocr_recovered_pages"])
            if extraction and _partial_extraction(extraction):
                stats.partial_sources += 1
                stats.textless_pdf_pages += len(extraction.get("textless_pages", []))
                if extraction["method"] == "pdf-native":
                    warning = _PARTIAL_PDF_WARNING
                elif extraction["method"] == "pdf-selective-ocr":
                    warning = "Some PDF pages have no usable text after selective local OCR; empty or omitted output is not proof of a blank source."
                else:
                    warning = _PARTIAL_OFFICE_WARNING
                if warning not in stats.warnings:
                    stats.warnings.append(warning)
            content_hash = _document_content_hash(doc)
            receipt = (_captured_receipts or {}).get(doc.source)
            source_receipt = receipt.metadata() if receipt is not None else None
            planned_crossref = None
            if (
                self.cfg.index.capture_cross_references and self.cfg.index.capture_source_receipts
                and receipt is not None and receipt.size <= 64 * 1024
                and doc.metadata.get("format") in {"md", "markdown"}
            ):
                from .retrieval.certified_markdown import certify_raw_markdown

                candidate_chunks = chunk_document(doc, self.cfg.chunking)
                planned_crossref = certify_raw_markdown(doc, candidate_chunks, receipt)
            if planned_crossref is not None:
                planned_crossrefs[doc.id] = planned_crossref
            aliases = paths_by_id.get(doc.id, set()) - {doc.source}
            prior = manifest.get(doc.source)
            prior_rows = [manifest[path] for path in sorted(aliases)]
            if prior:
                prior_rows.append(prior)
            if (
                not force
                and not aliases
                and prior
                and not prior.get("pending")
                and prior.get("hash") == content_hash
                and prior.get("source_receipt") == source_receipt
                and prior.get("cross_reference") == planned_crossref
                and (prior.get("profile") == profile or "profile" not in prior)
                and prior.get("title", doc.title) == doc.title
                and prior.get("doc_id") == doc.id
            ):
                stats.skipped += 1
                continue
            if (
                not doc.text.strip() and not any(segment.text.strip() for segment in doc.segments)
                and not prior and not aliases
            ):
                stats.skipped += 1
                continue
            # Keep the previous id until replacement is complete so a retry can
            # retire both identities even if the original pointer was overwritten.
            retired = {
                previous_id
                for previous in prior_rows
                for previous_id in [previous["doc_id"], *previous.get("retired_ids", ())]
            }
            retired.discard(doc.id)
            row = {
                "path": doc.source,
                "doc_id": doc.id,
                "hash": content_hash,
                "profile": profile,
                "embedding_profile": vector_profile,
                "title": doc.title,
                "chunks": 0,
                "ts": now_iso(),
                "pending": True,
            }
            if extraction is not None:
                row["extraction"] = extraction
            if source_receipt is not None:
                row["source_receipt"] = source_receipt
            if planned_crossref is not None:
                # Preallocate the bounded certificate bytes in the pending
                # journal. Pending records never authorize retrieval.
                row["cross_reference"] = planned_crossref
            if retired:
                row["retired_ids"] = sorted(retired)
            row["graph_indexed"] = False
            if use_graph:
                row["graph_pending"] = True
                row["graph_profile"] = graph_profile
                row["graph_projection"] = graph_projection
            for previous in prior_rows:
                same_document = (
                    previous["doc_id"] == doc.id
                    and previous.get("hash") == content_hash
                    and previous.get("title", doc.title) == doc.title
                    and previous.get("graph_projection", graph_projection) == graph_projection
                    and (
                        not use_graph or previous.get("graph_profile", graph_profile) == graph_profile
                    )
                )
                tracked_graph = previous.get("graph_indexed") or previous.get("graph_pending")
                if not graph_stale and "graph_indexed" not in previous:
                    if legacy_evidence is None:
                        if use_graph and self.graph is not None:
                            legacy_evidence = any(self.graph.stats().values())
                        else:
                            legacy_evidence = self._legacy_graph_may_exist()
                    tracked_graph = legacy_evidence
                    if tracked_graph:
                        # Legacy rows cannot prove that a newly chunked projection
                        # reuses the old graph evidence, even without a text edit.
                        same_document = False
                if previous.get("graph_stale") or (tracked_graph and not same_document):
                    row["graph_stale"] = graph_stale = True
                elif same_document and tracked_graph:
                    row["graph_indexed"] = bool(previous.get("graph_indexed"))
                    row["graph_profile"] = previous.get("graph_profile", graph_profile)
                    row["graph_projection"] = graph_projection
                    if previous.get("graph_pending"):
                        row["graph_pending"] = True
            pending.append((doc, row, aliases))
            manifest[doc.source] = row

        for path, _ in parse_failures:
            source = str(path)
            doc_id = new_doc_id(source)
            # Keep only the exact selected path pending. Marking every old
            # alias pending creates an ambiguous journal that even an exact
            # later retry cannot admit. Preserve previous alias metadata for
            # replacement and graph invalidation when parsing eventually works.
            row = manifest.setdefault(source, {"path": source, "doc_id": doc_id})
            row["pending"] = True
            # Existing graph evidence remains withheld during a failed
            # alias parse, even though its old lexical row must not become
            # a second pending intent. A minimal new row must stay minimal
            # to satisfy the journal grammar.
            for alias in paths_by_id.get(doc_id, set()) | {source}:
                existing = manifest[alias]
                if existing.get("graph_indexed") or (
                    existing.get("hash")
                    and "graph_indexed" not in existing
                    and self._legacy_graph_may_exist()
                ):
                    existing["graph_pending"] = True

        stats.graph_stale = bool(graph_stale)
        if not pending and not parse_failures:
            stats.graph_stale = stats.graph_stale or any(
                bool(row.get("graph_pending")) for row in manifest.values()
            )
            return stats
        if graph_stale:
            # Do not spend provider calls extending a graph that must be rebuilt.
            for _, row, _ in pending:
                if row.pop("graph_pending", False):
                    row["graph_stale"] = True
            use_graph = False

        # Persist all intentions before modifying either index. An unrelated
        # successful ingest must not certify a prior interrupted replacement.
        # A completed row only changes its chunk count/booleans and drops
        # pending/retired fields. Reserve growth for every count before any
        # native write, even when the pending payload is near the byte cap.
        pending_payload = encode_writer_manifest(manifest, reserve_bytes=32 * len(pending))
        mark_corpus_revision(self.cfg.resolved_root(), ready=False)
        self._save_manifest(manifest, encoded=pending_payload)
        pending_communities: list[dict] = []
        try:
            enricher = Enricher(self._require_llm(), self.cfg.index) if enrich else None
            for doc, row, aliases in pending:
                try:
                    chunks = chunk_document(doc, self.cfg.chunking)
                    allowed_locations = {
                        _locator_meta(segment.locator) for segment in doc.segments
                        if segment.text.strip()
                    }
                    if enricher is not None and chunks:
                        chunks = enricher.enrich(doc, chunks)
                    metadata = {}
                    for c in chunks:
                        candidate = _locator_meta(c.metadata.get("locator"))
                        metadata[c.id] = candidate if candidate in allowed_locations else "{}"
                    table_profile = self.cfg.index.lexical_profile == TABLE_PROFILE
                    pages = _lexical_pages(doc, table_headers=table_profile)
                    header_fields: dict[str, dict[str, str]] = {}
                    if table_profile:
                        seen_locations = set()
                        for segment in doc.segments:
                            location = _locator_meta(segment.locator)
                            if location in seen_locations:
                                header_fields.pop(location, None)
                            else:
                                seen_locations.add(location)
                                header_fields[location] = _table_search_fields(segment)
                        derived_bytes = sum(
                            len(row.get("header_search", "").encode("utf8")) + len(row.get("header_meta", "").encode("utf8"))
                            for row in pages
                        ) + sum(
                            sum(len(value.encode("utf8")) for value in header_fields.get(metadata[c.id], {}).values())
                            for c in chunks
                        )
                        if derived_bytes > 16 * 1024 * 1024:
                            raise ValueError("table ranking context exceeds the per-document limit")
                    vectors = None
                    if chunks:
                        texts = [c.embed_text for c in chunks]
                        if self.cfg.embedding.reuse_enabled:
                            from .embedding_reuse import EmbeddingReuseCache

                            reuse = EmbeddingReuseCache(
                                self.cfg.resolved_root(),
                                max_entries=self.cfg.embedding.reuse_max_entries,
                                max_bytes=self.cfg.embedding.reuse_max_bytes,
                            )
                            vectors = reuse.embed(
                                self.embeddings, texts, profile=vector_profile,
                                expected_dim=self.vector.get_meta().get("dim"),
                            )
                        else:
                            vectors = embed_for(self.embeddings, texts, "document")
                    if vectors is not None:
                        vectors = self.vector.validate_batch(len(chunks), vectors)
                    extractions = None
                    if use_graph and self.graph is not None and chunks:
                        llm = self._require_llm()
                        extractions = extract_chunks(
                            llm,
                            chunks,
                            cache=self.graph,
                            workers=self.cfg.graph.workers,
                            model_name=f"{llm.name}:{getattr(llm, 'model', '?')}",
                            require_complete=True,
                        )
                        if len(extractions) != len(chunks):
                            raise ValueError("graph extraction count does not match chunk count")
                    for previous in [doc.id, *row.get("retired_ids", ())]:
                        self.vector.delete_doc(previous)
                        self.lexical.delete_doc(previous)
                    if vectors is not None:
                        self.vector.add(
                            [
                                {
                                    "id": c.id,
                                    "doc_id": c.doc_id,
                                    "ordinal": c.ordinal,
                                    "title": c.metadata.get("title", ""),
                                    "source": c.metadata.get("source", ""),
                                    "text": c.text,
                                    "context": c.context,
                                    "meta": metadata[c.id],
                                }
                                for c in chunks
                            ],
                            vectors,
                        )
                        self.lexical.add(
                            pages + [
                                {
                                    "id": c.id,
                                    "kind": "chunk",
                                    "doc_id": c.doc_id,
                                    "title": c.metadata.get("title", ""),
                                    "body": c.text,
                                    "source": c.metadata.get("source", ""),
                                    "meta": metadata[c.id],
                                    **header_fields.get(metadata[c.id], {}),
                                }
                                for c in chunks
                            ]
                        )

                    if self.graph is not None and extractions is not None:
                        for chunk, ext in zip(chunks, extractions, strict=True):
                            if ext.entities or ext.relationships:
                                self.graph.upsert_extraction(ext, chunk.id, doc.id)
                                row["graph_indexed"] = True
                                stats.entities += len(ext.entities)
                                stats.relations += len(ext.relationships)
                    row["chunks"] = len(chunks)
                    planned = planned_crossrefs.get(doc.id)
                    if planned is not None and vectors is not None:
                        from .retrieval.certified_markdown import certify_raw_markdown

                        actual = certify_raw_markdown(doc, chunks, (_captured_receipts or {}).get(doc.source))
                        if actual == planned:
                            row["cross_reference"] = actual
                        else:
                            row.pop("cross_reference", None)
                    elif planned is not None:
                        row.pop("cross_reference", None)
                    if use_graph and chunks and self.cfg.graph.community_summaries:
                        pending_communities.append(row)
                    else:
                        row.pop("pending")
                        if use_graph:
                            row.pop("graph_pending", None)
                    row.pop("retired_ids", None)
                    for alias in aliases:
                        if manifest.get(alias, {}).get("doc_id") == doc.id:
                            manifest.pop(alias, None)
                    stats.indexed += 1
                    stats.chunks += len(chunks)
                except ProviderError:
                    raise
                except Exception as e:
                    log.exception("failed indexing %s", doc.source)
                    stats.failed += 1
                    stats.errors.append(f"{doc.source}: {e}")

            if pending_communities and self.graph is not None:
                try:
                    communities = build_communities(self.graph, self._require_llm())
                    stats.communities = len(communities)
                    for row in pending_communities:
                        row.pop("pending")
                        row.pop("graph_pending", None)
                except Exception as e:
                    log.warning("community build failed: %s", e)
        finally:
            final_payload = self._save_manifest(manifest)

        stats.graph_stale = stats.graph_stale or any(
            bool(row.get("graph_stale") or row.get("graph_pending")) for row in manifest.values()
        )
        if not stats.failed and not any(row.get("pending") for row in manifest.values()):
            require_ready_writer_manifest(final_payload)
            mark_corpus_revision(self.cfg.resolved_root(), ready=True)
        return stats

    def ingest_paths(
        self,
        paths: list[str | Path],
        recursive: bool = False,
        enrich: bool = False,
        with_graph: bool | None = None,
        force: bool = False,
    ) -> IngestStats:
        return self._ingest_files(
            collect_files(paths, recursive=recursive), enrich=enrich, with_graph=with_graph, force=force,
        )

    def _ingest_files(
        self,
        files: list[Path],
        *,
        enrich: bool = False,
        with_graph: bool | None = None,
        force: bool = False,
    ) -> IngestStats:
        load_writer_manifest(
            self.cfg.resolved_root(), retry_sources=[(str(path), new_doc_id(str(path))) for path in files],
        )
        docs: list[Document] = []
        failures = []
        captured_receipts: dict[str, SourceByteReceipt] = {}
        for path in files:
            try:
                options = self.cfg.ocr.options()
                kwargs = {}
                if self.cfg.runtime.offline:
                    kwargs["offline"] = True
                if options is not None:
                    kwargs["ocr_options"] = options
                if self.cfg.index.lexical_profile == TABLE_PROFILE:
                    kwargs["table_headers"] = True
                if self.cfg.index.capture_source_receipts:
                    from .ingestion.source_snapshot import capture_source_document

                    document = capture_source_document(path, lambda captured, options=kwargs: parse_file(captured, **options))
                    receipt = receipt_from_metadata(document.metadata.pop("source_receipt", None))
                    if receipt is None:
                        raise ValueError("source snapshot did not produce a verified byte receipt")
                    captured_receipts[document.source] = receipt
                    docs.append(document)
                else:
                    docs.append(parse_file(path, **kwargs))
            except Exception as e:
                log.warning("parse failed %s: %s", path, e)
                failures.append((path, f"{path}: {e}"))
        return self.index_documents(
            docs, enrich=enrich, with_graph=with_graph, force=force, parse_failures=failures,
            _captured_receipts=captured_receipts,
        )

    def ingest_url(
        self,
        url: str,
        depth: int = 1,
        max_pages: int = 10,
        enrich: bool = False,
        with_graph: bool | None = None,
    ) -> IngestStats:
        if self.cfg.runtime.offline:
            raise ValueError("website crawl is disabled by the offline runtime policy")
        load_writer_manifest(self.cfg.resolved_root())
        docs = _crawl(url, depth=depth, max_pages=max_pages)
        return self.index_documents(docs, enrich=enrich, with_graph=with_graph)
