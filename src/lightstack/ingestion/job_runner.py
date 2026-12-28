"""Explicit local one-file ingestion execution under the service writer gate."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import ProviderError
from ..ingestion_jobs import (
    FileCommitResult,
    IngestionJobLedger,
    IngestionOptions,
    JobError,
    JobStale,
    SelectedSource,
)
from ..pipeline import _partial_extraction
from ..publication_guard import CorpusPublicationGuard, CorpusRecoveryRequired, _bounded_read
from ..source_reconciliation import SourceByteReceipt, receipt_from_metadata
from ..stores.lexical import TABLE_PROFILE
from ..utils import sha1, tokenizer_profile
from ..writer_journal import WriterRecoveryRequired, load_writer_manifest
from .parsers import CODE_EXTS, TEXT_EXTS, parse_file
from .source_snapshot import (
    MAX_SOURCE_SNAPSHOT_BYTES,
    SourceSnapshotError,
    capture_source_document,
    capture_source_receipt,
)

if TYPE_CHECKING:
    from ..config import AppConfig
    from ..service import LightStack

_MAX_JOB_SOURCES = 64
_MAX_SELECTED_BYTES = 256 * 1024 * 1024
_SUPPORTED = CODE_EXTS | TEXT_EXTS | {".pdf", ".docx", ".pptx", ".csv", ".xlsx"}
_READY = re.compile(rb"ready:[0-9a-f]{32}")
_DIRTY = re.compile(rb"dirty:[0-9a-f]{32}")


def ingestion_job_profile(cfg: AppConfig, options: IngestionOptions) -> str:
    """Bind declared effective ingestion settings without constructing a provider."""
    if not cfg.runtime.offline or cfg.mode.lower() != "local" or not cfg.index.capture_source_receipts:
        raise JobError("ingestion jobs require local offline mode and capture_source_receipts")
    if options.enrich or options.with_graph:
        raise JobError("v1 ingestion jobs support only ordinary lexical/vector indexing")
    payload = {
        "version": "local-ingestion-job/v1",
        "mode": cfg.mode,
        "runtime": cfg.runtime.model_dump(mode="json"),
        "embedding": cfg.embedding.model_dump(mode="json"),
        "chunking": cfg.chunking.model_dump(mode="json"),
        "ocr": cfg.ocr.model_dump(mode="json"),
        "tokenizer": tokenizer_profile(),
        "lexical_profile": cfg.index.lexical_profile,
        "capture_source_receipts": cfg.index.capture_source_receipts,
        "capture_cross_references": cfg.index.capture_cross_references,
        "force": options.force,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def select_job_sources(root: Path, paths: list[str | Path]) -> list[SelectedSource]:
    """Read only the explicitly selected bounded regular files; no parse/model."""
    if not isinstance(paths, list) or not 1 <= len(paths) <= _MAX_JOB_SOURCES:
        raise JobError("select one bounded explicit ingestion file list")
    index_root = Path(os.path.abspath(root))
    selections = []
    seen = set()
    total = 0
    for raw in paths:
        try:
            path = Path(raw)
            if ".." in path.parts:
                raise JobError("select explicit paths without parent traversal")
            absolute = Path(os.path.abspath(path))
            if (
                absolute.is_relative_to(index_root) or absolute.suffix.lower() not in _SUPPORTED
                or absolute in seen
            ):
                raise JobError("unsupported, duplicate or index-internal selected source")
            remaining = _MAX_SELECTED_BYTES - total
            if remaining <= 0:
                raise JobError("selected source byte budget exceeded")
            receipt = capture_source_receipt(absolute, max_file_bytes=min(MAX_SOURCE_SNAPSHOT_BYTES, remaining))
        except JobError:
            raise
        except Exception:
            raise JobError("selected source receipt could not be safely captured") from None
        seen.add(absolute)
        total += receipt.size
        if total > _MAX_SELECTED_BYTES:
            raise JobError("selected source byte budget exceeded")
        selections.append(SelectedSource(str(absolute), receipt))
    return selections


def _publication(root: Path) -> tuple[str, bytes | None]:
    """Observe both actual reader admission and bounded marker; never infer ready."""
    try:
        marker = _bounded_read(root / "cache-revision", 64)
        if marker is not None and _DIRTY.fullmatch(marker):
            return "dirty_observed", marker
        if marker is None or not _READY.fullmatch(marker):
            return "unverified", marker
        CorpusPublicationGuard(root).require()
        if _bounded_read(root / "cache-revision", 64) != marker:
            return "unverified", None
        return "ready_observed", marker
    except (CorpusRecoveryRequired, OSError, ValueError, TypeError, UnicodeError):
        return "unverified", None


def _failure(root: Path, code: str) -> FileCommitResult:
    publication, _ = _publication(root)
    return FileCommitResult(False, publication=publication, error_code=code)


def _verified_result(service: LightStack, source: SelectedSource, doc_id: str, stats) -> FileCommitResult:
    publication, marker = _publication(service.root)
    if stats.failed or stats.indexed + stats.skipped != 1:
        return FileCommitResult(False, publication=publication, error_code="unknown")
    if publication != "ready_observed":
        return FileCommitResult(False, publication=publication, error_code="publication_recovery_required")
    try:
        manifest = load_writer_manifest(service.root)
        row = manifest.get(source.path)
        after, after_marker = _publication(service.root)
        if (
            after != "ready_observed" or marker != after_marker or not isinstance(row, dict)
            or row.get("doc_id") != doc_id or row.get("pending")
            or receipt_from_metadata(row.get("source_receipt")) != source.receipt
            or type(row.get("chunks")) is not int or row["chunks"] < 0
        ):
            return FileCommitResult(False, publication="unverified", error_code="publication_recovery_required")
        extraction = row.get("extraction")
        coverage = "unknown"
        residual = None
        if isinstance(extraction, dict):
            partial = _partial_extraction(extraction)
            coverage = "partial_reported" if partial else "no_partial_reported"
            count = (
                len(extraction.get("textless_pages", []))
                + len(extraction.get("textless_slides", []))
                + extraction.get("unlocated_sections", 0)
            )
            residual = count if count or not partial else None
        return FileCommitResult(
            True, publication="ready_observed", coverage=coverage,
            residual_locations=residual, chunks=row["chunks"],
        )
    except Exception:
        return FileCommitResult(False, publication="unverified", error_code="publication_recovery_required")


def run_next_ingestion_file(service: LightStack, ledger: IngestionJobLedger, job_id: str) -> dict[str, Any]:
    """Execute one explicit file; caller MUST hold the service writer gate.

    No retry or next-file scheduling. A failed settlement must remain running
    rather than falsely asserting whether a native commit happened.
    """
    job = ledger.inspect(job_id)
    expected = ledger.next_queued(job_id)
    if expected is None:
        return job
    ordinal = next(row["ordinal"] for row in job["files"] if row["state"] == "queued")
    options = IngestionOptions(**job["options"])
    profile = ingestion_job_profile(service.cfg, options)
    if profile != job["profile_digest"]:
        raise JobStale("selected ingestion profile changed")
    # Stable canonical lexical ID; no symlink-following Path.resolve here.
    doc_id = "d" + sha1(expected.path)[:20]
    manifest = load_writer_manifest(service.root, retry_sources=[(expected.path, doc_id)])
    if any(row.get("pending") and path != expected.path for path, row in manifest.items()):
        raise WriterRecoveryRequired()
    # Admission before capture/parser/model work; no index creation.
    service.lexical.validate_profile()

    started = False

    def claim(receipt: SourceByteReceipt) -> None:
        nonlocal started
        if ingestion_job_profile(service.cfg, options) != profile:
            raise JobStale("selected ingestion profile changed")
        ledger.start_file(
            job_id, ordinal, observed=SelectedSource(expected.path, receipt),
            current_profile_digest=profile,
        )
        started = True

    def parser(path: Path):
        kwargs: dict[str, Any] = {"offline": True}
        if service.cfg.ocr.enabled:
            kwargs["ocr_options"] = service.cfg.ocr.options()
        if service.cfg.index.lexical_profile == TABLE_PROFILE:
            kwargs["table_headers"] = True
        return parse_file(path, **kwargs)

    try:
        doc = capture_source_document(expected.path, parser, on_captured=claim)
        if not started:
            raise JobError("ingestion snapshot did not establish an active file claim")
        receipt = receipt_from_metadata(doc.metadata.pop("source_receipt", None))
        if receipt != expected.receipt or doc.source != expected.path or doc.id != doc_id:
            result = _failure(service.root, "source_changed")
        elif ingestion_job_profile(service.cfg, options) != profile:
            result = _failure(service.root, "profile_changed")
        else:
            stats = service.pipeline.index_documents(
                [doc], enrich=False, with_graph=False, force=options.force,
                _captured_receipts={doc.source: receipt},
            )
            result = _verified_result(service, expected, doc_id, stats)
    except JobError:
        # Failed claim/current intent validation never starts a file.
        if not started:
            raise
        result = _failure(service.root, "source_changed")
    except SourceSnapshotError:
        if not started:
            raise JobStale("selected source could not be safely validated") from None
        result = _failure(service.root, "parse_error")
    except ProviderError:
        if not started:
            raise
        result = _failure(service.root, "provider_error")
    except CorpusRecoveryRequired:
        if not started:
            raise
        result = FileCommitResult(False, publication="unverified", error_code="publication_recovery_required")
    except Exception:
        if not started:
            raise JobError("ingestion file could not be safely started") from None
        result = _failure(service.root, "unknown")
    if not started:
        raise JobError("ingestion snapshot did not establish an active file claim")
    # Do not retry a failed ledger transaction: native commit may have occurred.
    return ledger.finish_file(job_id, ordinal, result)
