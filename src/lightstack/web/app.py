"""FastAPI endpoints and the bundled chat console."""

from __future__ import annotations

import ipaddress
import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from secrets import compare_digest
from threading import BoundedSemaphore
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..citation_inspection import CitationStale
from ..config import ServerConfig
from ..document_collections import MAX_VERSION, CollectionUnavailable
from ..evidence_packet import MAX_PACKET_REFS, EvidencePacketError
from ..metadata_filters import MetadataFilter
from ..publication_guard import CorpusRecoveryRequired
from ..service import ALL_MODES, LightStack, ServiceBusy
from ..utils import get_logger
from .collection_picker import collection_picker_projection
from .upload_preview import MAX_PREVIEW_FILE_BYTES, preview_staged_upload
from .upload_staging import UPLOAD_EXTENSIONS, UploadError, UploadStaging

log = get_logger("lightstack.web")

_QUERY_ERROR = "Query failed. Check the local server logs."
_BUSY_ERROR = "The index is busy. Retry after the current operation finishes."
_FILTER_ERROR = "Metadata-filtered retrieval unavailable. Narrow the filter or check index readiness."
_RECOVERY_ERROR = "The indexed corpus needs recovery. Use index-doctor or the read-only recovery plan before querying."
_COLLECTION_ERROR = "Selected collection unavailable. Refresh and explicitly reselect its current version."
_QUERY_PUBLIC_ERRORS = {
    "metadata_filter_unavailable": _FILTER_ERROR,
    "collection_scope_unavailable": _COLLECTION_ERROR,
    "corpus_recovery_required": _RECOVERY_ERROR,
}
_PUBLIC_API = frozenset({"/api/docs", "/api/modes"})


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=16_384)
    mode: str = Field(default="auto", max_length=32)
    top_k: int | None = Field(default=None, ge=1, le=100)
    use_cache: bool = True
    session_id: str | None = Field(default=None, max_length=128)
    inspect_citations: bool = False
    record_answer_packet: bool = Field(default=False, strict=True)
    metadata_filter: MetadataFilter | None = None
    collection_id: Annotated[str, StringConstraints(pattern=r"^col_[0-9a-f]{32}$", min_length=36, max_length=36)] | None = None
    collection_version: int | None = Field(default=None, strict=True, ge=1, le=MAX_VERSION)


IndexPath = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]


class IndexRequest(BaseModel):
    paths: list[IndexPath] = Field(min_length=1, max_length=64)
    recursive: bool = True
    enrich: bool = False
    graph: bool = True
    force: bool = False


class CrawlRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4096)
    depth: int = Field(default=1, ge=0, le=3)
    max_pages: int = Field(default=10, ge=1, le=100)


UploadID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
PreviewBinding = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class UploadIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    upload_ids: list[UploadID] = Field(min_length=1, max_length=64)
    preview_bindings: dict[UploadID, PreviewBinding] = Field(default_factory=dict, max_length=64)


class UploadSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    upload_id: UploadID


class QuoteLookupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    document_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$", max_length=128)
    ready_revision: str = Field(pattern=r"^ready:[a-f0-9]{32}$", min_length=38, max_length=38)
    quote: str = Field(min_length=1, max_length=1024)
    record_kind: Literal["chunk", "page"]


class EvidencePacketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$", min_length=32, max_length=32)]
    refs: list[Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]{0,5}$", max_length=7)]] = Field(
        min_length=1, max_length=MAX_PACKET_REFS,
    )
    include_answer: bool = Field(default=False, strict=True)


def _loopback_ip(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def _loopback_authority(authority: str) -> bool:
    if not authority or any(char.isspace() for char in authority):
        return False
    try:
        parsed = urlsplit("//" + authority)
        return (
            parsed.netloc == authority
            and parsed.port != 0
            and parsed.username is None
            and parsed.password is None
            and parsed.hostname is not None
            and (parsed.hostname == "localhost" or _loopback_ip(parsed.hostname))
        )
    except ValueError:
        return False


def _error(status: int, detail: str) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


class _OperationalAPI:
    """Enforce network and input boundaries before parsing a request."""

    def __init__(self, app: ASGIApp, server: ServerConfig):
        self.app = app
        self.token = f"Bearer {server.auth_token}".encode() if server.auth_token else None
        self.origins = frozenset(server.cors_origins)
        self.max_request_bytes = server.max_request_bytes
        self.uploads_enabled = server.uploads_enabled
        self.upload_max_file_bytes = server.upload_max_file_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not path.startswith("/api/") or path in _PUBLIC_API:
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        host = hosts[0] if len(hosts) == 1 else ""
        client = scope.get("client")
        authorization = headers.getlist("authorization")
        if self.token is not None:
            if len(authorization) != 1 or not compare_digest(authorization[0].encode(), self.token):
                await _error(401, "invalid or missing bearer token")(scope, receive, send)
                return
        elif not client or not _loopback_ip(client[0]) or not _loopback_authority(host):
            await _error(403, "an access token is required outside loopback")(scope, receive, send)
            return

        origins = headers.getlist("origin")
        allowed = self.origins | {f"{scope.get('scheme', 'http')}://{host}"}
        if origins and (len(origins) != 1 or origins[0] not in allowed):
            await _error(403, "origin is not allowed")(scope, receive, send)
            return

        if scope["method"] == "POST":
            raw_upload = path == "/api/uploads"
            if raw_upload and not self.uploads_enabled:
                await _error(404, "Local file staging is disabled.")(scope, receive, send)
                return
            media_type = headers.get("content-type", "").partition(";")[0].strip().lower()
            expected_type = "application/octet-stream" if raw_upload else "application/json"
            if media_type != expected_type:
                await _error(415, f"request must be {expected_type}")(scope, receive, send)
                return
            lengths = headers.getlist("content-length")
            if lengths and (
                len(lengths) != 1 or len(lengths[0]) > 12
                or not lengths[0].isascii() or not lengths[0].isdigit()
            ):
                await _error(400, "invalid content length")(scope, receive, send)
                return
            declared = int(lengths[0]) if lengths else None
            maximum = self.upload_max_file_bytes if raw_upload else self.max_request_bytes
            if declared is not None and declared > maximum:
                await _error(413, "request body is too large")(scope, receive, send)
                return
            if not raw_upload:
                body = bytearray()
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    data = message.get("body", b"")
                    if len(body) + len(data) > self.max_request_bytes:
                        await _error(413, "request body is too large")(scope, receive, send)
                        return
                    body.extend(data)
                    if not message.get("more_body", False):
                        break
                if declared is not None and len(body) != declared:
                    await _error(400, "invalid content length")(scope, receive, send)
                    return
                upstream_receive = receive
                delivered = False

                async def bounded_receive() -> Message:
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": bytes(body), "more_body": False}
                    return await upstream_receive()

                receive = bounded_receive

        async def no_store_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, no_store_send)


def create_app(service: LightStack | None = None) -> FastAPI:
    svc = service or LightStack()
    from .. import __version__

    server = ServerConfig.model_validate(svc.cfg.server.model_dump())
    staging: UploadStaging | None = None
    quote_slots = BoundedSemaphore(1)
    preview_slots = BoundedSemaphore(2)
    job_status_slots = BoundedSemaphore(1)

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal staging
        if server.uploads_enabled:
            try:
                staging = UploadStaging(
                    svc.root / ".studio-uploads", max_file_bytes=server.upload_max_file_bytes,
                    max_total_bytes=server.upload_max_total_bytes, max_files=server.upload_max_files,
                )
            except (UploadError, ValueError):
                log.warning("Local upload staging unavailable; check its dedicated directory and quotas.")
        try:
            yield
        finally:
            if staging is not None:
                try:
                    staging.close()
                except UploadError:
                    log.warning("Local upload staging needs operator cleanup after shutdown.")
                staging = None

    app = FastAPI(title="LightStack", version=__version__, docs_url="/api/docs", lifespan=lifespan)
    app.add_middleware(_OperationalAPI, server=server)
    if server.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=server.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return _error(422, "request validation failed")

    @app.get("/api/modes")
    def modes() -> list[dict[str, Any]]:
        from ..service import MODE_CATALOG

        return MODE_CATALOG

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        try:
            return svc.status()
        except ServiceBusy as e:
            raise HTTPException(409, _BUSY_ERROR) from e
        except Exception as e:
            log.exception("status failed")
            raise HTTPException(500, "Status unavailable. Check the local server logs.") from e

    @app.get("/api/sources")
    def source_inventory(request: Request) -> JSONResponse:
        from ..publication_guard import CorpusRecoveryRequired
        from ..source_inventory import InventoryUnavailable

        if not server.source_inventory_enabled:
            return _error(404, "Indexed source inventory is disabled.")
        if request.query_params:
            return _error(400, "Source inventory accepts no paths or query parameters.")
        try:
            if server.quote_lookup_enabled and server.auth_token and server.auth_token.strip():
                report = svc.source_inventory(include_revision=True)
            else:
                report = svc.source_inventory()
        except ServiceBusy:
            return _error(409, _BUSY_ERROR)
        except (InventoryUnavailable, CorpusRecoveryRequired):
            return _error(409, "Indexed source inventory unavailable. Check corpus readiness.")
        except Exception:
            return _error(500, "Indexed source inventory unavailable. Check the local index.")
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    @app.post("/api/quotes/lookup")
    def lookup_quote(request: Request, req: QuoteLookupRequest) -> JSONResponse:
        from ..indexed_quote import QuoteUnavailable, lookup_indexed_quote

        if not server.quote_lookup_enabled:
            return _error(404, "Exact quote lookup is disabled.")
        if not server.auth_token or not server.auth_token.strip():
            return _error(403, "Exact quote lookup requires a configured access token.")
        if request.query_params:
            return _error(400, "Exact quote lookup accepts no query parameters.")
        if not quote_slots.acquire(blocking=False):
            return _error(409, "Exact quote lookup unavailable. Retry later.")
        try:
            report = lookup_indexed_quote(
                svc, req.document_id, req.quote, expected_revision=req.ready_revision,
                record_kind=req.record_kind, context_chars=0,
            )
            # Do not transmit the raw path/title, stored excerpt, or other CLI fields.
            return JSONResponse({
                "scope": report["scope"], "document_id": report["document_id"],
                "ready_revision": report["ready_revision"], "record_kind": report["record_kind"],
                "offset_convention": report["offset_convention"], "original_checked": False,
                "occurrences": [
                    {key: hit[key] for key in ("record_id", "locator", "start_codepoint", "end_codepoint")}
                    for hit in report["occurrences"]
                ],
            })
        except QuoteUnavailable:
            return _error(409, "Exact stored scope unavailable. Refresh and explicitly reselect the source.")
        except Exception:
            return _error(500, "Exact quote lookup unavailable.")
        finally:
            quote_slots.release()

    def collection_picker_allowed() -> bool:
        return (
            server.collection_picker_enabled
            and svc.cfg.index.document_collections_enabled
            and bool(server.auth_token and server.auth_token.strip())
        )

    @app.get("/api/collections")
    def collection_picker(request: Request) -> JSONResponse:
        if not collection_picker_allowed():
            return _error(404, "Collection picker is disabled or requires a configured access token.")
        if request.query_params:
            return _error(400, "Collection picker accepts no paths or query parameters.")
        try:
            report = collection_picker_projection(svc.list_collections())
        except ServiceBusy:
            return _error(409, _BUSY_ERROR)
        except CollectionUnavailable:
            return _error(409, _COLLECTION_ERROR)
        except Exception:
            return _error(500, "Collection picker unavailable. Check the local index.")
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    @app.get("/api/ingestion-jobs")
    def ingestion_job_status(request: Request) -> JSONResponse:
        from ..ingestion_job_status import JobStatusUnavailable
        from ..ingestion_jobs import read_redacted_ingestion_jobs

        if not server.ingestion_job_status_enabled:
            return _error(404, "Recorded ingestion job status is disabled.")
        if not server.auth_token or not server.auth_token.strip():
            return _error(403, "Recorded ingestion job status requires a configured access token.")
        if request.query_params:
            return _error(400, "Recorded ingestion job status accepts no query parameters.")
        if not job_status_slots.acquire(blocking=False):
            return _error(409, "Recorded ingestion job status unavailable. Refresh later.")
        try:
            report = read_redacted_ingestion_jobs(svc.root)
        except JobStatusUnavailable:
            return _error(409, "Recorded ingestion job status unavailable. Refresh later or inspect the local CLI.")
        except Exception:
            return _error(500, "Recorded ingestion job status unavailable. Check the local CLI.")
        finally:
            job_status_slots.release()
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    @app.post("/api/index")
    def index(req: IndexRequest) -> dict[str, Any]:
        if server.uploads_enabled:
            # Staged files are indexed only through their opaque lease endpoint.
            try:
                root = svc.root.resolve() / ".studio-uploads"
                if any(Path(path).resolve().is_relative_to(root) for path in req.paths):
                    raise HTTPException(400, "Use the staged upload index action for these files.")
            except (OSError, RuntimeError) as e:
                raise HTTPException(400, "Invalid index path.") from e
        try:
            stats = svc.ingest(
                req.paths,
                recursive=req.recursive,
                enrich=req.enrich,
                with_graph=req.graph,
                force=req.force,
            )
            result = asdict(stats)
            if "errors" in result:
                result["errors"] = ["Some sources failed. Check the local server logs."] if stats.failed else []
            return {"ok": stats.failed == 0, **result}
        except ServiceBusy as e:
            raise HTTPException(409, _BUSY_ERROR) from e
        except CorpusRecoveryRequired as e:
            raise HTTPException(409, _RECOVERY_ERROR) from e
        except Exception as e:
            log.exception("index failed")
            raise HTTPException(500, "Indexing failed. Check the local server logs.") from e

    def active_staging() -> UploadStaging:
        if not server.uploads_enabled:
            raise HTTPException(404, "Local file staging is disabled.")
        if staging is None:
            raise HTTPException(503, "Local upload staging is unavailable.")
        return staging

    @app.exception_handler(UploadError)
    async def upload_error(_request: Request, exc: UploadError) -> JSONResponse:
        return _error(exc.status, str(exc))

    @app.get("/api/uploads")
    def list_uploads() -> dict[str, Any]:
        return {
            "enabled": server.uploads_enabled, "available": staging is not None,
            "index_allowed": staging is not None and svc.cfg.runtime.offline,
            "extensions": sorted(UPLOAD_EXTENSIONS),
            "max_file_bytes": server.upload_max_file_bytes,
            "max_total_bytes": server.upload_max_total_bytes,
            "max_files": server.upload_max_files,
            "preview_max_file_bytes": MAX_PREVIEW_FILE_BYTES,
            "uploads": staging.list() if staging is not None else [],
        }

    @app.post("/api/uploads")
    async def stage_upload(request: Request, filename: str) -> dict[str, Any]:
        store = active_staging()
        declared = request.headers.get("content-length")
        upload = await store.stage(filename, request.stream(), int(declared) if declared is not None else None)
        return upload.public()

    @app.post("/api/uploads/discard")
    def discard_upload(req: UploadSelectionRequest) -> dict[str, bool]:
        active_staging().discard(req.upload_id)
        return {"ok": True}

    @app.post("/api/uploads/preview")
    def preview_upload(req: UploadSelectionRequest) -> dict[str, Any]:
        store = active_staging()
        if not preview_slots.acquire(blocking=False):
            raise HTTPException(409, "Local previews are busy; retry after they complete.")
        try:
            with store.claim([req.upload_id]) as uploads:
                return preview_staged_upload(uploads[0], svc.cfg)
        finally:
            preview_slots.release()

    @app.post("/api/uploads/index")
    def index_uploads(req: UploadIndexRequest) -> dict[str, Any]:
        store = active_staging()
        if not svc.cfg.runtime.offline:
            raise HTTPException(409, "Upload indexing requires the offline runtime policy.")
        try:
            with store.claim(req.upload_ids) as uploads:
                stats = svc.index_uploaded_paths(uploads, preview_bindings=req.preview_bindings)
                result = asdict(stats)
                if stats.failed:
                    result["errors"] = ["Some staged files could not be indexed. Check the local server logs."]
                else:
                    store.consume(uploads)
                return {"ok": stats.failed == 0, **result}
        except ServiceBusy as e:
            raise HTTPException(409, _BUSY_ERROR) from e
        except UploadError:
            raise
        except CorpusRecoveryRequired as e:
            raise HTTPException(409, _RECOVERY_ERROR) from e
        except Exception as e:
            log.warning("staged upload indexing failed (%s)", type(e).__name__)
            raise HTTPException(500, "Upload indexing failed. Check the local server logs.") from e

    @app.post("/api/crawl")
    def crawl(req: CrawlRequest) -> dict[str, Any]:
        try:
            stats = svc.ingest_url(req.url, depth=req.depth, max_pages=req.max_pages)
            result = asdict(stats)
            if "errors" in result:
                result["errors"] = ["Some sources failed. Check the local server logs."] if stats.failed else []
            return {"ok": stats.failed == 0, **result}
        except ServiceBusy as e:
            raise HTTPException(409, _BUSY_ERROR) from e
        except CorpusRecoveryRequired as e:
            raise HTTPException(409, _RECOVERY_ERROR) from e
        except Exception as e:
            log.exception("crawl failed")
            raise HTTPException(500, "Crawl failed. Check the local server logs.") from e

    @app.post("/api/query")
    def query(req: QueryRequest) -> StreamingResponse:
        if req.mode.lower() not in ALL_MODES or not req.question.strip():
            raise HTTPException(422, "valid mode and nonempty question required")
        if req.record_answer_packet and not req.inspect_citations:
            raise HTTPException(422, "Recording an answer packet requires citation inspection.")
        if req.metadata_filter is not None and req.mode.lower() not in {"lexical", "vector", "hybrid"}:
            raise HTTPException(422, "Metadata filters require explicit lexical, vector, or hybrid mode.")

        collection_requested = bool({"collection_id", "collection_version"} & req.model_fields_set)
        if collection_requested:
            if not collection_picker_allowed():
                raise HTTPException(404, "Collection queries are disabled or require a configured access token.")
            if (
                req.collection_id is None or req.collection_version is None
                or req.mode.lower() not in {"lexical", "vector", "hybrid"}
                or req.metadata_filter is not None or req.session_id is not None
            ):
                raise HTTPException(422, "An exact collection ID/version and explicit direct mode are required; no other metadata filter or session.")

        def sse():
            filter_options = {"metadata_filter": req.metadata_filter} if req.metadata_filter is not None else {}
            if collection_requested:
                filter_options.update(collection_id=req.collection_id, collection_version=req.collection_version)
            if req.record_answer_packet:
                filter_options["record_answer_packet"] = True
            events = svc.stream_query(
                req.question, mode=req.mode, top_k=req.top_k,
                use_cache=False if collection_requested else req.use_cache, session_id=req.session_id,
                inspect_citations=req.inspect_citations,
                **filter_options,
            )
            try:
                for event in events:
                    if event.get("type") == "error":
                        code = event.get("code")
                        message = _QUERY_PUBLIC_ERRORS.get(code, _QUERY_ERROR) if isinstance(code, str) else _QUERY_ERROR
                        event = {"type": "error", "message": message}
                        if isinstance(code, str) and code in _QUERY_PUBLIC_ERRORS:
                            event["code"] = code
                    elif event.get("type") == "done" and event.get("error"):
                        code = event.get("error_code") or event.get("code")
                        message = _QUERY_PUBLIC_ERRORS.get(code, _QUERY_ERROR) if isinstance(code, str) else _QUERY_ERROR
                        event = {"type": "done", "answer": "", "citations": [], "steps": [], "error": message}
                        if isinstance(code, str) and code in _QUERY_PUBLIC_ERRORS:
                            event["error_code"] = code
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except ServiceBusy:
                yield f"data: {json.dumps({'type': 'error', 'message': _BUSY_ERROR})}\n\n"
            except CollectionUnavailable:
                yield f"data: {json.dumps({'type': 'error', 'code': 'collection_scope_unavailable', 'message': _COLLECTION_ERROR})}\n\n"
            except Exception:
                log.exception("query crashed")
                yield f"data: {json.dumps({'type': 'error', 'message': _QUERY_ERROR})}\n\n"
            finally:
                events.close()
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/citations/{scope}/{ref}")
    def citation(scope: str, ref: str) -> dict[str, Any]:
        try:
            result = svc.inspect_citation(scope, ref)
        except ServiceBusy as e:
            raise HTTPException(409, _BUSY_ERROR) from e
        except CitationStale as e:
            raise HTTPException(410, "The indexed corpus changed; this excerpt is stale.") from e
        if result is None:
            raise HTTPException(404, "This citation excerpt is unavailable or expired.")
        return {"scope": scope, "kind": "recorded_excerpt", "citation": result}

    @app.post("/api/evidence-packet")
    def evidence_packet(req: EvidencePacketRequest) -> JSONResponse:
        try:
            packet = svc.export_evidence_packet(req.scope, req.refs, include_answer=req.include_answer)
        except ServiceBusy as e:
            raise HTTPException(409, _BUSY_ERROR) from e
        except CitationStale as e:
            raise HTTPException(410, "The indexed corpus changed; these excerpts are stale.") from e
        except EvidencePacketError as e:
            raise HTTPException(e.status, str(e)) from e
        if packet is None:
            raise HTTPException(404, "Recorded evidence is unavailable or expired for this answer.")
        return JSONResponse(packet, headers={
            "Cache-Control": "no-store", "Content-Disposition": 'attachment; filename="lightstack-evidence.json"',
        })

    static_dir = Path(__file__).parent / "static"
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="ui")
    return app
