"""LightStack CLI."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="lightstack",
    help="Hybrid Agentic RAG: lexical + vector + GraphRAG + SQL under one agent.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
_root_config: ContextVar[Path | None] = ContextVar("lightstack_cli_config", default=None)


def _effective_config(config: str | Path | None) -> str | Path | None:
    """Use a command-specific override or the current invocation's root option."""
    if config is not None:
        return config
    return _root_config.get()


def _service(config: str | Path | None):
    from .service import LightStack

    return LightStack(_effective_config(config))


@app.callback()
def cli_root(
    ctx: typer.Context,
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to lightstack.yaml"),
):
    # Typer can use its own Click implementation; do not consult external
    # Click globals. Scope the option to this invocation and reset on close.
    token = _root_config.set(config)
    ctx.call_on_close(lambda: _root_config.reset(token))


@app.command()
def index(
    paths: list[str] = typer.Argument(..., help="Files or directories to index"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", "-r"),
    enrich: bool = typer.Option(
        False, "--enrich", help="LLM contextual chunk enrichment (slower, better recall)"
    ),
    graph: bool = typer.Option(True, "--graph/--no-graph", help="Entity/relation extraction for GraphRAG"),
    force: bool = typer.Option(False, "--force", help="Re-index even if unchanged"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Index documents (PDF/DOCX/PPTX/MD/code/web-saved HTML...)."""
    svc = _service(config)
    with console.status("[bold]indexing…"):
        stats = svc.ingest(paths, recursive=recursive, enrich=enrich, with_graph=graph, force=force)
    color = "red" if stats.failed else "green"
    console.print(f"[{color}]{stats.summary()}[/{color}]")
    if stats.errors:
        for err in stats.errors[:10]:
            console.print(f"  [dim]! {err}[/dim]")
        raise typer.Exit(1)


@app.command()
def crawl(
    url: str = typer.Argument(...),
    depth: int = typer.Option(1, help="Link-follow depth"),
    max_pages: int = typer.Option(10),
    enrich: bool = typer.Option(False, "--enrich"),
    graph: bool = typer.Option(True, "--graph/--no-graph"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Crawl a website (same-domain) and index the pages."""
    svc = _service(config)
    with console.status("[bold]crawling…"):
        stats = svc.ingest_url(url, depth=depth, max_pages=max_pages, enrich=enrich)
    console.print(f"[green]{stats.summary()}[/green]")


@app.command()
def query(
    question: list[str] = typer.Argument(...),
    mode: str = typer.Option(
        "auto",
        help="auto|agentic|hybrid|vector|lexical|graph|global|sql — see `lightstack modes`",
    ),
    top_k: int = typer.Option(None, help="Override top_k"),
    stream: bool = typer.Option(True, "--stream/--no-stream"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass the semantic response cache"),
    receipt: bool = typer.Option(False, "--receipt", help="Retain a redacted local aggregate receipt for this turn only"),
    session: str = typer.Option(None, "--session", "-s", help="Session id: enables follow-up memory ('it', 'that' resolve)"),
    collection_id: str | None = typer.Option(None, "--collection-id", help="Exact saved local collection ID"),
    collection_version: int | None = typer.Option(None, "--collection-version", help="Exact current collection version"),
    show_citations: bool = typer.Option(True, "--citations/--no-citations"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """Ask a question through the selected pipeline."""
    from .document_collections import CollectionUnavailable
    from .errors import LightStackError
    from .service import ServiceBusy

    collection_requested = collection_id is not None or collection_version is not None
    if collection_requested and (
        collection_id is None or collection_version is None or session is not None
        or mode.lower() not in {"lexical", "vector", "hybrid"}
    ):
        typer.echo("Collections require an exact ID and version, explicit lexical/vector/hybrid mode, and no session.", err=True)
        raise typer.Exit(2)
    svc = _service(config)
    q = " ".join(question)
    options = {"record_receipt": True} if receipt else {}
    if collection_requested:
        options.update(collection_id=collection_id, collection_version=collection_version)

    try:
        if not stream:
            answer = svc.query(q, mode=mode, top_k=top_k, session_id=session, use_cache=not no_cache, **options)
            console.print(answer.text)
            if show_citations and answer.citations:
                _print_citations(answer.citations)
            return

        citations = []
        failed = terminal = False
        for event in svc.stream_query(q, mode=mode, top_k=top_k, use_cache=not no_cache, session_id=session, **options):
            etype = event["type"]
            if etype == "start":
                cached_note = " [yellow](cached)[/yellow]" if event.get("cached") else ""
                console.print(
                    f"[dim]mode={event['mode']} tools={', '.join(event['tools'])}{cached_note}[/dim]"
                )
            elif etype == "tool_start":
                args_preview = json.dumps(event.get("args", {}))[:120]
                console.print(f"[cyan]→ {event['name']}[/cyan] [dim]{args_preview}[/dim]")
            elif etype == "tool_end":
                console.print(f"[cyan]✓ {event['name']}[/cyan] [dim]{event.get('preview', '')[:160]}[/dim]")
            elif etype == "error":
                failed = True
                if collection_requested:
                    typer.echo("Scoped collection query unavailable.", err=True)
                elif event.get("code") == "corpus_recovery_required":
                    typer.echo("The indexed corpus needs recovery. Use index-doctor or index-recovery-plan.", err=True)
                else:
                    typer.echo("Query failed. Check the local server logs.", err=True)
            elif etype == "clarify":
                terminal = True
                typer.echo(str(event.get("question") or event.get("message") or "Please clarify your question."))
            elif etype == "done":
                terminal = True
                if event.get("error"):
                    if not failed:
                        typer.echo("Query failed. Check the local server logs.", err=True)
                    failed = True
                text = event.get("answer", "")
                if text and not failed:
                    console.print()
                    console.print(text)
                citations = event.get("citations", [])

        if failed or not terminal:
            if not failed:
                typer.echo("Query ended before a terminal result.", err=True)
            raise typer.Exit(2)
        if show_citations and citations:
            _print_citations(citations)
    except (LightStackError, CollectionUnavailable, ServiceBusy) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None


def _print_citations(citations):
    from rich.text import Text

    from .provenance import format_locator

    table = Table(title="Sources", show_lines=False)
    table.add_column("ref", style="bold cyan")
    table.add_column("title", max_width=40)
    table.add_column("source", max_width=60, overflow="fold")
    table.add_column("location", max_width=40, overflow="fold")
    for c in citations:
        title = c["title"] if isinstance(c, dict) else c.title
        source = c["source"] if isinstance(c, dict) else c.source
        ref_id = c["ref_id"] if isinstance(c, dict) else c.ref_id
        locator = c.get("locator") if isinstance(c, dict) else getattr(c, "locator", None)
        table.add_row(
            Text(str(ref_id)), Text(str(title)), Text(str(source)),
            Text(format_locator(locator) or "File-level only"),
        )
    console.print(table)


@app.command()
def serve(
    host: str | None = typer.Option(None),
    port: int | None = typer.Option(None),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Start the web UI + API server."""
    import uvicorn

    from .web.app import create_app

    svc = _service(config)
    host = host or svc.cfg.server.host
    port = port or svc.cfg.server.port
    web_app = create_app(svc)
    console.print(f"[bold green]LightStack UI → http://{host}:{port}[/bold green]")
    uvicorn.run(web_app, host=host, port=port, log_level="info")


@app.command("modes")
def modes_list():
    """List every retrieval mode and what it does."""
    from .service import MODE_CATALOG

    table = Table(title="LightStack retrieval modes")
    table.add_column("mode", style="bold cyan")
    table.add_column("kind")
    table.add_column("what it does", max_width=70, overflow="fold")
    table.add_column("tools / pipeline")
    for m in MODE_CATALOG:
        detail = ", ".join(m.get("tools", m.get("pipeline", [])))
        table.add_row(m["id"], m["kind"], m["description"], detail)
    console.print(table)


@app.command()
def status(config: Path | None = typer.Option(None, "--config", "-c", hidden=True)):
    """Show index/store/provider status."""
    svc = _service(config)
    info = svc.status()
    table = Table(title="LightStack status")
    table.add_column("key", style="bold")
    table.add_column("value")
    for k, v in info.items():
        table.add_row(k, json.dumps(v) if isinstance(v, dict) else str(v))
    console.print(table)


@app.command("runtime-doctor")
def runtime_doctor_command(
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Inspect configured local runtime artifacts without loading models or contacting endpoints."""
    from .config import load_config
    from .errors import LightStackError
    from .runtime_policy import inspect_runtime

    try:
        report = inspect_runtime(load_config(_effective_config(config)))
    except LightStackError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))
    if any(check["status"] == "missing" for check in report["checks"].values()):
        raise typer.Exit(1)


@app.command("index-doctor")
def index_doctor_command(
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
    root: Path | None = typer.Option(None, "--root", help="Inspect this explicit local index directory"),
    verify_chunk_evidence: bool = typer.Option(False, "--verify-chunk-evidence", help="Compare stored text, title, source and locator metadata across both chunk stores."),
):
    """Read-only bounded local index inspection (no repair or providers)."""
    from .config import load_config
    from .index_doctor import inspect_index

    directory = root if root is not None else load_config(_effective_config(config)).resolved_root()
    report = inspect_index(directory, verify_chunk_evidence=verify_chunk_evidence)
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))
    if report["status"] != "healthy":
        raise typer.Exit(1)


@app.command("index-remove-preview")
def index_remove_preview_command(
    document_id: str = typer.Argument(..., help="Exact indexed document ID"),
    expected_revision: str | None = typer.Option(None, "--expected-revision", help="Exact ready revision"),
    writers_stopped: bool = typer.Option(False, "--writers-stopped", help="Confirm all writers are stopped"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Inspect removal preconditions, without deleting or authorizing anything."""
    from .config import load_config
    from .errors import ConfigError
    from .indexed_removal import RemovalPreviewUnavailable, preview_indexed_removal

    try:
        cfg = load_config(_effective_config(config))
        report = preview_indexed_removal(
            cfg.resolved_root(), document_id, expected_revision=expected_revision,
            graph_enabled=cfg.graph.enabled, graph_backend=cfg.graph.backend,
            writers_stopped=writers_stopped,
        )
    except RemovalPreviewUnavailable as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    except (ConfigError, OSError, ValueError, TypeError):
        typer.echo("Indexed removal preview configuration is unavailable.", err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))
    if report["state"] != "eligible_for_review":
        raise typer.Exit(1)


@app.command("ann-status")
def ann_status_command(config: Path | None = typer.Option(None, "--config", "-c", hidden=True)):
    """Read local ANN eligibility; never load a model or build an index."""
    from .errors import LightStackError

    try:
        report = _service(config).ann_status()
    except LightStackError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("ann-build")
def ann_build_command(
    partitions: int = typer.Option(8, "--partitions", help="IVF partition count (4-64)"),
    nprobes: int = typer.Option(4, "--nprobes", help="Fixed probe count (at least four)"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Explicitly build the local owned IVF_FLAT/L2 derivative; never replace one."""
    from .errors import LightStackError

    try:
        report = _service(config).build_ann(partitions=partitions, nprobes=nprobes)
    except LightStackError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("index-backup")
def index_backup_command(
    destination: Path = typer.Argument(..., help="New local ZIP outside the index root"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
    root: Path | None = typer.Option(None, "--root", help="Explicit local index directory"),
    writers_stopped: bool = typer.Option(False, "--writers-stopped", help="Confirm all index writers are stopped"),
    version: int = typer.Option(1, "--version", help="Logical backup version (1 or 2)"),
):
    """Export committed lexical/vector evidence to a new sensitive local archive."""
    from .config import load_config
    from .index_backup import BackupError, export_index_backup

    directory = root if root is not None else load_config(_effective_config(config)).resolved_root()
    try:
        result = export_index_backup(directory, destination, writers_stopped=writers_stopped, version=version)
    except BackupError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("index-backup-verify")
def index_backup_verify_command(
    archive: Path = typer.Argument(..., help="Explicit local logical ZIP"),
):
    """Verify backup structure and internal hashes without extracting or restoring."""
    from .index_backup import BackupError, verify_index_backup

    try:
        result = verify_index_backup(archive)
    except BackupError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("index-backup-restore")
def index_backup_restore_command(
    archive: Path = typer.Argument(..., help="Verified local v1/v2 logical ZIP"),
    destination: Path = typer.Argument(..., help="New nonexistent local index directory"),
    writers_stopped: bool = typer.Option(False, "--writers-stopped", help="Confirm all index writers are stopped"),
):
    """Restore only into a new root; never overwrite or switch the configured index."""
    from .index_backup import BackupError
    from .index_restore import restore_index_backup

    try:
        result = restore_index_backup(archive, destination, writers_stopped=writers_stopped)
    except BackupError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("retrieval-experiment")
def retrieval_experiment_command(
    cases_file: Path = typer.Argument(..., help="Explicit local labeled experiment YAML"),
    profiles: list[str] = typer.Option([], "--profile", help="Repeat to select declared profiles"),
    baseline: str = typer.Option("hybrid_serial", "--baseline", help="One of the selected profiles"),
    top_k: int = typer.Option(8, "--top-k", min=1, max=64),
    writers_stopped: bool = typer.Option(False, "--writers-stopped", help="Confirm all index writers are stopped"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Run a paired retrieval-only experiment; report bounded aggregate metrics only."""
    from .config import load_config
    from .eval.experiment_matrix import (
        PROFILES,
        MatrixError,
        load_experiment_cases,
        run_experiment_matrix,
    )
    from .service import LightStack

    try:
        if not writers_stopped:
            raise MatrixError("stop all index writers and explicitly confirm --writers-stopped")
        cases = load_experiment_cases(cases_file)
        cfg = load_config(_effective_config(config)).resolve_providers()
        root = cfg.resolved_root()
        if root.is_symlink() or not root.is_dir():
            raise MatrixError("experiment requires an existing local index directory")
        report = run_experiment_matrix(
            LightStack(cfg), cases, variants=profiles or PROFILES,
            baseline=baseline, top_k=top_k,
        )
    except MatrixError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except Exception:
        typer.echo("experiment configuration or local corpus unavailable", err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("score-evidence")
def score_evidence_command(
    bundle: Path = typer.Argument(..., help="Explicit local annotated multi-evidence JSON bundle"),
):
    """Score supplied local annotations; no retrieval, generation, judge or remote model."""
    from .eval.multi_evidence import MultiEvidenceError, score_multi_evidence_file

    try:
        report = score_multi_evidence_file(bundle)
    except MultiEvidenceError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("score-calibration")
def score_calibration_command(
    fixture: Path = typer.Argument(..., help="Explicit local labeled train/held-out calibration JSON"),
):
    """Report empirical held-out reliability for one score profile; never activate it."""
    from .eval.calibration import CalibrationError, score_calibration_file

    try:
        report = score_calibration_file(fixture)
    except CalibrationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("score-citation-fidelity")
def score_citation_fidelity_command(
    bundle: Path = typer.Argument(..., help="Explicit local citation fidelity JSON bundle"),
):
    """Audit literal citation excerpts against supplied extracted spans; no model or source-file reads."""
    from .eval.citation_fidelity import CitationFidelityError, score_citation_fidelity_file

    try:
        report = score_citation_fidelity_file(bundle)
    except CitationFidelityError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("index-recovery-plan")
def index_recovery_plan_command(
    root: Path | None = typer.Option(None, "--root", help="Inspect this index directory"),
    writers_stopped: bool = typer.Option(False, "--writers-stopped", help="Confirm all index writers are stopped"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Print read-only recovery recommendations; never repair or change markers."""
    from .config import load_config
    from .recovery_plan import plan_index_recovery

    directory = root if root is not None else load_config(_effective_config(config)).resolved_root()
    report = plan_index_recovery(directory, writers_stopped=writers_stopped)
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


def _collection_output(action):
    from .document_collections import CollectionUnavailable
    from .service import ServiceBusy

    try:
        result = action()
    except (CollectionUnavailable, ServiceBusy) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("sources")
def sources_list(config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True)):
    """List sanitized exact indexed source IDs from a ready local corpus."""
    from .errors import LightStackError

    try:
        result = _service(config).source_inventory()
    except LightStackError:
        typer.echo("Indexed source inventory unavailable. Check corpus readiness.", err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("collections")
def collections_list(config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True)):
    """List local retrieval scope definitions and explicit stale members, not ACLs."""
    _collection_output(lambda: _service(config).list_collections())


@app.command("collection-create")
def collection_create(
    name: str = typer.Argument(...),
    doc_ids: list[str] = typer.Option(..., "--doc-id", help="Repeat for each exact indexed document ID"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """Create one local retrieval scope definition."""
    _collection_output(lambda: _service(config).create_collection(name, doc_ids))


@app.command("collection-update")
def collection_update(
    collection_id: str = typer.Argument(...),
    version: int = typer.Option(..., "--version", help="Exact current collection version"),
    name: str = typer.Option(..., "--name"),
    doc_ids: list[str] = typer.Option(..., "--doc-id", help="Complete replacement list of exact indexed IDs"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """Explicitly replace a versioned collection definition."""
    _collection_output(lambda: _service(config).update_collection(collection_id, version, name=name, doc_ids=doc_ids))


@app.command("collection-delete")
def collection_delete(
    collection_id: str = typer.Argument(...),
    version: int = typer.Option(..., "--version", help="Exact current collection version"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """Delete only a local collection definition, never indexed documents."""
    _collection_output(lambda: _service(config).delete_collection(collection_id, version))


@app.command("source-reconcile")
def source_reconcile_command(
    folder: Path = typer.Argument(..., help="Explicit local source folder to inspect"),
    root: Path | None = typer.Option(None, "--root", help="Inspect this committed index directory"),
    writers_stopped: bool = typer.Option(False, "--writers-stopped", help="Confirm all index writers are stopped"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Compare exact source bytes to committed receipts; dry run only."""
    from .config import load_config
    from .errors import LightStackError
    from .source_reconciliation import reconcile_index

    try:
        directory = root if root is not None else load_config(_effective_config(config)).resolved_root()
        report = reconcile_index(directory, folder, writers_stopped=writers_stopped)
    except LightStackError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(report.report(), ensure_ascii=True, indent=2))


@app.command("revision-pin")
def revision_pin_command(
    document_id: str = typer.Argument(..., help="Exact committed indexed document ID"),
    root: Path | None = typer.Option(None, "--root", help="Inspect this committed local index directory"),
    writers_stopped: bool = typer.Option(False, "--writers-stopped", help="Confirm all index writers are stopped"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Print metadata-only byte revision pin; no source copy or automatic history."""
    from .config import load_config
    from .errors import LightStackError
    from .revision_compare import read_committed_revision_pin

    try:
        directory = root.absolute() if root is not None else load_config(_effective_config(config)).resolved_root()
        pin = read_committed_revision_pin(directory, document_id, writers_stopped=writers_stopped)
    except LightStackError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(pin.metadata(), ensure_ascii=True, indent=2))


@app.command("compare-pinned")
def compare_pinned_command(
    old: Path = typer.Argument(..., help="Explicit retained old local UTF-8 artifact"),
    new: Path = typer.Argument(..., help="Explicit new local UTF-8 artifact"),
    old_pin: Path = typer.Option(..., "--old-pin", help="Explicit old revision pin JSON"),
    new_pin: Path = typer.Option(..., "--new-pin", help="Explicit new revision pin JSON"),
):
    """Compare exact pinned local artifacts; no index, model or historical retention."""
    from .revision_compare import (
        RevisionCompareError,
        compare_pinned_revisions,
        read_revision_pin_file,
    )

    try:
        result = compare_pinned_revisions(
            old, new, read_revision_pin_file(old_pin), read_revision_pin_file(new_pin),
        )
    except RevisionCompareError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("query-as-of")
def query_as_of_command(
    family_file: Path = typer.Argument(..., help="Explicit local operator-declared version family JSON"),
    as_of: str = typer.Argument(..., help="Exact effective calendar date YYYY-MM-DD"),
    question: list[str] = typer.Argument(...),
    mode: str = typer.Option("lexical", "--mode", help="Explicit lexical | vector | hybrid only"),
    top_k: int = typer.Option(8, "--top-k", min=1, max=50),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Query one exact explicitly indexed version locally; no auto/history/cache fallback."""
    from .as_of_query import query_as_of, read_version_family_file
    from .config import load_config
    from .errors import LightStackError
    from .service import LightStack
    from .version_family import AsOfUnavailable

    try:
        if mode not in {"lexical", "vector", "hybrid"}:
            raise AsOfUnavailable("as-of queries require explicit lexical, vector or hybrid mode")
        family = read_version_family_file(family_file)
        cfg = load_config(_effective_config(config)).resolve_providers()
        if not cfg.runtime.offline:
            raise AsOfUnavailable("as-of queries require explicit offline runtime policy")
        root = cfg.resolved_root()
        if root.is_symlink() or not root.is_dir():
            raise AsOfUnavailable("as-of queries require an existing local index directory")
        result = query_as_of(LightStack(cfg), family, as_of, " ".join(question), mode=mode, top_k=top_k)
    except LightStackError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    except Exception:
        typer.echo("exact as-of query unavailable", err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("inspect-pdf-layout")
def inspect_pdf_layout_command(
    file: Path = typer.Argument(..., help="Explicit local PDF to inspect"),
    page: int = typer.Argument(..., help="One-based physical PDF page number", min=1, max=2000),
    language: str = typer.Option("eng", "--language", help="Already installed Tesseract language(s)"),
    dpi: int = typer.Option(220, "--dpi", min=96, max=300),
    native_text_boxes: bool = typer.Option(False, "--native-text-boxes", help="Include native PDF text-layer boxes"),
):
    """Inspect local page geometry, without touching an index or model."""
    from .ingestion.pdf_layout_inspection import LayoutInspectionError, inspect_pdf_layout
    from .ingestion.pdf_ocr import OcrOptions

    try:
        result = inspect_pdf_layout(
            file, page, options=OcrOptions(language=language, dpi=dpi),
            native_text_boxes=native_text_boxes,
        )
    except (LayoutInspectionError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("receipts")
def receipts_command(
    root: Path | None = typer.Option(None, "--root", help="Explicit local index directory"),
    limit: int = typer.Option(64, "--limit", min=1, max=128),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Read bounded redacted operational receipts only (not raw traces)."""
    from .config import load_config
    from .operational_receipts import ReceiptError, ReceiptStore

    try:
        directory = root if root is not None else load_config(_effective_config(config)).resolved_root()
        records = ReceiptStore(directory, enabled=True, keep=limit).read()
    except ReceiptError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except Exception:
        typer.echo("local operational receipts unavailable", err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps({"receipts": records}, ensure_ascii=True, indent=2))


def _job_output(action):
    from .ingestion_jobs import JobError
    from .publication_guard import CorpusRecoveryRequired

    try:
        result = action()
    except (JobError, CorpusRecoveryRequired) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except Exception:
        typer.echo("local ingestion job unavailable", err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


def _job_metadata(config, action, *, read_only=False):
    from .config import load_config
    from .ingestion_jobs import IngestionJobLedger

    root = load_config(_effective_config(config)).resolved_root()
    with IngestionJobLedger(root, create=False, read_only=read_only) as ledger:
        return action(ledger)


def _job_service(config):
    from .config import load_config
    from .ingestion_jobs import JobError

    root = load_config(_effective_config(config)).resolved_root()
    if not root.is_dir():
        raise JobError("local ingestion job directory does not exist")
    return _service(config)


@app.command("job-enqueue")
def job_enqueue_command(
    request_id: str = typer.Argument(..., help="Opaque unique request identity for idempotency"),
    paths: list[Path] = typer.Argument(..., help="Explicit selected local files"),
    force: bool = typer.Option(False, "--force"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Queue exact local source receipts; no parsing, model calls or background job."""
    _job_output(lambda: _service(config).enqueue_ingestion_job(request_id, paths, force=force))


@app.command("job-status")
def job_status_command(
    job_id: str | None = typer.Argument(None),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Inspect private local job metadata without executing or reading source files."""
    def status(ledger):
        return {
            "jobs": [ledger.inspect(job_id)] if job_id is not None else ledger.list_jobs(),
            "unconfirmed_previous_owners": [row["job_id"] for row in ledger.inspect_restart()],
            "publication_reviews_pending": ledger.inspect_publication_reviews(),
        }

    _job_output(lambda: _job_metadata(config, status, read_only=True))


@app.command("job-run-next")
def job_run_next_command(
    job_id: str = typer.Argument(...),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Run exactly one explicit local file under the index writer gate."""
    _job_output(lambda: _job_service(config).run_next_ingestion_job(job_id))


@app.command("job-cancel")
def job_cancel_command(
    job_id: str = typer.Argument(...),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Stop pending files after an active file's commit boundary."""
    _job_output(lambda: _job_metadata(config, lambda ledger: ledger.request_cancel(job_id)))


@app.command("job-interrupt")
def job_interrupt_command(
    job_id: str = typer.Argument(...),
    previous_owner_stopped: bool = typer.Option(False, "--previous-owner-stopped"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Mark an unconfirmed previous-owner job interrupted after explicit confirmation."""
    _job_output(lambda: _job_metadata(
        config, lambda ledger: ledger.interrupt_stale(job_id, previous_owner_stopped=previous_owner_stopped),
    ))


@app.command("job-review")
def job_review_command(
    job_id: str = typer.Argument(...),
    publication_reviewed: bool = typer.Option(False, "--publication-reviewed"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Acknowledge reviewed uncertainty; does not prove or repair index readiness."""
    _job_output(lambda: _job_metadata(
        config, lambda ledger: ledger.acknowledge_publication_review(job_id, publication_reviewed=publication_reviewed),
    ))


@app.command("job-retry")
def job_retry_command(
    job_id: str = typer.Argument(...),
    request_id: str = typer.Argument(..., help="New opaque idempotency identity"),
    publication_reviewed: bool = typer.Option(False, "--publication-reviewed"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Revalidate unfinished source receipts and queue a new linked job; never run it."""
    _job_output(lambda: _job_service(config).retry_ingestion_job(
        job_id, request_id, publication_reviewed=publication_reviewed,
    ))


@app.command()
def reset(
    yes: bool = typer.Option(False, "--yes", "-y", prompt=False),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Delete all indexes."""
    if not yes:
        confirm = typer.confirm("Delete ALL indexes?")
        if not confirm:
            raise typer.Abort()
    svc = _service(config)
    svc.reset()
    console.print("[green]indexes cleared[/green]")


@app.command("db")
def db_register(
    name: str = typer.Argument(...),
    url: str = typer.Argument(..., help="SQLAlchemy URL, e.g. sqlite:///D:/data/app.db"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Register a database for the sql_query tool."""
    from .config import load_config, save_config

    cfg_path = _effective_config(config) or (Path("lightstack.yaml") if Path("lightstack.yaml").exists() else None)
    cfg = load_config(cfg_path)
    cfg.databases[name] = url
    target = cfg_path or "lightstack.yaml"
    save_config(cfg, target)
    console.print(f"[green]registered {name} → {url} in {target}[/green]")


@app.command("table-stat")
def table_stat_command(
    file: Path = typer.Argument(..., help="Explicit local CSV or XLSX file"),
    column: str = typer.Option(..., "--column", help="Exact column header"),
    operation: str = typer.Option(..., "--operation", help="COUNT | SUM | MIN | MAX | AVG"),
    sheet: str | None = typer.Option(None, "--sheet", help="Exact worksheet (XLSX only)"),
    cell_range: str | None = typer.Option(None, "--range", help="Rectangle including header, e.g. A1:D20"),
):
    """Return deterministic local table arithmetic as exact JSON."""
    from .tables import TableError, table_stat

    try:
        result = table_stat(file, column=column, operation=operation, sheet=sheet, cell_range=cell_range)
    except TableError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("indexed-table-stat")
def indexed_table_stat_command(
    document_id: str = typer.Argument(..., help="Exact local indexed table document ID"),
    revision: str = typer.Option(..., "--revision", help="Explicit current ready publication revision"),
    column: str = typer.Option(..., "--column", help="Exact column header"),
    operation: str = typer.Option(..., "--operation", help="COUNT | SUM | MIN | MAX | AVG"),
    sheet: str | None = typer.Option(None, "--sheet", help="Exact worksheet (XLSX only)"),
    cell_range: str | None = typer.Option(None, "--range", help="Rectangle including header"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Compute exact local source arithmetic at an explicit indexed revision."""
    from .as_of_query import _committed_manifest
    from .config import load_config
    from .indexed_table_stat import indexed_table_stat
    from .service import LightStack
    from .tables import TableError

    try:
        cfg = load_config(_effective_config(config))
        # Refuse a missing or stale root before any lazy service constructor
        # can create directories. Admission is repeated under the read gate.
        ready, _ = _committed_manifest(cfg.resolved_root())
        if ready != revision:
            raise TableError("selected indexed table revision is stale")
        result = indexed_table_stat(
            LightStack(cfg), document_id, expected_revision=revision,
            column=column, operation=operation, sheet=sheet, cell_range=cell_range,
        )
    except TableError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    except Exception:
        typer.echo("exact indexed table arithmetic is unavailable", err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("lookup-quote")
def lookup_quote_command(
    document_id: str = typer.Argument(..., help="Exact stored indexed document ID"),
    quote: str = typer.Argument(..., help="Exact literal Unicode quote (no normalization)"),
    revision: str = typer.Option(..., "--revision", help="Explicit committed ready publication revision"),
    record_kind: str = typer.Option(..., "--kind", help="Explicit chunk | page stored record kind"),
    context_chars: int = typer.Option(80, "--context-chars", min=0, max=128),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Locate every exact quote in bounded stored records, without source/model access."""
    from .as_of_query import _committed_manifest
    from .config import load_config
    from .indexed_quote import QuoteUnavailable, lookup_indexed_quote
    from .service import LightStack

    try:
        cfg = load_config(_effective_config(config))
        ready, _ = _committed_manifest(cfg.resolved_root())
        if ready != revision:
            raise QuoteUnavailable("selected indexed quote revision is stale")
        result = lookup_indexed_quote(
            LightStack(cfg), document_id, quote, expected_revision=revision,
            record_kind=record_kind, context_chars=context_chars,
        )
    except QuoteUnavailable as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    except Exception:
        typer.echo("exact indexed quote lookup is unavailable", err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("compare")
def compare(
    old: Path = typer.Argument(..., help="Original local UTF-8 text file"),
    new: Path = typer.Argument(..., help="Updated local UTF-8 text file"),
    json_output: bool = typer.Option(True, "--json", help="Print structured JSON (default)"),
):
    """Compare two bounded local text files without any models or indexes.

    JSON includes byte identities, total line-change counts and one-based line
    hunks. If truncated is true, some hunks or their contents are omitted.
    Differences and truncated outputs are successful comparisons (exit 0).
    Unsupported or unreadable inputs exit 2.
    """
    from .comparison import CompareError, compare_files

    try:
        result = compare_files(old, new)
    except CompareError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    # JSON is always written directly; document text is not Rich markup.
    # --json is accepted for compatibility with explicit machine-output calls.
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command()
def eval(
    golden: Path = typer.Argument(..., help="YAML golden set"),
    k: int = typer.Option(8, help="Retrieval cutoff"),
    config: Path | None = typer.Option(None, "--config", "-c", hidden=True),
):
    """Run retrieval/generation evaluation against a golden set."""
    from .eval.harness import run_eval

    svc = _service(config)
    report = run_eval(svc, golden, k=k)
    if report.get("locator_labeled_cases"):
        console.print("[dim]Exact locator metrics are reported above. Exit status checks document hit rate, not locator qualification.[/dim]")
    hit_rate = report["hit_rate"]
    if hit_rate is None:
        console.print("[red]No cases have expected_docs; retrieval hit rate is not scored.[/red]")
        raise typer.Exit(2)
    if report["retrieval_degraded_cases"]:
        console.print("[red]A retrieval backend failed; hybrid evaluation is degraded.[/red]")
        raise typer.Exit(2)
    raise typer.Exit(0 if hit_rate >= 0.5 else 2)


@app.command()
def watch(
    paths: list[str] = typer.Argument(...),
    interval: int = typer.Option(5, help="Seconds between scans"),
    enrich: bool = typer.Option(False, "--enrich"),
    graph: bool = typer.Option(True, "--graph/--no-graph"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", "-r"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """Keep watching paths and re-index files as they change."""
    import time

    svc = _service(config)
    console.print(f"[bold]watching {len(paths)} path(s) every {interval}s — Ctrl+C to stop[/bold]")
    try:
        while True:
            stats = svc.ingest(paths, recursive=recursive, enrich=enrich, with_graph=graph)
            if stats.indexed:
                console.print(f"[green]{stats.summary()}[/green]")
            time.sleep(interval)
    except KeyboardInterrupt:
        console.print("[dim]watch stopped[/dim]")


@app.command("bench")
def bench(
    docs: int = typer.Option(50, min=1, help="Synthetic documents to generate"),
    k: int = typer.Option(8, min=1, help="Retrieval cutoff for recall"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """Benchmark a temporary synthetic index. This is not a product quality claim."""
    import gc
    import tempfile
    import time as _time

    import numpy as np

    from .config import load_config
    from .eval.bench import build_synthetic_corpus, measure_self_retrieval
    from .pipeline import assert_embedding_profile
    from .retrieval.vector_rag import hybrid_search
    from .service import LightStack

    if docs < 1 or k < 1:
        raise typer.BadParameter("docs and k must be positive")
    # A benchmark must never add synthetic documents to the user's existing index.
    cfg = load_config(_effective_config(config)).model_copy(deep=True)
    cfg.graph.enabled = False
    with tempfile.TemporaryDirectory(prefix="lightstack-bench-") as temporary_root:
        cfg.index.root = temporary_root
        svc = LightStack(cfg)
        try:
            _, corpus_docs, goldens = build_synthetic_corpus(docs)
            topic_count = len({doc.metadata["topic"] for doc in corpus_docs})
            console.print(f"[bold]generated {docs} docs across {topic_count} topics[/bold]")
            console.print("[dim]Uses configured embedding and reranking providers; these may download models or incur charges.[/dim]")

            t0 = _time.perf_counter()
            stats = svc.pipeline.index_documents(corpus_docs, with_graph=False)
            index_s = _time.perf_counter() - t0
            if stats.failed or stats.indexed != docs:
                console.print("[red]Indexing was incomplete; retrieval benchmark not scored.[/red]")
                raise typer.Exit(2)

            assert_embedding_profile(svc.root, svc.cfg, svc.embeddings)
            reranker = svc.reranker if svc.cfg.rerank.provider != "none" else None
            degraded_cases = 0

            def search(question):
                nonlocal degraded_cases
                degraded = False

                def mark_degraded():
                    nonlocal degraded
                    degraded = True

                try:
                    return hybrid_search(
                        svc.embeddings, svc.vector, svc.lexical, question, top_k=k,
                        reranker=reranker, on_degraded=mark_degraded,
                        diverse_evidence=getattr(getattr(svc.cfg, "agent", None), "diverse_evidence", False),
                    )
                finally:
                    degraded_cases += int(degraded)

            result = measure_self_retrieval(goldens, search, k=k)
            latencies = result["latencies_ms"]
            table = Table(title=f"LightStack bench — {docs} synthetic docs")
            table.add_column("metric")
            table.add_column("value", style="bold")
            table.add_row("indexing throughput", f"{stats.chunks / max(index_s, 1e-6):.0f} chunks/s ({stats.chunks} chunks in {index_s:.1f}s)")
            table.add_row("retrieval latency p50", f"{np.percentile(latencies, 50):.0f} ms")
            table.add_row("retrieval latency p95", f"{np.percentile(latencies, 95):.0f} ms")
            table.add_row(f"hit@{k} (self-retrieval)", f"{result['hit_rate']:.2f}")
            table.add_row("MRR (self-retrieval)", f"{result['mrr']:.3f}")
            table.add_row("retrieval-degraded cases", str(degraded_cases))
            console.print(table)
            console.print("[dim]self-retrieval on an isolated synthetic corpus: sanity/regression signal only[/dim]")
            if degraded_cases:
                console.print("[red]A retrieval backend failed; hybrid benchmark is degraded.[/red]")
                raise typer.Exit(2)
        finally:
            # Best effort release before temporary-directory cleanup.
            svc = None
            gc.collect()


@app.command("sessions")
def sessions_list(
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """List conversation sessions."""
    svc = _service(config)
    if svc.memory is None:
        console.print("[dim]memory disabled[/dim]")
        return
    rows = svc.memory.list_sessions()
    if not rows:
        console.print("[dim]no sessions yet[/dim]")
        return
    table = Table(title="Conversation sessions")
    table.add_column("session", style="cyan")
    table.add_column("turns")
    table.add_column("last activity")
    for r in rows:
        table.add_row(r["session"], str(r["turns"]), r["last"])
    console.print(table)
    if svc.recall is not None:
        console.print(f"[dim]recall memory: {svc.recall.count()} stored Q&A pairs[/dim]")


@app.command()
def forget(
    session: Optional[str] = typer.Argument(None, help="Session id to forget; omit to forget everything"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", hidden=True),
):
    """Delete conversation memory (and recall entries)."""
    svc = _service(config)
    if svc.memory is not None:
        svc.memory.clear(session)
    if svc.recall is not None and session is None:
        svc.recall.clear()
    target = session or "all sessions"
    console.print(f"[green]forgot {target}[/green]")


def main() -> None:
    import sys

    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception as e:  # pragma: no cover - very old streams
            logging.getLogger("lightstack.cli").debug("stream reconfigure failed: %s", e)
    app()


if __name__ == "__main__":
    main()
