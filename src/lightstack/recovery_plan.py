"""Read-only recovery recommendations for an incomplete indexed corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .index_doctor import inspect_index
from .publication_guard import CorpusPublicationGuard, CorpusRecoveryRequired, _signature
from .writer_journal import WriterRecoveryRequired, load_writer_manifest

_UNSTABLE = {"publication_changed_during_inspection"}
_PROFILE = {"embedding_profiles_mixed", "embedding_profiles_unverified", "vector_dimension_metadata_inconsistent"}
# Interrupted replacement can explain these structural findings, but counts
# alone cannot prove their cause or identify unrelated native corruption.
_PENDING_COMPATIBLE = {
    "publication_pending", "manifest_pending", "lexical_manifest_chunk_mismatch",
    "lexical_manifest_page_mismatch", "vector_manifest_chunk_mismatch",
    "lexical_vector_identity_mismatch",
}


def _publication_signature(root: Path) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None] | None:
    try:
        if root.is_symlink() or (root.exists() and not root.is_dir()):
            return None
        return (_signature(root / "cache-revision"), _signature(root / "manifest.jsonl"))
    except CorpusRecoveryRequired:
        return None
    except OSError:
        return None


def plan_index_recovery(root: Path, *, writers_stopped: bool = False) -> dict[str, Any]:
    """Inspect only a quiescent index; recommend manual recovery, never perform it."""
    plan: dict[str, Any] = {
        "operation": "read-only-recovery-plan",
        "status": "inspection_required",
        "publication_admission_passed": None,
        "diagnostic": None,
        "writer_intent": {
            "state": "not_checked", "pending_sources": None, "retired_identities": None,
            "explicit_retry_candidate": False,
        },
        "actions": [],
        "automatic_repair": False,
        "marker_changes": False,
        "source_paths_opened": False,
        "limitations": [
            "No cross-process transaction or lock is created.",
            "Index inspection does not establish source freshness, model execution or answer correctness.",
            "Never clear a dirty marker or edit publication metadata to force admission.",
        ],
    }
    actions: list[dict[str, str]] = plan["actions"]

    def advise(code: str, instruction: str) -> None:
        actions.append({"code": code, "instruction": instruction})

    if writers_stopped is not True:
        advise("stop_writers", "Stop all index writers, then request a new read-only recovery plan.")
        return plan

    root = Path(root)
    before = _publication_signature(root)
    try:
        diagnostic = inspect_index(root)
    except Exception:
        diagnostic = {
            "status": "unknown",
            "findings": [{"code": "inspection_unavailable", "severity": "unknown"}],
            "counts": {},
        }
    plan["diagnostic"] = diagnostic
    try:
        CorpusPublicationGuard(root).require()
        admitted = True
    except CorpusRecoveryRequired:
        admitted = False
    plan["publication_admission_passed"] = admitted
    findings = {item["code"] for item in diagnostic.get("findings", [])}
    # Writer grammar is intentionally stricter than structural inspection.
    # Never derive retry authority from a dirty marker or diagnostic alone.
    try:
        journal = load_writer_manifest(root)
        pending = [row for row in journal.values() if row.get("pending") is True]
        plan["writer_intent"].update(
            state="validated_pending" if pending else "no_pending",
            pending_sources=len(pending),
            retired_identities=sum(len(row.get("retired_ids", [])) for row in pending),
        )
    except WriterRecoveryRequired:
        pending = []
        plan["writer_intent"]["state"] = "unverified_or_missing"
    after = _publication_signature(root)
    if before is not None and after != before:
        findings.add("publication_changed_during_inspection")
    if findings & _UNSTABLE:
        plan["writer_intent"].update(state="unstable", pending_sources=None, retired_identities=None)
        plan["publication_admission_passed"] = None

    if diagnostic.get("status") == "healthy" and admitted and not findings & _UNSTABLE and plan["writer_intent"]["state"] == "no_pending":
        plan["status"] = "no_recovery_indicated"
        advise("verify_sources_separately", "No structural recovery is indicated by these bounded checks. Verify source freshness and retrieval quality separately.")
        return plan

    plan["status"] = "recovery_required" if not admitted or diagnostic.get("status") == "dirty" else "inspection_required"
    advise("preserve_original", "Keep the existing index and journal unchanged. Preserve a protected local copy with all writers stopped before any approved repair.")
    if findings & _UNSTABLE:
        advise("repeat_quiescent_inspection", "The publication changed during inspection. Stop other writers and repeat inspection before choosing a recovery action.")
        return plan
    if diagnostic.get("status") == "unknown":
        advise("resolve_inspection_limits", "Review unreadable, missing or oversized records in a controlled local environment; do not interpret incomplete inspection as consistency.")
    if findings & _PROFILE:
        advise("choose_embedding_profile", "Confirm one explicitly configured embedding profile; do not reuse vectors from a differing or unverified profile.")
    if plan["status"] == "recovery_required":
        if (
            pending and not admitted and before is not None and after == before
            and diagnostic.get("status") == "dirty" and "publication_pending" in findings
            and "manifest_pending" in findings and findings <= _PENDING_COMPATIBLE
        ):
            plan["writer_intent"]["explicit_retry_candidate"] = True
            advise("review_exact_pending_retry", "Validated pending intent exists. After preserving the original index, manually confirm the exact recorded sources, identities, indexing options and embedding profile from your local journal. Review the retained native records for unrelated damage. Only then consider an explicitly selected retry; do not retry unrelated sources or clear the marker.")
            advise("validate_pending_retry", "After any approved retry, require a ready marker, no pending intent, bounded healthy index inspection and representative retrieval of the replaced and retained evidence. A valid journal does not establish that a retry will succeed.")
        advise("prepare_replacement_index", "If exact retry is not appropriate or fails verification, identify and approve the original source set, then rebuild into a separate new index root rather than forcing the old publication to ready.")
        if "graph_rebuild_required" in findings:
            advise("qualify_graph", "Rebuild graph evidence only from the approved corpus after lexical and vector consistency is established.")
        advise("validate_replacement", "Run bounded index inspection and representative retrieval tests on the replacement before explicitly switching index roots.")
    else:
        advise("confirm_recovery_scope", "Resolve the remaining unknowns and verify the intended source set before deciding whether a separate rebuild is needed.")
    return plan
