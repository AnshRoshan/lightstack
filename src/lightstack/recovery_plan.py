"""Read-only recovery recommendations for an incomplete indexed corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .index_doctor import inspect_index
from .publication_guard import CorpusPublicationGuard, CorpusRecoveryRequired

_UNSTABLE = {"publication_changed_during_inspection"}
_PROFILE = {"embedding_profiles_mixed", "embedding_profiles_unverified", "vector_dimension_metadata_inconsistent"}


def plan_index_recovery(root: Path, *, writers_stopped: bool = False) -> dict[str, Any]:
    """Inspect only a quiescent index; recommend manual recovery, never perform it."""
    plan: dict[str, Any] = {
        "operation": "read-only-recovery-plan",
        "status": "inspection_required",
        "publication_admission_passed": None,
        "diagnostic": None,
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

    try:
        diagnostic = inspect_index(Path(root))
    except Exception:
        diagnostic = {
            "status": "unknown",
            "findings": [{"code": "inspection_unavailable", "severity": "unknown"}],
            "counts": {},
        }
    plan["diagnostic"] = diagnostic
    try:
        CorpusPublicationGuard(Path(root)).require()
        admitted = True
    except CorpusRecoveryRequired:
        admitted = False
    plan["publication_admission_passed"] = admitted
    findings = {item["code"] for item in diagnostic.get("findings", [])}

    if diagnostic.get("status") == "healthy" and admitted:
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
        advise("prepare_replacement_index", "Identify and approve the original source set, then rebuild into a separate new index root rather than forcing the old publication to ready.")
        if "graph_rebuild_required" in findings:
            advise("qualify_graph", "Rebuild graph evidence only from the approved corpus after lexical and vector consistency is established.")
        advise("validate_replacement", "Run bounded index inspection and representative retrieval tests on the replacement before explicitly switching index roots.")
    else:
        advise("confirm_recovery_scope", "Resolve the remaining unknowns and verify the intended source set before deciding whether a separate rebuild is needed.")
    return plan
