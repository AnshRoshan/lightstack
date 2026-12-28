"""Read-only, manifest-scoped Studio collection projection.

The SDK revalidates native membership and exact definition version under its
query gate. This projection cannot establish ACLs or authorize a retrieval.
"""
from __future__ import annotations

from typing import Any

from ..document_collections import MAX_COLLECTIONS, CollectionUnavailable, _filter, _identity, _name

PICKER_SCOPE = "local_collection_manifest_only_not_acl"
_COLLECTION_SCOPE = "local_retrieval_scope_not_acl"


def collection_picker_projection(report: Any) -> dict[str, Any]:
    """Expose only display labels, opaque definition IDs, versions and counts.

    Do not expose member identities, paths or claim native index readiness.
    Malformed inventory fails closed instead of returning a misleading empty
    or partially usable picker.
    """
    if (
        not isinstance(report, dict)
        or set(report) != {"scope", "collections"}
        or report["scope"] != _COLLECTION_SCOPE
        or not isinstance(report["collections"], list)
        or len(report["collections"]) > MAX_COLLECTIONS
    ):
        raise CollectionUnavailable("Collection picker unavailable.")
    projected = []
    ids = set()
    names = set()
    for row in report["collections"]:
        if not isinstance(row, dict) or set(row) != {
            "collection_id", "name", "version", "doc_ids", "source_count",
            "status", "missing_doc_ids",
        }:
            raise CollectionUnavailable("Collection picker unavailable.")
        identifier, version = row["collection_id"], row["version"]
        _identity(identifier, version)
        label, name_key = _name(row["name"])
        if identifier in ids or name_key in names:
            raise CollectionUnavailable("Collection picker unavailable.")
        if not isinstance(row["doc_ids"], list):
            raise CollectionUnavailable("Collection picker unavailable.")
        metadata = _filter(row["doc_ids"])
        count = row["source_count"]
        missing = row["missing_doc_ids"]
        if (
            type(count) is not int or count != len(metadata.doc_ids)
            or not isinstance(missing, list) or len(missing) > count
            or any(not isinstance(value, str) for value in missing)
            or len(set(missing)) != len(missing) or not set(missing) <= set(metadata.doc_ids)
            or row["status"] != ("stale" if missing else "ready")
        ):
            raise CollectionUnavailable("Collection picker unavailable.")
        ids.add(identifier)
        names.add(name_key)
        projected.append({
            "collection_id": identifier,
            "name": label,
            "version": version,
            "source_count": count,
            "missing_source_count": len(missing),
            "membership_status": "stale" if missing else "manifest_ready",
        })
    return {"scope": PICKER_SCOPE, "collection_count": len(projected), "collections": projected}
