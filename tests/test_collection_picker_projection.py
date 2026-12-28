"""Closed, minimal API projection of existing local collection definitions."""
from __future__ import annotations

import copy
import json

import pytest

from lightstack.document_collections import CollectionUnavailable
from lightstack.web.collection_picker import PICKER_SCOPE, collection_picker_projection


def _row(letter="a", *, missing=None):
    missing = missing or []
    return {
        "collection_id": "col_" + letter * 32,
        "name": f"Scope {letter}",
        "version": 3,
        "doc_ids": ["private_member_A", "private_member_B"],
        "source_count": 2,
        "status": "stale" if missing else "ready",
        "missing_doc_ids": missing,
    }


def _report(*rows):
    return {"scope": "local_retrieval_scope_not_acl", "collections": list(rows)}


def test_picker_projection_minimal_exact_definition_and_explicit_manifest_scope():
    report = collection_picker_projection(_report(_row(), _row("b", missing=["private_member_A"])))
    assert report == {
        "scope": PICKER_SCOPE,
        "collection_count": 2,
        "collections": [
            {"collection_id": "col_" + "a" * 32, "name": "Scope a", "version": 3,
             "source_count": 2, "missing_source_count": 0, "membership_status": "manifest_ready"},
            {"collection_id": "col_" + "b" * 32, "name": "Scope b", "version": 3,
             "source_count": 2, "missing_source_count": 1, "membership_status": "stale"},
        ]
    }
    assert "private_member" not in json.dumps(report)
    assert collection_picker_projection(_report()) == {
        "scope": PICKER_SCOPE, "collection_count": 0, "collections": [],
    }


@pytest.mark.parametrize("mutation", [
    lambda report: report.update(scope="ACL"),
    lambda report: report.update(extra="private"),
    lambda report: report["collections"].append(copy.deepcopy(report["collections"][0])),
    lambda report: report["collections"].append({**_row("b"), "name": "SCOPE A"}),
    lambda report: report["collections"][0].update(name="../private"),
    lambda report: report["collections"][0].update(name="<img>"),
    lambda report: report["collections"][0].update(collection_id="col_" + "A" * 32),
    lambda report: report["collections"][0].update(version=True),
    lambda report: report["collections"][0].update(version=0),
    lambda report: report["collections"][0].update(version=2_147_483_648),
    lambda report: report["collections"][0].update(doc_ids=["../private"]),
    lambda report: report["collections"][0].update(doc_ids=["private_member_A", "private_member_A"]),
    lambda report: report["collections"][0].update(doc_ids=[]),
    lambda report: report["collections"][0].update(source_count=True),
    lambda report: report["collections"][0].update(source_count=1),
    lambda report: report["collections"][0].update(missing_doc_ids=["private_member_A"]),
    lambda report: report["collections"][0].update(missing_doc_ids=["unknown"], status="stale"),
    lambda report: report["collections"][0].update(missing_doc_ids=[{}], status="stale"),
    lambda report: report["collections"][0].update(status="stale"),
    lambda report: report["collections"][0].update(extra="private"),
])
def test_invalid_or_ambiguous_listing_never_returns_partial_picker(mutation):
    report = _report(_row())
    mutation(report)
    with pytest.raises(CollectionUnavailable):
        collection_picker_projection(report)
