"""Explicit effective dates only; exact scoped committed version selections."""

from __future__ import annotations

import hashlib
import json

import pytest

from lightstack.version_family import (
    AsOfUnavailable,
    resolve_family_as_of,
    version_family_from_metadata,
)

READY = "ready:" + "a" * 32


def version(identity, body, start, end):
    return {
        "document_id": identity,
        "source_receipt": {"method": "source-bytes-v1", "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()},
        "effective_from": start, "effective_to": end,
    }


def declaration(*versions):
    return {"method": "source-version-family-v1", "family_id": "employee-policy", "versions": list(versions)}


OLD = version("old", b"old policy", "2024-01-01", "2024-06-01")
NEW = version("new", b"new policy", "2024-06-01", None)


def _manifest(*versions):
    # Titles/timestamps deliberately disagree with the declaration. Dates
    # belong only to the explicit operator selection metadata.
    rows = [{
        "path": f"/docs/{v['document_id']}.md", "doc_id": v["document_id"],
        "title": "misleading-2001-date", "ts": "2039-01-01", "chunks": 1,
        "source_receipt": v["source_receipt"],
    } for v in versions]
    return "\n".join(json.dumps(row) for row in rows).encode("utf-8")


def _resolve(family, day, manifest, after=READY):
    return resolve_family_as_of(family, day, manifest, revision_before=READY, revision_after=after)


@pytest.mark.parametrize(("day", "selected"), [("2024-01-01", "old"), ("2024-05-31", "old"), ("2024-06-01", "new"), ("2030-01-01", "new")])
def test_half_open_operator_dates_and_exact_document_filter(day, selected):
    family = version_family_from_metadata(declaration(NEW, OLD))
    result = _resolve(family, day, _manifest(OLD, NEW))
    assert result.version.document_id == selected
    assert result.metadata_filter().model_dump(exclude_none=True) == {"doc_ids": [selected]}
    assert result.metadata()["selection_basis"] == "operator-declared-half-open-effective-date"
    assert result.metadata()["historical_retention"] is False
    assert [version.document_id for version in family.versions] == ["old", "new"]


def test_gaps_and_before_first_do_not_choose_nearest_or_latest():
    next_version = version("new", b"new policy", "2024-07-01", None)
    family = version_family_from_metadata(declaration(OLD, next_version))
    for day in ("2023-12-31", "2024-06-12"):
        with pytest.raises(AsOfUnavailable, match="no declared indexed version"):
            _resolve(family, day, _manifest(OLD, next_version))


@pytest.mark.parametrize("versions", [
    [OLD, {**NEW, "effective_from": "2024-05-31"}],
    [{**OLD, "effective_to": None}, NEW],
    [OLD, {**NEW, "document_id": "old"}],
    [{**OLD, "effective_to": "2024-01-01"}],
    [{**OLD, "effective_from": "2024-02-30"}],
    [{**OLD, "effective_from": "2024-1-1"}],
    [{**OLD, "source_receipt": {"sha256": "a" * 64}}],
    [{**OLD, "other": "unsupported"}],
])
def test_invalid_or_overlapping_declaration_rejected(versions):
    with pytest.raises(AsOfUnavailable):
        version_family_from_metadata(declaration(*versions))


@pytest.mark.parametrize("day", ["now", "2024-2-1", "2024-02-30", "2024-06-01T00:00:00Z"])
def test_no_inferred_date_or_partial_date(day):
    family = version_family_from_metadata(declaration(OLD, NEW))
    with pytest.raises(AsOfUnavailable, match="explicit ISO calendar date"):
        _resolve(family, day, _manifest(OLD, NEW))


def test_removed_or_changed_receipt_anywhere_invalidates_complete_family():
    family = version_family_from_metadata(declaration(OLD, NEW))
    with pytest.raises(AsOfUnavailable, match="no longer indexed"):
        _resolve(family, "2024-06-01", _manifest(NEW))
    changed_old = version("old", b"unexpected old version", "2024-01-01", "2024-06-01")
    with pytest.raises(AsOfUnavailable, match="exact committed byte receipt"):
        _resolve(family, "2024-06-01", _manifest(changed_old, NEW))
    rows = [json.loads(line) for line in _manifest(OLD, NEW).splitlines()]
    rows[0].pop("source_receipt")
    rows[0]["hash"] = OLD["source_receipt"]["sha256"]
    with pytest.raises(AsOfUnavailable, match="exact committed byte receipt"):
        _resolve(family, "2024-06-01", "\n".join(json.dumps(row) for row in rows).encode())


@pytest.mark.parametrize("after", [None, "dirty:" + "a" * 32, "ready:" + "b" * 32])
def test_dirty_or_stale_publication_never_selects(after):
    family = version_family_from_metadata(declaration(OLD, NEW))
    with pytest.raises(AsOfUnavailable, match="snapshot is unavailable"):
        _resolve(family, "2024-06-01", _manifest(OLD, NEW), after=after)


def test_publication_guard_refuses_pending_and_nonfinite_prior():
    family = version_family_from_metadata(declaration(OLD, NEW))
    rows = [json.loads(line) for line in _manifest(OLD, NEW).splitlines()]
    rows[0]["retired_ids"] = None
    with pytest.raises(AsOfUnavailable):
        _resolve(family, "2024-06-01", "\n".join(json.dumps(row) for row in rows).encode())
    rows[0].pop("retired_ids")
    rows[0]["bad_extra"] = float("nan")
    with pytest.raises(AsOfUnavailable):
        _resolve(family, "2024-06-01", "\n".join(json.dumps(row) for row in rows).encode())
