"""Closed metadata predicates over observed persisted evidence, never user expressions."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import StoreError
from .provenance import locator_from_meta, normalize_locator

MAX_METADATA_SCAN = 4096
MAX_ELIGIBLE_CHUNKS = 512
_DOC_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


class FilterUnavailable(StoreError):
    """A requested filter cannot be fully evaluated within the supported bounds."""


class LocatorFilter(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["page", "slide", "section", "sheet", "csv"]
    start: int | None = Field(default=None, ge=1, le=10_000_000)
    end: int | None = Field(default=None, ge=1, le=10_000_000)
    column_start: int | None = Field(default=None, ge=1, le=16_384)
    column_end: int | None = Field(default=None, ge=1, le=16_384)
    label: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def bounded_ranges(self):
        if (self.start is None) != (self.end is None) or (self.start is not None and self.end < self.start):
            raise ValueError("start and end must form an inclusive positive range")
        if (self.column_start is None) != (self.column_end is None) or (
            self.column_start is not None and self.column_end < self.column_start
        ):
            raise ValueError("column_start and column_end must form an inclusive positive range")
        if self.kind == "section" and self.start is not None:
            raise ValueError("section filters have no numeric positions")
        if self.column_start is not None and self.kind not in ("sheet", "csv"):
            raise ValueError("column range only applies to sheets and CSV")
        if self.end is not None:
            maximum = 1_048_576 if self.kind == "sheet" else 10_000_000 if self.kind == "csv" else 1_000_000
            if self.end > maximum:
                raise ValueError("location range exceeds the supported bounds")
        if self.label is not None:
            if self.kind not in ("sheet", "section"):
                raise ValueError("label is only supported for sections and sheets")
            if not self.label.strip() or any(ord(char) < 32 or ord(char) == 127 for char in self.label):
                raise ValueError("invalid exact location label")
        return self

    def matches(self, locator: object) -> bool:
        value = normalize_locator(locator)
        if value is None or value["kind"] != self.kind:
            return False
        if self.label is not None and value.get(self.kind) != self.label:
            return False
        if self.start is not None:
            if self.kind in ("page", "slide"):
                if not self.start <= value[self.kind] <= self.end:
                    return False
            elif value["start_row"] > self.end or value["end_row"] < self.start:
                return False
        if self.column_start is not None and (
            value["start_col"] > self.column_end or value["end_col"] < self.column_start
        ):
            return False
        return True


class MetadataFilter(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    doc_ids: list[str] = Field(default_factory=list, max_length=16)
    locator: LocatorFilter | None = None

    @field_validator("doc_ids")
    @classmethod
    def exact_ids(cls, ids: list[str]) -> list[str]:
        if any(not _DOC_ID.fullmatch(value) for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("document IDs must be distinct exact identifiers")
        return sorted(ids)

    @model_validator(mode="after")
    def nonempty(self):
        if not (self.doc_ids or self.locator is not None):
            raise ValueError("select at least one metadata filter")
        return self

    @property
    def requires_scan(self) -> bool:
        return self.locator is not None

    def matches(self, row: dict[str, Any]) -> bool:
        if self.doc_ids and row.get("doc_id") not in self.doc_ids:
            return False
        if self.locator is not None:
            location = locator_from_meta(row.get("meta")) if "meta" in row else row.get("locator")
            if not self.locator.matches(location):
                return False
        return True


def eligible_ids(rows: Iterable[dict[str, Any]], metadata_filter: MetadataFilter) -> list[str]:
    """Turn a complete bounded metadata scan into exact pre-ranking chunk IDs."""
    result = []
    seen = set()
    for scanned, row in enumerate(rows, 1):
        if scanned > MAX_METADATA_SCAN:
            raise FilterUnavailable("Metadata filter exceeds the scan bound; select fewer documents.")
        key = row.get("id")
        if not isinstance(key, str) or not _DOC_ID.fullmatch(key) or key in seen:
            raise FilterUnavailable("Metadata filter requires unique indexed chunk identities.")
        seen.add(key)
        if metadata_filter.matches(row):
            result.append(key)
            if len(result) > MAX_ELIGIBLE_CHUNKS:
                raise FilterUnavailable("Metadata filter matches too many chunks; narrow the location or source selection.")
    return sorted(result)
