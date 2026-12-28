"""Bounded, literal cross-references among already indexed authored regions.

No remote resolution, file opening, slug inference, or synthesized locators.
Integrators must supply the complete bounded snapshot of certified raw authored
regions; arbitrary cleaned HTML and partial Markdown chunks are not enough.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

from ..provenance import normalize_locator
from ..types import RetrievedItem

MAX_REGIONS = 1024
MAX_REGION_BYTES = 64 * 1024
MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
MAX_OBSERVATIONS = 128
MAX_RANKED_ANCHORS = 4
MAX_EXPANSIONS = 4
MAX_EXPANDED_BYTES = 4096

_BLOCKED = frozenset({"script", "style", "template", "pre", "code", "textarea", "svg", "math"})
_INVALID_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")
_ENCODED_SEPARATOR = re.compile(r"%(?:2f|5c)", re.I)
_DRIVE = re.compile(r"[A-Za-z]:/")
_EXPLICIT_HEADING = re.compile(r"(?:^|\s)\{#([^{}\s]{1,128})\}\s*\Z")


@dataclass(frozen=True, slots=True)
class AuthoredRegion:
    item: RetrievedItem
    format: Literal["markdown", "html"]
    syntax_complete: bool = False
    whole_document: bool = False
    heading_attributes: bool = False  # explicit opt-in to a Markdown dialect extension


@dataclass(frozen=True, slots=True)
class AuthorReferences:
    anchors: tuple[str, ...]
    links: tuple[str, ...]
    has_base: bool = False


@dataclass(frozen=True, slots=True)
class CrossReference:
    source_chunk_id: str
    href: str
    fragment: str | None
    item: RetrievedItem


def _anchor(value: str) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 128 and not any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value
    )


class _HtmlRefs(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors: list[str] = []
        self.links: list[str] = []
        self.blocked: list[str] = []
        self.has_base = False

    def _attr(self, attrs, name: str) -> str | None:
        values = [value for key, value in attrs if key == name]
        if len(values) > 1:
            raise ValueError("ambiguous HTML reference attribute")
        return values[0] if values else None

    def add_anchor(self, value: str) -> None:
        if _anchor(value):
            self.anchors.append(value)
            self._limit()

    def add_link(self, value: str) -> None:
        if value and len(value) <= 2048:
            self.links.append(value)
            self._limit()

    def _limit(self) -> None:
        if len(self.anchors) + len(self.links) > MAX_OBSERVATIONS:
            raise ValueError("authored reference observations exceed bound")

    def handle_starttag(self, tag, attrs):
        if tag in _BLOCKED:
            self.blocked.append(tag)
            return
        if self.blocked:
            return
        if tag == "base":
            self.has_base = True
            return
        identifier = self._attr(attrs, "id")
        named = self._attr(attrs, "name") if tag == "a" else None
        for value in dict.fromkeys([identifier, named]):
            if value is not None:
                self.add_anchor(value)
        if tag == "a":
            href = self._attr(attrs, "href")
            if href is not None:
                self.add_link(href)

    def handle_endtag(self, tag):
        if self.blocked and tag == self.blocked[-1]:
            self.blocked.pop()

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def result(self) -> AuthorReferences:
        self.close()
        if self.blocked:
            raise ValueError("incomplete blocked HTML region")
        return AuthorReferences(
            tuple(self.anchors), () if self.has_base else tuple(dict.fromkeys(self.links)), self.has_base,
        )


def observe_author_references(text: str, fmt: str, *, heading_attributes: bool = False) -> AuthorReferences:
    if not isinstance(text, str) or len(text.encode("utf-8", errors="strict")) > MAX_REGION_BYTES:
        raise ValueError("authored reference region exceeds bound")
    html = _HtmlRefs()
    if fmt == "html":
        html.feed(text)
        return html.result()
    if fmt != "markdown":
        raise ValueError("unsupported authored reference format")
    parser = MarkdownIt("commonmark", {"html": True, "maxNesting": 20})
    tokens = parser.parse(text)
    if len(tokens) > 16_384:
        raise ValueError("authored Markdown token count exceeds bound")
    heading = False
    for token in tokens:
        if token.type == "heading_open":
            heading = True
        elif token.type == "heading_close":
            heading = False
        elif token.type == "html_block":
            html.feed(token.content)
        elif token.type == "inline":
            children = token.children or ()
            # An explicit terminal heading attribute is supported as an
            # authored ID convention, never a slug generated from its title.
            if heading_attributes and heading and not html.blocked and children and children[-1].type == "text":
                raw_match = _EXPLICIT_HEADING.search(token.content)
                match = _EXPLICIT_HEADING.search(children[-1].content)
                if match and raw_match and match[1] == raw_match[1]:
                    html.add_anchor(match[1])
            for child in children:
                if child.type == "html_inline":
                    html.feed(child.content)
                elif child.type == "link_open" and not html.blocked:
                    html.add_link(child.attrGet("href") or "")
    return html.result()


def _source_key(source: str) -> str | None:
    if not isinstance(source, str) or not source or len(source) > 2048 or any(
        ord(char) < 32 or ord(char) == 127 for char in source
    ):
        return None
    # Windows drive-local identities use a path separator conversion only.
    # UNC and URI identities never become local graph targets.
    if re.match(r"^[A-Za-z]:[\\/]", source):
        source = source.replace("\\", "/")
    if "\\" in source or source.startswith("//") or (":" in source and not _DRIVE.match(source)):
        return None
    key = posixpath.normpath(source)
    if _DRIVE.match(source) and not _DRIVE.match(key):
        return None
    if key in {".", "..", "/"} or key.startswith("../"):
        return None
    return key


def _decode(value: str) -> str | None:
    if _INVALID_PERCENT.search(value):
        return None
    try:
        result = unquote(value, encoding="utf-8", errors="strict")
    except UnicodeError:
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in result):
        return None
    return result


def _target(source: str, href: str) -> tuple[str, str | None] | None:
    # Parse only local relative paths or same-document fragments. Exact
    # percent-decoded identities, no network or filesystem canonicalization.
    if not href or href != href.strip() or any(ord(char) < 32 for char in href):
        return None
    try:
        url = urlsplit(href)
    except ValueError:
        return None
    if url.scheme or url.netloc or url.query or url.path.startswith("/") or _ENCODED_SEPARATOR.search(url.path):
        return None
    path = _decode(url.path)
    fragment = _decode(url.fragment) if url.fragment else None
    if path is None or (url.fragment and (fragment is None or not _anchor(fragment))):
        return None
    if path and (path.startswith("/") or "\\" in path or ":" in path):
        return None
    if not path and fragment is None:
        return None
    key = _source_key(posixpath.join(posixpath.dirname(source), path)) if path else source
    if key is None:
        return None
    return key, fragment


def _identity(item: RetrievedItem) -> tuple | None:
    if not isinstance(item, RetrievedItem):
        return None
    if not all(isinstance(value, str) for value in (item.chunk_id, item.doc_id, item.source, item.title, item.text)):
        return None
    locator = normalize_locator(item.locator)
    if (
        not item.chunk_id or not item.doc_id or not item.source or not item.text.strip()
        or any(len(value) > 2048 for value in (item.chunk_id, item.doc_id, item.source, item.title))
        or (item.locator is not None and locator is None)
    ):
        return None
    return item.chunk_id, item.doc_id, item.source, item.title, item.text, locator


def expand_cross_references(
    ranked: Sequence[RetrievedItem],
    regions: Sequence[AuthoredRegion],
    *,
    complete_snapshot: bool = False,
    max_additions: int = MAX_EXPANSIONS,
    max_bytes: int = MAX_EXPANDED_BYTES,
) -> list[CrossReference]:
    """Return actual unique targets as separate, unranked one-hop supplements."""
    if not complete_snapshot or not ranked or not regions:
        return []
    if type(max_additions) is not int or not 1 <= max_additions <= MAX_EXPANSIONS:
        raise ValueError("cross-reference count exceeds bound")
    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_EXPANDED_BYTES:
        raise ValueError("cross-reference bytes exceed bound")
    if len(regions) > MAX_REGIONS or len(ranked) > MAX_REGIONS:
        return []
    by_id = {}
    source_docs: dict[str, set[str]] = defaultdict(set)
    source_names: dict[str, set[str]] = defaultdict(set)
    base_sources: set[str] = set()
    doc_sources: dict[str, set[str]] = defaultdict(set)
    by_source: dict[str, list[AuthoredRegion]] = defaultdict(list)
    refs: dict[str, AuthorReferences] = {}
    anchors: dict[tuple[str, str], list[str]] = defaultdict(list)
    total = 0
    try:
        for region in regions:
            if not isinstance(region, AuthoredRegion) or region.syntax_complete is not True:
                return []
            item = region.item
            identity = _identity(item)
            source = _source_key(item.source) if identity is not None else None
            if source is None or item.chunk_id in by_id:
                return []
            total += len(item.text.encode("utf-8", errors="strict"))
            if total > MAX_SNAPSHOT_BYTES:
                return []
            observed = observe_author_references(
                item.text, region.format, heading_attributes=region.heading_attributes is True,
            )
            by_id[item.chunk_id] = region
            refs[item.chunk_id] = observed
            by_source[source].append(region)
            source_docs[source].add(item.doc_id)
            source_names[source].add(item.source)
            if observed.has_base:
                base_sources.add(source)
            doc_sources[item.doc_id].add(source)
            for identifier in observed.anchors:
                anchors[(source, identifier)].append(item.chunk_id)
    except (UnicodeError, ValueError, TypeError, RecursionError):
        # Never truncate an ambiguous snapshot into a falsely unique anchor.
        return []

    def unique_source(source: str) -> bool:
        identities = source_docs.get(source, set())
        return len(identities) == 1 and len(source_names[source]) == 1 and len(doc_sources[next(iter(identities))]) == 1

    results = []
    seen = {item.chunk_id for item in ranked if isinstance(item, RetrievedItem)}
    remaining = max_bytes
    for anchor in ranked[:MAX_RANKED_ANCHORS]:
        if not isinstance(anchor, RetrievedItem):
            continue
        source_record = by_id.get(anchor.chunk_id)
        if source_record is None or _identity(anchor) != _identity(source_record.item):
            continue
        source = _source_key(anchor.source)
        if source is None or source in base_sources or not unique_source(source):
            continue
        for href in refs[anchor.chunk_id].links:
            target = _target(source, href)
            if target is None:
                continue
            target_source, fragment = target
            if not unique_source(target_source):
                continue
            if fragment is not None:
                candidates = anchors.get((target_source, fragment), ())
                if len(candidates) != 1:
                    continue
                target_item = by_id[candidates[0]].item
            else:
                # A file-only link cannot choose an arbitrary section/chunk.
                documents = by_source[target_source]
                if len(documents) != 1 or documents[0].whole_document is not True or documents[0].item.locator is not None:
                    continue
                target_item = documents[0].item
            if target_item.chunk_id in seen:
                continue
            result = CrossReference(
                anchor.chunk_id, href, fragment,
                replace(target_item, ref_id="", score=0.0, origin="cross-reference",
                        locator=normalize_locator(target_item.locator)),
            )
            size = len(json.dumps(asdict(result), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            if size > remaining:
                continue
            results.append(result)
            seen.add(target_item.chunk_id)
            remaining -= size
            if len(results) >= max_additions:
                return results
    return results
