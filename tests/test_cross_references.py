"""Explicit authored links resolve only exact, existing indexed evidence."""

from __future__ import annotations

from dataclasses import replace

import pytest

from lightstack.retrieval.cross_references import (
    AuthoredRegion,
    expand_cross_references,
    observe_author_references,
)
from lightstack.types import RetrievedItem


def region(key, source, body, *, fmt="markdown", locator=None, doc=None, complete=True, whole=False, heading_attributes=False):
    return AuthoredRegion(
        RetrievedItem(chunk_id=key, doc_id=doc or source, source=source, title=source, text=body, locator=locator),
        fmt, syntax_complete=complete, whole_document=whole, heading_attributes=heading_attributes,
    )


def expand(source, *records):
    return expand_cross_references([source.item], [source, *records], complete_snapshot=True)


def test_actual_markdown_html_link_targets_exact_existing_location_one_hop():
    outgoing = region("a", "/docs/guide.md", "[policy](policies/rules.html#refund)")
    target = region(
        "b", "/docs/policies/rules.html", '<h2 id="refund">Refund policy</h2><p>30 days.</p><a href="details.md#x">detail</a>',
        fmt="html", locator={"kind": "section", "section": "Refund policy"},
    )
    secondary = region("c", "/docs/policies/details.md", '<a id="x"></a> Additional detail.')
    result = expand(outgoing, target, secondary)
    assert len(result) == 1
    assert result[0].source_chunk_id == "a"
    assert result[0].href == "policies/rules.html#refund"
    assert result[0].fragment == "refund"
    assert result[0].item.chunk_id == "b"
    assert result[0].item.text == target.item.text
    assert result[0].item.locator == target.item.locator
    assert result[0].item.origin == "cross-reference"
    assert result[0].item.ref_id == ""
    assert all(item.item.chunk_id != "c" for item in result)


def test_explicit_heading_attribute_namespace_and_case_no_inferred_slug():
    source = region("a", "/guide.md", "[one](manual.md#exact) [two](manual.md#another-heading) [three](manual.md#EXACT)")
    target = region("b", "/manual.md", "# Heading {#exact}\n\n## Another Heading\n\nText.", locator=None)
    assert expand(source, target) == []  # CommonMark does not itself define heading attributes
    result = expand(source, replace(target, heading_attributes=True))
    assert len(result) == 1 and result[0].fragment == "exact"
    assert result[0].item.locator is None


def test_same_file_anchor_and_duplicate_targets_fail_closed():
    a = region("a", "/docs/rules.md", "[section](#x)")
    b = region("b", "/docs/rules.md", '<a id="x"></a> one')
    c = region("c", "/docs/rules.md", '<a name="x"></a> two')
    assert expand(a, b)[0].item.chunk_id == "b"
    assert expand(a, b, c) == []


def test_duplicate_anchor_in_one_record_is_ambiguous():
    a = region("a", "/docs/a.md", "[section](b.html#x)")
    b = region("b", "/docs/b.html", '<h2 id="x">one</h2><a id="x">two</a>', fmt="html")
    assert expand(a, b) == []


@pytest.mark.parametrize("href", [
    "https://example.com/b.md#x", "//example.com/b.md#x", "file:///docs/b.md#x",
    "/docs/b.md#x", "b.md?version=1#x", "b.md%2fmanual#x", "b.md%5cmanual#x",
    "b.md#%ZZ", "b.md#missing", "b.md#X",
])
def test_invalid_or_unmatched_links_never_resolve(href):
    a = region("a", "/docs/a.html", f'<a href="{href}">go</a>', fmt="html")
    b = region("b", "/docs/b.md", '<a id="x"></a> text')
    assert expand(a, b) == []


def test_encoded_exact_relative_path_resolves_only_indexed_identity():
    a = region("a", "/docs/nested/a.md", "[go](../with%20space.md#é)")
    b = region("b", "/docs/with space.md", '<a id="é"></a> content')
    c = region("c", "/docs/with space.md.backup", '<a id="é"></a> wrong')
    assert [x.item.chunk_id for x in expand(a, b, c)] == ["b"]


def test_windows_drive_local_identity_preserves_raw_source_name():
    a = region("a", "C:\\docs\\guide.md", "[go](manual.md#x)")
    b = region("b", "C:\\docs\\manual.md", '<a id="x"></a> content')
    assert expand(a, b)[0].item.source == b.item.source


def test_code_examples_images_and_comments_not_author_references():
    content = (
        '<!-- <a id="fake"></a> -->\n\n'
        'Image ![picture](fake.md#x) and code \u0060<a id="no">\u0060.\n\n'
        '\u0060\u0060\u0060html\n<a id="fenced"></a><a href="other.md#x">go</a>\n\u0060\u0060\u0060\n\n'
        '<code><a id="inside"></a></code>\n\n'
        '[actual](a.md#x)'
    )
    obs = observe_author_references(content, "markdown")
    assert obs.anchors == ()
    assert obs.links == ("a.md#x",)
    html = observe_author_references('<script><a id="no"></a></script><h2 id="yes">yes</h2>', "html")
    assert html.anchors == ("yes",)


def test_base_and_unsafe_incomplete_region_do_not_resolve():
    a = region("a", "/docs/a.html", '<base href="https://example.com/"><a href="b.md#x">go</a>', fmt="html")
    b = region("b", "/docs/b.md", '<a id="x"></a>')
    assert expand(a, b) == []
    a = region("a", "/docs/a.md", "[go](b.md#x)", complete=False)
    assert expand(a, b) == []
    assert expand_cross_references([a.item], [a, b]) == []


def test_file_only_requires_one_certified_whole_document_no_locator():
    a = region("a", "/docs/a.md", "[go](b.md)")
    b = region("b", "/docs/b.md", "whole document", whole=True)
    assert expand(a, b)[0].item.locator is None
    assert expand(a, replace(b, whole_document=False)) == []
    c = region("c", "/docs/b.md", "second region")
    assert expand(a, b, c) == []


def test_source_identity_collision_and_stale_ranked_anchor_fail_closed():
    a = region("a", "/docs/a.md", "[go](b.md#x)")
    b = region("b", "/docs/b.md", '<a id="x"></a>', doc="d1")
    c = region("c", "/docs/b.md", "other document", doc="d2")
    assert expand(a, b, c) == []
    stale = replace(a.item, text="changed source")
    assert expand_cross_references([stale], [a, b], complete_snapshot=True) == []


def test_bounded_deduplication_and_no_ranking_mutation():
    a = region("a", "/a.md", "[one](b.md#x) [again](b.md#x) [two](c.md#y)")
    b = region("b", "/b.md", '<a id="x"></a> text')
    c = region("c", "/c.md", '<a id="y"></a> text')
    result = expand_cross_references([a.item], [a, b, c], complete_snapshot=True, max_additions=1)
    assert [x.item.chunk_id for x in result] == ["b"]
    assert a.item.origin == "chunk"
    assert expand_cross_references([a.item], [a, b], complete_snapshot=True, max_bytes=1) == []
    already_ranked = expand_cross_references([a.item, b.item], [a, b], complete_snapshot=True)
    assert already_ranked == []


def test_html_base_in_another_region_blocks_relative_links_document_wide():
    a = region("a", "/docs/a.md", "[go](b.md#x)")
    base = region("base", "/docs/a.md", '<base href="https://different.invalid/">')
    b = region("b", "/docs/b.md", '<a id="x"></a>')
    assert expand(a, base, b) == []


def test_escaped_heading_attribute_does_not_manufacture_anchor():
    assert observe_author_references(r"# Title \{#literal}", "markdown", heading_attributes=True).anchors == ()
