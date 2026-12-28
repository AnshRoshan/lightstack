"""Exact stored quote lookup; literal independent oracle and real native fixtures."""
from __future__ import annotations

import random
from unittest.mock import Mock

import pytest

from lightstack.indexed_quote import (
    MAX_OCCURRENCES,
    MAX_RECORD_BYTES,
    MAX_RECORDS,
    MAX_SCAN_BYTES,
    QuoteUnavailable,
    StoredQuoteRecord,
    find_exact_occurrences,
    lookup_indexed_quote,
)


@pytest.mark.parametrize(("body", "needle"), [
    ("banana", "ana"), ("aaaa", "aa"), ("aaa", "a"), ("abcd", "abcd"),
    ("head tail", "tail"), ("head tail", "head"), ("left", "right"),
    ("x.[]*?^$\\y", "[]*?^$"), ("A a", "a"), ("é e\u0301", "é"),
    ("é e\u0301", "e\u0301"), ("a\u0301a\u0301", "\u0301a"),
    ("🧪abc🧪", "🧪"), ("αβγαβ", "αβ"), ("हिन्दी हिन्दी", "हिन्दी"),
    ("বাংলা বাংলা", "বাংলা"), ("中文中文", "中文"), ("a\r\nb", "\r\n"),
    ("a\nb", "\n"), ("a\tb\ta", "\t"), ("ab  cd", "  "),
    ("a\x00b", "\x00"), ("aaaa", "aaaaa"), ("abc", "x"),
    ("word word", "word"), ("a👨‍👩‍👧‍👦b", "👩"), ("aﬃb affib", "ffi"),
    ("Straße STRASSE", "SS"), ("A\u200bB", "\u200b"), (" a ", " "),
])
def test_overlapping_unicode_offsets_against_brute_oracle(body, needle):
    record = StoredQuoteRecord("c1", "chunk", body, {"kind": "page", "page": 2})
    hits = find_exact_occurrences((record,), needle, context_chars=3)
    expected = [i for i in range(len(body)) if body[i:i + len(needle)] == needle]
    assert [hit["start_codepoint"] for hit in hits] == expected
    for hit, start in zip(hits, expected, strict=True):
        end = start + len(needle)
        assert hit["quote"] == body[start:end] == needle
        assert hit["end_codepoint"] == end
        assert hit["prefix"] == body[max(0, start - 3):start]
        assert hit["suffix"] == body[end:end + 3]
        assert hit["locator"] == {"kind": "page", "page": 2}


def test_deterministic_random_oracle_and_independent_record_boundary():
    randomizer = random.Random(511)  # noqa: S311 — deterministic non-security test data
    alphabet = "aβé😀\n"
    for _ in range(100):
        body = "".join(randomizer.choices(alphabet, k=randomizer.randint(1, 50)))
        needle = "".join(randomizer.choices(alphabet, k=randomizer.randint(1, 4)))
        matches = find_exact_occurrences((StoredQuoteRecord("c1", "chunk", body, None),), needle)
        assert [r["start_codepoint"] for r in matches] == [
            i for i in range(len(body)) if body[i:i + len(needle)] == needle
        ]
    records = (
        StoredQuoteRecord("c2", "chunk", "right", None),
        StoredQuoteRecord("c1", "chunk", "left", None),
    )
    assert find_exact_occurrences(records, "leftright") == []


def test_records_sorted_and_overlapping_copies_not_misrepresented_as_source_occurrences():
    records = (
        StoredQuoteRecord("p1", "page", "aba", None),
        StoredQuoteRecord("c2", "chunk", "aba", None),
        StoredQuoteRecord("c1", "chunk", "aba", None),
    )
    all_hits = find_exact_occurrences(records, "a", context_chars=0)
    assert [r["record_id"] for r in all_hits] == ["c1", "c1", "c2", "c2"]
    assert all(not r["prefix"] and not r["suffix"] for r in all_hits)
    assert len(find_exact_occurrences(records, "a", record_kind="page")) == 2
    assert len(find_exact_occurrences(records, "a", record_kind="chunk")) == 4


@pytest.mark.parametrize("needle", ["", "x" * 1025, "\ud800", None])
def test_invalid_needle_fails_closed(needle):
    with pytest.raises(QuoteUnavailable):
        find_exact_occurrences((StoredQuoteRecord("c1", "chunk", "text", None),), needle)


@pytest.mark.parametrize("kwargs", [{"context_chars": True}, {"context_chars": 129}, {"record_kind": "auto"}, {"record_kind": "both"}])
def test_invalid_request_bounds(kwargs):
    with pytest.raises(QuoteUnavailable):
        find_exact_occurrences((StoredQuoteRecord("c1", "chunk", "text", None),), "t", **kwargs)


def test_over_budget_never_returns_partial_found_or_absent():
    with pytest.raises(QuoteUnavailable):
        find_exact_occurrences((StoredQuoteRecord("c1", "chunk", "x" * (MAX_OCCURRENCES + 1), None),), "x")
    with pytest.raises(QuoteUnavailable):
        find_exact_occurrences((StoredQuoteRecord("c1", "chunk", "x" * (MAX_RECORD_BYTES + 1), None),), "missing")
    too_many = tuple(StoredQuoteRecord(f"c{i}", "chunk", "x", None) for i in range(MAX_RECORDS + 1))
    with pytest.raises(QuoteUnavailable):
        find_exact_occurrences(too_many, "missing")
    too_large = tuple(
        StoredQuoteRecord(f"c{i}", "chunk", "x" * MAX_RECORD_BYTES, None)
        for i in range(MAX_SCAN_BYTES // MAX_RECORD_BYTES + 1)
    )
    with pytest.raises(QuoteUnavailable):
        find_exact_occurrences(too_large, "missing")
    duplicate = StoredQuoteRecord("c1", "chunk", "x", None)
    with pytest.raises(QuoteUnavailable):
        find_exact_occurrences((duplicate, duplicate), "missing")


def _fixture(app_config, tmp_path):
    from conftest import FakeEmbeddings

    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    folder = tmp_path / "quote-sources"
    folder.mkdir()
    source = folder / "selected.csv"
    source.write_text("Name,Policy\nA,banana\nB,é and e\u0301\n", encoding="utf-8")
    decoy = folder / "decoy.csv"
    decoy.write_text("Name,Policy\nA,DECOY ONLY\n", encoding="utf-8")
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([source, decoy], with_graph=False).indexed == 2
    row = next(r for r in load_jsonl(svc.root / "manifest.jsonl") if r["path"] == str(source))
    return svc, source, row, (svc.root / "cache-revision").read_text()


def test_actual_native_literal_lookup_no_source_or_provider_reads(app_config, tmp_path, monkeypatch):
    svc, source, row, revision = _fixture(app_config, tmp_path)
    source.unlink()
    reject = Mock(side_effect=AssertionError("no provider construction"))
    monkeypatch.setattr(type(svc), "llm", property(reject))
    result = lookup_indexed_quote(svc, row["doc_id"], "ana", expected_revision=revision, record_kind="chunk", context_chars=4)
    assert result["found"] and result["occurrence_count"] == 2
    assert {hit["record_kind"] for hit in result["occurrences"]} == {"chunk"}
    page = lookup_indexed_quote(svc, row["doc_id"], "ana", expected_revision=revision, record_kind="page")
    assert page["occurrence_count"] == 2 and all(hit["record_kind"] == "page" for hit in page["occurrences"])
    assert all(hit["locator"]["kind"] == "csv" and hit["locator"]["start_row"] == 2
               for hit in result["occurrences"])
    assert result["source"] == str(source)
    assert lookup_indexed_quote(svc, row["doc_id"], "DECOY ONLY", expected_revision=revision, record_kind="chunk")["found"] is False
    assert lookup_indexed_quote(svc, row["doc_id"], "é", expected_revision=revision, record_kind="chunk")["occurrence_count"] == 1
    assert lookup_indexed_quote(svc, row["doc_id"], "e\u0301", expected_revision=revision, record_kind="chunk")["occurrence_count"] == 1
    reject.assert_not_called()


def test_stale_native_missing_or_ambiguous_refuses_whole_scope(app_config, tmp_path):
    svc, _, row, revision = _fixture(app_config, tmp_path)
    with pytest.raises(QuoteUnavailable, match="stale"):
        lookup_indexed_quote(svc, row["doc_id"], "ana", expected_revision="ready:" + "0" * 32, record_kind="chunk")
    svc.vector.delete_doc(row["doc_id"])
    with pytest.raises(QuoteUnavailable, match="membership"):
        lookup_indexed_quote(svc, row["doc_id"], "absent", expected_revision=revision, record_kind="chunk")


def test_same_count_different_native_text_refused(app_config, tmp_path):
    from lightstack.stores.vector import _literal

    svc, _, row, revision = _fixture(app_config, tmp_path)
    table = svc.vector._open_existing()
    table.update(where=f"doc_id = {_literal(row['doc_id'])}", values={"text": "wrong stored text"})
    with pytest.raises(QuoteUnavailable, match="identities or text disagree"):
        lookup_indexed_quote(svc, row["doc_id"], "ana", expected_revision=revision, record_kind="chunk")


def test_duplicate_lexical_native_record_refused_even_if_quote_missing(app_config, tmp_path):
    svc, _, row, revision = _fixture(app_config, tmp_path)
    svc.lexical.add([{
        "id": row["doc_id"], "doc_id": row["doc_id"], "kind": "page",
        "source": row["path"], "title": row["title"], "body": "synthetic duplicate",
    }] * 2)
    with pytest.raises(QuoteUnavailable, match="duplicate"):
        lookup_indexed_quote(svc, row["doc_id"], "absent", expected_revision=revision, record_kind="chunk")


def test_revision_drift_after_scan_withholds_matches(app_config, tmp_path, monkeypatch):
    from lightstack import indexed_quote as module

    svc, _, row, revision = _fixture(app_config, tmp_path)
    original = module.find_exact_occurrences

    def drift(*args, **kwargs):
        result = original(*args, **kwargs)
        (svc.root / "cache-revision").write_text("ready:" + "f" * 32)
        return result

    monkeypatch.setattr(module, "find_exact_occurrences", drift)
    with pytest.raises(QuoteUnavailable, match="changed"):
        lookup_indexed_quote(svc, row["doc_id"], "ana", expected_revision=revision, record_kind="chunk")


def test_missing_qualified_physical_page_refuses_absence(app_config, tmp_path):
    from conftest import FakeEmbeddings
    from test_precise_ingestion_locations import _pdf

    from lightstack.indexed_quote import _lexical_records
    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    path = tmp_path / "pages.pdf"
    path.write_bytes(_pdf(["First observed policy page", "Second observed policy page"]))
    svc = LightStack(app_config)
    svc._embeddings = FakeEmbeddings()
    assert svc.ingest([path], with_graph=False).indexed == 1
    row = load_jsonl(svc.root / "manifest.jsonl")[0]
    revision = (svc.root / "cache-revision").read_text()
    assert lookup_indexed_quote(svc, row["doc_id"], "Second", expected_revision=revision, record_kind="chunk")["found"]
    observed = _lexical_records(svc, row["doc_id"], row["path"], row["title"])
    page_id = next(r.record_id for r in observed if r.record_kind == "page" and r.locator["page"] == 2)
    index = svc.lexical._index
    writer = index.writer()
    writer.delete_documents_by_term("id", page_id)
    writer.commit()
    writer.wait_merging_threads()
    index.reload()
    with pytest.raises(QuoteUnavailable, match="physical record membership"):
        lookup_indexed_quote(svc, row["doc_id"], "absent", expected_revision=revision, record_kind="chunk")


def test_explicit_quote_cli_json_scope_and_stale_no_constructor(app_config, tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from lightstack import cli, config, service

    svc, _, row, revision = _fixture(app_config, tmp_path)
    monkeypatch.setattr(config, "load_config", lambda _: svc.cfg)
    construct = Mock(return_value=svc)
    monkeypatch.setattr(service, "LightStack", construct)
    args = ["lookup-quote", row["doc_id"], "ana", "--revision", revision, "--kind", "page"]
    response = CliRunner().invoke(cli.app, args)
    assert response.exit_code == 0, response.output
    result = json.loads(response.output)
    assert result["occurrence_count"] == 2
    assert all(hit["record_kind"] == "page" and hit["quote"] == "ana" for hit in result["occurrences"])
    construct.assert_called_once()
    construct.reset_mock()
    stale = CliRunner().invoke(cli.app, [*args[:4], "ready:" + "f" * 32, *args[5:]])
    assert stale.exit_code == 2
    construct.assert_not_called()
