"""Paired synthetic multilingual lexical diagnostic; not a language benchmark.

Run with pytest -s to print both native profiles' exact-location counts.
No generation, embedding, parsing, or language semantics are evaluated.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lightstack.retrieval.lexical_rag import search_chunks, search_pages
from lightstack.stores.lexical import LEGACY_PROFILE, UNICODE_PROFILE, LexicalStore

_FIXTURE = Path(__file__).parent / "fixtures" / "multilingual_lexical_v1.json"


def _rows(corpus):
    for doc_id, source, page, raw in corpus:
        for kind in ("page", "chunk"):
            yield {
                "id": f"{doc_id}/{page}/{kind}",
                "kind": kind,
                "doc_id": doc_id,
                "source": source,
                "title": "",
                "body": raw,
                "meta": json.dumps({"locator": {"kind": "page", "page": page}}),
            }


@pytest.mark.parametrize("profile", [LEGACY_PROFILE, UNICODE_PROFILE])
def test_native_multilingual_source_locations(tmp_path, profile):
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    corpus, cases = fixture["rows"], fixture["cases"]
    gold_text = {(d, s, p): raw for d, s, p, raw in corpus}
    assert len(gold_text) == len(corpus) == 13
    assert len({case[0] for case in cases}) == len(cases) == 14

    store = LexicalStore(tmp_path, profile=profile)
    store.add(list(_rows(corpus)))
    store = LexicalStore(tmp_path, profile=profile)  # Resume from the persisted schema.
    assert store.count() == 2 * len(corpus)

    for kind, retrieve in (("page", search_pages), ("chunk", search_chunks)):
        top1 = recall3 = 0
        mismatches = []
        for name, query, expected in cases:
            hits = retrieve(store, query, top_k=3)
            actual = []
            for hit in hits:
                assert hit.locator and hit.locator["kind"] == "page"
                identity = (hit.doc_id, hit.source, hit.locator["page"])
                assert hit.chunk_id == f"{identity[0]}/{identity[2]}/{kind}"
                assert hit.text == gold_text[identity]  # No NFC rewriting of cited text.
                actual.append(identity)
            if expected is None:
                # These queries lack literal tokens, not authoritative no-answer labels.
                assert not hits, name
                continue
            exact = tuple(expected)
            if actual[:1] != [exact]:
                mismatches.append(name)
            top1 += actual[:1] == [exact]
            recall3 += exact in actual

        print(f"{profile} {kind}: exact top-1 {top1}/11; exact recall@3 {recall3}/11")
        if profile == UNICODE_PROFILE:
            assert not mismatches
            assert top1 == recall3 == 11
