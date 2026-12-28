"""Vectorless lexical index over pages and chunks — tantivy BM25."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from threading import Lock
from typing import Any

import tantivy

from ..errors import StoreError
from ..provenance import locator_from_meta
from ..utils import get_logger

log = get_logger("lightstack.lexical")

_SCHEMA_FIELDS = ("id", "kind", "doc_id", "title", "body", "source", "meta")
_BAD_QUERY_CHARS = re.compile(r'[\[\]{}()^"~*?:\\/&|!+-]')
_IDENTIFIER = re.compile(r"([a-zA-Z]{2,12})-([0-9]{1,12})")


class LexicalStore:
    def __init__(self, root: Path):
        self.dir = Path(root) / "lexical"
        self._index: tantivy.Index | None = None
        self._open_lock = Lock()

    def _schema(self) -> tantivy.Schema:
        b = tantivy.SchemaBuilder()
        b.add_text_field("id", stored=True, tokenizer_name="raw")
        b.add_text_field("kind", stored=True, tokenizer_name="raw")
        b.add_text_field("doc_id", stored=True, tokenizer_name="raw")
        b.add_text_field("title", stored=True)
        b.add_text_field("body", stored=True)
        b.add_text_field("source", stored=True, tokenizer_name="raw")
        b.add_text_field("meta", stored=True, tokenizer_name="raw")
        return b.build()

    def _open(self) -> tantivy.Index:
        existing = self._index
        if existing is not None:
            return existing
        # Parallel readers must never observe a newly created index before its
        # initialization commit. Mutations still require the caller's write gate.
        with self._open_lock:
            if self._index is not None:
                return self._index
            if self.dir.exists() and tantivy.Index.exists(str(self.dir)):
                try:
                    index = tantivy.Index.open(str(self.dir))
                except Exception as e:
                    raise StoreError(f"corrupt lexical index at {self.dir}; run `lightstack reset` ({e})") from e
            else:
                self.dir.mkdir(parents=True, exist_ok=True)
                index = tantivy.Index(self._schema(), path=str(self.dir))
                index.writer().commit()
            self._index = index
            return index

    def add(self, docs: list[dict[str, Any]]) -> None:
        """Each doc: id, kind(page|chunk), doc_id, title, body, source, meta(json str)."""
        if not docs:
            return
        index = self._open()
        writer = index.writer(heap_size=80_000_000)
        for d in docs:
            writer.add_document(
                tantivy.Document(
                    id=[str(d["id"])],
                    kind=[str(d.get("kind", "chunk"))],
                    doc_id=[str(d.get("doc_id", ""))],
                    title=[str(d.get("title", ""))],
                    body=[str(d.get("body", ""))],
                    source=[str(d.get("source", ""))],
                    meta=[str(d.get("meta", "{}"))],
                )
            )
        writer.commit()
        writer.wait_merging_threads()
        index.reload()

    def delete_doc(self, doc_id: str) -> int:
        index = self._open()
        writer = index.writer()
        before = index.searcher().num_docs
        writer.delete_documents_by_term("doc_id", doc_id)
        writer.commit()
        writer.wait_merging_threads()
        index.reload()
        return before - index.searcher().num_docs

    @staticmethod
    def _project(doc: dict[str, Any], score: float) -> dict[str, Any]:
        return {
            "id": doc["id"][0],
            "kind": doc["kind"][0],
            "doc_id": doc["doc_id"][0],
            "title": doc["title"][0] if doc.get("title") else "",
            "text": doc["body"][0] if doc.get("body") else "",
            "source": doc["source"][0] if doc.get("source") else "",
            "score": float(score),
            "locator": locator_from_meta(doc["meta"][0] if doc.get("meta") else None),
        }

    def search(self, query: str, kind: str | None = None, top_k: int = 10) -> list[dict[str, Any]]:
        q = _BAD_QUERY_CHARS.sub(" ", query).strip()
        if not q or top_k <= 0:
            return []
        index = self._open()
        try:
            parsed = index.parse_query(q, ["title", "body"])
        except Exception:
            words = " ".join(re.findall(r"\w{3,}", q))
            if not words:
                return []
            parsed = index.parse_query(words, ["title", "body"])
        return self._search_hits(index, parsed, kind, top_k)

    def search_identifier_candidates(
        self, identifier: str, *, top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Read chunk candidates with adjacent identifier tokens; callers check literal spelling."""
        match = _IDENTIFIER.fullmatch(identifier)
        if match is None or top_k <= 0:
            return []
        index = self._open()
        terms = [term.lower() for term in match.groups()]
        parsed = tantivy.Query.boolean_query([
            (tantivy.Occur.Should, tantivy.Query.phrase_query(index.schema, field, terms))
            for field in ("title", "body")
        ])
        return self._search_hits(index, parsed, "chunk", top_k)

    def _search_hits(
        self, index: tantivy.Index, parsed: tantivy.Query, kind: str | None, top_k: int,
    ) -> list[dict[str, Any]]:
        if kind is not None:
            # Exact stored-kind filter: never downgrade a chunk/page query into
            # an unfiltered query when parser syntax is unusual.
            kind_query = tantivy.Query.term_query(index.schema, "kind", kind, index_option="basic")
            parsed = tantivy.Query.boolean_query([
                (tantivy.Occur.Must, parsed),
                (tantivy.Occur.Must, kind_query),
            ])
        searcher = index.searcher()
        hits = searcher.search(parsed, top_k).hits
        return [self._project(searcher.doc(addr).to_dict(), score) for score, addr in hits]

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        index = self._open()
        searcher = index.searcher()
        found: dict[str, dict[str, Any]] = {}
        for cid in ids:
            try:
                q = tantivy.Query.term_query(index.schema, "id", cid, index_option="basic")
                hits = searcher.search(q, 1).hits
                if not hits:
                    continue
                doc = self._project(searcher.doc(hits[0][1]).to_dict(), 0.0)
                if doc["id"] == cid:
                    found[cid] = doc
            except Exception as e:
                log.debug("get_by_ids missed %s (%s)", cid, e)
                continue
        return [found[i] for i in ids if i in found]

    def count(self) -> int:
        if self._index is None and not self.dir.exists():
            return 0
        return self._open().searcher().num_docs

    def clear(self) -> None:
        with self._open_lock:
            self._index = None
            if self.dir.exists():
                shutil.rmtree(self.dir, ignore_errors=True)
