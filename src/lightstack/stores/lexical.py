"""Vectorless lexical index over pages and chunks — tantivy BM25."""

from __future__ import annotations

import re
import shutil
import unicodedata
from pathlib import Path
from threading import Lock
from typing import Any

import tantivy

from ..errors import StoreError
from ..provenance import locator_from_meta
from ..utils import get_logger

log = get_logger("lightstack.lexical")

LEGACY_PROFILE = "legacy-v1"
UNICODE_PROFILE = "unicode-nfc-v1"
_LEXICAL_PROFILES = (LEGACY_PROFILE, UNICODE_PROFILE)
_UNICODE_TOKENIZER = "lightstack_unicode_nfc_v1"
_UNICODE_SEARCH_FIELDS = ("title_search", "body_search")
_LITERAL_SEARCH_FIELDS = ("title", "body")
_MAX_UNICODE_TERM_BYTES = 128
_BAD_QUERY_CHARS = re.compile(r'[\[\]{}()^"~*?:\\/&|!+-]')
_IDENTIFIER = re.compile(r"([a-zA-Z]{2,12})-([0-9]{1,12})")


def _schema_for(profile: str) -> tantivy.Schema:
    b = tantivy.SchemaBuilder()
    b.add_text_field("id", stored=True, tokenizer_name="raw")
    b.add_text_field("kind", stored=True, tokenizer_name="raw")
    b.add_text_field("doc_id", stored=True, tokenizer_name="raw")
    b.add_text_field("title", stored=True)
    b.add_text_field("body", stored=True)
    b.add_text_field("source", stored=True, tokenizer_name="raw")
    b.add_text_field("meta", stored=True, tokenizer_name="raw")
    if profile == UNICODE_PROFILE:
        for field in _UNICODE_SEARCH_FIELDS:
            b.add_text_field(field, tokenizer_name=_UNICODE_TOKENIZER)
    return b.build()


def lexical_profile_for_schema(schema: tantivy.Schema) -> str | None:
    """Read exact persisted schema identity, including tokenizer/version name."""
    return next((profile for profile in _LEXICAL_PROFILES if schema == _schema_for(profile)), None)


def _unicode_analyzer() -> tantivy.TextAnalyzer:
    # Retain combining marks as part of words. NFC is applied to derived
    # fields/query separately; this is neither accent folding nor stemming.
    return (
        tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.regex(r"[\p{L}\p{M}\p{N}]+"))
        .filter(tantivy.Filter.remove_long(_MAX_UNICODE_TERM_BYTES))
        .filter(tantivy.Filter.lowercase())
        .build()
    )


class LexicalStore:
    def __init__(self, root: Path, profile: str = LEGACY_PROFILE):
        if profile not in _LEXICAL_PROFILES:
            raise ValueError(f"unsupported lexical profile: {profile!r}")
        self.dir = Path(root) / "lexical"
        self._profile = profile
        self._index: tantivy.Index | None = None
        self._open_lock = Lock()

    @property
    def profile(self) -> str:
        return self._profile

    def _schema(self) -> tantivy.Schema:
        return _schema_for(self._profile)

    def _register(self, index: tantivy.Index) -> None:
        if self._profile == UNICODE_PROFILE:
            index.register_tokenizer(_UNICODE_TOKENIZER, _unicode_analyzer())

    def _existing_index(self) -> tantivy.Index | None:
        """Open only known profile-compatible indexes; never create or erase one."""
        if not self.dir.exists():
            return None
        try:
            if not tantivy.Index.exists(str(self.dir)):
                if any(self.dir.iterdir()):
                    raise StoreError("lexical directory contains an unrecognized index; explicit rebuild required")
                return None
            index = tantivy.Index.open(str(self.dir))
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f"corrupt lexical index at {self.dir}; explicit rebuild required") from exc
        actual = lexical_profile_for_schema(index.schema)
        if actual != self._profile:
            raise StoreError(
                f"lexical profile mismatch: index={actual or 'unknown'}, configured={self._profile}; "
                "explicit reset and re-index required"
            )
        self._register(index)
        return index

    def validate_profile(self) -> None:
        """Non-creating admission check, before corpus writes or cached answers."""
        with self._open_lock:
            if self._index is None:
                self._index = self._existing_index()

    def _open(self) -> tantivy.Index:
        existing = self._index
        if existing is not None:
            return existing
        # Parallel readers must never observe a newly created index before its
        # initialization commit. Mutations still require the caller's write gate.
        with self._open_lock:
            if self._index is not None:
                return self._index
            index = self._existing_index()
            if index is None:
                self.dir.mkdir(parents=True, exist_ok=True)
                index = tantivy.Index(self._schema(), path=str(self.dir))
                self._register(index)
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
            fields = {
                "id": [str(d["id"])],
                "kind": [str(d.get("kind", "chunk"))],
                "doc_id": [str(d.get("doc_id", ""))],
                "title": [str(d.get("title", ""))],
                "body": [str(d.get("body", ""))],
                "source": [str(d.get("source", ""))],
                "meta": [str(d.get("meta", "{}"))],
            }
            if self._profile == UNICODE_PROFILE:
                # Derived search data only; raw originals remain the citation
                # and exact identifier retrieval authority.
                fields.update({
                    "title_search": [unicodedata.normalize("NFC", fields["title"][0])],
                    "body_search": [unicodedata.normalize("NFC", fields["body"][0])],
                })
            writer.add_document(tantivy.Document(**fields))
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
        if self._profile == UNICODE_PROFILE:
            q = unicodedata.normalize("NFC", q)
            fields = list(_UNICODE_SEARCH_FIELDS)
        else:
            fields = list(_LITERAL_SEARCH_FIELDS)
        try:
            parsed = index.parse_query(q, fields)
        except Exception:
            if self._profile == UNICODE_PROFILE:
                # Do not apply Python's \w fallback, which drops dependent
                # marks. Use the actual analyzer and literal term queries.
                terms = list(dict.fromkeys(_unicode_analyzer().analyze(q)))[:64]
                if not terms:
                    return []
                parsed = tantivy.Query.boolean_query([
                    (tantivy.Occur.Should, tantivy.Query.term_query(index.schema, field, term))
                    for field in fields for term in terms
                ])
            else:
                words = " ".join(re.findall(r"\w{3,}", q))
                if not words:
                    return []
                parsed = index.parse_query(words, fields)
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
            for field in _LITERAL_SEARCH_FIELDS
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
