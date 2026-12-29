"""Optional aggregate-only parity check for the values used to display chunk evidence."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256

# Input work limits, not peak native parser/process memory guarantees.
MAX_FIELD_BYTES = 512 * 1024
MAX_PROJECTED_BYTES = 64 * 1024 * 1024
_Identity = tuple[str, str]


class ChunkEvidence:
    """Retain only per-ID fingerprints, never raw text or returned digests."""

    def __init__(self):
        self.lexical: dict[_Identity, bytes] = {}
        self.vector: dict[_Identity, bytes] = {}
        self.remaining = MAX_PROJECTED_BYTES
        self.available = True

    def _record(self, table: dict[_Identity, bytes], identity: _Identity, fields: Iterable) -> None:
        digest = sha256()
        if identity in table:
            self.available = False
            return
        for value in fields:
            if value is None or len(value) > min(self.remaining, MAX_FIELD_BYTES):
                self.available = False
                return
            self.remaining -= len(value)
            # Frame each value; field-boundary shifts must not appear equal.
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)
        table[identity] = digest.digest()

    def observe_lexical(self, identity: _Identity, doc) -> None:
        def fields():
            for field in ("title", "source", "body", "meta"):
                values = doc.get_all(field)
                if len(values) != 1 or not isinstance(values[0], str) or len(values[0]) > min(self.remaining, MAX_FIELD_BYTES):
                    yield None
                    return
                yield values[0].encode("utf-8")

        self._record(self.lexical, identity, fields())

    def observe_vector(self, table, count: int) -> list[_Identity] | None:
        """Project only the selected columns. Stop on incomplete or over-budget inputs."""
        import pyarrow as pa

        fields = ["title", "source", "text", "meta"]
        names = ["id", "doc_id", *fields]
        if not all(pa.types.is_string(table.schema.field(name).type) for name in names):
            self.available = False
            return None
        rows = []
        for batch in table.search().select(names).limit(count).to_batches(batch_size=8):
            cols = [batch.column(name) for name in fields]
            for i in range(batch.num_rows):
                identity = batch.column("id")[i].as_py(), batch.column("doc_id")[i].as_py()
                if not all(isinstance(item, str) and 0 < len(item) <= 1024 for item in identity):
                    raise ValueError("invalid vector identity")
                # Hash slices of Arrow's UTF-8 buffers; do not copy entire
                # batch strings or vector values into Python.
                values = (col[i] for col in cols)
                self._record(self.vector, identity, (v.as_buffer() if v.is_valid else None for v in values))
                if not self.available:
                    return None
                rows.append(identity)
        return rows

    def report(self, *, stable: bool) -> dict:
        if not stable or not self.available or self.lexical.keys() != self.vector.keys():
            return {"status": "unknown", "compared_chunks": None, "mismatched_chunks": None}
        mismatch = sum(value != self.vector[identity] for identity, value in self.lexical.items())
        return {
            "status": "mismatch" if mismatch else "match",
            "compared_chunks": len(self.lexical),
            "mismatched_chunks": mismatch,
        }
