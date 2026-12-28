"""Embedded graph store on SQLite — zero infrastructure, recursive-CTE capable."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import unicodedata
from pathlib import Path
from typing import Any

from ...types import ChunkExtraction
from ...utils import get_logger, norm_name, sha1
from .base import GraphStore

log = get_logger("lightstack.graph.sqlite")

_MAX_SEEDS = 60
_MAX_HOPS = 3
_MAX_FRONTIER = 60
_MAX_EDGES_PER_HOP = 200
_MAX_CHUNKS = 40
_MAX_PREDICATE_TERMS = 12
_QUERY_WORD = re.compile(r"[^\W_]{3,}")


def _predicate_words(text: str) -> list[str]:
    return _QUERY_WORD.findall(unicodedata.normalize("NFC", text.casefold()))


def _predicate_overlap(predicate: str, *terms: str) -> int:
    return len(set(_predicate_words(predicate)).intersection(terms))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS entities(
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_norm TEXT NOT NULL,
    type TEXT NOT NULL DEFAULT 'concept',
    description TEXT NOT NULL DEFAULT '',
    degree INTEGER NOT NULL DEFAULT 0,
    UNIQUE(name_norm, type)
);
CREATE TABLE IF NOT EXISTS relations(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    rel TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    chunk_id TEXT NOT NULL DEFAULT '',
    doc_id TEXT NOT NULL DEFAULT '',
    weight REAL NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS idx_rel_src ON relations(src_id);
CREATE INDEX IF NOT EXISTS idx_rel_dst ON relations(dst_id);
CREATE TABLE IF NOT EXISTS chunk_entities(
    chunk_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    PRIMARY KEY(chunk_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_chunk_entities_entity ON chunk_entities(entity_id, chunk_id);
CREATE TABLE IF NOT EXISTS communities(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL DEFAULT '',
    keywords TEXT NOT NULL DEFAULT '[]',
    member_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS cache(
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
"""


class SQLiteGraphStore(GraphStore):
    backend = "sqlite"

    def __init__(self, root: Path):
        self.path = Path(root) / "graph.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.create_function("predicate_overlap", -1, _predicate_overlap, deterministic=True)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _entity_id(name: str, etype: str) -> str:
        return "e" + sha1(f"{norm_name(name)}|{etype}")[:20]

    # -- writes --------------------------------------------------------------
    def upsert_extraction(self, extraction: ChunkExtraction, chunk_id: str, doc_id: str) -> None:
        with self._lock, self._conn:
            cur = self._conn.cursor()
            id_map: dict[str, str] = {}
            for ent in extraction.entities:
                eid = self._entity_id(ent.name, ent.type)
                id_map[norm_name(ent.name)] = eid
                cur.execute(
                    """
                    INSERT INTO entities(id, name, name_norm, type, description, degree)
                    VALUES(?,?,?,?,?,1)
                    ON CONFLICT(name_norm, type) DO UPDATE SET
                        degree = degree + 1,
                        description = CASE
                            WHEN length(excluded.description) > length(entities.description)
                            THEN excluded.description ELSE entities.description END
                    """,
                    (eid, ent.name.strip(), norm_name(ent.name), ent.type, ent.description or ""),
                )
            for rel in extraction.relationships:
                src = id_map.get(norm_name(rel.source))
                dst = id_map.get(norm_name(rel.target))
                if not src or not dst or src == dst:
                    continue
                cur.execute(
                    """
                    INSERT INTO relations(src_id, dst_id, rel, description, chunk_id, doc_id, weight)
                    VALUES(?,?,?,?,?,?,1.0)
                    """,
                    (src, dst, rel.relation, rel.description or "", chunk_id, doc_id),
                )
            for eid in set(id_map.values()):
                cur.execute(
                    "INSERT OR IGNORE INTO chunk_entities(chunk_id, entity_id) VALUES(?,?)",
                    (chunk_id, eid),
                )

    def save_communities(self, communities: list[dict[str, Any]]) -> None:
        with self._lock, self._conn:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM communities")
            for c in communities:
                cur.execute(
                    "INSERT INTO communities(summary, keywords, member_ids) VALUES(?,?,?)",
                    (
                        c.get("summary", ""),
                        json.dumps(c.get("keywords", [])),
                        json.dumps(c.get("member_ids", [])),
                    ),
                )

    def cache_put(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache(k, v) VALUES(?,?)", (key, value)
            )
            self._conn.commit()

    # -- reads ---------------------------------------------------------------
    def neighborhood(self, query: str, limit: int = 25, max_hops: int = 2) -> dict[str, Any]:
        normalized_query = norm_name(query)
        tokens = list(dict.fromkeys(t for t in normalized_query.split() if len(t) >= 3))[:6]
        empty = {"seeds": [], "entities": [], "relations": [], "chunk_ids": []}
        if not tokens or limit <= 0:
            return empty
        limit = min(limit, _MAX_SEEDS)
        hops = max(1, min(int(max_hops), _MAX_HOPS))
        # Literal predicate matches provide a cheap relevance signal. They are
        # not semantic similarity or a calibrated probability.
        terms = list(dict.fromkeys(_predicate_words(query)))[:_MAX_PREDICATE_TERMS]
        # Score in SQLite so a high-degree node cannot hide a later match
        # behind the candidate cap. Use the same score for final ranking.
        term_marks = ", ".join("?" for _ in terms)
        predicate_hits = f"predicate_overlap(rel, {term_marks})" if terms else "0"
        with self._lock:
            cur = self._conn.cursor()
            # Rank all token matches together. Per-token quotas used to discard real
            # matches entirely for small limits. INSTR treats punctuation literally.
            hits = " + ".join("(instr(name_norm, ?) > 0)" for _ in tokens)
            rows = cur.execute(
                f"SELECT id, name, type, description, degree FROM "
                f"(SELECT *, ({hits}) AS hits FROM entities) "
                "WHERE hits > 0 ORDER BY (name_norm = ?) DESC, hits DESC, degree DESC, id LIMIT ?",
                (*tokens, normalized_query, limit),
            ).fetchall()
            seeds = [
                {"id": r[0], "name": r[1], "type": r[2], "description": r[3], "degree": r[4]}
                for r in rows
            ]
            if not seeds:
                return empty

            seed_ids = [s["id"] for s in seeds]
            frontier = seed_ids
            depth = dict.fromkeys(seed_ids, 0)
            entity_rows: dict[str, tuple | None] = {row[0]: row for row in rows}
            relation_rows: list[tuple] = []
            seen_rel_ids: set[int] = set()
            for hop in range(1, hops + 1):
                if not frontier:
                    break
                marks = ",".join("?" * len(frontier))
                previous = sorted(seen_rel_ids)
                exclude = f" AND id NOT IN ({','.join('?' * len(previous))})" if previous else ""
                # Prefer observed predicates linked to the query BEFORE the
                # fanout cap, rather than losing them to older hub edges.
                rels = cur.execute(
                    f"SELECT id, src_id, dst_id, rel, description, chunk_id, "
                    f"{predicate_hits} AS hits FROM relations "
                    f"WHERE (src_id IN ({marks}) OR dst_id IN ({marks})){exclude} "
                    "ORDER BY hits DESC, chunk_id, src_id, dst_id, rel, description, id LIMIT ?",
                    (*terms, *frontier, *frontier, *previous, _MAX_EDGES_PER_HOP),
                ).fetchall()
                new_frontier: list[str] = []
                for row in rels:
                    rid, src, dst, *_rest = row
                    seen_rel_ids.add(rid)
                    relation_rows.append(row)
                    for node in (src, dst):
                        if node not in depth:
                            depth[node] = hop
                            new_frontier.append(node)
                            entity_rows[node] = None
                frontier = new_frontier[:_MAX_FRONTIER]

            missing = [eid for eid, row in entity_rows.items() if row is None]
            if missing:
                marks = ",".join("?" * len(missing))
                for eid, name, etype, desc, deg in cur.execute(
                    f"SELECT id, name, type, description, degree FROM entities WHERE id IN ({marks})",
                    missing,
                ).fetchall():
                    entity_rows[eid] = (eid, name, etype, desc, deg)

            entities = [
                {"id": r[0], "name": r[1], "type": r[2], "description": r[3], "degree": r[4]}
                for r in entity_rows.values()
                if r is not None
            ]
            # Candidate evidence includes seed-only mentions; never require an
            # extracted relationship to retrieve a chunk with direct evidence.
            seed_marks = ",".join("?" * len(seed_ids))
            seed_mentions = cur.execute(
                f"SELECT chunk_id, COUNT(*) AS matches FROM chunk_entities "
                f"WHERE entity_id IN ({seed_marks}) AND chunk_id != '' "
                "GROUP BY chunk_id ORDER BY matches DESC, chunk_id LIMIT ?",
                (*seed_ids, _MAX_CHUNKS),
            ).fetchall()
            chunk_hits: dict[str, int] = {}
            chunk_depth: dict[str, int] = {}
            for _, src, dst, _rel, _desc, cid, hits in relation_rows:
                if not cid:
                    continue
                chunk_hits[cid] = max(chunk_hits.get(cid, 0), hits)
                # A chunk reaching the seed through a traversed relation is
                # proximity-zero when the relation is directly incident to it.
                distance = min(depth[src], depth[dst])
                chunk_depth[cid] = min(chunk_depth.get(cid, _MAX_HOPS), distance)
            for cid, _ in seed_mentions:
                chunk_depth[cid] = 0

            candidate_ids = sorted(chunk_depth)
            seed_counts: dict[str, int] = {}
            if candidate_ids:
                candidate_marks = ",".join("?" * len(candidate_ids))
                seed_counts = dict(cur.execute(
                    f"SELECT chunk_id, COUNT(*) FROM chunk_entities "
                    f"WHERE entity_id IN ({seed_marks}) AND chunk_id IN ({candidate_marks}) GROUP BY chunk_id",
                    (*seed_ids, *candidate_ids),
                ))
            for cid in seed_counts:
                chunk_depth[cid] = 0

            def rank(cid: str) -> tuple[int, int, int, str]:
                return (
                    -seed_counts.get(cid, 0),
                    -chunk_hits.get(cid, 0),
                    chunk_depth.get(cid, _MAX_HOPS + 1),
                    cid,
                )

            chunk_ids = sorted(candidate_ids, key=rank)[:_MAX_CHUNKS]
            relation_rows.sort(
                key=lambda r: (rank(r[5]), -r[6], r[1], r[2], r[3], r[4], r[0]),
            )
            return {
                "seeds": seeds,
                "entities": entities,
                "relations": [
                    {"id": r[0], "src": r[1], "dst": r[2], "rel": r[3], "description": r[4], "chunk_id": r[5]}
                    for r in relation_rows
                ],
                "chunk_ids": chunk_ids,
            }

    def all_entities(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, type, description, degree FROM entities"
            ).fetchall()
        return [{"id": r[0], "name": r[1], "type": r[2], "description": r[3], "degree": r[4]} for r in rows]

    def all_relations(self) -> list[tuple[str, str, float]]:
        with self._lock:
            rows = self._conn.execute("SELECT src_id, dst_id, SUM(weight) FROM relations GROUP BY src_id, dst_id").fetchall()
        return [(r[0], r[1], float(r[2])) for r in rows]

    def community_summaries(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT id, summary, keywords, member_ids FROM communities").fetchall()
        return [
            {
                "id": r[0],
                "summary": r[1],
                "keywords": json.loads(r[2]),
                "member_ids": json.loads(r[3]),
            }
            for r in rows
        ]

    def cache_get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        return row[0] if row else None

    def stats(self) -> dict[str, int]:
        with self._lock:
            e = self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
            r = self._conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
            c = self._conn.execute("SELECT COUNT(*) FROM communities").fetchone()[0]
        return {"entities": e, "relations": r, "communities": c}

    def clear(self) -> None:
        with self._lock:
            self._conn.executescript(
                "DELETE FROM relations; DELETE FROM chunk_entities; DELETE FROM entities; DELETE FROM communities;"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
