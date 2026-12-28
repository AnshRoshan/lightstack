"""Explicit named local retrieval scopes, not ACLs or source ownership.

Definitions contain only user-selected names and exact opaque indexed document
IDs. They never read original files, auto-index, modify indexes, or remove
documents. A collection remains stale when any saved ID no longer exists.
The service must resolve selections under its existing corpus operation gate;
this small store does not establish authorization or cross-process publication.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import unicodedata
import uuid
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from .errors import LightStackError
from .local_sqlite_snapshot import (
    LocalSnapshotUnavailable,
    _no_sidecars,
    open_quiescent_rollback_snapshot,
)
from .metadata_filters import MetadataFilter
from .source_inventory import InventoryUnavailable, _read_fixed, _signature, inspect_sources

MAX_COLLECTIONS = 64
MAX_NAME_CHARS = 80
MAX_STORE_BYTES = 1024 * 1024
MAX_VERSION = 2_147_483_647
COLLECTIONS_FILE = "document-collections-v1.sqlite3"
_ID = re.compile(r"col_[0-9a-f]{32}")
_READY = re.compile(rb"ready:[0-9a-f]{32}")
_DIGEST = re.compile(r"(?i)[0-9a-f]{40,64}")
_SCHEMA = """
CREATE TABLE collections (
    collection_id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    name_key TEXT UNIQUE NOT NULL,
    version INTEGER NOT NULL,
    doc_ids TEXT NOT NULL
)
"""


class CollectionUnavailable(LightStackError):
    code = "collection_unavailable"


class CollectionConflict(CollectionUnavailable):
    code = "collection_conflict"


def _name(value: object) -> tuple[str, str]:
    if (
        not isinstance(value, str) or not 1 <= len(value) <= MAX_NAME_CHARS
        or value.strip() != value or value in {".", ".."}
        or any(unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in value)
        or any(char in value for char in "/\\<>")
        or re.match(r"^[A-Za-z]:", value) or _DIGEST.search(value)
    ):
        raise CollectionUnavailable("Collection name must be a short display label, not a path or digest.")
    return value, unicodedata.normalize("NFC", value).casefold()


def _filter(ids: object) -> MetadataFilter:
    try:
        return MetadataFilter(doc_ids=ids)
    except (ValidationError, TypeError, ValueError):
        raise CollectionUnavailable("Select between one and sixteen distinct exact indexed document IDs.") from None


def _identity(value: object, version: object) -> None:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise CollectionUnavailable("Invalid collection identifier.")
    if type(version) is not int or not 1 <= version <= MAX_VERSION:
        raise CollectionUnavailable("An exact current collection version is required.")


def _reject_constant(_value: str):
    raise CollectionUnavailable("Collection definitions are invalid.")


class DocumentCollections:
    """Bounded private local SQLite metadata with atomic explicit updates."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / COLLECTIONS_FILE

    def _ready(self) -> bytes:
        try:
            marker = _read_fixed(self.root / "cache-revision", 64)
            if marker is None or _READY.fullmatch(marker) is None:
                raise CollectionUnavailable("Collections require a ready indexed corpus.")
            return marker
        except (InventoryUnavailable, OSError, ValueError):
            raise CollectionUnavailable("Collections require a ready indexed corpus.") from None

    def _publication(self) -> tuple[bytes, tuple | None]:
        marker = self._ready()
        try:
            info = (self.root / "manifest.jsonl").lstat()
        except FileNotFoundError:
            return marker, None
        except OSError:
            raise CollectionUnavailable("Indexed sources changed; refresh before selecting a collection.") from None
        if not stat.S_ISREG(info.st_mode):
            raise CollectionUnavailable("Collections require a ready indexed corpus.")
        return marker, _signature(info)

    def _inventory(self) -> tuple[set[str], tuple[bytes, tuple | None]]:
        revision = self._publication()
        try:
            report = inspect_sources(self.root)
        except InventoryUnavailable:
            raise CollectionUnavailable("Collections require a ready indexed corpus.") from None
        if self._publication() != revision:
            raise CollectionUnavailable("Indexed sources changed; refresh before selecting a collection.")
        return {row["doc_id"] for row in report["sources"]}, revision

    def _check_revision(self, revision: tuple[bytes, tuple | None]) -> None:
        if self._publication() != revision:
            raise CollectionUnavailable("Indexed sources changed; refresh before selecting a collection.")

    @contextmanager
    def _connection(self, *, write: bool, allow_create: bool = False):
        """Never create a file on read; reject malformed or oversized stores."""
        try:
            if not write:
                if self.path.parent.is_symlink():
                    raise CollectionUnavailable("Collection definitions are unavailable.")
                _no_sidecars(self.path)
            try:
                info = self.path.lstat()
            except FileNotFoundError:
                if not write:
                    yield None
                    return
                if not allow_create:
                    raise CollectionUnavailable("Collection definition does not exist.") from None
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
                fd = os.open(self.path, flags, 0o600)
                os.close(fd)
                created = True
            else:
                if (
                    not stat.S_ISREG(info.st_mode) or info.st_size > MAX_STORE_BYTES
                    or (os.name == "posix" and info.st_mode & 0o077)
                ):
                    raise CollectionUnavailable("Collection definitions are unavailable or exceed bounds.")
                created = False

            if write:
                conn = sqlite3.connect(self.path.absolute().as_uri() + "?mode=rw", uri=True, timeout=0.25)
            else:
                conn = open_quiescent_rollback_snapshot(self.path, max_bytes=MAX_STORE_BYTES)
            try:
                conn.execute("PRAGMA trusted_schema=OFF")
                if created:
                    conn.execute("PRAGMA journal_mode=DELETE")
                    conn.execute("PRAGMA secure_delete=ON")
                    conn.execute("PRAGMA auto_vacuum=FULL")
                    with conn:
                        conn.execute("BEGIN IMMEDIATE")
                        conn.execute(_SCHEMA)
                        conn.execute("PRAGMA user_version=1")
                if not write:
                    conn.execute("PRAGMA query_only=ON")
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                objects = conn.execute(
                    "SELECT type,name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
                ).fetchall()
                if version != 1 or objects != [("table", "collections")]:
                    raise CollectionUnavailable("Collection definitions are unavailable or invalid.")
                fields = [row[1] for row in conn.execute("PRAGMA table_info(collections)")]
                if fields != ["collection_id", "name", "name_key", "version", "doc_ids"]:
                    raise CollectionUnavailable("Collection definitions are unavailable or invalid.")
                if write and conn.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                    raise CollectionUnavailable("Collection definitions use an unsupported storage mode.")
                if write:
                    conn.execute("PRAGMA secure_delete=ON")
                    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
                    if type(page_size) is not int or not 512 <= page_size <= 65_536:
                        raise CollectionUnavailable("Collection definitions use an unsupported page size.")
                    conn.execute(f"PRAGMA max_page_count={MAX_STORE_BYTES // page_size}")
                yield conn
                if not write:
                    _no_sidecars(self.path)
                    if _signature(self.path.lstat()) != _signature(info):
                        raise CollectionUnavailable("Collection definitions changed; refresh before selecting.")
            finally:
                conn.close()
        except CollectionUnavailable:
            raise
        except (LocalSnapshotUnavailable, sqlite3.Error, OSError, TypeError, ValueError, OverflowError):
            raise CollectionUnavailable("Collection definitions could not be read or updated safely.") from None

    @staticmethod
    def _rows(conn) -> list[dict]:
        if conn is None:
            return []
        raw = conn.execute(
            "SELECT collection_id,name,name_key,version,doc_ids "
            "FROM collections ORDER BY name_key,collection_id LIMIT ?",
            (MAX_COLLECTIONS + 1,),
        ).fetchall()
        if len(raw) > MAX_COLLECTIONS:
            raise CollectionUnavailable("Collection definition limit exceeded.")
        rows = []
        names = set()
        ids = set()
        for identifier, name, name_key, version, encoded in raw:
            _identity(identifier, version)
            validated, key = _name(name)
            if (
                name_key != key or key in names or identifier in ids
                or not isinstance(encoded, str) or len(encoded) > 4096
            ):
                raise CollectionUnavailable("Collection definitions are invalid.")
            members = json.loads(encoded, parse_constant=_reject_constant)
            metadata = _filter(members)
            if members != metadata.doc_ids:
                raise CollectionUnavailable("Collection definition contains non-canonical document IDs.")
            names.add(key)
            ids.add(identifier)
            rows.append({"collection_id": identifier, "name": validated, "name_key": key,
                         "version": version, "doc_ids": metadata.doc_ids})
        return rows

    @staticmethod
    def _public(row: dict, current_ids: set[str]) -> dict:
        missing = [identifier for identifier in row["doc_ids"] if identifier not in current_ids]
        return {
            "collection_id": row["collection_id"],
            "name": row["name"],
            "version": row["version"],
            "doc_ids": list(row["doc_ids"]),
            "source_count": len(row["doc_ids"]),
            "status": "stale" if missing else "ready",
            "missing_doc_ids": missing,
        }

    @staticmethod
    def _require_members(ids: list[str], current_ids: set[str]) -> None:
        if not set(ids) <= current_ids:
            raise CollectionUnavailable("Collection contains missing indexed document IDs; refresh or explicitly update it.")

    def list(self) -> dict:
        current_ids, revision = self._inventory()
        with self._connection(write=False) as conn:
            rows = self._rows(conn)
        self._check_revision(revision)
        return {
            "scope": "local_retrieval_scope_not_acl",
            "collections": [self._public(row, current_ids) for row in rows],
        }

    def create(self, name: str, doc_ids: list[str]) -> dict:
        label, key = _name(name)
        metadata = _filter(doc_ids)
        current_ids, revision = self._inventory()
        self._require_members(metadata.doc_ids, current_ids)
        with self._connection(write=True, allow_create=True) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = self._rows(conn)
            if len(rows) >= MAX_COLLECTIONS:
                raise CollectionConflict("Collection definition limit reached.")
            if any(row["name_key"] == key for row in rows):
                raise CollectionConflict("A collection with that name already exists.")
            row = {"collection_id": "col_" + uuid.uuid4().hex, "name": label,
                   "name_key": key, "version": 1, "doc_ids": metadata.doc_ids}
            conn.execute(
                "INSERT INTO collections(collection_id,name,name_key,version,doc_ids) VALUES (?,?,?,?,?)",
                (row["collection_id"], label, key, 1, json.dumps(metadata.doc_ids)),
            )
            self._check_revision(revision)
        return self._public(row, current_ids)

    def update(
        self, collection_id: str, expected_version: int, *, name: str, doc_ids: list[str],
    ) -> dict:
        _identity(collection_id, expected_version)
        label, key = _name(name)
        metadata = _filter(doc_ids)
        current_ids, revision = self._inventory()
        self._require_members(metadata.doc_ids, current_ids)
        # An update must never create a missing definition store.
        with self._connection(write=True) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = self._rows(conn)
            prior = next((row for row in rows if row["collection_id"] == collection_id), None)
            if prior is None or prior["version"] != expected_version or expected_version == MAX_VERSION:
                raise CollectionConflict("Collection definition changed or is unavailable; refresh before updating.")
            if any(row["name_key"] == key and row["collection_id"] != collection_id for row in rows):
                raise CollectionConflict("A collection with that name already exists.")
            version = expected_version + 1
            row = {"collection_id": collection_id, "name": label, "name_key": key,
                   "version": version, "doc_ids": metadata.doc_ids}
            changed = conn.execute(
                "UPDATE collections SET name=?,name_key=?,version=?,doc_ids=? "
                "WHERE collection_id=? AND version=?",
                (label, key, version, json.dumps(metadata.doc_ids), collection_id, expected_version),
            ).rowcount
            if changed != 1:
                raise CollectionConflict("Collection definition changed; refresh before updating.")
            self._check_revision(revision)
        return self._public(row, current_ids)

    def delete(self, collection_id: str, expected_version: int) -> dict:
        """Explicitly remove one definition, never its indexed documents."""
        _identity(collection_id, expected_version)
        _current_ids, revision = self._inventory()
        with self._connection(write=True) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = self._rows(conn)
            prior = next((row for row in rows if row["collection_id"] == collection_id), None)
            if prior is None or prior["version"] != expected_version:
                raise CollectionConflict("Collection definition changed or is unavailable; refresh before deleting.")
            count = conn.execute(
                "DELETE FROM collections WHERE collection_id=? AND version=?",
                (collection_id, expected_version),
            ).rowcount
            if count != 1:
                raise CollectionConflict("Collection definition changed; refresh before deleting.")
            self._check_revision(revision)
        return {"collection_id": collection_id, "version": expected_version, "deleted_definition": True}

    def select(self, collection_id: str, expected_version: int) -> MetadataFilter:
        """Resolve the precise currently saved scope, or refuse, never broaden."""
        _identity(collection_id, expected_version)
        current_ids, revision = self._inventory()
        with self._connection(write=False) as conn:
            row = next((item for item in self._rows(conn) if item["collection_id"] == collection_id), None)
        if row is None or row["version"] != expected_version:
            raise CollectionConflict("Collection definition changed or is unavailable; refresh before selecting.")
        self._require_members(row["doc_ids"], current_ids)
        self._check_revision(revision)
        return _filter(row["doc_ids"])
