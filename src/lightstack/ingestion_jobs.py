"""Durable local ingestion intent/progress ledger, not a scheduler or writer.

Only explicitly selected local file metadata and reported commit-boundary
outcomes are retained. No source is opened, parsed or executed here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from .errors import LightStackError
from .source_reconciliation import SourceByteReceipt

_FILENAME = "ingestion-jobs-v1.sqlite3"
_APP_ID = 0x4C534A31  # LSJ1
_VERSION = 1
_MAX_JOBS = 128
_MAX_FILES_PER_JOB = 64
_MAX_FILES_TOTAL = 1024
_MAX_FILE_BYTES = 50 * 1024 * 1024
_MAX_DB_BYTES = 16 * 1024 * 1024
_PAGE_SIZE = 4096
_MAX_PATH_BYTES = 4096
_MAX_COUNT = 1_000_000
_ID = re.compile(r"[0-9a-f]{32}")
_REQUEST = re.compile(r"[A-Za-z0-9_-]{1,64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_TERMINAL = {"succeeded", "failed", "interrupted", "cancelled"}
_PUBLICATION = {"ready_observed", "dirty_observed", "unverified"}
_COVERAGE = {"partial_reported", "no_partial_reported", "unknown"}
_ERROR_CODES = {"parse_error", "provider_error", "source_changed", "profile_changed", "publication_recovery_required", "unknown"}

_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE jobs(
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL UNIQUE,
    request_id TEXT NOT NULL UNIQUE,
    intent_digest TEXT NOT NULL,
    profile_digest TEXT NOT NULL,
    enrich INTEGER NOT NULL CHECK(enrich IN (0,1)),
    with_graph INTEGER NOT NULL CHECK(with_graph IN (0,1)),
    force INTEGER NOT NULL CHECK(force IN (0,1)),
    retry_of TEXT REFERENCES jobs(job_id),
    state TEXT NOT NULL CHECK(state IN ('queued','running','succeeded','failed','interrupted','cancelled')),
    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK(cancel_requested IN (0,1)),
    owner_epoch TEXT
);
CREATE TABLE files(
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    ordinal INTEGER NOT NULL,
    source_path TEXT NOT NULL,
    source_bytes INTEGER NOT NULL,
    source_digest TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('queued','running','succeeded','failed','interrupted','cancelled')),
    attempted INTEGER NOT NULL DEFAULT 0 CHECK(attempted IN (0,1)),
    coverage TEXT NOT NULL DEFAULT 'unknown',
    residual_locations INTEGER,
    chunks INTEGER,
    publication TEXT NOT NULL DEFAULT 'unverified',
    error_code TEXT,
    PRIMARY KEY(job_id, ordinal),
    UNIQUE(job_id, source_path)
);
CREATE UNIQUE INDEX one_running_file ON files(state) WHERE state='running';
CREATE TABLE publication_reviews(
    job_id TEXT NOT NULL PRIMARY KEY REFERENCES jobs(job_id),
    acknowledged INTEGER NOT NULL CHECK(acknowledged=1)
);
PRAGMA application_id = 1280526897;
PRAGMA user_version = 1;
COMMIT;
"""


class JobError(LightStackError):
    """An explicit ledger operation was invalid, unsafe or unavailable."""


class JobStale(JobError):
    """Current validated source/profile no longer matches the selected intent."""


class JobReviewRequired(JobError):
    """An uncertain previous attempt requires explicit publication review."""


def _digest(value: Any) -> bool:
    return isinstance(value, str) and bool(_DIGEST.fullmatch(value))


def _job_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def _request_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_REQUEST.fullmatch(value))


def _canonical_source(path: Any) -> bool:
    if not isinstance(path, str) or not path or path.startswith(("//", "\\\\")) or "://" in path:
        return False
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        return False
    try:
        return (
            len(path.encode("utf-8")) <= _MAX_PATH_BYTES
            and Path(path).is_absolute() and bool(Path(path).name) and ".." not in Path(path).parts
            and os.path.abspath(os.path.normpath(path)) == path
        )
    except (UnicodeError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class SelectedSource:
    """Caller-supplied, already verified exact local source byte observation."""

    path: str
    receipt: SourceByteReceipt

    def __post_init__(self):
        if (
            not _canonical_source(self.path) or not isinstance(self.receipt, SourceByteReceipt)
            or type(self.receipt.size) is not int or not 0 <= self.receipt.size <= _MAX_FILE_BYTES
            or not _digest(self.receipt.sha256)
        ):
            raise JobError("invalid selected local source metadata")


@dataclass(frozen=True, slots=True)
class IngestionOptions:
    enrich: bool = False
    with_graph: bool = False
    force: bool = False

    def __post_init__(self):
        if any(type(value) is not bool for value in (self.enrich, self.with_graph, self.force)):
            raise JobError("invalid explicit ingestion options")


@dataclass(frozen=True, slots=True)
class FileCommitResult:
    """Executor's typed report, not independent validation of index publication."""

    succeeded: bool
    publication: str = "unverified"
    coverage: str = "unknown"
    residual_locations: int | None = None
    chunks: int | None = None
    error_code: str | None = None

    def __post_init__(self):
        if (
            type(self.succeeded) is not bool
            or not isinstance(self.publication, str) or self.publication not in _PUBLICATION
            or not isinstance(self.coverage, str) or self.coverage not in _COVERAGE
            or any(value is not None and (type(value) is not int or not 0 <= value <= _MAX_COUNT)
                   for value in (self.residual_locations, self.chunks))
            or (self.coverage != "partial_reported" and self.residual_locations not in (None, 0))
            or (self.coverage == "partial_reported" and self.residual_locations == 0)
            or (self.succeeded and (self.error_code is not None or self.publication != "ready_observed"))
            or (not self.succeeded and (not isinstance(self.error_code, str) or self.error_code not in _ERROR_CODES))
        ):
            raise JobError("invalid file commit-boundary result")


def _operation_digest(
    sources: Sequence[SelectedSource], profile: str, options: IngestionOptions, retry_of: str | None,
) -> str:
    payload = [
        [[source.path, source.receipt.size, source.receipt.sha256] for source in sources],
        profile, [options.enrich, options.with_graph, options.force], retry_of,
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


class IngestionJobLedger:
    """A bounded local SQLite ledger owned by one explicit executor process.

    Opening and inspecting a ledger never runs jobs. A previously running job
    is not proof of a commit or a crash. The operator must confirm the previous
    owner stopped before explicitly marking it interrupted.
    """

    def __init__(
        self, directory: Path, *, create: bool = True, read_only: bool = False,
        _snapshot_bytes: bytes | None = None,
    ):
        self.directory = Path(directory)
        self.path = self.directory / _FILENAME
        self._lock = Lock()
        self._owner = uuid4().hex
        self._closed = False
        self._read_only = read_only is True
        self._conn: sqlite3.Connection | None = None
        created = False
        try:
            if _snapshot_bytes is not None:
                # The authenticated display-only path never opens a filesystem
                # SQLite connection. Its bounded stable rollback snapshot was
                # independently observed first; never admit it for mutations.
                if (
                    create is not False or not self._read_only or not isinstance(_snapshot_bytes, bytes)
                    or not 100 <= len(_snapshot_bytes) <= _MAX_DB_BYTES
                    or _snapshot_bytes[:16] != b"SQLite format 3\x00"
                    or _snapshot_bytes[18:20] != b"\x01\x01"
                ):
                    raise JobError("invalid read-only ingestion ledger observation")
                from .local_sqlite_snapshot import deserialize_rollback_observation

                self._conn = deserialize_rollback_observation(
                    _snapshot_bytes, max_bytes=_MAX_DB_BYTES, check_same_thread=False,
                )
            else:
                if self.directory.is_symlink() or not self.directory.is_dir() or self.path.is_symlink():
                    raise JobError("ingestion job ledger requires an existing local directory")
                if not self.path.exists():
                    if create is not True or self._read_only:
                        raise JobError("ingestion job ledger does not exist")
                    fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    os.close(fd)
                    created = True
                info = self.path.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_DB_BYTES or info.st_nlink != 1:
                    raise JobError("ingestion job ledger file is invalid or oversized")
                if os.name == "posix" and stat.S_IMODE(info.st_mode) & 0o077:
                    raise JobError("ingestion job ledger requires private file permissions")
                mode = "ro" if self._read_only else "rw"
                self._conn = sqlite3.connect(
                    self.path.absolute().as_uri() + f"?mode={mode}", uri=True, timeout=5, check_same_thread=False,
                )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA trusted_schema=OFF")
            if created:
                self._conn.execute(f"PRAGMA page_size={_PAGE_SIZE}")
                self._conn.executescript(_SCHEMA)
            if (
                self._conn.execute("PRAGMA application_id").fetchone()[0] != _APP_ID
                or self._conn.execute("PRAGMA user_version").fetchone()[0] != _VERSION
                or self._conn.execute("PRAGMA page_size").fetchone()[0] != _PAGE_SIZE
            ):
                raise JobError("ingestion job ledger schema is unrecognized")
            self._validate_schema()
            if self._read_only:
                self._conn.execute("PRAGMA query_only=ON")
            else:
                if self._conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() != "delete":
                    raise JobError("ingestion job ledger could not establish bounded local journaling")
                self._conn.execute("PRAGMA synchronous=FULL")
                self._conn.execute("PRAGMA foreign_keys=ON")
                if self._conn.execute(f"PRAGMA max_page_count={_MAX_DB_BYTES // _PAGE_SIZE}").fetchone()[0] > _MAX_DB_BYTES // _PAGE_SIZE:
                    raise JobError("ingestion job ledger page limit exceeded")
        except Exception as exc:
            if self._conn is not None:
                self._conn.close()
            self._closed = True
            if created:
                try:
                    self.path.unlink(missing_ok=True)
                except OSError:
                    pass
            if isinstance(exc, JobError):
                raise
            raise JobError("ingestion job ledger could not be opened") from None

    def _validate_schema(self) -> None:
        objects = {
            (row["type"], row["name"])
            for row in self._db.execute("SELECT type,name FROM sqlite_master")
            if not row["name"].startswith("sqlite_autoindex_")
        }
        if objects != {("table", "jobs"), ("table", "files"), ("table", "sqlite_sequence"), ("table", "publication_reviews"), ("index", "one_running_file")}:
            raise JobError("ingestion job ledger schema is unrecognized")
        expected = {
            "jobs": ("seq", "job_id", "request_id", "intent_digest", "profile_digest", "enrich", "with_graph", "force", "retry_of", "state", "cancel_requested", "owner_epoch"),
            "files": ("job_id", "ordinal", "source_path", "source_bytes", "source_digest", "state", "attempted", "coverage", "residual_locations", "chunks", "publication", "error_code"),
            "publication_reviews": ("job_id", "acknowledged"),
        }
        for name, fields in expected.items():
            observed = tuple(row["name"] for row in self._db.execute(f"PRAGMA table_info({name})"))
            if fields != observed:
                raise JobError("ingestion job ledger schema is unrecognized")

    @property
    def _db(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise JobError("ingestion job ledger is closed")
        return self._conn

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._db.close()
                self._closed = True

    def __enter__(self) -> IngestionJobLedger:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    @contextmanager
    def _write(self) -> Iterator[None]:
        if self._read_only:
            raise JobError("ingestion job ledger was opened read-only")
        with self._lock:
            try:
                self._db.execute("BEGIN IMMEDIATE")
                yield
                self._db.commit()
            except JobError:
                self._db.rollback()
                raise
            except Exception:
                self._db.rollback()
                raise JobError("ingestion job ledger transaction failed") from None
            except BaseException:
                self._db.rollback()
                raise

    def _lookup(self, job_id: str) -> sqlite3.Row:
        if not _job_id(job_id):
            raise JobError("invalid ingestion job identity")
        row = self._db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise JobError("ingestion job not found")
        return row

    def _file_rows(self, job_id: str) -> list[sqlite3.Row]:
        rows = self._db.execute(
            "SELECT * FROM files WHERE job_id=? ORDER BY ordinal LIMIT ?",
            (job_id, _MAX_FILES_PER_JOB + 1),
        ).fetchall()
        if not 1 <= len(rows) <= _MAX_FILES_PER_JOB:
            raise JobError("invalid bounded ingestion job file set")
        return rows

    def _validated_files(self, row: sqlite3.Row) -> list[sqlite3.Row]:
        files = self._file_rows(row["job_id"])
        if (
            not _job_id(row["job_id"]) or not _request_id(row["request_id"])
            or not _digest(row["profile_digest"]) or not _digest(row["intent_digest"])
            or (row["retry_of"] is not None and not _job_id(row["retry_of"]))
            or any(type(row[key]) is not int or row[key] not in (0, 1)
                   for key in ("enrich", "with_graph", "force", "cancel_requested"))
            or [file["ordinal"] for file in files] != list(range(len(files)))
        ):
            raise JobError("invalid ingestion job intent")
        selected = [self._selected(file) for file in files]
        options = IngestionOptions(bool(row["enrich"]), bool(row["with_graph"]), bool(row["force"]))
        if (
            len({item.path for item in selected}) != len(selected)
            or _operation_digest(selected, row["profile_digest"], options, row["retry_of"]) != row["intent_digest"]
        ):
            raise JobError("ingestion job intent integrity mismatch")
        states = Counter(file["state"] for file in files)
        terminal_state = ("cancelled" if states["cancelled"] else "interrupted" if states["interrupted"] else "failed" if states["failed"] else "succeeded")
        if (
            row["state"] not in {"queued", "running", *_TERMINAL}
            or (row["state"] == "queued" and (not states["queued"] or states["running"] or states["cancelled"] or states["interrupted"] or row["owner_epoch"] is not None or row["cancel_requested"]))
            or (row["state"] == "running" and (not _job_id(row["owner_epoch"]) or states["running"] != 1))
            or (row["state"] in _TERMINAL and (states["running"] or states["queued"] or row["owner_epoch"] is not None or row["state"] != terminal_state))
            or any(file["state"] not in {"queued", "running", *_TERMINAL} for file in files)
            or states["running"] > 1
        ):
            raise JobError("invalid ingestion job state")
        for file in files:
            state = file["state"]
            if (
                type(file["attempted"]) is not int or file["attempted"] not in (0, 1)
                or (state in {"queued", "cancelled"} and file["attempted"])
                or (state in {"running", "succeeded", "failed"} and not file["attempted"])
            ):
                raise JobError("invalid ingestion file state")
            if state in {"succeeded", "failed"}:
                FileCommitResult(
                    state == "succeeded", file["publication"], file["coverage"],
                    file["residual_locations"], file["chunks"], file["error_code"],
                )
            elif (
                file["publication"] != "unverified" or file["coverage"] != "unknown"
                or any(file[key] is not None for key in ("residual_locations", "chunks", "error_code"))
            ):
                raise JobError("invalid unfinished ingestion file receipt")
        return files

    def _snapshot(self, row: sqlite3.Row) -> dict[str, Any]:
        files = self._validated_files(row)
        states = Counter(file["state"] for file in files)
        return {
            "job_id": row["job_id"], "request_id": row["request_id"], "profile_digest": row["profile_digest"],
            "options": {"enrich": bool(row["enrich"]), "with_graph": bool(row["with_graph"]), "force": bool(row["force"])},
            "retry_of": row["retry_of"], "state": row["state"], "cancel_requested": bool(row["cancel_requested"]),
            "publication_review_required_at_settlement": self._requires_review(files),
            "progress": {
                "total": len(files), "terminal": sum(states[state] for state in _TERMINAL),
                **{state: states[state] for state in ("queued", "running", "succeeded", "failed", "interrupted", "cancelled")},
            },
            "files": [
                {
                    "ordinal": file["ordinal"], "source_path": file["source_path"],
                    "source_bytes": file["source_bytes"], "source_digest": file["source_digest"],
                    "state": file["state"], "attempted": bool(file["attempted"]),
                    "coverage": file["coverage"], "residual_locations": file["residual_locations"],
                    "chunks": file["chunks"], "publication": file["publication"],
                    "error_code": file["error_code"],
                }
                for file in files
            ],
            "scope": "reported local job intent and commit-boundary outcomes; not current index publication proof",
        }

    def inspect(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return self._snapshot(self._lookup(job_id))

    def list_jobs(self, *, limit: int = 64) -> list[dict[str, Any]]:
        if type(limit) is not int or not 1 <= limit <= _MAX_JOBS:
            raise JobError("invalid ingestion job list limit")
        with self._lock:
            rows = self._db.execute("SELECT * FROM jobs ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
            return [self._snapshot(row) for row in rows]

    def _redacted_status(self) -> dict[str, Any]:
        """One validated read of a private immutable in-memory observation."""
        from .ingestion_job_status import JobStatusUnavailable, project_recorded_jobs

        if not self._read_only:
            raise JobStatusUnavailable()
        with self._lock:
            try:
                self._db.execute("BEGIN")
                if self._db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise JobStatusUnavailable()
                rows = self._db.execute("SELECT * FROM jobs ORDER BY seq DESC LIMIT ?", (_MAX_JOBS + 1,)).fetchall()
                if len(rows) > _MAX_JOBS:
                    raise JobStatusUnavailable()
                jobs = []
                review_required = set()
                file_total = 0
                for row in rows:
                    files = self._validated_files(row)
                    states = Counter(file["state"] for file in files)
                    file_total += len(files)
                    if file_total > _MAX_FILES_TOTAL:
                        raise JobStatusUnavailable()
                    if self._requires_review(files):
                        review_required.add(row["job_id"])
                    jobs.append({
                        "job_id": row["job_id"], "state": row["state"],
                        "progress": {
                            "total": len(files), "terminal": sum(states[state] for state in _TERMINAL),
                            **{state: states[state] for state in ("queued", "running", "succeeded", "failed", "interrupted", "cancelled")},
                        },
                    })
                if self._db.execute("SELECT COUNT(*) FROM files").fetchone()[0] != file_total:
                    raise JobStatusUnavailable()
                reviews = self._db.execute("SELECT job_id,acknowledged FROM publication_reviews LIMIT ?", (_MAX_JOBS + 1,)).fetchall()
                acknowledged = {row["job_id"] for row in reviews}
                if (
                    len(reviews) != len(acknowledged) or len(reviews) > _MAX_JOBS
                    or not acknowledged <= review_required
                    or any(type(row["acknowledged"]) is not int or row["acknowledged"] != 1 for row in reviews)
                ):
                    raise JobStatusUnavailable()
                return project_recorded_jobs(jobs, sorted(review_required - acknowledged))
            except Exception:
                raise JobStatusUnavailable() from None
            finally:
                self._db.rollback()

    def _enqueue(
        self, request_id: str, sources: Sequence[SelectedSource], profile: str, options: IngestionOptions,
        retry_of: str | None,
    ) -> dict[str, Any]:
        if (
            not _request_id(request_id) or not _digest(profile) or not isinstance(options, IngestionOptions)
            or not isinstance(sources, (list, tuple)) or not 1 <= len(sources) <= _MAX_FILES_PER_JOB
            or any(not isinstance(source, SelectedSource) for source in sources)
            or len({source.path for source in sources}) != len(sources)
        ):
            raise JobError("invalid or duplicate explicit ingestion job intent")
        intent = _operation_digest(sources, profile, options, retry_of)
        prior = self._db.execute("SELECT * FROM jobs WHERE request_id=?", (request_id,)).fetchone()
        if prior is not None:
            if prior["intent_digest"] != intent:
                raise JobError("request identity already belongs to a different ingestion job")
            return self._snapshot(prior)
        jobs = self._db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        files = self._db.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        if jobs >= _MAX_JOBS or files + len(sources) > _MAX_FILES_TOTAL:
            raise JobError("ingestion job ledger retention capacity reached")
        job_id = uuid4().hex
        self._db.execute(
            "INSERT INTO jobs(job_id,request_id,intent_digest,profile_digest,enrich,with_graph,force,retry_of,state) VALUES(?,?,?,?,?,?,?,?,'queued')",
            (job_id, request_id, intent, profile, int(options.enrich), int(options.with_graph), int(options.force), retry_of),
        )
        self._db.executemany(
            "INSERT INTO files(job_id,ordinal,source_path,source_bytes,source_digest,state) VALUES(?,?,?,?,?,'queued')",
            [(job_id, ordinal, source.path, source.receipt.size, source.receipt.sha256) for ordinal, source in enumerate(sources)],
        )
        return self._snapshot(self._lookup(job_id))

    def enqueue(
        self, request_id: str, sources: Sequence[SelectedSource], *, profile_digest: str,
        options: IngestionOptions = IngestionOptions(),
    ) -> dict[str, Any]:
        with self._write():
            return self._enqueue(request_id, sources, profile_digest, options, None)

    @staticmethod
    def _requires_review(files: list[sqlite3.Row]) -> bool:
        return any(
            file["attempted"] and file["state"] in {"failed", "interrupted"}
            and file["publication"] != "ready_observed"
            for file in files
        )

    def _pending_reviews(self) -> list[str]:
        rows = self._db.execute(
            """SELECT DISTINCT f.job_id FROM files AS f
               LEFT JOIN publication_reviews AS r ON r.job_id=f.job_id
               WHERE f.attempted=1 AND f.state IN ('failed','interrupted')
                 AND f.publication<>'ready_observed' AND r.job_id IS NULL
               ORDER BY f.job_id LIMIT ?""",
            (_MAX_JOBS,),
        ).fetchall()
        return [row["job_id"] for row in rows]

    def inspect_publication_reviews(self) -> list[str]:
        """Read unresolved operator-review obligations, not current index state."""
        with self._lock:
            return self._pending_reviews()

    def _require_review_clear(self) -> None:
        if self._pending_reviews():
            raise JobReviewRequired("an uncertain ingestion attempt requires publication review before another file")

    def _acknowledge_review(self, job: sqlite3.Row) -> None:
        if job["state"] not in _TERMINAL or not self._requires_review(self._validated_files(job)):
            raise JobError("job has no uncertain completed attempt requiring review")
        self._db.execute(
            "INSERT OR IGNORE INTO publication_reviews(job_id,acknowledged) VALUES(?,1)", (job["job_id"],),
        )

    def acknowledge_publication_review(self, job_id: str, *, publication_reviewed: bool = False) -> dict[str, Any]:
        """Record an explicit operator acknowledgement, not a readiness proof."""
        if publication_reviewed is not True:
            raise JobReviewRequired("confirm actual corpus publication was reviewed")
        with self._write():
            self._acknowledge_review(self._lookup(job_id))
            return {"job_id": job_id, "review_acknowledged": True, "scope": "operator acknowledgement only; writer guard still required"}

    @staticmethod
    def _selected(file: sqlite3.Row) -> SelectedSource:
        return SelectedSource(file["source_path"], SourceByteReceipt(file["source_bytes"], file["source_digest"]))

    def _require_current_owner(self, job: sqlite3.Row) -> None:
        if job["state"] == "running" and job["owner_epoch"] != self._owner:
            raise JobError("previous ingestion job owner is unconfirmed; explicit interruption required")

    def next_queued(self, job_id: str) -> SelectedSource | None:
        """Read the next intent for an explicit caller; never starts it."""
        with self._lock:
            job = self._lookup(job_id)
            self._require_current_owner(job)
            self._validated_files(job)
            if job["state"] not in {"queued", "running"} or job["cancel_requested"]:
                return None
            self._require_review_clear()
            if self._db.execute("SELECT 1 FROM files WHERE state='running' LIMIT 1").fetchone():
                return None
            row = self._db.execute(
                "SELECT * FROM files WHERE job_id=? AND state='queued' ORDER BY ordinal LIMIT 1", (job_id,),
            ).fetchone()
            return self._selected(row) if row is not None else None

    def start_file(
        self, job_id: str, ordinal: int, *, observed: SelectedSource, current_profile_digest: str,
    ) -> dict[str, Any]:
        """Claim only the exact next file after a caller validates its snapshot.

        The caller must hold the real index writer gate and execute the SAME
        validated source snapshot; this ledger never grants index authority.
        """
        if type(ordinal) is not int or not isinstance(observed, SelectedSource):
            raise JobError("invalid explicit file claim")
        with self._write():
            job = self._lookup(job_id)
            self._require_current_owner(job)
            self._validated_files(job)
            if job["state"] not in {"queued", "running"} or job["cancel_requested"]:
                raise JobError("ingestion job cannot start another file")
            self._require_review_clear()
            if self._db.execute("SELECT 1 FROM files WHERE state='running' LIMIT 1").fetchone():
                raise JobError("another ingestion file is already running")
            row = self._db.execute(
                "SELECT * FROM files WHERE job_id=? AND state='queued' ORDER BY ordinal LIMIT 1", (job_id,),
            ).fetchone()
            if row is None or row["ordinal"] != ordinal:
                raise JobError("only the exact next queued file can be started")
            if current_profile_digest != job["profile_digest"] or observed != self._selected(row):
                raise JobStale("selected source snapshot or ingestion profile changed")
            self._db.execute(
                "UPDATE jobs SET state='running',owner_epoch=? WHERE job_id=?", (self._owner, job_id),
            )
            self._db.execute(
                "UPDATE files SET state='running',attempted=1 WHERE job_id=? AND ordinal=?", (job_id, ordinal),
            )
            return self._snapshot(self._lookup(job_id))

    def _settle(self, job_id: str) -> None:
        states = Counter(file["state"] for file in self._file_rows(job_id))
        if states["running"]:
            return
        if states["queued"]:
            # Between committed file boundaries, no executor owns the next
            # file. Another explicit CLI invocation may claim it safely.
            self._db.execute("UPDATE jobs SET state='queued',owner_epoch=NULL WHERE job_id=?", (job_id,))
            return
        state = (
            "cancelled" if states["cancelled"] else "interrupted" if states["interrupted"]
            else "failed" if states["failed"] else "succeeded"
        )
        self._db.execute("UPDATE jobs SET state=?,owner_epoch=NULL WHERE job_id=?", (state, job_id))

    def finish_file(self, job_id: str, ordinal: int, result: FileCommitResult) -> dict[str, Any]:
        """Report one actual completed commit boundary; no artificial rollback."""
        if type(ordinal) is not int or not isinstance(result, FileCommitResult):
            raise JobError("invalid file settlement")
        with self._write():
            job = self._lookup(job_id)
            self._require_current_owner(job)
            if job["state"] != "running":
                raise JobError("ingestion job has no active file")
            active = self._db.execute(
                "SELECT ordinal FROM files WHERE job_id=? AND state='running'", (job_id,),
            ).fetchone()
            if active is None or active["ordinal"] != ordinal:
                raise JobError("file settlement does not match the active claim")
            self._db.execute(
                "UPDATE files SET state=?,coverage=?,residual_locations=?,chunks=?,publication=?,error_code=? WHERE job_id=? AND ordinal=?",
                (
                    "succeeded" if result.succeeded else "failed", result.coverage,
                    result.residual_locations, result.chunks, result.publication, result.error_code,
                    job_id, ordinal,
                ),
            )
            if not result.succeeded and result.publication != "ready_observed":
                self._db.execute("UPDATE files SET state='interrupted' WHERE job_id=? AND state='queued'", (job_id,))
            elif job["cancel_requested"]:
                self._db.execute("UPDATE files SET state='cancelled' WHERE job_id=? AND state='queued'", (job_id,))
            self._settle(job_id)
            return self._snapshot(self._lookup(job_id))

    def request_cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel only unstarted files, never a file inside its commit boundary."""
        with self._write():
            job = self._lookup(job_id)
            self._validated_files(job)
            if job["state"] in _TERMINAL:
                return self._snapshot(job)
            # A separate explicit local control invocation may request a stop
            # while the active owner executes. It cannot settle that file.
            self._db.execute("UPDATE jobs SET cancel_requested=1 WHERE job_id=?", (job_id,))
            active = self._db.execute(
                "SELECT 1 FROM files WHERE job_id=? AND state='running'", (job_id,),
            ).fetchone()
            if active is None:
                self._db.execute("UPDATE files SET state='cancelled' WHERE job_id=? AND state='queued'", (job_id,))
                self._settle(job_id)
            return self._snapshot(self._lookup(job_id))

    def inspect_restart(self) -> list[dict[str, Any]]:
        """Inspect unconfirmed previous ownership, without changing any job."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM jobs WHERE state='running' AND (owner_epoch IS NULL OR owner_epoch<>?) ORDER BY seq LIMIT ?",
                (self._owner, _MAX_JOBS),
            ).fetchall()
            return [{"ownership": "previous_owner_unconfirmed", **self._snapshot(row)} for row in rows]

    def interrupt_stale(self, job_id: str, *, previous_owner_stopped: bool = False) -> dict[str, Any]:
        """Explicit operator action; interrupted does not prove no commit occurred."""
        if previous_owner_stopped is not True:
            raise JobError("confirm the previous ingestion owner has stopped")
        with self._write():
            job = self._lookup(job_id)
            if job["state"] != "running" or job["owner_epoch"] in (None, self._owner):
                raise JobError("only unconfirmed previous-owner jobs may be interrupted")
            self._db.execute(
                "UPDATE files SET state='interrupted',publication='unverified' WHERE job_id=? AND state IN ('queued','running')",
                (job_id,),
            )
            self._db.execute("UPDATE jobs SET state='interrupted',owner_epoch=NULL WHERE job_id=?", (job_id,))
            return self._snapshot(self._lookup(job_id))

    def retry(
        self, job_id: str, request_id: str, *, observed_sources: Sequence[SelectedSource], profile_digest: str,
        publication_reviewed: bool = False,
    ) -> dict[str, Any]:
        """Create a new linked job only after explicit current snapshot validation.

        The old progress and receipt remain immutable. No retry is automatic.
        """
        with self._write():
            job = self._lookup(job_id)
            if job["state"] not in {"failed", "interrupted", "cancelled"}:
                raise JobError("only a terminal incomplete job can be retried")
            expected = [
                self._selected(file) for file in self._validated_files(job)
                if file["state"] in {"failed", "interrupted", "cancelled"}
            ]
            if (
                not isinstance(observed_sources, (list, tuple)) or not expected
                or list(observed_sources) != expected or profile_digest != job["profile_digest"]
            ):
                raise JobStale("retry source snapshots or ingestion profile changed")
            if job_id in self._pending_reviews():
                if publication_reviewed is not True:
                    raise JobReviewRequired("confirm publication review before retrying an uncertain attempt")
                self._acknowledge_review(job)
            options = IngestionOptions(bool(job["enrich"]), bool(job["with_graph"]), bool(job["force"]))
            return self._enqueue(request_id, expected, profile_digest, options, job_id)


def read_redacted_ingestion_jobs(directory: Path) -> dict[str, Any]:
    """Read only the recorded local ledger, including unresolved review state.

    No ledger or SQLite sidecar is created; failures are intentionally generic.
    This does not admit queries on a dirty corpus or verify an executor's liveness.
    """
    from .ingestion_job_status import JobStatusUnavailable, read_quiescent_ledger_bytes

    directory = Path(directory)
    try:
        observed = read_quiescent_ledger_bytes(directory / _FILENAME)
        with IngestionJobLedger(directory, create=False, read_only=True, _snapshot_bytes=observed) as ledger:
            return ledger._redacted_status()
    except Exception:
        raise JobStatusUnavailable() from None
