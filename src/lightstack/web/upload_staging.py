"""Bounded local staging. No uploads are parsed or indexed merely by receiving them."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import unicodedata
from collections.abc import AsyncIterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from secrets import token_hex
from threading import Lock

from ..ingestion.parsers import CODE_EXTS, TEXT_EXTS

UPLOAD_EXTENSIONS = frozenset(CODE_EXTS | TEXT_EXTS | {".pdf", ".docx", ".pptx", ".csv", ".xlsx"})
_TOKEN = re.compile(r"[0-9a-f]{32}")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class UploadError(Exception):
    """Public-safe staging failure."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def validated_filename(filename: str) -> str:
    if (
        not isinstance(filename, str) or not 1 <= len(filename) <= 128
        or filename != filename.strip() or filename.startswith(".") or filename.endswith(".")
        or any(char in '/\\:<>|"*?' or unicodedata.category(char).startswith("C") for char in filename)
        or filename.split(".", 1)[0].rstrip(" .").upper() in _WINDOWS_RESERVED
    ):
        raise UploadError(400, "Invalid file name; select a normal file name without a path.")
    try:
        if len(filename.encode("utf-8")) > 240:
            raise UploadError(400, "File name is too long.")
    except UnicodeError as exc:
        raise UploadError(400, "Invalid file name.") from exc
    if Path(filename).suffix.lower() not in UPLOAD_EXTENSIONS:
        raise UploadError(415, "Unsupported upload format.")
    return filename


@dataclass(frozen=True, slots=True)
class StagedUpload:
    token: str
    filename: str
    path: Path
    size: int
    digest: str

    @property
    def source(self) -> str:
        # Same bytes and file name have one index identity, independent of
        # storage path, process restart, or staging token.
        identity = hashlib.sha256((self.digest + "\0" + self.filename).encode()).hexdigest()
        return f"upload:{identity}/{self.filename}"

    def public(self) -> dict:
        return {"upload_id": self.token, "filename": self.filename, "bytes": self.size}


@dataclass(slots=True)
class _Slot:
    path: Path
    size: int = 0
    upload: StagedUpload | None = None
    busy: bool = True


class UploadStaging:
    """Single-server, process-owned staging with explicit lifetime and quotas.

    Creation is exclusive: a pre-existing staging directory may belong to
    another process or an interrupted run. Fail closed rather than guessing
    ownership or automatically deleting local files.
    """

    def __init__(self, root: Path, *, max_file_bytes: int, max_total_bytes: int, max_files: int):
        if not 0 < max_file_bytes <= max_total_bytes or max_files < 1:
            raise ValueError("invalid upload staging quotas")
        self.root = Path(root).parent.resolve() / Path(root).name
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_files = max_files
        self._lock = Lock()
        self._slots: dict[str, _Slot] = {}
        self._bytes = 0
        self._closed = False
        try:
            self.root.mkdir(mode=0o700, exist_ok=False)
            info = self.root.stat(follow_symlinks=False)
            self._identity = (info.st_dev, info.st_ino)
        except OSError as exc:
            raise UploadError(503, "Upload staging unavailable; stop the server and check its dedicated local staging directory.") from exc

    def _ensure_root(self) -> None:
        if self._closed:
            raise UploadError(503, "Upload staging unavailable.")
        try:
            info = self.root.stat(follow_symlinks=False)
            if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self._identity:
                raise OSError("staging root changed")
        except OSError as exc:
            raise UploadError(503, "Upload staging unavailable.") from exc

    def _remove(self, token: str) -> None:
        slot = self._slots[token]
        self._ensure_root()
        if slot.path.parent.is_symlink() or not slot.path.parent.is_dir():
            raise UploadError(503, "Upload staging directory changed.")
        try:
            slot.path.unlink(missing_ok=True)
            slot.path.parent.rmdir()
        except OSError as exc:
            raise UploadError(503, "Upload staging cleanup failed.") from exc
        self._slots.pop(token)
        self._bytes -= slot.size

    async def stage(
        self, filename: str, chunks: AsyncIterable[bytes], declared_size: int | None = None,
    ) -> StagedUpload:
        filename = validated_filename(filename)
        if declared_size is not None and type(declared_size) is not int:
            raise UploadError(400, "Invalid upload size.")
        if declared_size is not None and not 0 < declared_size <= self.max_file_bytes:
            raise UploadError(413 if declared_size > self.max_file_bytes else 400, "Invalid upload size.")
        with self._lock:
            self._ensure_root()
            if len(self._slots) >= self.max_files:
                raise UploadError(413, "Too many staged files; index or discard existing uploads first.")
            if declared_size is not None and declared_size > self.max_total_bytes - self._bytes:
                raise UploadError(413, "Upload staging byte quota exceeded.")
            token = token_hex(16)
            directory = self.root / token
            try:
                directory.mkdir(mode=0o700, exist_ok=False)
            except OSError as exc:
                raise UploadError(503, "Cannot allocate upload staging.") from exc
            slot = _Slot(directory / filename)
            self._slots[token] = slot
        digest = hashlib.sha256()
        complete = False
        try:
            with os.fdopen(os.open(slot.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    with self._lock:
                        self._ensure_root()
                        size = len(chunk)
                        if slot.size + size > self.max_file_bytes or self._bytes + size > self.max_total_bytes:
                            raise UploadError(413, "Upload byte quota exceeded.")
                        if declared_size is not None and slot.size + size > declared_size:
                            raise UploadError(400, "Upload size does not match the request.")
                        slot.size += size
                        self._bytes += size
                    stream.write(chunk)
                    digest.update(chunk)
            if slot.size == 0 or (declared_size is not None and slot.size != declared_size):
                raise UploadError(400, "Empty or incomplete upload.")
            with self._lock:
                self._ensure_root()
                upload = StagedUpload(token, filename, slot.path, slot.size, digest.hexdigest())
                slot.upload = upload
                slot.busy = False
                complete = True
            return upload
        except OSError as exc:
            raise UploadError(503, "Cannot write upload staging.") from exc
        finally:
            if not complete:
                with self._lock:
                    self._remove(token)

    def list(self) -> list[dict]:
        with self._lock:
            self._ensure_root()
            return [slot.upload.public() for slot in self._slots.values() if slot.upload is not None and not slot.busy]

    def discard(self, token: str) -> None:
        with self._lock:
            self._ensure_root()
            slot = self._slots.get(token) if isinstance(token, str) and _TOKEN.fullmatch(token) else None
            if slot is None:
                raise UploadError(404, "Staged upload not found.")
            if slot.busy:
                raise UploadError(409, "Staged upload is busy.")
            self._remove(token)

    @contextmanager
    def claim(self, tokens: list[str]) -> Iterator[list[StagedUpload]]:
        """Lease an exact batch while indexing; release even on parser failure."""
        if (
            not tokens or len(tokens) > self.max_files
            or any(not isinstance(token, str) or not _TOKEN.fullmatch(token) for token in tokens)
            or len(set(tokens)) != len(tokens)
        ):
            raise UploadError(400, "Select a nonempty batch of distinct staged uploads.")
        with self._lock:
            self._ensure_root()
            uploads = []
            for token in tokens:
                slot = self._slots.get(token) if _TOKEN.fullmatch(token) else None
                if slot is None or slot.upload is None:
                    raise UploadError(404, "Staged upload not found.")
                if slot.busy:
                    raise UploadError(409, "Staged upload is busy.")
                upload = slot.upload
                try:
                    info = upload.path.stat(follow_symlinks=False)
                    if upload.path.parent.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_size != upload.size:
                        raise OSError("staged file changed")
                    with upload.path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != upload.digest:
                            raise OSError("staged file changed")
                except OSError as exc:
                    raise UploadError(409, "Staged upload changed; discard and upload again.") from exc
                uploads.append(upload)
            for token in tokens:
                self._slots[token].busy = True
        try:
            yield uploads
        finally:
            with self._lock:
                for token in tokens:
                    if token in self._slots:
                        self._slots[token].busy = False

    def consume(self, uploads: list[StagedUpload]) -> None:
        """Remove a completed batch only while its exact lease is active."""
        with self._lock:
            for upload in uploads:
                slot = self._slots.get(upload.token)
                if slot is None or not slot.busy or slot.upload is not upload:
                    raise UploadError(409, "Staged upload lease changed.")
            for upload in uploads:
                self._remove(upload.token)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._ensure_root()
            if any(slot.busy for slot in self._slots.values()):
                raise UploadError(409, "Uploads are still active.")
            for token in list(self._slots):
                self._remove(token)
            try:
                self.root.rmdir()
            except OSError as exc:
                raise UploadError(503, "Upload staging cleanup failed.") from exc
            self._closed = True
