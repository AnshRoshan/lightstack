"""Small shared helpers."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

_log_initialized = False


def get_logger(name: str = "lightstack") -> logging.Logger:
    global _log_initialized
    log = logging.getLogger(name)
    if not _log_initialized:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        _log_initialized = True
    return log


def sha1(text: str) -> str:
    # fingerprint only (dedup/ids), never security-sensitive
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()  # noqa: S324


def new_doc_id(source: str) -> str:
    return "d" + sha1(str(Path(source).resolve()))[:20]


def chunk_id(doc_id: str, ordinal: int, text: str) -> str:
    return "c" + sha1(f"{doc_id}|{ordinal}|{text[:512]}")[:24]


def norm_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def truncate(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    return text[:n] + " …"


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# tiktoken's normal get_encoding() may fetch a vocabulary on cache miss.
# Resolve only pre-provisioned local bytes and verify them before constructing
# the encoder. Never invoke the package's downloading registry.
_CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
_CL100K_CACHE_KEY = sha1(
    "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
)
_CL100K_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
_TOKENIZER = None
_TOKENIZER_READY = False
_TOKENIZER_LOCK = Lock()


def _load_local_tokenizer():
    explicit = os.environ.get("LIGHTSTACK_TOKENIZER_FILE")
    try:
        if explicit:
            path = Path(explicit)
        else:
            cache = os.environ.get("TIKTOKEN_CACHE_DIR")
            if cache is None:
                cache = os.environ.get("DATA_GYM_CACHE_DIR")
            if cache is None:
                cache = str(Path(tempfile.gettempdir()) / "data-gym-cache")
            if not cache:
                return None
            path = Path(cache) / _CL100K_CACHE_KEY
        # Avoid reading a FIFO/device or unbounded untrusted vocabulary.
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            data = stream.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != _CL100K_SHA256:
            return None
        import tiktoken

        ranks = {
            base64.b64decode(token, validate=True): int(rank)
            for token, rank in (line.split() for line in data.splitlines() if line)
        }
        return tiktoken.Encoding(
            name="cl100k_base_local",
            pat_str=_CL100K_PATTERN,
            mergeable_ranks=ranks,
            special_tokens={
                "<|endoftext|>": 100257, "<|fim_prefix|>": 100258,
                "<|fim_middle|>": 100259, "<|fim_suffix|>": 100260,
                "<|endofprompt|>": 100276,
            },
        )
    except (ImportError, OSError, ValueError):
        return None


def _local_tokenizer():
    global _TOKENIZER, _TOKENIZER_READY
    with _TOKENIZER_LOCK:
        if not _TOKENIZER_READY:
            _TOKENIZER = _load_local_tokenizer()
            _TOKENIZER_READY = True
        return _TOKENIZER


def tokenizer_profile() -> str:
    """Stable index profile; changing vocabulary mode requires re-chunking."""
    if _local_tokenizer() is not None:
        return "cl100k_base:" + _CL100K_SHA256
    return "utf8-byte-upper-bound-v1"


def token_count(text: str) -> int:
    encoder = _local_tokenizer()
    if encoder is not None:
        try:
            return len(encoder.encode(text, disallowed_special=()))
        except (TypeError, ValueError, UnicodeError):
            pass
    # Each byte can be a token. Conservative for common byte-based tokenizers;
    # unlike len(text)//4 this does not silently undercount non-ASCII text.
    return len(text.encode("utf-8", errors="replace"))


def read_text_safe(path: Path) -> str:
    from charset_normalizer import from_path

    try:
        result = from_path(path)
        best = result.best()
        if best is not None:
            return str(best)
    except Exception as e:
        get_logger("lightstack.utils").debug("charset detection failed for %s (%s)", path, e)
    return path.read_text(encoding="utf-8", errors="replace")


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
