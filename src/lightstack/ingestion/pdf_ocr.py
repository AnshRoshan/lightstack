"""Opt-in local OCR for genuinely textless physical PDF pages.

No automatic installation, remote fallback or inferred word coordinates.
The caller owns the page handles and only submits pages lacking native text.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Literal

_MAX_STATUS_PAGES = 2000
_MAX_OUTPUT_BYTES = 256 * 1024
_MAX_LANGUAGE_BYTES = 64 * 1024
_LANGUAGES = re.compile(r"[a-zA-Z0-9_]{1,32}(?:\+[a-zA-Z0-9_]{1,32}){0,3}\Z")


@dataclass(frozen=True, slots=True)
class OcrOptions:
    """Bound work; all languages must already have local traineddata."""

    language: str = "eng"
    dpi: int = 220
    max_pages: int = 12
    max_pixels: int = 8_000_000
    max_total_pixels: int = 48_000_000
    page_timeout: float = 12
    document_timeout: float = 90

    def __post_init__(self) -> None:
        integers = (
            (self.dpi, 96, 300),
            (self.max_pages, 1, 100),
            (self.max_pixels, 1, 16_000_000),
            (self.max_total_pixels, 1, 160_000_000),
        )
        if any(type(value) is not int or not minimum <= value <= maximum for value, minimum, maximum in integers):
            raise ValueError("OCR pixel, DPI or page bounds are invalid")
        for value, minimum, maximum in (
            (self.page_timeout, 0.1, 30),
            (self.document_timeout, 0.1, 300),
        ):
            if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError("OCR time bounds are invalid")
        if not isinstance(self.language, str) or not _LANGUAGES.fullmatch(self.language):
            raise ValueError("OCR requires one to four local Tesseract language identifiers")


@dataclass(frozen=True, slots=True)
class OcrPageResult:
    status: Literal["recovered", "empty", "failed", "omitted"]
    text: str = ""
    reason: str | None = None


def _run(argv: list[str], data: bytes | None, timeout: float) -> subprocess.CompletedProcess:
    # The installed local binary is a deployment trust boundary; no shell,
    # no document filename, no persistence of the raster, no stderr logging.
    # Restrict OpenMP oversubscription for small independent page workloads.
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    return subprocess.run(  # noqa: S603 — fixed executable and validated arguments, no shell
        argv, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        timeout=timeout, check=False, env=env,
    )


class SelectivePdfOcr:
    def __init__(self, options: OcrOptions | None = None):
        self.options = options or OcrOptions()
        self._deadline: float | None = None
        self._binary: str | None = None
        self._availability_checked = False
        self._results: dict[int, OcrPageResult] = {}
        self._attempts = 0
        self._pixels = 0

    def _remaining(self) -> float:
        if self._deadline is None:
            raise RuntimeError("OCR deadline not initialized")
        return self._deadline - time.monotonic()

    def _available(self) -> bool:
        if self._availability_checked:
            return self._binary is not None
        self._availability_checked = True
        candidate = shutil.which("tesseract")
        if not candidate:
            return False
        try:
            result = _run([candidate, "--list-langs"], None, min(self._remaining(), self.options.page_timeout))
            if result.returncode != 0 or len(result.stdout) > _MAX_LANGUAGE_BYTES:
                return False
            output = result.stdout.decode("utf-8", errors="strict").splitlines()
            if not set(self.options.language.split("+")).issubset(set(output)):
                return False
        except (OSError, UnicodeError, subprocess.TimeoutExpired, ValueError):
            return False
        self._binary = candidate
        return True

    def recover(self, page, page_number: int) -> OcrPageResult:
        """Attempt bounded local recognition of one caller-observed textless page."""
        if type(page_number) is not int or not 1 <= page_number <= _MAX_STATUS_PAGES or page_number in self._results:
            raise ValueError("OCR needs a distinct one-based physical PDF page number")
        if self._deadline is None:
            self._deadline = time.monotonic() + self.options.document_timeout

        def finish(status, reason=None, text=""):
            value = OcrPageResult(status, text=text, reason=reason)
            self._results[page_number] = value
            return value

        if self._attempts >= self.options.max_pages:
            return finish("omitted", "page-limit")
        if self._remaining() <= 0:
            return finish("omitted", "time-limit")
        scale = self.options.dpi / 72
        try:
            width = math.ceil(page.get_width() * scale)
            height = math.ceil(page.get_height() * scale)
        except (ValueError, OverflowError):
            return finish("omitted", "invalid-page-dimensions")
        pixels = width * height
        if width <= 0 or height <= 0:
            return finish("omitted", "invalid-page-dimensions")
        if pixels > self.options.max_pixels or self._pixels + pixels > self.options.max_total_pixels:
            return finish("omitted", "pixel-limit")
        if not self._available():
            return finish("omitted", "time-limit" if self._remaining() <= 0 else "local-artifact-unavailable")
        if self._remaining() <= 0:
            return finish("omitted", "time-limit")

        # Count attempted render/recognition workflows, including failed renders.
        # The PDFium C render is synchronous; deadline checks bound entry and
        # subsequent Tesseract work, not preemption of a native render itself.
        self._attempts += 1
        self._pixels += pixels
        try:
            bitmap = page.render(
                scale=scale, grayscale=True, may_draw_forms=False, draw_annots=False,
                limit_image_cache=True,
            )
            try:
                if bitmap.width != width or bitmap.height != height or bitmap.n_channels != 1:
                    return finish("failed", "render-format")
                header = f"P5\n{width} {height}\n255\n".encode("ascii")
                # NumPy respects PDFium stride. Copy only visible pixels, and
                # do not let the ndarray outlive the native bitmap allocation.
                pgm = header + bitmap.to_numpy().tobytes(order="C")
            finally:
                bitmap.close()
        except Exception:
            return finish("failed", "render-error")
        if len(pgm) != len(header) + pixels:
            return finish("failed", "render-format")
        remaining = self._remaining()
        if remaining <= 0:
            return finish("failed", "time-limit")
        if self._binary is None:
            return finish("failed", "engine-error")
        try:
            result = _run(
                [self._binary, "stdin", "stdout", "--dpi", str(self.options.dpi),
                 "-l", self.options.language, "--psm", "3"],
                pgm, min(remaining, self.options.page_timeout),
            )
        except subprocess.TimeoutExpired:
            return finish("failed", "time-limit")
        except (OSError, ValueError):
            return finish("failed", "engine-error")
        if result.returncode != 0:
            return finish("failed", "engine-error")
        if len(result.stdout) > _MAX_OUTPUT_BYTES:
            return finish("failed", "output-limit")
        try:
            text = result.stdout.decode("utf-8", errors="strict").strip()
        except UnicodeError:
            return finish("failed", "invalid-output")
        if any(ord(char) < 32 and char not in "\n\r\t" for char in text):
            return finish("failed", "invalid-output")
        return finish("recovered", text=text) if text else finish("empty")

    def coverage(self) -> dict:
        """Recorded physical page outcomes; text and engine diagnostics stay out."""
        groups = {
            status: sorted(number for number, item in self._results.items() if item.status == status)
            for status in ("recovered", "empty", "failed", "omitted")
        }

        def reasons(status: str) -> dict[str, list[int]]:
            return {
                reason: sorted(number for number in groups[status] if self._results[number].reason == reason)
                for reason in sorted({self._results[number].reason for number in groups[status]})
            }

        attempted = sorted(groups["recovered"] + groups["empty"] + groups["failed"])
        return {
            "ocr_performed": bool(attempted),
            "ocr_attempted_pages": attempted,
            "ocr_recovered_pages": groups["recovered"],
            "ocr_empty_pages": groups["empty"],
            "ocr_failed_pages": groups["failed"],
            "ocr_omitted_pages": groups["omitted"],
            "ocr_omissions": reasons("omitted"),
            "ocr_failures": reasons("failed"),
        }
