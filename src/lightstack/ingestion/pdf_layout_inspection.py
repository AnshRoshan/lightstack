"""Explicit local, non-indexing layout inspection of a physical PDF page."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from ..errors import LightStackError
from ..source_reconciliation import (
    ReconcileError,
    SourceByteReceipt,
    _open_root,
    _platform_check,
    _read_regular_at,
)
from . import pdf_ocr
from .parsers import MAX_EXTRACTED_CHARS, MAX_PDF_PAGES
from .pdf_layout import MAX_TSV_BYTES, parse_tesseract_tsv
from .pdf_native_layout import MAX_NATIVE_CHARACTERS, NativeLayoutTimeout, observe_native_text_boxes
from .pdf_ocr import OcrOptions
from .source_snapshot import MAX_SOURCE_SNAPSHOT_BYTES


class LayoutInspectionError(LightStackError):
    pass


def _read_pdf(file: str | Path) -> bytes:
    path = Path(file)
    if ".." in path.parts or not path.name or path.suffix.lower() != ".pdf":
        raise LayoutInspectionError("select an explicit local PDF without parent traversal")
    absolute = Path(os.path.abspath(path))
    if absolute.anchor != "/" or len(str(absolute)) > 4096:
        raise LayoutInspectionError("select a bounded local PDF path")
    try:
        _platform_check()
        parent = _open_root(absolute.parent)
        try:
            before = os.fstat(parent)
            data = _read_regular_at(parent, absolute.name, MAX_SOURCE_SNAPSHOT_BYTES)
            check = _open_root(absolute.parent)
            try:
                after = os.fstat(check)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise LayoutInspectionError("PDF path changed during capture")
            finally:
                os.close(check)
        finally:
            os.close(parent)
    except (OSError, ReconcileError) as exc:
        raise LayoutInspectionError("local PDF could not be captured safely") from exc
    return data


def inspect_pdf_layout(
    file: str | Path, physical_page: int, *, options: OcrOptions | None = None,
    native_text_boxes: bool = False,
) -> dict:
    """Inspect one physical PDF page from captured exact local bytes.

    A native-text page is never sent to OCR. Opt in to PDFium text-layer
    canvas boxes (not visible pixels). One textless page may use one bounded
    TSV recognition in the distinct raster coordinate system.
    No model, network, image files, index, or source modification.
    """
    if type(physical_page) is not int or not 1 <= physical_page <= MAX_PDF_PAGES:
        raise LayoutInspectionError("select a bounded one-based physical PDF page number")
    if type(native_text_boxes) is not bool:
        raise LayoutInspectionError("native_text_boxes must be an explicit boolean")
    if options is None:
        options = OcrOptions()
    if not isinstance(options, OcrOptions):
        raise LayoutInspectionError("invalid local OCR options")
    data = _read_pdf(file)
    receipt = SourceByteReceipt(len(data), hashlib.sha256(data).hexdigest())
    deadline = time.monotonic() + options.document_timeout

    def remaining() -> float:
        return deadline - time.monotonic()

    result = {
        "scope": (
            "explicit-local-pdf-page-layout-v2" if native_text_boxes
            else "explicit-local-pdf-page-ocr-layout-v1"
        ),
        "source_receipt": receipt.metadata(),
        "physical_page": physical_page,
        "language": options.language,
        "layout": None,
        "ocr_attempted": False,
    }

    def outcome(status: str, reason: str | None = None, *, layout=None) -> dict:
        return {**result, "status": status, "reason": reason, "layout": layout}

    try:
        from pypdfium2 import PdfDocument

        with PdfDocument(data) as pdf:
            count = len(pdf)
            if not physical_page <= count <= MAX_PDF_PAGES:
                raise LayoutInspectionError("selected physical page or PDF page count is outside bounds")
            result["page_count"] = count
            page = pdf[physical_page - 1]
            try:
                textpage = page.get_textpage()
                try:
                    native_count = textpage.count_chars()
                    if not 0 <= native_count <= MAX_EXTRACTED_CHARS:
                        return outcome("omitted", "native-text-limit")
                    native = textpage.get_text_bounded(errors="strict")
                    if len(native) > MAX_EXTRACTED_CHARS:
                        return outcome("omitted", "native-text-limit")
                    if native.strip():
                        if not native_text_boxes:
                            return outcome("native-text-present", "native-layout-not-inspected")
                        if native_count > MAX_NATIVE_CHARACTERS:
                            return outcome("omitted", "native-layout-character-limit")
                        try:
                            layout = observe_native_text_boxes(
                                page, textpage, physical_page=physical_page,
                                native_count=native_count, remaining=remaining,
                            )
                        except NativeLayoutTimeout:
                            return outcome("omitted", "time-limit")
                        except ValueError:
                            return outcome("failed", "native-layout-geometry")
                        status = "native-observed" if layout["characters"] else "native-no-boxes"
                        return outcome(status, layout=layout)
                finally:
                    textpage.close()
                scale = options.dpi / 72
                try:
                    width = math.ceil(page.get_width() * scale)
                    height = math.ceil(page.get_height() * scale)
                    rotation = page.get_rotation()
                except (ValueError, OverflowError):
                    return outcome("omitted", "invalid-page-dimensions")
                pixels = width * height
                if width <= 0 or height <= 0 or rotation not in (0, 90, 180, 270):
                    return outcome("omitted", "invalid-page-dimensions")
                if pixels > min(options.max_pixels, options.max_total_pixels):
                    return outcome("omitted", "pixel-limit")
                if remaining() <= 0:
                    return outcome("omitted", "time-limit")
                binary = shutil.which("tesseract")
                if not binary:
                    return outcome("omitted", "local-artifact-unavailable")
                try:
                    langs = pdf_ocr._run([binary, "--list-langs"], None, min(remaining(), options.page_timeout))
                    if (
                        langs.returncode != 0 or len(langs.stdout) > 64 * 1024
                        or not set(options.language.split("+")).issubset(langs.stdout.decode("utf-8").splitlines())
                    ):
                        return outcome("omitted", "local-artifact-unavailable")
                except subprocess.TimeoutExpired:
                    return outcome("omitted", "time-limit")
                except (OSError, ValueError, UnicodeError):
                    return outcome("omitted", "local-artifact-unavailable")
                if remaining() <= 0:
                    return outcome("omitted", "time-limit")

                result["ocr_attempted"] = True
                try:
                    bitmap = page.render(
                        scale=scale, grayscale=True, may_draw_forms=False, draw_annots=False,
                        limit_image_cache=True,
                    )
                    try:
                        if (bitmap.width, bitmap.height, bitmap.n_channels) != (width, height, 1):
                            return outcome("failed", "render-format")
                        raw = bitmap.to_numpy().tobytes(order="C")
                    finally:
                        bitmap.close()
                except Exception:
                    return outcome("failed", "render-error")
                if len(raw) != pixels:
                    return outcome("failed", "render-format")
                if remaining() <= 0:
                    return outcome("failed", "time-limit")
                pgm = f"P5\n{width} {height}\n255\n".encode("ascii") + raw
                try:
                    recognized = pdf_ocr._run([
                        binary, "stdin", "stdout", "--dpi", str(options.dpi),
                        "-l", options.language, "--psm", "3", "tsv",
                    ], pgm, min(remaining(), options.page_timeout))
                except subprocess.TimeoutExpired:
                    return outcome("failed", "time-limit")
                except (OSError, ValueError):
                    return outcome("failed", "engine-error")
                if recognized.returncode != 0:
                    return outcome("failed", "engine-error")
                if len(recognized.stdout) > MAX_TSV_BYTES:
                    return outcome("failed", "output-limit")
                try:
                    layout = parse_tesseract_tsv(
                        recognized.stdout, physical_page=physical_page, width=width, height=height,
                        pdf_rotation=rotation, dpi=options.dpi,
                    )
                except ValueError:
                    return outcome("failed", "invalid-tsv")
                return outcome(
                    "recognized" if layout.words else "no-recognized-words",
                    layout=layout.as_dict(),
                )
            finally:
                page.close()
    except LayoutInspectionError:
        raise
    except Exception:
        raise LayoutInspectionError("local PDF layout could not be inspected") from None
