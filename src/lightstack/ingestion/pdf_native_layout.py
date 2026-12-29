"""Bounded geometry observations of a physical PDF page's native text layer."""
from __future__ import annotations

import math
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from pypdfium2 import PdfPage, PdfTextPage


MAX_NATIVE_CHARACTERS = 4096
_MAX_CANVAS_COORDINATE = 10_000_000


class NativeLayoutTimeout(Exception):
    """The inspection budget expired before a complete observation."""


def _valid_box(box: tuple[float, float, float, float]) -> bool:
    return (
        all(math.isfinite(value) and abs(value) <= _MAX_CANVAS_COORDINATE for value in box)
        and box[0] < box[2] and box[1] < box[3]
    )


def observe_native_text_boxes(
    page: PdfPage, textpage: PdfTextPage, *, physical_page: int, native_count: int,
    remaining: Callable[[], float],
) -> dict:
    """Project PDFium's own character indexes and tight boxes, not reading order.

    Callers cap native_count and retain ownership of the page and textpage.
    Character-array ordinals are not Unicode string offsets or word positions.
    """
    from pypdfium2 import PdfiumError
    from pypdfium2_raw import FPDFText_GetUnicode, FPDFText_HasUnicodeMapError, FPDFText_IsGenerated

    if not 1 <= native_count <= MAX_NATIVE_CHARACTERS:
        raise ValueError("native character array outside inspection bounds")
    bounds = page.get_bbox()
    rotation = page.get_rotation()
    if not _valid_box(bounds) or rotation not in (0, 90, 180, 270):
        raise ValueError("invalid PDF canvas")
    left, bottom, right, top = bounds
    characters: list[dict] = []
    excluded = 0
    unlocated = 0
    for ordinal in range(native_count):
        if remaining() <= 0:
            raise NativeLayoutTimeout
        generated = FPDFText_IsGenerated(textpage, ordinal)
        if generated == 1:
            excluded += 1
            continue
        codepoint = FPDFText_GetUnicode(textpage, ordinal)
        if (
            generated != 0 or FPDFText_HasUnicodeMapError(textpage, ordinal) != 0
            or not 0 < codepoint <= 0x10FFFF
        ):
            unlocated += 1
            continue
        value = chr(codepoint)
        if value.isspace():
            excluded += 1
            continue
        if unicodedata.category(value).startswith("C") or codepoint == 0xFFFD:
            unlocated += 1
            continue
        try:
            box = textpage.get_charbox(ordinal)
        except PdfiumError:
            unlocated += 1
            continue
        if not (
            _valid_box(box)
            and left <= box[0] < box[2] <= right and bottom <= box[1] < box[3] <= top
        ):
            unlocated += 1
            continue
        characters.append({"text": value, "engine_character": ordinal, "canvas_box": list(box)})
    if remaining() <= 0:
        raise NativeLayoutTimeout
    return {
        "method": "pdfium-native-character-canvas-v1",
        "physical_page": physical_page,
        "canvas": {
            "page_box": list(bounds), "pdf_rotation": rotation,
            "box_convention": "pdf-canvas-units-left-bottom-right-top-unrotated",
        },
        "native_character_count": native_count,
        "excluded_generated_or_whitespace_count": excluded,
        "unlocated_character_count": unlocated,
        "characters": characters,
    }
