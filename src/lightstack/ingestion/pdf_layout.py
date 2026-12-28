"""Strict local Tesseract TSV word evidence for one actual rendered PDF page.

Coordinates are zero-based, half-open raster pixel boxes. The displayed
rotation is observed from PDFium, not an inferred PDF coordinate transform.
Recognition order and text are Tesseract observations, not verified reading
order, probabilities, chart values or visual semantic retrieval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_TSV_BYTES = 256 * 1024
MAX_TSV_ROWS = 16_384
MAX_WORDS = 4096
MAX_PIXELS = 16_000_000
_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
_UNSIGNED = re.compile(r"(?:0|[1-9][0-9]{0,7})\Z")
_CONFIDENCE = re.compile(r"(?:-1|(?:0|[1-9][0-9]{0,2})(?:\.[0-9]{1,12})?)\Z")


@dataclass(frozen=True, slots=True)
class RasterWord:
    text: str
    engine_line: tuple[int, int, int]
    engine_word: int
    pixel_box: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class RasterLayout:
    physical_page: int
    width: int
    height: int
    pdf_rotation: int
    dpi: int
    words: tuple[RasterWord, ...]

    def engine_text(self) -> str:
        """Join words in engine row/line order, not a certified reading order."""
        parts: list[str] = []
        previous = None
        for word in self.words:
            if previous is not None:
                parts.append("\n" if previous != word.engine_line else " ")
            parts.append(word.text)
            previous = word.engine_line
        return "".join(parts)

    def as_dict(self) -> dict:
        """Local inspection record; does not yet certify stored chunk alignment."""
        return {
            "method": "tesseract-tsv-raster-v1",
            "physical_page": self.physical_page,
            "raster": {
                "width": self.width, "height": self.height,
                "pdf_rotation": self.pdf_rotation, "dpi": self.dpi,
                "box_convention": "zero-based-top-left-half-open-pixels",
            },
            "words": [
                {"text": w.text, "engine_line": list(w.engine_line),
                 "engine_word": w.engine_word, "pixel_box": list(w.pixel_box)}
                for w in self.words
            ],
        }


def parse_tesseract_tsv(
    data: bytes, *, physical_page: int, width: int, height: int,
    pdf_rotation: int, dpi: int,
) -> RasterLayout:
    """Reject any malformed or multi-raster output rather than guess geometry.

    Caller must supply dimensions of the exact raster passed to Tesseract
    and rotation observed from its physical PDF page. No remapping, clipping,
    word confidence projection or partial malformed output is performed.
    """
    if (
        type(physical_page) is not int or not 1 <= physical_page <= 2000
        or type(width) is not int or type(height) is not int
        or width <= 0 or height <= 0 or width * height > MAX_PIXELS
        or type(pdf_rotation) is not int or pdf_rotation not in (0, 90, 180, 270)
        or type(dpi) is not int or not 96 <= dpi <= 300
    ):
        raise ValueError("invalid observed OCR raster geometry")
    if type(data) is not bytes or not data or len(data) > MAX_TSV_BYTES:
        raise ValueError("invalid or oversized OCR TSV")
    try:
        decoded = data.decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise ValueError("invalid OCR TSV encoding") from exc
    # Accept LF/CRLF only. In particular, splitlines() would also split valid
    # Unicode separators inside a recognized word and weaken the field schema.
    rows = decoded.replace("\r\n", "\n").removesuffix("\n").split("\n")
    if len(rows) < 2 or len(rows) > MAX_TSV_ROWS + 1 or rows[0] != _HEADER:
        raise ValueError("invalid OCR TSV header or row count")
    seen: set[tuple[int, ...]] = set()
    words: list[RasterWord] = []
    for ordinal, row in enumerate(rows[1:]):
        fields = row.split("\t")
        if len(fields) != 12 or not all(_UNSIGNED.fullmatch(x) for x in fields[:10]):
            raise ValueError("invalid OCR TSV numeric fields")
        level, page, block, paragraph, line, word, x, y, w, h = map(int, fields[:10])
        confidence, text = fields[10:]
        if page != 1 or not 1 <= level <= 5:
            raise ValueError("OCR TSV must describe one raster")
        ancestry = (block, paragraph, line, word)
        depth = level - 1
        if not all(v > 0 for v in ancestry[:depth]) or any(ancestry[depth:]):
            raise ValueError("invalid OCR TSV hierarchy")
        identity = ancestry[:depth]
        if identity in seen or (depth and identity[:-1] not in seen):
            raise ValueError("duplicated or missing OCR TSV ancestor")
        if w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError("OCR TSV box is outside the exact raster")
        if depth == 0 and (ordinal != 0 or (x, y, w, h) != (0, 0, width, height)):
            raise ValueError("OCR TSV page dimensions do not match the rendered raster")
        seen.add(identity)
        if level != 5:
            if confidence != "-1" or text:
                raise ValueError("unexpected text in OCR TSV structural row")
            continue
        if (
            not _CONFIDENCE.fullmatch(confidence) or not 0 <= float(confidence) <= 100
            or not text.strip() or len(text) > 256
            or any(ord(c) < 32 or ord(c) == 127 for c in text)
            or len(words) >= MAX_WORDS
        ):
            raise ValueError("invalid OCR TSV word record")
        words.append(RasterWord(text, (block, paragraph, line), word, (x, y, x + w, y + h)))
    if () not in seen:
        raise ValueError("OCR TSV missing exact raster row")
    return RasterLayout(physical_page, width, height, pdf_rotation, dpi, tuple(words))
