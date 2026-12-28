"""Local OOXML body-text parsing with observed logical sections and physical slides."""

from __future__ import annotations

import zipfile
from collections import Counter
from pathlib import Path
from typing import BinaryIO

from ..provenance import normalize_locator
from ..types import Document, DocumentSegment
from .parsers import ParseError, _make

MAX_OFFICE_MEMBERS = 10_000
MAX_OFFICE_EXPANDED_BYTES = 128 * 1024 * 1024
MAX_OFFICE_CHARS = 16 * 1024 * 1024
MAX_OFFICE_NODES = 500_000
MAX_OFFICE_BLOCKS = 50_000
MAX_OFFICE_CELLS = 500_000
MAX_OFFICE_COLUMNS = 1024
MAX_OFFICE_SLIDES = 2000
MAX_OFFICE_DEPTH = 12

_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"

_DOCX_OMISSIONS = {
    **{_WORD + tag: "drawings-or-embedded-objects" for tag in ("drawing", "pict", "object", "txbxContent")},
    **{_WORD + tag: "revision-or-structured-content" for tag in ("ins", "del", "moveFrom", "moveTo", "sdt", "customXml", "altChunk")},
    **{_WORD + tag: "dynamic-fields" for tag in ("fldSimple", "instrText", "fldChar")},
    **{_WORD + tag: "notes-comments-or-headers" for tag in ("footnoteReference", "endnoteReference", "commentReference", "headerReference", "footerReference")},
    _MATH + "oMath": "equations",
    _MC + "AlternateContent": "alternate-content",
}


class _Budget:
    def __init__(self):
        self.chars = 0
        self.blocks = 0
        self.cells = 0
        self.nodes = 0

    def scan_nodes(self, element, unsupported: set[str], omissions: dict[str, str]) -> None:
        for node in element.iter():
            self.nodes += 1
            if self.nodes > MAX_OFFICE_NODES:
                raise ParseError("Office XML exceeds the node limit")
            if category := omissions.get(node.tag):
                unsupported.add(category)

    def block(self, text: str = "") -> str:
        self.blocks += 1
        self.chars += len(text) + 1
        if self.blocks > MAX_OFFICE_BLOCKS or self.chars > MAX_OFFICE_CHARS:
            raise ParseError("Office document exceeds the block or text limit")
        return text.strip()

    def row(self, width: int) -> None:
        self.cells += width
        if width > MAX_OFFICE_COLUMNS or self.cells > MAX_OFFICE_CELLS:
            raise ParseError("Office table exceeds the column or cell limit")
        self.block()


def _archive_members(stream: BinaryIO) -> set[str]:
    # Only inspect a package; never extract members to disk or follow links.
    try:
        with zipfile.ZipFile(stream) as archive:
            members = archive.infolist()
            if len(members) > MAX_OFFICE_MEMBERS or sum(entry.file_size for entry in members) > MAX_OFFICE_EXPANDED_BYTES:
                raise ParseError("Office document exceeds the archive expansion limit")
            names: set[str] = set()
            for entry in members:
                name = entry.filename
                if name in names or name.startswith("/") or "\\" in name or ".." in name.split("/") or entry.flag_bits & 1:
                    raise ParseError("Office archive contains ambiguous, invalid or encrypted members")
                names.add(name)
            return names
    except (OSError, zipfile.BadZipFile) as exc:
        raise ParseError("invalid Office archive") from exc
    finally:
        stream.seek(0)


def _heading_level(paragraph) -> int | None:
    """Use explicit paragraph/style outline levels, including inherited styles."""
    levels = paragraph._p.xpath("./w:pPr/w:outlineLvl")
    style = paragraph.style
    visited: set[str] = set()
    while not levels and style is not None:
        if style.style_id in visited or len(visited) >= 32:
            raise ParseError("Office paragraph style inheritance is invalid")
        visited.add(style.style_id)
        levels = style.element.xpath("./w:pPr/w:outlineLvl")
        style = style.base_style
    if not levels:
        return None
    try:
        level = int(levels[0].get(_WORD + "val", "9"))
    except ValueError:
        return None
    return level if 0 <= level < 9 else None


def _word_table(table, budget: _Budget, depth: int = 0) -> str:
    from docx.table import Table, _Cell
    from docx.text.paragraph import Paragraph

    if depth >= MAX_OFFICE_DEPTH:
        raise ParseError("Word table exceeds the nesting limit")
    lines = []
    # Physical XML cells, not row.cells: expanded layout-grid values repeat
    # merged content and a malformed gridSpan can allocate huge virtual rows.
    for row in table._tbl.tr_lst:
        budget.row(len(row.tc_lst))
        cells = []
        for tc in row.tc_lst:
            cell = _Cell(tc, table)
            parts = []
            for item in cell.iter_inner_content():
                if isinstance(item, Paragraph):
                    if text := budget.block(item.text):
                        parts.append(text)
                elif isinstance(item, Table):
                    if text := _word_table(item, budget, depth + 1):
                        parts.append(text)
            cells.append("\n".join(parts))
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _read_docx(stream: BinaryIO, names: set[str]) -> tuple[list[DocumentSegment], dict]:
    from docx import Document as WordDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = WordDocument(stream)
    budget = _Budget()
    unsupported: set[str] = set()
    budget.scan_nodes(doc.element.body, unsupported, _DOCX_OMISSIONS)
    if any(name.startswith(("word/header", "word/footer", "word/footnotes", "word/endnotes", "word/comments")) for name in names):
        unsupported.add("notes-comments-or-headers")
    segments = []
    headings: dict[int, str] = {}
    # Physical section identity is not available without Word layout. Preamble
    # and malformed, repeated or overlong heading paths stay document-level.
    labels: Counter[str] = Counter()
    lines: list[str] = []
    locator: dict = {}

    def flush() -> None:
        if lines:
            segments.append(DocumentSegment(text="\n".join(lines), locator=locator.copy()))
            lines.clear()

    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            text = budget.block(item.text)
            level = _heading_level(item)
            if level is not None:
                flush()
                headings = {key: name for key, name in headings.items() if key < level}
                headings[level] = text
                label = " > ".join(headings[key] for key in sorted(headings))
                locator = (normalize_locator({"kind": "section", "section": label}) or {}) if all(headings.values()) else {}
                if locator:
                    labels[label] += 1
            if text:
                lines.append(text)
        elif isinstance(item, Table):
            if text := _word_table(item, budget):
                lines.append(text)
    flush()
    for segment in segments:
        if segment.locator and labels[segment.locator["section"]] != 1:
            segment.locator = {}
    return segments, {
        "ocr_performed": False,
        "unsupported_content": sorted(unsupported),
        "unlocated_sections": sum(not segment.locator for segment in segments),
    }


def _slide_text(shapes, budget: _Budget, unsupported: set[str], depth: int = 0) -> list[str]:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    if depth >= MAX_OFFICE_DEPTH:
        raise ParseError("PowerPoint groups exceed the nesting limit")
    lines = []
    for shape in shapes:
        budget.block()
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            lines.extend(_slide_text(shape.shapes, budget, unsupported, depth + 1))
        elif shape.has_table:
            table = shape.table
            for row in table.rows:
                budget.row(len(row.cells))
                cells = []
                for cell in row.cells:
                    if cell.is_spanned:
                        if cell.text.strip():
                            unsupported.add("spanned-cell-content")
                        continue
                    cells.append(budget.block(cell.text))
                if any(cells):
                    lines.append(" | ".join(cells))
        elif shape.has_text_frame:
            if text := budget.block(shape.text_frame.text):
                lines.append(text)
        else:
            unsupported.add("non-text-slide-shapes")
    return lines


def _read_pptx(stream: BinaryIO, names: set[str]) -> tuple[list[DocumentSegment], dict]:
    from pptx import Presentation

    prs = Presentation(stream)
    budget = _Budget()
    unsupported: set[str] = set()
    if len(prs.slides) > MAX_OFFICE_SLIDES:
        raise ParseError("PowerPoint exceeds the slide limit")
    if any(name.startswith(("ppt/notesSlides/notesSlide", "ppt/comments/", "ppt/commentAuthors")) for name in names):
        unsupported.add("notes-or-comments")
    segments = []
    textless = []
    # Presentation relationship order gives the physical slide ordinal; slide
    # filenames are not slide numbers. Shape order is XML/z-order, not layout.
    for number, slide in enumerate(prs.slides, start=1):
        if slide.has_notes_slide:
            unsupported.add("notes-or-comments")
        budget.scan_nodes(slide.element, unsupported, {_MC + "AlternateContent": "alternate-content"})
        lines = _slide_text(slide.shapes, budget, unsupported)
        if lines:
            segments.append(DocumentSegment(text="\n".join(lines), locator={"kind": "slide", "slide": number}))
        else:
            textless.append(number)
    return segments, {
        "ocr_performed": False,
        "unsupported_content": sorted(unsupported),
        "slide_count": len(prs.slides),
        "textless_slides": textless,
    }


def parse_office(path: Path) -> Document:
    ext = path.suffix.lower()
    try:
        with path.open("rb") as stream:
            names = _archive_members(stream)
            if ext == ".docx":
                segments, metadata = _read_docx(stream, names)
            elif ext == ".pptx":
                segments, metadata = _read_pptx(stream, names)
            else:
                raise ParseError("unsupported native Office format")
    except ImportError as exc:
        raise ParseError("native Office extraction requires the lock-pinned office extra") from exc
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"could not read native Office text from {path.name}") from exc
    if not segments:
        raise ParseError(f"no native Office text found in {path.name}; OCR was not performed")
    if sum(len(segment.text) + 1 for segment in segments) > MAX_OFFICE_CHARS:
        raise ParseError("Office document exceeds the extracted text limit")
    return _make(
        path, "\n".join(segment.text for segment in segments), ext.lstrip("."),
        segments=segments, metadata=metadata,
    )
