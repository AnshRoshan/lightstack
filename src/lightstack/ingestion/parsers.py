"""Document parsing with native CSV, XLSX and PDF text locations; Docling for other rich formats."""

from __future__ import annotations

import csv
import os
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

from ..errors import LightStackError
from ..types import Document, DocumentSegment
from ..utils import get_logger, new_doc_id, read_text_safe

if TYPE_CHECKING:
    from .pdf_ocr import OcrOptions

log = get_logger("lightstack.parse")

CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".rb", ".php", ".sh", ".bash", ".ps1", ".sql", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".xml", ".css", ".scss", ".html", ".htm", ".kt", ".swift", ".scala",
}
TEXT_EXTS = {".md", ".markdown", ".txt", ".log", ".rst", ".tex"}
DOCLING_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


class ParseError(LightStackError):
    pass


_docling_converter = None


def _get_docling():
    global _docling_converter
    if _docling_converter is None:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as e:
            raise ParseError(
                "Rich document conversion unavailable; run 'uv sync --locked --extra documents' "
                "in the LightStack checkout"
            ) from e
        log.info("initializing Docling converter (first run downloads models) …")
        _docling_converter = DocumentConverter()
    return _docling_converter


def _make(
    path: Path,
    text: str,
    fmt: str,
    *,
    segments: list[DocumentSegment] | None = None,
    metadata: dict | None = None,
) -> Document:
    return Document(
        id=new_doc_id(str(path)),
        source=str(path),
        title=path.stem,
        text=text,
        metadata={"format": fmt, "size": path.stat().st_size, **(metadata or {})},
        segments=segments or [],
    )


def _parse_code(path: Path) -> Document:
    text = read_text_safe(path)
    lang = path.suffix.lstrip(".")
    wrapped = f"# {path.name}\n```{lang}\n{text}\n```"
    return _make(path, wrapped, "code")


def _parse_html(path: Path) -> Document:
    import trafilatura

    html = read_text_safe(path)
    text = trafilatura.extract(html, include_tables=True, include_links=False) or ""
    if not text:
        from bs4 import BeautifulSoup

        text = BeautifulSoup(html, "lxml").get_text(separator="\n")
    return _make(path, text, "html")


# Bounded complete table extraction. No silent row sampling or truncation.
MAX_TABLE_ROWS = 50_000
MAX_TABLE_COLUMNS = 1024
MAX_TABLE_CELLS = 500_000
MAX_EXTRACTED_CHARS = 16 * 1024 * 1024
MAX_WORKBOOK_MEMBERS = 10_000
MAX_WORKBOOK_UNCOMPRESSED_BYTES = 128 * 1024 * 1024


class _TableBudget:
    def __init__(self):
        self.rows = 0
        self.cells = 0
        self.chars = 0

    def row(self, cells: list[str]) -> str:
        self.rows += 1
        self.cells += len(cells)
        if self.rows > MAX_TABLE_ROWS:
            raise ParseError(f"table exceeds {MAX_TABLE_ROWS} rows")
        if len(cells) > MAX_TABLE_COLUMNS or self.cells > MAX_TABLE_CELLS:
            raise ParseError("table exceeds the column or cell extraction limit")
        if not any(cell.strip() for cell in cells):
            return ""
        text = " | ".join(cells)
        self.chars += len(text) + 1
        if self.chars > MAX_EXTRACTED_CHARS:
            raise ParseError("table exceeds the extracted text limit")
        return text


def _parse_csv(path: Path, *, table_headers: bool = False) -> Document:
    budget = _TableBudget()
    segments: list[DocumentSegment] = []
    header: list[str] = []
    observed_header = None
    derived_chars = 0
    if table_headers:
        from .table_headers import csv_first_record, csv_row_header

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            # Row numbers are logical records, including the header (row 1);
            # a quoted multiline cell does not consume extra record numbers.
            for number, cells in enumerate(csv.reader(stream, strict=True), start=1):
                if number == 1:
                    header = cells
                    if table_headers:
                        observed_header = csv_first_record(cells)
                text = budget.row(cells)
                if text:
                    context = csv_row_header(observed_header, number, cells) if table_headers else None
                    if context is not None:
                        derived_chars += len(context.search_text)
                        if derived_chars > MAX_EXTRACTED_CHARS:
                            raise ParseError("table header context exceeds the extraction limit")
                    segments.append(
                        DocumentSegment(
                            text=text,
                            locator={
                                "kind": "csv",
                                "start_row": number,
                                "end_row": number,
                                "start_col": 1,
                                "end_col": len(cells),
                            },
                            header_context=context,
                        )
                    )
    except (OSError, UnicodeError, csv.Error) as e:
        raise ParseError(f"could not fully read CSV {path.name} as UTF-8 records") from e
    summary = f"CSV file: {path.name} | columns: {', '.join(header)} | rows: {max(0, budget.rows - 1)}"
    # The summary is document-level metadata, never a fabricated row locator.
    text = "\n".join([summary, *(segment.text for segment in segments)]) if segments else ""
    if len(text) > MAX_EXTRACTED_CHARS:
        raise ParseError("CSV exceeds the extracted text limit")
    return _make(
        path,
        text,
        "csv",
        segments=segments,
        metadata={"record_count": budget.rows, "row_numbering": "logical-records-one-based"},
    )


def _check_workbook_archive(path: Path) -> None:
    """Read-only XLSX: refuse oversized archives before materializing XML parts."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if (
                len(entries) > MAX_WORKBOOK_MEMBERS
                or sum(entry.file_size for entry in entries) > MAX_WORKBOOK_UNCOMPRESSED_BYTES
            ):
                raise ParseError("workbook exceeds the archive expansion limit")
    except (OSError, zipfile.BadZipFile) as e:
        raise ParseError(f"invalid XLSX archive: {path.name}") from e


def _parse_xlsx(path: Path, *, table_headers: bool = False) -> Document:
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise ParseError("XLSX requires the lock-pinned openpyxl local workbook reader") from e

    _check_workbook_archive(path)
    budget = _TableBudget()
    segments: list[DocumentSegment] = []
    derived_chars = 0
    if table_headers:
        from .table_headers import bind_xlsx_header, xlsx_declared_tables, xlsx_row_header

    try:
        # Read cached cell values only. No formula execution, macros, external
        # link loading, rendering, or OCR. Missing cached formulas stay blank.
        workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            for sheet in workbook.worksheets:
                # Ignore possibly incorrect producer dimensions; iterate actual
                # XML rows with explicit resource caps, preserving row indices.
                sheet.reset_dimensions()
                tables = xlsx_declared_tables(workbook._archive, sheet._worksheet_path, sheet.title) if table_headers else ()
                headers = {}
                for number, values in enumerate(sheet.iter_rows(values_only=True), start=1):
                    if len(values) > MAX_TABLE_COLUMNS:
                        raise ParseError("worksheet exceeds the column extraction limit")
                    cells = ["" if value is None else str(value) for value in values]
                    text = budget.row(cells)
                    if table_headers:
                        for table in tables:
                            if table.header_row == number:
                                observed = bind_xlsx_header(table, number, list(values))
                                if observed is not None:
                                    headers[table] = observed
                    if text:
                        context = xlsx_row_header(tables, headers, number, list(values)) if table_headers else None
                        if context is not None:
                            derived_chars += len(context.search_text)
                            if derived_chars > MAX_EXTRACTED_CHARS:
                                raise ParseError("table header context exceeds the extraction limit")
                        segments.append(
                            DocumentSegment(
                                text=text,
                                locator={
                                    "kind": "sheet",
                                    "sheet": sheet.title,
                                    "start_row": number,
                                    "end_row": number,
                                    "start_col": 1,
                                    "end_col": len(cells),
                                },
                                header_context=context,
                            )
                        )
            sheet_count = len(workbook.worksheets)
        finally:
            workbook.close()
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"could not fully read cached cells from {path.name}") from e
    text = "\n".join(
        f"{segment.locator['sheet']} row {segment.locator['start_row']}: {segment.text}"
        for segment in segments
    )
    if len(text) > MAX_EXTRACTED_CHARS:
        raise ParseError("workbook exceeds the extracted text limit")
    return _make(
        path,
        text,
        "xlsx",
        segments=segments,
        metadata={"sheet_count": sheet_count, "formula_values": "cached_only"},
    )


MAX_PDF_PAGES = 2000


class PdfOcrCoverageError(ParseError):
    """No usable page text after an explicitly enabled, local OCR pass."""

    def __init__(self, path: Path, metadata: dict):
        self.metadata = metadata
        super().__init__(
            f"no usable PDF text found in {path.name}; local OCR recovery outcomes: "
            f"attempted={len(metadata['ocr_attempted_pages'])}, "
            f"recovered={len(metadata['ocr_recovered_pages'])}, "
            f"empty={len(metadata['ocr_empty_pages'])}, "
            f"failed={len(metadata['ocr_failed_pages'])}, "
            f"omitted={len(metadata['ocr_omitted_pages'])}; "
            "empty OCR output is not proof of an empty source"
        )


def _parse_pdf(path: Path, *, ocr_options: OcrOptions | None = None) -> Document:
    try:
        from pypdfium2 import PdfDocument
    except ImportError as e:
        raise ParseError("PDF text extraction requires the lock-pinned pypdfium2 reader") from e

    ocr = None
    if ocr_options is not None:
        from .pdf_ocr import SelectivePdfOcr

        ocr = SelectivePdfOcr(ocr_options)
    segments: list[DocumentSegment] = []
    textless: list[int] = []
    native_textless: list[int] = []
    chars = 0
    try:
        pdf = PdfDocument(path)
        try:
            page_count = len(pdf)
            if page_count > MAX_PDF_PAGES:
                raise ParseError(f"PDF exceeds {MAX_PDF_PAGES} pages")
            for index in range(page_count):
                page = pdf[index]
                try:
                    textpage = page.get_textpage()
                    try:
                        count = textpage.count_chars()
                        if count < 0:
                            raise ParseError("PDF page text count could not be read")
                        if chars + count > MAX_EXTRACTED_CHARS:
                            raise ParseError("PDF exceeds the extracted text limit")
                        text = textpage.get_text_bounded(errors="strict")
                    finally:
                        textpage.close()
                    if not text.strip():
                        native_textless.append(index + 1)
                        if ocr is not None:
                            result = ocr.recover(page, index + 1)
                            # OCR always retains the observed physical page,
                            # not inferred text coordinates or page numbers.
                            text = result.text if result.status == "recovered" else ""
                finally:
                    page.close()
                if not text.strip():
                    textless.append(index + 1)
                    continue
                chars += len(text) + 1
                if chars > MAX_EXTRACTED_CHARS:
                    raise ParseError("PDF exceeds the extracted text limit")
                segments.append(DocumentSegment(text=text, locator={"kind": "page", "page": index + 1}))
        finally:
            pdf.close()
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"could not read native PDF text from {path.name}") from e
    metadata = {
        "page_count": page_count,
        "textless_pages": textless,  # residual pages with no usable text
        "ocr_performed": False,
    }
    if ocr is not None:
        metadata.update(ocr.coverage())
        metadata["native_textless_pages"] = native_textless
    if not segments:
        if ocr is not None:
            raise PdfOcrCoverageError(path, metadata)
        raise ParseError(f"no native PDF text found in {path.name}; OCR was not performed")
    return _make(
        path,
        "\n".join(segment.text for segment in segments),
        "pdf",
        segments=segments,
        metadata=metadata,
    )


def parse_file(
    path: str | Path, *, offline: bool = False, ocr_options: OcrOptions | None = None,
    table_headers: bool = False,
) -> Document:
    p = Path(path)
    try:
        if p.is_symlink() or not p.is_file():
            raise ParseError(f"not a regular file: {p}")
        if p.stat().st_size > MAX_FILE_BYTES:
            raise ParseError(f"file exceeds {MAX_FILE_BYTES} bytes: {p}")
    except OSError as e:
        raise ParseError(f"cannot read file: {p}") from e
    ext = p.suffix.lower()
    if ext in {".docx", ".pptx"}:
        from .native_office import parse_office

        return parse_office(p)

    if ext in DOCLING_EXTS:
        if offline:
            raise ParseError("Docling conversion is disabled by the offline runtime policy; no OCR was performed")
        try:
            result = _get_docling().convert(str(p))
            text = result.document.export_to_markdown()
            return _make(p, text, ext.lstrip("."))
        except ParseError:
            raise
        except Exception as e:
            raise ParseError(f"could not parse {p.name} as {ext.lstrip('.')}") from e

    if ext == ".csv":
        return _parse_csv(p, table_headers=table_headers)
    if ext == ".xlsx":
        return _parse_xlsx(p, table_headers=table_headers)
    if ext == ".pdf":
        return _parse_pdf(p, ocr_options=ocr_options)
    if ext in CODE_EXTS:
        return _parse_code(p)
    return _make(p, read_text_safe(p), ext.lstrip(".") or "txt")


IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", ".lightstack", "__pycache__", ".idea", ".vscode", "dist", "build", ".pytest_cache", ".mypy_cache"}
MAX_FILE_BYTES = 50 * 1024 * 1024


def collect_files(paths: list[str | Path], recursive: bool = False) -> list[Path]:
    """Canonicalize explicit inputs; do not discover symlinks or hidden directories."""
    unique: set[Path] = set()

    def add_file(path: Path, *, root: Path | None = None) -> None:
        try:
            if path.is_symlink() or not path.is_file():
                return
            if path.stat().st_size > MAX_FILE_BYTES:
                log.warning("skipping huge file (%s)", path)
                return
            candidate = path.resolve(strict=True)
            if root is None or candidate.is_relative_to(root):
                unique.add(candidate)
        except (OSError, RuntimeError):
            log.warning("cannot inspect file, skipping: %s", path)

    for raw in paths:
        path = Path(raw)
        try:
            if path.is_symlink():
                log.warning("symbolic link skipped: %s", path)
                continue
            if path.is_file():
                add_file(path)
                continue
            if not path.is_dir():
                log.warning("path not found, skipping: %s", path)
                continue
            root = path.resolve(strict=True)
            for directory, subdirs, files in os.walk(root, topdown=True, followlinks=False):
                current = Path(directory)
                # Prune before traversal, including out-of-root junctions.
                pool = []
                if recursive:
                    for name in subdirs:
                        child = current / name
                        if name.startswith(".") or name in IGNORED_DIRS or child.is_symlink():
                            continue
                        try:
                            if child.resolve(strict=True).is_relative_to(root):
                                pool.append(name)
                        except (OSError, RuntimeError):
                            continue
                subdirs[:] = pool
                for name in files:
                    if not name.startswith("."):
                        add_file(current / name, root=root)
        except (OSError, RuntimeError):
            log.warning("cannot inspect path, skipping: %s", path)
    return sorted(unique)
