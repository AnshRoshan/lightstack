"""Exact arithmetic on explicitly selected, immutable local table snapshots.

The API accepts owner-selected file paths only; it is not a model/agent tool.
CSV coordinates are logical one-based records. XLSX uses explicit sheet/cell
coordinates. No model, formula engine, external links, or index is consulted.
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import stat
import zipfile
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from .errors import LightStackError

MAX_TABLE_BYTES = 8 * 1024 * 1024
MAX_XLSX_EXPANSION = 32 * 1024 * 1024
MAX_XLSX_MEMBERS = 256
MAX_ROWS = 10_001
MAX_COLUMNS = 128
MAX_CELLS = 250_000
_XLSX_MAX_ROW = 1_048_576
_XLSX_MAX_COLUMN = 16_384
_MAX_TOKEN = 128
_PLAIN_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_XML_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_NUMBER_STYLE = re.compile(r"(?:#,##)?0(?:\.[0#]+)?")
_COORD = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})")
_UNIT_HEADERS = frozenset({
    "unit", "units", "unitofmeasure", "measurementunit", "uom", "currency", "currencycode",
})
_UNKNOWN_LABELS = frozenset({"unknown", "none", "null", "na", "n/a", "other", "mixed", "various"})
# Deliberately bounded supported currency labels. No FX or inferred units.
_CURRENCIES = frozenset("USD EUR GBP INR JPY CAD AUD CHF CNY HKD SGD NZD SEK NOK DKK PLN CZK BRL MXN ZAR AED SAR KRW TWD THB IDR MYR PHP VND ILS TRY".split())
_OPERATIONS = frozenset({"COUNT", "SUM", "MIN", "MAX", "AVG"})
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


class TableError(LightStackError):
    pass


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _snapshot(file: str | Path) -> tuple[Path, bytes]:
    path = Path(file)
    if path.suffix.lower() not in {".csv", ".xlsx"}:
        raise TableError("table input must be a CSV or XLSX file")
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise TableError("table input must be a regular file, not a symlink or device")
        if before.st_size > MAX_TABLE_BYTES:
            raise TableError("table input exceeds the snapshot size limit")
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or _signature(before) != _signature(opened):
                raise TableError("table input changed while opening; retry")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(MAX_TABLE_BYTES + 1)
            after = os.fstat(fd)
        finally:
            os.close(fd)
        if len(data) > MAX_TABLE_BYTES:
            raise TableError("table input exceeds the snapshot size limit")
        if _signature(opened) != _signature(after) or len(data) != after.st_size:
            raise TableError("table input changed while reading; retry")
    except (OSError, ValueError):
        raise TableError("table input could not be read") from None
    return path, data


def _coordinate(value: str) -> tuple[int, int]:
    match = _COORD.fullmatch(value)
    if not match:
        raise TableError("invalid cell range; use A1:D20 notation")
    col = 0
    for char in match[1]:
        col = col * 26 + ord(char) - ord("A") + 1
    return int(match[2]), col


def _column_letter(index: int) -> str:
    chars = []
    while index:
        index, rem = divmod(index - 1, 26)
        chars.append(chr(65 + rem))
    return "".join(reversed(chars))


def _rect(cell_range: str) -> tuple[int, int, int, int]:
    cells = cell_range.split(":")
    if len(cells) != 2:
        raise TableError("explicit range must contain a header and data rows")
    r1, c1 = _coordinate(cells[0])
    r2, c2 = _coordinate(cells[1])
    if r2 < r1 or c2 < c1:
        raise TableError("invalid reversed cell range")
    if r2 > MAX_ROWS or c2 > MAX_COLUMNS or (r2-r1+1)*(c2-c1+1) > MAX_CELLS:
        raise TableError("cell range exceeds supported row, column or cell limits")
    return r1, c1, r2, c2


def _select_column(headers: list[str], column: str) -> int:
    keys = [header.strip().casefold() for header in headers]
    if any(not key for key in keys) or len(keys) != len(set(keys)):
        raise TableError("table headers are missing or ambiguous")
    if column not in headers:
        raise TableError("column must exactly match an existing header")
    return headers.index(column)


def _unit_column(headers: list[str], chosen: int) -> int | None:
    matches = [
        i for i, header in enumerate(headers)
        if i != chosen and re.sub(r"[^a-z]", "", header.casefold()) in _UNIT_HEADERS
    ]
    if len(matches) > 1:
        raise TableError("multiple unit or currency columns make the selection ambiguous")
    return matches[0] if matches else None


def _record_unit(previous: str | None, value: object, header: str) -> str:
    # This is an explicitly declared literal label, not unit inference or a
    # conversion framework. Missing labels, placeholders and variations fail.
    if (
        not isinstance(value, str) or len(value) > 32
        or value.casefold() in _UNKNOWN_LABELS
        or re.fullmatch(r"[A-Za-z][A-Za-z0-9 ./^_-]*", value) is None
        or value.strip() != value
    ):
        raise TableError("numeric rows have missing or unknown unit/currency labels")
    if re.sub(r"[^a-z]", "", header.casefold()) in {"currency", "currencycode"} and value not in _CURRENCIES:
        raise TableError("numeric rows have unsupported currency labels")
    if previous is not None and value != previous:
        raise TableError("numeric rows contain mixed unit/currency labels")
    return value


def _unit_identity(
    headers: list[str], index: int | None, start: int, row: int, value: str | None,
    numbers: list[tuple[int, Decimal]],
) -> dict | None:
    if index is None or value is None:
        return None
    letter = _column_letter(start+index)
    return {
        "column": headers[index], "header_cell": f"{letter}{row}", "label": value,
        "participating_ranges": _participating_ranges(numbers, letter),
    }


def _decimal(value: str, *, raw_xlsx: bool = False) -> Decimal:
    pattern = _XML_DECIMAL if raw_xlsx else _PLAIN_DECIMAL
    if len(value) > _MAX_TOKEN or pattern.fullmatch(value) is None:
        raise TableError("column contains non-numeric, ambiguous or unit-bearing values")
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        raise TableError("column contains invalid decimal values") from None
    if not parsed.is_finite() or len(parsed.as_tuple().digits) > 64 or abs(parsed.as_tuple().exponent) > 64:
        raise TableError("decimal precision or scale exceeds supported limits")
    return parsed


def _csv(data: bytes, column: str, cell_range: str | None) -> tuple[tuple[int, int, int, int], int, list, dict | None]:
    try:
        content = data.decode("utf-8-sig")
        if any((ord(c) < 32 and c not in "\t\r\n") or 127 <= ord(c) <= 159 for c in content):
            raise TableError("CSV contains unsupported control data")
        rows = []
        width = 0
        for row in csv.reader(io.StringIO(content, newline=""), strict=True):
            if not rows:
                width = len(row)
                if not 1 <= width <= MAX_COLUMNS:
                    raise TableError("CSV has invalid or excessive column count")
            if len(row) != width:
                raise TableError("CSV has inconsistent row widths")
            rows.append(row)
            if len(rows) > MAX_ROWS or len(rows)*width > MAX_CELLS:
                raise TableError("CSV exceeds supported row or cell limits")
    except (UnicodeError, csv.Error):
        raise TableError("CSV must be completely readable as UTF-8 records") from None
    if not rows:
        raise TableError("table is empty")
    rect = _rect(cell_range) if cell_range else (1, 1, len(rows), width)
    r1, c1, r2, c2 = rect
    if r2 > len(rows) or c2 > width:
        raise TableError("explicit CSV range extends beyond existing records")
    headers = rows[r1-1][c1-1:c2]
    offset = _select_column(headers, column)
    chosen = c1 + offset
    unit_index = _unit_column(headers, offset)
    unit = None
    numbers = []
    for row in range(r1+1, r2+1):
        raw = rows[row-1][chosen-1]
        if raw.strip():
            if unit_index is not None:
                unit = _record_unit(unit, rows[row-1][c1-1+unit_index], headers[unit_index])
            numbers.append((row, _decimal(raw)))
    return rect, chosen, numbers, _unit_identity(headers, unit_index, c1, r1, unit, numbers)


def _check_archive(data: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if (
            len(entries) > MAX_XLSX_MEMBERS
            or sum(entry.file_size for entry in entries) > MAX_XLSX_EXPANSION
            or len(entries) != len({entry.filename for entry in entries})
        ):
            raise TableError("XLSX exceeds archive limits or has duplicate members")
        # Reject DTD/entity declarations before openpyxl or ElementTree parses
        # any XML. Only conventional UTF-8 XML is supported by this stat tool.
        for entry in entries:
            if entry.is_dir():
                continue
            if not entry.filename.lower().endswith((".xml", ".rels")):
                raise TableError("XLSX contains unsupported non-XML members")
            raw = archive.read(entry)
            decoded = raw.decode("utf-8-sig", errors="strict")
            declaration = re.match(r"<\?xml\s+[^?]*encoding\s*=\s*(['\"])([^'\"]+)\1", decoded, re.I)
            if (
                "\x00" in decoded or "<!DOCTYPE" in decoded.upper() or "<!ENTITY" in decoded.upper()
                or (declaration and declaration[2].lower() not in {"utf-8", "utf8", "us-ascii"})
            ):
                raise TableError("XLSX XML contains unsupported declarations")


def _formula_scope(
    formula: ElementTree.Element, row: int, col: int,
    selection: tuple[int, int, int, int],
    shared: dict[int, tuple[int, int, int, int]],
) -> None:
    """Reject formula-derived outputs anywhere in the selected rectangle."""
    kind = formula.get("t", "normal")
    reference = formula.get("ref")
    shared_id = formula.get("si")
    r1, c1, r2, c2 = selection
    if r1 <= row <= r2 and c1 <= col <= c2:
        raise TableError("selected XLSX cells contain an unsupported formula")
    if kind == "normal" and reference is None and shared_id is None:
        return
    if kind == "shared":
        if (
            not shared_id or not re.fullmatch(r"0|[1-9][0-9]{0,9}", shared_id)
            or int(shared_id) > 4_294_967_295
        ):
            raise TableError("worksheet formula has an invalid shared identity")
        identity = int(shared_id)
        if reference is None:
            master = shared.get(identity)
            if master is None or not (master[0] <= row <= master[2] and master[1] <= col <= master[3]):
                raise TableError("worksheet formula has an unverified shared range")
            return
        if identity in shared:
            raise TableError("worksheet formula has a duplicate shared range")
    elif kind not in {"array", "dataTable"} or shared_id is not None:
        raise TableError("worksheet formula has unsupported range metadata")

    # Unlike a user-selected arithmetic rectangle, a declared footprint can
    # span the full worksheet. Check its coordinates without enumerating it.
    try:
        parts = reference.split(":") if reference is not None else []
        if len(parts) not in {1, 2}:
            raise ValueError
        fr1, fc1 = _coordinate(parts[0])
        fr2, fc2 = _coordinate(parts[-1])
    except (TableError, ValueError):
        raise TableError("worksheet formula range is missing or invalid") from None
    if not (fr1 <= row <= fr2 <= _XLSX_MAX_ROW and fc1 <= col <= fc2 <= _XLSX_MAX_COLUMN):
        raise TableError("worksheet formula range does not bound its origin within the worksheet")
    if max(fr1, r1) <= min(fr2, r2) and max(fc1, c1) <= min(fc2, c2):
        raise TableError("selected XLSX cells intersect a declared formula range")
    if kind == "shared":
        shared[identity] = fr1, fc1, fr2, fc2


def _raw_cells(data: bytes, member: str, rect: tuple[int, int, int, int]) -> dict[tuple[int, int], str | None]:
    """Read the original numeric XML spelling; openpyxl may otherwise round floats."""
    r1, c1, r2, c2 = rect
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = ElementTree.fromstring(archive.read(member))  # noqa: S314 - bounded, preflighted XML
    if root.tag != _NS + "worksheet":
        raise TableError("unsupported worksheet format")
    for merge in root.iter(_NS+"mergeCell"):
        mr1, mc1, mr2, mc2 = _rect(merge.get("ref", ""))
        if max(mr1, r1) <= min(mr2, r2) and max(mc1, c1) <= min(mc2, c2):
            raise TableError("selected XLSX cells intersect a merged range")
    for col in root.iter(_NS+"col"):
        if col.get("hidden") in {"1", "true"}:
            if max(int(col.get("min", "0")), c1) <= min(int(col.get("max", "0")), c2):
                raise TableError("selected XLSX cells intersect a hidden column")
    raw = {}
    shared_formula_ranges: dict[int, tuple[int, int, int, int]] = {}
    prior_row = 0
    for row in root.iter(_NS+"row"):
        row_number = row.get("r", "")
        if not re.fullmatch(r"[1-9][0-9]{0,6}", row_number):
            raise TableError("worksheet row identities are missing or invalid")
        row_number = int(row_number)
        if row_number <= prior_row:
            raise TableError("worksheet contains duplicate or unordered row identities")
        prior_row = row_number
        if r1 <= row_number <= r2 and row.get("hidden") in {"1", "true"}:
            raise TableError("selected XLSX cells intersect a hidden row")
        prior_col = 0
        for cell in row.findall(_NS+"c"):
            row_id, col = _coordinate(cell.get("r", ""))
            if row_id != row_number or col <= prior_col:
                raise TableError("worksheet contains invalid cell identities")
            prior_col = col
            formulas = cell.findall(_NS+"f")
            if len(formulas) > 1:
                raise TableError("worksheet cell contains duplicate formula declarations")
            if formulas:
                _formula_scope(formulas[0], row_id, col, rect, shared_formula_ranges)
            if r1 <= row_id <= r2 and c1 <= col <= c2 and cell.get("t", "n") == "n":
                raw[row_id, col] = cell.findtext(_NS+"v")
    return raw


def _xlsx(data: bytes, column: str, sheet_name: str, cell_range: str) -> tuple[tuple[int, int, int, int], int, list, dict | None]:
    from openpyxl import load_workbook

    rect = _rect(cell_range)
    r1, c1, r2, c2 = rect
    _check_archive(data)
    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=False, keep_links=False)
    try:
        if sheet_name not in workbook.sheetnames:
            raise TableError("worksheet must exactly match an existing name")
        sheet = workbook[sheet_name]
        # ReadOnlyWorksheet's lock-pinned reader exposes the exact archive path
        # for the sheet selected by the workbook's relationship mapping.
        raw = _raw_cells(data, sheet._worksheet_path, rect)
        rows = iter(sheet.iter_rows(min_row=r1, min_col=c1, max_row=r2, max_col=c2))
        headers = [cell.value for cell in next(rows, ())]
        if not headers or any(not isinstance(v, str) for v in headers):
            raise TableError("selected XLSX header row must contain text headers")
        offset = _select_column(headers, column)
        chosen = c1 + offset
        unit_index = _unit_column(headers, offset)
        unit = None
        numbers = []
        for row_num, cells in enumerate(rows, start=r1+1):
            cell = cells[chosen-c1]
            lexical = raw.get((row_num, chosen))
            if cell.value is None:
                if lexical is not None:
                    raise TableError("worksheet cell representation is inconsistent")
                continue
            if cell.data_type != "n" or lexical is None or isinstance(cell.value, bool):
                raise TableError("selected XLSX column contains unsupported non-numeric cells")
            fmt = cell.number_format
            if fmt != "General" and not _NUMBER_STYLE.fullmatch(fmt):
                raise TableError("selected XLSX column has unsupported or mixed number formats/units")
            if unit_index is not None:
                unit = _record_unit(unit, cells[unit_index].value, headers[unit_index])
            numbers.append((row_num, _decimal(lexical, raw_xlsx=True)))
    finally:
        workbook.close()
    return rect, chosen, numbers, _unit_identity(headers, unit_index, c1, r1, unit, numbers)


def _exact_value(value: Fraction) -> tuple[str, str]:
    """Render terminating fractions exactly, never silently round a repeating mean."""
    denominator = value.denominator
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        return f"{value.numerator}/{value.denominator}", "rational"
    scale = max(twos, fives)
    digits = str(abs(value.numerator) * 2**(scale-twos) * 5**(scale-fives))
    if scale:
        digits = digits.zfill(scale+1)
        digits = digits[:-scale] + "." + digits[-scale:]
    return ("-" if value < 0 else "") + digits, "decimal"


def _participating_ranges(numbers: list, column: str) -> list[str]:
    ranges = []
    for row, _ in numbers:
        if ranges and row == ranges[-1][1] + 1:
            ranges[-1][1] = row
        else:
            ranges.append([row, row])
    return [
        f"{column}{start}" if start == end else f"{column}{start}:{column}{end}"
        for start, end in ranges
    ]


def table_stat(
    file: str | Path, *, column: str, operation: str, sheet: str | None = None,
    cell_range: str | None = None,
) -> dict[str, Any]:
    """Aggregate one explicitly named numeric column from an immutable snapshot.

    Blanks are missing, not zero. COUNT counts validated numeric cells. CSV
    defaults to the complete rectangle; XLSX requires sheet and rectangle.
    Results preserve the exact header and participating cell ranges.
    Declared units are inspected within the selected rectangle only. A null
    declaration means no explicit unit was captured, not a claim of unitlessness.
    """
    if not isinstance(operation, str) or operation.upper() not in _OPERATIONS:
        raise TableError("operation must be COUNT, SUM, MIN, MAX or AVG")
    operation = operation.upper()
    if not isinstance(column, str) or not column or len(column) > 256:
        raise TableError("an exact column header is required")
    path, data = _snapshot(file)
    return table_stat_bytes(path, data, column=column, operation=operation, sheet=sheet, cell_range=cell_range)


def table_stat_bytes(
    source: str | Path, data: bytes, *, column: str, operation: str, sheet: str | None = None,
    cell_range: str | None = None,
) -> dict[str, Any]:
    """Compute from supplied immutable bytes; source is a display label only."""
    if not isinstance(operation, str) or operation.upper() not in _OPERATIONS:
        raise TableError("operation must be COUNT, SUM, MIN, MAX or AVG")
    operation = operation.upper()
    if not isinstance(column, str) or not column or len(column) > 256:
        raise TableError("an exact column header is required")
    path = Path(source)
    if path.suffix.lower() not in {".csv", ".xlsx"}:
        raise TableError("table input must be a CSV or XLSX file")
    if type(data) is not bytes or len(data) > MAX_TABLE_BYTES:
        raise TableError("table input exceeds the immutable snapshot size or type limit")
    try:
        if path.suffix.lower() == ".csv":
            if sheet is not None:
                raise TableError("CSV files do not have worksheets")
            rect, chosen, numbers, unit = _csv(data, column, cell_range)
        else:
            if not sheet or not cell_range:
                raise TableError("XLSX requires an exact worksheet and explicit cell range")
            rect, chosen, numbers, unit = _xlsx(data, column, sheet, cell_range)
    except TableError:
        raise
    except Exception:
        raise TableError("table could not be parsed completely and safely") from None
    if not numbers and operation != "COUNT":
        raise TableError("selected column has no numeric data")
    values = [Fraction(amount) for _, amount in numbers]
    if operation == "COUNT":
        result = Fraction(len(values))
    elif operation == "SUM":
        result = sum(values, Fraction())
    elif operation == "MIN":
        result = min(values)
    elif operation == "MAX":
        result = max(values)
    else:
        result = sum(values, Fraction()) / len(values)
    value, value_kind = _exact_value(result)
    r1, c1, r2, c2 = rect
    letter = _column_letter(chosen)
    return {
        "source": {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)},
        "sheet": sheet,
        "table_range": f"{_column_letter(c1)}{r1}:{_column_letter(c2)}{r2}",
        "column": column,
        "declared_unit": unit,
        "unit_scope": "selected_rectangle_only",
        "header_cell": f"{letter}{r1}",
        "participating_ranges": _participating_ranges(numbers, letter),
        "row_count": r2-r1,
        "numeric_count": len(numbers),
        "blank_count": r2-r1-len(numbers),
        "operation": operation,
        "value": value,
        "value_kind": value_kind,
    }
