"""Parser-observed table header context, separate from original row evidence."""

from __future__ import annotations

import posixpath
import re
import zipfile
from dataclasses import dataclass
from typing import Literal

from lxml import etree

from ..provenance import normalize_locator

_MAX_TABLES = 128
_MAX_PART_BYTES = 512 * 1024
_MAX_WORKSHEET_XML_BYTES = 128 * 1024 * 1024
_MAX_LABEL_CHARS = 128
_MAX_CONTEXT_CHARS = 2048
_MAX_CONTEXT_COLUMNS = 64
_MAX_ROW = 50_000
_MAX_COL = 1024
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_TABLE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/table"
_RECT = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6}):([A-Z]{1,3})([1-9][0-9]{0,6})\Z")


def _labels(values: list[object], *, csv: bool = False) -> tuple[str, ...] | None:
    if not 1 <= len(values) <= _MAX_CONTEXT_COLUMNS:
        return None
    if any(
        not isinstance(value, str) or not value.strip() or len(value) > _MAX_LABEL_CHARS
        or any(ord(char) < 32 and char not in "\t\n\r" for char in value)
        for value in values
    ):
        return None
    if sum(len(value) + 1 for value in values) > _MAX_CONTEXT_CHARS:
        return None
    names = [value.strip().casefold() for value in values]
    if len(set(names)) != len(names):
        return None
    # CSV has no physical header marker. Under the documented first-record
    # header convention, permit only complete distinct textual labels; numeric
    # or empty records never manufacture a header.
    if csv and any(not any(char.isalpha() for char in value) for value in values):
        return None
    return tuple(values)


@dataclass(frozen=True, slots=True)
class TableHeaderContext:
    method: Literal["csv-first-record", "xlsx-declared-table"]
    sheet: str | None
    row: int
    start_col: int
    end_col: int
    labels: tuple[str, ...]

    @property
    def locator(self) -> dict:
        value = {
            "kind": "csv" if self.method == "csv-first-record" else "sheet",
            "start_row": self.row, "end_row": self.row,
            "start_col": self.start_col, "end_col": self.end_col,
        }
        if self.sheet is not None:
            value["sheet"] = self.sheet
        return normalize_locator(value) or {}

    @property
    def search_text(self) -> str:
        return "\n".join(self.labels)

    def metadata(self) -> dict:
        return {"method": self.method, "locator": self.locator, "labels": list(self.labels)}


@dataclass(frozen=True, slots=True)
class DeclaredTable:
    sheet: str
    header_row: int
    start_col: int
    end_col: int
    last_row: int
    data_end_row: int
    labels: tuple[str, ...]


def csv_first_record(values: list[object]) -> TableHeaderContext | None:
    labels = _labels(values, csv=True)
    if labels is None:
        return None
    return TableHeaderContext("csv-first-record", None, 1, 1, len(labels), labels)


def csv_row_header(
    header: TableHeaderContext | None, number: int, values: list[object],
) -> TableHeaderContext | None:
    if (
        header is not None and header.method == "csv-first-record" and number > 1
        and len(values) == len(header.labels) and any(value is not None and str(value).strip() for value in values)
    ):
        return header
    return None


def _column(value: str) -> int:
    result = 0
    for char in value:
        result = result * 26 + ord(char) - ord("A") + 1
    return result


def _part(archive: zipfile.ZipFile, name: str) -> etree._Element:
    info = archive.getinfo(name)
    if info.file_size > _MAX_PART_BYTES or info.flag_bits & 1:
        raise ValueError("unsupported table metadata part")
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
    with archive.open(info) as stream:
        data = stream.read(_MAX_PART_BYTES + 1)
    if len(data) > _MAX_PART_BYTES:
        raise ValueError("table metadata part exceeds bound")
    root = etree.fromstring(data, parser)
    if root.getroottree().docinfo.doctype:
        raise ValueError("table metadata contains unsupported declaration")
    return root


def _member_target(member: str, target: str) -> str:
    if not target or any(char in target for char in ("\\", "?", "#", "%", ":", "\x00")):
        raise ValueError("unsupported table relationship target")
    name = posixpath.normpath(
        target.removeprefix("/") if target.startswith("/") else posixpath.join(posixpath.dirname(member), target)
    )
    if name.startswith(("../", "/")) or name == "..":
        raise ValueError("table relationship leaves package")
    return name


def _table_ids(archive: zipfile.ZipFile, member: str) -> list[str]:
    ids = []
    container_seen = False
    info = archive.getinfo(member)
    if info.file_size > _MAX_WORKSHEET_XML_BYTES or info.flag_bits & 1:
        raise ValueError("unsupported worksheet metadata source")
    with archive.open(info) as stream:
        # Stream a real worksheet rather than materializing another full XML
        # tree next to the existing read-only workbook reader.
        context = etree.iterparse(
            stream, events=("end",), resolve_entities=False, no_network=True,
            load_dtd=False, huge_tree=False,
        )
        for _, element in context:
            parent = element.getparent()
            if element.tag == _NS + "tablePart":
                grandparent = parent.getparent() if parent is not None else None
                if (
                    parent is None or parent.tag != _NS + "tableParts"
                    or grandparent is None or grandparent.tag != _NS + "worksheet"
                    or grandparent.getparent() is not None or container_seen
                ):
                    raise ValueError("misplaced worksheet table reference")
                value = element.get(_RID)
                if not value or value in ids or len(ids) >= _MAX_TABLES:
                    raise ValueError("invalid or excessive worksheet table references")
                ids.append(value)
            elif element.tag == _NS + "tableParts":
                if (
                    parent is None or parent.tag != _NS + "worksheet" or parent.getparent() is not None
                    or container_seen or not ids or element.get("count") != str(len(ids))
                ):
                    raise ValueError("invalid worksheet tableParts declaration")
                container_seen = True
            elif parent is not None and parent.tag == _NS + "tableParts":
                raise ValueError("unsupported tableParts content")
            element.clear()
            if parent is not None:
                while element.getprevious() is not None:
                    del parent[0]
        if context.root.tag != _NS + "worksheet" or context.root.getroottree().docinfo.doctype:
            raise ValueError("invalid worksheet XML")
    return ids


def _table(root, sheet: str) -> DeclaredTable | None:
    if root.tag != _NS + "table" or root.get("headerRowCount", "1") != "1":
        return None
    match = _RECT.fullmatch(root.get("ref", ""))
    if not match:
        return None
    c1, r1, c2, r2 = _column(match[1]), int(match[2]), _column(match[3]), int(match[4])
    if not (1 <= c1 <= c2 <= _MAX_COL and 1 <= r1 < r2 <= _MAX_ROW):
        return None
    totals = root.get("totalsRowCount", "1" if root.get("totalsRowShown") in {"1", "true"} else "0")
    if totals not in {"0", "1"}:
        return None
    end_data = r2 - int(totals)
    if end_data <= r1:
        return None
    columns = root.find(_NS + "tableColumns")
    if columns is None:
        return None
    labels = _labels([column.get("name") for column in columns.findall(_NS + "tableColumn")])
    if labels is None or len(labels) != c2 - c1 + 1:
        return None
    if columns.get("count") != str(len(labels)):
        return None
    # The label of the sheet itself must have a valid precise locator.
    header = TableHeaderContext("xlsx-declared-table", sheet, r1, c1, c2, labels)
    if not header.locator:
        return None
    return DeclaredTable(sheet, r1, c1, c2, r2, end_data, labels)


def _overlap(left: DeclaredTable, right: DeclaredTable) -> bool:
    return (
        max(left.header_row, right.header_row) <= min(left.last_row, right.last_row)
        and max(left.start_col, right.start_col) <= min(left.end_col, right.end_col)
    )


def xlsx_declared_tables(
    archive: zipfile.ZipFile, worksheet_member: str, sheet: str,
) -> tuple[DeclaredTable, ...]:
    """Use the same openpyxl archive; no external target or guessed header."""
    try:
        member = worksheet_member.removeprefix("/")
        names = archive.namelist()
        if len(names) > 10_000 or len(names) != len(set(names)) or member not in names:
            return ()
        relpart = posixpath.join(posixpath.dirname(member), "_rels", posixpath.basename(member) + ".rels")
        if relpart not in names:
            return ()
        relationships = _part(archive, relpart)
        if relationships.tag != _RELS + "Relationships":
            return ()
        ids = _table_ids(archive, member)
        targets = {}
        for relation in relationships.findall(_RELS + "Relationship"):
            if relation.get("Type") != _TABLE_REL:
                continue
            key = relation.get("Id")
            if not key or key in targets or relation.get("TargetMode", "Internal") != "Internal":
                return ()
            targets[key] = _member_target(member, relation.get("Target", ""))
        tables = []
        for key in ids:
            if key not in targets:
                return ()
            item = _table(_part(archive, targets[key]), sheet)
            if item is None:
                return ()
            tables.append(item)
        if any(_overlap(left, right) for i, left in enumerate(tables) for right in tables[i + 1:]):
            return ()
        return tuple(tables)
    except (OSError, KeyError, ValueError, RuntimeError, zipfile.BadZipFile, etree.XMLSyntaxError):
        # Enhancement only; preserve the existing raw-row parse without
        # guessing metadata or converting a missing header into a claim.
        return ()


def bind_xlsx_header(table: DeclaredTable, number: int, values: list[object]) -> TableHeaderContext | None:
    """Verify declared tableColumn labels against actual cached header cells."""
    if number != table.header_row or len(values) < table.end_col:
        return None
    actual = _labels(values[table.start_col - 1:table.end_col])
    if actual != table.labels:
        return None
    return TableHeaderContext(
        "xlsx-declared-table", table.sheet, table.header_row, table.start_col, table.end_col, actual,
    )


def xlsx_row_header(
    tables: tuple[DeclaredTable, ...], headers: dict[DeclaredTable, TableHeaderContext],
    number: int, values: list[object],
) -> TableHeaderContext | None:
    """Only one observed table may describe a complete raw row; mixed rows stay plain."""
    matches = []
    for table in tables:
        if not table.header_row < number <= table.data_end_row or table not in headers:
            continue
        if len(values) < table.end_col:
            continue
        inside = values[table.start_col - 1:table.end_col]
        outside = values[:table.start_col - 1] + values[table.end_col:]
        if not any(value is not None and str(value).strip() for value in inside):
            continue
        if any(value is not None and str(value).strip() for value in outside):
            continue
        matches.append(headers[table])
    return matches[0] if len(matches) == 1 else None
