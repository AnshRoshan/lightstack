import json

from lightstack.provenance import format_locator, locator_from_meta, normalize_locator
from lightstack.types import Citation, Document, RetrievedItem


def test_source_locations_are_optional_and_exact():
    assert Document("id", "path", "title", "text").segments == []
    assert RetrievedItem().locator is None
    assert Citation("S1", "path", "title", "snippet").locator is None
    page = {"kind": "page", "page": 2}
    result = normalize_locator(page)
    assert result == page and result is not page
    assert format_locator(page) == "Page 2"
    assert normalize_locator({"kind": "page", "page": True}) is None
    assert normalize_locator({"kind": "page", "page": 0}) is None
    assert normalize_locator({"kind": "page", "page": 2, "source": "invented"}) is None
    assert normalize_locator({"kind": "section", "section": "x\n"}) is None
    assert format_locator({"kind": "slide", "slide": 4}) == "Slide 4"


def test_cell_provenance_is_inclusive_and_does_not_infer_missing_fields():
    sheet = {"kind": "sheet", "sheet": "Revenue", "start_row": 2, "end_row": 20, "start_col": 26, "end_col": 28}
    assert locator_from_meta(json.dumps({"locator": sheet})) == sheet
    assert format_locator(sheet) == "Sheet Revenue!Z2:AB20"
    assert normalize_locator({**sheet, "end_col": 1}) is None
    assert normalize_locator({**sheet, "end_row": True}) is None
    assert locator_from_meta('{"unrelated": "old"}') is None
    assert locator_from_meta("invalid-json") is None
    csv = {k: v for k, v in sheet.items() if k != "sheet"}
    csv["kind"] = "csv"
    assert format_locator(csv) == "CSV records 2-20 (Z2:AB20)"
