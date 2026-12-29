"""Use independently labeled native text regions on two actual PDF pages."""
from __future__ import annotations

import hashlib
import json
import os
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from lightstack import cli
from lightstack.ingestion import pdf_layout_inspection as inspection

pytestmark = pytest.mark.skipif(os.name != "posix", reason="descriptor-safe local PDF capture")


def _authored_pdf(*, second_page_crop_right=520) -> bytes:
    """Write a deterministic PDF syntax fixture; no extraction API sets its labels."""
    # Intentionally author right before left, with duplicate "NET" across columns.
    baseline = b"""BT /F1 20 Tf 1 0 0 1 320 570 Tm (NET PAID) Tj ET
BT /F1 20 Tf 1 0 0 1 55 570 Tm (NET DUE) Tj ET
BT /F1 14 Tf 1 0 0 1 55 140 Tm (ROW 042) Tj ET
BT /F1 12 Tf 1 0 0 1 320 140 Tm (USD 867) Tj ET
"""
    parts = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 650] "
        b"/Resources << /Font << /F1 6 0 R >> >> /Contents 5 0 R >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 650] "
            f"/CropBox [20 40 {second_page_crop_right} 620] /Rotate 90 "
            "/Resources << /Font << /F1 6 0 R >> >> /Contents 5 0 R >>"
        ).encode("ascii"),
        b"<< /Length " + str(len(baseline)).encode("ascii") + b" >>\nstream\n" + baseline + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(parts, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets[1:]:
        out += f"{offset:010} 00000 n \n".encode("ascii")
    out += f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    return bytes(out)


# Ground truth authored independently of extraction: physical page and disjoint
# source-canvas regions, not exact font-dependent coordinates or engine order.
_EXPECTED_REGIONS = {
    (50, 560, 210, 596): "NETDUE",
    (310, 560, 480, 596): "NETPAID",
    (50, 130, 210, 160): "ROW042",
    (310, 130, 480, 160): "USD867",
}


@pytest.mark.parametrize(("page_number", "rotation", "page_box"), [
    (1, 0, [0, 0, 600, 650]), (2, 90, [20, 40, 520, 620]),
])
def test_native_canvas_locations_on_actual_two_column_pdf(tmp_path, monkeypatch, page_number, rotation, page_box):
    file = tmp_path / "authored.pdf"
    data = _authored_pdf()
    file.write_bytes(data)
    ocr = Mock(side_effect=AssertionError("native pages must not probe Tesseract"))
    monkeypatch.setattr(inspection.shutil, "which", ocr)

    result = inspection.inspect_pdf_layout(file, page_number, native_text_boxes=True)
    assert result["status"] == "native-observed"
    assert result["source_receipt"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert not result["ocr_attempted"]
    ocr.assert_not_called()
    layout = result["layout"]
    assert layout["method"] == "pdfium-native-character-canvas-v1"
    assert layout["physical_page"] == page_number
    assert layout["canvas"]["page_box"] == page_box
    assert layout["canvas"]["pdf_rotation"] == rotation
    assert "raster" not in layout

    matches = {region: [] for region in _EXPECTED_REGIONS}
    for c in layout["characters"]:
        x0, y0, x1, y1 = c["canvas_box"]
        owners = [r for r in matches if r[0] <= x0 < x1 <= r[2] and r[1] <= y0 < y1 <= r[3]]
        assert len(owners) == 1
        matches[owners[0]].append((x0, c["text"]))
    assert {r: "".join(c for _, c in sorted(letters)) for r, letters in matches.items()} == _EXPECTED_REGIONS
    ordinals = [c["engine_character"] for c in layout["characters"]]
    assert sorted(set(ordinals)) == ordinals
    assert layout["unlocated_character_count"] == 0
    assert (
        len(ordinals) + layout["excluded_generated_or_whitespace_count"]
        == layout["native_character_count"]
    )
    assert file.read_bytes() == data and list(tmp_path.iterdir()) == [file]


def test_cropped_outside_boxes_are_not_clipped_or_returned(tmp_path):
    file = tmp_path / "cropped.pdf"
    file.write_bytes(_authored_pdf(second_page_crop_right=215))
    layout = inspection.inspect_pdf_layout(file, 2, native_text_boxes=True)["layout"]
    assert layout["canvas"]["page_box"] == [20, 40, 215, 620]
    letters = layout["characters"]
    assert sorted(c["text"] for c in letters) == sorted("NETDUEROW042")
    # PDFium's character array can include off-crop content. The projection
    # excludes it instead of clipping or borrowing geometry for any visible text.
    assert all(c["canvas_box"][2] <= 215 for c in letters)
    assert layout["native_character_count"] == (
        len(letters) + layout["excluded_generated_or_whitespace_count"] + layout["unlocated_character_count"]
    )


def test_native_mode_has_explicit_limits_and_no_partial_timeout(tmp_path, monkeypatch):
    file = tmp_path / "authored.pdf"
    file.write_bytes(_authored_pdf())
    monkeypatch.setattr(inspection, "MAX_NATIVE_CHARACTERS", 8)
    omitted = inspection.inspect_pdf_layout(file, 1, native_text_boxes=True)
    assert omitted["status"] == "omitted" and omitted["reason"] == "native-layout-character-limit"
    assert omitted["layout"] is None
    monkeypatch.undo()

    clock = iter([100, 101, 105, 260])
    monkeypatch.setattr(inspection.time, "monotonic", lambda: next(clock))
    expired = inspection.inspect_pdf_layout(file, 1, native_text_boxes=True)
    assert expired["status"] == "omitted" and expired["reason"] == "time-limit"
    assert expired["layout"] is None and expired["ocr_attempted"] is False


def test_native_mode_via_cli_is_opt_in_and_no_service(tmp_path, monkeypatch):
    file = tmp_path / "authored.pdf"
    file.write_bytes(_authored_pdf())
    service = Mock(side_effect=AssertionError("no service construction"))
    monkeypatch.setattr(cli, "_service", service)
    args = ["inspect-pdf-layout", str(file), "2"]
    default = CliRunner().invoke(cli.app, args)
    assert default.exit_code == 0, default.output
    assert json.loads(default.output)["layout"] is None
    native = CliRunner().invoke(cli.app, [*args, "--native-text-boxes"])
    assert native.exit_code == 0, native.output
    assert json.loads(native.output)["layout"]["physical_page"] == 2
    service.assert_not_called()
