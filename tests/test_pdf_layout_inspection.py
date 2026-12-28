"""Local-only explicit page inspection; no index or provider construction."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from unittest.mock import Mock

import pytest
from test_selective_pdf_ocr import mixed_pdf
from typer.testing import CliRunner

from lightstack.ingestion import pdf_layout_inspection as inspection
from lightstack.ingestion.pdf_ocr import OcrOptions

pytestmark = pytest.mark.skipif(os.name != "posix", reason="descriptor-safe local PDF capture")


def test_real_local_layout_explicit_page_and_native_no_probe(tmp_path, monkeypatch):
    file = tmp_path / "mixed.pdf"
    data = mixed_pdf()
    file.write_bytes(data)
    run = inspection.pdf_ocr._run
    calls = []

    def spy(*args):
        calls.append(args)
        return run(*args)

    monkeypatch.setattr(inspection.pdf_ocr, "_run", spy)
    native = inspection.inspect_pdf_layout(file, 1)
    assert native["status"] == "native-text-present" and native["layout"] is None
    assert not calls and not native["ocr_attempted"]
    scan = inspection.inspect_pdf_layout(file, 2)
    if scan["reason"] == "local-artifact-unavailable":
        pytest.skip("local English Tesseract artifact unavailable")
    assert scan["status"] == "recognized" and scan["ocr_attempted"]
    assert scan["source_receipt"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert scan["layout"]["physical_page"] == 2
    assert " ".join(w["text"] for w in scan["layout"]["words"]) == "SCANNED INVOICE 4821"
    assert len(calls) == 2 and calls[-1][0][-1] == "tsv"
    assert calls[-1][1].startswith(b"P5\n")
    blank = inspection.inspect_pdf_layout(file, 3)
    assert blank["status"] == "no-recognized-words" and blank["layout"]["words"] == []
    assert file.read_bytes() == data and list(tmp_path.iterdir()) == [file]


def test_bounded_omit_missing_or_pixel_limit(tmp_path, monkeypatch):
    file = tmp_path / "mixed.pdf"
    file.write_bytes(mixed_pdf())
    probe = Mock(return_value=None)
    monkeypatch.setattr(inspection.shutil, "which", probe)
    small = inspection.inspect_pdf_layout(file, 2, options=OcrOptions(max_pixels=1))
    assert small["reason"] == "pixel-limit" and not small["ocr_attempted"]
    probe.assert_not_called()
    unavailable = inspection.inspect_pdf_layout(file, 2)
    assert unavailable["reason"] == "local-artifact-unavailable"
    assert unavailable["layout"] is None and not unavailable["ocr_attempted"]


def test_malformed_tsv_is_failed_not_best_effort(tmp_path, monkeypatch):
    file = tmp_path / "mixed.pdf"
    file.write_bytes(mixed_pdf())
    monkeypatch.setattr(inspection.shutil, "which", lambda _: "/local/tesseract")
    run = Mock(side_effect=[
        subprocess.CompletedProcess([], 0, b"eng\n"),
        subprocess.CompletedProcess([], 0, b"fake TSV"),
    ])
    monkeypatch.setattr(inspection.pdf_ocr, "_run", run)
    result = inspection.inspect_pdf_layout(file, 2)
    assert result["status"] == "failed" and result["reason"] == "invalid-tsv"
    assert result["layout"] is None and result["ocr_attempted"]
    assert run.call_count == 2


def test_explicit_path_and_page_gate(tmp_path):
    file = tmp_path / "mixed.pdf"
    file.write_bytes(mixed_pdf())
    link = tmp_path / "alias.pdf"
    link.symlink_to(file)
    for path, number in ((link, 1), (file, True), (file, 4), (file, 0)):
        with pytest.raises(inspection.LayoutInspectionError):
            inspection.inspect_pdf_layout(path, number)


def test_cli_uses_only_explicit_local_snapshot(tmp_path, monkeypatch):
    from lightstack import cli

    file = tmp_path / "mixed.pdf"
    file.write_bytes(mixed_pdf())
    reject = Mock(side_effect=AssertionError("no service construction"))
    monkeypatch.setattr(cli, "_service", reject)
    result = CliRunner().invoke(cli.app, ["inspect-pdf-layout", str(file), "1"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "native-text-present"
    reject.assert_not_called()
