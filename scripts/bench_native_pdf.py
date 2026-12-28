"""Reproducible local native PDF text-ingestion microbenchmark.

Default: create a fictional PDF in an owned temporary directory, then run
parse_file in a fresh Python process. --memory uses the same native parser on
in-memory PDF bytes (useful for a read-only benchmark environment). No OCR,
provider or model is invoked. Results are synthetic, not a production SLA.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace


def synthetic_pdf(pages: int, lines: int) -> bytes:
    """A real, deterministic text-layer PDF with unique page and row markers."""
    if not 1 <= pages <= 2000 or not 1 <= lines <= 45:
        raise ValueError("pages must be 1-2000 and lines must be 1-45")
    font = 3 + 2 * pages
    kids = " ".join(f"{3 + i} 0 R" for i in range(pages))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>".encode("ascii"),
    ]
    for i in range(pages):
        stream = 3 + pages + i
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
                f" /Resources << /Font << /F1 {font} 0 R >> >> /Contents {stream} 0 R >>"
            ).encode("ascii")
        )
    for page in range(1, pages + 1):
        content = ["BT /F1 10 Tf 14 TL 40 750 Td"]
        for row in range(1, lines + 1):
            text = (
                f"PAGE{page:04d} ITEM{row:02d} Fictional evidence entry; "
                f"reference {(page * 97 + row * 31) % 100000:05d} and notes."
            )
            content.append(f"({text}) Tj T*")
        content.append("ET")
        body = "\n".join(content).encode("ascii")
        objects.append(
            f"<< /Length {len(body)} >>\nstream\n".encode("ascii") + body + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(output)


def peak_rss_mib() -> float | None:
    """Process high-water RSS, not live retained memory; unavailable on Windows."""
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


class _MemoryPDF(io.BytesIO):
    name = "synthetic-native.pdf"
    stem = "synthetic-native"

    def stat(self):
        return SimpleNamespace(st_size=self.getbuffer().nbytes)

    def __str__(self) -> str:
        return self.name


def benchmark(
    pages: int, lines: int, *, path: Path | None = None, memory: bytes | None = None
) -> dict:
    from lightstack.ingestion.parsers import _parse_pdf, parse_file

    if (path is None) == (memory is None):
        raise ValueError("choose exactly one fixture source")
    if memory is not None:
        source = _MemoryPDF(memory)
        fixture_bytes = len(memory)
    else:
        fixture_bytes = path.stat().st_size
    baseline = peak_rss_mib()
    start = time.perf_counter()
    if memory is not None:
        # Native parser seam: same PDFium extraction, not path-level dispatch.
        doc = _parse_pdf(source)
    else:
        doc = parse_file(path)
    elapsed = time.perf_counter() - start
    peak = peak_rss_mib()
    if doc.metadata["page_count"] != pages or doc.metadata["textless_pages"]:
        raise RuntimeError("fixture page count or native extraction was incomplete")
    if len(doc.segments) != pages:
        raise RuntimeError("expected one observed text segment per physical page")
    for i, segment in enumerate(doc.segments, 1):
        if segment.locator != {"kind": "page", "page": i}:
            raise RuntimeError("physical page locator drift")
        if f"PAGE{i:04d} ITEM01" not in segment.text or f"PAGE{i:04d} ITEM{lines:02d}" not in segment.text:
            raise RuntimeError("expected native text from every fixture page")
    extracted = sum(len(segment.text) for segment in doc.segments)
    return {
        "mode": "native-parser-in-memory" if memory is not None else "parse-file",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count_visible": os.cpu_count(),
        "pdfium_package": importlib.metadata.version("pypdfium2"),
        "pages": pages,
        "lines_per_page": lines,
        "fixture_bytes": fixture_bytes,
        "extracted_characters": extracted,
        "segments": len(doc.segments),
        "wall_seconds": round(elapsed, 4),
        "pages_per_second": round(pages / elapsed, 2),
        "peak_rss_baseline_mib": round(baseline, 2) if baseline is not None else None,
        "peak_rss_mib": round(peak, 2) if peak is not None else None,
        "peak_rss_increase_mib": (
            round(max(0, peak - baseline), 2)
            if peak is not None and baseline is not None
            else None
        ),
        "physical_locator_sequence_verified": True,
        "ocr_performed": doc.metadata["ocr_performed"],
        "provider_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=1000)
    parser.add_argument("--lines", type=int, default=28)
    parser.add_argument("--memory", action="store_true", help="use a read-only in-memory fixture")
    parser.add_argument("--parse-fixture", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.parse_fixture:
        result = benchmark(args.pages, args.lines, path=args.parse_fixture)
    elif args.memory:
        result = benchmark(args.pages, args.lines, memory=synthetic_pdf(args.pages, args.lines))
    else:
        with tempfile.TemporaryDirectory(prefix="lightstack-pdf-bench-") as directory:
            path = Path(directory) / "synthetic.pdf"
            path.write_bytes(synthetic_pdf(args.pages, args.lines))
            child = subprocess.run(  # noqa: S603 - fixed Python executable and owned synthetic fixture, no shell
                [sys.executable, "-B", str(Path(__file__).resolve()), "--pages", str(args.pages),
                 "--lines", str(args.lines), "--parse-fixture", str(path)],
                check=True,
                capture_output=True,
                text=True,
            )
            result = json.loads(child.stdout)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
