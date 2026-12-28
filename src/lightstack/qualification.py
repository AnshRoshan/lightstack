"""Explicit local-only preflight and optional independent synthetic checks.

Run ``python -m lightstack.qualification --config lightstack.yaml``.
Presence is not runtime readiness; this command never connects to providers,
starts a browser, downloads artifacts, or reads an existing indexed corpus.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import AppConfig, load_config
from .runtime_policy import inspect_runtime

_CORE = (
    "typer", "rich", "pydantic", "yaml", "httpx", "openai", "anthropic", "numpy", "pyarrow",
    "lancedb", "tantivy", "tiktoken", "pypdfium2", "openpyxl", "sqlalchemy", "fastapi", "uvicorn",
    "bs4", "lxml", "markdown_it", "trafilatura", "networkx", "charset_normalizer",
)
_BROWSERS = ("chromium", "chromium-browser", "google-chrome", "chrome", "msedge", "firefox", "chrome.exe", "msedge.exe")


def _available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _on_path(names: tuple[str, ...]) -> bool:
    return any(shutil.which(name) is not None for name in names)


def _explicit_ocr_language_presence(language: str) -> str:
    # No scanning arbitrary system trees or executing an installed OCR binary.
    # Tesseract's compiled default locations require a separate explicit test.
    if not isinstance(language, str) or not re.fullmatch(r"[a-zA-Z0-9_]{1,32}(?:\+[a-zA-Z0-9_]{1,32}){0,3}", language):
        return "invalid"
    prefix = os.environ.get("TESSDATA_PREFIX")
    if not prefix:
        return "unverified"
    try:
        path = Path(prefix)
        if all((artifact := path / f"{name}.traineddata").is_file() and artifact.stat().st_size > 0
               for name in language.split("+")):
            return "artifacts-present"
    except (OSError, ValueError):
        pass
    return "missing-at-configured-path"


def inspect_qualification(config: AppConfig) -> dict[str, Any]:
    """Static metadata/artifact checks only, with no secret/path/endpoint output."""
    checks: dict[str, dict[str, Any]] = {}
    blockers: list[str] = []

    def add(name: str, status: str, detail: str, *, blocking: bool = False) -> None:
        checks[name] = {"status": status, "detail": detail}
        if blocking:
            blockers.append(name)

    python_ok = (3, 11) <= sys.version_info[:2] < (3, 14)
    add("python", "supported" if python_ok else "unsupported", "Supported package range is Python 3.11 through 3.13.", blocking=not python_ok)
    missing = [name for name in _CORE if not _available(name)]
    add("core_modules", "missing" if missing else "present-unverified", "Import discovery alone does not prove native library loading.", blocking=bool(missing))
    checks["core_modules"]["missing"] = missing
    has_office = all(_available(name) for name in ("docx", "pptx"))
    add("office_modules", "present-unverified" if has_office else "optional-missing", "Native Office requires the locked office extra; actual parsing is separate.")
    has_node = _on_path(("node", "node.exe"))
    add("studio_node", "executable-on-path" if has_node else "not-found-on-path", "Presence does not run the JavaScript console tests or qualify a browser.")
    has_browser = _on_path(_BROWSERS)
    add("browser", "executable-on-path" if has_browser else "not-found-on-path", "Only known PATH executable names are checked; separately installed browsers may exist. No browser was launched.")
    add("browser_automation", "module-present-unverified" if _available("playwright") else "optional-missing", "No installed browser bundle, driver, accessibility or live browser behavior verified.")
    try:
        cfg = config.resolve_providers()
        runtime = inspect_runtime(cfg)
    except Exception:
        add("runtime_policy", "invalid", "Configuration could not be resolved under the offline policy. Review the selected local configuration.", blocking=True)
    else:
        offline = cfg.runtime.offline
        add("runtime_policy", "configured" if offline else "not-enabled", "Strict local policy configured; an OS-level network restriction remains separate." if offline else "Set mode: local and runtime.offline: true for offline qualification.", blocking=not offline)
        for name, info in runtime["checks"].items():
            add(f"runtime_{name}", info["status"], info["detail"], blocking=info["status"] == "missing")
        if cfg.ocr.enabled:
            has_ocr = _on_path(("tesseract", "tesseract.exe"))
            add("ocr_binary", "executable-on-path" if has_ocr else "missing", "Actual local OCR engine execution is not checked.", blocking=not has_ocr)
            language_presence = _explicit_ocr_language_presence(cfg.ocr.language)
            add("ocr_language_data", language_presence, "Only nonempty configured traineddata files are checked; actual languages and recognition remain unverified.", blocking=language_presence in {"missing-at-configured-path", "invalid"})
        else:
            add("ocr_binary", "disabled", "Selective PDF OCR is configured off.")
    return {
        "kind": "lightstack-local-qualification/v1",
        "status": "blocked" if blockers else "preflight-only",
        "runtime_qualified": False,
        "checks": checks,
        "blockers": blockers,
        "not_exercised": [
            "real embedding model", "real reranker", "local LLM endpoint and model", "real browser journey",
            "installation/native ABI interoperability", "real workload accuracy and performance", "host network isolation",
        ],
    }


def synthetic_qualification() -> dict[str, Any]:
    """Actual parser/ingestion/native lexical round trip, not model qualification.

    Uses only internally generated fictional CSV/XLSX documents and an owned
    disposable index. Vectors are fixed test values, never searched for quality.
    """
    import numpy as np
    from openpyxl import Workbook

    from .index_doctor import inspect_index
    from .providers.embeddings import EmbeddingProvider
    from .providers.llm import LLMProvider
    from .providers.reranker import NoopReranker
    from .retrieval.lexical_rag import search_chunks, search_pages
    from .service import LightStack

    class FixtureEmbedding(EmbeddingProvider):
        name = "synthetic-fixed-vector"
        dim = 4

        def embed(self, texts):
            return np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1))

    class ForbiddenFixtureLLM(LLMProvider):
        name = "forbidden-fixture-llm"

        def chat(self, *args, **kwargs):
            raise RuntimeError("synthetic fixture does not call a generation provider")

        def stream(self, *args, **kwargs):
            raise RuntimeError("synthetic fixture does not call a generation provider")

    start = time.perf_counter()
    checks = {"native_ingestion": False, "exact_page_locators": False, "exact_chunk_locators": False, "negative_query": False, "index_structure": False}
    # Predeclared independent exact labels. They are not derived from parser
    # output or retrieval results. Distinct fictional inventory and approvals
    # domains test literal evidence retrieval, not semantic generalization.
    csv_gold = (
        ("zebracobalt", 2), ("amberplume", 3), ("quartzfinch", 4),
        ("mossfalcon", 5), ("cedaronyx", 6), ("ivoryrobin", 7),
        ("indigobirch", 8), ("russetheron", 9), ("apricotcedar", 10), ("silverelm", 11),
    )
    xlsx_gold = (
        ("saffronquartz", 2), ("copperlotus", 3), ("tealmaple", 4),
        ("bronzeorchid", 5), ("topazlinen", 6), ("palesapphire", 7),
        ("jadeazalea", 8), ("pearljuniper", 9), ("scarletivory", 10), ("violetmoss", 11),
    )
    queries = [
        (query, "fixture.csv", {"kind": "csv", "start_row": row, "end_row": row, "start_col": 1, "end_col": 2})
        for query, row in csv_gold
    ] + [
        (query, "fixture.xlsx", {"kind": "sheet", "sheet": "Primary", "start_row": row, "end_row": row, "start_col": 1, "end_col": 2})
        for query, row in xlsx_gold
    ]
    with tempfile.TemporaryDirectory(prefix="lightstack-qualification-") as owned:
        root = Path(owned)
        csv = root / "fixture.csv"
        csv.write_text(
            "inventory_item,quantity\n"
            "zebracobalt,71\namberplume,85\nquartzfinch,104\nmossfalcon,18\ncedaronyx,32\n"
            "ivoryrobin,56\nindigobirch,93\nrussetheron,28\napricotcedar,61\nsilverelm,99\n"
            "zircon,10\n", encoding="utf-8",
        )
        xlsx = root / "fixture.xlsx"
        workbook = Workbook()
        try:
            sheet = workbook.active
            sheet.title = "Primary"
            sheet.append(["approval_code", "expense_limit"])
            for row in (
                ("saffronquartz", 91), ("copperlotus", 80), ("tealmaple", 95),
                ("bronzeorchid", 53), ("topazlinen", 42), ("palesapphire", 77),
                ("jadeazalea", 74), ("pearljuniper", 23), ("scarletivory", 63),
                ("violetmoss", 67), ("amethyst", 11),
            ):
                sheet.append(row)
            workbook.save(xlsx)
        finally:
            workbook.close()
        config = AppConfig(mode="local")
        config.runtime.offline = True
        config.graph.enabled = False
        config.rerank.provider = "none"
        config.generation.trace_enabled = False
        config.index.root = str(root / "index")
        service = LightStack(config)
        service._embeddings = FixtureEmbedding()
        service._llm = ForbiddenFixtureLLM()
        service._reranker = NoopReranker()
        stats = service.ingest([csv, xlsx], with_graph=False, enrich=False)
        checks["native_ingestion"] = stats.indexed == 2 and stats.failed == 0
        # Exact independent predeclared identities, not inferred from hits.
        def matched_count(retrieve) -> int:
            observed = 0
            for query, source, locator in queries:
                results = retrieve(service.lexical, query, top_k=1)
                if results and Path(results[0].source).name == source and results[0].locator == locator:
                    observed += 1
            return observed

        page_hits = matched_count(search_pages)
        chunk_hits = matched_count(search_chunks)
        checks["exact_page_locators"] = page_hits == len(queries)
        checks["exact_chunk_locators"] = chunk_hits == len(queries)
        checks["negative_query"] = not search_pages(service.lexical, "velvetnonexistent", top_k=3) and not search_chunks(service.lexical, "velvetnonexistent", top_k=3)
        checks["index_structure"] = inspect_index(service.root)["status"] == "healthy"
    return {
        "status": "synthetic-structural-pass" if all(checks.values()) else "failed",
        "checks": checks,
        "fixture_documents": 2,
        "independent_expected_location_cases": len(queries),
        "page_top1_exact_locations": page_hits,
        "chunk_top1_exact_locations": chunk_hits,
        "wall_seconds": round(time.perf_counter() - start, 4),
        "vector_scope": "fixed synthetic test vectors, no vector-quality or provider measurement",
        "real_provider_calls": 0,
        "browser_launched": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Explicit local configuration to inspect")
    parser.add_argument("--synthetic", action="store_true", help="Run an owned disposable fictional ingestion and retrieval fixture")
    args = parser.parse_args(argv)
    try:
        report = inspect_qualification(load_config(args.config))
    except Exception:
        report = {"kind": "lightstack-local-qualification/v1", "status": "blocked", "runtime_qualified": False, "blockers": ["configuration_unreadable_or_invalid"]}
    if args.synthetic:
        try:
            report["synthetic"] = synthetic_qualification()
        except Exception:
            report["synthetic"] = {"status": "failed", "detail": "The local synthetic fixture could not complete; inspect the independent test commands."}
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return int(report["status"] == "blocked" or report.get("synthetic", {}).get("status") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
