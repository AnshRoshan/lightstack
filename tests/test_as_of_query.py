"""Actual conflicting versions: explicit as-of retrieval never broadens or caches."""

from __future__ import annotations

import json
import os
from unittest.mock import Mock

import pytest

from lightstack.as_of_query import query_as_of, read_version_family_file
from lightstack.version_family import AsOfUnavailable, version_family_from_metadata

pytestmark = pytest.mark.skipif(os.name != "posix", reason="safe descriptor-relative local as-of query")


def _fixture(app_config, tmp_path):
    from conftest import FakeEmbeddings, FakeLLM

    from lightstack.service import LightStack
    from lightstack.utils import load_jsonl

    folder = tmp_path / "versions"
    folder.mkdir()
    old, new = folder / "prior.txt", folder / "current.txt"
    old.write_text("Refund policy period is thirty days.", encoding="utf-8")
    new.write_text("Refund policy period is sixty days.", encoding="utf-8")
    app_config.runtime.offline = True
    app_config.index.capture_source_receipts = True
    app_config.agent.evidence_grading = False
    app_config.rerank.provider = "none"
    app_config.cache.enabled = True
    app_config.cache.evidence_enabled = True
    app_config.generation.trace_enabled = True
    service = LightStack(app_config)
    service._embeddings = FakeEmbeddings()
    service._llm = FakeLLM([
        {"content": "Thirty days [S1]."}, {"content": "Sixty days [S1]."},
    ])
    assert service.ingest([old, new], with_graph=False).indexed == 2
    by_path = {row["path"]: row for row in load_jsonl(service.root / "manifest.jsonl")}

    def version(path, start, end):
        row = by_path[str(path)]
        return {
            "document_id": row["doc_id"], "source_receipt": row["source_receipt"],
            "effective_from": start, "effective_to": end,
        }

    declaration = {
        "method": "source-version-family-v1", "family_id": "refund-policy",
        "versions": [version(old, "2024-01-01", "2024-06-01"), version(new, "2024-06-01", None)],
    }
    return service, old, new, declaration


def test_actual_conflicting_versions_only_selected_document_in_prompt_and_no_retention(app_config, tmp_path):
    service, old, new, declaration = _fixture(app_config, tmp_path)
    family = version_family_from_metadata(declaration)
    prior = query_as_of(service, family, "2024-05-01", "Refund policy period", mode="lexical")
    current = query_as_of(service, family, "2024-06-01", "Refund policy period", mode="lexical")
    assert not prior["abstained"] and not current["abstained"]
    assert {citation["source"] for citation in prior["citations"]} == {str(old)}
    assert {citation["source"] for citation in current["citations"]} == {str(new)}
    prompts = [call[0]["content"] for call in service._llm.calls]
    assert "thirty days" in prompts[0] and "sixty days" not in prompts[0]
    assert "sixty days" in prompts[1] and "thirty days" not in prompts[1]
    assert service._cache is None and service._evidence_cache is None and service._memory is None
    assert not (service.root / "traces").exists()
    assert prior["selection"]["selection_basis"] == "operator-declared-half-open-effective-date"


def test_stale_family_or_disallowed_route_never_calls_core(app_config, tmp_path, monkeypatch):
    service, _, _, declaration = _fixture(app_config, tmp_path)
    core = Mock()
    monkeypatch.setattr(service, "_stream_core", core)
    family = version_family_from_metadata(declaration)
    for mode in ("auto", "agentic", "sql", "graph", "global"):
        with pytest.raises(AsOfUnavailable, match="explicit lexical"):
            query_as_of(service, family, "2024-05-01", "Refund policy period", mode=mode)
    declaration["versions"][0]["source_receipt"]["sha256"] = "0" * 64
    stale = version_family_from_metadata(declaration)
    with pytest.raises(AsOfUnavailable, match="exact committed byte receipt"):
        query_as_of(service, stale, "2024-07-01", "Refund policy period")
    core.assert_not_called()
    assert service._llm.calls == []


def test_revision_drift_after_buffered_result_never_delivers_draft(app_config, tmp_path, monkeypatch):
    service, old, _, declaration = _fixture(app_config, tmp_path)
    family = version_family_from_metadata(declaration)

    def changed(*args, **kwargs):
        assert kwargs["metadata_filter"].doc_ids == [declaration["versions"][0]["document_id"]]
        (service.root / "cache-revision").write_text("ready:" + "e" * 32, encoding="ascii")
        yield {"type": "done", "answer": "Draft that must not escape", "citations": [{"source": str(old)}]}

    monkeypatch.setattr(service, "_stream_core", changed)
    with pytest.raises(AsOfUnavailable, match="changed"):
        query_as_of(service, family, "2024-05-01", "Refund policy period")


def test_explicit_family_file_and_cli_guard(app_config, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from lightstack import cli
    from lightstack import config as config_module
    from lightstack import service as service_module

    service, old, _, declaration = _fixture(app_config, tmp_path)
    family_file = tmp_path / "family.json"
    family_file.write_text(json.dumps(declaration), encoding="utf-8")
    assert read_version_family_file(family_file).family_id == "refund-policy"
    monkeypatch.setattr(config_module, "load_config", lambda _: service.cfg)
    monkeypatch.setattr(service_module, "LightStack", lambda _: service)
    result = CliRunner().invoke(cli.app, [
        "query-as-of", str(family_file), "2024-05-01", "Refund policy period", "--mode", "lexical",
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["citations"][0]["source"] == str(old)
    assert not (service.root / "traces").exists()
    bad = tmp_path / "duplicate.json"
    bad.write_text('{"method":"source-version-family-v1","method":"duplicate"}', encoding="utf-8")
    with pytest.raises(AsOfUnavailable, match="invalid"):
        read_version_family_file(bad)


def test_missing_native_version_scope_is_refused_before_model(app_config, tmp_path):
    service, _, _, declaration = _fixture(app_config, tmp_path)
    family = version_family_from_metadata(declaration)
    # Disposable fixture simulates a missing native row despite an unchanged
    # marker. Explicit version scope cannot silently return partial evidence.
    service.vector.delete_doc(declaration["versions"][0]["document_id"])
    with pytest.raises(AsOfUnavailable, match="native indexes"):
        query_as_of(service, family, "2024-05-01", "Refund policy period")
    assert service._llm.calls == []
