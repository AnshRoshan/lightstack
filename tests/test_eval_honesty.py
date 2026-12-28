"""Deterministic evaluation checks; no providers or model downloads."""

from types import SimpleNamespace

import pytest
import yaml

from lightstack.eval import harness
from lightstack.eval.bench import build_synthetic_corpus, measure_self_retrieval
from lightstack.types import Citation, RetrievedItem


def _golden(tmp_path, cases):
    path = tmp_path / "golden.yaml"
    path.write_text(yaml.safe_dump({"cases": cases}), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def fake_embedding_profile_check(monkeypatch):
    from lightstack import pipeline

    monkeypatch.setattr(pipeline, "assert_embedding_profile", lambda *args: None)


class FakeService:
    root = cfg = embeddings = vector = lexical = reranker = None

    def __init__(self, answer=None, result="4"):
        self.answer = answer or SimpleNamespace(
            text="Answer", citations=[Citation(ref_id="S1", source="s", title="t", snippet="actual citation")]
        )
        self.result = result
        self.query_calls = []
        self.judge_calls = []
        self.llm = self

    def query(self, question, **kwargs):
        self.query_calls.append((question, kwargs))
        return self.answer

    def chat(self, messages, **kwargs):
        self.judge_calls.append(messages)
        return SimpleNamespace(content=self.result)


def test_labeled_denominators_and_actual_answer_citations(tmp_path, monkeypatch):
    rows = [
        RetrievedItem(source="wrong", title="other", text="no"),
        RetrievedItem(source="/gold.md", title="Gold", text="match"),
    ]
    monkeypatch.setattr(harness, "hybrid_search", lambda *a, **kw: rows)
    service = FakeService()
    report = harness.run_eval(service, _golden(tmp_path, [
        {"question": "labeled", "expected_docs": ["GOLD"], "expected_keywords": ["MATCH"], "judge": True},
        {"question": "not labeled"},
    ]), k=2)
    assert report["retrieval_labeled_cases"] == report["keyword_labeled_cases"] == 1
    assert report["hit_rate"] == report["keyword_pass_rate"] == 1.0
    assert report["mrr"] == 0.5
    assert report["judge_requested"] == report["judge_scored"] == 1
    assert report["judge_unscored"] == 0 and report["faithfulness_avg"] == 4
    assert service.query_calls == [("labeled", {"mode": "hybrid", "top_k": 2, "use_cache": False})]
    prompt = service.judge_calls[0][0]["content"]
    assert "actual citation" in prompt and "match" not in prompt


def test_unlabeled_and_failed_judge_are_not_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "hybrid_search", lambda *a, **kw: [])
    service = FakeService(answer=SimpleNamespace(text="Uncited", citations=[]))
    report = harness.run_eval(service, _golden(tmp_path, [{"question": "q", "judge": True}]))
    assert report["hit_rate"] is report["mrr"] is report["keyword_pass_rate"] is None
    assert report["judge_requested"] == report["judge_unscored"] == 1
    assert report["judge_scored"] == 0 and report["faithfulness_avg"] is None
    assert not service.judge_calls


@pytest.mark.parametrize("raw", ["10", "5/5", "score: 5", "-1", "", None])
def test_judge_rejects_non_exact_output(raw):
    assert harness._judge_score(raw) is None


@pytest.mark.parametrize("raw,score", [("0", 0), ("5", 5), (" 4\n", 4)])
def test_judge_accepts_exact_scale(raw, score):
    assert harness._judge_score(raw) == score


@pytest.mark.parametrize("case", [
    3,
    {"question": ""},
    {"question": "q", "expected_docs": [""]},
    {"question": "q", "expected_docs": "file"},
    {"question": "q", "judge": "false"},
])
def test_bad_golden_labels_fail_closed(tmp_path, case):
    with pytest.raises(ValueError):
        harness._load_golden(_golden(tmp_path, [case]))


def test_benchmark_uses_one_result_for_latency_and_exact_id():
    queries = []
    times = iter([1, 1.01, 2, 2.02, 3, 3.03])
    goldens = [("id1", "q1", ""), ("id2", "q2", ""), ("id3", "q3", "")]

    def search(question):
        queries.append(question)
        return [SimpleNamespace(doc_id="wrong"), SimpleNamespace(doc_id={"q1": "id1", "q2": "wrong", "q3": "id3"}[question])]

    metrics = measure_self_retrieval(goldens, search, k=2, clock=lambda: next(times))
    assert queries == ["q1", "q2", "q3"]
    assert metrics["cases"] == 3
    assert metrics["hit_rate"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(1 / 3)
    assert metrics["latencies_ms"] == pytest.approx([10, 20, 30])


def test_synthetic_queries_remain_unique_for_larger_corpus():
    _, docs, goldens = build_synthetic_corpus(30)
    assert len(docs) == 30
    assert len({question for _, question, _ in goldens}) == 30


def test_no_labels_cannot_be_reported_as_a_passing_cli_eval(tmp_path, monkeypatch):
    from lightstack import cli

    path = _golden(tmp_path, [{"question": "q"}])
    monkeypatch.setattr(cli, "_service", lambda *_: FakeService())
    monkeypatch.setattr(harness, "hybrid_search", lambda *a, **kw: [])
    with pytest.raises(cli.typer.Exit) as raised:
        cli.eval(golden=path, k=1, config=None)
    assert raised.value.exit_code == 2


def test_benchmark_isolates_synthetic_documents_from_user_index(tmp_path, monkeypatch):
    from pathlib import Path

    from lightstack import cli
    from lightstack import config as config_module
    from lightstack import service as service_module
    from lightstack.config import AppConfig
    from lightstack.retrieval import vector_rag

    config = AppConfig(mode="local")
    original_root = str(tmp_path / "user-index")
    config.index.root = original_root
    config.rerank.provider = "none"
    observed = {}

    class FakeBenchService:
        def __init__(self, cfg):
            self.cfg = cfg
            self.root = Path(cfg.index.root)
            self.pipeline = self
            self.embeddings = self.vector = self.lexical = None
            observed["root"] = cfg.index.root
            observed["root_exists_during"] = Path(cfg.index.root).is_dir()

        def index_documents(self, docs, **kwargs):
            observed["docs"] = docs
            observed["options"] = kwargs
            return SimpleNamespace(failed=0, indexed=len(docs), chunks=1)

    def load_config(selected):
        observed["config"] = selected
        return config

    from typer.testing import CliRunner

    monkeypatch.setattr(config_module, "load_config", load_config)
    monkeypatch.setattr(service_module, "LightStack", FakeBenchService)
    monkeypatch.setattr(vector_rag, "hybrid_search", lambda *a, **kw: [])
    path = tmp_path / "chosen.yaml"
    path.write_text("mode: local", encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["--config", str(path), "bench", "--docs", "1", "--k", "1"])
    assert result.exit_code == 0, result.output
    assert str(observed["config"]) == str(path)
    assert observed["root"] != original_root and observed["root_exists_during"]
    assert observed["options"] == {"with_graph": False}
    assert len(observed["docs"]) == 1 and observed["docs"][0].source.startswith("/synthetic/")
    assert not Path(observed["root"]).exists()
    assert config.index.root == original_root and not Path(original_root).exists()


def test_degraded_backend_does_not_certify_hybrid_eval(tmp_path, monkeypatch):
    from lightstack import cli

    def degraded(*args, **kwargs):
        kwargs["on_degraded"]()
        return [RetrievedItem(source="gold.md", title="", text="")]

    path = _golden(tmp_path, [{"question": "q", "expected_docs": ["gold"]}])
    monkeypatch.setattr(harness, "hybrid_search", degraded)
    monkeypatch.setattr(cli, "_service", lambda *_: FakeService())
    report = harness.run_eval(FakeService(), path)
    assert report["hit_rate"] == 1.0 and report["retrieval_degraded_cases"] == 1
    with pytest.raises(cli.typer.Exit) as raised:
        cli.eval(golden=path, k=1, config=None)
    assert raised.value.exit_code == 2


def test_profile_mismatch_stops_evaluation(tmp_path, monkeypatch):
    from lightstack import pipeline

    def mismatch(*args):
        raise ValueError("embedding profile mismatch")

    monkeypatch.setattr(pipeline, "assert_embedding_profile", mismatch)
    monkeypatch.setattr(harness, "hybrid_search", lambda *a, **kw: pytest.fail("must not search"))
    with pytest.raises(ValueError, match="profile mismatch"):
        harness.run_eval(FakeService(), _golden(tmp_path, [{"question": "q"}]))


def test_cli_root_config_is_invocation_scoped_and_override_wins(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from lightstack import cli
    from lightstack import service as service_module

    calls = []

    class FakeService:
        def __init__(self, config):
            calls.append(config)

        def status(self):
            return {}

    monkeypatch.setattr(service_module, "LightStack", FakeService)
    root = tmp_path / "root.yaml"
    override = tmp_path / "override.yaml"
    runner = CliRunner()
    assert runner.invoke(cli.app, ["--config", str(root), "status"]).exit_code == 0
    assert runner.invoke(cli.app, ["--config", str(root), "status", "--config", str(override)]).exit_code == 0
    assert runner.invoke(cli.app, ["status"]).exit_code == 0
    assert calls == [root, override, None]
    assert cli._effective_config(None) is None
