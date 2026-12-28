"""Small actual-store efficiency benchmark; all model activity is scripted."""

import pytest

from lightstack.eval.bench import run_efficiency_benchmark


def test_efficiency_benchmark_isolated_actual_stores(tmp_path):
    report = run_efficiency_benchmark(tmp_path, n_docs=3, repeats=1, k=2)
    retrieval = report["retrieval"]
    assert retrieval["pairs"] == retrieval["exact_parity_pairs"] == 3
    for mode in ("sequential", "parallel"):
        scored = retrieval[mode]
        assert scored["samples"] == 3 and scored["hit_rate"] == 1.0
        assert 0 < scored["mrr"] <= 1
        assert scored["calls"] == {
            "embedding_calls": 3, "vector_searches": 3, "lexical_searches": 3, "llm_calls": 0,
        }
        assert 0 <= scored["p50_ms"] <= scored["p95_ms"]

    cache = report["evidence_cache"]
    assert cache["accuracy_not_scored"] is True
    assert cache["cold_exact_parity_pairs"] == cache["cold_pairs"] == 3
    assert cache["repeat_exact_parity_pairs"] == cache["repeat_pairs"] == 3
    for mode in ("bypass", "cold"):
        assert cache[mode]["samples"] == 3
        assert cache[mode]["evidence_hits"] == 0
        assert cache[mode]["calls"] == {
            "embedding_calls": 3, "vector_searches": 3, "lexical_searches": 3, "llm_calls": 3,
        }
    assert cache["repeat"]["evidence_hits"] == cache["repeat"]["samples"] == 3
    assert cache["repeat"]["calls"] == {
        "embedding_calls": 0, "vector_searches": 0, "lexical_searches": 0, "llm_calls": 3,
    }
    for mode in ("bypass", "cold", "repeat"):
        assert 0 <= cache[mode]["p50_ms"] <= cache[mode]["p95_ms"]

    routing = report["routing"]
    assert routing["disabled"]["model_calls"] == 4
    assert routing["enabled"]["model_calls"] == 2
    assert [row["model_calls"] for row in routing["enabled"]["routes"]] == [0, 0, 1, 1]
    for policy in routing.values():
        assert all(row["observed"] == row["expected"] for row in policy["routes"])


def test_benchmark_refuses_existing_user_data(tmp_path):
    marker = tmp_path / "existing-data.txt"
    marker.write_text("leave me alone", encoding="utf-8")
    with pytest.raises(ValueError, match="empty disposable"):
        run_efficiency_benchmark(tmp_path, n_docs=1, repeats=1)
    assert marker.read_text(encoding="utf-8") == "leave me alone"
