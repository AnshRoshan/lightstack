"""Deterministic synthetic corpus generator for self-benchmarking."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from time import perf_counter
from typing import Any

from ..providers.embeddings import embed_for
from ..types import Document
from ..utils import new_doc_id

FILLER = (
    "The team documented the decision after reviewing operational feedback. "
    "Measurements were recorded during the weekly maintenance window. "
    "Further evaluation confirmed the expected behaviour under load. "
)

TOPICS: list[tuple[str, str, list[str]]] = [
    ("kubernetes", "container orchestration across clusters", ["pods schedule automatically", "rolling updates keep services online", "horizontal scaling reacts to load"]),
    ("postgres", "relational database engine", ["btree indexes speed up lookups", "autovacuum reclaims dead tuples", "streaming replication warm standbys"]),
    ("redis", "in-memory data store", ["key expiry drives cache eviction", "pubsub channels fan out messages", "snapshot persistence rewrites dumps"]),
    ("rabbitmq", "message broker for services", ["queues buffer bursts of work", "topic exchanges route by pattern", "consumers acknowledge deliveries"]),
    ("nginx", "web server and reverse proxy", ["upstream pools balance requests", "tls termination offloads certificates", "rate limits protect backends"]),
]


def build_synthetic_corpus(n_docs: int) -> tuple[list[str], list[Document], list[tuple[str, str, str]]]:
    """Returns (topic_names, documents, goldens).

    goldens: (doc_id, question, expected_source_substring)
    """
    docs: list[Document] = []
    goldens: list[tuple[str, str, str]] = []
    made = 0
    while made < n_docs:
        topic, blurb, facts = TOPICS[made % len(TOPICS)]
        idx = made // len(TOPICS)
        doc_id = new_doc_id(f"/synthetic/{topic}-{idx}.md")
        parts = [
            f"# {topic.title()} deployment notes {idx}",
            f"This note covers {blurb}.",
        ]
        chosen = [facts[(idx + j) % len(facts)] for j in range(len(facts))]
        for fact in chosen:
            parts.append(f"Observation: {fact}. {FILLER}")
        text = "\n\n".join(parts)
        source = f"/synthetic/{topic}-{idx}.md"
        docs.append(
            Document(id=doc_id, source=source, title=f"{topic} {idx}", text=text,
                     metadata={"format": "md", "topic": topic})
        )
        keyword = chosen[0].split()[0]
        goldens.append((doc_id, f"where do we document {topic} {keyword} in deployment note {idx}?", f"{topic}-{idx}"))
        made += 1
    return [t[0] for t in TOPICS], docs, goldens


def measure_self_retrieval(
    goldens: Iterable[tuple[str, str, str]],
    search: Callable[[str], list[Any]],
    *, k: int,
    clock: Callable[[], float] = perf_counter,
) -> dict[str, Any]:
    """Time and score the same result set; match exact document IDs only."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("retrieval cutoff k must be a positive integer")
    latencies_ms: list[float] = []
    hits = 0
    reciprocal_ranks = 0.0
    for doc_id, question, _source in goldens:
        started = clock()
        items = search(question)
        latencies_ms.append((clock() - started) * 1000)
        rank = next((i for i, item in enumerate(items[:k], 1) if item.doc_id == doc_id), None)
        if rank is not None:
            hits += 1
            reciprocal_ranks += 1 / rank
    count = len(latencies_ms)
    return {
        "cases": count,
        "hit_rate": hits / count if count else None,
        "mrr": reciprocal_ranks / count if count else None,
        "latencies_ms": latencies_ms,
    }


def run_efficiency_benchmark(
    root, *, n_docs: int = 24, repeats: int = 3, k: int = 3,
) -> dict[str, Any]:
    """Measure actual local retrieval, cache and routing with deterministic fake providers.

    Requires an empty disposable directory. This microbenchmark uses no real
    model, API, parser, or network. Never interpret measured timings as
    production throughput or cached-answer accuracy.
    """
    import hashlib
    import json
    import re
    from collections import Counter
    from dataclasses import asdict
    from pathlib import Path
    from threading import Lock

    import numpy as np

    from ..agent.query_intel import classify
    from ..cache import mark_corpus_revision
    from ..config import AgentConfig, AppConfig
    from ..providers.embeddings import EmbeddingProvider
    from ..providers.llm import LLMProvider, StreamDelta
    from ..retrieval.vector_rag import hybrid_search
    from ..service import LightStack
    from ..stores.lexical import LexicalStore
    from ..stores.vector import VectorStore
    from ..types import LLMResult

    if type(n_docs) is not int or not 1 <= n_docs <= 1000:
        raise ValueError("n_docs must be between 1 and 1000")
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError("repeats must be between 1 and 10")
    if type(k) is not int or not 1 <= k <= 50:
        raise ValueError("k must be between 1 and 50")
    root = Path(root)
    if root.is_symlink() or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
        raise ValueError("efficiency benchmark requires an empty disposable index root")

    counters: Counter = Counter()
    lock = Lock()

    def count(name: str) -> None:
        with lock:
            counters[name] += 1

    def snapshot() -> dict[str, int]:
        with lock:
            return {
                name: counters[name]
                for name in ("embedding_calls", "vector_searches", "lexical_searches", "llm_calls")
            }

    def delta(before: dict[str, int]) -> dict[str, int]:
        after = snapshot()
        return {key: after[key] - before[key] for key in before}

    class HashEmbeddings(EmbeddingProvider):
        name = "benchmark-hash"
        model_name = "sha256-token-bags-v1"
        dim = 256

        def embed(self, texts: list[str]) -> np.ndarray:
            count("embedding_calls")
            vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
            for i, text in enumerate(texts):
                for word in re.findall(r"\w+", text.casefold()):
                    cell = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % self.dim
                    vectors[i, cell] += 1
                norm = np.linalg.norm(vectors[i])
                if norm:
                    vectors[i] /= norm
            return vectors

    class CountingVector(VectorStore):
        def search(self, *args, **kwargs):
            count("vector_searches")
            return super().search(*args, **kwargs)

    class CountingLexical(LexicalStore):
        def search(self, *args, **kwargs):
            count("lexical_searches")
            return super().search(*args, **kwargs)

    class BenchmarkLLM(LLMProvider):
        name = "benchmark-script"
        model = "fixed-output-v1"

        def __init__(self):
            self.last_prompt = ""

        def chat(self, messages, tools=None, temperature=0.2, max_tokens=2048):
            count("llm_calls")
            self.last_prompt = json.dumps(messages, ensure_ascii=True, sort_keys=True)
            return LLMResult(content="Synthetic response [S1].")

        def stream(self, messages, tools=None, temperature=0.2, max_tokens=2048):
            yield StreamDelta(kind="result", result=self.chat(messages, tools, temperature, max_tokens))

    embeddings = HashEmbeddings()
    vectors = CountingVector(root)
    lexical = CountingLexical(root)
    vector_rows, lexical_rows, goldens = [], [], []
    for i in range(n_docs):
        identifier = f"ragbench{i:06d}"
        source = f"/synthetic/efficiency-{i}.md"
        doc_id = new_doc_id(source)
        chunk_id = f"{doc_id}:0"
        text = f"{identifier} is the unique identifier for synthetic record {i}. {identifier}"
        metadata = json.dumps({"locator": {"kind": "section", "section": identifier}})
        vector_rows.append({
            "id": chunk_id, "doc_id": doc_id, "ordinal": 0, "title": identifier,
            "source": source, "text": text, "context": "", "meta": metadata,
        })
        lexical_rows.append({
            "id": chunk_id, "doc_id": doc_id, "kind": "chunk", "title": identifier,
            "source": source, "body": text, "meta": metadata,
        })
        goldens.append((doc_id, identifier, source))

    started = perf_counter()
    mark_corpus_revision(root, ready=False)
    lexical.add(lexical_rows)
    vectors.add(vector_rows, embed_for(embeddings, [row["text"] for row in vector_rows], "document"))
    # This deliberately built native fixture still needs an exact publication
    # journal before service retrieval can trust it.
    from ..pipeline import embedding_profile

    profile = embedding_profile(AppConfig(mode="local").resolve_providers(), embeddings)
    (root / "manifest.jsonl").write_text("".join(
        json.dumps({"path": source, "doc_id": doc_id, "chunks": 1, "embedding_profile": profile}) + "\n"
        for doc_id, _, source in goldens
    ), encoding="utf8")
    mark_corpus_revision(root, ready=True)
    index_seconds = perf_counter() - started

    def summary(samples: list[float]) -> dict[str, float]:
        return {
            "p50_ms": float(np.percentile(samples, 50)),
            "p95_ms": float(np.percentile(samples, 95)),
        }

    def retrieve(question: str, parallel: bool):
        degraded = False

        def mark_degraded():
            nonlocal degraded
            degraded = True

        items = hybrid_search(
            embeddings, vectors, lexical, question, top_k=k,
            parallel=parallel, on_degraded=mark_degraded,
        )
        if degraded:
            raise RuntimeError("a retrieval backend failed during the benchmark")
        return items

    # Warm both code paths before measuring. Alternate order to reduce simple
    # warm-store bias; these remain wall-clock measurements on one machine.
    retrieve(goldens[0][1], False)
    retrieve(goldens[0][1], True)
    results = {"sequential": [], "parallel": []}
    samples = {"sequential": [], "parallel": []}
    calls = {name: Counter() for name in results}
    parity = 0
    for iteration in range(repeats):
        for i, (doc_id, question, _) in enumerate(goldens):
            order = ("sequential", "parallel") if (iteration + i) % 2 == 0 else ("parallel", "sequential")
            observed = {}
            for name in order:
                before = snapshot()
                started = perf_counter()
                items = retrieve(question, name == "parallel")
                samples[name].append((perf_counter() - started) * 1000)
                calls[name].update(delta(before))
                rank = next((n for n, item in enumerate(items, 1) if item.doc_id == doc_id), None)
                results[name].append(0.0 if rank is None else 1 / rank)
                observed[name] = [asdict(item) for item in items]
            parity += int(observed["sequential"] == observed["parallel"])
    retrieval = {}
    for name, ranks in results.items():
        retrieval[name] = {
            "samples": len(ranks), **summary(samples[name]),
            "hit_rate": sum(rank > 0 for rank in ranks) / len(ranks),
            "mrr": sum(ranks) / len(ranks),
            "calls": dict(calls[name]),
        }
    retrieval["exact_parity_pairs"] = parity
    retrieval["pairs"] = n_docs * repeats

    # Exercise the application evidence-cache path, independent of the semantic
    # answer cache. Count provider calls and compare the exact returned refs,
    # citations and generated prompt; do not score repeated results as accuracy.
    config = AppConfig(mode="local")
    config.index.root = str(root)
    config.graph.enabled = False
    config.agent.query_intelligence = False
    config.agent.evidence_grading = False
    config.agent.recall_enabled = False
    config.generation.verify_answers = False
    config.generation.trace_enabled = False
    config.rerank.provider = "none"
    config.cache.enabled = False
    config.cache.evidence_enabled = True
    config.cache.evidence_max_entries = max(n_docs, 1)
    config.cache.evidence_max_bytes = 64 * 1024 * 1024
    svc = LightStack(config)
    model = BenchmarkLLM()
    svc._embeddings = embeddings
    svc._llm = model
    svc._lexical = lexical
    svc._vector = vectors

    def run_query(question: str, use_cache: bool):
        before = snapshot()
        started = perf_counter()
        events = list(svc.stream_query(question, mode="hybrid", top_k=k, use_cache=use_cache))
        elapsed = (perf_counter() - started) * 1000
        if any(event["type"] == "error" for event in events):
            raise RuntimeError("service query failed during benchmark")
        result = next(event for event in events if event["type"] == "done")
        retrieved = next(event for event in events if event["type"] == "retrieval")
        if result.get("error") or result.get("retrieval_degraded") or result.get("abstained"):
            raise RuntimeError("service evidence unavailable during benchmark")
        identity = {
            "count": retrieved["count"],
            "refs": retrieved.get("refs"),
            "answer": result["answer"],
            "citations": result["citations"],
            "synthesis_prompt": model.last_prompt,
        }
        return elapsed, delta(before), identity, retrieved.get("evidence_cached") is True

    cache_samples = {name: [] for name in ("bypass", "cold", "repeat")}
    cache_calls = {name: Counter() for name in cache_samples}
    cache_hits = dict.fromkeys(cache_samples, 0)
    repeat_parity = 0
    cold_parity = 0
    # Interleave a bypass and a cold call for each exact question, then repeat
    # it while its evidence is warm. No answers populate a semantic cache.
    for _, question, _ in goldens:
        expected = None
        for name, count_runs in (("bypass", 1), ("cold", 1), ("repeat", repeats)):
            for _ in range(count_runs):
                elapsed, counts, identity, hit = run_query(question, name != "bypass")
                cache_samples[name].append(elapsed)
                cache_calls[name].update(counts)
                cache_hits[name] += int(hit)
                if name == "bypass":
                    expected = identity
                elif name == "cold":
                    cold_parity += int(expected == identity)
                else:
                    repeat_parity += int(expected == identity)
    cache = {
        name: {
            "samples": len(values), **summary(values), "calls": dict(cache_calls[name]),
            "evidence_hits": cache_hits[name],
        }
        for name, values in cache_samples.items()
    }
    cache.update({
        "cold_exact_parity_pairs": cold_parity, "cold_pairs": n_docs,
        "repeat_exact_parity_pairs": repeat_parity, "repeat_pairs": n_docs * repeats,
        "accuracy_not_scored": True,
    })

    # Routing probes use scripted model classifications, not a real model. They
    # reveal call avoidance and preserve the expected fallback behavior.
    route_cases = [
        ("What does error CODE-4212 mean?", "lexical"),
        ("Hello!", "hybrid"),
        ("Compare CODE-4212 and CODE-4213", "agentic"),
        ("What is RAG?", "hybrid"),
    ]

    class RoutingLLM:
        def __init__(self, route: str):
            self.route = route
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return LLMResult(content=json.dumps({"suggested_mode": self.route}))

    routing = {}
    for enabled in (False, True):
        n_calls = 0
        observed_modes = []
        times = []
        for question, expected_mode in route_cases:
            fake = RoutingLLM(expected_mode)
            started = perf_counter()
            outcome = classify(fake, question, [], AgentConfig(fast_routing=enabled))
            times.append((perf_counter() - started) * 1000)
            n_calls += fake.calls
            observed_modes.append({
                "expected": expected_mode, "observed": outcome["suggested_mode"], "model_calls": fake.calls,
            })
        routing["enabled" if enabled else "disabled"] = {
            "model_calls": n_calls, "routes": observed_modes, **summary(times),
        }

    return {
        "scope": "synthetic local retrieval and scripted-provider microbenchmark; no production model or end-to-end quality claim",
        "documents": n_docs, "repeats": repeats, "top_k": k,
        "index_seconds": index_seconds, "retrieval": retrieval, "evidence_cache": cache,
        "routing": routing,
    }


def main() -> None:
    """Run an isolated offline RAG efficiency microbenchmark and print measured JSON."""
    import argparse
    import gc
    import json
    import tempfile

    parser = argparse.ArgumentParser(description="Offline synthetic local-store efficiency benchmark")
    parser.add_argument("--docs", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--k", type=int, default=3)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lightstack-efficiency-") as temporary_root:
        try:
            result = run_efficiency_benchmark(
                temporary_root, n_docs=options.docs, repeats=options.repeats, k=options.k,
            )
        finally:
            gc.collect()
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
