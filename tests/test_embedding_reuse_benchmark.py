"""Synthetic 100-page native PDF replacement: exact cache/rebuild evidence parity."""
import hashlib
import re
from time import perf_counter

import numpy as np
from test_precise_ingestion_locations import _pdf

from lightstack.config import AppConfig
from lightstack.providers.embeddings import EmbeddingProvider
from lightstack.retrieval.lexical_rag import search_chunks
from lightstack.retrieval.vector_rag import hybrid_search, semantic_search
from lightstack.service import LightStack


class CountingPageEmbeddings(EmbeddingProvider):
    """Deterministic synthetic geometry, not a semantic model."""
    name = "synthetic-page-benchmark"
    model_name = "one-hot-plus-sha256-v1"
    dim = 132

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(tuple(texts))
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            match = re.search(r"recordkey([0-9]{3})", text)
            if match:
                vec[int(match.group(1)) - 1] = 1
            vec[100:] = np.frombuffer(hashlib.sha256(text.encode()).digest(), dtype=np.uint8) / 2048.0
            out.append(vec)
        return np.stack(out)


def test_actual_100_page_embedding_edit_reuse_and_fresh_parity(tmp_path):
    source = tmp_path / "native-receipts.pdf"
    initial = [f"recordkey{i:03d} original value {i:03d}" for i in range(1, 101)]
    updated = initial.copy()
    updated[56] = "recordkey057 revised approved value 999"

    def fixture_service(name, reuse_enabled):
        cfg = AppConfig(mode="local")
        cfg.index.root = str(tmp_path / name)
        cfg.graph.enabled = False
        cfg.embedding.reuse_enabled = reuse_enabled
        service = LightStack(cfg)
        service._embeddings = CountingPageEmbeddings()
        return service, service._embeddings

    def ingest(service):
        start = perf_counter()
        result = service.ingest([source], with_graph=False)
        duration_ms = (perf_counter() - start) * 1000
        assert result.indexed == 1 and result.failed == 0 and result.chunks == 100
        assert service.vector.count() == 100 and service.lexical.count() == 200
        return duration_ms

    source.write_bytes(_pdf(initial))
    reused, cached_provider = fixture_service("reuse-index", True)
    cold_ms = ingest(reused)
    assert len(cached_provider.calls) == 1
    assert len(cached_provider.calls[0]) == 100
    source.write_bytes(_pdf(updated))
    edit_ms = ingest(reused)
    assert len(cached_provider.calls) == 2
    assert cached_provider.calls[1] == (f"[native-receipts]\n{updated[56]}",)
    rebuilt, fresh_provider = fixture_service("fresh-index", False)
    fresh_ms = ingest(rebuilt)
    assert len(fresh_provider.calls) == 1 and len(fresh_provider.calls[0]) == 100

    # Exact real Lance vector bytes and persisted position/body equality, not a mocked store.
    def vectors(svc):
        rows = svc.vector._open_existing().search().limit(100).to_list()
        return {row["id"]: (row["text"], row["meta"], np.asarray(row["vector"], dtype=np.float32).tobytes())
                for row in rows}

    assert vectors(reused) == vectors(rebuilt)
    assert all(row[0] != initial[56] for row in vectors(reused).values())

    def evidence(items):
        return [(hit.chunk_id, hit.doc_id, hit.source, hit.text, hit.locator) for hit in items]

    # Exact rank and evidence parity for 12 owned queries across all three retrieval modes.
    # Compare lexical top1 because shared corpus statistics can differ after index deletion.
    for page in (1, 3, 9, 16, 28, 41, 56, 57, 58, 72, 91, 100):
        query = f"recordkey{page:03d}"
        for svc in (reused, rebuilt):
            result = search_chunks(svc.lexical, query, top_k=1)
            assert len(result) == 1 and result[0].locator == {"kind": "page", "page": page}
            assert result[0].text == updated[page - 1]
        for search in (
            lambda svc, q: search_chunks(svc.lexical, q, top_k=1),
            lambda svc, q: semantic_search(svc._embeddings, svc.vector, q, top_k=5),
            lambda svc, q: hybrid_search(svc._embeddings, svc.vector, svc.lexical, q, top_k=5),
        ):
            left, right = search(reused, query), search(rebuilt, query)
            assert evidence(left) == evidence(right)
            assert left[0].locator == {"kind": "page", "page": page}
            assert left[0].text == updated[page - 1]

    print(f"synthetic 100-page PDF: initial=100, edited=1, fresh=100 embedding inputs; "
          f"cold={cold_ms:.2f} ms, edited={edit_ms:.2f} ms, fresh={fresh_ms:.2f} ms; "
          "actual stored vectors and 36 query/mode rank+locator comparisons matched.")
