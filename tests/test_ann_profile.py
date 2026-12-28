"""Native offline admission and exhaustive fallback for explicit ANN profiles."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import lancedb
import numpy as np
import pytest
from lancedb.index import IvfFlat

from lightstack.cache import mark_corpus_revision
from lightstack.stores.ann_profile import (
    ANN_INDEX_NAME,
    AnnUnavailable,
    build_owned_ann,
    decide_ann,
    prepare_vector_query,
    profile_path,
    resolve_ann_corpus,
)

PROFILE = "a" * 64
DIMENSION = 8
ROWS = 4096


@pytest.fixture
def native(tmp_path):
    root = tmp_path / "index"
    vector = root / "vector"
    vector.mkdir(parents=True)
    matrix = np.random.default_rng(321).normal(size=(ROWS, DIMENSION)).astype(np.float32)
    table = lancedb.connect(str(vector)).create_table(
        "chunks",
        [
            {"id": str(i), "doc_id": str(i % 3), "vector": row.tolist()}
            for i, row in enumerate(matrix)
        ],
    )
    mark_corpus_revision(root, ready=True)
    return root, table, matrix


def _decide(root, table, **kwargs):
    return decide_ann(table, root, enabled=True, embedding_profile=PROFILE, expected_dimension=DIMENSION, **kwargs)


def _build(root, table, **kwargs):
    return build_owned_ann(table, root, embedding_profile=PROFILE, expected_dimension=DIMENSION, **kwargs)


def _prepare(root, table, vector, **kwargs):
    return prepare_vector_query(
        table, vector, root, embedding_profile=PROFILE, expected_dimension=DIMENSION, **kwargs,
    )


def _has_ivf(query):
    return "ivf" in query.explain_plan().lower()


def _rows(query):
    return [(r["id"], r["_distance"]) for r in query.limit(10).to_list()]


def test_default_never_inspects_native_index_or_profile(tmp_path):
    table = Mock()
    table.list_indices.side_effect = AssertionError("unexpected read")
    table.count_rows.side_effect = AssertionError("unexpected read")
    q, decision = prepare_vector_query(table, [1.0], tmp_path)
    assert not decision.use_ann and decision.reason == "disabled"
    assert q is table.search.return_value.distance_type.return_value.bypass_vector_index.return_value
    table.search.return_value.distance_type.assert_called_once_with("l2")
    table.list_indices.assert_not_called()
    table.count_rows.assert_not_called()


def test_default_exact_with_foreign_cosine_index(native):
    root, table, matrix = native
    vector = matrix[40]
    before, decision = _prepare(root, table, vector)
    assert not decision.use_ann and not _has_ivf(before)
    baseline = _rows(before)
    table.create_index("vector", config=IvfFlat(distance_type="cosine", num_partitions=8), name="foreign")
    after, decision = _prepare(root, table, vector)
    assert not decision.use_ann and not _has_ivf(after)
    assert _rows(after) == baseline
    assert baseline[0] == ("40", 0)
    with pytest.raises(AnnUnavailable):
        _build(root, table)
    assert [index.name for index in table.list_indices()] == ["foreign"]
    assert not profile_path(root).exists()


def test_owned_index_full_admission_and_idempotent_build(native):
    root, table, matrix = native
    original_rows, original_version = table.count_rows(), table.version
    decision = _build(root, table)
    assert decision.use_ann and decision.reason == "owned_profile_ready"
    assert decision.nprobes == 4
    assert table.count_rows() == original_rows and table.version > original_version
    version = table.version
    profile = json.loads(profile_path(root).read_text())
    assert profile["table_version"] == version
    assert profile["row_count"] == original_rows and profile["embedding_profile"] == PROFILE
    assert table.index_stats(ANN_INDEX_NAME).num_unindexed_rows == 0
    assert table.index_stats(ANN_INDEX_NAME).num_indexed_rows == original_rows
    assert _build(root, table) == decision and table.version == version
    for bad in ({"partitions": 16}, {"nprobes": 8}, {"nprobes": 1}, {"nprobes": True}):
        with pytest.raises(AnnUnavailable):
            _build(root, table, **bad)
        assert table.version == version
    assert _decide(root, table) == decision
    q, observed = _prepare(root, table, matrix[40], ann_enabled=True)
    assert observed == decision and _has_ivf(q)
    assert _rows(q)[0] == ("40", 0)
    exact, observed = _prepare(root, table, matrix[40])
    assert not observed.use_ann and not _has_ivf(exact)


def test_filtered_exact_even_with_qualified_ann(native):
    root, table, matrix = native
    _build(root, table)
    q, decision = _prepare(root, table, matrix[40], ann_enabled=True, filtered=True)
    assert decision.reason == "filtered_exact" and not decision.use_ann
    q = q.where("doc_id = '0'", prefilter=True)
    assert not _has_ivf(q)
    rows = q.limit(10).to_list()
    oracle = sorted((np.linalg.norm(v - matrix[40]) ** 2, i) for i, v in enumerate(matrix) if i % 3 == 0)
    assert [r["id"] for r in rows] == [str(i) for _, i in oracle[:10]]
    assert all(r["doc_id"] == "0" for r in rows)


def test_append_stale_profile_returns_new_exact_ref(native):
    root, table, matrix = native
    _build(root, table)
    vector = matrix[40] + 0.01
    table.add([{"id": "new", "doc_id": "new-doc", "vector": vector.tolist()}])
    assert table.index_stats(ANN_INDEX_NAME).num_unindexed_rows == 1
    q, decision = _prepare(root, table, vector, ann_enabled=True)
    assert decision.reason == "native_table_changed" and not _has_ivf(q)
    assert _rows(q)[0] == ("new", 0)


def test_publication_embedding_and_shape_mismatch_falls_back(native):
    root, table, matrix = native
    _build(root, table)
    for digest, dim, reason in (
        (None, DIMENSION, "embedding_profile_unknown"),
        ("b" * 64, DIMENSION, "embedding_profile_changed"),
        (PROFILE, None, "dimension_unknown_or_changed"),
        (PROFILE, 7, "dimension_unknown_or_changed"),
        (PROFILE, True, "dimension_unknown_or_changed"),
    ):
        q, decision = prepare_vector_query(
            table, matrix[40], root, ann_enabled=True, embedding_profile=digest, expected_dimension=dim,
        )
        assert not decision.use_ann and decision.reason == reason and not _has_ivf(q)
    mark_corpus_revision(root, ready=False)
    assert _decide(root, table).reason == "publication_changed"
    mark_corpus_revision(root, ready=True)
    assert _decide(root, table).reason == "publication_changed"
    with pytest.raises(AnnUnavailable):
        _build(root, table)  # stale profile never replaced


def test_invalid_profile_and_symlink_no_ann(native):
    root, table, matrix = native
    _build(root, table)
    path = profile_path(root)
    data = json.loads(path.read_text())
    for raw in (
        b"{}", b"{", b'{"version":1,"version":1}', b"x" * 4097,
        json.dumps({**data, "nprobes": 1}).encode(),
        json.dumps({**data, "row_count": float("nan")}).encode(),
        json.dumps({**data, "unknown": "extra"}).encode(),
    ):
        path.write_bytes(raw)
        q, decision = _prepare(root, table, matrix[0], ann_enabled=True)
        assert decision.reason == "profile_missing_or_invalid" and not _has_ivf(q)
    path.write_text(json.dumps(data))
    hidden = path.with_suffix(".other")
    path.rename(hidden)
    path.symlink_to(hidden)
    assert _decide(root, table).reason == "profile_missing_or_invalid"
    with pytest.raises(AnnUnavailable):
        _build(root, table)


def test_owned_name_without_profile_is_not_claimed(native):
    root, table, _matrix = native
    table.create_index("vector", config=IvfFlat(distance_type="l2", num_partitions=8), name=ANN_INDEX_NAME)
    assert _decide(root, table).reason == "profile_missing_or_invalid"
    before = table.version
    with pytest.raises(AnnUnavailable):
        _build(root, table)
    assert table.version == before


@pytest.mark.parametrize("kwargs", [
    {"partitions": 1}, {"partitions": 65}, {"partitions": True}, {"partitions": 8, "nprobes": 1},
    {"nprobes": 0}, {"nprobes": 9}, {"nprobes": True}, {"nprobes": 4.0},
])
def test_invalid_tuning_no_mutation(native, kwargs):
    root, table, _matrix = native
    before = table.version
    with pytest.raises(AnnUnavailable):
        _build(root, table, **kwargs)
    assert table.version == before and not table.list_indices() and not profile_path(root).exists()


def test_missing_ready_refuses_creation(native):
    root, table, _matrix = native
    mark_corpus_revision(root, ready=False)
    with pytest.raises(AnnUnavailable):
        _build(root, table)
    assert not table.list_indices()


def test_malformed_native_identity_and_coverage_cannot_admit(native):
    root, table, _matrix = native
    _build(root, table)
    profile = json.loads(profile_path(root).read_text())
    proxy = Mock(wraps=table)
    proxy.name = table.name
    proxy.version = table.version
    proxy.schema = table.schema
    entry = dict(
        name=ANN_INDEX_NAME, index_type="IvfFlat", columns=["vector"], index_uuid=profile["index_uuid"],
        num_indexed_rows=ROWS, num_unindexed_rows=0, index_details={"metric_type": "L2"},
    )
    stats = dict(index_type="IVF_FLAT", distance_type="l2", num_indexed_rows=ROWS, num_unindexed_rows=0, num_indices=1)
    proxy.list_indices.return_value = [SimpleNamespace(**entry)]
    proxy.index_stats.return_value = SimpleNamespace(**stats)
    assert _decide(root, proxy).use_ann
    for changed in (
        {"name": "foreign"}, {"index_type": "IvfPq"}, {"columns": ["vector", "text"]},
        {"index_uuid": "0" * 36}, {"num_indexed_rows": ROWS - 1}, {"num_unindexed_rows": 1},
        {"num_unindexed_rows": False}, {"index_details": {}}, {"index_details": {"metric_type": "Cosine"}},
    ):
        proxy.list_indices.return_value = [SimpleNamespace(**{**entry, **changed})]
        assert not _decide(root, proxy).use_ann
    proxy.list_indices.return_value = [SimpleNamespace(**entry), SimpleNamespace(**entry)]
    assert not _decide(root, proxy).use_ann
    proxy.list_indices.return_value = [SimpleNamespace(**entry)]
    for changed in (
        {"index_type": "IVF_PQ"}, {"distance_type": "cosine"}, {"num_indices": 2},
        {"num_indices": True}, {"num_unindexed_rows": 1}, {"num_indexed_rows": ROWS - 1},
    ):
        proxy.index_stats.return_value = SimpleNamespace(**{**stats, **changed})
        assert not _decide(root, proxy).use_ann
    proxy.index_stats.side_effect = RuntimeError("native stats error")
    assert _decide(root, proxy).reason == "native_index_unverified"


def test_exact_builder_failure_does_not_return_implicit_ann(tmp_path):
    table = Mock()
    table.search.return_value.distance_type.return_value.bypass_vector_index.side_effect = RuntimeError("failure")
    with pytest.raises(RuntimeError, match="failure"):
        prepare_vector_query(table, [1.0], tmp_path)


def test_small_native_corpus_refuses_ann_build(native):
    root, table, _matrix = native
    table.delete("CAST(id AS INT) >= 256")
    assert table.count_rows() == 256
    before = table.version
    with pytest.raises(AnnUnavailable):
        _build(root, table)
    assert table.version == before and not table.list_indices()


def _write_known_manifest(root, counts=(1366, 1365, 1365), profiles=(PROFILE,) * 3):
    rows = []
    for i, (count, profile) in enumerate(zip(counts, profiles, strict=True)):
        row = {"path": f"/nonexistent/source-{i}", "doc_id": str(i), "chunks": count}
        if profile is not None:
            row["embedding_profile"] = profile
        rows.append(json.dumps(row))
    (root / "manifest.jsonl").write_text("\n".join(rows))
    (root / "vector" / "meta.json").write_text(json.dumps({"dim": DIMENSION}))


def test_committed_manifest_profile_and_dimension_scope(native):
    root, table, _matrix = native
    _write_known_manifest(root)
    scope = resolve_ann_corpus(root, table)
    assert (scope.embedding_profile, scope.dimension, scope.row_count) == (PROFILE, DIMENSION, ROWS)
    assert scope.revision.startswith("ready:")
    # Each manifest path is deliberately nonexistent: the resolver uses only local index metadata.


def test_unknown_mixed_declared_count_and_meta_fail_scope(native):
    root, table, _matrix = native
    for counts, profiles in (
        ((1366, 1365, 1365), (PROFILE, None, PROFILE)),
        ((1366, 1365, 1365), (PROFILE, "b" * 64, PROFILE)),
        ((1365, 1365, 1365), (PROFILE,) * 3),
        ((1366, 1365, 1365), (PROFILE, "UNKNOWN", PROFILE)),
    ):
        _write_known_manifest(root, counts, profiles)
        with pytest.raises(AnnUnavailable):
            resolve_ann_corpus(root, table)
    _write_known_manifest(root)
    for meta in ({"dim": True}, {"dim": 7}, {"dim": 8.0}, {}):
        (root / "vector" / "meta.json").write_text(json.dumps(meta))
        with pytest.raises(AnnUnavailable):
            resolve_ann_corpus(root, table)
    _write_known_manifest(root)
    mark_corpus_revision(root, ready=False)
    with pytest.raises(AnnUnavailable):
        resolve_ann_corpus(root, table)
