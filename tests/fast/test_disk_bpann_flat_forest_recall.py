from __future__ import annotations

import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors

# Every query reads a fixed number of leaves (lsm::profile::LEAF_BUDGET = 2) at every index size
# (report 0103), so recall@k against brute force is a diagnostic, not a gate (goals.md, property 6):
# at D = 10 it measures 0.311 (n = 15k), 0.244 (9k) and 0.211 (100k) here. The floors below guard
# the index structure against regressions (for example soft-sync fragments compacted into trees
# that route badly) with a margin of about one third. Exactness of the index itself is tested in
# Rust with SearchScope::Exhaustive (acceptance_tests::test_tree_recall_after_ensure_index_sync).
RECALL_FLOOR = {15_000: 0.20, 9_000: 0.15, 100_000: 0.14}


def _brute_force_neighbor_ids(
    train_x: np.ndarray, query: np.ndarray, k: int
) -> list[int]:
    # A partial sort: a full stable argsort of 100k distances per query was about 40% of this file's slowest
    # test, which then ran past the 3 s test timeout when the machine was busy with the Rust tests.
    diff = train_x - query
    dists = np.einsum("ij,ij->i", diff, diff)
    nearest = np.argpartition(dists, k - 1)[:k]
    return nearest[np.lexsort((nearest, dists[nearest]))].tolist()


def _batched_recall(
    tmp_path, n: int, num_queries: int, d: int = 10, k: int = 9
) -> float:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n, d))
    y = rng.standard_normal((n, 1))
    model = EpistemicNearestNeighbors(
        np.empty((0, d)),
        np.empty((0, 1)),
        work_dir=str(tmp_path),
    )
    for start in range(0, n, 200):
        end = min(start + 200, n)
        model.add(x[start:end], y[start:end])
    model.ensure_index_sync()

    total_recall = 0.0
    for q in range(num_queries):
        query = x[q]
        got = model.neighbors(query[np.newaxis, :], k=k)[0]
        assert len(set(got.tolist())) == k and got.min() >= 0, (
            f"query {q}: {got.tolist()}"
        )
        true_d2 = np.sum((x[got] - query) ** 2, axis=1)
        assert np.all(np.diff(true_d2) >= 0), (
            f"query {q}: neighbours not ordered by distance"
        )
        expected = _brute_force_neighbor_ids(x, query, k)
        total_recall += sum(1 for idx in got if idx in expected) / k
    return total_recall / num_queries


def test_disk_bpann_batched_sync_recall_above_incore_threshold(tmp_path):
    recall = _batched_recall(tmp_path, n=15_000, num_queries=20)
    assert recall >= RECALL_FLOOR[15_000], f"recall@9 = {recall:.4f}"


def test_disk_bpann_midband_vector_leaf_forest_recall(tmp_path):
    """Mid-band soft-sync (8192 < n <= 10000)."""
    recall = _batched_recall(tmp_path, n=9_000, num_queries=20)
    assert recall >= RECALL_FLOOR[9_000], f"mid-band recall@9 = {recall:.4f}"


def test_disk_bpann_large_scale_batched_recall(tmp_path):
    """Many incremental soft-sync fragments must not be compacted into trees that route badly."""
    recall = _batched_recall(tmp_path, n=100_000, num_queries=10)
    assert recall >= RECALL_FLOOR[100_000], f"large-scale recall@9 = {recall:.4f}"
