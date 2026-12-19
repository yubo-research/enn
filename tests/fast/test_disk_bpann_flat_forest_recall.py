from __future__ import annotations

from disk_bpann_recall_helpers import RECALL_FLOOR, batched_recall


def test_disk_bpann_batched_sync_recall_above_incore_threshold(tmp_path):
    recall = batched_recall(tmp_path, n=15_000, num_queries=20)
    assert recall >= RECALL_FLOOR[15_000], f"recall@9 = {recall:.4f}"


def test_disk_bpann_midband_vector_leaf_forest_recall(tmp_path):
    """Mid-band soft-sync (8192 < n <= 10000)."""
    recall = batched_recall(tmp_path, n=9_000, num_queries=20)
    assert recall >= RECALL_FLOOR[9_000], f"mid-band recall@9 = {recall:.4f}"
