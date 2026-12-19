from __future__ import annotations

import pytest
from disk_bpann_recall_helpers import RECALL_FLOOR, batched_recall


# 100k rows added 200 at a time: 0.3 s alone, but past the 3 s tests/fast limit when the
# gate runs the Python and Rust suites side by side on a busy machine, so it lives here.
@pytest.mark.slow
def test_disk_bpann_large_scale_batched_recall(tmp_path):
    """Many incremental soft-sync fragments must not be compacted into trees that route badly."""
    recall = batched_recall(tmp_path, n=100_000, num_queries=10)
    assert recall >= RECALL_FLOOR[100_000], f"large-scale recall@9 = {recall:.4f}"
