from __future__ import annotations

import math
import os

from evals.harness import cold_cache
from evals.harness import lnn_scaling as mod
from ops import cgroup

TINY = {
    "max_n": 30,
    "num_test": 20,
    "num_draws": 2,
    "k": 3,
    "num_fit_candidates": 3,
    "num_fit_samples": 3,
}


def test_resident_bytes_counts_cached_pages(tmp_path) -> None:
    path = tmp_path / "a.bin"
    path.write_bytes(os.urandom(3 * cold_cache.PAGE))
    (tmp_path / "empty.bin").write_bytes(b"")
    assert cold_cache.file_resident_bytes(str(path)) == 3 * cold_cache.PAGE
    assert cold_cache.file_resident_bytes(str(tmp_path / "empty.bin")) == 0
    assert cold_cache.file_resident_bytes(str(tmp_path / "missing.bin")) == 0
    assert cold_cache.resident_bytes(str(tmp_path)) == 3 * cold_cache.PAGE


def test_store_files_skips_excluded_directory(tmp_path) -> None:
    (tmp_path / "warm").mkdir()
    (tmp_path / "warm" / "w.bin").write_bytes(b"w")
    (tmp_path / "s.bin").write_bytes(b"s")
    found = set(cold_cache.store_files(str(tmp_path), exclude=str(tmp_path / "warm")))
    assert found == {str(tmp_path / "s.bin")}
    assert cold_cache.resident_bytes(str(tmp_path), exclude=str(tmp_path / "warm")) > 0


def test_reclaim_writes_current_usage_or_reports_absence(tmp_path) -> None:
    assert not cgroup.reclaim_page_cache(tmp_path)
    (tmp_path / "memory.current").write_text("12345\n")
    assert cgroup.reclaim_page_cache(tmp_path)
    assert (tmp_path / "memory.reclaim").read_text() == "12345"
    (tmp_path / "memory.current").write_text("max\n")
    assert not cgroup.reclaim_page_cache(tmp_path)


def test_device_reads_missing_disk_is_nan() -> None:
    reads = cold_cache.device_reads(None)
    assert math.isnan(reads.ios) and math.isnan(reads.ms)
    assert math.isnan(cold_cache.device_reads("no-such-disk").ios)


def test_cold_run_reports_median_pairs_and_equal_reads(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cold_cache, "reclaim_page_cache", lambda: False)
    cfg = mod.LnNConfig(
        store="LNN", cold_queries=True, cold_reps=2, **{**TINY, "max_n": 3}
    )
    rows = mod.run_lnn_scaling(cfg, parent=str(tmp_path))
    last = rows[-1]
    for kind in ("post", "draw"):
        assert last[f"{kind}_s"] > 0 and last[f"{kind}_first_s"] > 0
        assert last[f"{kind}_resident_kib"] >= 0
        assert f"{kind}_per_point_dev_read_ios" in last
    assert last["post_per_point_read_bytes"] == last["draw_per_point_read_bytes"]
