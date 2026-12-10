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
        cold_queries=True, cold_reps=2, cold_idle_s=0.0, **{**TINY, "max_n": 3}
    )
    rows = mod.run_lnn_scaling(cfg, parent=str(tmp_path))
    last = rows[-1]
    for kind in ("post", "draw"):
        assert last[f"{kind}_s"] > 0 and last[f"{kind}_first_s"] > 0
        assert last[f"{kind}_resident_kib"] >= 0
        assert f"{kind}_per_point_dev_read_ios" in last
    assert last["post_per_point_read_bytes"] == last["draw_per_point_read_bytes"]


def test_page_runs_groups_contiguous_pages() -> None:
    assert list(cold_cache.page_runs([])) == []
    assert list(cold_cache.page_runs([0, 1, 2, 5, 7, 8])) == [(0, 3), (5, 1), (7, 2)]


def test_restore_reloads_the_pages_cached_before_eviction(tmp_path) -> None:
    path = tmp_path / "s.bin"
    path.write_bytes(os.urandom(4 * cold_cache.PAGE))
    store = cold_cache.ColdStore(str(tmp_path), str(tmp_path / "warm"), lambda: None)
    snap = store.snapshot()
    assert snap[str(path)] == [0, 1, 2, 3]
    assert any(p.endswith((".so", "python3")) or ".so." in p for p in snap)
    cold_cache.drop_file_cache(str(path))
    store.restore(snap)
    assert cold_cache.file_resident_bytes(str(path)) == 4 * cold_cache.PAGE


def test_program_files_lists_mapped_files_outside_the_store(tmp_path) -> None:
    store_dir, lib = tmp_path / "store", tmp_path / "lib.so"
    store_dir.mkdir()
    (store_dir / "x.bin").write_bytes(b"x")
    lib.write_bytes(b"y")
    maps = tmp_path / "maps"
    maps.write_text(
        f"7f00-7f01 r-xp 00000000 00:00 1 {lib}\n"
        f"7f01-7f02 r--s 00000000 00:00 2 {store_dir / 'x.bin'}\n"
        "7f02-7f03 rw-p 00000000 00:00 0 [heap]\n"
        "7f03-7f04 rw-p 00000000 00:00 0\n"
        f"7f04-7f05 r-xp 00000000 00:00 3 {tmp_path / 'gone.so'} (deleted)\n"
    )
    assert cold_cache.program_files(str(store_dir), str(maps)) == [str(lib)]


def test_evict_idles_the_disk_after_warm_up(tmp_path, monkeypatch) -> None:
    events: list[object] = []
    monkeypatch.setattr(cold_cache, "reclaim_page_cache", lambda: False)
    monkeypatch.setattr(cold_cache.time, "sleep", events.append)
    store = cold_cache.ColdStore(
        str(tmp_path), str(tmp_path / "warm"), lambda: events.append("warm"), 3.0
    )
    store.evict()
    assert events == ["warm", 3.0]


def test_cold_idle_defaults_and_rejects_negative() -> None:
    assert mod.LnNConfig().cold_idle_s == mod.DEFAULT_COLD_IDLE_S
    try:
        mod.LnNConfig(cold_idle_s=-1.0)
    except ValueError as err:
        assert "cold_idle_s" in str(err)
    else:
        raise AssertionError("negative cold_idle_s accepted")
