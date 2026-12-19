use crate::distance::ScaledMetric;
use crate::lsm::profile::{level_for_rows, memory_run_rows, FAN_IN};
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;
use ndarray::Array2;
use tempfile::TempDir;

fn uniform_rows(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut s = seed;
    Array2::from_shape_fn((n, d), |_| {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    })
}

fn disk_run_sizes(idx: &LsmKdIndex) -> Vec<usize> {
    idx.all_runs().iter().filter(|r| r.num_rows > 0 && !r.is_in_memory()).map(|r| r.num_rows).collect()
}

fn most_disk_runs_in_one_level(sizes: &[usize]) -> usize {
    let mut per_level = std::collections::HashMap::new();
    for &rows in sizes {
        *per_level.entry(level_for_rows(rows)).or_insert(0usize) += 1;
    }
    per_level.into_values().max().unwrap_or(0)
}

// Every query visits every run, so cold leaf reads per query grow with the number of disk runs. Each disk level
// must hold about one run, at every point during growth, not only after the last add. Holding several runs per
// disk level before merging (DISK_MERGE_RUNS = 4) builds about 3x faster but, at N = 3e6 and D = 4, raises
// disk runs from 4 to 7, cold leaf reads per query from 5.7 to 7.5, and lowers recall@10 from 0.91 to 0.86;
// its final state at n = 150k still met the end-only bound this test used to check. Run sizes depend on row counts,
// not on D, so D = 1 keeps the same runs with the cheapest builds; DISK_MERGE_RUNS = 4 fails here at 108,252 rows
// and DISK_MERGE_RUNS = 3 at 90,404, so n = 120k still exposes both.
#[test]
fn disk_runs_stay_near_one_per_level_so_cold_reads_grow_like_ln_n() {
    let (d, n, batch) = (1, 120_000, 97);
    let x = uniform_rows(n, d, 53);
    let dir = TempDir::new().unwrap();
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 1, None).unwrap();
    let metric = ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, 1);
    let smallest_disk = memory_run_rows(d, 1);
    for start in (0..n).step_by(batch) {
        let end = (start + batch).min(n);
        train_x.mmap_append(&x.slice(ndarray::s![start..end, ..])).unwrap();
        train_y.mmap_append(&Array2::zeros((end - start, 1)).view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, end).unwrap();
        let sizes = disk_run_sizes(&idx);
        let disk_levels = (end / smallest_disk).max(1).ilog(FAN_IN) as usize + 1;
        assert!(
            sizes.len() <= disk_levels + 1,
            "{} disk runs for {disk_levels} disk levels after {end} rows: {sizes:?}",
            sizes.len()
        );
        assert!(
            most_disk_runs_in_one_level(&sizes) <= 2,
            "more than one disk run per level plus one being merged after {end} rows: {sizes:?}"
        );
    }
}
