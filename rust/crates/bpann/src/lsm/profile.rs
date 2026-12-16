use crate::lsm::page_sink::RunMedium;

pub const L0_CAP: usize = 64;
pub const EXACT_SCAN_COORDS: usize = 512 * 100;
pub const FAN_IN: usize = 8;
pub const SUB_BUILD_MAX: usize = 131_072;
pub const IN_MEM_BUILD_BYTES: usize = 16 << 20;
pub const MAX_PARTITION_DEPTH: usize = 13;
pub const COMPACT_WORK_RATE: usize = 32;
pub const LEAF_BUDGET: usize = 1;
pub const SMALL_RUN_LEAF_BUDGET: usize = 2;
pub const LARGE_RUN_EXTRA_LEAVES: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchScope {
    #[default]
    Budgeted,
    Exhaustive,
}

impl SearchScope {
    pub fn leaves_per_query(self) -> usize {
        match self {
            Self::Budgeted => LEAF_BUDGET,
            Self::Exhaustive => usize::MAX,
        }
    }
}
pub const fn level_for_rows(rows: usize) -> usize {
    let units = rows / L0_CAP;
    if units <= 1 {
        0
    } else {
        units.ilog(FAN_IN) as usize
    }
}

pub const DISK_MERGE_RUNS: usize = 2;
pub const MEMORY_MERGE_RUNS: usize = 4;

pub const fn merge_runs(on_disk: bool) -> usize {
    if on_disk {
        DISK_MERGE_RUNS
    } else {
        MEMORY_MERGE_RUNS
    }
}

pub const MEMORY_RUN_ROWS: usize = 16_384;
const MEMORY_RUN_BYTES: usize = 4 << 20;
pub const PARTITION_BUF_BYTES: usize = 8 * 1024 * 1024;
const HIGH_DIM_PARTITION_BUF_BYTES: usize = 4 * 1024 * 1024;
const HIGH_DIM_BUF_THRESHOLD: usize = 256;
pub const BUCKET_BUF_MIN: usize = 1024;
pub const STEP_ROWS: usize = 2_048;
const MIN_SAMPLE_ROWS: usize = 4_096;

pub const fn exact_scan_rows(num_dim: usize) -> usize {
    EXACT_SCAN_COORDS / if num_dim > 0 { num_dim } else { 1 }
}

pub const EXACT_SCAN_ENV: &str = "ENN_EXACT_SCAN";

pub fn exact_scan_choice(mode: Option<&str>, total_rows: usize, num_dim: usize) -> bool {
    match mode {
        Some("always") => true,
        Some("never") => false,
        _ => total_rows <= exact_scan_rows(num_dim),
    }
}

pub fn use_exact_scan(total_rows: usize, num_dim: usize) -> bool {
    let mode = std::env::var(EXACT_SCAN_ENV).ok();
    exact_scan_choice(mode.as_deref(), total_rows, num_dim)
}

pub const fn mem_row_bytes(num_dim: usize, num_metrics: usize) -> usize {
    4 + 8 * (num_dim + num_metrics) + 8
}

const fn min(a: usize, b: usize) -> usize {
    if a < b {
        a
    } else {
        b
    }
}

pub const fn in_mem_build_rows(num_dim: usize, num_metrics: usize) -> usize {
    min(SUB_BUILD_MAX, IN_MEM_BUILD_BYTES / mem_row_bytes(num_dim, num_metrics))
}

pub const fn adaptive_compact_depth(total_rows: usize, num_dim: usize, num_metrics: usize) -> usize {
    let target = in_mem_build_rows(num_dim, num_metrics) / 2;
    let mut d = 4;
    while d < MAX_PARTITION_DEPTH {
        if (1usize << d).saturating_mul(target) >= total_rows {
            return d;
        }
        d += 1;
    }
    MAX_PARTITION_DEPTH
}

pub const fn sample_cap_for(buckets: usize, num_dim: usize, num_metrics: usize) -> usize {
    let want = buckets.saturating_mul(16);
    let want = if want > MIN_SAMPLE_ROWS { want } else { MIN_SAMPLE_ROWS };
    min(want, IN_MEM_BUILD_BYTES / mem_row_bytes(num_dim, num_metrics))
}

pub const fn compact_io_buf_for(n_buckets: usize) -> usize {
    compact_io_buf_for_dim(n_buckets, 0)
}

pub const fn compact_io_buf_for_dim(n_buckets: usize, num_dim: usize) -> usize {
    let budget = if num_dim > HIGH_DIM_BUF_THRESHOLD {
        HIGH_DIM_PARTITION_BUF_BYTES
    } else {
        PARTITION_BUF_BYTES
    };
    let per = budget / n_buckets;
    if per > 64 * 1024 {
        64 * 1024
    } else if per < BUCKET_BUF_MIN {
        BUCKET_BUF_MIN
    } else {
        per
    }
}

pub const fn memory_run_rows(num_dim: usize, num_metrics: usize) -> usize {
    let quant_row = 4 + 2 * num_dim + 8 * num_metrics;
    let coords_row = 8 * num_dim;
    min(MEMORY_RUN_ROWS, MEMORY_RUN_BYTES / (quant_row + coords_row))
}

pub(crate) const fn run_medium(rows: usize, num_dim: usize, num_metrics: usize) -> RunMedium {
    if rows <= memory_run_rows(num_dim, num_metrics) {
        RunMedium::Memory
    } else {
        RunMedium::Disk
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_compact_depth_scales_with_row_count() {
        let depth = |rows| adaptive_compact_depth(rows, 10, 1);
        assert_eq!(depth(100_000), 4);
        assert_eq!(depth(10_000_000), 8);
        assert_eq!(depth(67_108_864), 10);
        assert_eq!(depth(100_000_000), 11);
        assert_eq!(depth(134_217_728), 11);
        assert_eq!(depth(268_435_456), 12);
        assert_eq!(depth(536_870_912), 13);
        assert_eq!(depth(1 << 30), 13);
    }

    #[test]
    fn in_mem_build_rows_bound_ram_at_any_dimension() {
        assert_eq!(in_mem_build_rows(10, 1), SUB_BUILD_MAX);
        for (d, m) in [(1, 1), (10, 1), (100, 1), (1_000, 1), (100, 8)] {
            let rows = in_mem_build_rows(d, m);
            assert!(rows * mem_row_bytes(d, m) <= IN_MEM_BUILD_BYTES);
            assert!(sample_cap_for(1 << MAX_PARTITION_DEPTH, d, m) * mem_row_bytes(d, m) <= IN_MEM_BUILD_BYTES);
        }
        assert!(in_mem_build_rows(100, 1) < in_mem_build_rows(10, 1));
        assert!(adaptive_compact_depth(10_000_000, 100, 1) > adaptive_compact_depth(10_000_000, 10, 1));
    }

    #[test]
    fn compact_io_buf_for_bounds_total_buffer_ram() {
        assert_eq!(compact_io_buf_for(16), 64 * 1024);
        assert_eq!(compact_io_buf_for(128), 64 * 1024);
        assert_eq!(compact_io_buf_for(256), 32 * 1024);
        assert_eq!(compact_io_buf_for(512), 16 * 1024);
        assert_eq!(compact_io_buf_for(1024), 8 * 1024);
        assert_eq!(compact_io_buf_for(2048), 4 * 1024);
        assert_eq!(compact_io_buf_for(4096), 2 * 1024);
        assert_eq!(compact_io_buf_for(8192), 1024);
        for d in 4..=MAX_PARTITION_DEPTH {
            let b = 1usize << d;
            assert!(b * compact_io_buf_for(b) <= PARTITION_BUF_BYTES);
        }
    }

    #[test]
    fn small_runs_live_in_memory() {
        for rows in [1, 16_384, 16_385, 1 << 20] {
            assert_eq!(run_medium(rows, 10, 1) == RunMedium::Memory, rows <= MEMORY_RUN_ROWS);
        }
        assert_eq!(memory_run_rows(10, 1), MEMORY_RUN_ROWS);
        assert!(memory_run_rows(100, 1) >= 4_096 && memory_run_rows(100, 1) < MEMORY_RUN_ROWS);
        assert!(memory_run_rows(1_000, 1) >= 256 && memory_run_rows(1_000, 1) < 512);
        assert_eq!(run_medium(256, 1_000, 1), RunMedium::Memory);
        assert_eq!(run_medium(512, 1_000, 1), RunMedium::Disk);
    }

    #[test]
    fn level_merges_below_a_billion_rows_partition_once() {
        for first_run_rows in [L0_CAP, 1_000, 16_384] {
            let mut level_rows = first_run_rows;
            loop {
                let merge_rows = level_rows * FAN_IN;
                if merge_rows > 1_000_000_000 {
                    break;
                }
                let depth = adaptive_compact_depth(merge_rows, 10, 1);
                let mean_bucket = merge_rows.div_ceil(1 << depth);
                assert!(2 * mean_bucket <= SUB_BUILD_MAX, "merge of {merge_rows} rows at depth {depth}");
                level_rows = merge_rows;
            }
        }
    }

    #[test]
    fn exact_scan_covers_the_same_number_of_coordinates_at_every_dimension() {
        assert_eq!(exact_scan_rows(100), 512);
        assert_eq!(exact_scan_rows(10), 5_120);
        assert_eq!(exact_scan_rows(3), 17_066);
        assert_eq!(exact_scan_rows(0), EXACT_SCAN_COORDS);
        assert!(exact_scan_rows(1_000) * 1_000 <= EXACT_SCAN_COORDS);
    }

    #[test]
    fn exact_scan_mode_forces_either_path_and_defaults_to_the_threshold() {
        let thr = exact_scan_rows(10);
        assert!(exact_scan_choice(None, thr, 10));
        assert!(!exact_scan_choice(None, thr + 1, 10));
        assert!(exact_scan_choice(Some("always"), 1_000_000, 10));
        assert!(!exact_scan_choice(Some("never"), 10, 10));
        assert!(exact_scan_choice(Some("other"), thr, 10));
    }

    #[test]
    fn search_scope_defaults_to_the_leaf_budget_and_exhaustive_has_no_limit() {
        assert_eq!(SearchScope::default(), SearchScope::Budgeted);
        assert_eq!(SearchScope::Budgeted.leaves_per_query(), LEAF_BUDGET);
        assert_eq!(SearchScope::Exhaustive.leaves_per_query(), usize::MAX);
    }

    #[test]
    fn sample_cap_for_scales_above_floor() {
        assert_eq!(sample_cap_for(64, 10, 1), 4_096);
        assert_eq!(sample_cap_for(1024, 10, 1), 16_384);
    }

    #[test]
    fn a_full_memory_run_stays_within_its_byte_budget() {
        use crate::lsm::build::build_run;
        use crate::lsm::leaf::{LeafLayout, RowBatch};
        let dir = tempfile::TempDir::new().unwrap();
        let mut state = 7u64;
        let mut next = move || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for (gen_id, (d, m)) in [(10, 1), (30, 1), (100, 1), (200, 1), (1_000, 1), (100, 8)].into_iter().enumerate() {
            let rows = memory_run_rows(d, m);
            assert_eq!(run_medium(rows, d, m), RunMedium::Memory);
            let layout = LeafLayout::new(d, m);
            let mut batch = RowBatch::with_capacity(d, m, rows);
            for i in 0..rows {
                let x: Vec<f64> = (0..d).map(|_| next()).collect();
                batch.push(i as u32, &x, &vec![0.0; m]);
            }
            let run = build_run(dir.path(), gen_id as u64, layout, &batch, &[], &vec![1.0; d], RunMedium::Memory).unwrap();
            let bytes = run.memory_page_bytes();
            eprintln!("D={d} M={m} rows={rows} memory_page_bytes={bytes} ({:.2}x budget)", bytes as f64 / MEMORY_RUN_BYTES as f64);
            assert!(bytes <= MEMORY_RUN_BYTES + MEMORY_RUN_BYTES / 4, "D={d} M={m}: a memory run of {rows} rows holds {bytes} bytes, budget {MEMORY_RUN_BYTES}");
        }
    }
}
