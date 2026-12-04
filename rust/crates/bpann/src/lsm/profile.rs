use serde::{Deserialize, Serialize};

use crate::lsm::bucket_io::{LeafFill, NodeLayout, RunFormat, RunMedium};

pub const STANDARD_L0_CAP: usize = 512;
pub const STANDARD_COMPACT_WORK_RATE: usize = 12;
pub const STANDARD_LEAVES_PER_LN_N: f64 = 0.12;
pub const LNN_LEAF_BUDGET: usize = 1;
pub const LNN_FAN_IN: usize = 8;
pub const LNN_MEMORY_RUN_ROWS: usize = 16_384;
pub const LNN_MAX_PARTITION_DEPTH: usize = 13;
pub const LNN_PARTITION_BUF_BYTES: usize = 8 * 1024 * 1024;
pub const LNN_BUCKET_BUF_MIN: usize = 1024;
pub const STEP_ROWS: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LsmProfile {
    #[default]
    Standard,
    Lnn,
}

impl LsmProfile {
    pub const fn l0_cap(self) -> usize {
        match self {
            Self::Standard => STANDARD_L0_CAP,
            Self::Lnn => 64,
        }
    }

    pub const fn cell_aligned(self) -> bool {
        matches!(self, Self::Lnn)
    }

    pub const fn fan_in(self) -> usize {
        match self {
            Self::Standard => 2,
            Self::Lnn => LNN_FAN_IN,
        }
    }

    pub const fn sub_build_max(self) -> usize {
        match self {
            Self::Standard => 16_384,
            Self::Lnn => 131_072,
        }
    }

    pub const fn compact_depth(self) -> usize {
        match self {
            Self::Standard => 6,
            Self::Lnn => LNN_MAX_PARTITION_DEPTH,
        }
    }

    pub const fn adaptive_compact_depth(self, total_rows: usize) -> usize {
        let max_d = self.compact_depth();
        let target = self.sub_build_max() / 2;
        let mut d = 4;
        while d < max_d {
            if (1usize << d).saturating_mul(target) >= total_rows {
                return d;
            }
            d += 1;
        }
        max_d
    }

    pub const fn sample_cap_for(self, buckets: usize) -> usize {
        let want = buckets.saturating_mul(16);
        if want > 4_096 {
            want
        } else {
            4_096
        }
    }

    pub const fn compact_io_buf_for(self, n_buckets: usize) -> usize {
        match self {
            Self::Standard => 4 * 1024,
            Self::Lnn => {
                let per = LNN_PARTITION_BUF_BYTES / n_buckets;
                if per > 64 * 1024 {
                    64 * 1024
                } else if per < LNN_BUCKET_BUF_MIN {
                    LNN_BUCKET_BUF_MIN
                } else {
                    per
                }
            }
        }
    }

    pub const fn memory_run_max_rows(self) -> usize {
        match self {
            Self::Standard => 0,
            Self::Lnn => LNN_MEMORY_RUN_ROWS,
        }
    }

    pub(crate) const fn leaf_fill(self) -> LeafFill {
        match self {
            Self::Standard => LeafFill::Median,
            Self::Lnn => LeafFill::Full,
        }
    }

    pub(crate) const fn run_format(self, rows: usize) -> RunFormat {
        let medium = if rows <= self.memory_run_max_rows() {
            RunMedium::Memory
        } else {
            RunMedium::Disk
        };
        RunFormat {
            medium,
            fill: self.leaf_fill(),
            nodes: self.node_layout(),
        }
    }

    pub(crate) const fn node_layout(self) -> NodeLayout {
        match self {
            Self::Standard => NodeLayout::Banded,
            Self::Lnn => NodeLayout::Blocked,
        }
    }

    pub const fn compact_work_rate(self) -> usize {
        match self {
            Self::Standard => STANDARD_COMPACT_WORK_RATE,
            Self::Lnn => 8,
        }
    }

    pub fn leaf_budget(self, total_rows: usize) -> usize {
        match self {
            Self::Standard => {
                let ln_n = (total_rows.max(2) as f64).ln();
                ((STANDARD_LEAVES_PER_LN_N * ln_n).ceil() as usize).max(1)
            }
            Self::Lnn => LNN_LEAF_BUDGET,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LsmProfile;

    #[test]
    fn adaptive_compact_depth_scales_with_row_count() {
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(100_000), 4);
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(10_000_000), 8);
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(67_108_864), 10);
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(100_000_000), 11);
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(134_217_728), 11);
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(268_435_456), 12);
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(536_870_912), 13);
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(1 << 30), 13);
        assert_eq!(LsmProfile::Standard.adaptive_compact_depth(1_000_000), 6);
    }

    #[test]
    fn compact_io_buf_for_bounds_total_buffer_ram() {
        assert_eq!(LsmProfile::Standard.compact_io_buf_for(64), 4 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(16), 64 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(128), 64 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(256), 32 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(512), 16 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(1024), 8 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(2048), 4 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(4096), 2 * 1024);
        assert_eq!(LsmProfile::Lnn.compact_io_buf_for(8192), 1024);
        for d in 4..=super::LNN_MAX_PARTITION_DEPTH {
            let b = 1usize << d;
            assert!(b * LsmProfile::Lnn.compact_io_buf_for(b) <= 8 * 1024 * 1024);
        }
    }

    #[test]
    fn leaf_budget_standard_grows_like_ln_n_and_lnn_is_constant() {
        let grid = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000];
        let std: Vec<usize> = grid.iter().map(|&n| LsmProfile::Standard.leaf_budget(n)).collect();
        for w in std.windows(2) {
            assert!(w[0] <= w[1], "budget must be monotonic: {std:?}");
        }
        assert!(std[0] >= 1 && *std.last().unwrap() <= 4);
        for &n in &grid {
            assert_eq!(LsmProfile::Lnn.leaf_budget(n), super::LNN_LEAF_BUDGET);
        }
    }

    #[test]
    fn run_format_keeps_standard_median_disk_and_gives_lnn_full_leaves_and_memory_runs() {
        use crate::lsm::bucket_io::{LeafFill, RunMedium};
        for rows in [1, 16_384, 16_385, 1 << 20] {
            let std = LsmProfile::Standard.run_format(rows);
            assert_eq!((std.medium, std.fill), (RunMedium::Disk, LeafFill::Median));
            let lnn = LsmProfile::Lnn.run_format(rows);
            assert_eq!(lnn.fill, LeafFill::Full);
            let mem = rows <= super::LNN_MEMORY_RUN_ROWS;
            assert_eq!(lnn.medium == RunMedium::Memory, mem);
        }
    }

    #[test]
    fn lnn_level_merges_below_a_billion_rows_partition_once() {
        for first_run_rows in [LsmProfile::Lnn.l0_cap(), 1_000, 16_384] {
            let mut level_rows = first_run_rows;
            loop {
                let merge_rows = level_rows * LsmProfile::Lnn.fan_in();
                if merge_rows > 1_000_000_000 {
                    break;
                }
                let depth = LsmProfile::Lnn.adaptive_compact_depth(merge_rows);
                let mean_bucket = merge_rows.div_ceil(1 << depth);
                assert!(
                    2 * mean_bucket <= LsmProfile::Lnn.sub_build_max(),
                    "merge of {merge_rows} rows at depth {depth}"
                );
                level_rows = merge_rows;
            }
        }
    }

    #[test]
    fn sample_cap_for_scales_above_floor() {
        assert_eq!(LsmProfile::Lnn.sample_cap_for(64), 4_096);
        assert_eq!(LsmProfile::Lnn.sample_cap_for(1024), 16_384);
    }
}
