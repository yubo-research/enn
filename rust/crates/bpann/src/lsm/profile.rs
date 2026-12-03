use serde::{Deserialize, Serialize};

pub const STANDARD_L0_CAP: usize = 512;
pub const STANDARD_COMPACT_WORK_RATE: usize = 12;
pub const STANDARD_LEAVES_PER_LN_N: f64 = 0.12;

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

    pub const fn fan_in(self) -> usize {
        match self {
            Self::Standard => 2,
            Self::Lnn => 4,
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
            Self::Lnn => 10,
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
                let per = (8 * 1024 * 1024) / n_buckets;
                if per > 64 * 1024 {
                    64 * 1024
                } else if per < 8 * 1024 {
                    8 * 1024
                } else {
                    per
                }
            }
        }
    }

    pub const fn compact_work_rate(self) -> usize {
        match self {
            Self::Standard => STANDARD_COMPACT_WORK_RATE,
            Self::Lnn => 8,
        }
    }

    pub const fn leaves_per_ln_n(self) -> f64 {
        match self {
            Self::Standard => STANDARD_LEAVES_PER_LN_N,
            Self::Lnn => 0.06,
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
        assert_eq!(LsmProfile::Lnn.adaptive_compact_depth(100_000_000), 10);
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
        for d in 4..=10 {
            let b = 1usize << d;
            assert!(b * LsmProfile::Lnn.compact_io_buf_for(b) <= 8 * 1024 * 1024);
        }
    }

    #[test]
    fn sample_cap_for_scales_above_floor() {
        assert_eq!(LsmProfile::Lnn.sample_cap_for(64), 4_096);
        assert_eq!(LsmProfile::Lnn.sample_cap_for(1024), 16_384);
    }
}
