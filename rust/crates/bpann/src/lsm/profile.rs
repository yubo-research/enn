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
            Self::Lnn => 7,
        }
    }

    pub const fn compact_buckets(self) -> usize {
        1 << self.compact_depth()
    }

    pub const fn compact_io_buf(self) -> usize {
        match self {
            Self::Standard => 4 * 1024,
            Self::Lnn => 32 * 1024,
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
