use super::AutoMetric;
use crate::fit_schedule::DataVersion;
use crate::metric_loo::{gram_block_rows, LOO_GATE_QUERIES, LOO_QUERIES};
use crate::metric_loo_kd::KD_MAX_DIM;
use crate::metric_probe::MAX_PROBE_ROWS;
use crate::metric_sobol::SOBOL_STRIP;

const RIDGE_MATRICES: usize = 2;
const PERMUTATION_COPIES: usize = 2;
const OUTPUT_COPIES: usize = 3;
const SCALARS_PER_ROW: usize = 6;
const SMALL_BUFFERS_BYTES: usize = 1 << 20;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MetricNeed {
    pub(crate) sample_growth: usize,
    pub(crate) fit: Option<FitNeed>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FitNeed {
    pub(crate) bytes: usize,
    pub(crate) frees_the_scan_copy: bool,
}

pub fn fit_workspace_bytes(rows: usize, num_dim: usize, num_outputs: usize) -> usize {
    let (n, d, m) = (rows, num_dim, num_outputs);
    let probes = n.min(MAX_PROBE_ROWS);
    let probe_copy = probes * (d + m);
    let dependence = n * (d.min(SOBOL_STRIP) + SCALARS_PER_ROW);
    let ridge = probe_copy + probes * d + RIDGE_MATRICES.saturating_mul(d.saturating_mul(d));
    let permutation = probe_copy + PERMUTATION_COPIES * probes * d + SCALARS_PER_ROW * probes * rayon::current_num_threads();
    let score = |queries: usize| match d > KD_MAX_DIM {
        true => (queries.min(n) + gram_block_rows(d)) * d + queries.min(n) * gram_block_rows(d),
        false => n * (d + SCALARS_PER_ROW),
    };
    let scoring = (probe_copy + score(LOO_QUERIES)).max(score(LOO_GATE_QUERIES));
    let largest = [dependence, ridge, permutation, scoring].into_iter().fold(0, usize::max);
    largest.saturating_add(n * m * OUTPUT_COPIES).saturating_mul(8).saturating_add(SMALL_BUFFERS_BYTES)
}

impl AutoMetric {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.rows.memory_bytes()
    }

    pub(crate) fn need_for(&self, added: usize, replaces_rows: bool) -> MetricNeed {
        let next = DataVersion {
            rows: self.num_seen() + added,
            replacements: self.replacements + u64::from(replaces_rows),
        };
        let fit = self.refit_is_due_at(next).then(|| FitNeed {
            bytes: self.rows.bytes_loaded_to_fit(added) + self.workspace_bytes(added),
            frees_the_scan_copy: replaces_rows || self.rows.frees_the_scan_copy_to_fit(),
        });
        MetricNeed { sample_growth: self.rows.growth_for(added), fit }
    }

    pub(super) fn workspace_bytes(&self, added: usize) -> usize {
        fit_workspace_bytes(self.rows.rows_after(added), self.rows.num_dim(), self.rows.num_outputs())
    }
}
