use ndarray::{ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::error::BpannError;

pub(crate) const TRIALS_FILE: &str = "train_extra_trials.bin";
pub(crate) const REPLACED_MARKER_FILE: &str = "outputs_replaced";
pub(crate) const REPLACEMENT_JOURNAL_FILE: &str = "outputs_replacement.json";

const MAX_TRIALS: u64 = 1 << 53;

#[derive(Debug, Clone, Copy)]
pub struct RowOutputs<'a> {
    pub y: ArrayView2<'a, f64>,
    pub yvar: Option<ArrayView2<'a, f64>>,
    pub num_trials: Option<&'a [u64]>,
}

impl RowOutputs<'_> {
    pub fn check_trials(&self) -> Result<(), BpannError> {
        let Some(trials) = self.num_trials else {
            return Ok(());
        };
        if trials.len() != self.y.nrows() {
            return Err(BpannError::InvalidShape {
                expected: vec![self.y.nrows()],
                got: vec![trials.len()],
            });
        }
        match trials.iter().find(|&&n| n == 0 || n > MAX_TRIALS) {
            Some(n) => Err(BpannError::InvalidParameter(format!(
                "num_trials must be from 1 to {MAX_TRIALS}, got {n}"
            ))),
            None => Ok(()),
        }
    }

    pub(crate) fn has_pooled_rows(&self) -> bool {
        self.num_trials.is_some_and(|t| t.iter().any(|&n| n > 1))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NewRows {
    pub count: usize,
    pub has_yvar: bool,
    pub has_pooled_rows: bool,
}

impl NewRows {
    pub fn of(count: usize, outputs: &RowOutputs) -> Self {
        Self { count, has_yvar: outputs.yvar.is_some(), has_pooled_rows: outputs.has_pooled_rows() }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Replacement {
    pub(crate) rows: Vec<usize>,
    y: Vec<u64>,
    yvar: Option<Vec<u64>>,
    extra_trials: Option<Vec<u64>>,
}

fn bits(values: &ArrayView2<f64>) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn nth_row(bits: &[u64], width: usize, i: usize) -> Vec<f64> {
    bits[i * width..(i + 1) * width].iter().map(|&b| f64::from_bits(b)).collect()
}

impl Replacement {
    pub(crate) fn new(rows: &[usize], outputs: &RowOutputs) -> Self {
        let extra = |t: &[u64]| t.iter().map(|&n| ((n - 1) as f64).to_bits()).collect();
        Self {
            rows: rows.to_vec(),
            y: bits(&outputs.y),
            yvar: outputs.yvar.as_ref().map(bits),
            extra_trials: outputs.num_trials.map(extra),
        }
    }

    pub(crate) fn y(&self, i: usize, num_metrics: usize) -> Vec<f64> {
        nth_row(&self.y, num_metrics, i)
    }

    pub(crate) fn yvar(&self, i: usize, num_metrics: usize) -> Option<Vec<f64>> {
        self.yvar.as_ref().map(|v| nth_row(v, num_metrics, i))
    }

    pub(crate) fn extra_trials(&self, i: usize) -> Option<Vec<f64>> {
        self.extra_trials.as_ref().map(|v| nth_row(v, 1, i))
    }

    pub(crate) fn load(work_dir: &Path) -> Result<Option<Self>, BpannError> {
        crate::store_file::bpann_read_json(&work_dir.join(REPLACEMENT_JOURNAL_FILE))
    }

    pub(crate) fn record(&self, work_dir: &Path) -> Result<(), BpannError> {
        crate::store_file::bpann_write_json(&work_dir.join(REPLACEMENT_JOURNAL_FILE), self)
    }

    pub(crate) fn forget(work_dir: &Path) -> Result<(), BpannError> {
        std::fs::remove_file(work_dir.join(REPLACEMENT_JOURNAL_FILE)).map_err(crate::error::io_err)
    }
}

pub(crate) fn check_replaced_rows(rows: &[usize], num_rows: usize) -> Result<(), BpannError> {
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    if let Some(&last) = sorted.last().filter(|&&last| last >= num_rows) {
        return Err(BpannError::InvalidParameter(format!(
            "cannot replace row {last} of a store with {num_rows} rows"
        )));
    }
    match sorted.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(BpannError::InvalidParameter(format!("row {} is given twice", w[0]))),
        None => Ok(()),
    }
}

pub(crate) fn trials_of(extra: f64) -> u64 {
    extra as u64 + 1
}

pub(crate) fn extra_trials_column(num_trials: Option<&[u64]>, n: usize) -> ndarray::Array2<f64> {
    match num_trials {
        Some(t) => ArrayView1::from(t).mapv(|n| (n - 1) as f64).insert_axis(ndarray::Axis(1)),
        None => ndarray::Array2::zeros((n, 1)),
    }
}
