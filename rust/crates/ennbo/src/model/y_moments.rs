use std::path::Path;

use ndarray::{Array1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::error::ENNError;
use crate::likelihood::Likelihood;
use crate::store_files::{read_sidecar, write_sidecar, Y_MOMENTS_FILE};
use crate::wide_sum::WideSum;

#[derive(Serialize, Deserialize)]
struct SavedYMoments {
    n: usize,
    #[serde(with = "crate::exact")]
    shift: Vec<f64>,
    #[serde(with = "crate::exact")]
    sum: Vec<f64>,
    #[serde(with = "crate::exact")]
    sumsq: Vec<f64>,
    #[serde(default)]
    corrections: Option<SavedCorrections>,
}

#[derive(Serialize, Deserialize)]
struct SavedCorrections {
    #[serde(with = "crate::exact")]
    sum_lo: Vec<f64>,
    #[serde(with = "crate::exact")]
    sumsq_lo: Vec<f64>,
    extra_trials: u64,
    replaced: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct ColumnMoments {
    shift: f64,
    sum: WideSum,
    sumsq: WideSum,
}

impl ColumnMoments {
    fn add(&mut self, v: f64) {
        let d = WideSum::difference(v, self.shift);
        self.sum = self.sum.plus(d);
        self.sumsq = self.sumsq.plus(d.square());
    }

    fn remove(&mut self, v: f64) {
        let d = WideSum::difference(v, self.shift);
        self.sum = self.sum.minus(d);
        self.sumsq = self.sumsq.minus(d.square());
    }

    fn std(&self, n: f64, replaced: bool) -> f64 {
        let var = if replaced {
            self.sumsq.times(n).minus(self.sum.square()).value() / (n * n)
        } else {
            let d = self.sum.hi / n;
            self.sumsq.hi / n - d * d
        };
        var.max(0.0).sqrt()
    }

    fn wide_total(&self, rows: f64) -> f64 {
        WideSum { hi: self.shift, lo: 0.0 }.times(rows).plus(self.sum).value()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct YMoments {
    n: usize,
    columns: Vec<ColumnMoments>,
    extra_trials: u64,
    replaced: bool,
}

impl YMoments {
    pub(crate) fn empty(num_metrics: usize) -> Self {
        Self {
            n: 0,
            columns: vec![ColumnMoments::default(); num_metrics],
            extra_trials: 0,
            replaced: false,
        }
    }

    pub(crate) fn of_rows(y: ArrayView2<f64>) -> Self {
        let mut moments = Self::empty(y.ncols());
        moments.accumulate(y);
        moments
    }

    pub(crate) fn accumulate(&mut self, y: ArrayView2<f64>) {
        if self.n == 0 {
            if let Some(first) = y.rows().into_iter().next() {
                for (column, &v) in self.columns.iter_mut().zip(first) {
                    column.shift = v;
                }
            }
        }
        for row in y.rows() {
            for (column, &v) in self.columns.iter_mut().zip(row) {
                column.add(v);
            }
        }
        self.n += y.nrows();
    }

    pub(crate) fn replace(&mut self, old: ArrayView2<f64>, new: ArrayView2<f64>) {
        self.replaced = true;
        for (old, new) in old.rows().into_iter().zip(new.rows()) {
            for ((column, &was), &is) in self.columns.iter_mut().zip(old).zip(new) {
                column.remove(was);
                column.add(is);
            }
        }
    }

    pub(crate) fn extra_trials(&self) -> u64 {
        self.extra_trials
    }

    pub(crate) fn set_extra_trials(&mut self, extra_trials: u64) {
        self.extra_trials = extra_trials;
    }

    pub(crate) fn num_obs(&self) -> usize {
        self.n
    }

    pub(crate) fn save(&self, work_dir: &Path) -> Result<(), ENNError> {
        let each = |f: fn(&ColumnMoments) -> f64| self.columns.iter().map(f).collect::<Vec<f64>>();
        let corrections = Some(SavedCorrections {
            sum_lo: each(|c| c.sum.lo),
            sumsq_lo: each(|c| c.sumsq.lo),
            extra_trials: self.extra_trials,
            replaced: self.replaced,
        });
        let saved = SavedYMoments {
            n: self.n,
            shift: each(|c| c.shift),
            sum: each(|c| c.sum.hi),
            sumsq: each(|c| c.sumsq.hi),
            corrections,
        };
        write_sidecar(work_dir, Y_MOMENTS_FILE, &saved)
    }

    pub(crate) fn forget_saved(work_dir: &Path) -> Result<(), ENNError> {
        match std::fs::remove_file(work_dir.join(Y_MOMENTS_FILE)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(ENNError::io(Y_MOMENTS_FILE, e)),
            _ => Ok(()),
        }
    }

    pub(crate) fn load(work_dir: &Path, n: usize, num_metrics: usize) -> Option<Self> {
        let saved: SavedYMoments = read_sidecar(work_dir, Y_MOMENTS_FILE).ok().flatten()?;
        let corrections = saved.corrections.unwrap_or_else(|| SavedCorrections {
            sum_lo: vec![0.0; num_metrics],
            sumsq_lo: vec![0.0; num_metrics],
            extra_trials: 0,
            replaced: false,
        });
        let parts = [&saved.shift, &saved.sum, &saved.sumsq, &corrections.sum_lo, &corrections.sumsq_lo];
        if saved.n > n || parts.iter().any(|v| v.len() != num_metrics) {
            return None;
        }
        let column = |j: usize| ColumnMoments {
            shift: saved.shift[j],
            sum: WideSum { hi: saved.sum[j], lo: corrections.sum_lo[j] },
            sumsq: WideSum { hi: saved.sumsq[j], lo: corrections.sumsq_lo[j] },
        };
        Some(Self {
            n: saved.n,
            columns: (0..num_metrics).map(column).collect(),
            extra_trials: corrections.extra_trials,
            replaced: corrections.replaced,
        })
    }

    pub(crate) fn mean(&self, families: &[Likelihood]) -> Option<Array1<f64>> {
        let rows = self.n as f64;
        let mean = |(column, fam): (&ColumnMoments, &Likelihood)| {
            if self.extra_trials > 0 && !fam.is_closed_form() {
                column.wide_total(rows) / (rows + self.extra_trials as f64)
            } else if self.replaced {
                column.wide_total(rows) / rows
            } else {
                column.shift + column.sum.hi / rows
            }
        };
        (self.n > 0).then(|| self.columns.iter().zip(families).map(mean).collect())
    }

    fn std(&self) -> Option<Array1<f64>> {
        let std = |column: &ColumnMoments| column.std(self.n as f64, self.replaced);
        (self.n >= 2).then(|| self.columns.iter().map(std).collect())
    }

    pub(crate) fn scale(&self, families: &[Likelihood]) -> Array1<f64> {
        match self.std() {
            Some(std) => y_scale(families, &std),
            None => Array1::ones(families.len()),
        }
    }
}

pub(crate) fn y_scale(families: &[Likelihood], std: &Array1<f64>) -> Array1<f64> {
    Array1::from_iter(families.iter().zip(std).map(|(fam, &s)| {
        if fam.standardizes_y() && s.is_finite() && s > 0.0 {
            s
        } else {
            1.0
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    fn spread(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, 1), |(i, _)| ((i * 37) % 101) as f64 / 101.0 - 0.5)
    }

    #[test]
    fn a_constant_offset_changes_the_mean_but_not_the_scale() {
        let fams = [Likelihood::Gaussian];
        let base = spread(1000);
        let plain = YMoments::of_rows(base.view());
        let (reference, base_mean) = (plain.scale(&fams)[0], plain.mean(&fams).unwrap()[0]);
        for offset in [1e3, 1e6, 1e8, 1e10] {
            let moments = YMoments::of_rows(base.mapv(|v| v + offset).view());
            let scale = moments.scale(&fams)[0];
            assert!((scale / reference - 1.0).abs() < 1e-3, "offset {offset}: {scale} vs {reference}");
            let mean = moments.mean(&fams).unwrap()[0];
            assert!((mean - offset - base_mean).abs() < 1e-3 * reference, "offset {offset}: mean {mean}");
        }
    }

    #[test]
    fn accumulating_in_batches_matches_one_pass() {
        let y = spread(300).mapv(|v| v + 1e7);
        let mut batched = YMoments::empty(1);
        batched.accumulate(y.slice(ndarray::s![..1, ..]));
        batched.accumulate(y.slice(ndarray::s![1..120, ..]));
        batched.accumulate(y.slice(ndarray::s![120.., ..]));
        assert_eq!(batched, YMoments::of_rows(y.view()));
    }

    #[test]
    fn saved_moments_round_trip_and_reject_inconsistent_stores() {
        let dir = tempfile::tempdir().unwrap();
        let m = YMoments::of_rows(spread(5).mapv(|v| v + 1e9).view());
        m.save(dir.path()).unwrap();
        assert_eq!(YMoments::load(dir.path(), 5, 1), Some(m.clone()));
        assert_eq!(YMoments::load(dir.path(), 9, 1), Some(m));
        assert_eq!(YMoments::load(dir.path(), 4, 1), None);
        assert_eq!(YMoments::load(dir.path(), 5, 2), None);
        std::fs::write(dir.path().join(Y_MOMENTS_FILE), "{").unwrap();
        assert_eq!(YMoments::load(dir.path(), 5, 1), None);
    }

    #[test]
    fn non_standardizing_and_degenerate_metrics_have_unit_scale() {
        let fams = [
            Likelihood::Gaussian,
            Likelihood::Poisson,
            Likelihood::Gaussian,
        ];
        let y = array![[0.0, 1.0, 5.0], [4.0, 3.0, 5.0]];
        assert_eq!(YMoments::of_rows(y.view()).scale(&fams), array![2.0, 1.0, 1.0]);
        let one_row = YMoments::of_rows(y.slice(ndarray::s![..1, ..]));
        assert_eq!(one_row.scale(&fams), array![1.0, 1.0, 1.0]);
        assert_eq!(YMoments::empty(3).mean(&fams), None);
    }

    #[test]
    fn replacing_values_gives_the_moments_of_the_new_values_even_after_an_outlier() {
        let fams = [Likelihood::Gaussian];
        for (outlier, tolerance) in [(0.0, 1e-12), (1.0, 1e-12), (1e6, 1e-12), (1e12, 1e-5)] {
            for at in [0, 500] {
                let y = spread(1000);
                let mut before = y.clone();
                before[[at, 0]] = outlier;
                let mut moments = YMoments::of_rows(before.view());
                let row = ndarray::s![at..at + 1, ..];
                moments.replace(before.slice(row), y.slice(row));
                let dir = tempfile::tempdir().unwrap();
                moments.save(dir.path()).unwrap();
                assert_eq!(YMoments::load(dir.path(), 1000, 1).as_ref(), Some(&moments));
                let built = YMoments::of_rows(y.view());
                let (scale, mean) = (moments.scale(&fams)[0], moments.mean(&fams).unwrap()[0]);
                let what = format!("outlier {outlier} at {at}");
                let rel = (scale / built.scale(&fams)[0] - 1.0).abs();
                assert!(rel < tolerance, "{what}: relative error {rel:e}");
                assert!((mean - built.mean(&fams).unwrap()[0]).abs() < 1e-9 * scale, "{what}: {mean}");
            }
        }
    }

    #[test]
    fn a_count_mean_is_over_trials_and_a_gaussian_mean_over_rows() {
        let mut moments = YMoments::of_rows(array![[3.0, 1.0], [5.0, 2.0]].view());
        moments.set_extra_trials(8);
        let mean = moments.mean(&[Likelihood::bernoulli(), Likelihood::Gaussian]).unwrap();
        assert_eq!(mean, array![0.8, 1.5]);
    }
}
