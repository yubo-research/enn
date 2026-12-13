use std::path::Path;

use ndarray::{Array1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::error::ENNError;
use crate::likelihood::Likelihood;
use crate::store_files::{read_sidecar, write_sidecar, Y_MOMENTS_FILE};

#[derive(Serialize, Deserialize)]
struct SavedYMoments {
    n: usize,
    #[serde(with = "crate::exact")]
    shift: Vec<f64>,
    #[serde(with = "crate::exact")]
    sum: Vec<f64>,
    #[serde(with = "crate::exact")]
    sumsq: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct YMoments {
    n: usize,
    shift: Array1<f64>,
    sum: Array1<f64>,
    sumsq: Array1<f64>,
}

impl YMoments {
    pub(crate) fn empty(num_metrics: usize) -> Self {
        Self {
            n: 0,
            shift: Array1::zeros(num_metrics),
            sum: Array1::zeros(num_metrics),
            sumsq: Array1::zeros(num_metrics),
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
                self.shift.assign(&first);
            }
        }
        for row in y.rows() {
            for (j, &v) in row.iter().enumerate() {
                let d = v - self.shift[j];
                self.sum[j] += d;
                self.sumsq[j] += d * d;
            }
        }
        self.n += y.nrows();
    }

    pub(crate) fn num_obs(&self) -> usize {
        self.n
    }

    pub(crate) fn save(&self, work_dir: &Path) -> Result<(), ENNError> {
        let saved = SavedYMoments {
            n: self.n,
            shift: self.shift.to_vec(),
            sum: self.sum.to_vec(),
            sumsq: self.sumsq.to_vec(),
        };
        write_sidecar(work_dir, Y_MOMENTS_FILE, &saved)
    }

    pub(crate) fn load(work_dir: &Path, n: usize, num_metrics: usize) -> Option<Self> {
        let saved: SavedYMoments = read_sidecar(work_dir, Y_MOMENTS_FILE).ok().flatten()?;
        let fits = saved.n <= n
            && [&saved.shift, &saved.sum, &saved.sumsq]
                .iter()
                .all(|v| v.len() == num_metrics);
        fits.then(|| Self {
            n: saved.n,
            shift: Array1::from(saved.shift),
            sum: Array1::from(saved.sum),
            sumsq: Array1::from(saved.sumsq),
        })
    }

    pub(crate) fn mean(&self) -> Option<Array1<f64>> {
        (self.n > 0).then(|| &self.shift + &(&self.sum / self.n as f64))
    }

    fn std(&self) -> Option<Array1<f64>> {
        if self.n < 2 {
            return None;
        }
        let nf = self.n as f64;
        Some(Array1::from_iter(self.sum.iter().zip(&self.sumsq).map(|(&s, &q)| {
            let d = s / nf;
            (q / nf - d * d).max(0.0).sqrt()
        })))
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
        let (reference, base_mean) = (plain.scale(&fams)[0], plain.mean().unwrap()[0]);
        for offset in [1e3, 1e6, 1e8, 1e10] {
            let moments = YMoments::of_rows(base.mapv(|v| v + offset).view());
            let scale = moments.scale(&fams)[0];
            assert!((scale / reference - 1.0).abs() < 1e-3, "offset {offset}: {scale} vs {reference}");
            let mean = moments.mean().unwrap()[0];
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
        assert_eq!(YMoments::empty(3).mean(), None);
    }
}
