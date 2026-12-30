use ndarray::ArrayView2;

use super::BpannBackend;
use crate::error::BpannError;
use crate::lsm::query::SearchWithYResult;
use crate::mmap_store::MmapColumnStore;
use crate::observation as obs;
use crate::row_outputs::{
    check_replaced_rows, extra_trials_column, trials_of, NewRows, Replacement, RowOutputs, REPLACED_MARKER_FILE,
    TRIALS_FILE,
};

impl BpannBackend {
    pub fn replace_rows(&mut self, rows: &[usize], outputs: &RowOutputs) -> Result<(), BpannError> {
        self.check_replacement(rows, outputs)?;
        if rows.is_empty() {
            return Ok(());
        }
        self.reserve_memory_for(NewRows { has_pooled_rows: outputs.has_pooled_rows(), ..NewRows::default() })?;
        if let Some(files) = self.files.as_ref().filter(|_| !self.outputs_replaced) {
            std::fs::write(files.work_dir.join(REPLACED_MARKER_FILE), "").map_err(crate::error::io_err)?;
        }
        self.outputs_replaced = true;
        if outputs.has_pooled_rows() {
            self.ensure_trials_column()?;
        }
        let replacement = Replacement::new(rows, outputs);
        let Some(files) = &self.files else {
            return self.apply_replacement(&replacement);
        };
        replacement.record(&files.work_dir)?;
        self.finish_interrupted_replacement()
    }

    pub fn check_replacement(&self, rows: &[usize], outputs: &RowOutputs) -> Result<(), BpannError> {
        let no_x = ndarray::Array2::zeros((rows.len(), self.num_dim));
        obs::bpann_check_append(self.append_layout(), &no_x.view(), &outputs.y, outputs.yvar.as_ref())?;
        outputs.check_trials()?;
        check_replaced_rows(rows, self.len())
    }

    pub(super) fn finish_interrupted_replacement(&mut self) -> Result<(), BpannError> {
        let Some(work_dir) = self.files.as_ref().map(|f| f.work_dir.clone()) else {
            return Ok(());
        };
        let Some(replacement) = Replacement::load(&work_dir)? else {
            return Ok(());
        };
        self.apply_replacement(&replacement)?;
        Replacement::forget(&work_dir)
    }

    fn apply_replacement(&mut self, new: &Replacement) -> Result<(), BpannError> {
        let m = self.num_metrics;
        for (i, &row) in new.rows.iter().enumerate() {
            self.train_y.write_row(row, &new.y(i, m))?;
            if let (Some(store), Some(yvar)) = (self.train_yvar.as_mut(), new.yvar(i, m)) {
                store.write_row(row, &yvar)?;
            }
            if let (Some(store), Some(extra)) = (self.extra_trials.as_mut(), new.extra_trials(i)) {
                store.write_row(row, &extra)?;
            }
        }
        Ok(())
    }

    pub fn has_revised_rows(&self) -> bool {
        self.outputs_replaced || self.extra_trials.is_some()
    }

    fn ensure_trials_column(&mut self) -> Result<(), BpannError> {
        if self.extra_trials.is_none() {
            let n = self.train_y.nrows;
            self.extra_trials = Some(match &self.files {
                Some(files) => MmapColumnStore::open_zero_filled(files.work_dir.join(TRIALS_FILE), 1, n)?,
                None => MmapColumnStore::in_memory_zero_filled(1, n)?,
            });
        }
        Ok(())
    }

    pub(super) fn append_yvar(&mut self, yvar: Option<&ArrayView2<f64>>) -> Result<(), BpannError> {
        if let Some(files) = &self.files {
            return obs::bpann_append_yvar_on_add(&files.work_dir, self.num_metrics, &mut self.train_yvar, yvar);
        }
        let Some(yvar) = yvar else {
            return Ok(());
        };
        if self.train_yvar.is_none() {
            self.train_yvar = Some(MmapColumnStore::in_memory(self.num_metrics)?);
        }
        self.train_yvar.as_mut().map_or(Ok(()), |store| store.mmap_append(yvar))
    }

    pub(super) fn append_trials(&mut self, outputs: &RowOutputs) -> Result<(), BpannError> {
        if outputs.has_pooled_rows() {
            self.ensure_trials_column()?;
        }
        match self.extra_trials.as_mut() {
            Some(store) => store.mmap_append(&extra_trials_column(outputs.num_trials, outputs.y.nrows()).view()),
            None => Ok(()),
        }
    }

    pub fn row_trials(&self, i: usize) -> Result<Option<u64>, BpannError> {
        match self.extra_trials.as_ref() {
            Some(store) => Ok(Some(trials_of(store.mmap_row_slice(i)?[0]))),
            None => Ok(None),
        }
    }

    pub fn search_with_y(
        &self,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
    ) -> Result<SearchWithYResult, BpannError> {
        let mut found = self.search_index(queries, search_k, exclude_nearest)?;
        if self.outputs_replaced {
            self.read_current_outputs(&mut found)?;
        }
        Ok(found)
    }

    fn read_current_outputs(&self, (_, idx, y): &mut SearchWithYResult) -> Result<(), BpannError> {
        let Some(y) = y else {
            return Ok(());
        };
        let mut ids: Vec<u32> = idx.iter().filter(|&&i| i >= 0).map(|&i| i as u32).collect();
        self.train_y.prefetch_rows(&mut ids);
        for (mut dst, &i) in y.rows_mut().into_iter().zip(idx.iter()) {
            if i >= 0 {
                dst.assign(&ndarray::ArrayView1::from(self.train_y.mmap_row_slice(i as usize)?));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_outputs::REPLACEMENT_JOURNAL_FILE;
    use ndarray::{array, Array2};
    use std::path::Path;
    use tempfile::TempDir;

    fn store(dir: &Path, n: usize) -> BpannBackend {
        let x = Array2::from_shape_fn((n, 2), |(i, j)| ((i * 7 + j * 11 + 1) as f64 * 0.618_033_988_75).fract());
        let y = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        let yvar = Array2::from_elem((n, 1), 0.5);
        BpannBackend::new(dir.to_path_buf(), x, y, Some(yvar)).unwrap()
    }

    fn new_outputs<'a>(y: &'a Array2<f64>, yvar: &'a Array2<f64>, trials: Option<&'a [u64]>) -> RowOutputs<'a> {
        RowOutputs { y: y.view(), yvar: Some(yvar.view()), num_trials: trials }
    }

    fn row(b: &BpannBackend, i: usize) -> (f64, f64, Option<u64>) {
        let (y, yvar) = b.mmap_row_y_and_yvar(i).unwrap();
        (y[0], yvar.unwrap()[0], b.row_trials(i).unwrap())
    }

    #[test]
    fn a_replacement_stopped_after_its_journal_was_written_is_finished_on_open() {
        let dir = TempDir::new().unwrap();
        let (y, yvar) = (array![[-1.0], [-2.0]], array![[3.0], [0.1 + 0.2]]);
        let mut b = store(dir.path(), 10);
        b.ensure_trials_column().unwrap();
        Replacement::new(&[7, 2], &new_outputs(&y, &yvar, Some(&[5, 1]))).record(dir.path()).unwrap();
        b.train_y.write_row(7, &[-1.0]).unwrap();
        drop(b);
        let b = BpannBackend::reopen(dir.path().to_path_buf()).unwrap();
        assert_eq!(row(&b, 7), (-1.0, 3.0, Some(5)));
        assert_eq!(row(&b, 2), (-2.0, 0.1 + 0.2, Some(1)));
        assert_eq!(row(&b, 3), (3.0, 0.5, Some(1)));
        assert!(!dir.path().join(REPLACEMENT_JOURNAL_FILE).exists());
    }

    #[test]
    fn a_rejected_replacement_changes_nothing() {
        let dir = TempDir::new().unwrap();
        let mut b = store(dir.path(), 5);
        let (y, yvar) = (array![[-1.0], [-2.0]], array![[3.0], [4.0]]);
        let good = new_outputs(&y, &yvar, None);
        let without_yvar = RowOutputs { yvar: None, ..good };
        for (rows, outputs) in [
            (vec![1, 5], good),
            (vec![1, 1], good),
            (vec![1], good),
            (vec![1, 2], without_yvar),
            (vec![1, 2], new_outputs(&y, &yvar, Some(&[1]))),
            (vec![1, 2], new_outputs(&y, &yvar, Some(&[1, 0]))),
        ] {
            assert!(b.replace_rows(&rows, &outputs).is_err(), "{rows:?} {outputs:?}");
        }
        assert!((0..5).all(|i| row(&b, i) == (i as f64, 0.5, None)));
        assert!(!b.has_revised_rows());
        assert!(!dir.path().join(REPLACED_MARKER_FILE).exists());
    }

    #[test]
    fn searches_return_replaced_values_from_leaves_of_any_age() {
        let dir = TempDir::new().unwrap();
        let n = 30_000;
        let mut b = store(dir.path(), n);
        let queries = b.train_rows_at(&[11, 29_000]).unwrap().0;
        let (y, yvar) = (array![[-1.0], [-2.0]], array![[3.0], [4.0]]);
        b.replace_rows(&[11, 29_000], &new_outputs(&y, &yvar, None)).unwrap();
        let nearest = |b: &BpannBackend| {
            let (_, idx, y) = b.search_with_y(&queries.view(), 1, false).unwrap();
            (idx, y.unwrap())
        };
        assert_eq!(nearest(&b), (array![[11], [29_000]], y.clone()));
        let more = Array2::from_shape_fn((n, 2), |(i, j)| 2.0 + (i * 2 + j) as f64);
        let ones = Array2::ones((n, 1));
        b.append_rows(&more.view(), &ones.view(), Some(&ones.view())).unwrap();
        assert_eq!(nearest(&b), (array![[11], [29_000]], y.clone()));
        drop(b);
        let b = BpannBackend::reopen(dir.path().to_path_buf()).unwrap();
        assert_eq!(nearest(&b), (array![[11], [29_000]], y));
    }

    #[test]
    fn rows_have_one_trial_unless_told_otherwise() {
        let dir = TempDir::new().unwrap();
        let mut b = store(dir.path(), 100);
        assert_eq!(b.row_trials(3).unwrap(), None);
        let (y, yvar) = (array![[4.0]], array![[0.0]]);
        b.append_outputs(&array![[0.5, 0.5]].view(), &new_outputs(&y, &yvar, Some(&[9]))).unwrap();
        b.append_rows(&array![[0.6, 0.5]].view(), &y.view(), Some(&yvar.view())).unwrap();
        let trials = |b: &BpannBackend| [0, 99, 100, 101].map(|i| b.row_trials(i).unwrap().unwrap());
        assert_eq!(trials(&b), [1, 1, 9, 1]);
        b.replace_rows(&[100], &new_outputs(&y, &yvar, None)).unwrap();
        b.replace_rows(&[0], &new_outputs(&y, &yvar, Some(&[3]))).unwrap();
        drop(b);
        let b = BpannBackend::reopen(dir.path().to_path_buf()).unwrap();
        assert_eq!(trials(&b), [3, 1, 9, 1]);
    }
}
