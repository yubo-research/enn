use ennbo_bpann::memory::require_available;
use ennbo_bpann::NewRows;

use super::EpistemicNearestNeighbors;
use crate::backend::{ScanCopy, StoreMemory};
use crate::error::ENNError;
use crate::layout::EnnLayout;
use crate::metric_auto::MetricNeed;

impl EpistemicNearestNeighbors {
    pub(crate) fn require_memory_for_first_rows(
        layout: &EnnLayout,
        (num_dim, num_metrics): (usize, usize),
        new: NewRows,
    ) -> Result<(), ENNError> {
        if layout.work_dir().is_some() {
            return Ok(());
        }
        Self::new_empty(num_dim, num_metrics, layout.clone())?.require_memory_for(new, false)
    }

    pub(super) fn require_memory_for(&self, new: NewRows, replaces_rows: bool) -> Result<(), ENNError> {
        let store = StoreMemory(&self.backend).extra_bytes_for(new)?;
        let Some(metric) = &self.auto_metric else {
            return Ok(require_available(store)?);
        };
        let MetricNeed { sample_growth, fit } = metric.need_for(new.count, replaces_rows);
        let batch = new.count * (self.num_dim + self.num_metrics) * std::mem::size_of::<f64>();
        let fitting = match fit {
            Some(fit) if fit.frees_the_scan_copy => fit.bytes.saturating_sub(ScanCopy(&self.backend).bytes()?),
            Some(fit) => fit.bytes,
            None => 0,
        };
        let peak = sample_growth.saturating_add(store.max(batch.saturating_add(fitting)));
        Ok(require_available(peak)?)
    }

    pub(super) fn memory_bytes(&self) -> Result<usize, ENNError> {
        let sample = self.auto_metric.as_ref().map_or(0, crate::metric_auto::AutoMetric::memory_bytes);
        Ok(self.backend.index_memory_bytes()? + sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric_auto::{AUTO_RESERVOIR_CAPACITY, DISK_RESERVOIR_ABOVE_NUM_DIM};
    use crate::{ENNParams, PosteriorFlags};
    use ennbo_bpann::neighbor_index::MemoryIndex;
    use ennbo_bpann::memory::{memory_in_use, set_memory_limit};
    use ndarray::{s, Array2};

    const MANY_DIMS: usize = DISK_RESERVOIR_ABOVE_NUM_DIM + 1;
    const FIRST_FIT_ROWS: usize = 100;

    fn rows(n: usize, d: usize) -> (Array2<f64>, Array2<f64>) {
        let x = Array2::from_shape_fn((n, d), |(i, j)| ((i * 37 + j * 11 + i * j) as f64 * 0.618_034).fract());
        let y = x.slice(s![.., ..1]).mapv(|v| (6.0 * v).sin());
        (x, y)
    }

    fn flat_of(x: &Array2<f64>, y: &Array2<f64>) -> EpistemicNearestNeighbors {
        EpistemicNearestNeighbors::new(x.clone(), y.clone(), None, EnnLayout::in_memory(MemoryIndex::Flat, true)).unwrap()
    }

    fn num_refits(model: &EpistemicNearestNeighbors) -> usize {
        model.metric_snapshot().unwrap().counters.num_refits
    }

    fn assert_holds_only_the_rows_and_a_full_scan_copy(model: &EpistemicNearestNeighbors) {
        let sample = model.auto_metric.as_ref().unwrap().memory_bytes();
        assert_eq!((sample, model.backend.pending_rows().unwrap()), (0, 0), "sample bytes, rows missing in the scan copy");
        assert_eq!(model.memory_bytes().unwrap(), memory_in_use());
    }

    #[test]
    fn after_a_fit_in_many_dimensions_the_sample_is_gone_and_the_scan_copy_is_whole() {
        let (x, y) = rows(FIRST_FIT_ROWS + 31, MANY_DIMS);
        let mut model = flat_of(&x.slice(s![..FIRST_FIT_ROWS, ..]).to_owned(), &y.slice(s![..FIRST_FIT_ROWS, ..]).to_owned());
        assert_eq!(num_refits(&model), 1);
        assert_holds_only_the_rows_and_a_full_scan_copy(&model);
        model.add(&x.slice(s![FIRST_FIT_ROWS.., ..]), &y.slice(s![FIRST_FIT_ROWS.., ..]), None).unwrap();
        assert_eq!(num_refits(&model), 2);
        assert_holds_only_the_rows_and_a_full_scan_copy(&model);
    }

    #[test]
    fn a_fit_after_a_replacement_leaves_a_whole_scan_copy_even_if_the_metric_stays() {
        let (x, _) = rows(FIRST_FIT_ROWS, 3);
        let constant = Array2::zeros((FIRST_FIT_ROWS, 1));
        let mut model = flat_of(&x, &constant);
        let (refits, scale) = (num_refits(&model), model.metric_scale());
        let outputs = ennbo_bpann::RowOutputs { y: constant.slice(s![..1, ..]), yvar: None, num_trials: None };
        model.replace_rows(&[0], &outputs).unwrap();
        assert_eq!((num_refits(&model), model.metric_scale()), (refits + 1, scale), "premise: fitted again, same metric");
        assert_eq!(model.backend.pending_rows().unwrap(), 0);
    }

    #[test]
    fn an_addition_whose_fit_exceeds_the_limit_is_refused_and_changes_nothing() {
        for d in [3, MANY_DIMS] {
            let (x, y) = rows(FIRST_FIT_ROWS + 1, d);
            let head = |a: &Array2<f64>, n: usize| a.slice(s![..n, ..]).to_owned();
            let mut model = flat_of(&head(&x, FIRST_FIT_ROWS - 1), &head(&y, FIRST_FIT_ROWS - 1));
            let params = ENNParams::new(5, 1.0, 0.1).unwrap();
            let predict = |m: &EpistemicNearestNeighbors| m.posterior(&x.view(), &params, &PosteriorFlags::new()).unwrap();
            let (before, held) = (predict(&model), memory_in_use());
            set_memory_limit(Some(held + (300 << 10))).unwrap();
            let (x1, y1) = (x.slice(s![FIRST_FIT_ROWS - 1..FIRST_FIT_ROWS, ..]), y.slice(s![FIRST_FIT_ROWS - 1..FIRST_FIT_ROWS, ..]));
            let refused = model.add(&x1, &y1, None).unwrap_err();
            assert!(matches!(refused, ENNError::MemoryLimit(_)), "D={d}: {refused}");
            assert_eq!((model.len(), num_refits(&model), memory_in_use()), (FIRST_FIT_ROWS - 1, 0, held), "D={d}");
            assert_eq!(model.metric_snapshot().unwrap().num_seen, FIRST_FIT_ROWS - 1, "D={d}");
            assert_eq!(predict(&model), before, "D={d}");
            set_memory_limit(None).unwrap();
            model.add(&x1, &y1, None).unwrap();
            assert_eq!(predict(&model), predict(&flat_of(&head(&x, FIRST_FIT_ROWS), &head(&y, FIRST_FIT_ROWS))), "D={d}");
        }
    }

    #[test]
    fn a_model_counts_its_sample_and_gives_everything_back() {
        let (x, y) = rows(700, 10);
        let model = flat_of(&x, &y);
        let sample = model.auto_metric.as_ref().unwrap().memory_bytes();
        assert!((700 * 11 * 8..=AUTO_RESERVOIR_CAPACITY * 11 * 8).contains(&sample), "{sample}");
        assert_eq!(model.memory_bytes().unwrap(), sample + model.backend.index_memory_bytes().unwrap());
        assert_eq!(memory_in_use(), model.memory_bytes().unwrap());
        drop(model);
        assert_eq!(memory_in_use(), 0);
    }

    #[test]
    fn first_rows_beyond_the_limit_are_refused_before_a_model_exists() {
        let new = NewRows { count: 1_000, ..NewRows::default() };
        set_memory_limit(Some(1 << 20)).unwrap();
        for weighting in [false, true] {
            let check = |new| EpistemicNearestNeighbors::require_memory_for_first_rows(&EnnLayout::in_memory(MemoryIndex::Flat, weighting), (1_000, 1), new);
            assert!(matches!(check(new), Err(ENNError::MemoryLimit(_))));
            check(NewRows { count: 10, ..new }).unwrap();
        }
        let (x, y) = rows(1_000, 1_000);
        let refused = EpistemicNearestNeighbors::new(x, y, None, EnnLayout::in_memory(MemoryIndex::Flat, false));
        assert!(matches!(refused, Err(ENNError::MemoryLimit(_))));
        assert_eq!(memory_in_use(), 0);
    }
}
