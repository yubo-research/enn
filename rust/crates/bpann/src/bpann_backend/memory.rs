use super::BpannBackend;
use crate::error::BpannError;
use crate::mmap_store::MmapColumnStore;
use crate::row_outputs::NewRows;

impl BpannBackend {
    pub fn index_memory_bytes(&self) -> usize {
        match self.saves_rows() {
            true => self.index.memory_bytes(),
            false => self.index.memory_bytes() + self.columns().map(MmapColumnStore::mapped_bytes).sum::<usize>(),
        }
    }

    pub fn scan_copy_bytes(&self) -> usize {
        self.index.scan_copy_bytes()
    }

    pub fn extra_bytes_for(&self, new: NewRows) -> usize {
        self.bytes_after(new).saturating_sub(self.memory.bytes())
    }

    pub fn reserve_memory_for(&mut self, new: NewRows) -> Result<(), BpannError> {
        self.memory.grow_to(self.bytes_after(new))
    }

    pub(crate) fn record_memory(&mut self) {
        let bytes = match self.saves_rows() {
            true => self.index.page_memory_bytes(),
            false => self.index_memory_bytes(),
        };
        self.memory.record(bytes);
    }

    fn columns(&self) -> impl Iterator<Item = &MmapColumnStore> {
        [&self.train_x, &self.train_y].into_iter().chain(&self.train_yvar).chain(&self.extra_trials)
    }

    fn bytes_after(&self, new: NewRows) -> usize {
        if self.saves_rows() {
            return 0;
        }
        let rows = self.len().saturating_add(new.count);
        let mut bytes: usize = self.columns().map(|column| column.mapped_bytes_for(rows)).sum();
        if new.has_yvar && self.train_yvar.is_none() {
            bytes += MmapColumnStore::mapped_bytes_when_filled(self.num_metrics, self.len(), new.count);
        }
        if new.has_pooled_rows && self.extra_trials.is_none() {
            bytes += MmapColumnStore::mapped_bytes_when_filled(1, self.len(), new.count);
        }
        bytes.saturating_add(self.index.memory_bytes_for(rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{memory_in_use, set_memory_limit};
    use crate::neighbor_index::MemoryIndex;
    use crate::row_outputs::RowOutputs;
    use ndarray::{s, Array1, Array2};

    fn rows(n: usize, d: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, d), |(i, j)| ((i * 31 + j * 17) % 101) as f64)
    }

    fn assert_reserved_equals_held(b: &BpannBackend) {
        assert_eq!((b.memory.bytes(), memory_in_use()), (b.index_memory_bytes(), b.index_memory_bytes()), "{} rows", b.len());
    }

    #[test]
    fn the_reported_memory_covers_both_copies_of_the_rows_and_every_output() {
        let (n, d, m) = (3_000, 100, 2);
        let (x, y) = (rows(n, d), rows(n, m));
        let trials = vec![2; n];
        for (has_yvar, pooled) in [(false, false), (true, false), (true, true)] {
            let outputs = RowOutputs { y: y.view(), yvar: has_yvar.then(|| y.view()), num_trials: pooled.then_some(&trials[..]) };
            let mut b = BpannBackend::new_in_memory(MemoryIndex::Flat, &rows(0, d), &rows(0, m), None).unwrap();
            b.append_outputs(&x.view(), &outputs).unwrap();
            let values = d + m + if has_yvar { m } else { 0 } + usize::from(pooled);
            let needed = n * (8 * values + 4 * d);
            let reported = b.index_memory_bytes();
            assert!((needed..needed + needed / 7).contains(&reported), "needed {needed}, reported {reported}");
            assert_reserved_equals_held(&b);
        }
        assert_eq!(memory_in_use(), 0);
    }

    #[test]
    fn the_need_computed_before_an_addition_is_what_the_store_then_holds() {
        for d in [1, 7, 300] {
            let mut b = BpannBackend::new_in_memory(MemoryIndex::Flat, &rows(0, d), &rows(0, 1), None).unwrap();
            for (step, count) in [1, 1, 62, 1, 700, 3, 3_000, 1, 1, 5_000].into_iter().enumerate() {
                let (x, y) = (rows(count, d), rows(count, 1));
                let trials = vec![1 + (step == 5) as u64; count];
                let outputs = RowOutputs { y: y.view(), yvar: None, num_trials: Some(&trials) };
                let wanted = b.bytes_after(NewRows::of(count, &outputs));
                b.append_outputs(&x.view(), &outputs).unwrap();
                assert_eq!(b.index_memory_bytes(), wanted, "D={d} step {step}");
                assert_reserved_equals_held(&b);
            }
            b.rescale_metric(&Array1::from_elem(d, 2.0)).unwrap();
            assert_reserved_equals_held(&b);
        }
    }

    #[test]
    fn a_graph_never_holds_more_than_was_required_before_the_addition() {
        for d in [1, 300] {
            let empty = BpannBackend::new_in_memory(MemoryIndex::Hnsw, &rows(0, d), &rows(0, 1), None).unwrap();
            let mut b = empty.with_metric_learning();
            for (step, count) in [1, 1, 700, 3, 600, 1, 40].into_iter().enumerate() {
                let (x, y) = (rows(count, d), rows(count, 1));
                let outputs = RowOutputs { y: y.view(), yvar: None, num_trials: None };
                let required = b.bytes_after(NewRows::of(count, &outputs));
                b.append_outputs(&x.view(), &outputs).unwrap();
                assert!(b.index_memory_bytes() <= required, "D={d} step {step}");
                assert_reserved_equals_held(&b);
                b.rescale_metric(&Array1::from_elem(d, 2.0 + step as f64)).unwrap();
                assert!(b.index_memory_bytes() <= required, "D={d} step {step}, with the links of two metrics");
                assert_reserved_equals_held(&b);
            }
            assert!(b.stale_index_rows() > 0 || d == 1, "premise: two graphs are held");
        }
        assert_eq!(memory_in_use(), 0);
    }

    #[test]
    fn an_addition_beyond_the_limit_is_refused_and_leaves_the_store_usable() {
        let (x, y) = (rows(2_000, 50), rows(2_000, 1));
        let part = |a: &Array2<f64>, r: std::ops::Range<usize>| a.slice(s![r, ..]).to_owned();
        for index in [MemoryIndex::Flat, MemoryIndex::Hnsw] {
            let mut b = BpannBackend::new_in_memory(index, &part(&x, 0..500), &part(&y, 0..500), None).unwrap();
            set_memory_limit(Some(memory_in_use() + (100 << 10))).unwrap();
            let answers = b.search(&x.slice(s![..9, ..]), 5, false).unwrap();
            let refused = b.append_rows(&x.slice(s![500.., ..]), &y.slice(s![500.., ..]), None).unwrap_err();
            assert!(matches!(refused, BpannError::MemoryLimit(_)), "{refused}");
            assert_eq!((b.len(), b.indexed_rows()), (500, 500));
            assert_reserved_equals_held(&b);
            assert_eq!(b.search(&x.slice(s![..9, ..]), 5, false).unwrap(), answers);
            set_memory_limit(None).unwrap();
            b.append_rows(&x.slice(s![500.., ..]), &y.slice(s![500.., ..]), None).unwrap();
            assert_eq!(b.len(), 2_000);
        }
    }

    #[test]
    fn a_replacement_that_needs_a_trials_column_is_refused_before_it_changes_a_row() {
        let (n, y) = (50_000, rows(1, 1));
        let mut b = BpannBackend::new_in_memory(MemoryIndex::Flat, &rows(n, 1), &rows(n, 1), None).unwrap();
        let before = b.mmap_row_y_and_yvar(3).unwrap().0.to_vec();
        set_memory_limit(Some(memory_in_use() + 1000)).unwrap();
        let outputs = RowOutputs { y: y.view(), yvar: None, num_trials: Some(&[4]) };
        assert!(matches!(b.replace_rows(&[3], &outputs), Err(BpannError::MemoryLimit(_))));
        assert_eq!((b.mmap_row_y_and_yvar(3).unwrap().0, b.has_revised_rows()), (&before[..], false));
        set_memory_limit(None).unwrap();
        b.replace_rows(&[3], &outputs).unwrap();
        assert_eq!(b.row_trials(3).unwrap(), Some(4));
        assert_reserved_equals_held(&b);
    }
}
