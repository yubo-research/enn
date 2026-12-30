use super::{RowReservoir, XRows};

impl RowReservoir {
    pub(crate) fn leave_values_in_store(&mut self) {
        self.values_kept_by_store = true;
        self.drop_stored_values();
    }

    pub(crate) fn drop_stored_values(&mut self) {
        if self.values_kept_by_store {
            self.values_deferred = true;
            self.xs = XRows::Memory(Vec::new());
            self.ys = Vec::new();
            self.record_memory();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_left_in_the_store_are_held_only_between_loading_and_dropping() {
        let mut r = RowReservoir::new(2, 1, 1, 0).unwrap();
        r.leave_values_in_store();
        for v in [1.0, 2.0] {
            r.push_row(&[v], &[-v]).unwrap();
        }
        for _ in 0..2 {
            assert!(r.x().is_err());
            r.load_deferred_values(|ids| Ok((ids.iter().map(|&i| i as f64 + 1.0).collect(), vec![0.5; ids.len()]))).unwrap();
            assert_eq!((r.x().unwrap(), r.y()), (vec![1.0, 2.0], &[0.5, 0.5][..]));
            r.drop_stored_values();
        }
    }
}
