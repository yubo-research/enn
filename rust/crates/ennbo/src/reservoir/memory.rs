use super::{RowReservoir, XRows, READ_CHUNK_ROWS};

const VALUE_BYTES: usize = std::mem::size_of::<f64>();
const CHUNK_COPIES: usize = 4;

fn grown_values(held: usize, width: usize, next_rows: usize, max_rows: usize) -> usize {
    if held >= next_rows * width {
        return held;
    }
    (held / width.max(1)).saturating_mul(2).max(next_rows).max(256).min(max_rows) * width
}

fn reserve_values(v: &mut Vec<f64>, values: usize) {
    v.reserve_exact(values.saturating_sub(v.len()));
}

impl RowReservoir {
    pub(crate) fn memory_bytes(&self) -> usize {
        let xs = match &self.xs {
            XRows::Memory(xs) => xs.capacity(),
            XRows::Disk(_) => 0,
        };
        (xs + self.ys.capacity()) * VALUE_BYTES
    }

    pub(super) fn record_memory(&mut self) {
        self.memory.record(self.memory_bytes());
    }

    pub(super) fn ensure_row_capacity(&mut self, next_rows: usize) {
        let (x_values, y_values) = self.values_held_for(next_rows);
        if let XRows::Memory(xs) = &mut self.xs {
            reserve_values(xs, x_values);
        }
        reserve_values(&mut self.ys, y_values);
        self.record_memory();
    }

    fn values_held_for(&self, rows: usize) -> (usize, usize) {
        let xs = match &self.xs {
            XRows::Memory(xs) => grown_values(xs.capacity(), self.num_dim, rows, self.capacity),
            XRows::Disk(_) => 0,
        };
        (xs, grown_values(self.ys.capacity(), self.num_outputs, rows, self.capacity))
    }

    pub(crate) fn rows_after(&self, added: usize) -> usize {
        self.len.saturating_add(added).min(self.capacity)
    }

    pub(crate) fn growth_for(&self, added: usize) -> usize {
        if self.values_kept_by_store {
            return 0;
        }
        let (xs, ys) = self.values_held_for(self.rows_after(added));
        ((xs + ys) * VALUE_BYTES).saturating_sub(self.memory_bytes())
    }

    pub(crate) fn frees_the_scan_copy_to_fit(&self) -> bool {
        self.values_deferred || self.values_kept_by_store
    }

    pub(crate) fn bytes_loaded_to_fit(&self, added: usize) -> usize {
        let rows = self.rows_after(added);
        let values = match (&self.xs, self.values_kept_by_store) {
            (XRows::Disk(_), _) => rows * self.num_dim,
            (XRows::Memory(_), true) => rows * (self.num_dim + self.num_outputs),
            (XRows::Memory(_), false) => 0,
        };
        let chunk = match self.frees_the_scan_copy_to_fit() {
            true => CHUNK_COPIES * rows.min(READ_CHUNK_ROWS) * (self.num_dim + self.num_outputs),
            false => 0,
        };
        (values + chunk) * VALUE_BYTES
    }
}
