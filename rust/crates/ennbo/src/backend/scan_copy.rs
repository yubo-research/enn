use ndarray::Array2;

use super::EnnBackend;
use crate::error::ENNError;

pub(crate) struct ScanCopy<'a>(pub(crate) &'a EnnBackend);

impl ScanCopy<'_> {
    pub(crate) fn bytes(&self) -> Result<usize, ENNError> {
        Ok(self.0.read()?.scan_copy_bytes())
    }

    pub(crate) fn free_and_read_rows(&self, ids: &[usize]) -> Result<(Array2<f64>, Array2<f64>), ENNError> {
        self.0.write()?.free_scan_copy();
        self.0.scattered_rows(ids)
    }

    pub(crate) fn restore(&self) -> Result<(), ENNError> {
        Ok(self.0.write()?.rebuild_scan_copy()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::EnnLayout;
    use ennbo_bpann::neighbor_index::MemoryIndex;
    use ndarray::array;

    #[test]
    fn rows_are_read_for_a_fit_without_a_scan_copy_and_only_a_flat_store_has_one() {
        let dir = tempfile::TempDir::new().unwrap();
        let layouts = [EnnLayout::in_memory(MemoryIndex::Flat, false), EnnLayout::new(dir.path(), false).unwrap()];
        for (layout, left) in layouts.iter().zip([0, 3]) {
            let rows = (array![[0.0], [1.0], [2.0]], array![[5.0], [6.0], [7.0]], None);
            let backend = EnnBackend::open(layout, rows).unwrap();
            let nearest = || backend.search(&array![[1.9]].view(), 2, false).unwrap().1;
            let copy_bytes = ScanCopy(&backend).bytes().unwrap();
            assert_eq!(copy_bytes > 0, layout.work_dir().is_none());
            assert_eq!(ScanCopy(&backend).free_and_read_rows(&[2, 0]).unwrap(), (array![[2.0], [0.0]], array![[7.0], [5.0]]));
            assert_eq!(ScanCopy(&backend).bytes().unwrap(), 0);
            assert_eq!((backend.indexed_rows().unwrap(), nearest()), (left, array![[2, 1]]));
            ScanCopy(&backend).restore().unwrap();
            assert_eq!((backend.indexed_rows().unwrap(), nearest()), (3, array![[2, 1]]));
            assert_eq!(ScanCopy(&backend).bytes().unwrap(), copy_bytes);
        }
    }
}
