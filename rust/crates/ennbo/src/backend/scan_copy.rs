use ennbo_bpann::neighbor_index::IndexKind;
use ennbo_bpann::{BpannBackend, BpannError};

use super::EnnBackend;
use crate::error::ENNError;

pub(crate) struct ScanCopy<'a>(pub(crate) &'a EnnBackend);

impl ScanCopy<'_> {
    pub(crate) fn free_for_metric_fit(&self) -> Result<(), ENNError> {
        self.if_flat(BpannBackend::mark_index_stale)
    }

    pub(crate) fn restore(&self) -> Result<(), ENNError> {
        self.if_flat(BpannBackend::ensure_index_sync)
    }

    fn if_flat(&self, act: impl FnOnce(&mut BpannBackend) -> Result<(), BpannError>) -> Result<(), ENNError> {
        let mut store = self.0.write()?;
        match store.index_kind() {
            IndexKind::Flat => Ok(act(&mut store)?),
            IndexKind::Lsm | IndexKind::DiskAnn => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::EnnLayout;
    use ndarray::array;

    #[test]
    fn only_a_flat_store_frees_its_copy_and_it_answers_without_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let layouts = [EnnLayout::in_memory(false), EnnLayout::new(dir.path(), false).unwrap()];
        for (layout, left) in layouts.iter().zip([0, 3]) {
            let rows = (array![[0.0], [1.0], [2.0]], array![[5.0], [6.0], [7.0]], None);
            let backend = EnnBackend::open(layout, rows, false).unwrap();
            let nearest = || backend.search(&array![[1.9]].view(), 2, false).unwrap().1;
            ScanCopy(&backend).free_for_metric_fit().unwrap();
            assert_eq!((backend.indexed_rows().unwrap(), nearest()), (left, array![[2, 1]]));
            ScanCopy(&backend).restore().unwrap();
            assert_eq!((backend.indexed_rows().unwrap(), nearest()), (3, array![[2, 1]]));
        }
    }
}
