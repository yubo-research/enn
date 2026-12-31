use ennbo_bpann::NewRows;

use super::EnnBackend;
use crate::error::ENNError;

pub(crate) struct StoreMemory<'a>(pub(crate) &'a EnnBackend);

impl StoreMemory<'_> {
    pub(crate) fn extra_bytes_for(&self, new: NewRows) -> Result<usize, ENNError> {
        Ok(self.0.read()?.extra_bytes_for(new))
    }

    pub(crate) fn reserve_for(&self, new: NewRows) -> Result<(), ENNError> {
        Ok(self.0.write()?.reserve_memory_for(new)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::EnnLayout;
    use ennbo_bpann::neighbor_index::MemoryIndex;
    use ndarray::Array2;

    #[test]
    fn reserved_rows_need_no_further_memory_and_a_store_on_disk_needs_none() {
        let dir = tempfile::TempDir::new().unwrap();
        let new = NewRows { count: 5_000, ..NewRows::default() };
        for layout in [EnnLayout::in_memory(MemoryIndex::Flat, false), EnnLayout::new(dir.path(), false).unwrap()] {
            let empty = (Array2::zeros((0, 10)), Array2::zeros((0, 1)), None);
            let backend = EnnBackend::open(&layout, empty).unwrap();
            let memory = StoreMemory(&backend);
            let needed = memory.extra_bytes_for(new).unwrap();
            assert_eq!(needed >= 5_000 * (10 * 12 + 8), layout.work_dir().is_none(), "{needed}");
            memory.reserve_for(new).unwrap();
            assert_eq!(memory.extra_bytes_for(new).unwrap(), 0);
        }
    }

    #[test]
    fn a_graph_that_may_follow_a_learned_metric_needs_room_for_two() {
        let new = NewRows { count: 5_000, ..NewRows::default() };
        let needed = [false, true].map(|weighting| {
            let empty = (Array2::zeros((0, 10)), Array2::zeros((0, 1)), None);
            let backend = EnnBackend::open(&EnnLayout::in_memory(MemoryIndex::Hnsw, weighting), empty).unwrap();
            StoreMemory(&backend).extra_bytes_for(new).unwrap()
        });
        assert!(needed[1] >= needed[0] + 5_000 * 4 * 20, "{needed:?}");
    }
}
