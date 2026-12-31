use ennbo_bpann::neighbor_index::DiskIndex;
use ennbo_bpann::Placement;

use super::run_store::{create_saved_run, RunRecipe};
use super::Optimizer;
use crate::error::ENNError;
use crate::layout::EnnLayout;

pub fn create_run(recipe: RunRecipe, seed: u64, placement: Placement) -> Result<Optimizer, ENNError> {
    match placement {
        Placement::InMemory(index) => recipe.build(EnnLayout::in_memory(index, false), seed),
        Placement::OnDisk { work_dir, index: DiskIndex::Lsm } => create_saved_run(recipe, seed, work_dir),
        Placement::OnDisk { index: DiskIndex::DiskAnn, .. } => Err(ENNError::InvalidParameter(
            "the optimizer supports backing_store='lsm', backing_store='flat' and backing_store='hnsw', not 'diskann'".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::RunKind;
    use ennbo_bpann::neighbor_index::MemoryIndex;
    use ndarray::{array, Axis};

    #[test]
    fn a_run_in_memory_proposes_what_a_saved_run_does_and_diskann_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let recipe = || RunRecipe::new(RunKind::Enn, array![[0.0, 1.0], [0.0, 2.0]], Some(3), Some(3), None);
        let on_disk = |name: &str, index| Placement::on_disk(dir.path().join(name), index).unwrap();
        let mut saved = create_run(recipe(), 7, on_disk("saved", DiskIndex::Lsm)).unwrap();
        let mut held = create_run(recipe(), 7, Placement::InMemory(MemoryIndex::Flat)).unwrap();
        for _ in 0..5 {
            let x = saved.ask(2).unwrap();
            assert_eq!(held.ask(2).unwrap(), x);
            let y = x.map_axis(Axis(1), |row| -row.sum()).insert_axis(Axis(1));
            saved.tell(&x.view(), &y.view(), None).unwrap();
            held.tell(&x.view(), &y.view(), None).unwrap();
        }
        assert!(saved.run_store.is_some() && held.run_store.is_none());
        let refused = create_run(recipe(), 7, on_disk("graph", DiskIndex::DiskAnn)).err().unwrap();
        assert!(refused.to_string().contains("diskann"), "{refused}");
        assert!(!dir.path().join("graph").exists());
    }
}
