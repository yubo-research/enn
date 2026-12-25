use super::EpistemicNearestNeighbors;
use crate::backend::store_still_present;
use crate::error::ENNError;

impl EpistemicNearestNeighbors {
    fn save_summaries(&mut self) -> Result<(), ENNError> {
        if !store_still_present(&self.backend) {
            return Ok(());
        }
        if self.moments_saved_obs != self.num_obs {
            self.save_moments()?;
        }
        self.save_auto_metric_sample()
    }
}

impl Drop for EpistemicNearestNeighbors {
    fn drop(&mut self) {
        if let Err(e) = self.save_summaries() {
            eprintln!("ennbo: saving the row summaries on drop failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::EnnLayout;
    use crate::reservoir::ReservoirState;
    use crate::store_files::{read_sidecar, RESERVOIR_STATE_FILE};
    use ndarray::Array2;
    use std::path::Path;

    const CAPACITY: usize = 50;

    fn rows(from: usize, to: usize, d: usize) -> (Array2<f64>, Array2<f64>) {
        let wave = |i: usize, j: usize| ((i * 37 + j * 11) as f64 * 0.618).fract();
        let x = Array2::from_shape_fn((to - from, d), |(i, j)| wave(from + i, j));
        let y = Array2::from_shape_fn((to - from, 1), |(i, _)| (6.0 * wave(from + i, 0)).sin());
        (x, y)
    }

    fn create(dir: &Path, d: usize) -> EpistemicNearestNeighbors {
        let layout = EnnLayout::new(dir, true).unwrap();
        let mut model = EpistemicNearestNeighbors::new_empty(d, 1, layout).unwrap();
        model.metric_configure(None, None, Some(CAPACITY)).unwrap();
        model
    }

    fn saved_sample(dir: &Path) -> ReservoirState {
        read_sidecar(dir, RESERVOIR_STATE_FILE).unwrap().expect("a saved sample")
    }

    fn add(model: &mut EpistemicNearestNeighbors, from: usize, to: usize) {
        let (x, y) = rows(from, to, model.num_dim());
        model.add(&x.view(), &y.view(), None).unwrap();
    }

    #[test]
    fn many_short_processes_learn_the_same_metric_as_one_long_one() {
        for d in [3, 260] {
            let dirs = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
            let mut long = create(dirs[0].path(), d);
            drop(create(dirs[1].path(), d));
            for from in (0..320).step_by(4) {
                add(&mut long, from, from + 4);
                let mut short = EpistemicNearestNeighbors::open(dirs[1].path()).unwrap();
                add(&mut short, from, from + 4);
            }
            let short = EpistemicNearestNeighbors::open(dirs[1].path()).unwrap();
            let refits = |m: &EpistemicNearestNeighbors| m.metric_snapshot().unwrap().counters.num_refits;
            assert!(refits(&long) > 1, "precondition: the metric is fitted");
            assert_eq!(refits(&short), refits(&long));
            assert_eq!(short.metric_weights(), long.metric_weights());
            drop((short, long));
            assert_eq!(saved_sample(dirs[1].path()), saved_sample(dirs[0].path()));
        }
    }

    #[test]
    fn closing_saves_the_sample_of_every_row_and_a_lost_save_is_recovered() {
        let dir = tempfile::tempdir().unwrap();
        let mut model = create(dir.path(), 2);
        add(&mut model, 0, 123);
        drop(model);
        let saved = saved_sample(dir.path());
        assert_eq!(saved.num_seen, 123);
        std::fs::remove_file(dir.path().join(RESERVOIR_STATE_FILE)).unwrap();
        drop(EpistemicNearestNeighbors::open(dir.path()).unwrap());
        assert_eq!(saved_sample(dir.path()), saved);
    }

    #[test]
    fn closing_a_removed_store_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let work_dir = dir.path().join("store");
        let mut model = create(&work_dir, 2);
        add(&mut model, 0, 10);
        std::fs::remove_dir_all(&work_dir).unwrap();
        drop(model);
        assert!(!work_dir.exists());
    }
}
