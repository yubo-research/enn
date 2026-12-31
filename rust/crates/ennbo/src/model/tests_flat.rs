use ennbo_bpann::neighbor_index::MemoryIndex;
use ndarray::{s, Array2};
use tempfile::TempDir;

use super::EpistemicNearestNeighbors;
use crate::layout::EnnLayout;
use crate::metric_auto::DISK_RESERVOIR_ABOVE_NUM_DIM;
use crate::{ENNParams, PosteriorFlags};

const MANY_DIMS: usize = DISK_RESERVOIR_ABOVE_NUM_DIM + 1;
const NUM_ROWS_FOR_A_FIT: usize = 101;

fn rows(n: usize, d: usize) -> (Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_fn((n, d), |(i, j)| ((i * 37 + j * 11 + i * j) as f64 * 0.618_034).fract());
    let y = Array2::from_shape_fn((n, 1), |(i, _)| (6.0 * x[[i, 0]]).sin());
    (x, y)
}

fn grown(layout: EnnLayout, in_first_batch: usize, x: &Array2<f64>, y: &Array2<f64>) -> EpistemicNearestNeighbors {
    let head = |a: &Array2<f64>| a.slice(s![..in_first_batch, ..]).to_owned();
    let mut model = EpistemicNearestNeighbors::new(head(x), head(y), None, layout).unwrap();
    for i in in_first_batch..x.nrows() {
        model.add(&x.slice(s![i..i + 1, ..]), &y.slice(s![i..i + 1, ..]), None).unwrap();
    }
    model
}

fn assert_flat_learns_and_predicts_like_disk((n, d): (usize, usize), in_first_batch: usize) {
    let (x, y) = rows(n, d);
    let params = ENNParams::new(5, 1.0, 0.1).unwrap();
    let dir = TempDir::new().unwrap();
    let disk = grown(EnnLayout::new(dir.path(), true).unwrap(), in_first_batch, &x, &y);
    let flat = grown(EnnLayout::in_memory(MemoryIndex::Flat, true), in_first_batch, &x, &y);
    assert!(flat.metric_snapshot().unwrap().counters.num_refits > 0, "premise: the metric is fitted");
    assert_eq!(flat.metric_weights(), disk.metric_weights());
    assert_eq!(flat.y_scale(), disk.y_scale());
    let predict = |m: &EpistemicNearestNeighbors| {
        m.posterior(&x.slice(s![..30, ..]), &params, &PosteriorFlags::new()).unwrap()
    };
    assert_eq!(predict(&flat), predict(&disk));
}

#[test]
fn a_flat_model_learns_the_same_metric_and_predicts_the_same_as_a_disk_model() {
    for in_first_batch in [0, 105] {
        assert_flat_learns_and_predicts_like_disk((200, 3), in_first_batch);
    }
}

#[test]
fn a_flat_model_with_many_dimensions_learns_like_a_disk_model_from_single_rows() {
    assert_flat_learns_and_predicts_like_disk((NUM_ROWS_FOR_A_FIT, MANY_DIMS), 0);
}

#[test]
fn a_flat_model_with_many_dimensions_learns_like_a_disk_model_from_a_batch() {
    assert_flat_learns_and_predicts_like_disk((NUM_ROWS_FOR_A_FIT + 1, MANY_DIMS), NUM_ROWS_FOR_A_FIT);
}

#[test]
fn a_flat_model_cannot_be_saved() {
    let (x, y) = rows(10, 2);
    let model = grown(EnnLayout::in_memory(MemoryIndex::Flat, false), 10, &x, &y);
    assert!(model.persist_index_to_disk().unwrap_err().to_string().contains("cannot be saved"));
}
