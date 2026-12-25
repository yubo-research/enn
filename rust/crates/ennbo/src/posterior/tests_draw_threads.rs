use std::collections::HashSet;
use std::sync::Mutex;
use std::thread::ThreadId;

use ndarray::{Array2, Array3};

use super::*;
use crate::test_helpers::test_epistemic_model_exact_unit_square;

const SMALL: SeedWork = SeedWork { normals: 10, weighted_terms: 10 };
const LARGE: SeedWork = SeedWork { normals: 10_000, weighted_terms: 10_000 };

fn filled(work: &SeedWork, seeds: &[i64]) -> (Vec<f64>, HashSet<ThreadId>) {
    let threads = Mutex::new(HashSet::new());
    let mut draws = vec![0.0; seeds.len() * 3];
    fill_seed_rows(&mut draws, seeds, work, |cache, row, seed| {
        threads.lock().unwrap().insert(std::thread::current().id());
        cache[0] = seed as f64;
        for (j, v) in row.iter_mut().enumerate() {
            *v = 10.0 * cache[0] + j as f64;
        }
    });
    (draws, threads.into_inner().unwrap())
}

#[test]
fn a_small_draw_stays_on_the_calling_thread() {
    let (_, threads) = filled(&SMALL, &[1, 2, 3]);
    assert_eq!(threads, HashSet::from([std::thread::current().id()]));
}

#[test]
fn a_large_draw_leaves_the_calling_thread() {
    let (_, threads) = filled(&LARGE, &[1, 2, 3]);
    assert!(!threads.contains(&std::thread::current().id()));
}

#[test]
fn both_paths_give_each_seed_its_own_row() {
    let want = vec![40.0, 41.0, 42.0, 70.0, 71.0, 72.0];
    assert_eq!(filled(&SMALL, &[4, 7]).0, want);
    assert_eq!(filled(&LARGE, &[4, 7]).0, want);
}

#[test]
fn one_seed_is_never_worth_threads() {
    assert!(!LARGE.is_worth_threads(1));
    assert!(LARGE.is_worth_threads(2));
}

#[test]
fn no_seeds_or_empty_rows_fill_nothing() {
    assert!(filled(&SMALL, &[]).0.is_empty());
    fill_seed_rows(&mut [], &[1, 2], &SMALL, |_, _, _| panic!("no row to fill"));
}

#[test]
fn a_seeds_draw_does_not_depend_on_how_many_seeds_share_the_call() {
    let model = test_epistemic_model_exact_unit_square();
    let (n, k) = (200, 4);
    let internals = DrawInternals::new(
        vec![vec![0, 1, 2, 3]; n],
        Array3::from_elem((n, k, 1), 0.25),
        Array2::from_elem((n, 1), 0.5),
        Array2::from_shape_fn((n, 1), |(i, _)| i as f64),
        Array2::ones((n, 1)),
        Array2::ones((n, 1)),
        Array2::zeros((n, 1)),
    );
    let seeds: Vec<i64> = (0..300).collect();
    let work = SeedWork { normals: k, weighted_terms: n * k };
    assert!(work.is_worth_threads(seeds.len()));
    let together = draw_from_internals(&model, &internals, &seeds).unwrap();
    for &seed in &[0i64, 1, 299] {
        let alone = draw_from_internals(&model, &internals, &[seed]).unwrap();
        assert_eq!(together.index_axis(ndarray::Axis(0), seed as usize), alone.index_axis(ndarray::Axis(0), 0));
    }
}
