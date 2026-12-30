use ndarray::{concatenate, s, Array1, Array2, Axis};
use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use tempfile::TempDir;

use crate::distance::ScaledMetric;
use crate::neighbor_index::IndexKind;
use crate::{BpannBackend, RowOutputs};

fn uniform(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Array2::from_shape_fn((n, d), |_| rng.random::<f64>())
}

fn numbered(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 1), |(i, _)| i as f64)
}

fn flat(x: &Array2<f64>) -> BpannBackend {
    BpannBackend::new_in_memory(x, &numbered(x.nrows()), None).unwrap()
}

fn sorted_distances(x: &Array2<f64>, query: &[f64], metric: &ScaledMetric) -> Vec<(f64, i64)> {
    let dist = |i: usize| metric.sq_dist(query, x.row(i).to_slice().unwrap());
    let mut all: Vec<(f64, i64)> = (0..x.nrows()).map(|i| (dist(i), i as i64)).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all
}

fn assert_exact(b: &BpannBackend, x: &Array2<f64>, queries: &Array2<f64>, k: usize, scale: Option<&[f64]>) {
    let metric = scale.map_or_else(|| ScaledMetric::unscaled(x.ncols()), ScaledMetric::scaled);
    let (dist, idx, y) = b.search_with_y(&queries.view(), k, false).unwrap();
    let (k, y) = (k.min(x.nrows()), y.unwrap());
    assert_eq!(idx.dim(), (queries.nrows(), k));
    for (q, query) in queries.rows().into_iter().enumerate() {
        let want = sorted_distances(x, query.to_slice().unwrap(), &metric);
        for (j, &(d, i)) in want[..k].iter().enumerate() {
            let got = (dist[[q, j]], idx[[q, j]], y[[q * k + j, 0]]);
            assert_eq!(got, (d, i, i as f64), "{} rows, D={}, query {q}, neighbour {j}", x.nrows(), x.ncols());
        }
    }
}

#[test]
fn neighbors_equal_a_full_sort_at_every_size_and_dimension() {
    for d in [1, 3, 10, 16, 17, 100] {
        let x = uniform(9_000, d, d as u64);
        for n in [1, 9, 10, 15, 16, 17, 255, 257, 700, 9_000] {
            let x = x.slice(s![..n, ..]).to_owned();
            for num_queries in [1, 13] {
                assert_exact(&flat(&x), &x, &uniform(num_queries, d, 99), 10, None);
            }
        }
    }
}

#[test]
fn a_scan_over_many_blocks_is_exact_for_rows_that_converge_and_for_wide_offsets() {
    let (n, d) = (40_000, 5);
    let noise = uniform(n, d, 3);
    let converging = Array2::from_shape_fn((n, d), |(i, j)| 0.5 + (noise[[i, j]] - 0.5) / (1.0 + i as f64 / 100.0));
    let offset = noise.mapv(|v| 1e6 + v);
    let tiny = noise.mapv(|v| v * 1e-30);
    for x in [converging, offset, tiny] {
        let queries = concatenate![Axis(0), x.slice(s![..7, ..]), x.slice(s![n - 7.., ..])];
        assert_exact(&flat(&x), &x, &queries, 10, None);
    }
}

#[test]
fn a_store_of_more_than_64_blocks_is_scanned_to_the_end() {
    let (n, d) = (2_400, 2_000);
    let x = Array2::from_shape_fn((n, d), |(i, j)| ((i * 31 + j * 17) % 101) as f64 + if j == 0 { i as f64 } else { 0.0 });
    assert_exact(&flat(&x), &x, &x.slice(s![..2, ..]).to_owned(), 3, None);
}

#[test]
fn ties_go_to_the_oldest_rows() {
    let x = Array2::from_shape_fn((5_000, 2), |(i, _)| f64::from(u8::from(i % 7 == 3)));
    let b = flat(&x);
    assert_exact(&b, &x, &Array2::from_elem((8, 2), 1.0), 12, None);
    let grid = Array2::from_shape_fn((4_096, 3), |(i, j)| ((i >> (4 * j)) % 16) as f64);
    assert_exact(&flat(&grid), &grid, &grid.slice(s![100..140, ..]).to_owned(), 20, None);
}

#[test]
fn distances_that_differ_only_in_double_precision_are_told_apart() {
    let x = Array2::from_shape_fn((3_000, 4), |(i, j)| 1.0 + ((i * 1_009) % 3_000) as f64 * 1e-13 + j as f64);
    let queries = x.slice(s![..20, ..]).mapv(|v| v + 0.3);
    assert_exact(&flat(&x), &x, &queries, 10, None);
}

#[test]
fn values_beyond_single_precision_do_not_change_the_answer() {
    let mut x = uniform(2_000, 3, 5);
    x[[0, 0]] = 1e200;
    x[[1, 1]] = -1e39;
    x[[1_500, 2]] = 3e19;
    let mut queries = uniform(9, 3, 6);
    queries[[0, 0]] = 1e200;
    queries[[1, 1]] = -1e39;
    queries[[2, 2]] = 3e19;
    let scale = [1e-3, 1e3, 1.0];
    let mut b = flat(&x);
    assert_exact(&b, &x, &queries, 5, None);
    b.rescale_metric(&Array1::from(scale.to_vec())).unwrap();
    assert_exact(&b, &x, &queries, 5, Some(&scale));
}

#[test]
fn rows_added_one_at_a_time_under_a_changing_metric_stay_exact() {
    let (n, d) = (1_200, 20);
    let (x, y, queries) = (uniform(n, d, 7), numbered(n), uniform(20, d, 8));
    let mut b = flat(&x.slice(s![..0, ..]).to_owned());
    let mut scale: Option<Vec<f64>> = None;
    for i in 0..n {
        b.append_rows(&x.slice(s![i..i + 1, ..]), &y.slice(s![i..i + 1, ..]), None).unwrap();
        if [100, 600].contains(&i) {
            scale = Some((0..d).map(|j| if (j + i / 100) % 5 == 0 { 0.1 } else { 30.0 }).collect());
            b.rescale_metric(&Array1::from(scale.clone().unwrap())).unwrap();
        }
        if [0, 50, 100, 101, 599, 600, n - 1].contains(&i) {
            assert_exact(&b, &x.slice(s![..=i, ..]).to_owned(), &queries, 10, scale.as_deref());
        }
    }
    assert_eq!((b.indexed_rows(), b.pending_rows()), (n, 0));
    b.mark_index_stale().unwrap();
    assert_exact(&b, &x, &queries, 10, scale.as_deref());
    b.ensure_index_sync().unwrap();
    assert_exact(&b, &x, &queries, 10, scale.as_deref());
}

#[test]
fn flat_answers_like_the_disk_store_wherever_that_store_scans_every_row() {
    let dir = TempDir::new().unwrap();
    let mut x = uniform(300, 4, 11);
    let first = x.row(0).to_owned();
    x.row_mut(7).assign(&first);
    let yvar = numbered(300);
    let mut disk = BpannBackend::new(dir.path().to_path_buf(), x.clone(), numbered(300), Some(yvar.clone())).unwrap();
    let mut memory = BpannBackend::new_in_memory(&x, &numbered(300), Some(&yvar)).unwrap();
    let new_y = Array2::from_elem((2, 1), -5.0);
    let outputs = RowOutputs { y: new_y.view(), yvar: Some(new_y.view()), num_trials: Some(&[4, 1]) };
    let more = uniform(2, 4, 12);
    let queries = concatenate![Axis(0), x.slice(s![..20, ..]), uniform(20, 4, 13)];
    for b in [&mut disk, &mut memory] {
        b.replace_rows(&[3, 150], &outputs).unwrap();
        b.append_outputs(&more.view(), &outputs).unwrap();
        assert!(b.replace_rows(&[9_999, 0], &outputs).is_err());
    }
    for exclude_nearest in [false, true] {
        for k in [1, 5, 301, 302, 400] {
            let answers = [&disk, &memory].map(|b| b.search_with_y(&queries.view(), k, exclude_nearest).unwrap());
            assert_eq!(answers[0], answers[1], "k={k} exclude_nearest={exclude_nearest}");
        }
    }
    for i in [0, 3, 150, 300, 301] {
        assert_eq!(disk.mmap_row_y_and_yvar(i).unwrap(), memory.mmap_row_y_and_yvar(i).unwrap());
        assert_eq!(disk.row_trials(i).unwrap(), memory.row_trials(i).unwrap());
    }
    assert_eq!(disk.train_rows_at(&[301, 5]).unwrap(), memory.train_rows_at(&[301, 5]).unwrap());
}

#[test]
fn empty_stores_and_empty_batches_find_nothing() {
    let mut b = flat(&uniform(0, 3, 1));
    assert_eq!(b.search(&uniform(4, 3, 2).view(), 5, true).unwrap().1.dim(), (4, 0));
    b.append_rows(&uniform(1, 3, 1).view(), &numbered(1).view(), None).unwrap();
    assert_eq!(b.search(&uniform(4, 3, 2).view(), 5, false).unwrap().1.dim(), (4, 1));
    assert_eq!(b.search(&uniform(4, 3, 2).view(), 0, false).unwrap().1.dim(), (4, 0));
    assert_eq!(b.search(&uniform(0, 3, 2).view(), 5, false).unwrap().1.dim(), (0, 0));
}

#[test]
fn a_flat_store_has_no_directory_and_a_directory_never_holds_one() {
    let dir = TempDir::new().unwrap();
    let mut b = flat(&uniform(10, 2, 1));
    assert_eq!(b.index_kind(), IndexKind::Flat);
    assert!(!b.store_still_present());
    b.persist_index_to_disk().unwrap();
    assert!(b.index_memory_bytes() > 0);
    let none = Array2::zeros((0, 2));
    let refused = BpannBackend::new_with_index(dir.path().join("w"), none.clone(), none, None, Some(IndexKind::Flat));
    assert!(refused.err().unwrap().to_string().contains("takes no work_dir"));
    assert!(!dir.path().join("w").exists());
}

#[test]
fn rows_closer_together_than_single_precision_resolves_are_ranked_exactly() {
    let (n, d) = (600, 3);
    let jitter = uniform(n, d, 21);
    let x = Array2::from_shape_fn((n, d), |(i, j)| match i % 3 {
        2 => 1e-3 * jitter[[i, j]],
        side => (if side == 0 { 1.0 } else { -1.0 }) + 2e-7 * jitter[[i, j]],
    });
    let queries = x.slice(s![..60, ..]).to_owned();
    assert_exact(&flat(&x), &x, &queries, 10, None);
}

#[test]
fn additions_that_all_round_upwards_do_not_hide_the_nearest_row() {
    let d = 2_000;
    let rounds_up = (0.500_1 * f64::from(f32::EPSILON)).sqrt();
    let near = Array1::from_shape_fn(d, |j| if j == 0 { 1.0 } else { rounds_up });
    let single = near.iter().fold(0.0f32, |sum, &v| sum + (v as f32) * (v as f32));
    let exact: f64 = near.iter().map(|v| v * v).sum();
    assert!(f64::from(single) > exact * (1.0 + 5e-5), "premise: the single-precision sum is too large");
    let mut far = Array1::zeros(d);
    far[0] = (exact * (1.0 + 1e-6)).sqrt();
    let mut x = Array2::zeros((20, d));
    for (i, mut row) in x.rows_mut().into_iter().enumerate() {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        row.assign(&((if i < 2 { &near } else { &far }) * sign));
    }
    assert_exact(&flat(&x), &x, &Array2::zeros((6, d)), 2, None);
}
