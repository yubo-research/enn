use ndarray::{concatenate, s, Array1, Array2, Axis};

use crate::distance::ScaledMetric;
use crate::neighbor_index::MemoryIndex;
use crate::test_rows::{numbered, sorted_distances, uniform};
use crate::{BpannBackend, RowOutputs};

use super::graph::{Scratch, Space};
use super::{HnswIndex, MOVED_PER_ADDED_ROW, REBUILT_AT_ONCE_ROWS};
use crate::lsm::topk::TopK;
use crate::mmap_store::MmapColumnStore;

const K: usize = 10;

fn hnsw(x: &Array2<f64>) -> BpannBackend {
    BpannBackend::new_in_memory(MemoryIndex::Hnsw, x, &numbered(x.nrows()), None).unwrap()
}

fn add(b: &mut BpannBackend, x: &Array2<f64>, rows: std::ops::Range<usize>) {
    let y = numbered(x.nrows());
    b.append_rows(&x.slice(s![rows.clone(), ..]), &y.slice(s![rows, ..]), None).unwrap();
}

fn share_as_near_as_the_true_neighbours(b: &BpannBackend, x: &Array2<f64>, queries: &Array2<f64>, k: usize) -> f64 {
    let metric = b.metric_scale().map_or_else(|| ScaledMetric::unscaled(x.ncols()), ScaledMetric::scaled);
    let (dist, idx, y) = b.search_with_y(&queries.view(), k, false).unwrap();
    let (k, y) = (k.min(x.nrows()), y.unwrap());
    assert_eq!(idx.dim(), (queries.nrows(), k));
    let mut near = 0;
    for (q, query) in queries.rows().into_iter().enumerate() {
        let query = query.to_slice().unwrap();
        let limit = sorted_distances(x, query, &metric)[k - 1].0;
        let mut rows: Vec<i64> = idx.row(q).to_vec();
        for (j, &row) in rows.iter().enumerate() {
            assert_eq!(dist[[q, j]], metric.sq_dist(query, x.row(row as usize).to_slice().unwrap()));
            assert!(j == 0 || dist[[q, j - 1]] <= dist[[q, j]], "query {q}: nearest first");
            assert_eq!(y[[q * k + j, 0]], row as f64);
            near += usize::from(dist[[q, j]] <= limit);
        }
        rows.sort_unstable();
        rows.dedup();
        assert_eq!(rows.len(), k, "query {q}: no row twice");
    }
    near as f64 / (queries.nrows() * k) as f64
}

fn assert_finds(at_least: f64, b: &BpannBackend, x: &Array2<f64>, queries: &Array2<f64>, k: usize, what: &str) {
    let share = share_as_near_as_the_true_neighbours(b, x, queries, k);
    assert!(share >= at_least, "{what}: found {share}, want {at_least}");
}

fn linked(x: &Array2<f64>, num_linked: usize) -> (HnswIndex, MmapColumnStore, ScaledMetric) {
    let (mut index, metric) = (HnswIndex::new(x.ncols()), ScaledMetric::unscaled(x.ncols()));
    let mut train_x = MmapColumnStore::in_memory(x.ncols()).unwrap();
    train_x.mmap_append(&x.view()).unwrap();
    index.sync_from_stores(&train_x, &metric, num_linked).unwrap();
    (index, train_x, metric)
}

fn assert_links_alone_find(at_least: f64, x: &Array2<f64>, queries: &Array2<f64>, k: usize, what: &str) {
    let (index, train_x, metric) = linked(x, x.nrows());
    let (mut scratch, mut near) = (Scratch::new(), 0);
    for query in queries.rows() {
        let (query, mut top) = (query.to_slice().unwrap(), TopK::new(k));
        index.offer_linked(Space { train_x: &train_x, metric: &metric }, query, &mut scratch, &mut top);
        assert!(top.is_full(), "{what}: k={k}, so every such query would scan all rows");
        let limit = sorted_distances(x, query, &metric)[k - 1].0;
        near += top.resolve_items(|_| Ok::<f64, ()>(0.0)).unwrap().iter().filter(|item| item.dist <= limit).count();
    }
    let share = near as f64 / (queries.nrows() * k) as f64;
    assert!(share >= at_least, "{what}: k={k} found {share}, want {at_least}");
}

fn converging(n: usize, d: usize) -> Array2<f64> {
    let noise = uniform(n, d, 3);
    Array2::from_shape_fn((n, d), |(i, j)| 0.5 + (noise[[i, j]] - 0.5) / (1.0 + i as f64).powi(2))
}

#[test]
fn nearly_all_true_neighbours_are_found_at_every_size_and_dimension() {
    for d in [1, 3, 10] {
        let x = uniform(2_000, d, d as u64);
        let mut b = hnsw(&x.slice(s![..0, ..]).to_owned());
        let mut held = 0;
        for (n, at_least) in [(1, 1.0), (9, 1.0), (30, 1.0), (31, 0.97), (300, 0.97), (2_000, 0.95)] {
            (held..n).for_each(|i| add(&mut b, &x, i..i + 1));
            held = n;
            let stored = x.slice(s![..n, ..]).to_owned();
            assert_finds(at_least, &b, &stored, &uniform(40, d, 99), K, &format!("N={n} D={d}"));
        }
    }
}

#[test]
fn repeated_converging_and_clustered_rows_do_not_hide_neighbours() {
    let (n, d) = (1_500, 3);
    let repeated = Array2::from_shape_fn((n, d), |(i, j)| ((i % 50) * (j + 3) % 17) as f64);
    let grid = Array2::from_shape_fn((n, d), |(i, j)| ((i >> (4 * j)) % 16) as f64);
    let noise = uniform(n, d, 4);
    let clusters = Array2::from_shape_fn((n, d), |(i, j)| noise[[i, j]] + 1e4 * (i * 7 / n) as f64);
    let one_point = Array2::from_shape_fn((n, d), |(i, j)| if i % 5 > 0 { 0.5 } else { noise[[i, j]] });
    let mut huge = noise.clone();
    huge.slice_mut(s![..12, 1]).fill(1e200);
    for (what, x) in [("one point", one_point), ("huge", huge), ("repeated", repeated), ("grid", grid), ("converging", converging(n, d)), ("clusters", clusters)] {
        let queries = concatenate![Axis(0), x.slice(s![..20, ..]), x.slice(s![n - 20.., ..])];
        for k in [K, 70] {
            assert_links_alone_find(0.95, &x, &queries, k, what);
        }
        assert_finds(0.95, &hnsw(&x), &x, &queries, K, what);
    }
}

#[test]
fn rows_without_links_are_found_by_a_scan() {
    let (x, queries) = (uniform(400, 3, 21), uniform(10, 3, 22));
    for (num_linked, unlink) in [(250, false), (400, true)] {
        let (mut index, train_x, metric) = linked(&x, num_linked);
        if unlink {
            index.current.graph.unlink_all();
        }
        let found = index.nearest(Space { train_x: &train_x, metric: &metric }, &queries.view(), K).unwrap();
        for (items, query) in found.iter().zip(queries.rows()) {
            let want = sorted_distances(&x, query.to_slice().unwrap(), &metric);
            let missed = want[..K].iter().filter(|w| !items.iter().any(|item| i64::from(item.row_id) == w.1)).count();
            assert_eq!((items.len(), missed), (K, 0), "{num_linked} rows linked");
        }
    }
}

#[test]
fn a_query_for_more_rows_than_a_cluster_holds_gets_them_all() {
    let x = Array2::from_shape_fn((800, 2), |(i, _)| 1e6 * (i / 100) as f64 + 1e-3 * (i % 100) as f64);
    let b = hnsw(&x);
    for k in [30, 150, 400, 799, 800, 900] {
        share_as_near_as_the_true_neighbours(&b, &x, &x.slice(s![..3, ..]).to_owned(), k);
    }
}

#[test]
fn answers_do_not_depend_on_how_the_rows_were_batched() {
    let (x, queries) = (uniform(700, 5, 7), uniform(30, 5, 8));
    let whole = hnsw(&x);
    let mut pieces = hnsw(&x.slice(s![..1, ..]).to_owned());
    for (first, end) in [(1, 2), (2, 40), (40, 41), (41, 700)] {
        add(&mut pieces, &x, first..end);
    }
    let answer = |b: &BpannBackend| b.search_with_y(&queries.view(), K, true).unwrap();
    assert_eq!(answer(&whole), answer(&pieces));
}

#[test]
fn a_metric_change_moves_a_bounded_number_of_rows_per_added_row() {
    let (n, d) = (REBUILT_AT_ONCE_ROWS + 550, 8);
    let (x, queries) = (uniform(n + 60, d, 9), uniform(40, d, 10));
    let mut b = hnsw(&x.slice(s![..n, ..]).to_owned()).with_metric_learning();
    let scale = Array1::from_shape_fn(d, |j| if j < 2 { 0.1 } else { 30.0 });
    let one_graph = b.index.memory_bytes();
    b.rescale_metric(&scale).unwrap();
    let steps = n.div_ceil(MOVED_PER_ADDED_ROW);
    for added in 0..steps {
        assert_eq!(b.stale_index_rows(), n + added, "a change must not be finished early, inside one addition");
        if [0, 1, steps / 2, steps - 1].contains(&added) {
            let stored = x.slice(s![..n + added, ..]).to_owned();
            assert_finds(0.4, &b, &stored, &queries, K, &format!("{added} rows after the change"));
        }
        add(&mut b, &x, n + added..n + added + 1);
        assert_eq!(b.index.memory_bytes() > one_graph, added + 1 < steps, "two graphs are held until the last row has moved");
    }
    assert_eq!((b.stale_index_rows(), b.indexed_rows()), (0, n + steps));
    assert_finds(0.95, &b, &x.slice(s![..n + steps, ..]).to_owned(), &queries, K, "after the change");
}

#[test]
fn a_change_during_a_change_and_an_explicit_rebuild_end_with_the_newest_metric() {
    let (n, d) = (REBUILT_AT_ONCE_ROWS + 100, 4);
    let (x, queries) = (uniform(n + 5, d, 11), uniform(30, d, 12));
    let mut b = hnsw(&x.slice(s![..n, ..]).to_owned());
    let scale = |heavy: usize| Array1::from_shape_fn(d, |j| if j == heavy { 0.01 } else { 1.0 });
    for (heavy, first) in [(0, n), (1, n + 2)] {
        b.rescale_metric(&scale(heavy)).unwrap();
        add(&mut b, &x, first..first + 2);
        assert_eq!(b.stale_index_rows(), first + 2);
    }
    let stored = x.slice(s![..n + 4, ..]).to_owned();
    assert_finds(0.4, &b, &stored, &queries, K, "links of an older metric find fewer neighbours, but still distinct rows");
    b.rebuild_stale_index().unwrap();
    assert_eq!((b.stale_index_rows(), b.index.memory_bytes()), (0, hnsw(&stored).index.memory_bytes()), "one graph is left");
    assert_finds(0.97, &b, &stored, &queries, K, "after the rebuild");
}

#[test]
fn a_small_store_follows_a_metric_change_at_once() {
    let x = uniform(200, 3, 13);
    let mut b = hnsw(&x);
    b.rescale_metric(&Array1::from(vec![0.1, 1.0, 10.0])).unwrap();
    assert_eq!(b.stale_index_rows(), 0);
    assert_finds(0.97, &b, &x, &uniform(30, 3, 14), K, "after the change");
}

#[test]
fn rows_that_are_not_linked_yet_are_still_found() {
    let x = uniform(400, 3, 15);
    let mut b = hnsw(&x);
    b.mark_index_stale().unwrap();
    assert_eq!(b.indexed_rows(), 0);
    assert_finds(1.0, &b, &x, &uniform(20, 3, 16), K, "nothing linked");
    b.ensure_index_sync().unwrap();
    assert_eq!(b.indexed_rows(), 400);
    assert_finds(0.97, &b, &x, &uniform(20, 3, 16), K, "linked again");
}

#[test]
fn a_query_can_leave_out_its_own_row_and_sees_replaced_outputs() {
    let x = uniform(500, 4, 17);
    let mut b = hnsw(&x);
    let y = Array2::from_elem((1, 1), -5.0);
    b.replace_rows(&[7], &RowOutputs { y: y.view(), yvar: None, num_trials: None }).unwrap();
    let own = x.slice(s![7..8, ..]);
    let (_, with, y_with) = b.search_with_y(&own, 5, false).unwrap();
    let (_, without, _) = b.search_with_y(&own, 5, true).unwrap();
    assert_eq!((with[[0, 0]], y_with.unwrap()[[0, 0]]), (7, -5.0));
    assert_eq!((without.ncols(), without.iter().any(|&row| row == 7)), (5, false));
    assert_eq!(with.slice(s![0, 1..]), without.slice(s![0, ..4]));
}

#[test]
fn empty_stores_and_empty_batches_find_nothing_in_a_graph() {
    let b = hnsw(&uniform(0, 3, 1));
    assert_eq!(b.search(&uniform(4, 3, 2).view(), 5, true).unwrap().1.dim(), (4, 0));
    let b = hnsw(&uniform(100, 3, 1));
    assert_eq!(b.search(&uniform(4, 3, 2).view(), 0, false).unwrap().1.dim(), (4, 0));
    assert_eq!(b.search(&uniform(0, 3, 2).view(), 5, false).unwrap().1.dim(), (0, 0));
}
