use crate::lsm::query::*;
use crate::mmap_store::MmapColumnStore;
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::LsmKdIndex;
use ndarray::Array2;
use tempfile::TempDir;

#[test]
fn disjoint_region_runs_route_by_bbox_and_survive_reopen() {
    let dir = TempDir::new().unwrap();
    let d = 2;
    let m = 1;
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let scale = [1.0, 1.0];

    let mut x1 = Array2::zeros((1200, d));
    let mut y1 = Array2::zeros((1200, m));
    for i in 0..1200 {
        x1[[i, 0]] = (i as f64) * 1e-4;
        x1[[i, 1]] = 0.0;
        y1[[i, 0]] = 1.0;
    }
    train_x.mmap_append(&x1.view()).unwrap();
    train_y.mmap_append(&y1.view()).unwrap();
    idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
        .unwrap();

    let mut x2 = Array2::zeros((600, d));
    let mut y2 = Array2::zeros((600, m));
    for i in 0..600 {
        x2[[i, 0]] = 100.0 + (i as f64) * 1e-4;
        x2[[i, 1]] = 0.0;
        y2[[i, 0]] = 2.0;
    }
    train_x.mmap_append(&x2.view()).unwrap();
    train_y.mmap_append(&y2.view()).unwrap();
    idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
        .unwrap();

    let q = Array2::from_shape_vec((2, d), vec![0.05, 0.0, 100.03, 0.0]).unwrap();
    let res = idx
        .search(&train_x, &train_y, &q.view(), 3, false, false, &scale)
        .unwrap();
    assert!(res.indices[[0, 0]] < 1200);
    assert!(res.indices[[1, 0]] >= 1200);

    idx.persist(false, &scale).unwrap();
    let mut reopened = LsmKdIndex::new(dir.path().join("idx"), d, m);
    assert!(reopened.adopt_persisted().unwrap());
    let res2 = reopened
        .search(&train_x, &train_y, &q.view(), 3, false, false, &scale)
        .unwrap();
    assert!(res2.indices[[0, 0]] < 1200);
    assert!(res2.indices[[1, 0]] >= 1200);
}

#[test]
fn lnn_memory_runs_survive_persist_and_reopen() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (3, 1);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx =
        LsmKdIndex::new(dir.path().join("idx"), d, m);
    let scale = [1.0; 3];
    let mut state = 777u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..70 {
        let x = Array2::from_shape_fn((1000, d), |_| next());
        let y = Array2::from_shape_fn((1000, m), |_| next());
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
            .unwrap();
    }
    let runs = idx.all_runs();
    assert!(runs.iter().any(|r| r.is_in_memory()) && runs.iter().any(|r| !r.is_in_memory()));
    assert!(runs.iter().all(|r| r.is_in_memory() == (r.num_rows <= crate::lsm::profile::MEMORY_RUN_ROWS)));
    let q = Array2::from_shape_fn((40, d), |_| next());
    let before = idx
        .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
        .unwrap();
    idx.persist(false, &scale).unwrap();
    let mut reopened =
        LsmKdIndex::new(dir.path().join("idx"), d, m);
    assert!(reopened.adopt_persisted().unwrap());
    assert!(reopened.all_runs().iter().all(|r| !r.is_in_memory()));
    let after = reopened
        .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
        .unwrap();
    assert_eq!(before.indices, after.indices);
}

#[test]
fn batched_routing_answers_each_query_as_a_smaller_batch_would() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (3, 1);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx =
        LsmKdIndex::new(dir.path().join("idx"), d, m);
    let scale = [1.0; 3];
    let mut state = 12345u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..6 {
        let x = Array2::from_shape_fn((1500, d), |_| next());
        let y = Array2::from_shape_fn((1500, m), |_| next());
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
            .unwrap();
    }
    let q = Array2::from_shape_fn((64, d), |_| next());
    let all = idx
        .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
        .unwrap();
    for half in 0..2 {
        let part = q.slice(ndarray::s![half * 32..(half + 1) * 32, ..]).to_owned();
        let res = idx
            .search(&train_x, &train_y, &part.view(), 5, false, false, &scale)
            .unwrap();
        for r in 0..32 {
            assert_eq!(res.indices.row(r), all.indices.row(half * 32 + r));
        }
    }
    assert!(all.indices.iter().all(|&i| i >= 0));
}

#[test]
fn query_landing_in_an_empty_leaf_still_gets_k_neighbours() {
    use crate::lsm::output::OutputWriter;
    use crate::lsm::run::KdNode;
    let dir = TempDir::new().unwrap();
    let (d, m) = (2, 1);
    let layout = LeafLayout::new(d, m);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let x = Array2::from_shape_fn((50, d), |(i, _)| 0.2 + 0.001 * i as f64);
    let y = Array2::from_shape_fn((50, m), |(i, _)| i as f64);
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&y.view()).unwrap();
    let mut batch = RowBatch::with_capacity(d, m, 50);
    for i in 0..50 {
        batch.push(i as u32, &[x[[i, 0]], x[[i, 1]]], &[y[[i, 0]]]);
    }
    let (pn, pl) = (dir.path().join("r.nodes"), dir.path().join("r.leaves"));
    let mut out = OutputWriter::new(&pn, &pl, layout).unwrap();
    let full = out.emit_leaf(&batch, &(0..50).collect::<Vec<_>>()).unwrap();
    let empty = out.emit_leaf(&RowBatch::with_capacity(d, m, 0), &[]).unwrap();
    let root = out
        .push_node(KdNode { split_val: 0.5, left: full, right: empty, dim: 0, _pad: 0 })
        .unwrap();
    let run = out.into_run(50, root).unwrap();
    let runs = [&run];
    let l0 = RowBatch::with_capacity(d, m, 0);
    let ctx = LsmSearchCtx {
        l0: &l0,
        runs: &runs,
        layout: &layout,
        train_x: &train_x,
        train_y: &train_y,
        indexed_rows: 50,
        scale_x: false,
        x_scale: &[1.0, 1.0],
        leaf_budget: 1,
    };
    let q = Array2::from_shape_vec((20, d), (0..40).map(|i| 0.6 + 0.01 * i as f64).collect())
        .unwrap();
    let res = search_batch(&ctx, &q.view(), 10, false).unwrap();
    assert!(res.indices.iter().all(|&i| (0..50).contains(&i)), "{:?}", res.indices);
}

#[test]
fn lnn_profile_persists_and_compacts_with_lnn_fan_in() {
    let dir = TempDir::new().unwrap();
    let d = 3;
    let m = 1;
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx =
        LsmKdIndex::new(dir.path().join("idx"), d, m);
    let scale = [1.0, 1.0, 1.0];

    let x = Array2::from_shape_fn((640, d), |(i, j)| ((i * 7 + j * 13) % 100) as f64 / 100.0);
    let y = Array2::from_shape_fn((640, m), |(i, _)| (i as f64) * 0.01);
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&y.view()).unwrap();
    idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
        .unwrap();
    let fan_in = crate::lsm::profile::FAN_IN;
    assert!(idx.levels.first().map_or(0, Vec::len) < fan_in);
    assert!(idx.levels.len() >= 2 || !idx.compactions.is_empty());
    idx.persist(false, &scale).unwrap();

    let mut reopened = LsmKdIndex::new(dir.path().join("idx"), d, m);
    assert!(reopened.adopt_persisted().unwrap());
    let q = Array2::from_shape_vec((1, d), vec![0.25, 0.25, 0.25]).unwrap();
    let res = reopened
        .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
        .unwrap();
    assert_eq!(res.indices.ncols(), 5);
    assert!(res.y_neighbors.is_some());
}
