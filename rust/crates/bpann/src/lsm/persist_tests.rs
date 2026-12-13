use crate::distance::ScaledMetric;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;
use ndarray::Array2;
use tempfile::TempDir;

struct Grown {
    _dir: TempDir,
    train_x: MmapColumnStore,
    train_y: MmapColumnStore,
    x: Array2<f64>,
    idx: LsmKdIndex,
}

fn grow_one_row_at_a_time(n0: usize, adds: usize, persist_each: bool) -> Grown {
    let dir = TempDir::new().unwrap();
    let (d, m, n) = (6, 1, n0 + adds);
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let metric = ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let mut state = 5u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let x = Array2::from_shape_fn((n, d), |_| next());
    let y = Array2::zeros((n, m));
    train_x.mmap_append(&x.slice(ndarray::s![..n0, ..])).unwrap();
    train_y.mmap_append(&y.slice(ndarray::s![..n0, ..])).unwrap();
    idx.sync_from_stores(&train_x, &train_y, &metric, n0).unwrap();
    idx.persist().unwrap();
    for row in n0..n {
        train_x.mmap_append(&x.slice(ndarray::s![row..row + 1, ..])).unwrap();
        train_y.mmap_append(&y.slice(ndarray::s![row..row + 1, ..])).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, row + 1).unwrap();
        if persist_each {
            idx.persist().unwrap();
        }
    }
    Grown { _dir: dir, train_x, train_y, x, idx }
}

fn live_runs(idx: &LsmKdIndex) -> usize {
    idx.all_runs().iter().filter(|r| r.num_rows > 0).count()
}

#[test]
fn persisting_after_every_single_row_add_does_not_pile_up_runs() {
    let (n0, adds) = (20_000, 3_000);
    let baseline = live_runs(&grow_one_row_at_a_time(n0, adds, false).idx);
    let persisted = live_runs(&grow_one_row_at_a_time(n0, adds, true).idx);
    assert!(
        persisted <= baseline + crate::lsm::profile::FAN_IN,
        "persist after each of {adds} one-row adds left {persisted} runs; the same adds without persist leave {baseline}"
    );
}

#[test]
fn rows_still_buffered_at_persist_are_found_after_reopen() {
    let (n0, adds) = (20_000, 1_000);
    let g = grow_one_row_at_a_time(n0, adds, true);
    let n = n0 + adds;
    let index_dir = g.idx.index_dir.clone();
    drop(g.idx);
    let metric = ScaledMetric::unscaled(6);
    let mut idx = LsmKdIndex::new(index_dir, 6, 1);
    assert!(idx.adopt_persisted().unwrap(), "the persisted manifest must be adoptable");
    assert!(idx.indexed_rows() <= n);
    idx.sync_from_stores(&g.train_x, &g.train_y, &metric, n).unwrap();
    assert_eq!(idx.indexed_rows(), n);
    let probes: Vec<usize> = (0..n).step_by(7).chain(n - 70..n).collect();
    let q = Array2::from_shape_fn((probes.len(), 6), |(i, j)| g.x[[probes[i], j]]);
    let res = idx.search(&g.train_x, &g.train_y, &q.view(), 1, false, &metric).unwrap();
    let missed: Vec<usize> =
        probes.iter().enumerate().filter(|&(i, &row)| res.indices[[i, 0]] != row as i64).map(|(_, &r)| r).collect();
    assert!(missed.is_empty(), "{} rows were not their own 1-NN after reopen: {:?}", missed.len(), &missed[..missed.len().min(8)]);
}
