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

fn persisted_index(d: usize, n: usize, batch: usize) -> (TempDir, std::path::PathBuf) {
    let dir = TempDir::new().unwrap();
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 1, None).unwrap();
    let idx_dir = dir.path().join("idx");
    let mut idx = LsmKdIndex::new(idx_dir.clone(), d, 1);
    let metric = ScaledMetric::unscaled(d);
    let x = Array2::from_shape_fn((n, d), |(i, j)| ((i * 7_919 + j * 104_729) % 10_007) as f64 / 10_007.0);
    for lo in (0..n).step_by(batch) {
        let hi = (lo + batch).min(n);
        train_x.mmap_append(&x.slice(ndarray::s![lo..hi, ..])).unwrap();
        train_y.mmap_append(&Array2::zeros((hi - lo, 1)).view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, hi).unwrap();
    }
    idx.persist().unwrap();
    (dir, idx_dir)
}

// bugs.md Bug 5 (QA 2026-12-13): reopen adopted a run whose files were shorter than its manifest entry (a power
// loss can leave them so, since run files are not synced before the manifest is renamed). A short .leaves file made
// the store impossible to open, a short .nodes.blk file made the first query panic, and a short .coords file was
// read as zeros by the next compaction, which then lost rows silently. Such a run must be rebuilt, as a missing one is.
#[test]
fn a_run_file_shorter_than_its_manifest_entry_is_rebuilt_not_adopted() {
    for (d, n, batch) in [(3, 6_000, 1_500), (20, 4_000, 4_000)] {
        let (_dir, idx_dir) = persisted_index(d, n, batch);
        let adopts = || LsmKdIndex::new(idx_dir.clone(), d, 1).adopt_persisted().unwrap();
        assert!(adopts(), "D={d}: an intact persisted index is adopted");
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&idx_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("lsm_") && std::fs::metadata(p).unwrap().len() > 0)
            .collect();
        files.sort();
        for ext in ["leaves", "blk", "coords"] {
            assert!(files.iter().any(|p| p.extension().is_some_and(|e| e == ext)), "D={d}: premise: a persisted run has a .{ext} file");
        }
        for path in &files {
            let saved = std::fs::read(path).unwrap();
            let len = saved.len() as u64;
            for short in [0, len / 2, len - 1] {
                std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(short).unwrap();
                assert!(!adopts(), "D={d}: {} cut from {len} to {short} bytes was adopted", path.display());
            }
            std::fs::write(path, &saved).unwrap();
            assert!(adopts(), "D={d}: restoring {} restores adoption", path.display());
        }
    }
}
