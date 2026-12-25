use std::sync::atomic::Ordering;

use ndarray::Array2;
use tempfile::TempDir;

use crate::distance::ScaledMetric;
use crate::lsm::leaf_wave::{LeafReadahead, PageSpan, PREFETCH_WINDOW};
use crate::lsm::query::{search_batch, LsmSearchCtx, LsmSearchResult};
use crate::lsm::query_threads::{map_chunks, ThreadLimit};
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;

struct Store {
    dir: TempDir,
    x: MmapColumnStore,
    y: MmapColumnStore,
    index: LsmKdIndex,
}
fn grid_points(n: usize, d: usize, steps: u64, seed: u64) -> Array2<f64> {
    let mut state = seed;
    Array2::from_shape_fn((n, d), |_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % steps) as f64 / steps as f64
    })
}

fn store(n: usize, d: usize, steps: u64) -> Store {
    let dir = TempDir::new().unwrap();
    let mut x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 2, None).unwrap();
    let mut index = LsmKdIndex::new(dir.path().join("idx"), d, 2);
    let rows = grid_points(n, d, steps, 5);
    let targets = Array2::from_shape_fn((n, 2), |(i, j)| (2 * i + j) as f64);
    for at in (0..n).step_by(997) {
        let part = ndarray::s![at..n.min(at + 997), ..];
        x.mmap_append(&rows.slice(part)).unwrap();
        y.mmap_append(&targets.slice(part)).unwrap();
        index.sync_from_stores(&x, &y, &ScaledMetric::unscaled(d), x.nrows).unwrap();
    }
    Store { dir, x, y, index }
}

impl Store {
    fn reopened(mut self) -> Self {
        self.index.persist().unwrap();
        let mut index = LsmKdIndex::new(self.dir.path().join("idx"), self.x.ncols, 2);
        assert!(index.adopt_persisted().unwrap());
        Self { index, ..self }
    }

    fn search(&self, q: &Array2<f64>, exclude_nearest: bool, max_threads: usize) -> LsmSearchResult {
        let runs = self.index.all_runs();
        let ctx = LsmSearchCtx {
            l0: &self.index.l0,
            runs: &runs,
            layout: &self.index.layout,
            train_x: &self.x,
            train_y: &self.y,
            indexed_rows: self.index.indexed_rows,
            metric: &ScaledMetric::unscaled(self.x.ncols),
            leaves_per_query: 1,
            threads: ThreadLimit::AtMost(max_threads),
        };
        search_batch(&ctx, &q.view(), 7, exclude_nearest).unwrap()
    }
}

fn assert_threads_do_not_change_answers(store: &Store, name: &str) {
    let mut q = grid_points(201, store.x.ncols, 1 << 20, 77);
    for i in 0..60 {
        let own = store.x.mmap_row_slice(i * 3).unwrap();
        q.row_mut(i).assign(&ndarray::ArrayView1::from(own));
    }
    for exclude_nearest in [false, true] {
        let one = store.search(&q, exclude_nearest, 1);
        assert!(one.indices.iter().all(|&i| i >= 0), "{name}: every query fills k");
        for threads in [2, 5] {
            let many = store.search(&q, exclude_nearest, threads);
            let case = format!("{name}, exclude_nearest {exclude_nearest}, {threads} threads");
            assert_eq!(one.indices, many.indices, "{case}");
            assert_eq!(one.dist2s, many.dist2s, "{case}");
            assert_eq!(one.y_neighbors, many.y_neighbors, "{case}");
        }
    }
}

#[test]
fn answers_do_not_depend_on_the_number_of_threads() {
    for (name, n, d, steps) in [
        ("plain scan", 700, 3, 1 << 20),
        ("plain scan with ties", 700, 3, 8),
        ("matrix scan", 300, 10, 1 << 20),
        ("index", 18_000, 3, 1 << 20),
        ("index with ties", 18_000, 3, 16),
        ("index of wide rows", 5_500, 10, 1 << 20),
    ] {
        let built = store(n, d, steps);
        assert_threads_do_not_change_answers(&built, name);
        assert_threads_do_not_change_answers(&built.reopened(), &format!("{name}, reopened from disk"));
    }
}

#[test]
fn threads_share_one_readahead_window_and_read_every_group_ahead_once() {
    let store = store(40_000, 3, 1 << 20).reopened();
    let runs = store.index.all_runs();
    let leaves: Vec<(u16, u32)> = runs
        .iter()
        .enumerate()
        .flat_map(|(r, run)| (0..run.num_leaves as u32).step_by(2).map(move |leaf| (r as u16, leaf)))
        .collect();
    let mut pages: Vec<PageSpan> = leaves.iter().enumerate().map(|(i, &(r, leaf))| (r, leaf, i, i + 1)).collect();
    assert!(pages.len() > 2 * PREFETCH_WINDOW, "premise: more pages than one window");

    let ahead = LeafReadahead::new(&runs, &pages);
    for page in [0, 10, 5] {
        ahead.reach(page);
        let furthest = page.max(if page == 5 { 10 } else { 0 });
        let (issued, waiting) = ahead.groups.split_at(ahead.next.load(Ordering::Relaxed));
        assert!(issued.iter().all(|g| g.0 < furthest + PREFETCH_WINDOW));
        assert!(waiting.iter().all(|g| g.0 >= furthest + PREFETCH_WINDOW));
    }
    let num_pages = pages.len();
    map_chunks(&mut pages, 4, |_, _| (0..num_pages).for_each(|page| ahead.reach(page)));
    assert_eq!(ahead.next.load(Ordering::Relaxed), ahead.groups.len());
}
