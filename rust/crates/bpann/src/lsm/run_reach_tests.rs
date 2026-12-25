use crate::distance::ScaledMetric;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;
use ndarray::Array2;
use tempfile::TempDir;

#[test]
fn every_run_is_reachable_so_a_row_grown_by_small_adds_is_its_own_nearest_neighbour() {
    let dir = TempDir::new().unwrap();
    let (d, m, n, batch) = (4, 1, 30_000, 37);
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let metric = ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let mut state = 11u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let x = Array2::from_shape_fn((n, d), |_| next());
    let y = Array2::zeros((n, m));
    for start in (0..n).step_by(batch) {
        let end = (start + batch).min(n);
        train_x.mmap_append(&x.slice(ndarray::s![start..end, ..])).unwrap();
        train_y.mmap_append(&y.slice(ndarray::s![start..end, ..])).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, train_x.nrows).unwrap();
    }
    let live_runs = idx.all_runs().iter().filter(|r| r.num_rows > 0).count();
    assert!(live_runs >= 3, "premise: small adds leave several runs, got {live_runs}");
    let probes: Vec<usize> = (0..n).step_by(97).collect();
    let q = Array2::from_shape_fn((probes.len(), d), |(i, j)| x[[probes[i], j]]);
    let res = idx.search(&train_x, &train_y, &q.view(), 1, false, &metric).unwrap();
    let missed: Vec<usize> =
        probes.iter().enumerate().filter(|&(i, &row)| res.indices[[i, 0]] != row as i64).map(|(_, &r)| r).collect();
    assert!(
        missed.is_empty(),
        "{} of {} training rows were not their own 1-NN across {live_runs} runs (first missed rows: {:?})",
        missed.len(),
        probes.len(),
        &missed[..missed.len().min(8)]
    );
}

fn lcg(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut state = seed;
    move |m| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % m
    }
}

/// Integer grid: each coordinate uniform on 0..levels.
fn grid_rows(n: usize, d: usize, levels: u64, seed: u64) -> Array2<f64> {
    let mut next = lcg(seed);
    Array2::from_shape_fn((n, d), |_| next(levels) as f64)
}

/// A one-hot category (6 levels) followed by two inputs on {0, 1/3, 2/3, 1}, which f32 split encoding cannot hold.
fn one_hot_and_thirds_rows(n: usize, seed: u64) -> Array2<f64> {
    let mut next = lcg(seed);
    let mut x = Array2::zeros((n, 8));
    for i in 0..n {
        x[[i, next(6) as usize]] = 1.0;
        x[[i, 6]] = next(4) as f64 / 3.0;
        x[[i, 7]] = next(4) as f64 / 3.0;
    }
    x
}

/// Indexes `x` (in one call, or in adds of `batch` rows), probes every `stride`-th distinct stored point, and returns
/// the number probed and the probed points whose 1-NN under the budgeted search is not a copy of themselves.
/// (stored point, row returned instead) for each stored point whose 1-NN is not a copy of it.
type Misses = Vec<(Vec<f64>, Vec<f64>)>;

fn points_missing_their_copies(x: &Array2<f64>, batch: Option<usize>, stride: usize) -> (usize, Misses) {
    let (n, d) = x.dim();
    assert!(n > crate::lsm::profile::exact_scan_rows(d), "premise: the budgeted search is used");
    let dir = TempDir::new().unwrap();
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 1, None).unwrap();
    let metric = ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, 1);
    for start in (0..n).step_by(batch.unwrap_or(n)) {
        let end = (start + batch.unwrap_or(n)).min(n);
        train_x.mmap_append(&x.slice(ndarray::s![start..end, ..])).unwrap();
        train_y.mmap_append(&Array2::zeros((end - start, 1)).view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, end).unwrap();
    }
    let mut points: Vec<Vec<f64>> = x.rows().into_iter().map(|r| r.to_vec()).collect();
    points.sort_by(|a, b| a.partial_cmp(b).unwrap());
    points.dedup();
    let points: Vec<Vec<f64>> = points.into_iter().step_by(stride).collect();
    let q = Array2::from_shape_fn((points.len(), d), |(i, j)| points[i][j]);
    let res = idx.search(&train_x, &train_y, &q.view(), 1, false, &metric).unwrap();
    let missed = (0..points.len())
        .map(|i| (points[i].clone(), x.row(res.indices[[i, 0]] as usize).to_vec()))
        .filter(|(p, got)| p != got)
        .collect();
    (points.len(), missed)
}

fn assert_every_point_finds_a_copy(label: &str, x: &Array2<f64>, batch: Option<usize>) {
    let (distinct, missed) = points_missing_their_copies(x, batch, 1);
    assert!(
        missed.is_empty(),
        "{label} (n={}, adds of {batch:?}): {} of {distinct} stored points got a 1-NN that is not a copy of \
         themselves (point, returned): {:?}",
        x.nrows(),
        missed.len(),
        &missed[..missed.len().min(3)]
    );
}

// Integer and categorical inputs: few distinct points, each stored hundreds of times. A stored point's 1-NN must be
// at distance 0 even under the budgeted (approximate) search (`bugs.md`, Bug 2).

fn assert_bulk_built_grid_finds_copies(d: usize, n: usize, levels: u64) {
    for seed in [11, 12, 13, 14] {
        let label = format!("grid d={d} levels={levels} seed={seed}");
        assert_every_point_finds_a_copy(&label, &grid_rows(n, d, levels, seed), None);
    }
}

#[test]
fn a_bulk_built_index_over_3d_grid_data_returns_an_exact_copy_of_every_stored_point() {
    assert_bulk_built_grid_finds_copies(3, 20_000, 3);
}

#[test]
fn a_bulk_built_index_over_4d_grid_data_returns_an_exact_copy_of_every_stored_point() {
    assert_bulk_built_grid_finds_copies(4, 30_000, 3);
}

#[test]
fn a_bulk_built_index_over_2d_grid_data_returns_an_exact_copy_of_every_stored_point() {
    assert_bulk_built_grid_finds_copies(2, 40_000, 5);
}

#[test]
fn a_bulk_built_index_over_5d_grid_data_returns_an_exact_copy_of_every_stored_point() {
    assert_bulk_built_grid_finds_copies(5, 30_000, 2);
}

// Guard for the Bug 2 fix: before compaction kept exact coordinates, tie-keeping splits plus near-first routing fixed
// the grid test above but made 11 to 99 of these 384 one-hot points miss their copies.
#[test]
fn one_hot_points_with_split_values_f32_cannot_hold_find_their_copies_in_bulk_and_grown_indexes() {
    for seed in [5, 6] {
        let x = one_hot_and_thirds_rows(50_000, seed);
        assert_every_point_finds_a_copy(&format!("one-hot seed={seed}"), &x, None);
        assert_every_point_finds_a_copy(&format!("one-hot seed={seed}"), &x, Some(2_000));
    }
}


/// Largest distance, in quantisation steps of its own leaf, between a stored row's decoded coordinate and its exact
/// coordinate, per run: (run rows, rows beyond half a step, rows, worst).
fn decode_error_per_run(x: &Array2<f64>, batch: usize) -> Vec<(usize, usize, usize, f64)> {
    use crate::lsm::leaf::{unpack_leaf, LeafLayout, RowBatch};
    let (n, d) = x.dim();
    let dir = TempDir::new().unwrap();
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 1, None).unwrap();
    let metric = ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, 1);
    for start in (0..n).step_by(batch) {
        let end = (start + batch).min(n);
        train_x.mmap_append(&x.slice(ndarray::s![start..end, ..])).unwrap();
        train_y.mmap_append(&Array2::zeros((end - start, 1)).view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, end).unwrap();
    }
    let mut out = Vec::new();
    for run in idx.all_runs().iter().filter(|r| r.num_rows > 0) {
        let layout = run.layout;
        let mut buf = vec![0u8; layout.page_bytes];
        let (mut worst, mut beyond, mut rows_seen) = (0.0f64, 0usize, 0usize);
        for leaf in 0..run.num_leaves as u32 {
            run.read_leaf(leaf, &mut buf).unwrap();
            let mut rows = RowBatch::with_capacity(d, 1, layout.capacity);
            unpack_leaf(&layout, &buf, &mut rows);
            let payload = &buf[4..layout.header_bytes];
            for (i, &id) in rows.ids.iter().enumerate() {
                let err = (0..d)
                    .map(|j| {
                        let step = crate::lsm::quant::step(LeafLayout::read_half_from_payload(payload, d, j));
                        let e = (rows.x_row(i)[j] - x[[id as usize, j]]).abs();
                        if step > 0.0 { e / step } else if e == 0.0 { 0.0 } else { f64::INFINITY }
                    })
                    .fold(0.0, f64::max);
                worst = worst.max(err);
                beyond += usize::from(err > 0.5 * crate::lsm::quant::ERR_SLACK);
                rows_seen += 1;
            }
        }
        out.push((run.num_rows, beyond, rows_seen, worst));
    }
    out
}

// The search bounds a row's true distance by its decoded coordinate plus half a quantisation step of its leaf
// (`quant::leaf_dist_err`). Compaction used to re-encode rows that were already decoded, so the error inherited from
// the coarser input leaves was not covered (`bugs.md`, Bug 5). Runs now keep exact coordinates (`coords.rs`).
#[test]
fn every_stored_row_decodes_within_half_a_step_of_its_exact_coordinate_after_compaction() {
    let mut next = lcg(21);
    let x = Array2::from_shape_fn((20_000, 1), |_| next(1 << 30) as f64 / f64::from(1u32 << 30));
    let runs = decode_error_per_run(&x, 500);
    assert!(runs.iter().any(|r| r.0 > 500), "premise: some run was produced by compaction, runs {runs:?}");
    let bad: Vec<_> = runs.iter().filter(|r| r.1 > 0).collect();
    assert!(
        bad.is_empty(),
        "runs (rows, rows beyond half a step, rows checked, worst error in steps) that break the search bound: {bad:?}"
    );
}

fn uniform_rows(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut next = lcg(seed);
    Array2::from_shape_fn((n, d), |_| next(1 << 30) as f64 / (1u64 << 30) as f64)
}

// Search, not the build, costs this test its time, so it probes one point in four. A failure mode that ignores
// leaf half-widths below 1e-30 misses about 12% of all points, so it would still miss hundreds of the probes.
const PROBE_STRIDE: usize = 4;

#[test]
fn shrinking_every_coordinate_by_1e40_leaves_each_stored_point_its_own_nearest_neighbour() {
    let x = uniform_rows(13_000, 4, 41);
    let tiny = x.mapv(|v| v * 1e-40);
    let (checked, bulk_plain) = points_missing_their_copies(&x, None, PROBE_STRIDE);
    let (_, bulk_tiny) = points_missing_their_copies(&tiny, None, PROBE_STRIDE);
    assert_eq!(
        bulk_tiny.len(),
        bulk_plain.len(),
        "one-call build: {} of {checked} points scaled by 1e-40 are not their own 1-NN, against {} unscaled",
        bulk_tiny.len(),
        bulk_plain.len()
    );
    let (_, grown_plain) = points_missing_their_copies(&x, Some(1_500), PROBE_STRIDE);
    let (_, grown_tiny) = points_missing_their_copies(&tiny, Some(1_500), PROBE_STRIDE);
    assert!(
        grown_tiny.len() <= 3 * grown_plain.len(),
        "adds of 1,500: {} of {checked} points scaled by 1e-40 are not their own 1-NN, against {} unscaled",
        grown_tiny.len(),
        grown_plain.len()
    );
}

/// Indexes `x` in adds of `batch` rows and returns the store with its index.
fn grown_index(dir: &TempDir, x: &Array2<f64>, batch: usize) -> (MmapColumnStore, MmapColumnStore, LsmKdIndex) {
    let (n, d) = x.dim();
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 1, None).unwrap();
    let metric = ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, 1);
    for start in (0..n).step_by(batch) {
        let end = (start + batch).min(n);
        train_x.mmap_append(&x.slice(ndarray::s![start..end, ..])).unwrap();
        train_y.mmap_append(&Array2::zeros((end - start, 1)).view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, end).unwrap();
    }
    (train_x, train_y, idx)
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum()
}

// User-visible symptom of Bug 5: in one dimension a leaf spans many points, so the error inherited through compaction
// is larger than the spacing between points and the search returns a neighbouring row instead of the row itself.
#[test]
fn a_one_dimensional_index_grown_by_small_adds_returns_every_stored_row_as_its_own_nearest_neighbour() {
    let x = uniform_rows(60_000, 1, 23);
    let dir = TempDir::new().unwrap();
    let (train_x, train_y, idx) = grown_index(&dir, &x, 300);
    let probes: Vec<usize> = (0..x.nrows()).step_by(7).collect();
    let q = Array2::from_shape_fn((probes.len(), 1), |(i, j)| x[[probes[i], j]]);
    let res = idx.search(&train_x, &train_y, &q.view(), 1, false, &ScaledMetric::unscaled(1)).unwrap();
    // Rows drawn twice (about two among 60,000 draws from 2^30 values) may return their twin.
    let missed: Vec<(usize, i64)> = probes
        .iter()
        .enumerate()
        .filter(|&(i, &row)| x[[res.indices[[i, 0]] as usize, 0]] != x[[row, 0]])
        .map(|(i, &row)| (row, res.indices[[i, 0]]))
        .collect();
    assert!(
        missed.is_empty(),
        "{} of {} stored rows got a 1-NN at a different point (row, returned): {:?}",
        missed.len(),
        probes.len(),
        &missed[..missed.len().min(5)]
    );
}

// Bug 5, second symptom: neighbours whose quantised bounds look disjoint are not rescored exactly, so wrongly narrow
// bounds leave a long neighbour list in quantised order rather than in exact distance order.
#[test]
fn long_neighbour_lists_from_a_grown_index_come_back_in_exact_distance_order() {
    let x = uniform_rows(60_000, 1, 29);
    let dir = TempDir::new().unwrap();
    let (train_x, train_y, idx) = grown_index(&dir, &x, 300);
    let q = uniform_rows(20, 1, 31);
    let k = 300;
    let res = idx.search(&train_x, &train_y, &q.view(), k, false, &ScaledMetric::unscaled(1)).unwrap();
    let mut inversions = Vec::new();
    for i in 0..q.nrows() {
        let qi = q.row(i).to_vec();
        let dists: Vec<f64> = (0..k).map(|c| sq_dist(&qi, x.row(res.indices[[i, c]] as usize).as_slice().unwrap())).collect();
        inversions.extend(dists.windows(2).enumerate().filter(|(_, w)| w[1] < w[0]).map(|(c, w)| (i, c, w[0] - w[1])));
    }
    assert!(
        inversions.is_empty(),
        "{} adjacent pairs out of exact distance order in {} lists of {k} (query, rank, excess): {:?}",
        inversions.len(),
        q.nrows(),
        &inversions[..inversions.len().min(5)]
    );
}

// Guard for the Bug 2 fix: grid points stored through many small adds (and therefore through compaction) must also
// find an exact copy.
#[test]
fn a_grid_index_grown_by_adds_returns_an_exact_copy_of_every_stored_point() {
    for (d, n, levels) in [(3, 20_000, 3), (4, 30_000, 3)] {
        for seed in [11, 12] {
            let label = format!("grown grid d={d} levels={levels} seed={seed}");
            assert_every_point_finds_a_copy(&label, &grid_rows(n, d, levels, seed), Some(1_000));
        }
    }
}

/// Each query sits 0.3 grid steps from a stored grid point in every coordinate, so that point is its unique 1-NN.
fn queries_between_grid_values(levels: u64, d: usize) -> Array2<f64> {
    let side = levels as usize;
    let cells = side.pow(d as u32);
    Array2::from_shape_fn((2 * cells, d), |(i, j)| {
        let g = ((i / 2) / side.pow(j as u32)) % side;
        let off = if i % 2 == 0 { 0.3 } else { -0.3 };
        g as f64 + off
    })
}

fn assert_off_grid_queries_get_their_nearest_grid_point(cases: &[(usize, usize)]) {
    assert_off_grid_queries_on_a_shifted_grid_get_their_nearest_grid_point(cases, 0.0, 1.0);
}

/// Grid values are `offset + g * step` for integer `g`; queries sit 0.3 steps off a grid point in every coordinate.
fn assert_off_grid_queries_on_a_shifted_grid_get_their_nearest_grid_point(cases: &[(usize, usize)], offset: f64, step: f64) {
    let levels = 8;
    let at = |g: f64| offset + g * step;
    let q_grid = queries_between_grid_values(levels, 2);
    let q = q_grid.mapv(at);
    for &(n, batch) in cases {
        let x = grid_rows(n, 2, levels, 17).mapv(at);
        let dir = TempDir::new().unwrap();
        let (train_x, train_y, idx) = grown_index(&dir, &x, batch);
        let res = idx.search(&train_x, &train_y, &q.view(), 1, false, &ScaledMetric::unscaled(2)).unwrap();
        let wrong: Vec<(Vec<f64>, Vec<f64>)> = (0..q.nrows())
            .filter_map(|i| {
                let got = x.row(res.indices[[i, 0]] as usize).to_vec();
                let want: Vec<f64> = q_grid.row(i).iter().map(|v| at(v.round())).collect();
                (got != want).then(|| (q.row(i).to_vec(), got))
            })
            .collect();
        assert!(
            wrong.is_empty(),
            "n={n}, adds of {batch}, grid {offset} + g * {step}: {} of {} off-grid queries got a 1-NN that is not the \
             nearest grid point (query, returned): {:?}",
            wrong.len(),
            q.nrows(),
            &wrong[..wrong.len().min(3)]
        );
    }
}

// bugs.md Bug 1 (QA 2026-12-13): splits that keep ties on the right were placed at the smallest right value, a grid
// value, so the whole gap between grid values belonged to the left leaf. A query just below a grid value then read
// only the left leaf (one leaf per run) and returned a farther grid point. Splits now sit mid-gap.
#[test]
fn a_query_between_grid_values_gets_its_nearest_grid_point_from_a_bulk_built_index() {
    assert_off_grid_queries_get_their_nearest_grid_point(&[(40_000, 40_000), (100_000, 100_000)]);
}

// bugs.md Bug 2 (open): compaction partitions on a fixed dyadic lattice whose splits fall on integer grid values, so
// the same miss returns in indexes grown by adds.
#[test]
#[ignore = "bugs.md Bug 2: dyadic compaction splits land on grid values"]
fn a_query_between_grid_values_gets_its_nearest_grid_point_from_a_grown_index() {
    assert_off_grid_queries_get_their_nearest_grid_point(&[(40_000, 5_000), (40_000, 500)]);
}

// bugs.md Bug 3 (QA 2026-12-13): the Bug 1 fix fell back to the old split (a grid value) whenever the gap between
// grid values was below 1e-4 of the coordinate magnitude, so a grid of step 0.1 near 1000 missed as before.
#[test]
fn a_query_between_grid_values_far_from_the_origin_gets_its_nearest_grid_point_from_a_bulk_built_index() {
    for (offset, step) in [(1e3, 0.1), (1e5, 1.0), (-1e4, 0.03)] {
        assert_off_grid_queries_on_a_shifted_grid_get_their_nearest_grid_point(&[(40_000, 40_000)], offset, step);
    }
}

// Small runs' leaf allowance must not be spent on leaves of large (disk) runs: with it, cold reads per query grew
// with the number of small runs and with how finely the largest run is split (D = 10, N = 1e7: 11 leaf reads per
// query from the largest of 4 disk runs).
#[test]
fn a_query_reads_at_most_its_large_run_allowance_of_large_run_leaves() {
    let (d, n, batch) = (4, 30_000, 97);
    let x = uniform_rows(n, d, 71);
    let dir = TempDir::new().unwrap();
    let (train_x, train_y, idx) = grown_index(&dir, &x, batch);
    let small = crate::lsm::profile::memory_run_rows(d, 1);
    let runs = idx.all_runs();
    let large: Vec<_> = runs.iter().filter(|r| r.num_rows > small).collect();
    let sizes: Vec<(usize, bool)> = runs.iter().map(|r| (r.num_rows, r.is_in_memory())).collect();
    assert!(!large.is_empty() && runs.len() > large.len(), "need large and small runs (small = {small}): {sizes:?}");
    let q = uniform_rows(500, d, 72);
    let before: usize = large.iter().map(|r| r.disk_leaf_reads.load(std::sync::atomic::Ordering::Relaxed)).sum();
    idx.search(&train_x, &train_y, &q.view(), 10, false, &ScaledMetric::unscaled(d)).unwrap();
    let after: usize = large.iter().map(|r| r.disk_leaf_reads.load(std::sync::atomic::Ordering::Relaxed)).sum();
    let per_query = (after - before) as f64 / q.nrows() as f64;
    let allowance = (large.len() + crate::lsm::profile::LARGE_RUN_EXTRA_LEAVES) as f64;
    assert!(per_query <= allowance, "{per_query} large-run leaf reads per query for {} large runs", large.len());
}

// A leaf requested by many queries of one batch is read once per search thread and scored for all of that thread's
// queries (`leaf_wave::split_unique_pages`); only the first of these reads can reach the disk.
// Without this grouping, clustered batches made up to 7000x more leaf reads and ran about 10% slower (EC2, 2026-12-16).
#[test]
fn a_batch_of_identical_queries_reads_each_disk_leaf_at_most_once_per_thread() {
    let (d, n, batch) = (4, 30_000, 97);
    let x = uniform_rows(n, d, 73);
    let dir = TempDir::new().unwrap();
    let (train_x, train_y, idx) = grown_index(&dir, &x, batch);
    let runs = idx.all_runs();
    let disk: Vec<_> = runs.iter().filter(|r| !r.is_in_memory()).collect();
    assert!(!disk.is_empty(), "premise: the index has disk runs");
    let reads = |q: &Array2<f64>| {
        let count = || disk.iter().map(|r| r.disk_leaf_reads.load(std::sync::atomic::Ordering::Relaxed)).sum::<usize>();
        let before = count();
        idx.search(&train_x, &train_y, &q.view(), 10, false, &ScaledMetric::unscaled(d)).unwrap();
        count() - before
    };
    let one = uniform_rows(1, d, 74);
    let copies = Array2::from_shape_fn((100, d), |(_, j)| one[[0, j]]);
    let batch_reads = reads(&copies);
    let single_reads = reads(&one);
    assert!(single_reads > 0, "premise: a query reads disk leaves");
    let threads = crate::lsm::query_threads::available_threads();
    assert!(
        batch_reads.is_multiple_of(single_reads) && batch_reads <= threads * single_reads,
        "100 identical queries on up to {threads} threads made {batch_reads} leaf reads; one query makes {single_reads}"
    );
}
