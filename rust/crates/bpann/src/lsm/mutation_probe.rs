// Temporary probe for mutation experiments: prints recall@10 and read counts per query across N.
use crate::distance::ScaledMetric;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;
use ndarray::Array2;
use std::sync::atomic::Ordering::Relaxed;
use tempfile::TempDir;

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn rows(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut r = lcg(seed);
    Array2::from_shape_fn((n, d), |_| r())
}

fn probe(n: usize, d: usize, batch: usize) {
    let x = rows(n, d, 7 + d as u64);
    let q = rows(200, d, 99);
    let dir = TempDir::new().unwrap();
    let mut tx = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut ty = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 1, None).unwrap();
    let metric = ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, 1);
    let t0 = std::time::Instant::now();
    for s in (0..n).step_by(batch) {
        let e = (s + batch).min(n);
        tx.mmap_append(&x.slice(ndarray::s![s..e, ..])).unwrap();
        ty.mmap_append(&Array2::zeros((e - s, 1)).view()).unwrap();
        idx.sync_from_stores(&tx, &ty, &metric, e).unwrap();
    }
    let build = t0.elapsed().as_secs_f64();
    let runs = idx.all_runs();
    let leaf0: usize = runs.iter().map(|r| r.disk_leaf_reads.load(Relaxed)).sum();
    let node0: usize = runs.iter().map(|r| r.node_pages_requested.load(Relaxed)).sum();
    let t1 = std::time::Instant::now();
    let k = 10;
    let res = idx.search(&tx, &ty, &q.view(), k, false, &metric).unwrap();
    let qt = t1.elapsed().as_secs_f64();
    let runs = idx.all_runs();
    let leaf1: usize = runs.iter().map(|r| r.disk_leaf_reads.load(Relaxed)).sum();
    let node1: usize = runs.iter().map(|r| r.node_pages_requested.load(Relaxed)).sum();
    let mut hits = 0;
    for (qi, qr) in q.outer_iter().enumerate() {
        let mut ds: Vec<(f64, i64)> = x
            .outer_iter()
            .enumerate()
            .map(|(i, xr)| (xr.iter().zip(qr.iter()).map(|(a, b)| (a - b) * (a - b)).sum(), i as i64))
            .collect();
        ds.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        hits += ds[..k].iter().filter(|t| res.indices.row(qi).iter().any(|&h| h == t.1)).count();
    }
    let nq = q.nrows() as f64;
    let sizes: Vec<usize> = runs.iter().map(|r| r.num_rows).filter(|&s| s > 0).collect();
    eprintln!(
        "PROBE d={d} n={n} batch={batch} recall@10={:.3} disk_leaf/q={:.2} node_pg/q={:.2} runs={} build_s={build:.1} query_ms/q={:.3} sizes={sizes:?}",
        hits as f64 / (k as f64 * nq),
        (leaf1 - leaf0) as f64 / nq,
        (node1 - node0) as f64 / nq,
        sizes.len(),
        1e3 * qt / nq
    );
}

#[test]
#[ignore]
fn mutation_probe() {
    for &(d, batch) in &[(4usize, 97usize), (8, 1000)] {
        for &n in &[30_000usize, 100_000, 300_000] {
            probe(n, d, batch);
        }
    }
}
