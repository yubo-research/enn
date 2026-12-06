use ndarray::Array2;
use tempfile::TempDir;

use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;

#[test]
fn stores_up_to_the_exact_scan_size_return_exact_neighbors() {
    for d in [3, 40] {
        exact_up_to_the_scan_size(d);
    }
}

fn exact_up_to_the_scan_size(d: usize) {
    let dir = TempDir::new().unwrap();
    let (m, n, k) = (1, crate::lsm::profile::exact_scan_rows(d), 10);
    let mut state = 31u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let x = Array2::from_shape_fn((n, d), |_| next());
    let y = Array2::from_shape_fn((n, m), |_| next());
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&y.view()).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let scale = vec![1.0; d];
    idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), n).unwrap();
    assert!(!idx.all_runs().is_empty());
    let q = Array2::from_shape_fn((64, d), |_| next());
    let res = idx.search(&train_x, &train_y, &q.view(), k, false, &crate::distance::ScaledMetric::unscaled(scale.len())).unwrap();
    for i in 0..q.nrows() {
        let mut d2: Vec<(f64, usize)> = (0..n)
            .map(|r| {
                let dist = (0..d).map(|j| (q[[i, j]] - x[[r, j]]).powi(2)).sum::<f64>();
                (dist, r)
            })
            .collect();
        d2.sort_by(|a, b| a.0.total_cmp(&b.0));
        let want: Vec<i64> = d2[..k].iter().map(|&(_, r)| r as i64).collect();
        assert_eq!(res.indices.row(i).to_vec(), want);
    }
}
