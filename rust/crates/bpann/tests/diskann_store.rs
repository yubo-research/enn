use ennbo_bpann::neighbor_index::{DiskIndex, DISKANN_NO_METRIC_LEARNING};
use ennbo_bpann::BpannBackend;
use ndarray::{Array1, Array2};
use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use tempfile::TempDir;

fn rows(n: usize, d: usize, seed: u64) -> (Array2<f64>, Array2<f64>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let x = Array2::from_shape_fn((n, d), |_| rng.random::<f64>());
    let y = Array2::from_shape_fn((n, 1), |(i, _)| x[[i, 0]] + 2.0 * x[[i, 1]]);
    (x, y)
}

fn diskann_backend(dir: &TempDir, d: usize) -> BpannBackend {
    BpannBackend::new_with_index(
        dir.path().to_path_buf(),
        Array2::zeros((0, d)),
        Array2::zeros((0, 1)),
        None,
        Some(DiskIndex::DiskAnn),
    )
    .unwrap()
}

fn exact_knn(x: &Array2<f64>, q: &[f64], k: usize) -> Vec<i64> {
    let mut scored: Vec<(f64, i64)> = (0..x.nrows())
        .map(|i| {
            let d: f64 = x.row(i).iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
            (d, i as i64)
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|(_, i)| i).collect()
}

fn add_one_at_a_time(b: &mut BpannBackend, x: &Array2<f64>, y: &Array2<f64>) {
    for i in 0..x.nrows() {
        b.append_rows(
            &x.slice(ndarray::s![i..i + 1, ..]),
            &y.slice(ndarray::s![i..i + 1, ..]),
            None,
        )
        .unwrap();
    }
}

#[test]
fn diskann_store_recall_matches_exact_search() {
    let (n, d, k) = (1500, 10, 10);
    let dir = TempDir::new().unwrap();
    let (x, y) = rows(n, d, 7);
    let mut b = diskann_backend(&dir, d);
    add_one_at_a_time(&mut b, &x, &y);
    assert_eq!(DiskIndex::load(dir.path()).unwrap(), Some(DiskIndex::DiskAnn));
    assert_eq!(b.indexed_rows(), n);
    let (qx, _) = rows(50, d, 99);
    let (_, idx, yn) = b.search_with_y(&qx.view(), k, false).unwrap();
    let yn = yn.unwrap();
    let mut hits = 0;
    for q in 0..qx.nrows() {
        let truth = exact_knn(&x, qx.row(q).as_slice().unwrap(), k);
        hits += idx.row(q).iter().filter(|i| truth.contains(i)).count();
        let first = idx[[q, 0]] as usize;
        assert_eq!(yn[[q * k, 0]], y[[first, 0]]);
    }
    let recall = hits as f64 / (qx.nrows() * k) as f64;
    assert!(recall >= 0.95, "diskann recall@{k} = {recall}");
}

#[test]
fn diskann_store_reopens_and_excludes_own_row() {
    let (n, d) = (500, 4);
    let dir = TempDir::new().unwrap();
    let (x, y) = rows(n, d, 3);
    {
        let mut b = diskann_backend(&dir, d);
        add_one_at_a_time(&mut b, &x, &y);
        b.persist_index_to_disk().unwrap();
    }
    let mut b = BpannBackend::reopen(dir.path().to_path_buf()).unwrap();
    assert_eq!((DiskIndex::load(dir.path()).unwrap(), b.indexed_rows()), (Some(DiskIndex::DiskAnn), n));
    let q = x.slice(ndarray::s![5..6, ..]);
    let (_, keep) = b.search(&q, 3, false).unwrap();
    let (_, skip) = b.search(&q, 3, true).unwrap();
    assert_eq!(keep[[0, 0]], 5);
    assert!(!skip.row(0).iter().any(|&i| i == 5));
    let err = b.rescale_metric(&Array1::from_elem(d, 2.0)).unwrap_err();
    assert!(err.to_string().contains(DISKANN_NO_METRIC_LEARNING));
    b.mark_index_stale().unwrap();
    assert_eq!(b.indexed_rows(), 0);
    b.ensure_index_sync().unwrap();
    assert_eq!(b.indexed_rows(), n);
}

#[test]
fn backing_store_choice_is_fixed_per_work_dir() {
    let dir = TempDir::new().unwrap();
    drop(diskann_backend(&dir, 2));
    let err = BpannBackend::new_with_index(
        dir.path().to_path_buf(),
        Array2::zeros((0, 2)),
        Array2::zeros((0, 1)),
        None,
        Some(DiskIndex::Lsm),
    );
    assert!(err.is_err());
    assert!(DiskIndex::parse("btree").is_err());
    assert_eq!(DiskIndex::parse("diskann").unwrap().name(), "diskann");
    assert!(DiskIndex::DiskAnn.check_metric_learning().is_err());
    assert!(DiskIndex::Lsm.check_metric_learning().is_ok());
}
