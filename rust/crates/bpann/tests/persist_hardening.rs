//! Persist-on-close hardening tests: in-session parity and idempotency.

use ennbo_bpann::BpannBackend;
use tempfile::TempDir;

#[test]
fn multi_fragment_persist_preserves_in_session_neighbors() {
    use std::fs;
    let dir = TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    let rows = 2500usize;
    let dim = 4usize;
    let query = ndarray::Array2::from_shape_fn((1, dim), |(_, j)| j as f64 * 0.01);
    let mut b = BpannBackend::new_empty(path.clone(), dim, 1)
        .unwrap()
        .with_pending_flush_threshold(1000)
        .with_defer_append_indexing(true);
    for (start, count) in [(0, 1000usize), (1000, 1000usize), (2000, 500usize)] {
        let x = ndarray::Array2::from_shape_fn((count, dim), |(i, j)| (start + i + j) as f64);
        let y = ndarray::Array2::from_shape_fn((count, 1), |(i, _)| (start + i) as f64);
        b.append_rows(&x.view(), &y.view(), None).unwrap();
        b.ensure_index_sync().unwrap();
    }
    assert_eq!(b.indexed_rows(), rows);
    let (pre_dist, pre_idx) = b.search(&query.view(), 5, false).unwrap();
    b.persist_index_to_disk().unwrap();
    let (post_dist, post_idx) = b.search(&query.view(), 5, false).unwrap();
    assert_eq!(pre_idx, post_idx);
    assert_eq!(pre_dist, post_dist);
    let header_text = fs::read_to_string(path.join("index/lnn_manifest.json")).expect("manifest");
    assert!(
        header_text.contains("\"indexed_rows\":2500"),
        "header: {header_text}"
    );
}

const MANIFEST: &str = "index/lnn_manifest.json";

fn random_rows(n: usize, d: usize, seed: u64) -> ndarray::Array2<f64> {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand::rngs::ChaCha8Rng::seed_from_u64(seed);
    ndarray::Array2::from_shape_fn((n, d), |_| rng.random::<f64>())
}

fn brute_top5(x: &ndarray::Array2<f64>, q: &ndarray::Array2<f64>) -> ndarray::Array2<i64> {
    ndarray::Array2::from_shape_fn((q.nrows(), 5), |(r, c)| {
        let mut d: Vec<(f64, i64)> = x
            .outer_iter()
            .enumerate()
            .map(|(i, row)| (row.iter().zip(q.row(r)).map(|(a, b)| (a - b).powi(2)).sum(), i as i64))
            .collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        d[c].1
    })
}

/// Builds and persists an LNN store of `x`, then applies `damage` to its files before reopening.
/// Whatever the damage, the reopened store must index every row and answer exactly.
fn reopen_after(damage: impl FnOnce(&std::path::Path)) -> (TempDir, BpannBackend) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    let x = random_rows(3000, 4, 5);
    let y = ndarray::Array2::zeros((3000, 1));
    let mut b = BpannBackend::new_empty(path.clone(), 4, 1).unwrap();
    for lo in (0..3000).step_by(1000) {
        b.append_rows(&x.slice(ndarray::s![lo..lo + 1000, ..]), &y.slice(ndarray::s![lo..lo + 1000, ..]), None)
            .unwrap();
        b.ensure_index_sync().unwrap();
    }
    b.persist_index_to_disk().unwrap();
    drop(b);
    damage(&path);
    let b2 = BpannBackend::reopen(path).unwrap().with_search_scope(ennbo_bpann::lsm::profile::SearchScope::Exhaustive);
    assert_eq!(b2.indexed_rows(), 3000);
    let q = random_rows(20, 4, 6);
    let (_, idx) = b2.search(&q.view(), 5, false).unwrap();
    assert_eq!(idx, brute_top5(&x, &q));
    (dir, b2)
}

#[test]
fn reopen_rebuilds_from_the_row_stores_when_the_manifest_is_corrupt() {
    reopen_after(|p| {
        let mut bytes = std::fs::read(p.join(MANIFEST)).unwrap();
        for byte in bytes.iter_mut().skip(100).take(100) {
            *byte ^= 0xFF;
        }
        std::fs::write(p.join(MANIFEST), bytes).unwrap();
    });
}

#[test]
fn reopen_rebuilds_when_a_run_file_is_missing() {
    reopen_after(|p| {
        let leaves = std::fs::read_dir(p.join("index"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|f| f.extension().is_some_and(|e| e == "leaves"))
            .expect("a run leaves file");
        std::fs::remove_file(leaves).unwrap();
    });
}

#[test]
fn a_crash_while_staging_the_manifest_keeps_the_previous_one() {
    reopen_after(|p| std::fs::write(p.join("index/lnn_manifest.json.tmp"), b"{\"trunc").unwrap());
}

#[test]
fn a_manifest_from_a_newer_format_version_is_not_misread() {
    reopen_after(|p| {
        let text = std::fs::read_to_string(p.join(MANIFEST)).unwrap();
        assert!(text.contains("\"version\":5"), "{text}");
        std::fs::write(p.join(MANIFEST), text.replace("\"version\":5", "\"version\":99")).unwrap();
    });
}

#[test]
fn a_manifest_under_the_pre_v1_name_is_adopted_and_migrated() {
    let mut run_names = String::new();
    let (dir, mut b) = reopen_after(|p| {
        let text = std::fs::read_to_string(p.join(MANIFEST)).unwrap();
        run_names = text.split("\"nodes_name\":\"").nth(1).unwrap().split('"').next().unwrap().to_string();
        std::fs::rename(p.join(MANIFEST), p.join("index/pages.bin")).unwrap();
    });
    let path = dir.path();
    b.append_row(&ndarray::Array1::from_elem(4, 0.5), &ndarray::array![0.0], None).unwrap();
    b.persist_index_to_disk().unwrap();
    assert!(!path.join("index/pages.bin").exists());
    let text = std::fs::read_to_string(path.join(MANIFEST)).unwrap();
    assert!(text.contains(&run_names), "adopted run {run_names} was rebuilt: {text}");
}

#[test]
fn soft_sync_search_metamorphic_matches_hard_persist() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    let mut soft = BpannBackend::new_empty(path.clone(), 3, 1)
        .unwrap()
        .with_pending_flush_threshold(10)
        .with_defer_append_indexing(true);
    let mut hard = BpannBackend::new_empty(path.join("hard"), 3, 1)
        .unwrap()
        .with_pending_flush_threshold(10)
        .with_defer_append_indexing(true);
    let x = ndarray::Array2::from_shape_fn((40, 3), |(i, j)| (i * 3 + j) as f64 * 0.1);
    let y = ndarray::Array2::from_shape_fn((40, 1), |(i, _)| i as f64);
    soft.append_rows(&x.view(), &y.view(), None).unwrap();
    hard.append_rows(&x.view(), &y.view(), None).unwrap();
    soft.ensure_index_sync().unwrap();
    hard.ensure_index_sync().unwrap();
    hard.persist_index_to_disk().unwrap();
    let query = ndarray::Array2::from_shape_fn((2, 3), |(i, j)| (i + j) as f64 * 0.07);
    let (d_soft, i_soft) = soft.search(&query.view(), 5, false).unwrap();
    let (d_hard, i_hard) = hard.search(&query.view(), 5, false).unwrap();
    assert_eq!(i_soft, i_hard);
    for (a, b) in d_soft.iter().zip(d_hard.iter()) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
}

#[test]
fn soft_sync_fuzz_pending_drain_all_seeds() {
    use rand::{RngExt, SeedableRng};
    use rand::rngs::ChaCha8Rng;
    let seed: u64 = 0x5EED_F1A5;
    println!("soft_sync_fuzz seed={seed}");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for trial in 0..8 {
        let dir = TempDir::new().unwrap();
        let threshold = rng.random_range(1usize..=7);
        let batches = rng.random_range(1usize..=5);
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1)
            .unwrap()
            .with_pending_flush_threshold(threshold)
            .with_defer_append_indexing(true);
        let mut total = 0usize;
        for _ in 0..batches {
            let n = rng.random_range(1usize..=threshold.saturating_mul(2).max(2));
            let x = ndarray::Array2::from_shape_fn((n, 2), |(i, j)| {
                rng.random::<f64>() + (total + i + j) as f64 * 0.01
            });
            let y = ndarray::Array2::from_shape_fn((n, 1), |(i, _)| (total + i) as f64);
            b.append_rows(&x.view(), &y.view(), None).unwrap();
            total += n;
            if b.pending_rows() >= threshold {
                b.ensure_index_sync().unwrap();
                assert_eq!(b.pending_rows(), 0, "trial={trial}");
            }
        }
        b.ensure_index_sync().unwrap();
        assert_eq!(b.indexed_rows(), total, "trial={trial}");
        assert!(!dir.path().join("index/lnn_manifest.json").exists());
        b.persist_index_to_disk().unwrap();
        assert!(dir.path().join("index/lnn_manifest.json").exists());
    }
}

#[test]
fn soft_sync_advances_index_without_rewriting_pages() {
    use std::fs;
    use std::hash::{Hash, Hasher};
    let dir = TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    let mut b = BpannBackend::new_empty(path.clone(), 4, 1)
        .unwrap()
        .with_pending_flush_threshold(100)
        .with_defer_append_indexing(true);
    let pages_path = path.join("index/lnn_manifest.json");
    assert!(!pages_path.exists());

    for (start, count) in [(0, 150usize), (150, 150usize)] {
        let x = ndarray::Array2::from_shape_fn((count, 4), |(i, j)| (start + i + j) as f64);
        let y = ndarray::Array2::from_shape_fn((count, 1), |(i, _)| (start + i) as f64);
        b.append_rows(&x.view(), &y.view(), None).unwrap();
        b.ensure_index_sync().unwrap();
    }
    assert_eq!(b.indexed_rows(), 300);
    assert!(!pages_path.exists(), "soft_sync must not create the manifest");

    let query = ndarray::Array2::from_shape_fn((1, 4), |(_, j)| j as f64 * 0.01);
    let (pre_dist, pre_idx) = b.search(&query.view(), 5, false).unwrap();
    assert!(pre_idx[[0, 0]] >= 0);

    b.persist_index_to_disk().unwrap();
    assert!(pages_path.exists());
    let pages_first = fs::read(&pages_path).unwrap();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    pages_first.hash(&mut hasher);
    let checksum = hasher.finish();

    b.ensure_index_sync().unwrap();
    let pages_after_soft = fs::read(&pages_path).unwrap();
    let mut hasher2 = std::collections::hash_map::DefaultHasher::new();
    pages_after_soft.hash(&mut hasher2);
    assert_eq!(
        checksum,
        hasher2.finish(),
        "soft_sync must not rewrite the manifest after hard persist"
    );
    let (post_dist, post_idx) = b.search(&query.view(), 5, false).unwrap();
    assert_eq!(pre_idx, post_idx);
    assert_eq!(pre_dist, post_dist);
}

#[test]
fn soft_sync_keeps_disk_dirty_until_hard_persist() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    let mut b = BpannBackend::new_empty(path.clone(), 2, 1)
        .unwrap()
        .with_pending_flush_threshold(10)
        .with_defer_append_indexing(true);
    let x = ndarray::Array2::from_shape_fn((20, 2), |(i, j)| (i + j) as f64);
    let y = ndarray::Array2::from_shape_fn((20, 1), |(i, _)| i as f64);
    b.append_rows(&x.view(), &y.view(), None).unwrap();
    b.ensure_index_sync().unwrap();
    assert_eq!(b.indexed_rows(), 20);

    b.persist_index_to_disk().unwrap();
    assert!(path.join("index/lnn_manifest.json").exists());

    let pages = std::fs::read(path.join("index/lnn_manifest.json")).unwrap();
    b.persist_index_to_disk().unwrap();
    assert_eq!(pages, std::fs::read(path.join("index/lnn_manifest.json")).unwrap());
}

#[test]
fn persist_idempotent_skips_pages_rewrite() {
    use std::fs;
    let dir = TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    let mut b = BpannBackend::new_empty(path.clone(), 4, 1)
        .unwrap()
        .with_pending_flush_threshold(1000)
        .with_defer_append_indexing(true);
    let x = ndarray::Array2::from_shape_fn((500, 4), |(i, j)| (i + j) as f64);
    let y = ndarray::Array2::from_shape_fn((500, 1), |(i, _)| i as f64);
    b.append_rows(&x.view(), &y.view(), None).unwrap();
    b.ensure_index_sync().unwrap();
    b.persist_index_to_disk().unwrap();
    let pages_first = fs::read(path.join("index/lnn_manifest.json")).unwrap();
    b.persist_index_to_disk().unwrap();
    let pages_second = fs::read(path.join("index/lnn_manifest.json")).unwrap();
    assert_eq!(pages_first, pages_second);
}
