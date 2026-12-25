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
    idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), train_x.nrows)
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
    idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), train_x.nrows)
        .unwrap();

    let q = Array2::from_shape_vec((2, d), vec![0.05, 0.0, 100.03, 0.0]).unwrap();
    let res = idx
        .search(&train_x, &train_y, &q.view(), 3, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
        .unwrap();
    assert!(res.indices[[0, 0]] < 1200);
    assert!(res.indices[[1, 0]] >= 1200);

    idx.persist().unwrap();
    let mut reopened = LsmKdIndex::new(dir.path().join("idx"), d, m);
    assert!(reopened.adopt_persisted().unwrap());
    let res2 = reopened
        .search(&train_x, &train_y, &q.view(), 3, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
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
    for batch in 0..71 {
        let rows = if batch < 70 { 1000 } else { 300 };
        let x = Array2::from_shape_fn((rows, d), |_| next());
        let y = Array2::from_shape_fn((rows, m), |_| next());
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), train_x.nrows)
            .unwrap();
    }
    let runs = idx.all_runs();
    assert!(runs.iter().any(|r| r.is_in_memory()) && runs.iter().any(|r| !r.is_in_memory()));
    assert!(runs.iter().all(|r| r.is_in_memory() == (r.num_rows <= crate::lsm::profile::MEMORY_RUN_ROWS)));
    let q = Array2::from_shape_fn((40, d), |_| next());
    let before = idx
        .search(&train_x, &train_y, &q.view(), 5, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
        .unwrap();
    idx.persist().unwrap();
    let mut reopened =
        LsmKdIndex::new(dir.path().join("idx"), d, m);
    assert!(reopened.adopt_persisted().unwrap());
    assert!(reopened.all_runs().iter().all(|r| !r.is_in_memory()));
    let after = reopened
        .search(&train_x, &train_y, &q.view(), 5, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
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
        idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), train_x.nrows)
            .unwrap();
    }
    let q = Array2::from_shape_fn((64, d), |_| next());
    let all = idx
        .search(&train_x, &train_y, &q.view(), 5, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
        .unwrap();
    for half in 0..2 {
        let part = q.slice(ndarray::s![half * 32..(half + 1) * 32, ..]).to_owned();
        let res = idx
            .search(&train_x, &train_y, &part.view(), 5, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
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
        metric: &crate::distance::ScaledMetric::unscaled(2),
        leaves_per_query: 1,
        threads: crate::lsm::query_threads::ThreadLimit::AtMost(1),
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
    idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), train_x.nrows)
        .unwrap();
    let fan_in = crate::lsm::profile::FAN_IN;
    assert!(idx.levels.first().map_or(0, Vec::len) < fan_in);
    assert!(idx.levels.len() >= 2 || !idx.compactions.is_empty());
    idx.persist().unwrap();

    let mut reopened = LsmKdIndex::new(dir.path().join("idx"), d, m);
    assert!(reopened.adopt_persisted().unwrap());
    let q = Array2::from_shape_vec((1, d), vec![0.25, 0.25, 0.25]).unwrap();
    let res = reopened
        .search(&train_x, &train_y, &q.view(), 5, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
        .unwrap();
    assert_eq!(res.indices.ncols(), 5);
    assert!(res.y_neighbors.is_some());
}

#[test]
fn exclude_nearest_drops_own_row_even_when_a_lower_id_twin_ties_it() {
    let dir = TempDir::new().unwrap();
    let (d, m, n) = (3, 1, 2000);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let scale = [1.0; 3];
    let mut state = 4242u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut x = Array2::from_shape_fn((n, d), |_| next());
    let y = Array2::from_shape_fn((n, m), |(i, _)| i as f64);
    let pairs: Vec<(usize, usize, f64)> = (0..8)
        .map(|j| (j * 97, 1000 + j * 113, [1e-6, 1e-7, 1e-9, 0.0][j % 4]))
        .collect();
    for &(low, high, eps) in &pairs {
        for c in 0..d {
            x[[low, c]] = x[[high, c]] + eps;
        }
    }
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&y.view()).unwrap();
    idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), n).unwrap();
    let q = Array2::from_shape_fn((pairs.len(), d), |(r, c)| x[[pairs[r].1, c]]);
    let res = idx
        .search(&train_x, &train_y, &q.view(), 3, true, &crate::distance::ScaledMetric::unscaled(scale.len()))
        .unwrap();
    for (r, &(low, high, eps)) in pairs.iter().enumerate() {
        let row: Vec<i64> = res.indices.row(r).to_vec();
        let (low, high) = (low as i64, high as i64);
        if eps > 0.0 {
            assert!(!row.contains(&high), "own row {high} returned (eps={eps}): {row:?}");
            assert_eq!(row[0], low, "twin {low} must be nearest (eps={eps}): {row:?}");
        } else {
            // Exact duplicates are indistinguishable without row ids: exactly one survives.
            assert!(row.contains(&low) != row.contains(&high), "duplicates {low},{high}: {row:?}");
        }
    }
}

#[test]
fn each_row_gets_the_same_neighbours_at_every_batch_size() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (4, 1);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let scale = [1.0; 4];
    let mut state = 3u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..4 {
        let x = Array2::from_shape_fn((1500, d), |_| next());
        let y = Array2::from_shape_fn((1500, m), |_| next());
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(scale.len()), train_x.nrows)
            .unwrap();
    }
    let q = Array2::from_shape_fn((40, d), |_| next());
    let k = 10;
    let alone: Vec<Vec<i64>> = (0..q.nrows())
        .map(|r| {
            let one = q.slice(ndarray::s![r..r + 1, ..]).to_owned();
            let res = idx
                .search(&train_x, &train_y, &one.view(), k, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
                .unwrap();
            res.indices.row(0).to_vec()
        })
        .collect();
    for batch in [8, 9, 40] {
        let part = q.slice(ndarray::s![..batch, ..]).to_owned();
        let res = idx
            .search(&train_x, &train_y, &part.view(), k, false, &crate::distance::ScaledMetric::unscaled(scale.len()))
            .unwrap();
        for (r, want) in alone.iter().take(batch).enumerate() {
            assert_eq!(&res.indices.row(r).to_vec(), want, "row {r} in a batch of {batch}");
        }
    }
}

fn brute_knn(train_x: &MmapColumnStore, q: &[f64], scale: &[f64], k: usize) -> Vec<i64> {
    let mut d2: Vec<(f64, i64)> = (0..train_x.nrows)
        .map(|i| {
            let row = train_x.mmap_row_slice(i).unwrap();
            let d: f64 = row.iter().zip(q).zip(scale).map(|((a, b), s)| ((a - b) / s).powi(2)).sum();
            (d, i as i64)
        })
        .collect();
    d2.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    d2.into_iter().take(k).map(|(_, i)| i).collect()
}

#[test]
fn scale_change_keeps_runs_exact_through_add_persist_and_reopen() {
    let dir = TempDir::new().unwrap();
    let (d, m, k) = (4, 1, 5);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    idx.set_search_scope(crate::lsm::profile::SearchScope::Exhaustive);
    let mut state = 99u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let old_scale = [1.0, 10.0, 0.1, 1.0];
    let new_scale = [0.1, 1.0, 10.0, 3.0];
    let add = |idx: &mut LsmKdIndex, tx: &mut MmapColumnStore, ty: &mut MmapColumnStore, s: &[f64], next: &mut dyn FnMut() -> f64| {
        let x = Array2::from_shape_fn((2000, d), |_| next());
        let y = Array2::from_shape_fn((2000, m), |_| next());
        tx.mmap_append(&x.view()).unwrap();
        ty.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(tx, ty, &crate::distance::ScaledMetric::scaled(s), tx.nrows).unwrap();
    };
    for _ in 0..2 {
        add(&mut idx, &mut train_x, &mut train_y, &old_scale, &mut next);
    }
    add(&mut idx, &mut train_x, &mut train_y, &new_scale, &mut next);
    let q = Array2::from_shape_fn((30, d), |_| next());
    let check = |idx: &LsmKdIndex, label: &str| {
        let res = idx
            .search(&train_x, &train_y, &q.view(), k, false, &crate::distance::ScaledMetric::scaled(&new_scale))
            .unwrap();
        for r in 0..q.nrows() {
            let want = brute_knn(&train_x, q.row(r).as_slice().unwrap(), &new_scale, k);
            assert_eq!(res.indices.row(r).to_vec(), want, "{label}: row {r}");
        }
    };
    check(&idx, "after scale change and add");
    idx.persist().unwrap();
    let mut reopened = LsmKdIndex::new(dir.path().join("idx"), d, m);
    reopened.set_search_scope(crate::lsm::profile::SearchScope::Exhaustive);
    assert!(reopened.adopt_persisted().unwrap());
    check(&reopened, "after reopen");
}

#[test]
fn manifest_adoption_follows_name_version_and_staging_rules() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (2, 1);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let x = Array2::from_shape_fn((700, d), |(i, j)| (i * 3 + j) as f64);
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&Array2::zeros((700, m)).view()).unwrap();
    let idx_dir = dir.path().join("idx");
    let mut idx = LsmKdIndex::new(idx_dir.clone(), d, m);
    idx.sync_from_stores(&train_x, &train_y, &crate::distance::ScaledMetric::unscaled(2), 700).unwrap();
    idx.persist().unwrap();
    let manifest = idx_dir.join(crate::lsm::MANIFEST_FILE);
    let adopts = || LsmKdIndex::new(idx_dir.clone(), d, m).adopt_persisted().unwrap();
    assert!(!idx_dir.join("header.json").exists(), "the manifest is the only metadata file");
    assert!(adopts());
    std::fs::write(idx_dir.join("lnn_manifest.json.tmp"), b"{").unwrap();
    assert!(adopts(), "a half-written staged manifest is ignored");
    let text = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(&manifest, text.replace("\"version\":5", "\"version\":6")).unwrap();
    assert!(!adopts(), "a newer format version is not misread");
    for old_ver in 1..=4 {
        std::fs::write(&manifest, text.replace("\"version\":5", &format!("\"version\":{old_ver}"))).unwrap();
        assert!(!adopts(), "version-{old_ver} runs have no exact coordinates, so the index is rebuilt");
    }
    std::fs::write(&manifest, &text).unwrap();
    let coords = std::fs::read_dir(&idx_dir).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|e| e == "coords"));
    let coords = coords.expect("premise: a persisted run has an exact-coordinate file");
    let saved = std::fs::read(&coords).unwrap();
    std::fs::remove_file(&coords).unwrap();
    assert!(!adopts(), "a run without its exact-coordinate file is rebuilt, not adopted");
    std::fs::write(&coords, saved).unwrap();
    assert!(adopts());
    std::fs::remove_file(&manifest).unwrap();
    std::fs::write(idx_dir.join("pages.bin"), &text).unwrap();
    assert!(adopts(), "a manifest under the pre-v1 name is still read");
    std::fs::write(idx_dir.join("pages.bin"), [0u8, 1, 2, 3]).unwrap();
    assert!(!adopts(), "binary pages from the legacy tree index are not misread");
}

#[test]
fn version_one_manifest_with_multi_page_leaves_is_rebuilt_not_misread() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (100, 1);
    assert!(LeafLayout::new(d, m).page_bytes > crate::lsm::leaf::PAGE_SIZE);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let x = Array2::from_shape_fn((700, d), |(i, j)| ((i * 7 + j * 3) % 101) as f64);
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&Array2::zeros((700, m)).view()).unwrap();
    let idx_dir = dir.path().join("idx");
    let metric = crate::distance::ScaledMetric::unscaled(d);
    let mut idx = LsmKdIndex::new(idx_dir.clone(), d, m);
    idx.sync_from_stores(&train_x, &train_y, &metric, 700).unwrap();
    idx.persist().unwrap();
    let manifest = idx_dir.join(crate::lsm::MANIFEST_FILE);
    let adopts = || LsmKdIndex::new(idx_dir.clone(), d, m).adopt_persisted().unwrap();
    assert!(adopts());
    let text = std::fs::read_to_string(&manifest).unwrap();
    for old_ver in [1, 2, 3, 4] {
        std::fs::write(&manifest, text.replace("\"version\":5", &format!("\"version\":{old_ver}"))).unwrap();
        assert!(!adopts(), "version-{old_ver} leaves use a different page size or lack exact coordinates");
    }
    std::fs::write(&manifest, &text).unwrap();
    assert!(adopts(), "the current D<=256 layout is read");
    let bad_page = text.replace(
        &format!("\"page_bytes\":{}", LeafLayout::new(d, m).page_bytes),
        "\"page_bytes\":8192",
    );
    std::fs::write(&manifest, bad_page).unwrap();
    assert!(!adopts(), "mismatched page_bytes triggers rebuild");
}

#[test]
fn wide_rows_with_few_heavy_dims_stay_exact_and_return_inline_targets() {
    let dir = TempDir::new().unwrap();
    let (d, m, k) = (48, 1, 10);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut state = 7u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = 4000;
    let x = Array2::from_shape_fn((n, d), |_| next());
    let y = Array2::from_shape_fn((n, m), |(i, _)| i as f64);
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&y.view()).unwrap();
    let scale: Vec<f64> = (0..d).map(|j| if j < 5 { 0.1 } else { 30.0 }).collect();
    let metric = crate::distance::ScaledMetric::scaled(&scale);
    assert!(LeafLayout::new(d, m).inline_y && !metric.heavy_dims().dims().is_empty());
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    idx.set_search_scope(crate::lsm::profile::SearchScope::Exhaustive);
    idx.sync_from_stores(&train_x, &train_y, &metric, n).unwrap();
    let q = Array2::from_shape_fn((25, d), |_| next());
    let res = idx.search(&train_x, &train_y, &q.view(), k, false, &metric).unwrap();
    let ys = res.y_neighbors.expect("targets are stored inline in the leaves");
    for r in 0..q.nrows() {
        let want = brute_knn(&train_x, q.row(r).as_slice().unwrap(), &scale, k);
        assert_eq!(res.indices.row(r).to_vec(), want, "row {r}");
        for (j, &id) in want.iter().enumerate() {
            assert_eq!(ys[[r * k + j, 0]], id as f64);
        }
    }
}

#[test]
fn budgeted_search_fills_k_but_only_exhaustive_search_is_exact() {
    let dir = TempDir::new().unwrap();
    let (d, m, k) = (8, 1, 5);
    let mut train_x =
        MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y =
        MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut state = 3u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = 20_000;
    let x = Array2::from_shape_fn((n, d), |_| next());
    let y = Array2::from_shape_fn((n, m), |_| next());
    train_x.mmap_append(&x.view()).unwrap();
    train_y.mmap_append(&y.view()).unwrap();
    let scale = vec![1.0; d];
    let metric = crate::distance::ScaledMetric::scaled(&scale);
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    idx.sync_from_stores(&train_x, &train_y, &metric, n).unwrap();
    let q = Array2::from_shape_fn((40, d), |_| next());
    let budgeted = idx.search(&train_x, &train_y, &q.view(), k, false, &metric).unwrap();
    idx.set_search_scope(crate::lsm::profile::SearchScope::Exhaustive);
    let exhaustive = idx.search(&train_x, &train_y, &q.view(), k, false, &metric).unwrap();
    let mut differing_rows = 0;
    for r in 0..q.nrows() {
        let want = brute_knn(&train_x, q.row(r).as_slice().unwrap(), &scale, k);
        assert_eq!(exhaustive.indices.row(r).to_vec(), want, "row {r}");
        assert!(budgeted.indices.row(r).iter().all(|&id| id >= 0), "row {r} not filled");
        differing_rows += usize::from(budgeted.indices.row(r).to_vec() != want);
    }
    assert!(differing_rows > 0, "a budgeted leaf search cannot be exact on 20k rows in 8 dimensions");
}

#[test]
fn pinned_indexes_answer_identically_and_stay_within_the_budget() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (3, 1);
    let metric = crate::distance::ScaledMetric::unscaled(d);
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let mut state = 91u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..70 {
        let x = Array2::from_shape_fn((1000, d), |_| next());
        let y = Array2::from_shape_fn((1000, m), |_| next());
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, train_x.nrows).unwrap();
    }
    let q = Array2::from_shape_fn((200, d), |_| next());
    let disk_runs = || idx.all_runs().into_iter().filter(|r| !r.is_in_memory()).count();
    assert!(disk_runs() > 0);
    let first = idx.search(&train_x, &train_y, &q.view(), 5, false, &metric).unwrap();
    assert!(idx.all_runs().iter().all(|r| !r.is_in_memory() || r.pinned_index_bytes() == 0));
    let runs = idx.all_runs();
    assert_eq!(crate::lsm::index_cache::pin_within(&runs, q.nrows(), 0), 0, "a zero budget pins nothing");
    assert!(runs.iter().any(|r| r.index_io_pages(q.nrows()) > 0), "first batch recorded index reads");
    let second = idx.search(&train_x, &train_y, &q.view(), 5, false, &metric).unwrap();
    let runs = idx.all_runs();
    let pinned: usize = runs.iter().map(|r| r.pinned_index_bytes()).sum();
    assert!(pinned > 0 && pinned <= crate::lsm::index_cache::INDEX_CACHE_BYTES);
    assert!(runs.iter().filter(|r| r.pinned_index_bytes() > 0).all(|r| r.index_resident() && r.index_io_pages(1) == 0));
    let third = idx.search(&train_x, &train_y, &q.view(), 5, false, &metric).unwrap();
    assert_eq!(first.indices, second.indices);
    assert_eq!(first.indices, third.indices);
    assert_eq!(first.dist2s, third.dist2s);
}

#[test]
fn an_empty_index_prefix_falls_back_to_disk_and_answers_identically() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (3, 1);
    let metric = crate::distance::ScaledMetric::unscaled(d);
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let mut state = 5u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..70 {
        let x = Array2::from_shape_fn((1000, d), |_| next());
        let y = Array2::from_shape_fn((1000, m), |_| next());
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, train_x.nrows).unwrap();
    }
    let q = Array2::from_shape_fn((300, d), |_| next());
    let before = idx.search(&train_x, &train_y, &q.view(), 5, false, &metric).unwrap();
    let runs = idx.all_runs();
    let big = runs.iter().filter(|r| !r.is_in_memory()).max_by_key(|r| r.nodes_bytes()).unwrap();
    big.pin_index(0).unwrap();
    assert_eq!(big.pinned_index_bytes(), 0);
    assert!(!big.index_resident() && big.index_io_pages(q.nrows()) == 0, "pinned once, nothing resident");
    big.pin_index(usize::MAX).unwrap();
    assert_eq!(big.pinned_index_bytes(), 0, "a run is pinned once");
    let after = idx.search(&train_x, &train_y, &q.view(), 5, false, &metric).unwrap();
    assert_eq!(before.indices, after.indices);
    assert_eq!(before.dist2s, after.dist2s);
}

#[test]
fn the_large_run_leaf_allowance_does_not_depend_on_how_many_small_runs_exist() {
    let dir = TempDir::new().unwrap();
    let (d, m) = (3, 1);
    let mut train_x = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
    let mut train_y = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
    let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
    let metric = crate::distance::ScaledMetric::unscaled(d);
    for batch in 0..71u32 {
        let rows = if batch < 70 { 1000 } else { 300 };
        let x = Array2::from_shape_fn((rows, d), |(i, j)| ((i * 7919 + j * 104_729 + batch as usize * 31) % 1000) as f64 / 1000.0);
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&Array2::zeros((rows, m)).view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, &metric, train_x.nrows).unwrap();
    }
    let runs = idx.all_runs();
    let small_rows = crate::lsm::profile::memory_run_rows(d, m);
    let large: Vec<_> = runs.iter().copied().filter(|r| r.num_rows > small_rows).collect();
    let small = runs.iter().filter(|r| r.num_rows > 0 && r.num_rows <= small_rows).count();
    assert!(!large.is_empty() && small > 0, "need large and small runs");
    let layout = LeafLayout::new(d, m);
    assert_eq!(large_leaf_budget(&runs, small_rows, 1), large_leaf_budget(&large, small_rows, 1));
    assert_eq!(large_leaf_budget(&large, small_rows, 1), large.len() + crate::lsm::profile::LARGE_RUN_EXTRA_LEAVES);
    assert_eq!(
        leaf_budget(&runs, &layout, 1),
        leaf_budget(&large, &layout, 1) + small * crate::lsm::profile::SMALL_RUN_LEAF_BUDGET
    );
}
