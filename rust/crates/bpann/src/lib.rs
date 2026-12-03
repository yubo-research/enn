pub mod bpann_backend;
pub mod distance;
pub mod error;
pub mod index;
pub mod large_n_search;
pub mod lsm;
pub mod merge;
pub mod metric;
pub mod mmap_store;
pub mod observation;
pub mod ordered;
pub mod store_file;
pub mod tuning;

pub use bpann_backend::{
    soft_sync_build, soft_sync_publish, BpannBackend, DEFAULT_PENDING_FLUSH_THRESHOLD,
    DEFAULT_PENDING_HARD_FLUSH_THRESHOLD, PAPER_TEX_PATH,
};
pub use error::BpannError;
pub use index::{BpannIndex, IncrementalIndex};
pub use bpann_backend::search_indexed_and_pending;
pub use large_n_search::SearchPendingArgs;
pub use merge::{
    bpann_apply_exclude_nearest, bpann_merge_topk_candidates, merge_topk_precomputed_dist,
    merge_topk_precomputed_dist_with_self,
};
pub use observation::{bpann_remove_store, MAX_NUM_DIM, MAX_RECORD_STRIDE};
pub use ordered::OrderedF32;
pub use store_file::{
    bpann_lock_store, bpann_read_json, bpann_replace_json_text, bpann_write_json,
};
pub use tuning::{
    clear_tuning_provider, current_tuning, set_tuning_provider, BpannTuning,
    DEFAULT_EXHAUSTIVE_SEARCH_ROW_LIMIT, DEFAULT_SKIP_REFINEMENT_ROW_LIMIT,
    DEFAULT_STRUCTURED_BUILD_ROW_LIMIT, INDEX_COMPACT_FRAGMENT_MAX_MIN,
};

#[cfg(test)]
mod acceptance_tests {
    use super::*;
    use crate::distance::row_sq_l2;
    use crate::index::bpann_mean_recall_at_k;
    use ndarray::{array, Array1, Array2};
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::fs;
    use std::path::PathBuf;
    use tempfile::TempDir;

    const DATA_SEED: u64 = 42;
    const QUERY_SEED: u64 = 1;
    const N: usize = 128;
    const D: usize = 32;
    const K: usize = 10;
    const NUM_RECALL_QUERIES: usize = 5;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
    }

    fn synthetic_train(n: usize, d: usize, seed: u64) -> (Array2<f64>, Array2<f64>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let x: Array2<f64> = Array2::from_shape_fn((n, d), |_| rng.gen::<f64>());
        let y: Array2<f64> = Array2::from_shape_fn((n, 1), |_| rng.gen::<f64>());
        (x, y)
    }

    fn synthetic_f32(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..n)
            .map(|_| (0..d).map(|_| rng.gen::<f32>()).collect())
            .collect()
    }

    #[test]
    fn test_paper_tex_exists_and_nonempty() {
        let path = repo_root().join(PAPER_TEX_PATH);
        let meta = fs::metadata(&path).expect("paper tex");
        assert!(meta.len() > 0);
        assert_eq!(path, repo_root().join(PAPER_TEX_PATH));
    }

    #[test]
    fn test_open_rejects_num_dim_above_max() {
        let err = bpann_backend::open_rejects_num_dim(MAX_NUM_DIM + 1).unwrap_err();
        assert!(
            err.to_string().contains("MAX_NUM_DIM")
                || err.to_string().contains(&MAX_NUM_DIM.to_string())
        );
    }

    #[test]
    fn test_open_rejects_record_stride_above_max() {
        let huge_dim = MAX_RECORD_STRIDE / 8 + 1;
        let err = bpann_backend::open_rejects_record_stride(huge_dim).unwrap_err();
        assert!(err.to_string().contains("record_stride") || err.to_string().contains("8388608"));
    }

    #[test]
    fn test_append_rejects_shape_mismatch() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        let err = b
            .append_rows(&array![[0.0, 0.0, 0.0]].view(), &array![[0.0]].view(), None)
            .unwrap_err();
        assert!(matches!(err, BpannError::InvalidShape { .. }));
    }

    #[test]
    #[allow(non_snake_case)]
    fn MmapColumnStore() {
        use crate::mmap_store::MmapColumnStore;
        let dir = TempDir::new().unwrap();
        let mut store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), 2, None).unwrap();
        store.mmap_append(&array![[1.0, 0.0]].view()).unwrap();
        assert_eq!(store.nrows, 1);
    }

    #[test]
    fn test_mmap_row_roundtrip_f64() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        b.append_rows(
            &array![[1.23456789, 9.87654321]].view(),
            &array![[0.5]].view(),
            None,
        )
        .unwrap();
        let row = b.mmap_row_slice(0).unwrap();
        assert_eq!(row[0].to_bits(), 1.23456789f64.to_bits());
        assert_eq!(row[1].to_bits(), 9.87654321f64.to_bits());
    }

    #[test]
    fn test_observation_files_created_on_open() {
        let dir = TempDir::new().unwrap();
        let _b = BpannBackend::new_empty(dir.path().to_path_buf(), 3, 2).unwrap();
        assert!(dir.path().join("train_x.bin").exists());
        assert!(dir.path().join("train_y.bin").exists());
        assert!(dir.path().join("metadata.json").exists());
    }

    #[test]
    fn test_persist_does_not_resurrect_a_removed_or_replaced_store() {
        let dir = TempDir::new().unwrap();
        let work_dir = dir.path().join("store");
        let (x, y) = synthetic_train(64, 4, 11);
        let mut b = BpannBackend::new_empty(work_dir.clone(), 4, 1).unwrap();
        b.append_rows(&x.view(), &y.view(), None).unwrap();
        fs::remove_dir_all(&work_dir).unwrap();
        b.persist_index_to_disk().unwrap();
        assert!(!work_dir.exists());
        let _newer = BpannBackend::new_empty(work_dir.clone(), 4, 1).unwrap();
        b.persist_index_to_disk().unwrap();
        assert!(!work_dir.join("index").join("pages.bin").exists());
    }

    #[test]
    fn test_y_yvar_not_in_index_pages() {
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(64, 4, 7);
        let y_sentinel = Array2::from_elem((64, 1), 12345.6789);
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            x,
            y_sentinel,
            Some(y),
            false,
            Array1::ones(4),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        let page_bytes = b.page_bytes();
        let sentinel_bytes = 12345.6789f64.to_le_bytes();
        assert!(
            !page_bytes.windows(8).any(|w| w == sentinel_bytes),
            "y payload found in index pages"
        );
    }

    #[test]
    fn test_train_rows_at_returns_matching_y_yvar() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        b.append_rows(
            &array![[0.0, 0.0], [1.0, 0.0]].view(),
            &array![[0.0], [1.0]].view(),
            Some(&array![[0.1], [0.2]].view()),
        )
        .unwrap();
        let (tx, ty, yv) = b.train_rows_at(&[1]).unwrap();
        assert_eq!(tx[[0, 0]], 1.0);
        assert_eq!(ty[[0, 0]], 1.0);
        assert_eq!(yv.unwrap()[[0, 0]], 0.2);
    }

    #[test]
    fn test_search_returns_correct_shapes() {
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(32, 8, 1);
        let mut b = BpannBackend::new(dir.path().to_path_buf(), x, y, None, false, Array1::ones(8))
            .unwrap();
        b.ensure_index_sync().unwrap();
        let queries = Array2::zeros((3, 8));
        let (d, i) = b.search(&queries.view(), 5, false).unwrap();
        assert_eq!(d.shape(), &[3, 5]);
        assert_eq!(i.shape(), &[3, 5]);
    }

    fn brute_force_oracle(b: &BpannBackend, query: &[f64], k: usize) -> Vec<i64> {
        let mut scored: Vec<(i64, f64)> = (0..b.len())
            .map(|i| {
                let row = b.mmap_row_slice(i).unwrap();
                let mut acc = 0.0;
                for (&q, &r) in query.iter().zip(row.iter()) {
                    let d = q - r;
                    acc += d * d;
                }
                (i as i64, acc)
            })
            .collect();
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        scored.into_iter().map(|(id, _)| id).collect()
    }

    #[test]
    fn test_search_single_query_matches_brute_force_small_n() {
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(64, 8, 3);
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            x.clone(),
            y,
            None,
            false,
            Array1::ones(8),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        let q = x.row(0).to_owned();
        let (d, idx) = b
            .search(&q.view().insert_axis(ndarray::Axis(0)), 10, false)
            .unwrap();
        let expected = brute_force_oracle(&b, q.as_slice().unwrap(), 10);
        let got: Vec<i64> = idx.row(0).iter().copied().collect();
        assert_eq!(got, expected);
        for j in 0..10 {
            let row = b.mmap_row_slice(expected[j] as usize).unwrap();
            let mut acc = 0.0;
            for (&qv, &rv) in q.iter().zip(row.iter()) {
                let diff = qv - rv;
                acc += diff * diff;
            }
            assert!((d[[0, j]] - acc).abs() < 1e-3);
        }
    }

    #[test]
    fn test_search_exclude_nearest_drops_self() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        b.append_rows(
            &array![[0.0, 0.0], [1.0, 0.0]].view(),
            &array![[0.0], [1.0]].view(),
            None,
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        let (_, idx) = b.search(&array![[0.0, 0.0]].view(), 1, true).unwrap();
        assert_eq!(idx[[0, 0]], 1);
    }

    /// Regression: with pending (unindexed) rows, exclude_nearest on a novel query
    /// must keep the true NN from pending (Exact LOO), not a far indexed decoy.
    /// Requires the pending brute-force leg to fetch pool_k (= search_k+1), not k_eff.
    #[test]
    fn test_search_exclude_nearest_pending_keeps_novel_nn() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 1, 1).unwrap();

        b.append_rows(
            &array![[1000.0], [1001.0], [1002.0]].view(),
            &array![[0.0], [0.0], [0.0]].view(),
            None,
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        assert_eq!(b.indexed_rows(), 3);

        b.append_rows(
            &array![[1.0], [2.0]].view(),
            &array![[0.0], [0.0]].view(),
            None,
        )
        .unwrap();
        assert_eq!(b.pending_rows(), 0);
        let (_, idx) = b.search(&array![[0.0]].view(), 1, true).unwrap();
        assert_eq!(
            idx[[0, 0]],
            3,
            "exclude_nearest novel+pending must keep true NN pending (3), got {}",
            idx[[0, 0]]
        );
    }

    /// Same pending path at search_k > 1: novel exclude keeps the pending distance
    /// ladder (ranks 1..k), not promote a far indexed decoy.
    #[test]
    fn test_search_exclude_nearest_pending_ladder_topk() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 1, 1).unwrap();
        b.append_rows(
            &array![[1000.0], [1001.0], [1002.0]].view(),
            &array![[0.0], [0.0], [0.0]].view(),
            None,
        )
        .unwrap();
        b.ensure_index_sync().unwrap();

        b.append_rows(
            &array![[1.0], [2.0], [3.0], [4.0], [5.0]].view(),
            &array![[0.0], [0.0], [0.0], [0.0], [0.0]].view(),
            None,
        )
        .unwrap();
        assert_eq!(b.pending_rows(), 0);
        let (_, idx) = b.search(&array![[0.0]].view(), 4, true).unwrap();
        let got: Vec<i64> = idx.row(0).iter().copied().collect();
        assert_eq!(
            got,
            vec![3, 4, 5, 6],
            "exclude_nearest novel pending ladder must return pending ranks 1..4, got {got:?}"
        );
    }

    #[test]
    fn test_search_batch_matches_rowwise() {
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(48, 6, 11);
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            x.clone(),
            y,
            None,
            false,
            Array1::ones(6),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        let batch = x.slice(ndarray::s![0..3, ..]).to_owned();
        let (bd, bi) = b.search(&batch.view(), 5, false).unwrap();
        for r in 0..3 {
            let (sd, si) = b
                .search(&batch.slice(ndarray::s![r..r + 1, ..]), 5, false)
                .unwrap();
            assert_eq!(bi.row(r).to_vec(), si.row(0).to_vec());
            for c in 0..5 {
                assert!((bd[[r, c]] - sd[[0, c]]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn test_tree_recall_after_ensure_index_sync() {
        let n = 15_000usize;
        let d = 10usize;
        let k = 9usize;
        let batch = 200usize;
        let num_queries = 20usize;
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(n, d, DATA_SEED);
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), d, 1)
            .unwrap()
            .with_pending_flush_threshold(n)
            .with_pending_hard_flush_threshold(n)
            .with_defer_append_indexing(true);
        let mut start = 0usize;
        while start < n {
            let end = (start + batch).min(n);
            b.append_rows(
                &x.slice(ndarray::s![start..end, ..]),
                &y.slice(ndarray::s![start..end, ..]),
                None,
            )
            .unwrap();
            start = end;
        }
        b.ensure_index_sync().unwrap();
        assert_eq!(b.indexed_rows(), n);
        let tree = b.index_snapshot().expect("indexed snapshot");
        assert_eq!(tree.header.indexed_rows, n);
        let mut total_recall = 0.0;
        for q in 0..num_queries {
            let query = x.row(q).to_owned();
            let (_, idx) = b
                .search(&query.view().insert_axis(ndarray::Axis(0)), k, false)
                .unwrap();
            let got: Vec<i64> = idx.row(0).iter().copied().collect();
            let expected = brute_force_oracle(&b, query.as_slice().unwrap(), k);
            let hits = got.iter().filter(|id| expected.contains(id)).count();
            total_recall += hits as f64 / k as f64;
        }
        let recall = total_recall / num_queries as f64;
        assert!(
            recall >= 0.90,
            "recall@{k} after batched add + ensure_index_sync = {recall}"
        );
    }

    #[test]
    fn test_large_scale_batched_recall_default_flush() {
        let n = 16_384 + DEFAULT_PENDING_HARD_FLUSH_THRESHOLD;
        let d = 10usize;
        let k = 9usize;
        let batch = 200usize;
        let num_queries = 10usize;
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(n, d, DATA_SEED);
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), d, 1)
            .unwrap()
            .with_defer_append_indexing(true);
        let mut start = 0usize;
        while start < n {
            let end = (start + batch).min(n);
            b.append_rows(
                &x.slice(ndarray::s![start..end, ..]),
                &y.slice(ndarray::s![start..end, ..]),
                None,
            )
            .unwrap();
            start = end;
        }
        b.ensure_index_sync().unwrap();
        assert_eq!(b.indexed_rows(), n);
        assert!(b.index.tree.is_some());
        let mut total_recall = 0.0;
        for q in 0..num_queries {
            let query = x.row(q).to_owned();
            let (_, idx) = b
                .search(&query.view().insert_axis(ndarray::Axis(0)), k, false)
                .unwrap();
            let got: Vec<i64> = idx.row(0).iter().copied().collect();
            let expected = brute_force_oracle(&b, query.as_slice().unwrap(), k);
            let hits = got.iter().filter(|id| expected.contains(id)).count();
            total_recall += hits as f64 / k as f64;
        }
        let recall = total_recall / num_queries as f64;
        assert!(recall >= 0.90, "recall@{k} with default flush = {recall}");
    }

    #[test]
    fn test_cp0_bpann_ram_recall() {
        let vectors = synthetic_f32(N, D, DATA_SEED);
        let queries = synthetic_f32(NUM_RECALL_QUERIES, D, QUERY_SEED);
        let dir = TempDir::new().unwrap();
        let index = BpannIndex::build_from_vectors(
            &vectors,
            D,
            crate::index::DEFAULT_LEAF_CAPACITY,
            0,
            dir.path().join("index"),
        )
        .unwrap();
        let recall = bpann_mean_recall_at_k(&vectors, &queries, K, &index);
        assert!(recall >= 0.90, "recall@10 = {recall}");
    }

    #[test]
    fn test_search_scaled_l2_consistent_with_enn() {
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(16, 4, 5);
        let scale = array![2.0, 1.0, 4.0, 2.0];
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            x.clone(),
            y,
            None,
            true,
            scale.clone(),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        let q = x.row(0);
        let (d, idx) = b
            .search(&q.view().insert_axis(ndarray::Axis(0)), 3, false)
            .unwrap();
        let neighbor = b.mmap_row_slice(idx[[0, 0]] as usize).unwrap();
        let expected = row_sq_l2(q.view(), neighbor.into(), true, scale.view());
        assert!((d[[0, 0]] - expected).abs() < 1e-9);
    }

    #[test]
    fn test_append_single_row_increments_len() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        b.append_row(&array![0.0, 0.0], &array![0.0], None).unwrap();
        assert_eq!(b.len(), 1);
    }

    #[test]
    fn test_append_batch_rows_increments_len() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        b.append_rows(
            &array![[0.0, 0.0], [1.0, 0.0]].view(),
            &array![[0.0], [1.0]].view(),
            None,
        )
        .unwrap();
        assert_eq!(b.len(), 2);
    }

    #[test]
    fn test_search_pending_scaled_l2_non_uniform_scale() {
        let dir = TempDir::new().unwrap();
        let scale = array![2.0, 2.0];
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            array![[0.0, 0.0], [10.0, 10.0]],
            array![[0.0], [1.0]],
            None,
            true,
            scale.clone(),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();

        b.append_rows(
            &array![[2.0, 4.0], [4.0, 8.0]].view(),
            &array![[2.0], [3.0]].view(),
            None,
        )
        .unwrap();
        let query = array![[0.0, 4.0]];
        let (_, idx) = b.search(&query.view(), 1, false).unwrap();
        assert_eq!(idx[[0, 0]], 2);
    }

    #[test]
    fn test_search_includes_pending_without_sync() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            array![[0.0, 0.0], [1.0, 0.0]],
            array![[0.0], [1.0]],
            None,
            false,
            Array1::ones(2),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        b.append_rows(&array![[100.0, 100.0]].view(), &array![[2.0]].view(), None)
            .unwrap();
        let (_, idx) = b.search(&array![[100.0, 100.0]].view(), 1, false).unwrap();
        assert_eq!(idx[[0, 0]], 2);
        assert_eq!(b.indexed_rows(), 3);
    }

    #[test]
    fn test_search_no_index_build_on_query() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            array![[0.0, 0.0], [1.0, 0.0]],
            array![[0.0], [1.0]],
            None,
            false,
            Array1::ones(2),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        b.append_rows(&array![[2.0, 2.0]].view(), &array![[2.0]].view(), None)
            .unwrap();
        let pages_path = dir.path().join("index/pages.bin");
        let size_before = fs::metadata(&pages_path).map(|m| m.len()).unwrap_or(0);
        let indexed_before = b.indexed_rows();
        b.search(&array![[0.5, 0.5]].view(), 1, false).unwrap();
        assert_eq!(b.indexed_rows(), indexed_before);
        let size_after = fs::metadata(&pages_path).map(|m| m.len()).unwrap_or(0);
        assert_eq!(size_before, size_after);
    }

    #[test]
    fn test_search_mixed_matches_brute_force() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            array![[0.0], [1.0], [2.0]],
            None,
            false,
            Array1::ones(2),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        b.append_rows(
            &array![[2.0, 2.0], [3.0, 0.0]].view(),
            &array![[3.0], [4.0]].view(),
            None,
        )
        .unwrap();
        let query = [0.9, 0.9];
        let (_, idx) = b.search(&array![query].view(), 2, false).unwrap();
        let mut scored: Vec<(i64, f64)> = (0..b.len())
            .map(|i| {
                let row = b.mmap_row_slice(i).unwrap();
                let mut acc = 0.0;
                for (&q, &r) in query.iter().zip(row.iter()) {
                    let d = q - r;
                    acc += d * d;
                }
                (i as i64, acc)
            })
            .collect();
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        scored.truncate(2);
        let expected: Vec<i64> = scored.into_iter().map(|(id, _)| id).collect();
        assert_eq!(idx.row(0).to_vec(), expected);
    }

    #[test]
    fn test_flush_at_threshold_updates_indexed_rows() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 4, 1)
            .unwrap()
            .with_pending_flush_threshold(3)
            .with_defer_append_indexing(false);
        for i in 0..3 {
            b.append_row(&array![i as f64, 0.0, 0.0, 0.0], &array![i as f64], None)
                .unwrap();
        }
        assert_eq!(b.indexed_rows(), 3);
        assert_eq!(b.indexed_rows(), b.len());
    }

    #[test]
    fn test_pending_flush_threshold_default_is_250() {
        let dir = TempDir::new().unwrap();
        let b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        assert_eq!(b.pending_flush_threshold(), DEFAULT_PENDING_FLUSH_THRESHOLD);
        assert_eq!(DEFAULT_PENDING_FLUSH_THRESHOLD, 250);
        assert_eq!(
            crate::BpannTuning::default().pending_flush_threshold,
            DEFAULT_PENDING_FLUSH_THRESHOLD
        );
    }

    #[test]
    fn test_pending_hard_flush_threshold_default_is_3000() {
        let dir = TempDir::new().unwrap();
        let b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
        assert_eq!(
            b.pending_hard_flush_threshold(),
            DEFAULT_PENDING_HARD_FLUSH_THRESHOLD
        );
        assert_eq!(DEFAULT_PENDING_HARD_FLUSH_THRESHOLD, 3000);
    }

    #[test]
    fn test_with_pending_flush_threshold_raises_hard() {
        let dir = TempDir::new().unwrap();
        let b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1)
            .unwrap()
            .with_pending_flush_threshold(2000);
        assert_eq!(b.pending_flush_threshold(), 2000);
        assert!(b.pending_hard_flush_threshold() >= 2000);
    }

    #[test]
    fn test_append_indexes_rows_below_hard_cap() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1)
            .unwrap()
            .with_pending_flush_threshold(2)
            .with_pending_hard_flush_threshold(5)
            .with_defer_append_indexing(true);
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [2.0], [3.0]];
        b.append_rows(&x.view(), &y.view(), None).unwrap();
        assert_eq!(b.pending_rows(), 0);
        assert_eq!(b.indexed_rows(), 4);
    }

    #[test]
    fn test_deferred_append_at_hard_soft_syncs_to_zero() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1)
            .unwrap()
            .with_pending_flush_threshold(2)
            .with_pending_hard_flush_threshold(5)
            .with_defer_append_indexing(true);
        let x = Array2::from_shape_fn((5, 2), |(i, j)| (i + j) as f64);
        let y = Array2::from_shape_fn((5, 1), |(i, _)| i as f64);
        b.append_rows(&x.view(), &y.view(), None).unwrap();
        assert_eq!(b.pending_rows(), 0);
        assert_eq!(b.indexed_rows(), 5);

        assert!(!dir.path().join("index/pages.bin").exists());
    }

    #[test]
    fn ensure_index_sync_in_place_drains_pending_and_is_idempotent() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1)
            .unwrap()
            .with_pending_flush_threshold(100)
            .with_pending_hard_flush_threshold(100)
            .with_defer_append_indexing(true);
        let x = Array2::from_shape_fn((6, 2), |(i, j)| (i + j) as f64);
        let y = Array2::from_shape_fn((6, 1), |(i, _)| i as f64);
        b.append_rows(&x.view(), &y.view(), None).unwrap();
        assert_eq!(b.pending_rows(), 0);
        b.mark_index_stale();
        assert_eq!(b.pending_rows(), 6);
        assert_eq!(b.indexed_rows(), 0);
        b.ensure_index_sync().unwrap();
        assert_eq!(b.pending_rows(), 0);
        assert_eq!(b.indexed_rows(), 6);
        let indexed = b.indexed_rows();
        b.ensure_index_sync().unwrap();
        assert_eq!(b.indexed_rows(), indexed);
        assert_eq!(b.pending_rows(), 0);
    }

    #[test]
    fn test_deferred_append_cross_hard_in_two_batches() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1)
            .unwrap()
            .with_pending_flush_threshold(2)
            .with_pending_hard_flush_threshold(5)
            .with_defer_append_indexing(true);
        let x4 = Array2::from_shape_fn((4, 2), |(i, j)| (i + j) as f64);
        let y4 = Array2::from_shape_fn((4, 1), |(i, _)| i as f64);
        b.append_rows(&x4.view(), &y4.view(), None).unwrap();
        assert_eq!(b.pending_rows(), 0);
        assert_eq!(b.indexed_rows(), 4);
        let x1 = array![[4.0, 0.0]];
        let y1 = array![[4.0]];
        b.append_rows(&x1.view(), &y1.view(), None).unwrap();
        assert_eq!(b.pending_rows(), 0);
        assert_eq!(b.indexed_rows(), 5);
    }

    #[test]
    fn metamorphic_hard_cap_clears_all_pending_not_trim() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 3, 1)
            .unwrap()
            .with_pending_flush_threshold(3)
            .with_pending_hard_flush_threshold(7)
            .with_defer_append_indexing(true);
        let n = 20usize;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| (i * 3 + j) as f64);
        let y = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        b.append_rows(&x.view(), &y.view(), None).unwrap();
        assert_eq!(b.pending_rows(), 0);
        assert_eq!(b.indexed_rows(), n);
    }

    #[test]
    fn fuzz_hard_cap_boundary_all_seeds() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;
        let seed = 0x4841_5244_u64;
        println!("fuzz_hard_cap_boundary_all_seeds seed={seed}");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for trial in 0..16 {
            let soft = rng.gen_range(1usize..=4);
            let hard = rng.gen_range(soft..=soft + 6);
            let batch = rng.gen_range(1usize..=hard + 3);
            let dir = TempDir::new().unwrap();
            let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1)
                .unwrap()
                .with_pending_flush_threshold(soft)
                .with_pending_hard_flush_threshold(hard)
                .with_defer_append_indexing(true);
            let x = Array2::from_shape_fn((batch, 2), |(i, j)| ((trial + i) + j) as f64);
            let y = Array2::from_shape_fn((batch, 1), |(i, _)| i as f64);
            b.append_rows(&x.view(), &y.view(), None).unwrap();
            assert_eq!(
                b.pending_rows(),
                0,
                "trial={trial} soft={soft} hard={hard} batch={batch}"
            );
            assert_eq!(b.indexed_rows(), batch, "trial={trial}");
        }
    }

    #[test]
    fn test_index_memory_bytes_bounded_after_large_append() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 8, 1).unwrap();
        let mem0 = b.index_memory_bytes();
        for i in 0..100 {
            b.append_row(&Array1::from_elem(8, i as f64), &array![i as f64], None)
                .unwrap();
        }
        let mem1 = b.index_memory_bytes();
        assert_eq!(mem0, mem1);
        assert!(mem1 < 100 * 8 * 8);
    }

    #[test]
    fn test_reopen_observation_row_count_preserved() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().to_path_buf();
        {
            let mut b = BpannBackend::new_empty(path.clone(), 2, 1).unwrap();
            b.append_rows(
                &array![[0.0, 0.0], [1.0, 0.0]].view(),
                &array![[0.0], [1.0]].view(),
                None,
            )
            .unwrap();
            assert_eq!(b.len(), 2);
        }
        let b2 = BpannBackend::reopen(path).unwrap();
        assert_eq!(b2.len(), 2);
    }

    #[test]
    fn test_reopen_search_matches_pre_close() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().to_path_buf();
        let (pre_d, pre_i) = {
            let mut b = BpannBackend::new_empty(path.clone(), 4, 1).unwrap();
            let (x, y) = synthetic_train(32, 4, 9);
            b.append_rows(&x.view(), &y.view(), None).unwrap();
            b.ensure_index_sync().unwrap();
            b.search(&x.slice(ndarray::s![0..2, ..]), 5, false).unwrap()
        };
        let b2 = BpannBackend::reopen(path).unwrap();
        let (x, _) = synthetic_train(32, 4, 9);
        let (post_d, post_i) = b2
            .search(&x.slice(ndarray::s![0..2, ..]), 5, false)
            .unwrap();
        assert_eq!(pre_i, post_i);
        for i in 0..2 {
            for j in 0..5 {
                assert!((pre_d[[i, j]] - post_d[[i, j]]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_reopen_index_pages_unchanged() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().to_path_buf();
        let checksum_before = {
            let mut b = BpannBackend::new_empty(path.clone(), 4, 1).unwrap();
            let (x, y) = synthetic_train(24, 4, 2);
            b.append_rows(&x.view(), &y.view(), None).unwrap();
            b.ensure_index_sync().unwrap();
            b.persist_index_to_disk().unwrap();
            fs::read(path.join("index/pages.bin")).unwrap()
        };
        let b2 = BpannBackend::reopen(path.clone()).unwrap();
        assert_eq!(b2.indexed_rows(), 24);
        let checksum_after = fs::read(path.join("index/pages.bin")).unwrap();
        assert_eq!(checksum_before, checksum_after);
    }

    #[test]
    fn test_reopen_after_soft_syncs_past_hard_persist_indexes_every_row() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().to_path_buf();
        let (x, y) = synthetic_train(124, 4, 5);
        let (pre_d, pre_i) = {
            let mut b = BpannBackend::new_empty(path.clone(), 4, 1).unwrap();
            b.append_rows(
                &x.slice(ndarray::s![..24, ..]),
                &y.slice(ndarray::s![..24, ..]),
                None,
            )
            .unwrap();
            b.persist_index_to_disk().unwrap();
            for lo in (24..124).step_by(20) {
                let rows = ndarray::s![lo..lo + 20, ..];
                b.append_rows(&x.slice(rows), &y.slice(rows), None).unwrap();
                b.ensure_index_sync().unwrap();
            }
            b.search(&x.slice(ndarray::s![0..3, ..]), 5, false).unwrap()
        };
        let b2 = BpannBackend::reopen(path).unwrap();
        assert_eq!((b2.len(), b2.indexed_rows()), (124, 124));
        let (post_d, post_i) = b2
            .search(&x.slice(ndarray::s![0..3, ..]), 5, false)
            .unwrap();
        assert_eq!(pre_i, post_i);
        assert!(pre_d
            .iter()
            .zip(post_d.iter())
            .all(|(a, b)| (a - b).abs() < 1e-6));
    }

    #[test]
    fn test_scale_checkpoints_ci() {
        let n = 128usize;
        let d = 32usize;
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(n, d, 42);
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            x.clone(),
            y,
            None,
            false,
            Array1::ones(d),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        let (d_out, i_out) = b
            .search(&x.slice(ndarray::s![0..1, ..]), 10.min(n), false)
            .unwrap();
        assert!(d_out[[0, 0]].is_finite());
        assert!(i_out[[0, 0]] >= 0);
        let q = x.row(0).to_owned();
        let (_, i_out) = b
            .search(&q.view().insert_axis(ndarray::Axis(0)), 10.min(n), false)
            .unwrap();
        let expected = brute_force_oracle(&b, q.as_slice().unwrap(), 10.min(n));
        let got: Vec<i64> = i_out.row(0).iter().copied().collect();
        assert_eq!(got, expected);
    }

    /// Manual scale-recall check (not a unit test; run by temporarily adding `#[test]`).
    #[allow(dead_code)]
    fn test_scale_recall_ignored() {
        let n = 1000usize;
        let d = 32usize;
        let dir = TempDir::new().unwrap();
        let (x, y) = synthetic_train(n, d, 42);
        let mut b = BpannBackend::new(
            dir.path().to_path_buf(),
            x.clone(),
            y,
            None,
            false,
            Array1::ones(d),
        )
        .unwrap();
        b.ensure_index_sync().unwrap();
        let mut hits = 0usize;
        for i in 0..3 {
            let q = x.row(i).to_owned();
            let (_, idx) = b
                .search(&q.view().insert_axis(ndarray::Axis(0)), 10, false)
                .unwrap();
            let expected = brute_force_oracle(&b, q.as_slice().unwrap(), 10);
            hits += idx.row(0).iter().filter(|id| expected.contains(id)).count();
        }
        let recall = hits as f64 / 30.0;
        assert!(recall >= 0.90, "N={n} recall={recall}");
    }

    /// Manual 10M append stress check (not a unit test; run by temporarily adding `#[test]`).
    #[allow(dead_code)]
    fn test_scale_10m_ignored() {
        let n = 10_000_000usize;
        let d = 8usize;
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), d, 1).unwrap();
        let batch = 1000;
        for start in (0..n).step_by(batch) {
            let end = (start + batch).min(n);
            let rows = end - start;
            let x = Array2::from_shape_fn((rows, d), |(i, j)| (start + i + j) as f64);
            let y = Array2::from_shape_fn((rows, 1), |(i, _)| (start + i) as f64);
            b.append_rows(&x.view(), &y.view(), None).unwrap();
            if start % 100_000 == 0 {
                b.ensure_index_sync().unwrap();
                let _ = b.search(&x.slice(ndarray::s![0..1, ..]), 10, false);
            }
        }
    }
}
