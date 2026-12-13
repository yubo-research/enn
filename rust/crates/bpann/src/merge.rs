use std::collections::HashMap;

use crate::error::BpannError;
use crate::mmap_store::MmapColumnStore;

pub(crate) const SELF_DIST_EPS: f64 = 1e-15;

pub(crate) fn pool_k_for(k_eff: usize, total: usize, exclude_nearest: bool) -> usize {
    if exclude_nearest {
        (k_eff + 1).min(total)
    } else {
        k_eff
    }
}

pub(crate) fn resolve_self_id<'a, T: Copy + Into<f64> + 'a>(
    exclude_nearest: bool,
    candidates: impl IntoIterator<Item = &'a (u32, T)>,
    exact_lookup: impl FnOnce() -> Option<u32>,
) -> Option<u32> {
    if !exclude_nearest {
        return None;
    }
    candidates
        .into_iter()
        .map(|&(id, d)| (d.into(), id))
        .filter(|&(d, _)| d <= SELF_DIST_EPS)
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, id)| id)
        .or_else(exact_lookup)
}

pub fn bpann_apply_exclude_nearest(
    ranked: &mut Vec<(u32, f64)>,
    exclude_nearest: bool,
    self_id: Option<u32>,
) {
    if !exclude_nearest || ranked.is_empty() {
        return;
    }
    if let Some(sid) = self_id {
        if let Some(pos) = ranked.iter().position(|(id, _)| *id == sid) {
            ranked.remove(pos);
        }
        return;
    }
    if let Some(pos) = ranked.iter().position(|(_, d)| *d <= SELF_DIST_EPS) {
        ranked.remove(pos);
    }
}

pub fn find_query_train_id(train_x: &MmapColumnStore, query: &[f64]) -> Option<u32> {
    let n = train_x.nrows;
    for i in 0..n {
        let Ok(row) = train_x.mmap_row_slice(i) else {
            continue;
        };
        if row.len() == query.len() && row.iter().zip(query.iter()).all(|(a, b)| a == b) {
            return Some(i as u32);
        }
    }
    None
}

pub fn find_query_train_id_flat<T: PartialEq>(
    flat: &[T],
    total: usize,
    num_dim: usize,
    query: &[T],
) -> Option<u32> {
    if query.len() != num_dim {
        return None;
    }
    for i in 0..total {
        let off = i * num_dim;
        if flat[off..off + num_dim] == *query {
            return Some(i as u32);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub fn bpann_merge_topk_candidates(
    train_x: &MmapColumnStore,
    query: &[f64],
    leg_a: &[(u32, f32)],
    leg_b: &[(u32, f32)],
    k_out: usize,
    pool_k: usize,
    exclude_nearest: bool,
    scale_x: bool,
    x_scale: &[f64],
) -> Result<Vec<(u32, f64)>, BpannError> {
    let mut seen: HashMap<u32, f64> = HashMap::new();
    for &(id, _) in leg_a.iter().chain(leg_b.iter()) {
        use std::collections::hash_map::Entry;
        if let Entry::Vacant(e) = seen.entry(id) {
            let row = train_x.mmap_row_slice(id as usize)?;
            let dist = crate::distance::row_sq_l2(
                ndarray::ArrayView1::from(query),
                ndarray::ArrayView1::from(row),
                scale_x,
                ndarray::ArrayView1::from(x_scale),
            );
            e.insert(dist);
        }
    }
    let mut ranked: Vec<(u32, f64)> = seen.into_iter().collect();
    ranked.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let self_id = resolve_self_id(exclude_nearest, &ranked, || {
        find_query_train_id(train_x, query)
    });
    bpann_apply_exclude_nearest(&mut ranked, exclude_nearest, self_id);
    ranked.truncate(pool_k.min(ranked.len()));
    ranked.truncate(k_out);
    Ok(ranked)
}

pub fn merge_topk_precomputed_dist(
    leg_a: &[(u32, f32)],
    leg_b: &[(u32, f32)],
    k_out: usize,
    pool_k: usize,
    exclude_nearest: bool,
) -> Vec<(u32, f64)> {
    merge_topk_precomputed_dist_with_self(leg_a, leg_b, k_out, pool_k, exclude_nearest, None)
}

pub fn merge_topk_precomputed_dist_with_self<T: Copy + Into<f64>>(
    leg_a: &[(u32, T)],
    leg_b: &[(u32, T)],
    k_out: usize,
    pool_k: usize,
    exclude_nearest: bool,
    self_id: Option<u32>,
) -> Vec<(u32, f64)> {
    let mut seen: HashMap<u32, f64> = HashMap::new();
    for &(id, dist) in leg_a.iter().chain(leg_b.iter()) {
        use std::collections::hash_map::Entry;
        if let Entry::Vacant(e) = seen.entry(id) {
            e.insert(dist.into());
        }
    }
    let mut ranked: Vec<(u32, f64)> = seen.into_iter().collect();
    ranked.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    bpann_apply_exclude_nearest(&mut ranked, exclude_nearest, self_id);
    ranked.truncate(pool_k.min(ranked.len()));
    ranked.truncate(k_out);
    ranked
}

#[cfg(test)]
mod kiss_coverage_tests {
    use crate::mmap_store::MmapColumnStore;
    use ndarray::array;
    use tempfile::TempDir;

    #[test]
    fn merge_units_are_linked() {
        let dir = TempDir::new().unwrap();
        let mut store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), 2, None).unwrap();
        store
            .mmap_append(&array![[0.0, 0.0], [1.0, 0.0]].view())
            .unwrap();
        let merged = crate::merge::bpann_merge_topk_candidates(
            &store,
            &[0.0, 0.0],
            &[(0, 0.0)],
            &[(1, 1.0)],
            1,
            2,
            false,
            false,
            &[1.0, 1.0],
        )
        .unwrap();
        assert!(!merged.is_empty());
        let _ = crate::merge::merge_topk_precomputed_dist(&[(0, 0.0)], &[(1, 1.0)], 1, 2, false);
    }

    #[test]
    fn exclude_removes_self_id_not_only_nearest() {
        let mut ranked = vec![(3u32, 0.5), (0u32, 0.0), (4u32, 1.0)];
        crate::merge::bpann_apply_exclude_nearest(&mut ranked, true, Some(0));
        assert!(!ranked.iter().any(|(id, _)| *id == 0));
        assert_eq!(ranked[0].0, 3);
    }

    #[test]
    fn exclude_skips_strip_when_known_self_absent() {
        let mut ranked = vec![(3u32, 0.5), (4u32, 1.0)];
        crate::merge::bpann_apply_exclude_nearest(&mut ranked, true, Some(0));
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].0, 3);
    }

    #[test]
    fn exclude_noop_when_disabled_or_empty() {
        let mut ranked = vec![(1u32, 0.0)];
        crate::merge::bpann_apply_exclude_nearest(&mut ranked, false, Some(1));
        assert_eq!(ranked.len(), 1);
        let mut empty: Vec<(u32, f64)> = vec![];
        crate::merge::bpann_apply_exclude_nearest(&mut empty, true, Some(0));
        assert!(empty.is_empty());
    }

    #[test]
    fn exclude_unknown_self_drops_zero_dist_keeps_novel_nn() {
        let mut ranked = vec![(3u32, 0.5), (7u32, 0.0), (4u32, 1.0)];
        crate::merge::bpann_apply_exclude_nearest(&mut ranked, true, None);
        assert!(!ranked.iter().any(|(id, _)| *id == 7));

        let mut ranked2 = vec![(3u32, 0.5), (4u32, 1.0)];
        crate::merge::bpann_apply_exclude_nearest(&mut ranked2, true, None);
        assert_eq!(ranked2[0].0, 3);
        assert_eq!(ranked2.len(), 2);
    }

    #[test]
    fn find_query_train_id_matches_exact_row() {
        let dir = TempDir::new().unwrap();
        let mut store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), 2, None).unwrap();
        store
            .mmap_append(&array![[0.0, 0.0], [1.0, 0.0]].view())
            .unwrap();
        assert_eq!(
            crate::merge::find_query_train_id(&store, &[1.0, 0.0]),
            Some(1)
        );
        assert_eq!(crate::merge::find_query_train_id(&store, &[9.0, 9.0]), None);
        assert_eq!(
            crate::merge::find_query_train_id_flat(&[0.0, 0.0, 1.0, 0.0], 2, 2, &[1.0, 0.0]),
            Some(1)
        );
        assert_eq!(
            crate::merge::find_query_train_id_flat(&[0.0, 0.0], 1, 2, &[0.0]),
            None
        );
    }

    #[test]
    fn merge_with_self_excludes_zero_dist() {
        let out = crate::merge::merge_topk_precomputed_dist_with_self(
            &[(0, 0.0), (1, 1.0)],
            &[],
            1,
            2,
            true,
            Some(0),
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, 1);
    }

    #[test]
    fn self_id_is_the_smallest_zero_distance_id_in_any_order() {
        use crate::merge::resolve_self_id;
        let hits = [(7u32, 0.0f32), (2, 0.5), (3, 0.0)];
        let mut reversed = hits;
        reversed.reverse();
        for legs in [&hits, &reversed] {
            assert_eq!(resolve_self_id(true, legs, || Some(99)), Some(3));
        }
        assert_eq!(resolve_self_id(true, &[(2u32, 0.5f64)], || Some(9)), Some(9));
        assert_eq!(resolve_self_id(false, &hits, || Some(9)), None);
    }

    #[test]
    fn pool_k_fetches_one_extra_only_when_excluding() {
        use crate::merge::pool_k_for;
        assert_eq!(pool_k_for(4, 10, true), 5);
        assert_eq!(pool_k_for(4, 4, true), 4);
        assert_eq!(pool_k_for(4, 10, false), 4);
    }
}
