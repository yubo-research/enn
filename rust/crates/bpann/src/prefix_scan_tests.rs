use super::{score_queries_flat, topk_flat_batch, PrefixPlan, ScoreQueriesFlat};
use crate::small_n_search::topk_flat_sq_l2;

fn xorshift(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn train(n: usize, d: usize) -> Vec<f64> {
    let mut u = xorshift(3);
    let mut flat: Vec<f64> = (0..n * d).map(|_| u()).collect();
    if n >= 4 {
        let dup = flat[..d].to_vec();
        flat[d..2 * d].copy_from_slice(&dup);
        flat[3 * d..4 * d].copy_from_slice(&dup);
    }
    flat
}

/// `runs` blocks of `per_run` adjacent queries; each block shares its first `p` features.
fn batch(runs: usize, per_run: usize, d: usize, p: usize) -> Vec<Vec<f64>> {
    let mut u = xorshift(5);
    let mut out = Vec::new();
    for _ in 0..runs {
        let prefix: Vec<f64> = (0..p).map(|_| u()).collect();
        for _ in 0..per_run {
            out.push(
                (0..d)
                    .map(|j| if j < p { prefix[j] } else { u() })
                    .collect(),
            );
        }
    }
    out
}

fn assert_matches_per_query_scan(queries: &[Vec<f64>], flat: &[f64], n: usize, d: usize, k: usize) {
    let got = topk_flat_batch(queries, flat, n, d, k);
    assert_eq!(got.len(), queries.len());
    for (q, hits) in queries.iter().zip(&got) {
        let want = topk_flat_sq_l2(q, flat, n, d, k);
        let bits = |v: &[(u32, f64)]| v.iter().map(|&(i, x)| (i, x.to_bits())).collect::<Vec<_>>();
        assert_eq!(bits(hits), bits(&want), "query {q:?}");
    }
}

#[test]
fn shared_prefix_batch_is_bit_identical_to_the_per_query_scan() {
    let (n, d) = (300, 12);
    let flat = train(n, d);
    for k in [1, 7, n, n + 5] {
        assert_matches_per_query_scan(&batch(5, 40, d, 10), &flat, n, d, k);
    }
    assert_matches_per_query_scan(&batch(200, 1, d, 10), &flat, n, d, 7);
    assert_matches_per_query_scan(&batch(5, 40, d, 10), &[], 0, d, 7);
}

#[test]
fn near_tie_at_the_kth_neighbor_keeps_the_exact_order() {
    let d = 4;
    let mut flat = vec![0.0; 6 * d];
    for (i, v) in [
        0.3,
        0.1 + 0.2,
        0.30000000000000004,
        0.3,
        0.29999999999999993,
        0.31,
    ]
    .iter()
    .enumerate()
    {
        flat[i * d + 3] = *v;
        flat[i * d] = 0.1;
    }
    let queries: Vec<Vec<f64>> = (0..8)
        .map(|i| vec![0.1, 0.0, 0.0, 0.001 * i as f64])
        .collect();
    for k in 1..=6 {
        assert_matches_per_query_scan(&queries, &flat, 6, d, k);
    }
}

#[test]
fn plan_reuses_the_shared_prefix_and_cuts_feature_work() {
    let (n, d) = (1000, 20);
    let queries = batch(4, 250, d, 18);
    let plan = PrefixPlan::new(&queries, d);
    assert_eq!(plan.prefix_len(), 18);
    let naive = (queries.len() * n * d) as f64;
    let cost = plan.feature_terms(n) as f64;
    assert!(cost < 0.15 * naive, "cost {cost} vs naive {naive}");
}

#[test]
fn plan_declines_batches_without_a_long_shared_prefix() {
    let d = 20;
    assert_eq!(PrefixPlan::new(&batch(100, 1, d, 18), d).prefix_len(), 0);
    assert_eq!(PrefixPlan::new(&batch(4, 25, d, 5), d).prefix_len(), 0);
    assert_eq!(PrefixPlan::new(&batch(1, 1, d, 18), d).prefix_len(), 0);
    assert_eq!(PrefixPlan::new(&[], d).prefix_len(), 0);
    let same = vec![vec![0.5; d]; 10];
    assert_eq!(PrefixPlan::new(&same, d).prefix_len(), d - 1);
}

#[test]
fn score_queries_flat_exclude_nearest_skips_self() {
    let flat = [0.0f64, 0.0, 1.0, 0.0, 4.0, 0.0];
    let out = score_queries_flat(
        &[vec![0.0, 0.0]],
        &ScoreQueriesFlat {
            flat: &flat,
            total: 3,
            num_dim: 2,
            scale_x: false,
            x_scale: &[1.0, 1.0],
            k_eff: 1,
            pool_k: 2,
            exclude_nearest: true,
        },
    );
    assert_eq!(out[0].1[0], 1);
}
