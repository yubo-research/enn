use std::ops::Range;

use rayon::prelude::*;

use crate::distance::sq_diff_fold;
use crate::merge::{
    find_query_train_id_flat, merge_topk_precomputed_dist_with_self, SELF_DIST_EPS,
};
use crate::small_n_search::{scaled_row, topk_flat_sq_l2, FlatTopK};

const MIN_PREFIX_SHARE: f64 = 0.5;

const MIN_QUERIES_PER_PIECE: usize = 32;
const PIECES_PER_THREAD: usize = 4;

fn common_prefix(a: &[f64], b: &[f64]) -> usize {
    a.iter()
        .zip(b)
        .take_while(|(x, y)| x.to_bits() == y.to_bits())
        .count()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixPlan {
    prefix_len: usize,
    num_dim: usize,
    pieces: Vec<Range<usize>>,
}

impl PrefixPlan {
    pub fn new(queries: &[Vec<f64>], num_dim: usize) -> Self {
        let mut shared: Vec<usize> = queries
            .windows(2)
            .map(|w| common_prefix(&w[0], &w[1]).min(num_dim.saturating_sub(1)))
            .collect();
        shared.sort_unstable_by(|a, b| b.cmp(a));
        let median = shared
            .get(shared.len().div_ceil(2).saturating_sub(1))
            .copied();
        let p = median.unwrap_or(0);
        let prefix_len = if p > 0 && p as f64 >= MIN_PREFIX_SHARE * num_dim as f64 {
            p
        } else {
            0
        };
        let pieces = if prefix_len == 0 {
            Vec::new()
        } else {
            split_runs(queries, prefix_len)
        };
        Self {
            prefix_len,
            num_dim,
            pieces,
        }
    }

    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    pub fn reuses_prefix(&self) -> bool {
        self.prefix_len > 0
    }

    pub fn feature_terms(&self, n: usize) -> usize {
        let p = self.prefix_len;
        self.pieces
            .iter()
            .map(|r| n * p + r.len() * n * (self.num_dim - p))
            .sum()
    }
}

fn split_runs(queries: &[Vec<f64>], p: usize) -> Vec<Range<usize>> {
    let threads = rayon::current_num_threads().max(1);
    let max_len = queries
        .len()
        .div_ceil(PIECES_PER_THREAD * threads)
        .max(MIN_QUERIES_PER_PIECE);
    let mut pieces = Vec::new();
    let mut start = 0;
    for i in 1..=queries.len() {
        let breaks = i == queries.len()
            || i - start >= max_len
            || common_prefix(&queries[i][..p], &queries[start][..p]) < p;
        if breaks {
            pieces.push(start..i);
            start = i;
        }
    }
    pieces
}

fn scan_piece(
    queries: &[Vec<f64>],
    flat: &[f64],
    n: usize,
    d: usize,
    k: usize,
    p: usize,
) -> Vec<Vec<(u32, f64)>> {
    let head = &queries[0][..p];
    let partial: Vec<f64> = (0..n)
        .map(|i| sq_diff_fold(0.0, head.iter().zip(&flat[i * d..i * d + p])))
        .collect();
    let w = d - p;
    let tails: Vec<f64> = (0..n)
        .flat_map(|i| flat[i * d + p..(i + 1) * d].iter().copied())
        .collect();
    queries
        .iter()
        .map(|q| {
            let mut top = FlatTopK::new(k);
            for (i, (&acc, row)) in partial.iter().zip(tails.chunks_exact(w)).enumerate() {
                top.offer(i as u32, sq_diff_fold(acc, q[p..].iter().zip(row)).max(0.0));
            }
            top.into_sorted()
        })
        .collect()
}

pub fn topk_flat_batch(
    queries: &[Vec<f64>],
    flat: &[f64],
    n: usize,
    d: usize,
    k: usize,
) -> Vec<Vec<(u32, f64)>> {
    let plan = PrefixPlan::new(queries, d);
    if !plan.reuses_prefix() || k == 0 || n == 0 {
        return queries
            .par_iter()
            .map(|q| topk_flat_sq_l2(q, flat, n, d, k))
            .collect();
    }
    assert_eq!(flat.len(), n * d);
    let k = k.min(n);
    plan.pieces
        .par_iter()
        .flat_map_iter(|r| scan_piece(&queries[r.clone()], flat, n, d, k, plan.prefix_len))
        .collect()
}

pub struct ScoreQueriesFlat<'a> {
    pub flat: &'a [f64],
    pub total: usize,
    pub num_dim: usize,
    pub scale_x: bool,
    pub x_scale: &'a [f64],
    pub k_eff: usize,
    pub pool_k: usize,
    pub exclude_nearest: bool,
}

pub fn score_queries_flat(
    query_rows: &[Vec<f64>],
    args: &ScoreQueriesFlat<'_>,
) -> Vec<(Vec<f64>, Vec<i64>)> {
    let ScoreQueriesFlat {
        flat,
        total,
        num_dim,
        scale_x,
        x_scale,
        k_eff,
        pool_k,
        exclude_nearest,
    } = *args;
    let scaled: Vec<Vec<f64>> = query_rows
        .iter()
        .map(|row| {
            let mut out = Vec::with_capacity(num_dim);
            scaled_row(row, scale_x, x_scale, &mut out);
            out
        })
        .collect();
    let legs = topk_flat_batch(&scaled, flat, total, num_dim, pool_k);
    scaled
        .par_iter()
        .zip(legs.par_iter())
        .map(|(query_f64, leg)| {
            let self_id = if exclude_nearest {
                leg.iter()
                    .find(|(_, d)| *d <= SELF_DIST_EPS)
                    .map(|(id, _)| *id)
                    .or_else(|| find_query_train_id_flat(flat, total, num_dim, query_f64))
            } else {
                None
            };
            let merged = merge_topk_precomputed_dist_with_self(
                leg,
                &[],
                k_eff,
                pool_k,
                exclude_nearest,
                self_id,
            );
            let mut dist_row = vec![f64::INFINITY; k_eff];
            let mut idx_row = vec![-1i64; k_eff];
            for (j, (id, dist)) in merged.into_iter().enumerate() {
                dist_row[j] = dist;
                idx_row[j] = id as i64;
            }
            (dist_row, idx_row)
        })
        .collect()
}

#[cfg(test)]
#[path = "prefix_scan_tests.rs"]
mod tests;
