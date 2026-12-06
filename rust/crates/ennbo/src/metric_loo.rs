use crate::metric_loo_score::joint_loglik;

const MIN_VAR: f64 = 1e-24;

fn variance(col: &[f64]) -> f64 {
    let n = col.len() as f64;
    let mean = col.iter().sum::<f64>() / n;
    let var = col.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    if var > MIN_VAR {
        var
    } else {
        1.0
    }
}

pub const LOO_QUERIES: usize = 200;

pub fn loo_query_rows(n: usize) -> Vec<usize> {
    if n <= LOO_QUERIES {
        return (0..n).collect();
    }
    (0..LOO_QUERIES).map(|t| t * n / LOO_QUERIES).collect()
}

fn push_top_k(best: &mut Vec<(f64, usize)>, cand: (f64, usize), k: usize) {
    let before =
        |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).is_lt();
    if best.len() == k && !before(&cand, &best[k - 1]) {
        return;
    }
    let at = best.partition_point(|p| before(p, &cand));
    if best.len() == k {
        best.pop();
    }
    best.insert(at, cand);
}

const KD_LEAF_SIZE: usize = 16;
const KD_MIN_ROWS: usize = 128;
const KD_MAX_DIM: usize = 32;
const DIST_LANES: usize = 8;

fn weighted_sq_dist(u: &[f64], v: &[f64], a: &[f64]) -> f64 {
    let mut acc = [0.0f64; DIST_LANES];
    let (uc, vc, ac) = (u.chunks_exact(DIST_LANES), v.chunks_exact(DIST_LANES), a.chunks_exact(DIST_LANES));
    let (ut, vt, at) = (uc.remainder(), vc.remainder(), ac.remainder());
    for ((ub, vb), ab) in uc.zip(vc).zip(ac) {
        for l in 0..DIST_LANES {
            let dz = ub[l] - vb[l];
            acc[l] += ab[l] * dz * dz;
        }
    }
    let mut s: f64 = acc.iter().sum();
    for ((x, y), w) in ut.iter().zip(vt).zip(at) {
        let dz = x - y;
        s += w * dz * dz;
    }
    s
}

enum KdNode {
    Leaf { start: usize, end: usize },
    Split { dim: usize, val: f64, left: usize, right: usize },
}

struct ExactKdTree {
    order: Vec<usize>,
    nodes: Vec<KdNode>,
}

impl ExactKdTree {
    fn build(z: &[f64], a: &[f64], n: usize, d: usize) -> Self {
        let mut order: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity((2 * n / KD_LEAF_SIZE).max(4));
        Self::build_rec(z, a, d, &mut order, 0, n, &mut nodes);
        Self { order, nodes }
    }

    fn pick_dim(z: &[f64], a: &[f64], d: usize, slice: &[usize]) -> usize {
        let mut best_dim = 0;
        let mut best_span = -1.0;
        for (j, &aj) in a.iter().enumerate().take(d) {
            if aj <= 0.0 {
                continue;
            }
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &r in slice {
                let v = z[r * d + j];
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            let span = aj * (hi - lo) * (hi - lo);
            if span > best_span {
                best_span = span;
                best_dim = j;
            }
        }
        best_dim
    }

    fn build_rec(
        z: &[f64],
        a: &[f64],
        d: usize,
        order: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<KdNode>,
    ) -> usize {
        let idx = nodes.len();
        if end - start <= KD_LEAF_SIZE {
            nodes.push(KdNode::Leaf { start, end });
            return idx;
        }
        let dim = Self::pick_dim(z, a, d, &order[start..end]);
        let mid = (start + end) / 2;
        order[start..end].select_nth_unstable_by(mid - start, |&u, &v| {
            z[u * d + dim].total_cmp(&z[v * d + dim]).then(u.cmp(&v))
        });
        let val = z[order[mid] * d + dim];
        nodes.push(KdNode::Leaf { start, end });
        let left = Self::build_rec(z, a, d, order, start, mid, nodes);
        let right = Self::build_rec(z, a, d, order, mid, end, nodes);
        nodes[idx] = KdNode::Split { dim, val, left, right };
        idx
    }

    fn query(
        &self,
        z: &[f64],
        a: &[f64],
        d: usize,
        q_row: usize,
        k: usize,
        best: &mut Vec<(f64, usize)>,
    ) {
        let zi = &z[q_row * d..(q_row + 1) * d];
        let mut stack = Vec::with_capacity(64);
        stack.push((0usize, 0.0f64));
        while let Some((node_idx, lb)) = stack.pop() {
            if best.len() == k && lb > best[k - 1].0 {
                continue;
            }
            match self.nodes[node_idx] {
                KdNode::Leaf { start, end } => {
                    for &r in &self.order[start..end] {
                        if r == q_row {
                            continue;
                        }
                        let s = weighted_sq_dist(zi, &z[r * d..(r + 1) * d], a);
                        if best.len() < k || s <= best[k - 1].0 {
                            push_top_k(best, (s, r), k);
                        }
                    }
                }
                KdNode::Split { dim, val, left, right } => {
                    let dz = zi[dim] - val;
                    let (near, far) = if dz <= 0.0 { (left, right) } else { (right, left) };
                    let far_lb = a[dim] * dz * dz;
                    if best.len() < k || far_lb <= best[k - 1].0 {
                        stack.push((far, far_lb));
                    }
                    stack.push((near, 0.0));
                }
            }
        }
    }
}

fn loo_neighbors(
    z: &[f64],
    a_scaled: &[f64],
    n: usize,
    d: usize,
    k: usize,
    queries: &[usize],
) -> (Vec<usize>, Vec<f64>) {
    let q = queries.len();
    let mut nbr = vec![0usize; q * k];
    let mut d2n = vec![0.0; q * k];
    if k == 0 {
        return (nbr, d2n);
    }
    let use_kd = uses_kd(n, d, a_scaled);
    let kd = use_kd.then(|| ExactKdTree::build(z, a_scaled, n, d));
    let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
    for (t, &i) in queries.iter().enumerate() {
        best.clear();
        if let Some(tree) = kd.as_ref() {
            tree.query(z, a_scaled, d, i, k, &mut best);
        } else {
            let zi = &z[i * d..(i + 1) * d];
            for r in 0..n {
                if r == i {
                    continue;
                }
                let s = weighted_sq_dist(zi, &z[r * d..(r + 1) * d], a_scaled);
                if best.len() < k || s <= best[k - 1].0 {
                    push_top_k(&mut best, (s, r), k);
                }
            }
        }
        for (u, &(dist, r)) in best.iter().enumerate() {
            nbr[t * k + u] = r;
            d2n[t * k + u] = dist;
        }
    }
    (nbr, d2n)
}

const GRAM_BLOCK_ROWS: usize = 2048;

fn uses_kd(n: usize, d: usize, a_scaled: &[f64]) -> bool {
    n >= KD_MIN_ROWS && d > 0 && d <= KD_MAX_DIM && valid_weights(a_scaled)
}

fn valid_weights(a: &[f64]) -> bool {
    a.iter().all(|&v| v.is_finite() && v >= 0.0)
}

fn gram_neighbors(
    x: &[f64],
    mean: &[f64],
    a: &[f64],
    n: usize,
    d: usize,
    k: usize,
    queries: &[usize],
) -> (Vec<usize>, Vec<f64>) {
    use ndarray::{s, Array2};
    let w: Vec<f64> = a.iter().map(|v| v.sqrt()).collect();
    let zs = Array2::from_shape_fn((n, d), |(i, j)| (x[i * d + j] - mean[j]) * w[j]);
    let norms: Vec<f64> = zs.rows().into_iter().map(|r| r.dot(&r)).collect();
    let q = Array2::from_shape_fn((queries.len(), d), |(t, j)| zs[[queries[t], j]]);
    let mut bests: Vec<Vec<(f64, usize)>> = vec![Vec::with_capacity(k + 1); queries.len()];
    for start in (0..n).step_by(GRAM_BLOCK_ROWS) {
        let end = (start + GRAM_BLOCK_ROWS).min(n);
        let gram = q.dot(&zs.slice(s![start..end, ..]).t());
        for (t, &i) in queries.iter().enumerate() {
            let best = &mut bests[t];
            for (off, &g) in gram.row(t).iter().enumerate() {
                let r = start + off;
                if r == i {
                    continue;
                }
                let s = (norms[i] + norms[r] - 2.0 * g).max(0.0);
                if best.len() < k || s <= best[k - 1].0 {
                    push_top_k(best, (s, r), k);
                }
            }
        }
    }
    let mut nbr = vec![0usize; queries.len() * k];
    let mut d2n = vec![0.0; queries.len() * k];
    for (t, best) in bests.iter().enumerate() {
        for (u, &(dist, r)) in best.iter().enumerate() {
            nbr[t * k + u] = r;
            d2n[t * k + u] = dist;
        }
    }
    (nbr, d2n)
}

fn column_moments(x: &[f64], n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; d];
    for row in x.chunks_exact(d).take(n) {
        for (acc, v) in mean.iter_mut().zip(row) {
            *acc += v;
        }
    }
    for v in &mut mean {
        *v /= n as f64;
    }
    let mut var = vec![0.0; d];
    for row in x.chunks_exact(d).take(n) {
        for ((acc, v), mu) in var.iter_mut().zip(row).zip(&mean) {
            *acc += (v - mu) * (v - mu);
        }
    }
    for v in &mut var {
        *v /= n as f64;
        if *v <= MIN_VAR {
            *v = 1.0;
        }
    }
    (mean, var)
}

pub fn loo_loglik(x: &[f64], n: usize, d: usize, y: &[f64], m: usize, a: &[f64], k: usize) -> f64 {
    loo_loglik_rows(x, n, d, y, m, a, k).0
}

pub fn loo_loglik_rows(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    a: &[f64],
    k: usize,
) -> (f64, Vec<f64>) {
    let kk = k.min(n - 1);
    let (mean, spr) = column_moments(x, n, d);
    let a_scaled: Vec<f64> = (0..d).map(|j| a[j] * spr[j]).collect();
    let queries = loo_query_rows(n);
    let (nbr, d2n) = if d > KD_MAX_DIM && kk > 0 && valid_weights(a) {
        gram_neighbors(x, &mean, a, n, d, kk, &queries)
    } else {
        let mut z = vec![0.0; n * d];
        for i in 0..n {
            for j in 0..d {
                z[i * d + j] = (x[i * d + j] - mean[j]) / spr[j].sqrt();
            }
        }
        loo_neighbors(&z, &a_scaled, n, d, kk, &queries)
    };
    let mut columns = Vec::with_capacity(m);
    for col in 0..m {
        let raw: Vec<f64> = (0..n).map(|i| y[i * m + col]).collect();
        let yvar = variance(&raw);
        let ymean = raw.iter().sum::<f64>() / n as f64;
        let yz: Vec<f64> = raw.iter().map(|v| (v - ymean) / yvar.sqrt()).collect();
        columns.push(yz);
    }
    joint_loglik(&columns, &nbr, &d2n, &queries, kk)
}

#[cfg(test)]
mod tests {
    #[test]
    fn weighted_sq_dist_matches_the_plain_sum_for_any_length() {
        for d in [0usize, 1, 7, 8, 9, 100] {
            let u: Vec<f64> = (0..d).map(|j| (j as f64 * 0.37).sin()).collect();
            let v: Vec<f64> = (0..d).map(|j| (j as f64 * 0.11).cos()).collect();
            let a: Vec<f64> = (0..d).map(|j| 0.5 + (j % 5) as f64).collect();
            let plain: f64 = (0..d).map(|j| a[j] * (u[j] - v[j]) * (u[j] - v[j])).sum();
            let fast = super::weighted_sq_dist(&u, &v, &a);
            assert!((fast - plain).abs() <= 1e-12 * plain.max(1.0), "d={d}");
        }
    }

    #[test]
    fn shared_geometry_preserves_each_output_score() {
        let (n, d, m) = (30, 3, 3);
        let x: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.3).sin()).collect();
        let y: Vec<f64> = (0..n * m).map(|i| (i as f64 * 0.1).cos()).collect();
        let weights = [0.1, 1.0, 3.0];
        let joint = super::loo_loglik(&x, n, d, &y, m, &weights, 10);
        let separate: f64 = (0..m)
            .map(|j| {
                let column: Vec<f64> = (0..n).map(|i| y[i * m + j]).collect();
                super::loo_loglik(&x, n, d, &column, 1, &weights, 10)
            })
            .sum::<f64>()
            / m as f64;
        assert_eq!(joint, separate);
    }

    #[test]
    fn streaming_top_k_matches_full_sort() {
        let mut dist: Vec<(f64, usize)> = (0..50).map(|i| ((i * 17 % 50) as f64, i)).collect();
        dist.push((3.0, 51));
        dist.push((3.0, 2));
        let k = 10;
        let order = |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1));
        let mut full = dist.clone();
        full.sort_by(order);
        let mut best = Vec::new();
        for c in dist {
            super::push_top_k(&mut best, c, k);
        }
        assert_eq!(&full[..k], &best[..]);
    }

    #[test]
    fn query_rows_are_distinct_spread_and_bounded() {
        assert_eq!(super::loo_query_rows(7), (0..7).collect::<Vec<_>>());
        let n = 10 * super::LOO_QUERIES + 3;
        let q = super::loo_query_rows(n);
        assert_eq!(q.len(), super::LOO_QUERIES);
        assert!(q.windows(2).all(|w| w[0] < w[1]));
        assert!(*q.last().unwrap() < n && q[0] == 0);
    }

    #[test]
    fn neighbors_match_brute_force() {
        let (n, d, k) = (40, 3, 5);
        let z: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.731).sin()).collect();
        let a = [0.5, 2.0, 1.0];
        let queries = [0, 7, 39];
        let (nbr, d2n) = super::loo_neighbors(&z, &a, n, d, k, &queries);
        for (t, &i) in queries.iter().enumerate() {
            let mut all: Vec<(f64, usize)> = (0..n)
                .filter(|&r| r != i)
                .map(|r| {
                    (
                        (0..d)
                            .map(|j| a[j] * (z[i * d + j] - z[r * d + j]).powi(2))
                            .sum(),
                        r,
                    )
                })
                .collect();
            all.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            for u in 0..k {
                assert_eq!(nbr[t * k + u], all[u].1);
                assert!((d2n[t * k + u] - all[u].0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn kd_tree_neighbors_match_brute_force_above_threshold() {
        let (n, d, k) = (300, 6, 10);
        let z: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.618_033_988_7).sin()).collect();
        let a = [0.1, 2.5, 0.0, 1.0, 0.5, 3.0];
        let queries = [0, 17, 149, 299];
        let (nbr, d2n) = super::loo_neighbors(&z, &a, n, d, k, &queries);
        for (t, &i) in queries.iter().enumerate() {
            let mut all: Vec<(f64, usize)> = (0..n)
                .filter(|&r| r != i)
                .map(|r| {
                    (
                        (0..d)
                            .map(|j| a[j] * (z[i * d + j] - z[r * d + j]).powi(2))
                            .sum(),
                        r,
                    )
                })
                .collect();
            all.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            for u in 0..k {
                assert_eq!(nbr[t * k + u], all[u].1);
                assert!((d2n[t * k + u] - all[u].0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn row_logliks_average_to_the_score() {
        let (n, d, m) = (60, 3, 2);
        let x: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.37).sin()).collect();
        let y: Vec<f64> = (0..n * m).map(|i| (i as f64 * 0.11).cos()).collect();
        let (score, rows) = super::loo_loglik_rows(&x, n, d, &y, m, &[1.0, 2.0, 0.5], 10);
        assert_eq!(rows.len(), n);
        let mean = rows.iter().sum::<f64>() / n as f64;
        assert!((mean - score).abs() < 1e-12);
    }
}
