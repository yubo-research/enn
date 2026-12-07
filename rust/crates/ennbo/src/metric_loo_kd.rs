pub(crate) const KD_MAX_DIM: usize = 32;
const KD_LEAF_SIZE: usize = 16;
const KD_MIN_ROWS: usize = 128;
const DIST_LANES: usize = 8;

pub(crate) fn valid_weights(a: &[f64]) -> bool {
    a.iter().all(|&v| v.is_finite() && v >= 0.0)
}

pub(crate) fn push_top_k(best: &mut Vec<(f64, usize)>, cand: (f64, usize), k: usize) {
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

pub(crate) fn weighted_sq_dist(u: &[f64], v: &[f64], a: &[f64]) -> f64 {
    let mut acc = [0.0f64; DIST_LANES];
    let (uc, vc, ac) = (
        u.chunks_exact(DIST_LANES),
        v.chunks_exact(DIST_LANES),
        a.chunks_exact(DIST_LANES),
    );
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

fn uses_kd(n: usize, d: usize, a_scaled: &[f64]) -> bool {
    n >= KD_MIN_ROWS && d > 0 && d <= KD_MAX_DIM && valid_weights(a_scaled)
}

pub(crate) fn loo_neighbors(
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
