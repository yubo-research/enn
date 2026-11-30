use ndarray::ArrayView2;

const LEAF: usize = 8;

pub(crate) fn kd_order(queries: &ArrayView2<f64>, weights: &[f64]) -> Vec<usize> {
    let n = queries.nrows();
    let scale: Vec<f64> = weights.iter().map(|w| w.max(0.0).sqrt()).collect();
    let mut out = Vec::with_capacity(n);
    let mut stack = vec![(0..n).collect::<Vec<usize>>()];
    while let Some(mut ids) = stack.pop() {
        if ids.len() <= LEAF {
            out.extend(ids);
            continue;
        }
        let ax = widest_axis(queries, &scale, &ids);
        ids.sort_by(|&a, &b| queries[[a, ax]].total_cmp(&queries[[b, ax]]).then(a.cmp(&b)));
        let hi = ids.split_off(ids.len() / 2);
        stack.push(hi);
        stack.push(ids);
    }
    out
}

fn widest_axis(queries: &ArrayView2<f64>, scale: &[f64], ids: &[usize]) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (j, s) in scale.iter().enumerate() {
        let (lo, hi) = ids.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &i| {
            (lo.min(queries[[i, j]]), hi.max(queries[[i, j]]))
        });
        let width = (hi - lo) * s;
        if width > best.1 {
            best = (j, width);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn walk(q: &Array2<f64>, order: &[usize]) -> f64 {
        order.windows(2).map(|p| (0..q.ncols()).map(|j| (q[[p[0], j]] - q[[p[1], j]]).powi(2)).sum::<f64>().sqrt()).sum()
    }

    #[test]
    fn order_is_a_permutation_and_shortens_the_walk() {
        let mut rng = StdRng::seed_from_u64(59);
        let q = Array2::from_shape_fn((500, 4), |_| rng.gen::<f64>());
        let order = kd_order(&q.view(), &[1.0; 4]);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..500).collect::<Vec<_>>());
        let plain: Vec<usize> = (0..500).collect();
        assert!(walk(&q, &order) < 0.6 * walk(&q, &plain));
    }

    #[test]
    fn metric_weights_choose_the_split_axis() {
        let q = Array2::from_shape_fn((32, 2), |(i, j)| if j == 0 { i as f64 } else { (i % 2) as f64 * 100.0 });
        assert_eq!(widest_axis(&q.view(), &[1.0, 0.0], &(0..32).collect::<Vec<_>>()), 0);
        assert_eq!(widest_axis(&q.view(), &[1.0, 1.0], &(0..32).collect::<Vec<_>>()), 1);
        assert_eq!(kd_order(&q.view(), &[1.0, 1.0]).len(), 32);
        assert!(kd_order(&Array2::<f64>::zeros((0, 3)).view(), &[1.0; 3]).is_empty());
    }
}
