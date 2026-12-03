use ndarray::ArrayView2;

use super::Prior;
use crate::likelihood::{censored_term, is_on_bound, solve_censored, LatentPrior, Likelihood};
use crate::stats::WeightedStats;

pub(super) fn apply_censored_families(
    families: &[Likelihood],
    w: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    prior: &Prior,
    stats: &mut WeightedStats,
) {
    for (m, fam) in families.iter().enumerate() {
        if let Likelihood::Censored { lo, hi } = *fam {
            let s = prior.y_scale()[m];
            fit_metric(
                m,
                (lo / s, hi / s),
                s,
                w,
                y_neighbors,
                prior.scaled(fam, m),
                stats,
            );
        }
    }
}

fn fit_metric(
    m: usize,
    (lo, hi): (f64, f64),
    s: f64,
    w: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    prior: LatentPrior,
    stats: &mut WeightedStats,
) {
    let k = stats.n_neighbors();
    let (mut ys, mut ws) = (vec![0.0; k], vec![0.0; k]);
    for i in 0..stats.n_queries() {
        for j in 0..k {
            ys[j] = y_neighbors[[i * k + j, m]] / s;
            ws[j] = w[[i * k + j, m]];
        }
        if !ys.iter().any(|&y| is_on_bound(y, lo, hi)) {
            continue;
        }
        let mode = solve_censored(&ys, &ws, (lo, hi), prior, stats.mu[[i, m]] / s);
        let inv_h = mode.s * mode.s;
        let mut l2_sq = 0.0;
        for j in 0..k {
            let wn = censored_term(ys[j], ws[j], mode.f, lo, hi).curvature * inv_h;
            stats.w_normalized[[i, j, m]] = wn;
            l2_sq += wn * wn;
        }
        stats.l2[[i, m]] = l2_sq.sqrt();
        stats.mu[[i, m]] = mode.f * s;
        stats.se_epi[[i, m]] = mode.s * s;
        stats.se[[i, m]] = stats.se_epi[[i, m]].hypot(stats.se_ale[[i, m]]);
    }
}
