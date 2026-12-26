use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use tempfile::TempDir;

use super::*;
use crate::metric_candidates::{permutation_weights, ridge_weights, PermutationInput};
use crate::metric_loo::loo_loglik;
use crate::metric_weights::{dependence_weights, unweighted, DEPENDENCE_FLOOR};
use crate::store_files::METRIC_STATE_FILE;

struct Data {
    x: Vec<f64>,
    y: Vec<f64>,
    n: usize,
    d: usize,
    m: usize,
}

fn data(
    n: usize,
    d: usize,
    m: usize,
    seed: u64,
    f: impl Fn(&[f64], &mut StdRng) -> Vec<f64>,
) -> Data {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = Vec::with_capacity(n * d);
    let mut y = Vec::with_capacity(n * m);
    for _ in 0..n {
        let row: Vec<f64> = (0..d).map(|_| rng.random::<f64>()).collect();
        y.extend(f(&row, &mut rng));
        x.extend(row);
    }
    Data { x, y, n, d, m }
}

fn noise(rng: &mut StdRng) -> f64 {
    (0..12).map(|_| rng.random::<f64>()).sum::<f64>() - 6.0
}

fn interaction() -> Data {
    data(600, 6, 1, 3, |r, rng| {
        vec![8.0 * (r[0] - 0.5) * (r[1] - 0.5) + 0.05 * noise(rng)]
    })
}

fn fit(s: &Data, tied: &[Vec<usize>]) -> AutoFit {
    auto_fit(&s.x, s.n, s.d, &s.y, s.m, AUTO_K, tied).unwrap()
}

fn gain_of(s: &Data, w: &[f64]) -> f64 {
    let ones = vec![1.0; s.d];
    loo_loglik(&s.x, s.n, s.d, &s.y, s.m, w, AUTO_K)
        - loo_loglik(&s.x, s.n, s.d, &s.y, s.m, &ones, AUTO_K)
}

fn candidates(s: &Data, tied: &[Vec<usize>]) -> [(MetricMethod, Vec<f64>); 3] {
    let sobol = dependence_weights(&s.x, s.n, s.d, &s.y, s.m, tied, DEPENDENCE_FLOOR).unwrap();
    let uniform = unweighted(&s.x, s.n, s.d, tied);
    let input = PermutationInput {
        x: &s.x,
        n: s.n,
        d: s.d,
        y: &s.y,
        m: s.m,
        tied,
        base: &uniform,
        k: AUTO_K,
    };
    let permutation = permutation_weights(&input);
    let ridge = ridge_weights(&s.x, s.n, s.d, &s.y, s.m, tied);
    [
        (MetricMethod::Sobol, sobol),
        (MetricMethod::Ridge, ridge),
        (MetricMethod::Permutation, permutation),
    ]
}

#[test]
fn fit_returns_the_candidate_with_the_largest_loo_gain() {
    let s = data(300, 5, 1, 11, |r, rng| {
        vec![r[0] + 0.5 * r[1] + 0.3 * noise(rng)]
    });
    let got = fit(&s, &[]);
    let scored: Vec<(MetricMethod, Vec<f64>, f64)> = candidates(&s, &[])
        .into_iter()
        .map(|(m, w)| {
            let g = gain_of(&s, &w);
            (m, w, g)
        })
        .collect();
    let best = scored.iter().map(|c| c.2).fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(got.gain, best, "{scored:?}");
    let chosen = scored.iter().find(|c| Some(c.0) == got.method).unwrap();
    assert_eq!(got.weights, chosen.1);
    assert_eq!(chosen.2, best);
}

#[test]
fn permutation_is_chosen_for_a_pure_interaction_that_sobol_misses() {
    let s = interaction();
    let sobol = dependence_weights(&s.x, s.n, s.d, &s.y, 1, &[], DEPENDENCE_FLOOR).unwrap();
    let standardized: Vec<f64> = sobol.iter().map(|w| w / sobol[0]).collect();
    assert!(
        standardized.iter().all(|r| (r - 1.0).abs() < 0.1),
        "sobol {sobol:?}"
    );
    let got = fit(&s, &[]);
    assert_eq!(got.method, Some(MetricMethod::Permutation));
    let nuisance = got.weights[2..].iter().copied().fold(0.0, f64::max);
    assert!(
        got.weights[0].min(got.weights[1]) > 30.0 * nuisance,
        "{:?}",
        got.weights
    );
    assert!(got.gain > gain_of(&s, &sobol) + 0.1);
}

#[test]
fn permutation_keeps_an_interaction_that_sobol_floors_beside_a_main_effect() {
    let s = data(300, 4, 1, 3, |r, rng| {
        vec![8.0 * (r[0] - 0.5) * (r[1] - 0.5) + r[2] + 0.05 * noise(rng)]
    });
    let sobol = dependence_weights(&s.x, s.n, s.d, &s.y, 1, &[], DEPENDENCE_FLOOR).unwrap();
    assert!(sobol[0].max(sobol[1]) < 1e-3 * sobol[2], "sobol {sobol:?}");
    let got = fit(&s, &[]);
    assert_eq!(got.method, Some(MetricMethod::Permutation));
    let nuisance = got.weights[3..].iter().copied().fold(0.0, f64::max);
    assert!(
        got.weights[0].min(got.weights[1]) > 30.0 * nuisance,
        "{:?}",
        got.weights
    );
    assert!(got.gain > 0.3, "gain {}", got.gain);
}

#[test]
fn ridge_is_chosen_when_many_small_linear_effects_defeat_sobol() {
    let s = data(200, 12, 1, 0, |r, rng| {
        vec![r[..8].iter().sum::<f64>() + 0.3 * noise(rng)]
    });
    let sobol = dependence_weights(&s.x, s.n, s.d, &s.y, 1, &[], DEPENDENCE_FLOOR).unwrap();
    assert!(gain_of(&s, &sobol) < 0.0);
    let got = fit(&s, &[]);
    assert_eq!(got.method, Some(MetricMethod::Ridge), "gain {}", got.gain);
    assert!(got.gain > 0.05, "gain {}", got.gain);
    let nuisance = got.weights[8..].iter().copied().fold(0.0, f64::max);
    assert!(
        got.weights[..8].iter().all(|&w| w > 3.0 * nuisance),
        "{:?}",
        got.weights
    );
}

#[test]
fn ridge_is_not_chosen_for_a_non_monotone_effect() {
    let s = data(600, 6, 1, 9, |r, rng| {
        vec![(6.0 * std::f64::consts::PI * r[0]).sin() + 0.1 * noise(rng)]
    });
    let ridge = ridge_weights(&s.x, s.n, s.d, &s.y, 1, &[]);
    let got = fit(&s, &[]);
    assert_ne!(got.method, Some(MetricMethod::Ridge));
    assert!(got.gain > gain_of(&s, &ridge) + 0.1);
    let nuisance = got.weights[1..].iter().copied().fold(0.0, f64::max);
    assert!(got.weights[0] > 1e3 * nuisance, "{:?}", got.weights);
}

#[test]
fn candidates_share_one_unscaled_weight_per_tied_group() {
    let s = data(300, 5, 2, 13, |r, rng| {
        vec![r[0] + r[1] + 0.1 * noise(rng), r[3] + 0.1 * noise(rng)]
    });
    let tied = vec![vec![1, 2]];
    for (method, w) in candidates(&s, &tied) {
        assert_eq!(w[1], w[2], "{method:?} {w:?}");
    }
}

#[test]
fn ridge_and_permutation_see_every_output() {
    let s = data(400, 4, 2, 17, |r, rng| {
        vec![r[0] + 0.05 * noise(rng), r[3] + 0.05 * noise(rng)]
    });
    for (method, w) in candidates(&s, &[]) {
        let spread = 1.0 / 12.0;
        let (w0, w3) = (w[0] * spread, w[3] * spread);
        let nuisance = (w[1] * spread).max(w[2] * spread);
        assert!(w0.min(w3) > 3.0 * nuisance, "{method:?} {w:?}");
    }
}

#[test]
fn too_few_rows_give_unit_weights_and_no_method() {
    let s = data(20, 3, 1, 1, |r, _| vec![r[0]]);
    let got = fit(&s, &[]);
    assert_eq!(got.weights, vec![1.0; 3]);
    assert_eq!(got.method, None);
    assert!(got.gain.is_infinite() && got.gain < 0.0);
}

#[test]
fn streaming_refit_records_the_method_chosen_on_its_reservoir() {
    let s = interaction();
    let mut metric = AutoMetric::new(s.d, 1, vec![], 0).unwrap();
    let mut last_fit = None;
    for start in (0..s.n).step_by(50) {
        let refits = metric.num_refits();
        metric
            .observe(
                &s.x[start * s.d..(start + 50) * s.d],
                &s.y[start..start + 50],
                50,
            )
            .unwrap();
        if metric.num_refits() > refits {
            last_fit = Some((metric.rows.x().unwrap().to_vec(), metric.rows.y().to_vec()));
        }
    }
    let (x, y) = last_fit.expect("the metric was fitted");
    let batch = auto_fit(&x, y.len(), s.d, &y, 1, AUTO_K, &[]).unwrap();
    assert!(metric.num_refits() >= 2);
    let snap = metric.snapshot();
    assert_eq!(snap.method, Some(MetricMethod::Permutation));
    assert_eq!(snap.method, batch.method);
    assert_eq!(snap.weights, batch.weights);
    assert!(snap.uses_learned);
}

#[test]
fn chosen_method_survives_a_state_round_trip() {
    let s = interaction();
    let mut saved = AutoMetric::new(s.d, 1, vec![], 0).unwrap();
    saved.observe(&s.x, &s.y, s.n).unwrap();
    let dir = TempDir::new().unwrap();
    saved.save_state(dir.path()).unwrap();
    let mut restored = AutoMetric::new(s.d, 1, vec![], 0).unwrap();
    restored.restore_progress(AutoMetricState::load(dir.path()).unwrap().unwrap());
    assert_eq!(restored.snapshot().method, Some(MetricMethod::Permutation));
}

#[test]
fn state_saved_before_method_selection_still_loads() {
    let dir = TempDir::new().unwrap();
    let legacy = r#"{"seed":0,"capacity":1000,"refit_growth":1.5,"rebuild_drift":0.5,
        "next_refit":150,"heldout_gain":0.2,
        "counters":{"num_refits":1,"num_rescales":0,"num_rebuilds":1}}"#;
    std::fs::write(dir.path().join(METRIC_STATE_FILE), legacy).unwrap();
    let mut restored = AutoMetric::new(2, 1, vec![], 0).unwrap();
    restored.restore_progress(AutoMetricState::load(dir.path()).unwrap().unwrap());
    assert_eq!(restored.snapshot().method, None);
    assert_eq!(restored.heldout_gain, Some(0.2));
}

#[test]
fn fit_above_the_probe_cap_still_finds_a_pure_interaction() {
    use crate::metric_probe::MAX_PROBE_ROWS;
    let s = data(MAX_PROBE_ROWS + MAX_PROBE_ROWS / 5, 4, 1, 3, |r, rng| {
        vec![8.0 * (r[0] - 0.5) * (r[1] - 0.5) + 0.05 * noise(rng)]
    });
    let got = fit(&s, &[]);
    assert_eq!(got.method, Some(MetricMethod::Permutation));
    assert!(got.gain > 0.1, "gain {}", got.gain);
    let nuisance = got.weights[2..].iter().copied().fold(0.0, f64::max);
    assert!(
        got.weights[0].min(got.weights[1]) > 30.0 * nuisance,
        "{:?}",
        got.weights
    );
}

// A full reservoir where two of four inputs matter: the learned metric cuts posterior error
// by about half, yet its LOO gain is only ~0.1-0.2 nats/row. The 3-SE switching gate must
// still adopt it, which needs the SE taken over enough scored rows. One test per seed keeps
// each test well inside the suite's per-test time limit.
fn full_reservoir_uses_learned(
    seed: u64,
    f: impl Fn(&[f64], &mut StdRng) -> Vec<f64>,
) -> (bool, String) {
    let s = data(AUTO_RESERVOIR_CAPACITY, 4, 1, seed, f);
    let mut metric = AutoMetric::new(s.d, 1, vec![], 0).unwrap();
    metric.observe(&s.x, &s.y, s.n).unwrap();
    let snap = metric.snapshot();
    assert!(
        snap.method.is_some(),
        "seed {seed}: the full reservoir was never fitted"
    );
    let detail = format!(
        "seed {seed}: gain {:?} se {:?}",
        snap.heldout_gain, snap.gain_se
    );
    (snap.uses_learned, detail)
}

fn assert_adopts_a_metric_that_clearly_helps(seed: u64) {
    let (learned, detail) = full_reservoir_uses_learned(100 + seed, |r, rng| {
        vec![(5.0 * r[0]).sin() + r[1] + 0.1 * noise(rng)]
    });
    assert!(learned, "learned metric rejected: {detail}");
}

#[test]
fn a_full_reservoir_adopts_a_metric_that_clearly_helps_seed_1() {
    assert_adopts_a_metric_that_clearly_helps(1);
}

#[test]
fn a_full_reservoir_adopts_a_metric_that_clearly_helps_seed_2() {
    assert_adopts_a_metric_that_clearly_helps(2);
}

#[test]
fn a_full_reservoir_adopts_a_metric_that_clearly_helps_seed_3() {
    assert_adopts_a_metric_that_clearly_helps(3);
}

// The other side of the same gate: when y is noise, no metric helps, so a fresh metric must
// stay uniform however the gain estimate is refined.
fn assert_noise_keeps_the_uniform_metric(seed: u64) {
    let (learned, detail) = full_reservoir_uses_learned(200 + seed, |_, rng| vec![noise(rng)]);
    assert!(!learned, "learned metric adopted on noise: {detail}");
}

#[test]
fn a_full_reservoir_of_noise_keeps_the_uniform_metric_seed_0() {
    assert_noise_keeps_the_uniform_metric(0);
}

#[test]
fn a_full_reservoir_of_noise_keeps_the_uniform_metric_seed_1() {
    assert_noise_keeps_the_uniform_metric(1);
}

#[test]
fn a_full_reservoir_of_noise_keeps_the_uniform_metric_seed_2() {
    assert_noise_keeps_the_uniform_metric(2);
}
