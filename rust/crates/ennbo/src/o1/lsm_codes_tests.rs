use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::lsm_codes::{CodeLayout, PAGE};

fn check_bounds(center: f64, spread: f64, seed: u64) {
    let (d, per) = (10, 48);
    let lay = CodeLayout::new(d, per).unwrap();
    let mut rng = StdRng::seed_from_u64(seed);
    let rows: Vec<f64> = (0..per * d).map(|_| center + spread * rng.gen::<f64>()).collect();
    let mut rec = Vec::new();
    lay.encode(&rows, &mut rec);
    assert_eq!(rec.len(), lay.rec);
    for _ in 0..50 {
        let q: Vec<f64> = (0..d).map(|_| center + spread * (3.0 * rng.gen::<f64>() - 1.0)).collect();
        let w: Vec<f64> = (0..d).map(|_| rng.gen::<f64>()).collect();
        let mut ubs = Vec::new();
        let lb = lay.bound_rows(&rec, per, &q, &w, &mut |u| ubs.push(u));
        let dist: Vec<f64> = rows.chunks_exact(d).map(|x| x.iter().zip(&q).zip(&w).map(|((a, b), c)| c * (a - b) * (a - b)).sum()).collect();
        assert!(dist.iter().all(|&v| lb <= v), "lb {lb} above a true distance");
        assert!(dist.iter().zip(&ubs).all(|(v, u)| v <= u), "upper bound below a true distance");
    }
}

#[test]
fn code_bounds_enclose_true_distances_on_unit_scale_rows() {
    check_bounds(0.0, 1.0, 1);
}

#[test]
fn code_bounds_enclose_true_distances_on_converged_rows() {
    check_bounds(0.5, 1e-12, 2);
}

#[test]
fn code_layout_packs_several_blocks_per_page_only_at_small_dimension() {
    let small = CodeLayout::new(10, 48).unwrap();
    assert_eq!(small.lpp, PAGE / (160 + 480));
    assert_eq!(small.page_of(13), 13 / small.lpp);
    assert!(CodeLayout::new(100, 5).is_none());
}
