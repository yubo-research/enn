use crate::error::ENNError;
use crate::metric_sobol::{
    group_cell_count, group_sobol_index, null_sd, sobol_index, DEPENDENCE_Z, MIN_DEPENDENCE_ROWS,
};

const MIN_VAR: f64 = 1e-24;
pub const DEPENDENCE_FLOOR: f64 = 1e-6;

pub fn validate_tied_dims(tied: &[Vec<usize>], num_dim: usize) -> Result<(), ENNError> {
    let mut flat = Vec::new();
    for group in tied {
        if group.is_empty() {
            return Err(ENNError::InvalidParameter(
                "tied_dims groups must be non-empty".into(),
            ));
        }
        for &j in group {
            if j >= num_dim {
                return Err(ENNError::InvalidParameter(format!(
                    "tied_dims entries must be in [0, {num_dim}), got {j}"
                )));
            }
            flat.push(j);
        }
    }
    let mut uniq = flat.clone();
    uniq.sort_unstable();
    uniq.dedup();
    if uniq.len() != flat.len() {
        return Err(ENNError::InvalidParameter(
            "tied_dims groups must be disjoint".into(),
        ));
    }
    Ok(())
}

pub fn validate_tied_dims_signed(tied: &[Vec<i64>], num_dim: usize) -> Result<(), ENNError> {
    let mut converted = Vec::with_capacity(tied.len());
    for group in tied {
        let mut row = Vec::with_capacity(group.len());
        for &j in group {
            if j < 0 {
                return Err(ENNError::InvalidParameter(format!(
                    "tied_dims entries must be in [0, {num_dim}), got {j}"
                )));
            }
            row.push(j as usize);
        }
        converted.push(row);
    }
    validate_tied_dims(&converted, num_dim)
}

pub fn smallest_tied_dim_count(tied: &[Vec<i64>]) -> usize {
    let largest = tied.iter().flatten().copied().max().unwrap_or(0);
    usize::try_from(largest).map_or(1, |j| j.saturating_add(1))
}

pub(crate) fn column(y: &[f64], n: usize, m: usize, j: usize) -> Vec<f64> {
    (0..n).map(|i| y[i * m + j]).collect()
}

fn mean_sobol(x: &[f64], n: usize, d: usize, y: &[f64], m: usize) -> Vec<f64> {
    let mut acc = vec![0.0; d];
    for j in 0..m {
        let col = column(y, n, m, j);
        let s = sobol_index(x, n, d, &col, None);
        for dim in 0..d {
            acc[dim] += s[dim];
        }
    }
    for v in &mut acc {
        *v /= m as f64;
    }
    acc
}

fn passing(s: f64, n: usize, cells: Option<usize>) -> f64 {
    if s > DEPENDENCE_Z * null_sd(n, cells) {
        s
    } else {
        0.0
    }
}

fn unit_indices(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    tied: &[Vec<usize>],
) -> (Vec<f64>, Vec<usize>) {
    let raw = mean_sobol(x, n, d, y, m);
    let s: Vec<f64> = raw.iter().copied().map(|v| passing(v, n, None)).collect();
    if tied.is_empty() {
        return (s, (0..d).collect());
    }
    let (members, unit) = weight_units(d, tied);
    let free: Vec<usize> = members[..members.len() - tied.len()]
        .iter()
        .map(|g| g[0])
        .collect();
    let mut joint = Vec::new();
    for g in tied {
        let mut s_g = 0.0;
        for col_j in 0..m {
            let col = column(y, n, m, col_j);
            s_g += group_sobol_index(x, n, d, g, &col);
        }
        s_g /= m as f64;
        let cells = group_cell_count(x, n, d, g);
        joint.push(passing(s_g, n, Some(cells)));
    }
    let mut out = Vec::with_capacity(free.len() + joint.len());
    for &j in &free {
        out.push(s[j]);
    }
    out.extend(joint);
    (out, unit)
}

pub(crate) fn standardized(values: &[f64]) -> Vec<f64> {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let sd = variance_or_unit(values.iter().copied()).sqrt();
    values.iter().map(|v| (v - mean) / sd).collect()
}

pub(crate) fn variance_or_unit(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut count = 0.0;
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for v in values {
        count += 1.0;
        let delta = v - mean;
        mean += delta / count;
        m2 += delta * (v - mean);
    }
    let var = if count > 0.0 { m2 / count } else { 0.0 };
    if var > MIN_VAR {
        var
    } else {
        1.0
    }
}

fn spread(x: &[f64], n: usize, d: usize) -> Vec<f64> {
    let mut mean = vec![0.0; d];
    let mut m2 = vec![0.0; d];
    for (i, row) in x.chunks_exact(d).take(n).enumerate() {
        let count = (i + 1) as f64;
        for ((mu, q), &v) in mean.iter_mut().zip(m2.iter_mut()).zip(row) {
            let delta = v - *mu;
            *mu += delta / count;
            *q += delta * (v - *mu);
        }
    }
    m2.into_iter()
        .map(|q| {
            let var = if n > 0 { q / n as f64 } else { 0.0 };
            if var > MIN_VAR {
                var
            } else {
                1.0
            }
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Dependence {
    s: Vec<f64>,
    unit: Vec<usize>,
    spr: Vec<f64>,
}

impl Dependence {
    pub fn new(
        x: &[f64],
        n: usize,
        d: usize,
        y: &[f64],
        m: usize,
        tied: &[Vec<usize>],
    ) -> Result<Self, ENNError> {
        validate_tied_dims(tied, d)?;
        let (s, unit) = unit_indices(x, n, d, y, m, tied);
        let spr = tied_spread(x, n, d, tied);
        Ok(Self { s, unit, spr })
    }

    pub fn passed(&self) -> Vec<bool> {
        self.s.iter().map(|v| *v > 0.0).collect()
    }

    pub fn weights(&self, floor: f64, keep: Option<&[bool]>) -> Vec<f64> {
        let s: Vec<f64> = match keep {
            Some(k) => self
                .s
                .iter()
                .zip(k)
                .map(|(v, &k)| if k { *v } else { 0.0 })
                .collect(),
            None => self.s.clone(),
        };
        unit_weights(s, &self.unit, &self.spr, floor)
    }
}

pub fn dependence_weights(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    tied: &[Vec<usize>],
    floor: f64,
) -> Result<Vec<f64>, ENNError> {
    Ok(Dependence::new(x, n, d, y, m, tied)?.weights(floor, None))
}

pub fn weight_units(d: usize, tied: &[Vec<usize>]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut in_group = vec![false; d];
    for &j in tied.iter().flatten() {
        in_group[j] = true;
    }
    let mut members: Vec<Vec<usize>> = (0..d).filter(|&j| !in_group[j]).map(|j| vec![j]).collect();
    members.extend(tied.iter().cloned());
    let mut unit = vec![0usize; d];
    for (u, g) in members.iter().enumerate() {
        for &j in g {
            unit[j] = u;
        }
    }
    (members, unit)
}

fn tied_spread(x: &[f64], n: usize, d: usize, tied: &[Vec<usize>]) -> Vec<f64> {
    let mut spr = spread(x, n, d);
    for &j in tied.iter().flatten() {
        spr[j] = 1.0;
    }
    spr
}

fn unit_weights(mut s: Vec<f64>, unit: &[usize], spr: &[f64], floor: f64) -> Vec<f64> {
    let s_max = s.iter().copied().fold(0.0_f64, f64::max);
    if s_max > 0.0 {
        for v in &mut s {
            *v = v.max(floor * s_max);
        }
    } else {
        s.fill(1.0);
    }
    let s_sum = s.iter().sum::<f64>();
    let u = s.len() as f64;
    unit.iter()
        .zip(spr)
        .map(|(&g, &sp)| (u * s[g] / s_sum) / sp)
        .collect()
}

pub fn weights_from_units(
    s: Vec<f64>,
    unit: &[usize],
    x: &[f64],
    n: usize,
    d: usize,
    tied: &[Vec<usize>],
    floor: f64,
) -> Vec<f64> {
    unit_weights(s, unit, &tied_spread(x, n, d, tied), floor)
}

pub fn unweighted(x: &[f64], n: usize, d: usize, tied: &[Vec<usize>]) -> Vec<f64> {
    let (members, unit) = weight_units(d, tied);
    weights_from_units(vec![0.0; members.len()], &unit, x, n, d, tied, 0.0)
}

pub fn lengthscales_from_weights(weights: &[f64]) -> Vec<f64> {
    weights.iter().map(|w| 1.0 / w.sqrt()).collect()
}

pub fn trust_region_sides(weights: &[f64]) -> Vec<f64> {
    let ls = lengthscales_from_weights(weights);
    let geo = (ls.iter().map(|v| v.ln()).sum::<f64>() / ls.len() as f64).exp();
    ls.iter().map(|v| v / geo).collect()
}

pub fn too_few_rows(n: usize) -> bool {
    n < MIN_DEPENDENCE_ROWS
}

pub fn require_weighting_for_ties(
    tied_dims: &[Vec<usize>],
    weighting: bool,
) -> Result<(), ENNError> {
    if !tied_dims.is_empty() && !weighting {
        return Err(ENNError::InvalidParameter(
            "tied_dims requires weighting=True".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod dependence_tests {
    use super::{dependence_weights, Dependence, DEPENDENCE_FLOOR};

    #[test]
    fn kept_units_reproduce_the_plain_weights_and_dropped_ones_go_to_the_floor() {
        let (n, d) = (400, 3);
        let x: Vec<f64> = (0..n * d)
            .map(|i| ((i * 7919 + 13) % 1009) as f64 / 1009.0)
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (6.0 * x[i * d]).sin() + (3.0 * x[i * d + 1]).cos())
            .collect();
        let dep = Dependence::new(&x, n, d, &y, 1, &[]).unwrap();
        let plain = dependence_weights(&x, n, d, &y, 1, &[], DEPENDENCE_FLOOR).unwrap();
        assert_eq!(dep.weights(DEPENDENCE_FLOOR, None), plain);
        assert_eq!(dep.weights(DEPENDENCE_FLOOR, Some(&dep.passed())), plain);
        let passed = dep.passed();
        assert!(passed[0] && passed[1]);
        let dropped = dep.weights(DEPENDENCE_FLOOR, Some(&[true, false, true]));
        assert!(dropped[1] < 1e-4 * dropped[0]);
        assert!(dropped[0] > plain[0]);
    }
}

#[cfg(test)]
mod tied_feature_tests {
    use super::{require_weighting_for_ties, smallest_tied_dim_count};
    #[test]
    fn smallest_tied_dim_count_covers_largest_entry() {
        assert_eq!(smallest_tied_dim_count(&[vec![2, 7], vec![0]]), 8);
        assert_eq!(smallest_tied_dim_count(&[vec![-1]]), 1);
        assert_eq!(smallest_tied_dim_count(&[vec![]]), 1);
        assert_eq!(
            smallest_tied_dim_count(&[vec![i64::MAX]]),
            i64::MAX as usize + 1
        );
    }

    #[test]
    fn ties_require_weighting() {
        let groups = vec![vec![0, 1]];
        let err = require_weighting_for_ties(&groups, false).unwrap_err();
        assert!(err.to_string().contains("requires weighting=True"), "{err}");
        assert!(require_weighting_for_ties(&groups, true).is_ok());
        assert!(require_weighting_for_ties(&[], false).is_ok());
    }
}

#[cfg(test)]
mod offset_tests {
    use super::{dependence_weights, variance_or_unit};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn variance_survives_a_large_offset_and_falls_back_to_unit() {
        let base = [0.1, 0.2, 0.3, 0.4];
        let shifted = base.map(|v| v + 1e8);
        let want = variance_or_unit(base);
        assert!((want - 0.0125).abs() < 1e-15);
        assert!((variance_or_unit(shifted) / want - 1.0).abs() < 1e-5);
        assert_eq!(variance_or_unit([5.0, 5.0]), 1.0);
        assert_eq!(variance_or_unit(std::iter::empty()), 1.0);
    }

    #[test]
    fn shifting_x_by_a_constant_keeps_the_learned_weights() {
        let (n, d) = (500, 3);
        let mut rng = StdRng::seed_from_u64(7);
        let scales = [1.0, 0.1, 0.01];
        let mut x = vec![0.0; n * d];
        let mut y = vec![0.0; n];
        for i in 0..n {
            for j in 0..d {
                x[i * d + j] = scales[j] * rng.random::<f64>();
            }
            y[i] = x[i * d] + 30.0 * x[i * d + 1] + 3.0 * x[i * d + 2];
        }
        let base = dependence_weights(&x, n, d, &y, 1, &[], 1e-6).unwrap();
        for offset in [1e6, 1e8] {
            let xs: Vec<f64> = x.iter().map(|v| v + offset).collect();
            let got = dependence_weights(&xs, n, d, &y, 1, &[], 1e-6).unwrap();
            for (g, b) in got.iter().zip(&base) {
                assert!(
                    (g / b - 1.0).abs() < 1e-3,
                    "offset {offset}: {got:?} vs {base:?}"
                );
            }
        }
    }
}
