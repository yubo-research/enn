use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::seq::SliceRandom;
use rand::RngExt;
use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum AcquisitionError {
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("No candidates available")]
    NoCandidates,
}

pub type AcquisitionResult = Result<Vec<usize>, AcquisitionError>;

pub struct UCBAcquisition {
    beta: f64,
}

impl UCBAcquisition {
    pub fn new(beta: f64) -> Self {
        Self { beta }
    }

    pub fn select<R: RngExt + ?Sized>(
        &self,
        upper: &ArrayView1<f64>,
        tiebreak: Option<&ArrayView1<f64>>,
        num_arms: usize,
        rng: &mut R,
    ) -> AcquisitionResult {
        if upper.is_empty() {
            return Err(AcquisitionError::NoCandidates);
        }
        if num_arms == 0 {
            return Ok(Vec::new());
        }
        if tiebreak.is_some_and(|t| t.len() != upper.len()) {
            return Err(AcquisitionError::InvalidParameter(
                "tiebreak must have one value per candidate".into(),
            ));
        }
        let mut indices: Vec<usize> = (0..upper.len()).collect();
        indices.shuffle(rng);
        indices.sort_by(|&a, &b| {
            upper[b]
                .total_cmp(&upper[a])
                .then_with(|| tiebreak.map_or(std::cmp::Ordering::Equal, |t| t[b].total_cmp(&t[a])))
        });
        Ok(indices.into_iter().take(num_arms).collect())
    }

    pub fn beta(&self) -> f64 {
        self.beta
    }
}

pub struct ThompsonAcquisition;

impl ThompsonAcquisition {
    pub fn new() -> Self {
        Self
    }

    pub fn select<R: RngExt + ?Sized>(
        &self,
        mu: &ArrayView1<f64>,
        sigma: &ArrayView1<f64>,
        num_arms: usize,
        rng: &mut R,
    ) -> AcquisitionResult {
        if mu.is_empty() {
            return Err(AcquisitionError::NoCandidates);
        }

        if num_arms == 0 {
            return Ok(Vec::new());
        }

        use rand::distr::{Distribution, StandardUniform};

        const CLIP_MIN: f64 = 1e-12;
        const CLIP_MAX: f64 = 1.0 - 1e-12;

        let mut samples = Array1::zeros(mu.len());
        for i in 0..mu.len() {
            let mean = mu[i];
            let std = sigma[i];

            let mut u1: f64 = StandardUniform.sample(rng);
            u1 = u1.clamp(CLIP_MIN, CLIP_MAX);
            let u2: f64 = StandardUniform.sample(rng);
            let z: f64 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            samples[i] = mean + std * z;
        }

        let mut indices: Vec<usize> = (0..samples.len()).collect();
        indices.shuffle(rng);
        indices.sort_by(|&a, &b| samples[b].total_cmp(&samples[a]));

        Ok(indices.into_iter().take(num_arms).collect())
    }
}

impl Default for ThompsonAcquisition {
    fn default() -> Self {
        Self::new()
    }
}

pub struct RandomAcquisition;

impl RandomAcquisition {
    pub fn new() -> Self {
        Self
    }

    pub fn select<R: RngExt + ?Sized>(
        &self,
        n_candidates: usize,
        num_arms: usize,
        rng: &mut R,
    ) -> AcquisitionResult {
        if n_candidates == 0 {
            return Err(AcquisitionError::NoCandidates);
        }

        let mut indices: Vec<usize> = (0..n_candidates).collect();
        indices.shuffle(rng);
        Ok(indices.into_iter().take(num_arms).collect())
    }
}

impl Default for RandomAcquisition {
    fn default() -> Self {
        Self::new()
    }
}

pub struct ParetoAcquisition;

impl ParetoAcquisition {
    pub fn new() -> Self {
        Self
    }

    pub fn select<R: RngExt + ?Sized>(
        &self,
        center: &ArrayView2<f64>,
        width: &ArrayView2<f64>,
        num_arms: usize,
        rng: &mut R,
    ) -> AcquisitionResult {
        let (mu, se) = (center, width);
        let n_candidates = mu.nrows();
        let n_objectives = mu.ncols();

        if n_candidates == 0 {
            return Err(AcquisitionError::NoCandidates);
        }

        if num_arms == 0 {
            return Ok(Vec::new());
        }

        if mu.shape() != se.shape() {
            return Err(AcquisitionError::InvalidParameter(format!(
                "mu shape {:?} does not match se shape {:?}",
                mu.shape(),
                se.shape()
            )));
        }

        if n_objectives == 1 {
            let mu_1d = mu.column(0).to_owned();
            let sigma_1d = se.column(0).to_owned();
            return Self::arms_from_pareto_fronts_2d(
                &mu_1d.view(),
                &sigma_1d.view(),
                num_arms,
                rng,
            );
        }

        let objectives = Self::interleave_center_width(mu, se);
        let pareto_fronts = self.non_domin_sort(&objectives.view());

        let mut selected = Vec::with_capacity(num_arms);
        for front in pareto_fronts {
            if selected.len() >= num_arms {
                break;
            }

            let remaining = num_arms - selected.len();
            if front.len() <= remaining {
                selected.extend(front);
            } else {
                let mut front_indices = front;
                front_indices.shuffle(rng);
                selected.extend(front_indices.into_iter().take(remaining));
            }
        }

        Ok(selected)
    }

    fn interleave_center_width(mu: &ArrayView2<f64>, se: &ArrayView2<f64>) -> Array2<f64> {
        let n_candidates = mu.nrows();
        let n_objectives = mu.ncols();
        let mut objectives = Array2::zeros((n_candidates, n_objectives * 2));
        for j in 0..n_objectives {
            objectives.column_mut(2 * j).assign(&mu.column(j));
            objectives.column_mut(2 * j + 1).assign(&se.column(j));
        }
        objectives
    }

    fn non_domin_sort(&self, objectives: &ArrayView2<f64>) -> Vec<Vec<usize>> {
        if objectives.ncols() == 2 {
            return self.non_domin_sort_2d(objectives);
        }

        let n = objectives.nrows();
        let m = objectives.ncols();

        if n == 0 {
            return Vec::new();
        }

        let mut domination_count: Vec<usize> = vec![0; n];
        let mut dominated: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut fronts: Vec<Vec<usize>> = Vec::new();

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }

                let mut all_gte = true;
                let mut any_gt = false;
                for k in 0..m {
                    if objectives[[i, k]] < objectives[[j, k]] {
                        all_gte = false;
                        break;
                    }
                    if objectives[[i, k]] > objectives[[j, k]] {
                        any_gt = true;
                    }
                }

                if all_gte && any_gt {
                    dominated[i].push(j);
                } else if !all_gte {
                    let mut j_gte = true;
                    let mut j_gt = false;
                    for k in 0..m {
                        if objectives[[j, k]] < objectives[[i, k]] {
                            j_gte = false;
                            break;
                        }
                        if objectives[[j, k]] > objectives[[i, k]] {
                            j_gt = true;
                        }
                    }
                    if j_gte && j_gt {
                        domination_count[i] += 1;
                    }
                }
            }
        }

        let mut current_front: Vec<usize> = (0..n).filter(|&i| domination_count[i] == 0).collect();

        while !current_front.is_empty() {
            let mut next_front = Vec::new();
            for &i in &current_front {
                for &j in &dominated[i] {
                    domination_count[j] -= 1;
                    if domination_count[j] == 0 {
                        next_front.push(j);
                    }
                }
            }
            fronts.push(current_front);
            current_front = next_front;
        }

        fronts
    }

    fn non_domin_sort_2d(&self, objectives: &ArrayView2<f64>) -> Vec<Vec<usize>> {
        let n = objectives.nrows();
        if n == 0 {
            return Vec::new();
        }

        let mut remaining: Vec<usize> = (0..n).collect();
        let mut fronts: Vec<Vec<usize>> = Vec::new();

        while !remaining.is_empty() {
            remaining.sort_by(|&i, &j| {
                objectives[[j, 0]]
                    .total_cmp(&objectives[[i, 0]])
                    .then_with(|| objectives[[j, 1]].total_cmp(&objectives[[i, 1]]))
            });

            let mut front: Vec<usize> = Vec::new();
            let mut best_obj1 = f64::NEG_INFINITY;
            let mut last_obj0 = f64::NAN;
            let mut last_obj1 = f64::NAN;

            for &idx in &remaining {
                let obj0 = objectives[[idx, 0]];
                let obj1 = objectives[[idx, 1]];
                if obj1 > best_obj1 {
                    front.push(idx);
                    best_obj1 = obj1;
                    last_obj0 = obj0;
                    last_obj1 = obj1;
                } else if obj1 == best_obj1 && obj0 == last_obj0 && obj1 == last_obj1 {
                    front.push(idx);
                }
            }

            let mut in_front = vec![false; n];
            for &idx in &front {
                in_front[idx] = true;
            }
            remaining.retain(|&idx| !in_front[idx]);
            fronts.push(front);
        }

        fronts
    }

    fn arms_from_pareto_fronts_2d<R: RngExt + ?Sized>(
        mu: &ArrayView1<f64>,
        sigma: &ArrayView1<f64>,
        num_arms: usize,
        rng: &mut R,
    ) -> AcquisitionResult {
        let n = mu.len();
        if n == 0 {
            return Err(AcquisitionError::NoCandidates);
        }

        let num_arms = num_arms.min(n);
        let dummy_x = ndarray::Array2::<f64>::zeros((n, 1));
        let seed = rng.random::<u64>();
        crate::util::arms_from_pareto_fronts(&dummy_x.view(), mu, sigma, num_arms, seed)
            .map_err(|e| AcquisitionError::InvalidParameter(e.to_string()))
    }
}

impl Default for ParetoAcquisition {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::ChaCha8Rng;

    #[test]
    fn test_ucb_acquisition() {
        let ucb = UCBAcquisition::new(2.0);
        let upper = array![1.2, 2.4, 3.6, 4.8, 6.0];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = ucb.select(&upper.view(), None, 3, &mut rng).unwrap();
        assert_eq!(selected, vec![4, 3, 2]);
        assert_eq!(ucb.beta(), 2.0);
    }

    #[test]
    fn ucb_breaks_exact_ties_by_the_tiebreak_values() {
        let ucb = UCBAcquisition::new(1.0);
        let upper = array![1.0, 1.0, 1.0, 0.5];
        let latent = array![1.3, 1.9, 1.1, 9.0];
        for seed in 0..5 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let got = ucb.select(&upper.view(), Some(&latent.view()), 3, &mut rng).unwrap();
            assert_eq!(got, vec![1, 0, 2]);
        }
        let short = array![1.0];
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        assert!(ucb.select(&upper.view(), Some(&short.view()), 1, &mut rng).is_err());
    }

    #[test]
    fn test_thompson_acquisition() {
        let thompson = ThompsonAcquisition::new();
        let mu = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let sigma = array![0.1, 0.2, 0.3, 0.4, 0.5];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = thompson
            .select(&mu.view(), &sigma.view(), 3, &mut rng)
            .unwrap();

        assert_eq!(selected.len(), 3);
        assert!(selected.iter().all(|&i| i < 5));
    }

    #[test]
    fn test_random_acquisition() {
        let random = RandomAcquisition::new();

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = random.select(10, 3, &mut rng).unwrap();

        assert_eq!(selected.len(), 3);
        assert!(selected.iter().all(|&i| i < 10));
    }

    #[test]
    fn test_pareto_single_objective() {
        let pareto = ParetoAcquisition::new();
        let mu = array![[1.0], [2.0], [3.0], [4.0], [5.0]];
        let se = array![[0.1], [0.2], [0.3], [0.4], [0.5]];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = pareto.select(&mu.view(), &se.view(), 3, &mut rng).unwrap();

        assert_eq!(selected.len(), 3);
    }

    #[test]
    fn test_pareto_single_objective_uses_predictive_se_bug_md() {
        let pareto = ParetoAcquisition::new();
        let mu = array![[1.0], [1.0], [2.0]];
        let se = array![[0.01], [10.0], [1.5]];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = pareto.select(&mu.view(), &se.view(), 1, &mut rng).unwrap();

        assert_eq!(selected, vec![2]);
    }

    #[test]
    fn test_pareto_multi_objective() {
        let pareto = ParetoAcquisition::new();
        let mu = array![[1.0, 1.0], [2.0, 0.5], [0.5, 2.0], [1.5, 1.5], [3.0, 3.0]];
        let se = array![[0.1, 0.1], [0.1, 0.1], [0.1, 0.1], [0.1, 0.1], [0.1, 0.1]];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = pareto.select(&mu.view(), &se.view(), 3, &mut rng).unwrap();

        assert_eq!(selected.len(), 3);
        assert!(selected.contains(&4));
    }

    #[test]
    fn test_pareto_multi_objective_uses_predictive_se() {
        let pareto = ParetoAcquisition::new();

        let mu = array![[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]];
        let se = array![[0.01, 0.01], [10.0, 10.0], [0.5, 0.5]];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = pareto.select(&mu.view(), &se.view(), 1, &mut rng).unwrap();
        assert_eq!(selected, vec![1]);
    }

    #[test]
    fn test_pareto_multi_objective_interleaves_mu_se() {
        let mu = array![[1.0, 2.0], [3.0, 4.0]];
        let se = array![[0.1, 0.2], [0.3, 0.4]];
        let objectives = ParetoAcquisition::interleave_center_width(&mu.view(), &se.view());
        assert_eq!(
            objectives,
            array![[1.0, 0.1, 2.0, 0.2], [3.0, 0.3, 4.0, 0.4]]
        );
    }

    #[test]
    fn test_non_domin_sort_2d_three_fronts_golden() {
        let pareto = ParetoAcquisition::new();
        let objectives = array![[3.0, 1.0], [2.0, 2.0], [1.0, 3.0], [0.5, 0.5]];
        let fronts = pareto.non_domin_sort(&objectives.view());
        assert_eq!(fronts.len(), 2);
        assert_eq!(fronts[0], vec![0, 1, 2]);
        assert_eq!(fronts[1], vec![3]);
    }

    #[test]
    fn test_non_domin_sort_2d_with_ties() {
        let pareto = ParetoAcquisition::new();

        let objectives = array![[2.0, 2.0], [2.0, 2.0], [1.0, 1.0], [0.0, 3.0]];
        let fronts = pareto.non_domin_sort(&objectives.view());
        assert!(!fronts.is_empty());
        assert!(fronts[0].contains(&0));
        assert!(fronts[0].contains(&1));
        assert!(fronts[0].contains(&3));
    }

    #[test]
    fn test_ucb_empty() {
        let ucb = UCBAcquisition::new(2.0);
        let upper = array![];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let result = ucb.select(&upper.view(), None, 3, &mut rng);

        assert!(matches!(result, Err(AcquisitionError::NoCandidates)));
    }

    #[test]
    fn test_ucb_zero_arms() {
        let ucb = UCBAcquisition::new(2.0);
        let upper = array![1.0, 2.0, 3.0];

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let selected = ucb.select(&upper.view(), None, 0, &mut rng).unwrap();

        assert!(selected.is_empty());
    }
}
