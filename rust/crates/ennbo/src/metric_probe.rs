use rand::rngs::StdRng;
use rand::SeedableRng;

pub const MAX_PROBE_ROWS: usize = 1000;
const PROBE_SEED: u64 = 0;

pub fn probe_rows(n: usize) -> Vec<usize> {
    if n <= MAX_PROBE_ROWS {
        return (0..n).collect();
    }
    let mut rng = StdRng::seed_from_u64(PROBE_SEED);
    let mut rows = rand::seq::index::sample(&mut rng, n, MAX_PROBE_ROWS).into_vec();
    rows.sort_unstable();
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_is_a_probe_up_to_the_cap() {
        assert_eq!(probe_rows(5), vec![0, 1, 2, 3, 4]);
        assert_eq!(probe_rows(MAX_PROBE_ROWS).len(), MAX_PROBE_ROWS);
    }

    #[test]
    fn probes_above_the_cap_are_distinct_sorted_and_repeatable() {
        let n = 10 * MAX_PROBE_ROWS;
        let rows = probe_rows(n);
        assert_eq!(rows.len(), MAX_PROBE_ROWS);
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        assert!(rows.iter().all(|&r| r < n));
        assert_eq!(rows, probe_rows(n));
    }
}
