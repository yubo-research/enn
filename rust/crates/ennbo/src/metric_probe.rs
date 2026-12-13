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

pub(crate) fn by_distance_then_row(p: &(f64, usize), q: &(f64, usize)) -> std::cmp::Ordering {
    p.0.total_cmp(&q.0).then(p.1.cmp(&q.1))
}

pub(crate) fn nearest_others(
    n: usize,
    dist_to: impl Fn(usize) -> f64,
    i: usize,
    k: usize,
    buf: &mut Vec<(f64, usize)>,
) -> &mut [(f64, usize)] {
    buf.clear();
    for r in 0..n {
        if r != i {
            buf.push((dist_to(r), r));
        }
    }
    buf.select_nth_unstable_by(k - 1, by_distance_then_row);
    &mut buf[..k]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_others_skips_the_row_itself_and_breaks_ties_by_row() {
        let mut buf = Vec::new();
        let near = nearest_others(5, |r| [0.0, 2.0, 1.0, 1.0, 5.0][r], 0, 2, &mut buf);
        near.sort_by(by_distance_then_row);
        assert_eq!(near, &[(1.0, 2), (1.0, 3)]);
    }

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
