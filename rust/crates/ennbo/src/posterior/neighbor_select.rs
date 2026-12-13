use ndarray::{Array2, ArrayView2};

use crate::error::ENNError;

pub(crate) const SELF_DIST_EPS: f64 = 1e-15;

pub(crate) type Candidate = (f64, usize);

pub(crate) fn neighbor_search_k(
    pool_size: usize,
    k: usize,
    exclude_nearest: bool,
) -> Result<usize, ENNError> {
    if exclude_nearest && pool_size <= 1 {
        return Err(ENNError::InvalidParameter(format!(
            "exclude_nearest=True requires at least 2 observations, got {pool_size}"
        )));
    }
    Ok((k + usize::from(exclude_nearest)).min(pool_size))
}

pub(crate) fn candidates_from_search(
    dist2s: &ArrayView2<f64>,
    idx: &ArrayView2<i64>,
) -> Vec<Vec<Candidate>> {
    dist2s
        .rows()
        .into_iter()
        .zip(idx.rows())
        .map(|(d_row, i_row)| {
            d_row
                .iter()
                .zip(i_row.iter())
                .filter(|&(_, &i)| i >= 0)
                .map(|(&d, &i)| (d, i as usize))
                .collect()
        })
        .collect()
}

pub(crate) struct SelectedNeighbors {
    pub dist2s: Array2<f64>,
    pub idx: Vec<Vec<usize>>,
}

impl SelectedNeighbors {
    pub fn width(&self) -> usize {
        self.dist2s.ncols()
    }

    pub fn idx_padded(&self) -> Array2<i64> {
        idx_nested_to_array2(&self.idx)
    }
}

fn select_row(mut row: Vec<Candidate>, k: usize, exclude_self: bool) -> Vec<Candidate> {
    row.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let is_self = row
        .first()
        .is_some_and(|&(d, _)| d.is_finite() && d <= SELF_DIST_EPS);
    let skip = usize::from(exclude_self && is_self);
    row.into_iter().skip(skip).take(k).collect()
}

pub(crate) fn select_neighbors(
    candidates: Vec<Vec<Candidate>>,
    k: usize,
    exclude_self: bool,
) -> SelectedNeighbors {
    let rows: Vec<Vec<Candidate>> = candidates
        .into_iter()
        .map(|row| select_row(row, k, exclude_self))
        .collect();
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut dist2s = Array2::from_elem((rows.len(), width), f64::INFINITY);
    let mut idx = Vec::with_capacity(rows.len());
    for (r, row) in rows.iter().enumerate() {
        for (c, &(d, _)) in row.iter().enumerate() {
            dist2s[[r, c]] = d;
        }
        idx.push(row.iter().map(|&(_, i)| i).collect());
    }
    SelectedNeighbors { dist2s, idx }
}

pub fn idx_nested_to_array2(idx: &[Vec<usize>]) -> Array2<i64> {
    let width = idx.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = Array2::from_elem((idx.len(), width), -1i64);
    for (i, row) in idx.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            out[[i, j]] = v as i64;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn search_k_adds_one_when_excluding_and_caps_at_pool() {
        assert_eq!(neighbor_search_k(100, 5, false).unwrap(), 5);
        assert_eq!(neighbor_search_k(100, 5, true).unwrap(), 6);
        assert_eq!(neighbor_search_k(3, 10, true).unwrap(), 3);
        assert_eq!(neighbor_search_k(0, 10, false).unwrap(), 0);
        let err = neighbor_search_k(1, 3, true).unwrap_err().to_string();
        assert!(err.contains("exclude_nearest=True requires at least 2 observations, got 1"));
    }

    #[test]
    fn rows_keep_their_own_counts_and_padding_is_infinite() {
        let rows = vec![vec![(0.0, 0), (1.0, 1), (4.0, 2)], vec![(0.25, 0), (0.25, 1), (2.25, 2)]];
        let sel = select_neighbors(rows, 10, true);
        assert_eq!(sel.width(), 3);
        assert_eq!(sel.idx, vec![vec![1, 2], vec![0, 1, 2]]);
        assert!(sel.dist2s[[0, 2]].is_infinite());
        assert_eq!(sel.idx_padded(), array![[1, 2, -1], [0, 1, 2]]);
    }

    #[test]
    fn selection_sorts_truncates_and_keeps_non_self_nearest() {
        let rows = vec![vec![(4.0, 7), (1.0, 3), (2.0, 5)]];
        let sel = select_neighbors(rows, 2, true);
        assert_eq!(sel.idx, vec![vec![3, 5]]);
        assert_eq!(sel.dist2s, array![[1.0, 2.0]]);
    }

    #[test]
    fn candidates_from_search_drops_sentinels() {
        let d = array![[0.0, 1.0, f64::INFINITY]];
        let i = array![[4i64, 2, -1]];
        assert_eq!(candidates_from_search(&d.view(), &i.view()), vec![vec![(0.0, 4), (1.0, 2)]]);
        assert_eq!(idx_nested_to_array2(&[]).dim(), (0, 0));
    }
}
