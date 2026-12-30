pub const MIN_DEPENDENCE_ROWS: usize = 100;
pub const DEPENDENCE_Z: f64 = 3.0;

fn between_share(count: &[f64], total: &[f64], ss_tot: f64, n: usize) -> f64 {
    let b = count.iter().filter(|&&c| c > 0.0).count();
    if b < 2 || n <= b {
        return 0.0;
    }
    let mut ss_between = 0.0;
    for (c, t) in count.iter().zip(total.iter()) {
        ss_between += t * t / c.max(1.0);
    }
    let ms_within = (ss_tot - ss_between) / (n - b) as f64;
    (ss_between - (b - 1) as f64 * ms_within).max(0.0) / ss_tot
}

pub(crate) const SOBOL_STRIP: usize = 64;
const SOBOL_BUCKETS: usize = 256;

#[inline]
fn sortable_f64(v: f64) -> u64 {
    let b = v.to_bits();
    let mask = ((b as i64) >> 63) as u64;
    b ^ (mask | (1u64 << 63))
}

fn col_bounds(col: &[f64]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in col {
        if !v.is_finite() {
            return None;
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    let span = hi - lo;
    (span.is_finite() && span > 0.0).then_some((lo, span))
}

#[inline]
fn cell_of_pos(pos: usize, b: usize, n: usize) -> usize {
    let c = (pos * b) / n;
    if c + 1 < b && pos >= cell_start(c + 1, b, n) {
        c + 1
    } else if c > 0 && pos < cell_start(c, b, n) {
        c - 1
    } else {
        c
    }
}

fn partition_dim_bucketed(
    col: &[f64],
    yc: &[f64],
    b: usize,
    (keyed, b_idx): (&mut Vec<(u64, usize)>, &mut [u8]),
    total: &mut [f64],
) {
    let n = col.len();
    let Some((lo, span)) = (n >= SOBOL_BUCKETS).then(|| col_bounds(col)).flatten() else {
        keyed.clear();
        keyed.extend(col.iter().map(|&v| sortable_f64(v)).zip(0..));
        rank_cells(keyed, (0, b), b, n);
        for (cell, slot) in total.iter_mut().enumerate().take(b) {
            let (s, e) = (cell_start(cell, b, n), cell_start(cell + 1, b, n));
            *slot = keyed[s..e].iter().map(|&(_, i)| yc[i]).sum();
        }
        return;
    };
    let scale = (SOBOL_BUCKETS - 1) as f64 / span;
    let mut counts = [0usize; SOBOL_BUCKETS];
    for (slot, &v) in b_idx.iter_mut().zip(col) {
        let bk = (((v - lo) * scale) as usize).min(SOBOL_BUCKETS - 1);
        *slot = bk as u8;
        counts[bk] += 1;
    }
    let mut starts = [0usize; SOBOL_BUCKETS + 1];
    for bk in 0..SOBOL_BUCKETS {
        starts[bk + 1] = starts[bk] + counts[bk];
    }
    let mut cursors = [0usize; SOBOL_BUCKETS];
    cursors.copy_from_slice(&starts[..SOBOL_BUCKETS]);
    keyed.resize(n, (0, 0));
    for (i, &bk) in b_idx.iter().enumerate() {
        let pos = cursors[bk as usize];
        cursors[bk as usize] = pos + 1;
        keyed[pos] = (sortable_f64(col[i]), i);
    }
    total.fill(0.0);
    for bk in 0..SOBOL_BUCKETS {
        let (s, e) = (starts[bk], starts[bk + 1]);
        if s == e {
            continue;
        }
        let c0 = cell_of_pos(s, b, n);
        let c1 = cell_of_pos(e - 1, b, n);
        if c0 == c1 {
            total[c0] += keyed[s..e].iter().map(|&(_, i)| yc[i]).sum::<f64>();
            continue;
        }
        rank_cells_offset(&mut keyed[s..e], s, (c0, c1 + 1), b, n);
        for (cell, slot) in total.iter_mut().enumerate().take(c1 + 1).skip(c0) {
            let lo_c = cell_start(cell, b, n).max(s);
            let hi_c = cell_start(cell + 1, b, n).min(e);
            *slot += keyed[lo_c..hi_c].iter().map(|&(_, i)| yc[i]).sum::<f64>();
        }
    }
}

fn rank_bins(col: &[f64], b: usize) -> Vec<usize> {
    let n = col.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| col[i].total_cmp(&col[j]));
    let mut bin = vec![0usize; n];
    let mut lo = 0;
    while lo < n {
        let mut hi = lo + 1;
        while hi < n && col[order[hi]].total_cmp(&col[order[lo]]).is_eq() {
            hi += 1;
        }
        let cell = (lo + hi - 1) * b / (2 * n);
        for &i in &order[lo..hi] {
            bin[i] = cell;
        }
        lo = hi;
    }
    bin
}

pub fn sobol_index(x: &[f64], n: usize, d: usize, y: &[f64], num_bins: Option<usize>) -> Vec<f64> {
    let b = num_bins.unwrap_or_else(|| (n as f64).sqrt().floor().max(2.0) as usize);
    let mean = y.iter().sum::<f64>() / n as f64;
    let yc: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let ss_tot = yc.iter().map(|v| v * v).sum::<f64>();
    if n < 2 * b || ss_tot <= 0.0 {
        return vec![0.0; d];
    }
    let mut out = vec![0.0; d];
    let strip = SOBOL_STRIP.min(d.max(1));
    let mut cols = vec![0.0; n * strip];
    let mut keyed: Vec<(u64, usize)> = Vec::with_capacity(n);
    let mut b_idx = vec![0u8; n];
    let count: Vec<f64> = (0..b)
        .map(|cell| (cell_start(cell + 1, b, n) - cell_start(cell, b, n)) as f64)
        .collect();
    let mut total = vec![0.0; b];
    for dim0 in (0..d).step_by(strip) {
        let width = (d - dim0).min(strip);
        for (i, row) in x.chunks_exact(d).take(n).enumerate() {
            for (k, &v) in row[dim0..dim0 + width].iter().enumerate() {
                cols[k * n + i] = v;
            }
        }
        for k in 0..width {
            let col = &cols[k * n..(k + 1) * n];
            partition_dim_bucketed(col, &yc, b, (&mut keyed, &mut b_idx), &mut total);
            out[dim0 + k] = if ties_straddle_cells(&keyed, b, n) {
                midrank_share(col, &yc, b, ss_tot)
            } else {
                between_share(&count, &total, ss_tot, n)
            };
        }
    }
    out
}

fn ties_straddle_cells(keyed: &[(u64, usize)], b: usize, n: usize) -> bool {
    let bounds = |cell: usize| {
        let cell_keys = keyed[cell_start(cell, b, n)..cell_start(cell + 1, b, n)].iter();
        cell_keys.fold((u64::MAX, 0u64), |(lo, hi), &(key, _)| (lo.min(key), hi.max(key)))
    };
    let mut prev_hi = bounds(0).1;
    for cell in 1..b {
        let (lo, hi) = bounds(cell);
        if lo == prev_hi {
            return true;
        }
        prev_hi = hi;
    }
    false
}

fn midrank_share(col: &[f64], yc: &[f64], b: usize, ss_tot: f64) -> f64 {
    let bins = rank_bins(col, b);
    let mut count = vec![0.0; b];
    let mut total = vec![0.0; b];
    for (&bin, &v) in bins.iter().zip(yc) {
        count[bin] += 1.0;
        total[bin] += v;
    }
    between_share(&count, &total, ss_tot, col.len())
}

fn cell_start(cell: usize, b: usize, n: usize) -> usize {
    (cell * n).div_ceil(b)
}

fn rank_cells(keyed: &mut [(u64, usize)], cells: (usize, usize), b: usize, n: usize) {
    rank_cells_offset(keyed, cell_start(cells.0, b, n), cells, b, n);
}

fn rank_cells_offset(
    keyed: &mut [(u64, usize)],
    base: usize,
    cells: (usize, usize),
    b: usize,
    n: usize,
) {
    let (c0, c1) = cells;
    if c1 - c0 <= 1 {
        return;
    }
    let mid = (c0 + c1) / 2;
    let cut = cell_start(mid, b, n);
    let split = cut.saturating_sub(base).min(keyed.len());
    if split > 0 && split < keyed.len() {
        keyed.select_nth_unstable(split);
    }
    let (left, right) = keyed.split_at_mut(split);
    rank_cells_offset(left, base, (c0, mid), b, n);
    rank_cells_offset(right, base + split, (mid, c1), b, n);
}

pub fn null_sd(n: usize, num_cells: Option<usize>) -> f64 {
    if n < 3 {
        return f64::INFINITY;
    }
    let b = num_cells.unwrap_or_else(|| (n as f64).sqrt().floor().max(2.0) as usize);
    (2.0 * (b - 1) as f64).sqrt() / n as f64
}

fn cells_of_group(x: &[f64], n: usize, d: usize, group: &[usize]) -> (Vec<usize>, usize) {
    let g = group.len();
    let mut rows: Vec<(Vec<u64>, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let bits: Vec<u64> = group.iter().map(|&j| x[i * d + j].to_bits()).collect();
        rows.push((bits, i));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut ids = vec![0usize; n];
    let mut b = 0usize;
    let mut prev: Option<&Vec<u64>> = None;
    for (bits, i) in &rows {
        if prev != Some(bits) {
            if prev.is_some() {
                b += 1;
            }
            prev = Some(bits);
        }
        ids[*i] = b;
    }
    let n_cells = if n == 0 { 0 } else { b + 1 };
    let _ = g;
    (ids, n_cells)
}

pub fn group_sobol_index(x: &[f64], n: usize, d: usize, group: &[usize], y: &[f64]) -> f64 {
    let (cells, b) = cells_of_group(x, n, d, group);
    let mean = y.iter().sum::<f64>() / n.max(1) as f64;
    let yc: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let ss_tot = yc.iter().map(|v| v * v).sum::<f64>();
    if b < 2 || n < 2 * b || ss_tot <= 0.0 {
        return 0.0;
    }
    let mut count = vec![0.0; b];
    let mut total = vec![0.0; b];
    for i in 0..n {
        count[cells[i]] += 1.0;
        total[cells[i]] += yc[i];
    }
    between_share(&count, &total, ss_tot, n)
}

pub fn group_cell_count(x: &[f64], n: usize, d: usize, group: &[usize]) -> usize {
    cells_of_group(x, n, d, group).1
}

#[cfg(test)]
mod tests {
    use super::{midrank_share, sobol_index};

    // Straightforward per-column midrank binning: the semantics the fast path must match.
    fn reference_sobol(x: &[f64], n: usize, d: usize, y: &[f64]) -> Vec<f64> {
        let b = (n as f64).sqrt().floor().max(2.0) as usize;
        let mean = y.iter().sum::<f64>() / n as f64;
        let yc: Vec<f64> = y.iter().map(|v| v - mean).collect();
        let ss_tot: f64 = yc.iter().map(|v| v * v).sum();
        (0..d)
            .map(|dim| {
                let col: Vec<f64> = (0..n).map(|i| x[i * d + dim]).collect();
                midrank_share(&col, &yc, b, ss_tot)
            })
            .collect()
    }

    #[test]
    fn bucketed_sobol_matches_reference_across_distributions() {
        let (n, d) = (400, 7);
        let mut x = vec![0.0; n * d];
        let mut y = vec![0.0; n];
        let mut st = 123u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        for i in 0..n {
            x[i * d] = next();
            x[i * d + 1] = -10.0 * next();
            x[i * d + 2] = (i % 5) as f64;
            x[i * d + 3] = 7.0;
            x[i * d + 4] = if i == 17 { 1e100 } else { next() };
            x[i * d + 5] = if i == 5 { f64::NAN } else if i == 9 { f64::INFINITY } else { next() };
            x[i * d + 6] = if i == 0 { -1e308 } else if i == 1 { 1e308 } else { next() };
            y[i] = (6.0 * x[i * d]).sin() + 0.3 * x[i * d + 2];
        }
        let fast = sobol_index(&x, n, d, &y, None);
        let exact = reference_sobol(&x, n, d, &y);
        for dim in 0..d {
            assert!((fast[dim] - exact[dim]).abs() <= 1e-13, "dim {dim}: {} vs {}", fast[dim], exact[dim]);
        }
    }
}

#[cfg(test)]
mod row_order_tests {
    use super::sobol_index;
    use crate::metric_weights::dependence_weights;

    fn xorshift(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    // Issue #53: dim 0 weakly informative, dim 1 a 90%-zero flag independent of y,
    // and y trends with row index.
    fn trending_rows_with_flag(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut u = xorshift(7);
        let (mut x, mut y) = (vec![0.0; 2 * n], vec![0.0; n]);
        for i in 0..n {
            x[2 * i] = u() - 0.5;
            x[2 * i + 1] = if u() < 0.9 { 0.0 } else { 1.0 };
            y[i] = 0.3 * x[2 * i] + i as f64 / n as f64 + 0.1 * (u() - 0.5);
        }
        (x, y)
    }

    fn permuted(x: &[f64], y: &[f64], perm: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let xp = perm
            .iter()
            .flat_map(|&i| [x[2 * i], x[2 * i + 1]])
            .collect();
        (xp, perm.iter().map(|&i| y[i]).collect())
    }

    fn shuffled_order(n: usize) -> Vec<usize> {
        let mut u = xorshift(11);
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, (u() * (i + 1) as f64) as usize);
        }
        perm
    }

    #[test]
    fn tied_values_do_not_pick_up_a_row_order_trend() {
        let n = 1000;
        let (x, y) = trending_rows_with_flag(n);
        let reversed: Vec<usize> = (0..n).rev().collect();
        let base = sobol_index(&x, n, 2, &y, None);
        assert!(base[1] < 0.02, "flag index {} should be ~0", base[1]);
        for perm in [reversed, shuffled_order(n)] {
            let (xp, yp) = permuted(&x, &y, &perm);
            let s = sobol_index(&xp, n, 2, &yp, None);
            for (a, b) in base.iter().zip(&s) {
                assert!(
                    (a - b).abs() < 1e-9,
                    "order changed index: {base:?} vs {s:?}"
                );
            }
        }
        let w = dependence_weights(&x, n, 2, &y, 1, &[], 1e-6).unwrap();
        assert!(w[1] < 1e-2 * w[0], "flag weight {w:?}");
    }
}
