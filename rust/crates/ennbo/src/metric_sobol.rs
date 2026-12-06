pub const MIN_DEPENDENCE_ROWS: usize = 100;
pub const DEPENDENCE_Z: f64 = 3.0;

fn between_share(count: &[f64], total: &[f64], ss_tot: f64, n: usize, b: usize) -> f64 {
    let mut ss_between = 0.0;
    for (c, t) in count.iter().zip(total.iter()) {
        ss_between += t * t / c.max(1.0);
    }
    let ms_within = (ss_tot - ss_between) / (n - b) as f64;
    (ss_between - (b - 1) as f64 * ms_within).max(0.0) / ss_tot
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
    let mut cols = vec![0.0; n * d];
    for (i, row) in x.chunks_exact(d).take(n).enumerate() {
        for (dim, &v) in row.iter().enumerate() {
            cols[dim * n + i] = v;
        }
    }
    let mut keyed: Vec<(f64, usize)> = Vec::with_capacity(n);
    let mut count = vec![0.0; b];
    let mut total = vec![0.0; b];
    for dim in 0..d {
        keyed.clear();
        keyed.extend(cols[dim * n..(dim + 1) * n].iter().copied().zip(0..));
        rank_cells(&mut keyed, (0, b), b, n);
        count.fill(0.0);
        total.fill(0.0);
        for cell in 0..b {
            let (lo, hi) = (cell_start(cell, b, n), cell_start(cell + 1, b, n));
            count[cell] = (hi - lo) as f64;
            total[cell] = keyed[lo..hi].iter().map(|&(_, i)| yc[i]).sum();
        }
        out[dim] = between_share(&count, &total, ss_tot, n, b);
    }
    out
}

fn cell_start(cell: usize, b: usize, n: usize) -> usize {
    (cell * n).div_ceil(b)
}

fn rank_cells(keyed: &mut [(f64, usize)], cells: (usize, usize), b: usize, n: usize) {
    let (c0, c1) = cells;
    if c1 - c0 <= 1 {
        return;
    }
    let mid = (c0 + c1) / 2;
    let split = cell_start(mid, b, n) - cell_start(c0, b, n);
    if split > 0 && split < keyed.len() {
        keyed.select_nth_unstable_by(split, |p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
    }
    let (left, right) = keyed.split_at_mut(split);
    rank_cells(left, (c0, mid), b, n);
    rank_cells(right, (mid, c1), b, n);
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
    between_share(&count, &total, ss_tot, n, b)
}

pub fn group_cell_count(x: &[f64], n: usize, d: usize, group: &[usize]) -> usize {
    cells_of_group(x, n, d, group).1
}
