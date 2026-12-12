use ndarray::ArrayView2;

use crate::error::BpannError;
use crate::lsm::gram_cols::{rows_within_cutoffs, rows_within_narrow, transpose, upper_bounds, BoundScan, Narrow};
use crate::lsm::route::copy_query_row;
use crate::lsm::topk::TopK;

pub(super) const KTH_SAMPLE_ROWS: usize = 256;
const FIRST_CHUNK_ROWS: usize = 256;

pub(super) fn kth_sampled_bound(sample: &mut [f64], k: usize) -> f64 {
    if sample.len() < k {
        return f64::INFINITY;
    }
    let (_, kth, _) = sample.select_nth_unstable_by(k - 1, f64::total_cmp);
    *kth
}

pub(super) fn offer_candidates(
    q_slice: &[f64],
    (candidates, mut cutoff): (&[(u32, f64)], f64),
    top: &mut TopK,
    offer_row: &mut impl FnMut(usize, &[f64], &mut TopK) -> Result<(), BpannError>,
) -> Result<(), BpannError> {
    cutoff = cutoff.min(top.limit());
    for &(off, lb) in candidates {
        if lb > cutoff {
            continue;
        }
        offer_row(off as usize, q_slice, top)?;
        cutoff = cutoff.min(top.limit());
    }
    Ok(())
}

pub(super) fn score_cols_block(
    (queries, q0, qn): (&ArrayView2<f64>, usize, usize),
    (qs, nq): (&[f64], &[f64]),
    (scan, narrow): (&BoundScan<'_>, Option<&Narrow>),
    (scratch, tops): (&mut ColsScratch, &mut [TopK]),
    offer_row: &mut impl FnMut(usize, &[f64], &mut TopK) -> Result<(), BpannError>,
) -> Result<(), BpannError> {
    let d = scan.d;
    scratch.cutoffs.clear();
    let ns = scratch.sample_norms.len();
    scratch.sample_gram.resize(qn * ns, 0.0);
    if ns > 0 {
        let sample = BoundScan { xt: &scratch.sample_xt, nx: &scratch.sample_norms, hx: &[], nr: ns, d, eps: scan.eps };
        upper_bounds(&sample, &qs[..qn * d], &nq[..qn], &mut scratch.sample_gram);
    }
    for t in 0..qn {
        let top = &tops[q0 + t];
        let mut cut = top.limit();
        if top.k > 0 && ns >= top.k {
            scratch.sample.clear();
            scratch.sample.extend(scratch.sample_gram[t * ns..(t + 1) * ns].iter().copied().filter(|ub| !ub.is_nan()));
            cut = cut.min(kth_sampled_bound(&mut scratch.sample, top.k));
        }
        scratch.cutoffs.push(cut);
    }
    let mut start = 0;
    let k = tops.get(q0).map_or(1, |t| t.k);
    let mut len = FIRST_CHUNK_ROWS.max(4 * k).next_multiple_of(16);
    while start < scan.nr {
        let end = (start + len).min(scan.nr);
        for c in &mut scratch.candidates[..qn] {
            c.clear();
        }
        let args = (&qs[..qn * d], &nq[..qn], scratch.cutoffs.as_slice());
        match narrow {
            Some(nw) => rows_within_narrow(scan, nw, start..end, args, &mut scratch.candidates[..qn]),
            None => rows_within_cutoffs(scan, start..end, args, &mut scratch.candidates[..qn]),
        }
        for t in 0..qn {
            let q_slice = copy_query_row(queries.row(q0 + t), &mut scratch.q_row);
            let top = &mut tops[q0 + t];
            let cands = &mut scratch.candidates[t];
            if cands.len() > top.k && top.k > 0 {
                cands.select_nth_unstable_by(top.k - 1, |a, b| a.1.total_cmp(&b.1));
            }
            offer_candidates(q_slice, (&scratch.candidates[t], scratch.cutoffs[t]), top, offer_row)?;
            scratch.cutoffs[t] = scratch.cutoffs[t].min(top.limit());
        }
        start = end;
        len *= 2;
    }
    Ok(())
}

impl ColsScratch {
    pub(super) fn new((x, norms): (&[f64], &[f64]), (nr, d): (usize, usize), q_block: usize, k: usize) -> Self {
        let step = (nr / KTH_SAMPLE_ROWS.max(16 * k)).max(1);
        let rows: Vec<usize> = (0..nr).step_by(step).collect();
        let xs: Vec<f64> = rows.iter().flat_map(|&r| x[r * d..(r + 1) * d].iter().copied()).collect();
        Self {
            sample: Vec::new(),
            sample_xt: transpose(&xs, rows.len(), d),
            sample_norms: rows.iter().map(|&r| norms[r]).collect(),
            sample_gram: Vec::new(),
            cutoffs: Vec::new(),
            candidates: vec![Vec::new(); q_block],
            q_row: vec![0.0; d],
        }
    }
}

pub(super) struct ColsScratch {
    sample: Vec<f64>,
    sample_xt: Vec<f64>,
    sample_norms: Vec<f64>,
    sample_gram: Vec<f64>,
    cutoffs: Vec<f64>,
    candidates: Vec<Vec<(u32, f64)>>,
    q_row: Vec<f64>,
}
