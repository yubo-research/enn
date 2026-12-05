use crate::error::BpannError;
use crate::lsm::leaf::{RowBatch, TopK};
use crate::mmap_store::MmapColumnStore;

#[inline]
fn exact_sq_l2(a: &[f64], b: &[f64], scale_x: bool, x_scale: &[f64]) -> f64 {
    let mut dist = 0.0f64;
    if scale_x {
        for ((&ai, &bi), &s) in a.iter().zip(b.iter()).zip(x_scale.iter()) {
            let delta = ai / s - bi / s;
            dist += delta * delta;
        }
    } else {
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            let delta = ai - bi;
            dist += delta * delta;
        }
    }
    dist.max(0.0)
}

pub(crate) fn score_l0(l0: &RowBatch, query: &[f64], scale_x: bool, x_scale: &[f64], top: &mut TopK) {
    for i in 0..l0.len() {
        let dist = exact_sq_l2(query, l0.x_row(i), scale_x, x_scale);
        if dist <= top.limit() {
            top.offer(l0.ids[i], dist, l0.y_row(i));
        }
    }
}

pub(crate) fn is_exact_self(
    train_x: &MmapColumnStore,
    row_id: u32,
    query: &[f64],
    scale_x: bool,
    x_scale: &[f64],
) -> Result<bool, BpannError> {
    let rx = train_x.mmap_row_slice(row_id as usize)?;
    let d2 = crate::distance::row_sq_l2(
        ndarray::ArrayView1::from(query),
        ndarray::ArrayView1::from(rx),
        scale_x,
        ndarray::ArrayView1::from(x_scale),
    );
    Ok(d2 <= 1e-15)
}

pub(crate) fn score_rows(
    (train_x, train_y): (&MmapColumnStore, &MmapColumnStore),
    rows: std::ops::Range<usize>,
    query: &[f64],
    (scale_x, x_scale): (bool, &[f64]),
    top: &mut TopK,
) -> Result<(), BpannError> {
    for row in rows {
        let x = train_x.mmap_row_slice(row)?;
        let dist = exact_sq_l2(query, x, scale_x, x_scale);
        if dist <= top.limit() {
            let y = train_y.mmap_row_slice(row)?;
            top.offer(row as u32, dist, y);
        }
    }
    Ok(())
}
