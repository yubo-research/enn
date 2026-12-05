use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::leaf::RowBatch;
use crate::lsm::topk::TopK;
use crate::mmap_store::MmapColumnStore;

pub(crate) fn score_l0(l0: &RowBatch, query: &[f64], metric: &ScaledMetric, top: &mut TopK) {
    for i in 0..l0.len() {
        let dist = metric.sq_dist(query, l0.x_row(i));
        if dist <= top.limit() {
            top.offer(l0.ids[i], dist, l0.y_row(i));
        }
    }
}

pub(crate) fn own_row_position(
    train_x: &MmapColumnStore,
    candidates: &[(u32, f64, Vec<f64>)],
    query: &[f64],
    metric: &ScaledMetric,
) -> Result<Option<usize>, BpannError> {
    let mut within_eps = None;
    for (pos, (row_id, _, _)) in candidates.iter().enumerate() {
        let rx = train_x.mmap_row_slice(*row_id as usize)?;
        if rx == query {
            return Ok(Some(pos));
        }
        if within_eps.is_none() && metric.is_same_point(query, rx) {
            within_eps = Some(pos);
        }
    }
    Ok(within_eps)
}

pub(crate) fn score_rows(
    (train_x, train_y): (&MmapColumnStore, &MmapColumnStore),
    rows: std::ops::Range<usize>,
    query: &[f64],
    metric: &ScaledMetric,
    top: &mut TopK,
) -> Result<(), BpannError> {
    for row in rows {
        let x = train_x.mmap_row_slice(row)?;
        let dist = metric.sq_dist(query, x);
        if dist <= top.limit() {
            let y = train_y.mmap_row_slice(row)?;
            top.offer(row as u32, dist, y);
        }
    }
    Ok(())
}
