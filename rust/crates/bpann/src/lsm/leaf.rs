use crate::lsm::quant;
pub use crate::lsm::leaf_score::score_leaf;
pub use crate::lsm::row_batch::RowBatch;

pub const PAGE_SIZE: usize = crate::page::FORMAT_PAGE_BYTES;
const MIN_LEAF_ROWS: usize = 64;
const MIN_WIDE_LEAF_ROWS: usize = 16;
const TARGET_MAX_LEAF_BYTES: usize = 44 * 1024;
pub(crate) const F32_HALF_MIN_DIM: usize = 257;
const STACK_DIM: usize = 1024;

pub(crate) struct DimBuf {
    stack: [f64; STACK_DIM],
    heap: Vec<f64>,
    len: usize,
}

impl DimBuf {
    pub(crate) fn filled(len: usize, val: f64) -> Self {
        if len <= STACK_DIM {
            Self {
                stack: [val; STACK_DIM],
                heap: Vec::new(),
                len,
            }
        } else {
            Self {
                stack: [0.0; STACK_DIM],
                heap: vec![val; len],
                len,
            }
        }
    }

    pub(crate) fn as_mut(&mut self) -> &mut [f64] {
        if self.len <= STACK_DIM {
            &mut self.stack[..self.len]
        } else {
            &mut self.heap
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafLayout {
    pub num_dim: usize,
    pub num_metrics: usize,
    pub inline_y: bool,
    pub f32_half: bool,
    pub header_bytes: usize,
    pub row_bytes: usize,
    pub page_bytes: usize,
    pub capacity: usize,
}

impl LeafLayout {
    pub const fn uses_f32_half(num_dim: usize) -> bool {
        num_dim >= F32_HALF_MIN_DIM
    }

    pub const fn head_payload_bytes(num_dim: usize) -> usize {
        if Self::uses_f32_half(num_dim) {
            12 * num_dim
        } else {
            16 * num_dim
        }
    }

    #[inline(always)]
    pub(crate) fn read_half_from_payload(payload: &[u8], num_dim: usize, j: usize) -> f64 {
        if Self::uses_f32_half(num_dim) {
            let off = num_dim * 8 + j * 4;
            f64::from(f32::from_le_bytes(payload[off..off + 4].try_into().unwrap()))
        } else {
            let off = (num_dim + j) * 8;
            f64::from_le_bytes(payload[off..off + 8].try_into().unwrap())
        }
    }

    pub fn new(num_dim: usize, num_metrics: usize) -> Self {
        let f32_half = Self::uses_f32_half(num_dim);
        let header_bytes = 4 + Self::head_payload_bytes(num_dim);
        let row_with_y = 4 + 2 * num_dim + 8 * num_metrics;
        let inline_y = num_metrics > 0;
        let row_bytes = if inline_y {
            row_with_y
        } else {
            4 + 2 * num_dim
        };
        let target_rows = if header_bytes + MIN_LEAF_ROWS * row_bytes <= TARGET_MAX_LEAF_BYTES {
            MIN_LEAF_ROWS
        } else {
            let fit = TARGET_MAX_LEAF_BYTES.saturating_sub(header_bytes) / row_bytes;
            fit.clamp(MIN_WIDE_LEAF_ROWS, MIN_LEAF_ROWS)
        };
        let min_bytes = header_bytes + target_rows * row_bytes;
        let pages = min_bytes.div_ceil(PAGE_SIZE).max(1);
        let page_bytes = pages * PAGE_SIZE;
        let capacity = (page_bytes - header_bytes) / row_bytes;
        Self {
            num_dim,
            num_metrics,
            inline_y,
            f32_half,
            header_bytes,
            row_bytes,
            page_bytes,
            capacity,
        }
    }
}

pub(crate) fn full_leaf_split(n: usize, capacity: usize) -> usize {
    let leaves = n.div_ceil(capacity);
    if leaves <= 2 {
        return n / 2;
    }
    (leaves / 2) * capacity
}

#[inline]
fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_f64(buf: &mut [u8], off: usize, v: f64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
fn get_f64(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
fn get_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
}

pub fn pack_leaf(layout: &LeafLayout, batch: &RowBatch, indices: &[usize], buf: &mut [u8]) {
    let d = layout.num_dim;
    let mut mins = vec![f64::INFINITY; d];
    let mut maxs = vec![f64::NEG_INFINITY; d];
    pack_leaf_into_bbox(layout, batch, indices, buf, &mut mins, &mut maxs);
}

pub(crate) fn pack_leaf_into_bbox(
    layout: &LeafLayout,
    batch: &RowBatch,
    indices: &[usize],
    buf: &mut [u8],
    run_mins: &mut [f64],
    run_maxs: &mut [f64],
) {
    let d = layout.num_dim;
    let m = layout.num_metrics;
    let count = indices.len();
    debug_assert!(count <= layout.capacity && buf.len() >= layout.page_bytes);
    buf[..layout.page_bytes].fill(0);
    put_u32(buf, 0, count as u32);
    if count == 0 {
        return;
    }
    let mut mins_buf = DimBuf::filled(d, f64::INFINITY);
    let mut maxs_buf = DimBuf::filled(d, f64::NEG_INFINITY);
    let (mins, maxs) = (mins_buf.as_mut(), maxs_buf.as_mut());
    extend_bbox(batch, indices, mins, maxs);
    for (((lo, hi), &a), &b) in run_mins.iter_mut().zip(run_maxs.iter_mut()).zip(mins.iter()).zip(maxs.iter()) {
        *lo = if a < *lo { a } else { *lo };
        *hi = if b > *hi { b } else { *hi };
    }
    let mut center_buf = DimBuf::filled(d, 0.0);
    let mut inv_step_buf = DimBuf::filled(d, 0.0);
    let (center, inv_step) = (center_buf.as_mut(), inv_step_buf.as_mut());
    for j in 0..d {
        center[j] = 0.5 * (mins[j] + maxs[j]);
        let half_raw = 0.5 * (maxs[j] - mins[j]);
        put_f64(buf, 4 + j * 8, center[j]);
        let half = if layout.f32_half {
            let h32 = quant::half_to_f32_ceil(half_raw);
            buf[4 + d * 8 + j * 4..4 + d * 8 + j * 4 + 4].copy_from_slice(&h32.to_le_bytes());
            f64::from(h32)
        } else {
            put_f64(buf, 4 + d * 8 + j * 8, half_raw);
            half_raw
        };
        inv_step[j] = quant::inv_step(half);
    }
    let rows = &mut buf[layout.header_bytes..layout.header_bytes + count * layout.row_bytes];
    for (row, &idx) in rows.chunks_exact_mut(layout.row_bytes).zip(indices) {
        row[0..4].copy_from_slice(&batch.ids[idx].to_le_bytes());
        let x = batch.x_row(idx);
        let qs = &mut row[4..4 + 2 * d];
        for (((q, &xj), &c), &ist) in qs.as_chunks_mut::<2>().0.iter_mut().zip(x).zip(center.iter()).zip(inv_step.iter()) {
            let v = quant::quantize_scaled(xj, c, ist);
            q.copy_from_slice(&v.to_le_bytes());
        }
        if layout.inline_y {
            let ys = &mut row[4 + 2 * d..4 + 2 * d + 8 * m];
            for (dst, &yv) in ys.as_chunks_mut::<8>().0.iter_mut().zip(batch.y_row(idx)) {
                dst.copy_from_slice(&yv.to_le_bytes());
            }
        }
    }
}

#[inline]
pub(crate) fn extend_bbox(batch: &RowBatch, indices: &[usize], mins: &mut [f64], maxs: &mut [f64]) {
    let d = batch.num_dim;
    for &idx in indices {
        let x = &batch.xs[idx * d..idx * d + d];
        for ((lo, hi), &v) in mins.iter_mut().zip(maxs.iter_mut()).zip(x) {
            *lo = if v < *lo { v } else { *lo };
            *hi = if v > *hi { v } else { *hi };
        }
    }
}

pub fn unpack_leaf(layout: &LeafLayout, buf: &[u8], out: &mut RowBatch) {
    let d = layout.num_dim;
    let m = layout.num_metrics;
    let count = get_u32(buf, 0) as usize;
    if count == 0 {
        return;
    }
    let mut center_buf = DimBuf::filled(d, 0.0);
    let mut step_buf = DimBuf::filled(d, 0.0);
    let mut x_buf = DimBuf::filled(d, 0.0);
    let mut y_buf = DimBuf::filled(m, 0.0);
    let (center, step, x, y) = (center_buf.as_mut(), step_buf.as_mut(), x_buf.as_mut(), y_buf.as_mut());
    let payload = &buf[4..layout.header_bytes];
    for j in 0..d {
        center[j] = get_f64(buf, 4 + j * 8);
        step[j] = quant::step(LeafLayout::read_half_from_payload(payload, d, j));
    }
    let mut off = layout.header_bytes;
    for _ in 0..count {
        let id = get_u32(buf, off);
        off += 4;
        for j in 0..d {
            x[j] = quant::dequantize(center[j], step[j], get_i16(buf, off));
            off += 2;
        }
        if layout.inline_y {
            for yv in y.iter_mut().take(m) {
                *yv = get_f64(buf, off);
                off += 8;
            }
        }
        out.push(id, x, y);
    }
}

#[cfg(test)]
mod tests {
    use super::full_leaf_split;

    fn leaf_sizes(n: usize, capacity: usize, out: &mut Vec<usize>) {
        if n <= capacity {
            out.push(n);
            return;
        }
        let mid = full_leaf_split(n, capacity);
        leaf_sizes(mid, capacity, out);
        leaf_sizes(n - mid, capacity, out);
    }

    #[test]
    fn full_leaf_split_fills_all_but_two_leaves_and_none_below_half() {
        let capacity = 122;
        for n in (capacity + 1..20 * capacity).chain([131_072, 100_003]) {
            let mut sizes = Vec::new();
            leaf_sizes(n, capacity, &mut sizes);
            assert_eq!(sizes.iter().sum::<usize>(), n);
            assert_eq!(sizes.len(), n.div_ceil(capacity), "n = {n}: {sizes:?}");
            assert!(sizes.iter().all(|&s| 2 * s >= capacity), "n = {n}: {sizes:?}");
            let partial = sizes.iter().filter(|&&s| s < capacity).count();
            assert!(partial <= 2, "n = {n}: {partial} partial leaves");
        }
    }

    #[test]
    fn dim_buf_handles_stack_and_heap_dimensions() {
        for d in [16usize, super::STACK_DIM, super::STACK_DIM + 44] {
            let layout = super::LeafLayout::new(d, 1);
            let mut batch = super::RowBatch::with_capacity(d, 1, 4);
            for i in 0..4u32 {
                let x: Vec<f64> = (0..d).map(|j| f64::from(i) * 0.25 + (j as f64) * 1e-3).collect();
                batch.push(i, &x, &[f64::from(i)]);
            }
            let mut buf = vec![0u8; layout.page_bytes];
            let mut bmin = vec![f64::INFINITY; d];
            let mut bmax = vec![f64::NEG_INFINITY; d];
            let indices = [0usize, 1, 2, 3];
            super::pack_leaf_into_bbox(&layout, &batch, &indices, &mut buf, &mut bmin, &mut bmax);
            let mut out = super::RowBatch::with_capacity(d, 1, 4);
            super::unpack_leaf(&layout, &buf, &mut out);
            assert_eq!(out.ids, batch.ids);
            let q: Vec<f64> = (0..d).map(|j| 0.5 + (j as f64) * 1e-3).collect();
            let inv = vec![1.0; d];
            let heavy = crate::distance::HeavyDims::new(&inv);
            let mut top = crate::lsm::topk::TopK::new(2);
            super::score_leaf(&layout, &buf, &q, &inv, &heavy, &mut top);
            let res = top
                .resolve(|id| {
                    let rx = batch.x_row(id as usize);
                    Ok::<f64, ()>(q.iter().zip(rx).map(|(a, b)| (a - b) * (a - b)).sum())
                })
                .unwrap();
            assert_eq!(res[0].0, 2);
        }
    }
}
