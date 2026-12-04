use std::collections::BinaryHeap;

use crate::lsm::quant;
use crate::ordered::OrderedFloat;

pub const PAGE_SIZE: usize = 4096;
const MIN_LEAF_ROWS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafLayout {
    pub num_dim: usize,
    pub num_metrics: usize,
    pub inline_y: bool,
    pub header_bytes: usize,
    pub row_bytes: usize,
    pub page_bytes: usize,
    pub capacity: usize,
}

impl LeafLayout {
    pub fn new(num_dim: usize, num_metrics: usize) -> Self {
        let header_bytes = 4 + 16 * num_dim;
        let row_with_y = 4 + 2 * num_dim + 8 * num_metrics;
        let inline_y = num_metrics > 0 && header_bytes + MIN_LEAF_ROWS * row_with_y <= PAGE_SIZE;
        let row_bytes = if inline_y {
            row_with_y
        } else {
            4 + 2 * num_dim
        };
        let min_bytes = header_bytes + MIN_LEAF_ROWS * row_bytes;
        let pages = min_bytes.div_ceil(PAGE_SIZE).max(1);
        let page_bytes = pages * PAGE_SIZE;
        let capacity = (page_bytes - header_bytes) / row_bytes;
        Self {
            num_dim,
            num_metrics,
            inline_y,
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

#[derive(Clone, Debug)]
pub struct RowBatch {
    pub num_dim: usize,
    pub num_metrics: usize,
    pub ids: Vec<u32>,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
}

impl RowBatch {
    pub fn with_capacity(num_dim: usize, num_metrics: usize, cap: usize) -> Self {
        Self {
            num_dim,
            num_metrics,
            ids: Vec::with_capacity(cap),
            xs: Vec::with_capacity(cap * num_dim),
            ys: Vec::with_capacity(cap * num_metrics),
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn push(&mut self, id: u32, x: &[f64], y: &[f64]) {
        self.ids.push(id);
        self.xs.extend_from_slice(x);
        self.ys.extend_from_slice(y);
    }

    #[inline]
    pub fn x_row(&self, i: usize) -> &[f64] {
        let d = self.num_dim;
        &self.xs[i * d..(i + 1) * d]
    }

    #[inline]
    pub fn y_row(&self, i: usize) -> &[f64] {
        let m = self.num_metrics;
        &self.ys[i * m..(i + 1) * m]
    }

    pub fn clear(&mut self) {
        self.ids.clear();
        self.xs.clear();
        self.ys.clear();
    }
}

#[derive(Clone, Debug)]
pub struct TopKItem {
    pub dist: OrderedFloat<f64>,
    pub row_id: u32,
    pub y: Vec<f64>,
}

impl PartialEq for TopKItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.row_id == other.row_id
    }
}
impl Eq for TopKItem {}

impl PartialOrd for TopKItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .cmp(&other.dist)
            .then_with(|| self.row_id.cmp(&other.row_id))
    }
}

pub struct TopK {
    pub k: usize,
    heap: BinaryHeap<TopKItem>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
        }
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.heap.len() >= self.k
    }

    pub fn limit(&self) -> f64 {
        if self.heap.len() < self.k {
            f64::INFINITY
        } else {
            self.heap.peek().map_or(f64::INFINITY, |p| p.dist.0)
        }
    }

    #[inline]
    pub fn offer(&mut self, row_id: u32, dist: f64, y: &[f64]) {
        let key = (OrderedFloat(dist), row_id);
        if self.heap.len() < self.k {
            if !self.contains(row_id) {
                self.heap.push(TopKItem {
                    dist: key.0,
                    row_id,
                    y: y.to_vec(),
                });
            }
            return;
        }
        let beats_worst = self
            .heap
            .peek()
            .is_some_and(|worst| key < (worst.dist, worst.row_id));
        if !beats_worst || self.contains(row_id) {
            return;
        }
        if let Some(mut worst) = self.heap.peek_mut() {
            worst.dist = key.0;
            worst.row_id = row_id;
            worst.y.clear();
            worst.y.extend_from_slice(y);
        }
    }

    fn contains(&self, row_id: u32) -> bool {
        self.heap.iter().any(|it| it.row_id == row_id)
    }

    pub fn into_sorted(self) -> Vec<(u32, f64, Vec<f64>)> {
        let mut out: Vec<(u32, f64, Vec<f64>)> = self
            .heap
            .into_iter()
            .map(|it| (it.row_id, it.dist.0, it.y))
            .collect();
        out.sort_by(|a, b| {
            OrderedFloat(a.1)
                .cmp(&OrderedFloat(b.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        out
    }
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
    let mut mins = vec![f64::INFINITY; d];
    let mut maxs = vec![f64::NEG_INFINITY; d];
    extend_bbox(batch, indices, &mut mins, &mut maxs);
    for (((lo, hi), &a), &b) in run_mins.iter_mut().zip(run_maxs.iter_mut()).zip(&mins).zip(&maxs) {
        *lo = if a < *lo { a } else { *lo };
        *hi = if b > *hi { b } else { *hi };
    }
    let mut center = vec![0.0f64; d];
    let mut half = vec![0.0f64; d];
    for j in 0..d {
        center[j] = 0.5 * (mins[j] + maxs[j]);
        half[j] = 0.5 * (maxs[j] - mins[j]);
        put_f64(buf, 4 + j * 8, center[j]);
        put_f64(buf, 4 + d * 8 + j * 8, half[j]);
    }
    let rows = &mut buf[layout.header_bytes..layout.header_bytes + count * layout.row_bytes];
    for (row, &idx) in rows.chunks_exact_mut(layout.row_bytes).zip(indices) {
        row[0..4].copy_from_slice(&batch.ids[idx].to_le_bytes());
        let x = batch.x_row(idx);
        let qs = &mut row[4..4 + 2 * d];
        for (((q, &xj), &c), &h) in qs.chunks_exact_mut(2).zip(x).zip(&center).zip(&half) {
            let v = quant::quantize(xj, c, h);
            q.copy_from_slice(&v.to_le_bytes());
        }
        if layout.inline_y {
            let ys = &mut row[4 + 2 * d..4 + 2 * d + 8 * m];
            for (dst, &yv) in ys.chunks_exact_mut(8).zip(batch.y_row(idx)) {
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
    let mut center = vec![0.0f64; d];
    let mut step = vec![0.0f64; d];
    for j in 0..d {
        center[j] = get_f64(buf, 4 + j * 8);
        step[j] = quant::step(get_f64(buf, 4 + d * 8 + j * 8));
    }
    let mut x = vec![0.0f64; d];
    let mut y = vec![0.0f64; m];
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
        out.push(id, &x, &y);
    }
}

#[inline]
fn coded_sq_dist(coded: &[u8], rel_query: &[f64], step: &[f64]) -> f64 {
    let mut dist = 0.0f64;
    for ((pair, &rel), &st) in coded.chunks_exact(2).zip(rel_query).zip(step) {
        let q = f64::from(i16::from_le_bytes([pair[0], pair[1]]));
        let delta = rel - q * st;
        dist += delta * delta;
    }
    dist
}

#[inline(never)]
pub fn score_leaf(
    layout: &LeafLayout,
    buf: &[u8],
    query: &[f64],
    inv_scale: &[f64],
    top: &mut TopK,
) {
    let d = layout.num_dim;
    let m = layout.num_metrics;
    let count = get_u32(buf, 0) as usize;
    if count == 0 {
        return;
    }
    let mut q_rel = [0.0f64; 64];
    let mut step = [0.0f64; 64];
    let mut q_rel_v;
    let mut step_v;
    let (qr, st): (&mut [f64], &mut [f64]) = if d <= 64 {
        (&mut q_rel[..d], &mut step[..d])
    } else {
        q_rel_v = vec![0.0f64; d];
        step_v = vec![0.0f64; d];
        (&mut q_rel_v, &mut step_v)
    };
    let limit = top.limit();
    let mut box_lb = 0.0f64;
    for j in 0..d {
        let c = get_f64(buf, 4 + j * 8);
        let h = get_f64(buf, 4 + d * 8 + j * 8);
        let s = inv_scale[j];
        let rel = (query[j] - c) * s;
        let gap = (rel.abs() - h * s).max(0.0);
        box_lb += gap * gap;
        qr[j] = rel;
        st[j] = quant::step(h) * s;
    }
    if box_lb > limit {
        return;
    }
    let mut y_buf = [0.0f64; 8];
    let mut y_vec = Vec::new();
    let mut off = layout.header_bytes;
    for _ in 0..count {
        let row_id = get_u32(buf, off);
        let x_off = off + 4;
        let limit = top.limit();
        let dist = coded_sq_dist(&buf[x_off..x_off + 2 * d], qr, st);
        if dist <= limit {
            if layout.inline_y {
                let y_off = x_off + 2 * d;
                let y_slice: &mut [f64] = if m <= 8 {
                    &mut y_buf[..m]
                } else {
                    y_vec.resize(m, 0.0);
                    &mut y_vec
                };
                for (j, yv) in y_slice.iter_mut().enumerate() {
                    *yv = get_f64(buf, y_off + j * 8);
                }
                top.offer(row_id, dist, y_slice);
            } else {
                top.offer(row_id, dist, &[]);
            }
        }
        off += layout.row_bytes;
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
}
