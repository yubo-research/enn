use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::quant;
use crate::lsm::run::io_err;

const QUANT: u32 = 1 << 31;

pub(crate) type Buckets = [(PathBuf, BufWriter<File>)];
pub(crate) type BucketFiles = Vec<(PathBuf, BufWriter<File>)>;

pub(crate) const fn raw_row_bytes(num_dim: usize, num_metrics: usize) -> usize {
    4 + 4 * num_dim + 8 * num_metrics
}

const fn quant_row_bytes(num_dim: usize, num_metrics: usize) -> usize {
    4 + 2 * num_dim + 8 * num_metrics
}

fn f64_at(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn u32_at(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[derive(Clone, Copy)]
pub(crate) struct SegView<'a> {
    quant: bool,
    d: usize,
    m: usize,
    head: &'a [u8],
    rows: &'a [u8],
    row_bytes: usize,
}

#[derive(Default)]
pub(crate) struct Groups {
    order: Vec<u64>,
    scratch: Vec<u8>,
    raw_buf: Vec<u8>,
    x_buf: Vec<f64>,
    y_buf: Vec<f64>,
    center_buf: Vec<f64>,
    step_buf: Vec<f64>,
}

impl Groups {
    fn write_with_decoded(
        &mut self,
        buckets: &mut Buckets,
        counts: &mut [usize],
        seg: SegView<'_>,
        decoded: Option<&RowBatch>,
        dest: &[usize],
    ) -> Result<(), BpannError> {
        self.order.clear();
        self.order
            .extend(dest.iter().enumerate().map(|(i, &b)| ((b as u64) << 32) | i as u64));
        self.order.sort_unstable();
        let rb = seg.row_bytes;
        let raw_rb = raw_row_bytes(seg.d, seg.m);
        let mut head_ready = false;
        let mut k = 0;
        while k < self.order.len() {
            let b = (self.order[k] >> 32) as usize;
            let e = k + self.order[k..].iter().take_while(|&&o| (o >> 32) as usize == b).count();
            let n = e - k;
            let w = &mut buckets[b].1;
            if seg.quant && seg.head.len() + n * rb > n * raw_rb {
                w.write_all(&(n as u32).to_le_bytes()).map_err(io_err)?;
                self.raw_buf.resize(raw_rb, 0);
                if let Some(batch) = decoded {
                    for &o in &self.order[k..e] {
                        let i = (o & 0xffff_ffff) as usize;
                        encode_raw_row(&mut self.raw_buf, batch.ids[i], batch.x_row(i), batch.y_row(i));
                        w.write_all(&self.raw_buf).map_err(io_err)?;
                    }
                } else {
                    if !head_ready {
                        self.center_buf.resize(seg.d, 0.0);
                        self.step_buf.resize(seg.d, 0.0);
                        for j in 0..seg.d {
                            self.center_buf[j] = f64_at(seg.head, j * 8);
                            self.step_buf[j] = quant::step(LeafLayout::read_half_from_payload(seg.head, seg.d, j));
                        }
                        self.x_buf.resize(seg.d, 0.0);
                        self.y_buf.resize(seg.m, 0.0);
                        head_ready = true;
                    }
                    for &o in &self.order[k..e] {
                        let i = (o & 0xffff_ffff) as usize;
                        let id = decode_quant_row(
                            &self.center_buf,
                            &self.step_buf,
                            &seg.rows[i * rb..(i + 1) * rb],
                            &mut self.x_buf,
                            &mut self.y_buf,
                        );
                        encode_raw_row(&mut self.raw_buf, id, &self.x_buf, &self.y_buf);
                        w.write_all(&self.raw_buf).map_err(io_err)?;
                    }
                }
            } else {
                let flag = if seg.quant { QUANT } else { 0 };
                w.write_all(&((n as u32) | flag).to_le_bytes()).map_err(io_err)?;
                w.write_all(seg.head).map_err(io_err)?;
                for &o in &self.order[k..e] {
                    let i = (o & 0xffff_ffff) as usize;
                    w.write_all(&seg.rows[i * rb..(i + 1) * rb]).map_err(io_err)?;
                }
            }
            counts[b] += e - k;
            k = e;
        }
        Ok(())
    }

    pub(crate) fn write(
        &mut self,
        buckets: &mut Buckets,
        counts: &mut [usize],
        seg: SegView<'_>,
        dest: &[usize],
    ) -> Result<(), BpannError> {
        self.write_with_decoded(buckets, counts, seg, None, dest)
    }

    pub(crate) fn write_batch(
        &mut self,
        buckets: &mut Buckets,
        counts: &mut [usize],
        batch: &RowBatch,
        start: usize,
        dest: &[usize],
    ) -> Result<(), BpannError> {
        let rb = raw_row_bytes(batch.num_dim, batch.num_metrics);
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        scratch.resize(dest.len() * rb, 0);
        for (k, raw) in scratch.chunks_exact_mut(rb).enumerate() {
            let i = start + k;
            encode_raw_row(raw, batch.ids[i], batch.x_row(i), batch.y_row(i));
        }
        let seg = SegView { quant: false, d: batch.num_dim, m: batch.num_metrics, head: &[], rows: &scratch, row_bytes: rb };
        let res = self.write(buckets, counts, seg, dest);
        self.scratch = scratch;
        res
    }

    pub(crate) fn write_leaf(
        &mut self,
        buckets: &mut Buckets,
        counts: &mut [usize],
        layout: &LeafLayout,
        page: &[u8],
        rows: &RowBatch,
        dest: &[usize],
    ) -> Result<(), BpannError> {
        if !layout.inline_y {
            return self.write_batch(buckets, counts, rows, 0, dest);
        }
        let end = layout.header_bytes + dest.len() * layout.row_bytes;
        let seg = SegView {
            quant: true,
            d: layout.num_dim,
            m: layout.num_metrics,
            head: &page[4..layout.header_bytes],
            rows: &page[layout.header_bytes..end],
            row_bytes: layout.row_bytes,
        };
        self.write_with_decoded(buckets, counts, seg, Some(rows), dest)
    }
}

fn encode_raw_row(buf: &mut [u8], id: u32, x: &[f64], y: &[f64]) {
    buf[0..4].copy_from_slice(&id.to_le_bytes());
    let mut off = 4;
    for &xj in x {
        buf[off..off + 4].copy_from_slice(&(xj as f32).to_le_bytes());
        off += 4;
    }
    for &yj in y {
        buf[off..off + 8].copy_from_slice(&yj.to_le_bytes());
        off += 8;
    }
}

pub(crate) struct Segment {
    quant: bool,
    n: usize,
    d: usize,
    m: usize,
    head: Vec<u8>,
    rows: Vec<u8>,
}

impl Segment {
    pub(crate) const fn len(&self) -> usize {
        self.n
    }

    const fn row_bytes(&self) -> usize {
        if self.quant {
            quant_row_bytes(self.d, self.m)
        } else {
            raw_row_bytes(self.d, self.m)
        }
    }

    pub(crate) fn view(&self) -> SegView<'_> {
        SegView { quant: self.quant, d: self.d, m: self.m, head: &self.head, rows: &self.rows, row_bytes: self.row_bytes() }
    }

    pub(crate) fn decode(&self, i: usize, x: &mut [f64], y: &mut [f64]) -> u32 {
        let rb = self.row_bytes();
        decode_row(self.quant, &self.head, &self.rows[i * rb..(i + 1) * rb], x, y)
    }
}

fn decode_quant_row(center: &[f64], step: &[f64], row: &[u8], x: &mut [f64], y: &mut [f64]) -> u32 {
    let d = x.len();
    for (j, slot) in x.iter_mut().enumerate() {
        let q = i16::from_le_bytes([row[4 + 2 * j], row[5 + 2 * j]]);
        *slot = f64::from(quant::dequantize(center[j], step[j], q) as f32);
    }
    let y_off = 4 + 2 * d;
    for (k, slot) in y.iter_mut().enumerate() {
        *slot = f64_at(row, y_off + 8 * k);
    }
    u32_at(row, 0)
}

fn decode_row(quant: bool, head: &[u8], row: &[u8], x: &mut [f64], y: &mut [f64]) -> u32 {
    let d = x.len();
    let y_off = if quant {
        for (j, slot) in x.iter_mut().enumerate() {
            let q = i16::from_le_bytes([row[4 + 2 * j], row[5 + 2 * j]]);
            let step = quant::step(LeafLayout::read_half_from_payload(head, d, j));
            *slot = f64::from(quant::dequantize(f64_at(head, j * 8), step, q) as f32);
        }
        4 + 2 * d
    } else {
        for (j, slot) in x.iter_mut().enumerate() {
            let o = 4 + 4 * j;
            *slot = f64::from(f32::from_le_bytes(row[o..o + 4].try_into().unwrap()));
        }
        4 + 4 * d
    };
    for (k, slot) in y.iter_mut().enumerate() {
        *slot = f64_at(row, y_off + 8 * k);
    }
    u32_at(row, 0)
}

pub(crate) struct SegmentReader {
    r: BufReader<File>,
    seg: Segment,
    next: usize,
    dest: Vec<usize>,
    groups: Groups,
}

impl SegmentReader {
    pub(crate) fn open(path: &Path, d: usize, m: usize, buf_bytes: usize) -> Result<Self, BpannError> {
        let f = File::open(path).map_err(io_err)?;
        let seg = Segment { quant: false, n: 0, d, m, head: Vec::new(), rows: Vec::new() };
        Ok(Self { r: BufReader::with_capacity(buf_bytes, f), seg, next: 0, dest: Vec::new(), groups: Groups::default() })
    }

    pub(crate) fn repartition_segment(
        &mut self,
        route: impl Fn(&[f64], u32) -> usize,
        buckets: &mut Buckets,
        counts: &mut [usize],
    ) -> Result<usize, BpannError> {
        if self.next_segment()?.is_none() {
            return Err(io_err(ErrorKind::UnexpectedEof.into()));
        }
        let (mut x, mut y) = (vec![0.0f64; self.seg.d], vec![0.0f64; self.seg.m]);
        self.dest.clear();
        for i in 0..self.seg.n {
            let id = self.seg.decode(i, &mut x, &mut y);
            self.dest.push(route(&x, id));
        }
        self.next = self.seg.n;
        self.groups.write(buckets, counts, self.seg.view(), &self.dest)?;
        Ok(self.seg.n)
    }

    pub(crate) fn next_segment(&mut self) -> Result<Option<&Segment>, BpannError> {
        let mut word = [0u8; 4];
        match self.r.read_exact(&mut word) {
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
            other => other.map_err(io_err)?,
        }
        let word = u32::from_le_bytes(word);
        let s = &mut self.seg;
        s.quant = word & QUANT != 0;
        s.n = (word & !QUANT) as usize;
        s.head.resize(if s.quant { LeafLayout::head_payload_bytes(s.d) } else { 0 }, 0);
        self.r.read_exact(&mut s.head).map_err(io_err)?;
        s.rows.resize(s.n * s.row_bytes(), 0);
        self.r.read_exact(&mut s.rows).map_err(io_err)?;
        self.next = 0;
        Ok(Some(&self.seg))
    }

    pub(crate) fn next_row(&mut self, x: &mut [f64], y: &mut [f64]) -> Result<u32, BpannError> {
        while self.next >= self.seg.n {
            if self.next_segment()?.is_none() {
                return Err(io_err(ErrorKind::UnexpectedEof.into()));
            }
        }
        self.next += 1;
        Ok(self.seg.decode(self.next - 1, x, y))
    }
}

pub(crate) fn read_batch(
    path: &Path,
    d: usize,
    m: usize,
    count: usize,
    buf_bytes: usize,
) -> Result<RowBatch, BpannError> {
    let mut r = SegmentReader::open(path, d, m, buf_bytes)?;
    let mut batch = RowBatch::with_capacity(d, m, count);
    let (mut x, mut y) = (vec![0.0f64; d], vec![0.0f64; m]);
    for _ in 0..count {
        let id = r.next_row(&mut x, &mut y)?;
        batch.push(id, &x, &y);
    }
    Ok(batch)
}

pub(crate) fn sample_rows(
    path: &Path,
    d: usize,
    m: usize,
    count: usize,
    sample_cap: usize,
) -> Result<RowBatch, BpannError> {
    let stride = (count / sample_cap).max(1);
    let want = sample_cap.min(count);
    let mut r = SegmentReader::open(path, d, m, 64 * 1024)?;
    let mut batch = RowBatch::with_capacity(d, m, want);
    let (mut x, mut y) = (vec![0.0f64; d], vec![0.0f64; m]);
    let mut idx = 0usize;
    while batch.len() < want {
        let Some(seg) = r.next_segment()? else { break };
        for i in 0..seg.len() {
            if (idx + i).is_multiple_of(stride) && batch.len() < want {
                let id = seg.decode(i, &mut x, &mut y);
                batch.push(id, &x, &y);
            }
        }
        idx += seg.len();
    }
    Ok(batch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::bucket_io::{create_bucket_files, flush_buckets};
    use crate::lsm::leaf::{pack_leaf, unpack_leaf};
    use tempfile::TempDir;

    #[test]
    fn leaf_and_raw_segments_decode_to_the_f32_rounded_rows_of_every_bucket() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(3, 2);
        let mut batch = RowBatch::with_capacity(3, 2, 100);
        for i in 0..100u32 {
            let t = f64::from(i);
            batch.push(i, &[t.sin(), 0.1 * t, 1.0 / (1.0 + t)], &[t, -t]);
        }
        let mut page = vec![0u8; layout.page_bytes];
        let idx: Vec<usize> = (0..layout.capacity.min(100)).collect();
        pack_leaf(&layout, &batch, &idx, &mut page);
        let mut leaf = RowBatch::with_capacity(3, 2, idx.len());
        unpack_leaf(&layout, &page, &mut leaf);
        let mut files = create_bucket_files(dir.path(), 6).unwrap();
        let mut counts = vec![0; 6];
        let mut g = Groups::default();
        let dest: Vec<usize> = (0..leaf.len()).map(|i| if i < 60 { (i * 7) % 3 } else { i % 3 + 3 * (i % 2) }).collect();
        g.write_leaf(&mut files, &mut counts, &layout, &page, &leaf, &dest).unwrap();
        let dest2: Vec<usize> = (0..batch.len()).map(|i| i % 2).collect();
        g.write_batch(&mut files, &mut counts, &batch, 0, &dest2).unwrap();
        let paths = flush_buckets(files).unwrap();
        let round = |v: f64| f64::from(v as f32);
        for (b, p) in paths.iter().enumerate() {
            let mut want = RowBatch::with_capacity(3, 2, 0);
            for (src, dst) in [(&leaf, &dest), (&batch, &dest2)] {
                for i in (0..src.len()).filter(|&i| dst[i] == b) {
                    let x: Vec<f64> = src.x_row(i).iter().map(|&v| round(v)).collect();
                    want.push(src.ids[i], &x, src.y_row(i));
                }
            }
            let got = read_batch(p, 3, 2, counts[b], 4096).unwrap();
            assert_eq!((got.ids.clone(), got.xs.clone(), got.ys.clone()), (want.ids, want.xs, want.ys));
            let s = sample_rows(p, 3, 2, counts[b], 10).unwrap();
            let stride = (counts[b] / 10).max(1);
            assert_eq!(s.ids, got.ids.iter().step_by(stride).take(10).copied().collect::<Vec<_>>());
        }
    }

    #[test]
    fn repartitioning_segments_keeps_every_row_and_its_order_within_each_bucket() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(2, 1);
        let mut batch = RowBatch::with_capacity(2, 1, 300);
        for i in 0..300u32 {
            let t = f64::from(i) / 300.0;
            batch.push(i, &[t, 1.0 - t * t], &[t]);
        }
        let mut page = vec![0u8; layout.page_bytes];
        let idx: Vec<usize> = (0..layout.capacity).collect();
        pack_leaf(&layout, &batch, &idx, &mut page);
        let mut leaf = RowBatch::with_capacity(2, 1, idx.len());
        unpack_leaf(&layout, &page, &mut leaf);
        let mut src = create_bucket_files(dir.path(), 1).unwrap();
        let mut n = vec![0];
        let mut g = Groups::default();
        g.write_leaf(&mut src, &mut n, &layout, &page, &leaf, &vec![0; leaf.len()]).unwrap();
        g.write_batch(&mut src, &mut n, &batch, 0, &vec![0; batch.len()]).unwrap();
        let src = flush_buckets(src).unwrap().remove(0);
        let all = read_batch(&src, 2, 1, n[0], 4096).unwrap();
        let route = |x: &[f64], id: u32| usize::from(x[0] > 0.5) + 2 * usize::from(id.is_multiple_of(3));
        let mut r = SegmentReader::open(&src, 2, 1, 4096).unwrap();
        let mut out = create_bucket_files(dir.path(), 4).unwrap();
        let mut counts = vec![0; 4];
        let mut done = 0;
        while done < n[0] {
            done += r.repartition_segment(route, &mut out, &mut counts).unwrap();
        }
        assert!(r.next_segment().unwrap().is_none());
        for (b, p) in flush_buckets(out).unwrap().iter().enumerate() {
            let got = read_batch(p, 2, 1, counts[b], 4096).unwrap();
            let keep: Vec<usize> = (0..all.len()).filter(|&i| route(all.x_row(i), all.ids[i]) == b).collect();
            assert_eq!(got.ids, keep.iter().map(|&i| all.ids[i]).collect::<Vec<_>>());
            assert_eq!(got.xs, keep.iter().flat_map(|&i| all.x_row(i).to_vec()).collect::<Vec<_>>());
            assert_eq!(got.ys, keep.iter().flat_map(|&i| all.y_row(i).to_vec()).collect::<Vec<_>>());
        }
    }
}
