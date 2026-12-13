use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::leaf::RowBatch;
use crate::lsm::run::io_err;

pub(crate) type Buckets = [(PathBuf, BufWriter<File>)];
pub(crate) type BucketFiles = Vec<(PathBuf, BufWriter<File>)>;

pub(crate) const fn raw_row_bytes(num_dim: usize, num_metrics: usize) -> usize {
    4 + 8 * num_dim + 8 * num_metrics
}

fn f64_at(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn u32_at(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[derive(Default)]
pub(crate) struct Groups {
    order: Vec<u64>,
    scratch: Vec<u8>,
}

impl Groups {
    fn write(&mut self, buckets: &mut Buckets, counts: &mut [usize], rows: &[u8], rb: usize, dest: &[usize]) -> Result<(), BpannError> {
        self.order.clear();
        self.order
            .extend(dest.iter().enumerate().map(|(i, &b)| ((b as u64) << 32) | i as u64));
        self.order.sort_unstable();
        let mut k = 0;
        while k < self.order.len() {
            let b = (self.order[k] >> 32) as usize;
            let e = k + self.order[k..].iter().take_while(|&&o| (o >> 32) as usize == b).count();
            let w = &mut buckets[b].1;
            w.write_all(&((e - k) as u32).to_le_bytes()).map_err(io_err)?;
            for &o in &self.order[k..e] {
                let i = (o & 0xffff_ffff) as usize;
                w.write_all(&rows[i * rb..(i + 1) * rb]).map_err(io_err)?;
            }
            counts[b] += e - k;
            k = e;
        }
        Ok(())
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
        let res = self.write(buckets, counts, &scratch, rb, dest);
        self.scratch = scratch;
        res
    }
}

fn encode_raw_row(buf: &mut [u8], id: u32, x: &[f64], y: &[f64]) {
    buf[0..4].copy_from_slice(&id.to_le_bytes());
    for (k, &v) in x.iter().chain(y).enumerate() {
        buf[4 + 8 * k..12 + 8 * k].copy_from_slice(&v.to_le_bytes());
    }
}

pub(crate) struct Segment {
    n: usize,
    d: usize,
    m: usize,
    rows: Vec<u8>,
}

impl Segment {
    pub(crate) const fn len(&self) -> usize {
        self.n
    }

    const fn row_bytes(&self) -> usize {
        raw_row_bytes(self.d, self.m)
    }

    pub(crate) fn decode(&self, i: usize, x: &mut [f64], y: &mut [f64]) -> u32 {
        let row = &self.rows[i * self.row_bytes()..(i + 1) * self.row_bytes()];
        for (k, slot) in x.iter_mut().chain(y.iter_mut()).enumerate() {
            *slot = f64_at(row, 4 + 8 * k);
        }
        u32_at(row, 0)
    }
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
        let seg = Segment { n: 0, d, m, rows: Vec::new() };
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
        let rb = self.seg.row_bytes();
        self.groups.write(buckets, counts, &self.seg.rows, rb, &self.dest)?;
        Ok(self.seg.n)
    }

    pub(crate) fn next_segment(&mut self) -> Result<Option<&Segment>, BpannError> {
        let mut word = [0u8; 4];
        match self.r.read_exact(&mut word) {
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
            other => other.map_err(io_err)?,
        }
        let s = &mut self.seg;
        s.n = u32::from_le_bytes(word) as usize;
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
    use tempfile::TempDir;

    fn rows(n: u32) -> RowBatch {
        let mut batch = RowBatch::with_capacity(3, 2, n as usize);
        for i in 0..n {
            let t = f64::from(i);
            batch.push(i, &[t.sin(), 0.1 * t, 1.0 / (1.0 + t)], &[t, -t]);
        }
        batch
    }

    #[test]
    fn bucket_files_return_every_row_of_every_bucket_with_its_exact_coordinates() {
        let dir = TempDir::new().unwrap();
        let batch = rows(100);
        let mut files = create_bucket_files(dir.path(), 6).unwrap();
        let mut counts = vec![0; 6];
        let mut g = Groups::default();
        let dest: Vec<usize> = (0..60).map(|i| (i * 7) % 3).collect();
        g.write_batch(&mut files, &mut counts, &batch, 0, &dest).unwrap();
        let dest2: Vec<usize> = (60..100).map(|i| i % 3 + 3 * (i % 2)).collect();
        g.write_batch(&mut files, &mut counts, &batch, 60, &dest2).unwrap();
        let paths = flush_buckets(files).unwrap();
        let all: Vec<usize> = dest.iter().chain(&dest2).copied().collect();
        for (b, p) in paths.iter().enumerate() {
            let mut want = RowBatch::with_capacity(3, 2, 0);
            for i in (0..batch.len()).filter(|&i| all[i] == b) {
                want.push(batch.ids[i], batch.x_row(i), batch.y_row(i));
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
        let mut batch = RowBatch::with_capacity(2, 1, 300);
        for i in 0..300u32 {
            let t = f64::from(i) / 300.0;
            batch.push(i, &[t, 1.0 - t * t], &[t]);
        }
        let mut src = create_bucket_files(dir.path(), 1).unwrap();
        let mut n = vec![0];
        let mut g = Groups::default();
        g.write_batch(&mut src, &mut n, &batch, 0, &vec![0; 120]).unwrap();
        g.write_batch(&mut src, &mut n, &batch, 120, &vec![0; 180]).unwrap();
        let src = flush_buckets(src).unwrap().remove(0);
        let all = read_batch(&src, 2, 1, n[0], 4096).unwrap();
        assert_eq!((all.ids.clone(), all.xs.clone()), (batch.ids.clone(), batch.xs.clone()));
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
