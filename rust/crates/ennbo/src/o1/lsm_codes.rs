use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::lsh::io_error;
use crate::error::ENNError;

pub(crate) const PAGE: usize = 4096;
const CELLS: f64 = 256.0;

pub(crate) fn code_path(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("o1l_code_{id}.bin"))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CodeLayout {
    pub d: usize,
    pub rec: usize,
    pub lpp: usize,
}

impl CodeLayout {
    pub(crate) fn new(d: usize, per: usize) -> Option<Self> {
        let rec = 16 * d + per * d;
        let lpp = PAGE / rec.max(1);
        (lpp >= 2).then_some(Self { d, rec, lpp })
    }

    pub(crate) fn page_of(&self, block: usize) -> usize {
        block / self.lpp
    }

    pub(crate) fn slot(&self, block: usize) -> std::ops::Range<usize> {
        let at = (block % self.lpp) * self.rec;
        at..at + self.rec
    }

    pub(crate) fn encode(&self, rows: &[f64], out: &mut Vec<u8>) {
        let d = self.d;
        let mut lo = vec![f64::INFINITY; d];
        let mut hi = vec![f64::NEG_INFINITY; d];
        for x in rows.chunks_exact(d) {
            for j in 0..d {
                lo[j] = lo[j].min(x[j]);
                hi[j] = hi[j].max(x[j]);
            }
        }
        let start = out.len();
        lo.iter().chain(hi.iter()).for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        for x in rows.chunks_exact(d) {
            for j in 0..d {
                let w = (hi[j] - lo[j]) / CELLS;
                let c = if w > 0.0 { ((x[j] - lo[j]) / w).floor().clamp(0.0, CELLS - 1.0) } else { 0.0 };
                out.push(c as u8);
            }
        }
        out.resize(start + self.rec, 0);
    }

    pub(crate) fn bound_rows(&self, rec: &[u8], n: usize, q: &[f64], w: &[f64], ub: &mut impl FnMut(f64)) -> f64 {
        let d = self.d;
        let mut lo = vec![0.0; d];
        let mut hi = vec![0.0; d];
        decode(&rec[..8 * d], &mut lo);
        decode(&rec[8 * d..16 * d], &mut hi);
        let width: Vec<f64> = lo.iter().zip(&hi).map(|(l, h)| (h - l) / CELLS).collect();
        let slack: Vec<f64> = (0..d).map(|j| 1e-6 * width[j] + 4.0 * f64::EPSILON * (lo[j].abs() + hi[j].abs())).collect();
        let codes = &rec[16 * d..];
        let mut best = f64::INFINITY;
        for r in 0..n {
            let (mut l2, mut u2) = (0.0, 0.0);
            for j in 0..d {
                let c = f64::from(codes[r * d + j]);
                let a = lo[j] + c * width[j] - slack[j];
                let b = lo[j] + (c + 1.0) * width[j] + slack[j];
                let gap = (a - q[j]).max(q[j] - b).max(0.0);
                let far = (q[j] - a).abs().max((b - q[j]).abs());
                l2 += w[j] * gap * gap;
                u2 += w[j] * far * far;
            }
            best = best.min(l2);
            ub(u2 * (1.0 + 1e-9));
        }
        best * (1.0 - 1e-9)
    }

    pub(crate) fn estimate_rows(&self, rec: &[u8], n: usize, q: &[f64], w: &[f64], est: &mut impl FnMut(f64)) {
        let d = self.d;
        let mut lo = vec![0.0; d];
        let mut hi = vec![0.0; d];
        decode(&rec[..8 * d], &mut lo);
        decode(&rec[8 * d..16 * d], &mut hi);
        let codes = &rec[16 * d..];
        for r in 0..n {
            let mut e2 = 0.0;
            for j in 0..d {
                let width = (hi[j] - lo[j]) / CELLS;
                let g = lo[j] + (f64::from(codes[r * d + j]) + 0.5) * width - q[j];
                e2 += w[j] * g * g;
            }
            est(e2);
        }
    }
}

pub(crate) struct CodeWriter {
    layout: CodeLayout,
    file: BufWriter<File>,
    page: Vec<u8>,
    in_page: usize,
    pub bytes: u64,
}

impl CodeWriter {
    pub(crate) fn create(dir: &Path, id: u64, layout: CodeLayout) -> Result<Self, ENNError> {
        let file = BufWriter::with_capacity(1 << 16, File::create(code_path(dir, id)).map_err(io_error)?);
        Ok(Self { layout, file, page: Vec::with_capacity(PAGE), in_page: 0, bytes: 0 })
    }

    pub(crate) fn push(&mut self, rows: &[f64]) -> Result<(), ENNError> {
        self.layout.encode(rows, &mut self.page);
        self.in_page += 1;
        if self.in_page == self.layout.lpp {
            self.flush_page()?;
        }
        Ok(())
    }

    fn flush_page(&mut self) -> Result<(), ENNError> {
        if self.in_page == 0 {
            return Ok(());
        }
        self.page.resize(PAGE, 0);
        self.file.write_all(&self.page).map_err(io_error)?;
        self.bytes += PAGE as u64;
        self.page.clear();
        self.in_page = 0;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<u64, ENNError> {
        self.flush_page()?;
        let f = self.file.into_inner().map_err(|e| io_error(e.into_error()))?;
        super::lsm_wb::sync(&f)?;
        Ok(self.bytes)
    }
}

pub(crate) fn read_page(file: &File, page: usize, out: &mut Vec<u8>) -> Result<(), ENNError> {
    out.resize(PAGE, 0);
    file.read_exact_at(out, (page * PAGE) as u64).map_err(io_error)
}

fn decode(bytes: &[u8], out: &mut [f64]) {
    for (o, c) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        let mut a = [0u8; 8];
        a.copy_from_slice(c);
        *o = f64::from_le_bytes(a);
    }
}
