use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

use ndarray::ArrayView2;

use crate::error::ENNError;
use crate::numpy_pcg::NumpyPcg64;
use serde::{Deserialize, Serialize};

fn f64_as_bytes(vals: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals)) }
}

fn f64_as_bytes_mut(vals: &mut [f64]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, std::mem::size_of_val(vals))
    }
}

const DISK_PAGE: usize = 4096;

fn disk_stride(num_dim: usize) -> usize {
    (num_dim * std::mem::size_of::<f64>()).div_ceil(DISK_PAGE) * DISK_PAGE
}

fn write_x_slot(file: &File, slot: usize, num_dim: usize, x: &[f64]) -> std::io::Result<()> {
    let stride = disk_stride(num_dim);
    let mut page_rows = vec![0u8; stride];
    let row = f64_as_bytes(x);
    page_rows[..row.len()].copy_from_slice(row);
    file.write_all_at(&page_rows, (slot * stride) as u64)
}

fn write_x_rows(file: &File, num_dim: usize, xs: &[f64]) -> std::io::Result<()> {
    for (slot, row) in xs.chunks_exact(num_dim.max(1)).enumerate() {
        write_x_slot(file, slot, num_dim, row)?;
    }
    Ok(())
}

const READ_CHUNK_ROWS: usize = 64;

fn for_each_x_row(
    file: &File,
    num_dim: usize,
    len: usize,
    mut f: impl FnMut(usize, &[f64]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let stride = disk_stride(num_dim);
    let stride_vals = stride / std::mem::size_of::<f64>();
    let mut chunk = vec![0.0f64; READ_CHUNK_ROWS * stride_vals];
    let mut first = 0;
    while first < len {
        let rows = (len - first).min(READ_CHUNK_ROWS);
        let vals = &mut chunk[..rows * stride_vals];
        file.read_exact_at(f64_as_bytes_mut(vals), (first * stride) as u64)?;
        for (i, slot) in vals.chunks_exact(stride_vals).enumerate() {
            f(first + i, &slot[..num_dim])?;
        }
        first += rows;
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ReservoirState {
    pub seed: u64,
    pub capacity: usize,
    pub num_seen: usize,
    pub rng: [u64; 5],
    pub slots: Vec<usize>,
}

pub struct RowReservoir {
    num_dim: usize,
    num_outputs: usize,
    capacity: usize,
    seed: u64,
    rng: NumpyPcg64,
    xs: Vec<f64>,
    disk_x: Option<File>,
    ys: Vec<f64>,
    len: usize,
    num_seen: usize,
    slots: Vec<usize>,
}

impl RowReservoir {
    pub fn new(
        capacity: usize,
        num_dim: usize,
        num_outputs: usize,
        seed: u64,
    ) -> Result<Self, ENNError> {
        if capacity < 1 {
            return Err(ENNError::InvalidParameter(format!(
                "reservoir_capacity must be >= 1, got {capacity}"
            )));
        }
        Ok(Self {
            num_dim,
            num_outputs,
            capacity,
            seed,
            rng: NumpyPcg64::from_seed(seed),
            xs: Vec::new(),
            disk_x: None,
            ys: Vec::new(),
            len: 0,
            num_seen: 0,
            slots: Vec::new(),
        })
    }

    pub(crate) fn attach_disk_x(&mut self, path: &Path) -> Result<(), ENNError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| ENNError::InvalidParameter(format!("{}: {e}", path.display())))?;
        if self.len > 0 && !self.xs.is_empty() {
            write_x_rows(&file, self.num_dim, &self.xs[..self.len * self.num_dim])
                .map_err(|e| ENNError::InvalidParameter(format!("{}: {e}", path.display())))?;
            ennbo_bpann::lsm::advise::fadvise_dontneed(&file, 0, 0);
        }
        self.xs = Vec::new();
        self.disk_x = Some(file);
        Ok(())
    }

    pub(crate) fn with_x_slice<R>(&self, f: impl FnOnce(&[f64]) -> R) -> R {
        if let Some(ref file) = self.disk_x {
            let d = self.num_dim;
            let mut buf = vec![0.0f64; self.len * d];
            let _ = for_each_x_row(file, d, self.len, |slot, row| {
                buf[slot * d..(slot + 1) * d].copy_from_slice(row);
                Ok(())
            });
            let out = f(&buf);
            drop(buf);
            ennbo_bpann::lsm::advise::fadvise_dontneed(file, 0, 0);
            ennbo_bpann::heap::release_free_heap();
            out
        } else {
            f(self.x())
        }
    }

    pub(crate) fn write_x_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        if let Some(ref file) = self.disk_x {
            for_each_x_row(file, self.num_dim, self.len, |_, row| w.write_all(f64_as_bytes(row)))?;
            ennbo_bpann::lsm::advise::fadvise_dontneed(file, 0, 0);
            Ok(())
        } else {
            w.write_all(f64_as_bytes(self.x()))
        }
    }

    pub fn num_dim(&self) -> usize {
        self.num_dim
    }

    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_seen(&self) -> usize {
        self.num_seen
    }

    pub fn x(&self) -> &[f64] {
        &self.xs[..self.len * self.num_dim]
    }

    pub fn y(&self) -> &[f64] {
        &self.ys[..self.len * self.num_outputs]
    }

    pub fn configure(&mut self, seed: u64, capacity: usize) -> Result<(), ENNError> {
        if capacity < 1 {
            return Err(ENNError::InvalidParameter(format!(
                "reservoir_capacity must be >= 1, got {capacity}"
            )));
        }
        if capacity < self.len {
            return Err(ENNError::InvalidParameter(format!(
                "reservoir_capacity {capacity} is below the {} rows already stored",
                self.len
            )));
        }
        if seed != self.seed && self.num_seen > self.capacity {
            return Err(ENNError::InvalidParameter(
                "seed is fixed once the reservoir starts replacing rows".into(),
            ));
        }
        if seed != self.seed {
            self.seed = seed;
            self.rng = NumpyPcg64::from_seed(seed);
        }
        if capacity != self.capacity {
            let max_x = capacity * self.num_dim;
            let max_y = capacity * self.num_outputs;
            if self.xs.capacity() > max_x {
                self.xs.shrink_to(max_x);
            }
            if self.ys.capacity() > max_y {
                self.ys.shrink_to(max_y);
            }
            self.capacity = capacity;
        }
        Ok(())
    }

    pub fn push_rows(&mut self, x: &ArrayView2<f64>, y: &ArrayView2<f64>) -> Result<(), ENNError> {
        if x.nrows() != y.nrows() {
            return Err(ENNError::InvalidParameter(format!(
                "x has {} rows but y has {}",
                x.nrows(),
                y.nrows()
            )));
        }
        if x.ncols() != self.num_dim {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if y.ncols() != self.num_outputs {
            return Err(ENNError::InvalidParameter(format!(
                "y has {} columns, expected {}",
                y.ncols(),
                self.num_outputs
            )));
        }
        for i in 0..x.nrows() {
            let xr: Vec<f64> = x.row(i).iter().copied().collect();
            let yr: Vec<f64> = y.row(i).iter().copied().collect();
            self.push_row(&xr, &yr);
        }
        Ok(())
    }

    fn ensure_row_capacity(&mut self, next_rows: usize) {
        let need_y = next_rows * self.num_outputs;
        if self.disk_x.is_some() {
            if self.ys.capacity() < need_y {
                let cur_rows = self.ys.capacity() / self.num_outputs.max(1);
                let target_rows = (cur_rows.saturating_mul(2)).max(next_rows).max(256).min(self.capacity);
                self.ys.reserve_exact(target_rows * self.num_outputs - self.ys.len());
            }
            return;
        }
        let need_x = next_rows * self.num_dim;
        if self.xs.capacity() >= need_x {
            return;
        }
        let cur_rows = self.xs.capacity() / self.num_dim.max(1);
        let target_rows = (cur_rows.saturating_mul(2)).max(next_rows).max(256).min(self.capacity);
        self.xs.reserve_exact(target_rows * self.num_dim - self.xs.len());
        self.ys.reserve_exact(target_rows * self.num_outputs - self.ys.len());
    }

    pub fn push_row(&mut self, x: &[f64], y: &[f64]) {
        if self.len < self.capacity {
            self.ensure_row_capacity(self.len + 1);
            if let Some(ref file) = self.disk_x {
                let _ = write_x_slot(file, self.len, self.num_dim, x);
                if (self.len + 1) == self.capacity || (self.len + 1).is_multiple_of(512) {
                    ennbo_bpann::lsm::advise::fadvise_dontneed(file, 0, 0);
                }
            } else {
                self.xs.extend_from_slice(x);
            }
            self.ys.extend_from_slice(y);
            self.slots.push(self.num_seen);
            self.len += 1;
        } else {
            let slot = self.rng.integers_high(self.num_seen as u64 + 1) as usize;
            if slot < self.capacity {
                if let Some(ref file) = self.disk_x {
                    let _ = write_x_slot(file, slot, self.num_dim, x);
                } else {
                    self.xs[slot * self.num_dim..(slot + 1) * self.num_dim].copy_from_slice(x);
                }
                self.ys[slot * self.num_outputs..(slot + 1) * self.num_outputs].copy_from_slice(y);
                self.slots[slot] = self.num_seen;
            }
        }
        self.num_seen += 1;
    }

    pub(crate) fn state(&self) -> ReservoirState {
        ReservoirState {
            seed: self.seed,
            capacity: self.capacity,
            num_seen: self.num_seen,
            rng: self.rng.words(),
            slots: self.slots.clone(),
        }
    }

    pub(crate) fn fits(&self, s: &ReservoirState, num_rows: usize) -> bool {
        s.seed == self.seed
            && s.capacity == self.capacity
            && s.num_seen <= num_rows
            && s.slots.len() == s.num_seen.min(s.capacity)
            && s.slots.iter().all(|&i| i < s.num_seen)
    }

    pub(crate) fn restore(&mut self, s: &ReservoirState, x: &[f64], y: &[f64]) {
        let n = s.slots.len();
        self.xs.clear();
        self.ys.clear();
        self.ensure_row_capacity(n);
        if let Some(ref file) = self.disk_x {
            if n > 0 {
                let _ = write_x_rows(file, self.num_dim, &x[..n * self.num_dim]);
                ennbo_bpann::lsm::advise::fadvise_dontneed(file, 0, 0);
            }
        } else {
            self.xs.extend_from_slice(&x[..n * self.num_dim]);
        }
        self.ys.extend_from_slice(&y[..n * self.num_outputs]);
        self.len = n;
        self.num_seen = s.num_seen;
        self.slots.clone_from(&s.slots);
        self.rng = NumpyPcg64::from_words(s.rng);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn disk_backed_reservoir_matches_in_memory_and_keeps_xs_empty() {
        let dir = TempDir::new().unwrap();
        let d = 12;
        let cap = 8;
        let mut mem = RowReservoir::new(cap, d, 1, 7).unwrap();
        let mut disk = RowReservoir::new(cap, d, 1, 7).unwrap();
        disk.attach_disk_x(&dir.path().join("res.bin")).unwrap();
        for i in 0..40 {
            let x: Vec<f64> = (0..d).map(|j| (i * d + j) as f64 * 0.25).collect();
            let y = [i as f64 * 0.5];
            mem.push_row(&x, &y);
            disk.push_row(&x, &y);
        }
        assert!(disk.xs.is_empty());
        assert_eq!(disk.len(), mem.len());
        assert_eq!(disk.y(), mem.y());
        disk.with_x_slice(|got| assert_eq!(got, mem.x()));
        let mut stream_mem = Vec::new();
        let mut stream_disk = Vec::new();
        mem.write_x_to(&mut stream_mem).unwrap();
        disk.write_x_to(&mut stream_disk).unwrap();
        assert_eq!(stream_disk, stream_mem);
    }

    #[test]
    fn disk_slots_start_on_page_boundaries() {
        assert_eq!(disk_stride(1), DISK_PAGE);
        assert_eq!(disk_stride(512), DISK_PAGE);
        assert_eq!(disk_stride(513), 2 * DISK_PAGE);
        assert_eq!(disk_stride(1000), 2 * DISK_PAGE);
        let dir = TempDir::new().unwrap();
        let d = 1000;
        let mut disk = RowReservoir::new(3, d, 1, 1).unwrap();
        disk.attach_disk_x(&dir.path().join("res.bin")).unwrap();
        for i in 0..3 {
            disk.push_row(&vec![i as f64; d], &[0.0]);
        }
        let len = std::fs::metadata(dir.path().join("res.bin")).unwrap().len() as usize;
        assert_eq!(len, 3 * disk_stride(d));
        disk.with_x_slice(|got| assert_eq!(got[2 * d], 2.0));
    }
}
