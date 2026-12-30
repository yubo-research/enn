use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;

use ndarray::ArrayView2;

use crate::error::ENNError;
use crate::numpy_pcg::NumpyPcg64;
use serde::{Deserialize, Serialize};

mod in_store;

fn f64_as_bytes(vals: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals)) }
}

fn f64_as_bytes_mut(vals: &mut [f64]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, std::mem::size_of_val(vals))
    }
}

fn disk_stride(num_dim: usize) -> usize {
    let page = ennbo_bpann::page::os_page_bytes();
    (num_dim * std::mem::size_of::<f64>()).div_ceil(page) * page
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SampleKey {
    seed: u64,
    capacity: usize,
    num_seen: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ReservoirState {
    pub seed: u64,
    pub capacity: usize,
    pub num_seen: usize,
    pub rng: [u64; 5],
    pub slots: Vec<usize>,
}

fn reserve_rows(v: &mut Vec<f64>, width: usize, next_rows: usize, max_rows: usize) {
    if v.capacity() >= next_rows * width {
        return;
    }
    let target = (v.capacity() / width.max(1)).saturating_mul(2).max(next_rows).max(256).min(max_rows);
    v.reserve_exact(target * width - v.len());
}

enum XRows {
    Memory(Vec<f64>),
    Disk(File),
}

fn disk_error(e: std::io::Error) -> ENNError {
    ENNError::io("reservoir rows on disk", e)
}

pub struct RowReservoir {
    num_dim: usize,
    num_outputs: usize,
    capacity: usize,
    seed: u64,
    rng: NumpyPcg64,
    xs: XRows,
    ys: Vec<f64>,
    len: usize,
    num_seen: usize,
    slots: Vec<usize>,
    values_deferred: bool,
    values_kept_by_store: bool,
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
            xs: XRows::Memory(Vec::new()),
            ys: Vec::new(),
            len: 0,
            num_seen: 0,
            slots: Vec::new(),
            values_deferred: false,
            values_kept_by_store: false,
        })
    }

    pub(crate) fn attach_disk_x(&mut self, path: &Path) -> Result<(), ENNError> {
        let path_error = |e: std::io::Error| ENNError::io(path.display(), e);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(path_error)?;
        if let XRows::Memory(xs) = &self.xs {
            if self.len > 0 {
                write_x_rows(&file, self.num_dim, &xs[..self.len * self.num_dim]).map_err(path_error)?;
                ennbo_bpann::lsm::advise::fadvise_dontneed(&file, 0, 0);
            }
        }
        self.xs = XRows::Disk(file);
        Ok(())
    }

    pub(crate) fn with_x_slice<R>(&self, f: impl FnOnce(&[f64]) -> R) -> Result<R, ENNError> {
        if self.values_deferred {
            return Err(ENNError::Internal(
                "the values of the sampled rows have not been read from the store".into(),
            ));
        }
        match &self.xs {
            XRows::Memory(xs) => Ok(f(&xs[..self.len * self.num_dim])),
            XRows::Disk(file) => {
                let d = self.num_dim;
                let mut buf = vec![0.0f64; self.len * d];
                for_each_x_row(file, d, self.len, |slot, row| {
                    buf[slot * d..(slot + 1) * d].copy_from_slice(row);
                    Ok(())
                })
                .map_err(disk_error)?;
                let out = f(&buf);
                drop(buf);
                ennbo_bpann::lsm::advise::fadvise_dontneed(file, 0, 0);
                ennbo_bpann::heap::release_free_heap();
                Ok(out)
            }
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

    pub fn x(&self) -> Result<Vec<f64>, ENNError> {
        self.with_x_slice(<[f64]>::to_vec)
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
            if let XRows::Memory(xs) = &mut self.xs {
                if xs.capacity() > max_x {
                    xs.shrink_to(max_x);
                }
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
            self.push_row(&xr, &yr)?;
        }
        Ok(())
    }

    fn ensure_row_capacity(&mut self, next_rows: usize) {
        if let XRows::Memory(xs) = &mut self.xs {
            reserve_rows(xs, self.num_dim, next_rows, self.capacity);
        }
        reserve_rows(&mut self.ys, self.num_outputs, next_rows, self.capacity);
    }

    fn put_x(&mut self, slot: usize, x: &[f64]) -> Result<(), ENNError> {
        let d = self.num_dim;
        match &mut self.xs {
            XRows::Memory(xs) if slot * d == xs.len() => xs.extend_from_slice(x),
            XRows::Memory(xs) => xs[slot * d..(slot + 1) * d].copy_from_slice(x),
            XRows::Disk(file) => {
                write_x_slot(file, slot, d, x).map_err(disk_error)?;
                if (slot + 1) == self.capacity || (slot + 1).is_multiple_of(512) {
                    ennbo_bpann::lsm::advise::fadvise_dontneed(file, 0, 0);
                }
            }
        }
        Ok(())
    }

    pub fn push_row(&mut self, x: &[f64], y: &[f64]) -> Result<(), ENNError> {
        if let Some(slot) = self.next_slot() {
            if !self.values_deferred {
                self.put_row(slot, x, y)?;
            }
            self.record_slot(slot);
        }
        self.num_seen += 1;
        Ok(())
    }

    pub(crate) fn skip_rows(&mut self, n: usize) {
        self.values_deferred |= n > 0;
        for _ in 0..n {
            if let Some(slot) = self.next_slot() {
                self.record_slot(slot);
            }
            self.num_seen += 1;
        }
    }

    fn next_slot(&mut self) -> Option<usize> {
        if self.len < self.capacity {
            return Some(self.len);
        }
        let slot = self.rng.integers_high(self.num_seen as u64 + 1) as usize;
        (slot < self.capacity).then_some(slot)
    }

    fn record_slot(&mut self, slot: usize) {
        if slot == self.len {
            self.slots.push(self.num_seen);
            self.len += 1;
        } else {
            self.slots[slot] = self.num_seen;
        }
    }

    fn put_row(&mut self, slot: usize, x: &[f64], y: &[f64]) -> Result<(), ENNError> {
        let m = self.num_outputs;
        self.ensure_row_capacity(slot + 1);
        self.put_x(slot, x)?;
        if slot * m == self.ys.len() {
            self.ys.extend_from_slice(y);
        } else {
            self.ys[slot * m..(slot + 1) * m].copy_from_slice(y);
        }
        Ok(())
    }

    pub(crate) fn defer_values(&mut self) {
        self.values_deferred = self.len > 0;
    }

    pub(crate) fn load_deferred_values(
        &mut self,
        mut rows_at: impl FnMut(&[usize]) -> Result<(Vec<f64>, Vec<f64>), ENNError>,
    ) -> Result<(), ENNError> {
        if !self.values_deferred {
            return Ok(());
        }
        let (d, m) = (self.num_dim, self.num_outputs);
        self.ys.clear();
        if let XRows::Memory(xs) = &mut self.xs {
            xs.clear();
        }
        let slots = self.slots.clone();
        for (c, ids) in slots.chunks(READ_CHUNK_ROWS).enumerate() {
            let (x, y) = rows_at(ids)?;
            for i in 0..ids.len() {
                self.put_row(c * READ_CHUNK_ROWS + i, &x[i * d..(i + 1) * d], &y[i * m..(i + 1) * m])?;
            }
        }
        self.values_deferred = false;
        Ok(())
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

    pub(crate) fn key(&self) -> SampleKey {
        SampleKey {
            seed: self.seed,
            capacity: self.capacity,
            num_seen: self.num_seen,
        }
    }

    pub(crate) fn fits(&self, s: &ReservoirState, num_rows: usize) -> bool {
        s.seed == self.seed
            && s.capacity == self.capacity
            && s.num_seen <= num_rows
            && s.slots.len() == s.num_seen.min(s.capacity)
            && s.slots.iter().all(|&i| i < s.num_seen)
    }

    pub(crate) fn restore(&mut self, s: &ReservoirState) {
        self.len = s.slots.len();
        self.num_seen = s.num_seen;
        self.slots.clone_from(&s.slots);
        self.rng = NumpyPcg64::from_words(s.rng);
        self.defer_values();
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
            mem.push_row(&x, &y).unwrap();
            disk.push_row(&x, &y).unwrap();
        }
        assert!(matches!(disk.xs, XRows::Disk(_)));
        assert_eq!(disk.len(), mem.len());
        assert_eq!(disk.y(), mem.y());
        disk.with_x_slice(|got| assert_eq!(got, mem.x().unwrap())).unwrap();
    }

    #[test]
    fn disk_slots_start_on_page_boundaries() {
        let page = ennbo_bpann::page::os_page_bytes();
        let per_page = page / 8;
        assert_eq!(disk_stride(1), page);
        assert_eq!(disk_stride(per_page), page);
        assert_eq!(disk_stride(per_page + 1), 2 * page);
        let dir = TempDir::new().unwrap();
        let d = 1000;
        let mut disk = RowReservoir::new(3, d, 1, 1).unwrap();
        disk.attach_disk_x(&dir.path().join("res.bin")).unwrap();
        for i in 0..3 {
            disk.push_row(&vec![i as f64; d], &[0.0]).unwrap();
        }
        let len = std::fs::metadata(dir.path().join("res.bin")).unwrap().len() as usize;
        assert_eq!(len, 3 * disk_stride(d));
        disk.with_x_slice(|got| assert_eq!(got[2 * d], 2.0)).unwrap();
    }

    #[test]
    fn a_damaged_disk_file_is_reported_instead_of_read_as_zeros() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("res.bin");
        let mut disk = RowReservoir::new(5, 3, 1, 1).unwrap();
        disk.attach_disk_x(&path).unwrap();
        for i in 0..5 {
            disk.push_row(&[1.0 + i as f64, 2.0, 3.0], &[0.0]).unwrap();
        }
        assert_eq!(&disk.x().unwrap()[..3], &[1.0, 2.0, 3.0]);
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(0).unwrap();
        let err = disk.x().unwrap_err();
        assert!(err.to_string().contains("reservoir rows on disk"), "{err}");
        assert!(disk.with_x_slice(|_| ()).is_err());
    }

    #[test]
    fn a_restored_sample_continues_like_the_original_and_reads_its_values_only_on_request() {
        let row = |i: usize| ([i as f64, 0.5 * i as f64], [-(i as f64)]);
        let push = |r: &mut RowReservoir, range: std::ops::Range<usize>| {
            for i in range {
                r.push_row(&row(i).0, &row(i).1).unwrap();
            }
        };
        let rows_at = |ids: &[usize]| {
            let xs = ids.iter().flat_map(|&i| row(i).0).collect();
            Ok((xs, ids.iter().flat_map(|&i| row(i).1).collect()))
        };
        for on_disk in [false, true] {
            let dir = TempDir::new().unwrap();
            let mut live = RowReservoir::new(100, 2, 1, 7).unwrap();
            push(&mut live, 0..900);
            let mut resumed = RowReservoir::new(100, 2, 1, 7).unwrap();
            if on_disk {
                resumed.attach_disk_x(&dir.path().join("res.bin")).unwrap();
            }
            resumed.restore(&live.state());
            push(&mut live, 900..1500);
            resumed.skip_rows(300);
            push(&mut resumed, 1200..1500);
            assert_eq!(resumed.state(), live.state());
            assert!(resumed.x().unwrap_err().to_string().contains("not been read"));
            resumed.load_deferred_values(rows_at).unwrap();
            push(&mut live, 1500..2000);
            push(&mut resumed, 1500..2000);
            assert_eq!(resumed.x().unwrap(), live.x().unwrap());
            assert_eq!(resumed.y(), live.y());
        }
    }
}
