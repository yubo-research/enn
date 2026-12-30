use memmap2::MmapMut;
use ndarray::{Array2, ArrayView2, Axis};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use crate::error::BpannError;

pub(crate) const MMAP_GROW_ROWS: usize = 64;
const MMAP_GROW_MAX_BYTES: usize = 4 << 20;

pub(crate) fn map_random(file: &std::fs::File) -> Result<MmapMut, BpannError> {
    let map = unsafe { MmapMut::map_mut(file) }
        .map_err(crate::error::io_err)?;
    if !map.is_empty() {
        map.advise(memmap2::Advice::Random)
            .map_err(crate::error::io_err)?;
    }
    Ok(map)
}

fn reserve_tail(file: &File, new_len: u64) -> std::io::Result<()> {
    let old_len = file.metadata()?.len();
    if new_len <= old_len {
        return Ok(());
    }
    let reserved = match allocate_range(file, old_len, new_len - old_len) {
        Err(e) if e.raw_os_error() == Some(EOPNOTSUPP) => write_zeros(file, old_len, new_len),
        other => other,
    };
    if reserved.is_err() {
        let _ = file.set_len(old_len);
    }
    reserved
}

const EOPNOTSUPP: i32 = 95;

#[cfg(target_os = "linux")]
fn allocate_range(file: &File, offset: u64, len: u64) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> i32;
    }
    if unsafe { fallocate(file.as_raw_fd(), 0, offset as i64, len as i64) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(target_os = "linux"))]
fn allocate_range(_file: &File, _offset: u64, _len: u64) -> std::io::Result<()> {
    Err(std::io::Error::from_raw_os_error(EOPNOTSUPP))
}

fn write_zeros(file: &File, start: u64, end: u64) -> std::io::Result<()> {
    const CHUNK: u64 = 1 << 16;
    let zeros = vec![0u8; CHUNK.min(end - start) as usize];
    let mut at = start;
    while at < end {
        let n = (end - at).min(CHUNK) as usize;
        file.write_all_at(&zeros[..n], at)?;
        at += n as u64;
    }
    Ok(())
}

fn map_anonymous(len: usize) -> Result<MmapMut, BpannError> {
    MmapMut::map_anon(len).map_err(crate::error::io_err)
}

#[cfg(target_os = "linux")]
fn grow_anonymous(map: &mut MmapMut, new_len: usize) -> Result<(), BpannError> {
    if map.is_empty() {
        *map = map_anonymous(new_len)?;
        return Ok(());
    }
    unsafe { map.remap(new_len, memmap2::RemapOptions::new().may_move(true)) }.map_err(crate::error::io_err)
}

#[cfg(not(target_os = "linux"))]
fn grow_anonymous(map: &mut MmapMut, new_len: usize) -> Result<(), BpannError> {
    let mut grown = map_anonymous(new_len)?;
    grown[..map.len()].copy_from_slice(map);
    *map = grown;
    Ok(())
}

fn grown_len(row_bytes: usize, (len, nrows): (usize, usize), need_rows: usize) -> usize {
    if need_rows.saturating_mul(row_bytes) <= len {
        return len;
    }
    let cap_rows = (MMAP_GROW_MAX_BYTES / row_bytes.max(1)).max(MMAP_GROW_ROWS);
    let grow_rows = (need_rows - nrows).max(MMAP_GROW_ROWS).max((nrows / 8).min(cap_rows));
    (nrows + grow_rows).saturating_mul(row_bytes)
}

pub struct MmapColumnStore {
    pub ncols: usize,
    pub nrows: usize,
    file: Option<File>,
    mmap: MmapMut,
}

impl MmapColumnStore {
    pub(crate) fn row_bytes(&self) -> usize {
        self.ncols * std::mem::size_of::<f64>()
    }

    pub(crate) fn bytes_for_rows(&self, nrows: usize) -> usize {
        nrows.saturating_mul(self.row_bytes())
    }

    pub(crate) fn mapped_bytes(&self) -> usize {
        self.mmap.len()
    }

    pub(crate) fn mapped_bytes_for(&self, need_rows: usize) -> usize {
        grown_len(self.row_bytes(), (self.mmap.len(), self.nrows), need_rows)
    }

    pub(crate) fn mapped_bytes_when_filled(ncols: usize, nrows: usize, added: usize) -> usize {
        let row_bytes = ncols * std::mem::size_of::<f64>();
        let filled = if nrows == 0 { 0 } else { grown_len(row_bytes, (0, 0), nrows) };
        grown_len(row_bytes, (filled, nrows), nrows + added)
    }

    pub(crate) fn ensure_capacity(&mut self, need_rows: usize) -> Result<(), BpannError> {
        let new_len = self.mapped_bytes_for(need_rows);
        if new_len <= self.mmap.len() {
            return Ok(());
        }
        let Some(file) = &self.file else {
            return grow_anonymous(&mut self.mmap, new_len);
        };
        reserve_tail(file, new_len as u64)
            .map_err(crate::error::io_err)?;
        self.mmap = map_random(file)?;
        Ok(())
    }

    pub fn in_memory(ncols: usize) -> Result<Self, BpannError> {
        Ok(Self { ncols, nrows: 0, file: None, mmap: map_anonymous(0)? })
    }

    pub(crate) fn in_memory_zero_filled(ncols: usize, nrows: usize) -> Result<Self, BpannError> {
        let mut store = Self::in_memory(ncols)?;
        store.ensure_capacity(nrows)?;
        store.nrows = nrows;
        Ok(store)
    }

    pub fn mmap_open_or_create(
        path: PathBuf,
        ncols: usize,
        known_nrows: Option<usize>,
    ) -> Result<Self, BpannError> {
        if !path.exists() {
            let file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&path)
                .map_err(crate::error::io_err)?;
            drop(file);
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(crate::error::io_err)?;
        let len = file
            .metadata()
            .map_err(crate::error::io_err)?
            .len();
        let row_bytes = ncols * std::mem::size_of::<f64>();
        let nrows =
            known_nrows.unwrap_or_else(|| (len as usize).checked_div(row_bytes).unwrap_or(0));
        if known_nrows.is_some() && nrows * row_bytes > len as usize {
            return Err(BpannError::InvalidParameter(format!(
                "known_nrows {nrows} exceeds train file bytes {len}"
            )));
        }
        let mmap = map_random(&file)?;
        Ok(Self {
            ncols,
            nrows,
            file: Some(file),
            mmap,
        })
    }

    pub(crate) fn open_zero_filled(path: PathBuf, ncols: usize, nrows: usize) -> Result<Self, BpannError> {
        let mut store = Self::mmap_open_or_create(path, ncols, None)?;
        let need = store.bytes_for_rows(nrows);
        if let Some(file) = store.file.as_ref().filter(|_| store.mmap.len() < need) {
            file.set_len(need as u64).map_err(crate::error::io_err)?;
            store.mmap = map_random(file)?;
        }
        store.nrows = nrows;
        Ok(store)
    }

    pub(crate) fn write_row(&mut self, i: usize, row: &[f64]) -> Result<(), BpannError> {
        if i >= self.nrows || row.len() != self.ncols {
            return Err(BpannError::InvalidParameter(format!(
                "cannot write {} values to row {i} of {} rows with {} values",
                row.len(),
                self.nrows,
                self.ncols
            )));
        }
        let (start, len) = (i * self.row_bytes(), self.row_bytes());
        for (dst, v) in self.mmap[start..start + len].as_chunks_mut::<8>().0.iter_mut().zip(row) {
            dst.copy_from_slice(&v.to_ne_bytes());
        }
        Ok(())
    }

    pub(crate) fn pretouch(&mut self) {
        let page = crate::page::os_page_bytes();
        let len = self.mmap.len();
        let mut i = 0;
        while i < len {
            unsafe { std::ptr::write_volatile(self.mmap.as_mut_ptr().add(i), 0) };
            i += page;
        }
    }

    pub fn mmap_append(&mut self, rows: &ArrayView2<f64>) -> Result<(), BpannError> {
        if rows.nrows() == 0 {
            return Ok(());
        }
        if rows.ncols() != self.ncols {
            return Err(BpannError::InvalidShape {
                expected: vec![self.nrows, self.ncols],
                got: vec![rows.nrows(), rows.ncols()],
            });
        }
        let new_nrows = self.nrows + rows.nrows();
        self.ensure_capacity(new_nrows)?;
        let row_bytes = self.row_bytes();
        let offset = self.nrows * row_bytes;
        let n = rows.nrows() * self.ncols;
        let dst = &mut self.mmap[offset..offset + n * std::mem::size_of::<f64>()];

        if let Some(src) = rows.as_slice() {
            let src_bytes = unsafe {
                std::slice::from_raw_parts(
                    src.as_ptr() as *const u8,
                    n * std::mem::size_of::<f64>(),
                )
            };
            dst.copy_from_slice(src_bytes);
        } else {
            let dst_f64 =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f64, n) };
            for (i, row) in rows.axis_iter(Axis(0)).enumerate() {
                let row_dst = &mut dst_f64[i * self.ncols..(i + 1) * self.ncols];
                for (d, s) in row_dst.iter_mut().zip(row.iter()) {
                    *d = *s;
                }
            }
        }
        self.nrows = new_nrows;
        Ok(())
    }

    pub fn release_resident_pages(&mut self) -> Result<(), BpannError> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        if self.mmap.len() > (8 << 20) {
            crate::lsm::run::advise_writeback(file);
            crate::lsm::run::fadvise_dontneed(file, 0, self.mmap.len() as u64);
        }
        self.mmap = map_random(file)?;
        Ok(())
    }

    pub fn mmap_row_slice(&self, i: usize) -> Result<&[f64], BpannError> {
        if i >= self.nrows {
            return Err(BpannError::InvalidParameter(format!(
                "row {i} out of range [0, {})",
                self.nrows
            )));
        }
        let byte_start = i * self.row_bytes();
        let byte_end = byte_start + self.row_bytes();
        let bytes = &self.mmap[byte_start..byte_end];
        let slice: &[f64] =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f64, self.ncols) };
        Ok(slice)
    }

    pub fn read_row_into(&self, i: usize, dst: &mut [f64]) -> Result<(), BpannError> {
        if i >= self.nrows {
            return Err(BpannError::InvalidParameter(format!(
                "row {i} out of range [0, {})",
                self.nrows
            )));
        }
        if dst.len() != self.ncols {
            return Err(BpannError::InvalidShape {
                expected: vec![self.ncols],
                got: vec![dst.len()],
            });
        }
        let Some(file) = &self.file else {
            dst.copy_from_slice(self.mmap_row_slice(i)?);
            return Ok(());
        };
        let rb = self.row_bytes();
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, rb) };
        file.read_exact_at(bytes, (i * rb) as u64)
            .map_err(crate::error::io_err)
    }

    pub fn prefetch_rows(&self, rows: &mut Vec<u32>) {
        let page = crate::page::os_page_bytes();
        const MAX_SPAN: usize = 128 << 10;
        rows.sort_unstable();
        rows.dedup();
        let rb = self.row_bytes();
        let mut span: Option<(usize, usize)> = None;
        for &r in rows.iter().filter(|&&r| (r as usize) < self.nrows) {
            let start = r as usize * rb / page * page;
            let end = ((r as usize + 1) * rb).div_ceil(page) * page;
            span = match span {
                Some((s, e)) if start <= e && end - s <= MAX_SPAN => Some((s, e.max(end))),
                Some((s, e)) => {
                    self.advise_willneed(s, e);
                    Some((start, end))
                }
                None => Some((start, end)),
            };
        }
        if let Some((s, e)) = span {
            self.advise_willneed(s, e);
        }
    }

    pub(crate) fn prefetch_row_range(&self, rows: std::ops::Range<usize>) {
        self.advise_willneed(rows.start * self.row_bytes(), rows.end * self.row_bytes());
    }

    fn advise_willneed(&self, start: usize, end: usize) {
        let end = end.min(self.nrows * self.row_bytes());
        if let Some(file) = self.file.as_ref().filter(|_| start < end) {
            crate::lsm::advise::fadvise_willneed(file, start as u64, (end - start) as u64);
        }
    }

    pub fn mmap_gather(&self, indices: &[usize]) -> Result<Array2<f64>, BpannError> {
        let mut out = Array2::zeros((indices.len(), self.ncols));
        for (new_i, &old_i) in indices.iter().enumerate() {
            let mut row = out.row_mut(new_i);
            let dst = row.as_slice_mut().expect("contiguous gather row");
            self.read_row_into(old_i, dst)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use tempfile::TempDir;

    // Rows are written through the mapping, so a grown range must already own disk blocks:
    // a sparse tail turns a full disk into SIGBUS (process killed) instead of ENOSPC.
    #[test]
    fn every_growth_allocates_the_grown_range_before_rows_are_written() {
        use std::os::unix::fs::MetadataExt;
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("c.bin");
        let mut store = MmapColumnStore::mmap_open_or_create(path.clone(), 100, None).unwrap();
        let row = Array2::from_elem((1, 100), 1.5);
        for appended in 1..=6_000 {
            store.mmap_append(&row.view()).unwrap();
            let meta = std::fs::metadata(&path).unwrap();
            assert!(
                meta.blocks() * 512 >= meta.len(),
                "after {appended} rows the file is sparse: {} of {} bytes allocated",
                meta.blocks() * 512,
                meta.len()
            );
        }
        assert_eq!(store.mmap_row_slice(5_999).unwrap()[99], 1.5);
    }

    #[test]
    fn the_zero_fill_fallback_allocates_and_keeps_existing_bytes() {
        use std::os::unix::fs::MetadataExt;
        let f = tempfile::tempfile().unwrap();
        f.write_all_at(&[7u8; 10], 0).unwrap();
        write_zeros(&f, 10, 200_000).unwrap();
        let meta = f.metadata().unwrap();
        assert_eq!(meta.len(), 200_000);
        assert!(meta.blocks() * 512 >= meta.len(), "{} of {} bytes allocated", meta.blocks() * 512, meta.len());
        let mut head = [1u8; 12];
        f.read_exact_at(&mut head, 0).unwrap();
        assert_eq!(head, [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 0, 0]);
        reserve_tail(&f, 100).unwrap();
        assert_eq!(f.metadata().unwrap().len(), 200_000, "reserve never shrinks a file");
    }

    #[test]
    fn rows_in_memory_survive_growth_and_have_no_file() {
        let mut store = MmapColumnStore::in_memory(100).unwrap();
        assert!(store.file.is_none());
        for i in 0..20_000 {
            store.mmap_append(&Array2::from_elem((1, 100), i as f64).view()).unwrap();
        }
        store.write_row(7, &[-1.0; 100]).unwrap();
        store.release_resident_pages().unwrap();
        let mut buf = [0.0; 100];
        for (row, want) in [(0, 0.0), (7, -1.0), (19_999, 19_999.0)] {
            store.read_row_into(row, &mut buf).unwrap();
            assert_eq!((buf, store.mmap_row_slice(row).unwrap()), ([want; 100], &[want; 100][..]));
        }
        assert!(store.mmap_row_slice(20_000).is_err());
        let zeros = MmapColumnStore::in_memory_zero_filled(1, 3).unwrap();
        assert_eq!(zeros.mmap_gather(&[0, 2]).unwrap(), array![[0.0], [0.0]]);
    }

    #[test]
    fn row_bytes() {
        let dir = TempDir::new().unwrap();
        let store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("c.bin"), 2, None).unwrap();
        assert_eq!(store.row_bytes(), 16);
    }

    #[test]
    fn bytes_for_rows() {
        let dir = TempDir::new().unwrap();
        let store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("c.bin"), 2, None).unwrap();
        assert_eq!(store.bytes_for_rows(5), 80);
    }

    #[test]
    fn prefetch_rows_sorts_dedups_and_ignores_rows_past_the_end() {
        let dir = TempDir::new().unwrap();
        let mut store = MmapColumnStore::mmap_open_or_create(dir.path().join("c.bin"), 2, None).unwrap();
        store.mmap_append(&array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]].view()).unwrap();
        let mut rows = vec![2, 0, 2, 99];
        store.prefetch_rows(&mut rows);
        assert_eq!(rows, vec![0, 2, 99]);
        assert_eq!(store.mmap_row_slice(2).unwrap(), &[5.0, 6.0]);
    }

    #[test]
    fn ensure_capacity() {
        let dir = TempDir::new().unwrap();
        let mut store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("c.bin"), 2, None).unwrap();
        store.ensure_capacity(8).unwrap();
        store
            .mmap_append(&array![[1.0, 2.0], [3.0, 4.0]].view())
            .unwrap();
        assert_eq!(store.nrows, 2);
    }

    #[test]
    fn release_resident_pages_preserves_rows() {
        let dir = TempDir::new().unwrap();
        let mut store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("c.bin"), 2, None).unwrap();
        store
            .mmap_append(&array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]].view())
            .unwrap();
        store.release_resident_pages().unwrap();
        assert_eq!(store.mmap_row_slice(0).unwrap(), &[1.0, 2.0]);
        assert_eq!(store.mmap_row_slice(2).unwrap(), &[5.0, 6.0]);
        store.mmap_append(&array![[7.0, 8.0]].view()).unwrap();
        store.release_resident_pages().unwrap();
        assert_eq!(store.mmap_row_slice(3).unwrap(), &[7.0, 8.0]);
    }

    #[test]
    fn geometric_growth_caps_stride_and_preserves_rows() {
        let dir = TempDir::new().unwrap();
        let d = 100;
        let mut store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("g.bin"), d, None).unwrap();
        let mut row = Array2::zeros((1, d));
        let total = 7_000;
        for i in 0..total {
            row[[0, 0]] = i as f64;
            row[[0, d - 1]] = -(i as f64);
            store.mmap_append(&row.view()).unwrap();
        }
        assert_eq!(store.nrows, total);
        let mapped_rows = store.mmap.len() / store.row_bytes();
        assert!(mapped_rows >= total);
        assert!(mapped_rows - total <= super::MMAP_GROW_MAX_BYTES / store.row_bytes() + 1);
        let mut buf = vec![0.0; d];
        for i in [0, 63, 64, 511, 512, total - 1] {
            let s = store.mmap_row_slice(i).unwrap();
            assert_eq!((s[0], s[d - 1]), (i as f64, -(i as f64)));
            store.read_row_into(i, &mut buf).unwrap();
            assert_eq!(buf.as_slice(), s);
        }
    }
}
