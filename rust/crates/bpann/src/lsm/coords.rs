use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::error::{io_err, BpannError};
use crate::lsm::advise::fadvise_dontneed;
use crate::lsm::leaf::{LeafLayout, RowBatch};

pub fn coords_path(path_leaves: &Path) -> PathBuf {
    path_leaves.with_extension("coords")
}

pub(crate) const fn block_bytes(layout: &LeafLayout) -> usize {
    layout.capacity * layout.num_dim * 8
}

pub(crate) fn holds_leaves(layout: &LeafLayout, num_leaves: usize, len: u64) -> bool {
    let row = (layout.num_dim * 8) as u64;
    let block = block_bytes(layout) as u64;
    if num_leaves == 0 || row == 0 {
        return len == 0;
    }
    let full = (num_leaves as u64 - 1) * block;
    len > full && len <= full + block && (len - full).is_multiple_of(row)
}

pub(crate) fn fill_block(layout: &LeafLayout, batch: &RowBatch, indices: &[usize], block: &mut [u8]) {
    let d = layout.num_dim;
    block[..block_bytes(layout)].fill(0);
    for (k, &idx) in indices.iter().enumerate() {
        for (j, &v) in batch.x_row(idx).iter().enumerate() {
            let off = (k * d + j) * 8;
            block[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
    }
}

pub(crate) fn unpack_rows(layout: &LeafLayout, page: &[u8], block: &[u8], out: &mut RowBatch) {
    let (d, m) = (layout.num_dim, layout.num_metrics);
    let count = u32::from_le_bytes(page[0..4].try_into().unwrap()) as usize;
    let mut x = vec![0.0f64; d];
    let mut y = vec![0.0f64; m];
    for k in 0..count {
        let row = layout.header_bytes + k * layout.row_bytes;
        let id = u32::from_le_bytes(page[row..row + 4].try_into().unwrap());
        for (j, xj) in x.iter_mut().enumerate() {
            let off = (k * d + j) * 8;
            *xj = f64::from_le_bytes(block[off..off + 8].try_into().unwrap());
        }
        if layout.inline_y {
            let y0 = row + 4 + 2 * d;
            for (t, yt) in y.iter_mut().enumerate() {
                *yt = f64::from_le_bytes(page[y0 + 8 * t..y0 + 8 * t + 8].try_into().unwrap());
            }
        }
        out.push(id, &x, &y);
    }
}

pub(crate) fn unpack_span(layout: &LeafLayout, pages: &[u8], blocks: &[u8], out: &mut RowBatch) {
    for (page, block) in pages.chunks_exact(layout.page_bytes).zip(blocks.chunks_exact(block_bytes(layout))) {
        unpack_rows(layout, page, block, out);
    }
}

pub(crate) enum Coords {
    Disk(File, u64),
    Memory(Vec<u8>),
}

impl Coords {
    pub(crate) fn open(path_leaves: &Path) -> Result<Self, BpannError> {
        let f = File::open(coords_path(path_leaves)).map_err(io_err)?;
        let len = f.metadata().map_err(io_err)?.len();
        Ok(Self::Disk(f, len))
    }

    pub(crate) fn len(&self) -> u64 {
        match self {
            Self::Disk(_, len) => *len,
            Self::Memory(v) => v.len() as u64,
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Disk(..) => 0,
            Self::Memory(v) => v.len(),
        }
    }

    pub(crate) fn read_span(&self, layout: &LeafLayout, first_leaf: u64, leaves: u64, buf: &mut Vec<u8>) -> Result<(), BpannError> {
        let bb = block_bytes(layout) as u64;
        let start = first_leaf * bb;
        buf.clear();
        buf.resize((leaves * bb) as usize, 0);
        let have = self.len().saturating_sub(start).min(leaves * bb) as usize;
        match self {
            Self::Disk(f, _) => f.read_exact_at(&mut buf[..have], start).map_err(io_err),
            Self::Memory(v) => {
                let start = start as usize;
                buf[..have].copy_from_slice(&v[start..start + have]);
                Ok(())
            }
        }
    }

    pub(crate) fn release_leaves(&self, layout: &LeafLayout, from_leaf: u64, to_leaf: u64) {
        let bb = block_bytes(layout) as u64;
        if let (Self::Disk(f, _), true) = (self, to_leaf > from_leaf) {
            fadvise_dontneed(f, from_leaf * bb, (to_leaf - from_leaf) * bb);
        }
    }

    pub(crate) fn release_all(&self) {
        if let Self::Disk(f, _) = self {
            fadvise_dontneed(f, 0, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacked_rows_carry_the_exact_coordinates_that_the_int16_codes_round() {
        let d = 3;
        let layout = LeafLayout::new(d, 1);
        let mut batch = RowBatch::with_capacity(d, 1, 5);
        let pts = [[1.0 / 3.0, 2.0 / 3.0, 0.1], [0.7, 1e-9, -2.5], [1.0 / 3.0, 2.0 / 3.0, 0.1], [0.123_456_789, 5.0, 3.0]];
        for (i, p) in pts.iter().enumerate() {
            batch.push(10 + i as u32, p, &[i as f64]);
        }
        let idx = [3usize, 0, 1, 2];
        let mut page = vec![0u8; layout.page_bytes];
        crate::lsm::leaf::pack_leaf(&layout, &batch, &idx, &mut page);
        let mut block = vec![0u8; block_bytes(&layout)];
        fill_block(&layout, &batch, &idx, &mut block);
        let mut out = RowBatch::with_capacity(d, 1, 4);
        unpack_rows(&layout, &page, &block, &mut out);
        for (k, &i) in idx.iter().enumerate() {
            assert_eq!(out.ids[k], batch.ids[i]);
            assert_eq!(out.x_row(k), batch.x_row(i), "row {k}: coordinates must round-trip bit for bit");
            assert_eq!(out.y_row(k), batch.y_row(i));
        }
    }

    #[test]
    fn a_short_last_block_reads_back_zero_padded_from_disk_and_memory() {
        let layout = LeafLayout::new(2, 1);
        let bb = block_bytes(&layout);
        let bytes: Vec<u8> = (0..bb + 40).map(|i| (i % 251) as u8).collect();
        let dir = tempfile::TempDir::new().unwrap();
        let leaves = dir.path().join("r.leaves");
        std::fs::write(coords_path(&leaves), &bytes).unwrap();
        for coords in [Coords::open(&leaves).unwrap(), Coords::Memory(bytes.clone())] {
            let mut buf = Vec::new();
            coords.read_span(&layout, 0, 2, &mut buf).unwrap();
            assert_eq!(&buf[..bytes.len()], &bytes[..]);
            assert!(buf[bytes.len()..].iter().all(|&b| b == 0) && buf.len() == 2 * bb);
        }
    }
}
