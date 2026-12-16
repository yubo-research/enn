use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::BpannError;
use crate::lsm::block::{BlockSpan, BlockView, BLOCK_IO_PAGE};
use crate::lsm::coords::{coords_path, holds_leaves, Coords};
use crate::lsm::pinned_index::{scale_to_batch, PinnedIndex};
use crate::lsm::leaf::LeafLayout;
pub use crate::lsm::page_range::{PageRange, RunFile, MAX_COALESCED_BYTES, NODE_PAGE_BYTES};
pub use crate::lsm::node_id::{
    block_id, block_index, blocks_path, cells_path, is_block_id, pending_block_id,
    remove_node_files, BLOCK_BAND, BLOCK_INDEX_LIMIT, LEAF_BIT,
};
pub use crate::lsm::advise::{
    advise_writeback, advise_writeback_range, fadvise_dontneed, fadvise_random, fadvise_willneed, prefetch_file, Readahead,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KdNode {
    pub split_val: f64,
    pub left: u32,
    pub right: u32,
    pub dim: u16,
    pub _pad: u16,
}

pub const NODE_BYTES: usize = std::mem::size_of::<KdNode>();

impl KdNode {
    pub fn to_bytes(&self) -> [u8; NODE_BYTES] {
        let mut out = [0u8; NODE_BYTES];
        out[0..8].copy_from_slice(&self.split_val.to_ne_bytes());
        out[8..12].copy_from_slice(&self.left.to_ne_bytes());
        out[12..16].copy_from_slice(&self.right.to_ne_bytes());
        out[16..18].copy_from_slice(&self.dim.to_ne_bytes());
        out[18..20].copy_from_slice(&self._pad.to_ne_bytes());
        out
    }
}
pub(crate) const SEQ_PAGES_PER_RANDOM_READ: usize = 4;

pub(crate) fn whole_index_read_pays(index_pages: usize, requested_last_batch: usize, num_queries: usize) -> bool {
    if requested_last_batch == 0 {
        return index_pages * SEQ_PAGES_PER_RANDOM_READ <= num_queries;
    }
    index_pages <= SEQ_PAGES_PER_RANDOM_READ * requested_last_batch.min(index_pages)
}
const PAGE_KEY_SHIFT: u32 = 40;




pub use crate::error::io_err;

enum RunPages {
    Disk {
        nodes_mmap: Option<Mmap>,
        blocks_mmap: Option<Mmap>,
        leaves_file: File,
    },
    Memory {
        nodes: Vec<u8>,
        blocks: Vec<u8>,
        leaves: Vec<u8>,
    },
}

pub struct LsmRun {
    pub path_nodes: PathBuf,
    pub path_leaves: PathBuf,
    pub layout: LeafLayout,
    pub num_rows: usize,
    pub num_nodes: usize,
    pub num_leaves: usize,
    pub block_bytes: usize,
    pub root: u32,
    pub bbox_min: Vec<f64>,
    pub bbox_max: Vec<f64>,
    pub has_cells: bool,
    pub built_inv_scale: Option<Vec<f64>>,
    pages: RunPages,
    pub(crate) coords: Coords,
    pub(crate) node_pages_requested: std::sync::atomic::AtomicUsize,
    pub(crate) disk_leaf_reads: std::sync::atomic::AtomicUsize,
    pub(crate) last_batch_queries: std::sync::atomic::AtomicUsize,
    pub(crate) pinned: std::sync::OnceLock<PinnedIndex>,
}

pub const COLD_RUN_BYTES: usize = 4 << 20;
const BLOCK_WARM_BYTES: usize = 32 << 20;

pub(crate) struct MemoryRunBytes {
    pub(crate) nodes: Vec<u8>,
    pub(crate) blocks: Vec<u8>,
    pub(crate) leaves: Vec<u8>,
    pub(crate) coords: Vec<u8>,
}

pub struct RunShape {
    pub num_rows: usize,
    pub num_nodes: usize,
    pub num_leaves: usize,
    pub block_bytes: usize,
    pub root: u32,
    pub bbox_min: Vec<f64>,
    pub bbox_max: Vec<f64>,
}

impl LsmRun {
    fn has_nodes(shape: &RunShape) -> bool {
        shape.num_nodes > 0 && shape.root & LEAF_BIT == 0 && !is_block_id(shape.root)
    }

    pub(crate) fn files_complete(path_nodes: &Path, path_leaves: &Path, layout: &LeafLayout, shape: &RunShape) -> bool {
        let len = |p: &Path| fs::metadata(p).map(|m| m.len()).ok();
        let at_least = |p: &Path, want: usize| len(p).is_some_and(|have| have >= want as u64);
        let nodes = !Self::has_nodes(shape) || at_least(path_nodes, shape.num_nodes * NODE_BYTES);
        let blocks = shape.block_bytes == 0 || at_least(&blocks_path(path_nodes), shape.block_bytes);
        let leaves = at_least(path_leaves, shape.num_leaves * layout.page_bytes);
        let coords = len(&coords_path(path_leaves)).is_some_and(|have| holds_leaves(layout, shape.num_leaves, have));
        nodes && blocks && leaves && coords
    }

    pub fn open_shape(
        path_nodes: PathBuf,
        path_leaves: PathBuf,
        layout: LeafLayout,
        shape: RunShape,
    ) -> Result<Self, BpannError> {
        let nodes_mmap = if Self::has_nodes(&shape) {
            let nf = File::open(&path_nodes).map_err(io_err)?;
            let mm = unsafe { Mmap::map(&nf) }.map_err(io_err)?;
            let _ = mm.advise(memmap2::Advice::WillNeed);
            let _ = mm.advise(memmap2::Advice::Random);
            Some(mm)
        } else {
            None
        };
        let blocks_mmap = if shape.block_bytes > 0 {
            let bf = File::open(blocks_path(&path_nodes)).map_err(io_err)?;
            let mm = unsafe { Mmap::map(&bf) }.map_err(io_err)?;
            if shape.block_bytes <= BLOCK_WARM_BYTES {
                let _ = mm.advise(memmap2::Advice::WillNeed);
            }
            let _ = mm.advise(memmap2::Advice::Random);
            Some(mm)
        } else {
            None
        };
        let leaves_file = File::open(&path_leaves).map_err(io_err)?;
        fadvise_random(&leaves_file);
        let coords = Coords::open(&path_leaves)?;
        Ok(Self::assemble(
            path_nodes,
            path_leaves,
            layout,
            shape,
            RunPages::Disk {
                nodes_mmap,
                blocks_mmap,
                leaves_file,
            },
            coords,
        ))
    }

    pub(crate) fn in_memory(
        path_nodes: PathBuf,
        path_leaves: PathBuf,
        layout: LeafLayout,
        shape: RunShape,
        bytes: MemoryRunBytes,
    ) -> Self {
        let MemoryRunBytes { mut nodes, blocks, leaves, coords } = bytes;
        if !Self::has_nodes(&shape) {
            nodes.clear();
        }
        Self::assemble(
            path_nodes,
            path_leaves,
            layout,
            shape,
            RunPages::Memory {
                nodes,
                blocks,
                leaves,
            },
            Coords::Memory(coords),
        )
    }

    fn assemble(
        path_nodes: PathBuf,
        path_leaves: PathBuf,
        layout: LeafLayout,
        shape: RunShape,
        pages: RunPages,
        coords: Coords,
    ) -> Self {
        Self {
            path_nodes,
            path_leaves,
            layout,
            num_rows: shape.num_rows,
            num_nodes: shape.num_nodes,
            num_leaves: shape.num_leaves,
            block_bytes: shape.block_bytes,
            root: shape.root,
            bbox_min: shape.bbox_min,
            bbox_max: shape.bbox_max,
            has_cells: false,
            built_inv_scale: None,
            pages,
            coords,
            node_pages_requested: std::sync::atomic::AtomicUsize::new(0),
            disk_leaf_reads: std::sync::atomic::AtomicUsize::new(0),
            last_batch_queries: std::sync::atomic::AtomicUsize::new(0),
            pinned: std::sync::OnceLock::new(),
        }
    }

    pub fn is_in_memory(&self) -> bool {
        matches!(self.pages, RunPages::Memory { .. })
    }

    pub(crate) fn index_file_lens(&self) -> Option<(usize, usize)> {
        let RunPages::Disk { nodes_mmap, blocks_mmap, .. } = &self.pages else {
            return None;
        };
        Some((nodes_mmap.as_ref().map_or(0, |m| m.len()), blocks_mmap.as_ref().map_or(0, |m| m.len())))
    }

    pub fn memory_page_bytes(&self) -> usize {
        match &self.pages {
            RunPages::Disk { .. } => 0,
            RunPages::Memory {
                nodes,
                blocks,
                leaves,
            } => leaves.len() + blocks.len() + nodes.len() + self.coords.memory_bytes(),
        }
    }

    fn write_page_files(&self) -> Result<(), BpannError> {
        let RunPages::Memory {
            nodes,
            blocks,
            leaves,
        } = &self.pages
        else {
            return Ok(());
        };
        fs::write(&self.path_nodes, nodes).map_err(io_err)?;
        if !blocks.is_empty() {
            fs::write(blocks_path(&self.path_nodes), blocks).map_err(io_err)?;
        }
        if let Coords::Memory(coords) = &self.coords {
            fs::write(coords_path(&self.path_leaves), coords).map_err(io_err)?;
        }
        fs::write(&self.path_leaves, leaves).map_err(io_err)?;
        Ok(())
    }

    pub fn persist_to_disk(&mut self) -> Result<(), BpannError> {
        if !self.is_in_memory() {
            return Ok(());
        }
        if !self.path_leaves.exists() {
            self.write_page_files()?;
        }
        let shape = RunShape {
            num_rows: self.num_rows,
            num_nodes: self.num_nodes,
            num_leaves: self.num_leaves,
            block_bytes: self.block_bytes,
            root: self.root,
            bbox_min: self.bbox_min.clone(),
            bbox_max: self.bbox_max.clone(),
        };
        let reopened = Self::open_shape(
            self.path_nodes.clone(),
            self.path_leaves.clone(),
            self.layout,
            shape,
        )?;
        self.pages = reopened.pages;
        self.coords = reopened.coords;
        Ok(())
    }

    #[inline]
    pub fn box_sq_dist(&self, query: &[f64], inv_scale: &[f64]) -> f64 {
        crate::distance::box_sq_dist(query, &self.bbox_min, &self.bbox_max, inv_scale)
    }

    #[inline]
    pub fn node(&self, idx: u32) -> KdNode {
        let off = idx as usize * NODE_BYTES;
        let nodes: &[u8] = match (&self.pages, self.pinned.get()) {
            (_, Some(p)) if p.covers(RunFile::Nodes, off + NODE_BYTES) => p.nodes(),
            (RunPages::Disk { nodes_mmap, .. }, _) => nodes_mmap.as_deref().unwrap_or(&[]),
            (RunPages::Memory { nodes, .. }, _) => nodes,
        };
        debug_assert!(off + NODE_BYTES <= nodes.len());
        unsafe { std::ptr::read_unaligned(nodes.as_ptr().add(off) as *const KdNode) }
    }

    #[inline]
    pub fn leaf_offset(&self, leaf_id: u32) -> u64 {
        (leaf_id as u64) * (self.layout.page_bytes as u64)
    }

    pub fn leaf_range(&self, leaf_id: u32) -> PageRange {
        PageRange {
            file: RunFile::Leaves,
            off: self.leaf_offset(leaf_id) as usize,
            len: self.layout.page_bytes,
        }
    }

    pub fn block(&self, addr: u32) -> BlockView<'_> {
        let span = BlockSpan::from_addr(addr);
        let bytes: &[u8] = match (&self.pages, self.pinned.get()) {
            (_, Some(p)) if p.covers(RunFile::Blocks, span.end()) => p.blocks(),
            (RunPages::Disk { blocks_mmap, .. }, _) => blocks_mmap.as_deref().unwrap_or(&[]),
            (RunPages::Memory { blocks, .. }, _) => blocks,
        };
        BlockView::new(&bytes[span.offset..span.end().min(bytes.len())])
    }

    pub fn block_page(addr: u32) -> usize {
        let span = BlockSpan::from_addr(addr);
        (BLOCK_BAND << PAGE_KEY_SHIFT) | (span.first_page << 1) | (span.pages - 1)
    }

    pub fn node_page(idx: u32) -> usize {
        idx as usize * NODE_BYTES / NODE_PAGE_BYTES
    }

    pub fn node_page_range(page_key: usize) -> PageRange {
        let band = page_key >> PAGE_KEY_SHIFT;
        let page = page_key & ((1usize << PAGE_KEY_SHIFT) - 1);
        if band == BLOCK_BAND {
            PageRange {
                file: RunFile::Blocks,
                off: (page >> 1) * BLOCK_IO_PAGE,
                len: ((page & 1) + 1) * BLOCK_IO_PAGE,
            }
        } else {
            PageRange {
                file: RunFile::Nodes,
                off: page * NODE_PAGE_BYTES,
                len: NODE_PAGE_BYTES,
            }
        }
    }

    pub fn prefetch_range(&self, range: PageRange) {
        let RunPages::Disk {
            nodes_mmap,
            blocks_mmap,
            leaves_file,
        } = &self.pages
        else {
            return;
        };
        let mm = match range.file {
            RunFile::Leaves => {
                fadvise_willneed(leaves_file, range.off as u64, range.len as u64);
                return;
            }
            RunFile::Blocks => blocks_mmap.as_ref(),
            RunFile::Nodes => nodes_mmap.as_ref(),
        };
        if let Some(mm) = mm {
            if range.off < mm.len() {
                let len = range.len.min(mm.len() - range.off);
                let _ = mm.advise_range(memmap2::Advice::WillNeed, range.off, len);
            }
        }
    }

    pub fn read_leaf(&self, leaf_id: u32, buf: &mut [u8]) -> Result<(), BpannError> {
        let off = self.leaf_offset(leaf_id);
        let page = self.layout.page_bytes;
        match &self.pages {
            RunPages::Disk { leaves_file, .. } => leaves_file
                .read_exact_at(&mut buf[..page], off)
                .map_err(io_err),
            RunPages::Memory { leaves, .. } => {
                let start = off as usize;
                buf[..page].copy_from_slice(&leaves[start..start + page]);
                Ok(())
            }
        }
    }

    pub(crate) fn leaf_bytes<'a>(&'a self, leaf_id: u32, buf: &'a mut [u8]) -> Result<&'a [u8], BpannError> {
        let off = self.leaf_offset(leaf_id);
        let page = self.layout.page_bytes;
        match &self.pages {
            RunPages::Disk { leaves_file, .. } => {
                self.disk_leaf_reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                leaves_file.read_exact_at(&mut buf[..page], off).map_err(io_err)?;
                Ok(&buf[..page])
            }
            RunPages::Memory { leaves, .. } => {
                let start = off as usize;
                Ok(&leaves[start..start + page])
            }
        }
    }

    pub fn leaf_stream(&self) -> Result<LeafStream, BpannError> {
        Ok(match &self.pages {
            RunPages::Disk { .. } => {
                let f = File::open(&self.path_leaves).map_err(io_err)?;
                let len = (self.num_leaves * self.layout.page_bytes) as u64;
                let mut ahead = Readahead::default();
                ahead.advance(&f, 0, len);
                LeafStream::Disk {
                    r: std::io::BufReader::with_capacity(LEAF_STREAM_BUF_BYTES, f),
                    ahead,
                    pos: 0,
                    len,
                }
            }
            RunPages::Memory { .. } => LeafStream::Memory { next_leaf: 0 },
        })
    }

    pub fn release_leaves_cache(&self) {
        if let RunPages::Disk { leaves_file, .. } = &self.pages {
            fadvise_dontneed(
                leaves_file,
                0,
                (self.num_leaves * self.layout.page_bytes) as u64,
            );
        }
        self.coords.release_all();
    }

    pub(crate) fn leaves_file(&self) -> Option<&File> {
        match &self.pages {
            RunPages::Disk { leaves_file, .. } => Some(leaves_file),
            RunPages::Memory { .. } => None,
        }
    }

    pub fn delete_files(&self) {
        if self.is_in_memory() {
            if self.has_cells {
                let _ = fs::remove_file(cells_path(&self.path_nodes));
            }
            return;
        }
        remove_node_files(&self.path_nodes);
        let _ = fs::remove_file(&self.path_leaves);
        let _ = fs::remove_file(coords_path(&self.path_leaves));
    }

    pub fn nodes_bytes(&self) -> usize {
        self.num_nodes * NODE_BYTES + self.block_bytes
    }

    pub fn note_node_pages_requested(&self, pages: usize) {
        self.node_pages_requested.fetch_add(pages, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn prefetch_index_for_batch(&self, num_queries: usize) {
        let requested = scale_to_batch(
            self.node_pages_requested.swap(0, std::sync::atomic::Ordering::Relaxed),
            self.last_batch_queries.swap(num_queries, std::sync::atomic::Ordering::Relaxed),
            num_queries,
        );
        let unpinned = self.nodes_bytes().saturating_sub(self.pinned_index_bytes());
        if self.index_resident() || !whole_index_read_pays(unpinned.div_ceil(NODE_PAGE_BYTES), requested, num_queries) {
            return;
        }
        let (nodes_from, blocks_from) = self.pinned.get().map_or((0, 0), |p| (p.nodes().len(), p.blocks().len()));
        self.prefetch_whole(RunFile::Nodes, nodes_from, self.num_nodes * NODE_BYTES);
        self.prefetch_whole(RunFile::Blocks, blocks_from, self.block_bytes);
    }

    fn prefetch_whole(&self, file: RunFile, from: usize, len: usize) {
        for off in (from..len).step_by(MAX_COALESCED_BYTES) {
            self.prefetch_range(PageRange { file, off, len: MAX_COALESCED_BYTES.min(len - off) });
        }
    }
}

pub(crate) fn runs_box(runs: &[LsmRun], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut lo = vec![f64::INFINITY; d];
    let mut hi = vec![f64::NEG_INFINITY; d];
    for run in runs.iter().filter(|r| r.num_rows > 0) {
        for j in 0..d {
            lo[j] = lo[j].min(run.bbox_min[j]);
            hi[j] = hi[j].max(run.bbox_max[j]);
        }
    }
    (lo, hi)
}

const LEAF_STREAM_BUF_BYTES: usize = 256 * 1024;

pub enum LeafStream {
    Disk {
        r: std::io::BufReader<File>,
        ahead: Readahead,
        pos: u64,
        len: u64,
    },
    Memory { next_leaf: u32 },
}

impl LeafStream {
    pub fn next_leaf(&mut self, run: &LsmRun, buf: &mut [u8]) -> Result<(), BpannError> {
        match self {
            Self::Disk { r, ahead, pos, len } => {
                use std::io::Read;
                *pos += run.layout.page_bytes as u64;
                ahead.advance(r.get_ref(), *pos, *len);
                r.read_exact(&mut buf[..run.layout.page_bytes]).map_err(io_err)
            }
            Self::Memory { next_leaf } => {
                run.read_leaf(*next_leaf, buf)?;
                *next_leaf += 1;
                Ok(())
            }
        }
    }

    pub fn release_consumed(&self, run: &LsmRun, leaves: usize) {
        if let Self::Disk { r, .. } = self {
            fadvise_dontneed(r.get_ref(), 0, (leaves * run.layout.page_bytes) as u64);
        }
    }
}

pub fn run_paths(dir: &Path, gen_id: u64) -> (PathBuf, PathBuf) {
    let pid = std::process::id();
    (
        dir.join(format!("lsm_{pid}_{gen_id}.nodes")),
        dir.join(format!("lsm_{pid}_{gen_id}.leaves")),
    )
}

#[cfg(test)]
mod tests {
    use super::{KdNode, LEAF_BIT, NODE_BYTES};
    use crate::lsm::leaf::{LeafLayout, RowBatch};

    #[test]
    fn box_distance_is_zero_inside_and_the_scaled_gap_outside() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut rows = RowBatch::with_capacity(2, 1, 3);
        for (id, x) in [[0.0, 0.0], [10.0, 1.0], [5.0, 0.5]].iter().enumerate() {
            rows.push(id as u32, x, &[0.0]);
        }
        let medium = crate::lsm::page_sink::RunMedium::Memory;
        let run = crate::lsm::build::build_run(dir.path(), 1, LeafLayout::new(2, 1), &rows, &[], &[1.0, 1.0], medium).unwrap();
        let inv = [1.0, 2.0];
        assert_eq!(run.box_sq_dist(&[3.0, 0.5], &inv), 0.0);
        assert_eq!(run.box_sq_dist(&[-1.0, 0.5], &inv), 1.0);
        assert_eq!(run.box_sq_dist(&[12.0, 3.0], &inv), 4.0 + 16.0);
        assert_eq!(run.box_sq_dist(&[f64::NAN, 0.5], &inv), 0.0);
        assert_eq!(run.box_sq_dist(&[1.0], &inv), 0.0);
    }

    #[test]
    fn node_bytes_match_the_in_memory_layout_and_zero_the_padding() {
        assert_eq!(std::mem::offset_of!(KdNode, left), 8);
        assert_eq!(std::mem::offset_of!(KdNode, right), 12);
        assert_eq!(std::mem::offset_of!(KdNode, dim), 16);
        assert_eq!(std::mem::offset_of!(KdNode, _pad), 18);
        let node = KdNode {
            split_val: -1.25e-3,
            left: 7,
            right: LEAF_BIT | 3,
            dim: 9,
            _pad: 0,
        };
        let bytes = node.to_bytes();
        assert!(bytes[20..NODE_BYTES].iter().all(|&b| b == 0));
        let back: KdNode = unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<KdNode>()) };
        assert_eq!(back.split_val.to_bits(), node.split_val.to_bits());
        assert_eq!((back.left, back.right, back.dim), (node.left, node.right, node.dim));
    }
}

#[cfg(test)]
mod prefetch_rule_tests {
    use super::whole_index_read_pays;

    #[test]
    fn whole_index_read_pays_only_when_requests_cover_a_quarter_of_its_pages() {
        assert!(whole_index_read_pays(250, 0, 1_000));
        assert!(!whole_index_read_pays(251, 0, 1_000));
        assert!(whole_index_read_pays(870, 1_600, 1_000));
        assert!(whole_index_read_pays(870, 218, 1_000));
        assert!(!whole_index_read_pays(870, 200, 1_000));
        assert!(!whole_index_read_pays(845, 100, 1_000));
        assert!(whole_index_read_pays(1, 1, 1_000));
    }
}
