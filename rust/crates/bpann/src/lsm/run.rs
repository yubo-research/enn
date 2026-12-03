use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::BpannError;
use crate::lsm::leaf::LeafLayout;

pub const LEAF_BIT: u32 = 1 << 31;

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
pub const NODE_PAGE_BYTES: usize = 4096;
pub const BAND_LEVELS: u32 = 7;
pub const BAND_SHIFT: u32 = 28;
pub const MAX_BANDS: usize = 8;
const BAND_INDEX_MASK: u32 = (1 << BAND_SHIFT) - 1;
const PAGE_KEY_SHIFT: u32 = 40;

#[inline]
pub fn node_band(id: u32) -> usize {
    ((id & !LEAF_BIT) >> BAND_SHIFT) as usize
}

#[inline]
pub fn band_node_id(band: usize, index: u32) -> u32 {
    debug_assert!(band < MAX_BANDS && index <= BAND_INDEX_MASK);
    ((band as u32) << BAND_SHIFT) | index
}

pub fn band_path(path_nodes: &Path, band: usize) -> PathBuf {
    if band == 0 {
        return path_nodes.to_path_buf();
    }
    let mut name = path_nodes.as_os_str().to_owned();
    name.push(format!(".b{band}"));
    PathBuf::from(name)
}

pub fn remove_node_files(path_nodes: &Path) {
    for band in 0..MAX_BANDS {
        let _ = fs::remove_file(band_path(path_nodes, band));
    }
}

pub fn fadvise_willneed(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_WILLNEED: i32 = 3;
        unsafe {
            posix_fadvise(file.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_WILLNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

pub fn fadvise_random(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_RANDOM: i32 = 1;
        unsafe {
            posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
    }
}

pub fn advise_writeback(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn sync_file_range(fd: i32, offset: i64, nbytes: i64, flags: u32) -> i32;
        }
        const SYNC_FILE_RANGE_WRITE: u32 = 2;
        unsafe {
            sync_file_range(file.as_raw_fd(), 0, 0, SYNC_FILE_RANGE_WRITE);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
    }
}

pub fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_DONTNEED: i32 = 4;
        unsafe {
            posix_fadvise(file.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

pub fn io_err(e: std::io::Error) -> BpannError {
    BpannError::InvalidParameter(e.to_string())
}

pub struct LsmRun {
    pub path_nodes: PathBuf,
    pub path_leaves: PathBuf,
    pub layout: LeafLayout,
    pub num_rows: usize,
    pub num_nodes: usize,
    pub num_leaves: usize,
    pub root: u32,
    pub bbox_min: Vec<f64>,
    pub bbox_max: Vec<f64>,
    nodes_mmaps: Vec<Mmap>,
    leaves_file: File,
}

pub const COLD_RUN_BYTES: usize = 16 << 20;

impl LsmRun {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        path_nodes: PathBuf,
        path_leaves: PathBuf,
        layout: LeafLayout,
        num_rows: usize,
        num_nodes: usize,
        num_leaves: usize,
        root: u32,
        bbox_min: Vec<f64>,
        bbox_max: Vec<f64>,
    ) -> Result<Self, BpannError> {
        let num_bands = if num_nodes > 0 && root & LEAF_BIT == 0 {
            node_band(root) + 1
        } else {
            0
        };
        let mut nodes_mmaps = Vec::with_capacity(num_bands);
        for band in 0..num_bands {
            let nf = File::open(band_path(&path_nodes, band)).map_err(io_err)?;
            let mm = unsafe { Mmap::map(&nf) }.map_err(io_err)?;
            let _ = mm.advise(memmap2::Advice::WillNeed);
            let _ = mm.advise(memmap2::Advice::Random);
            nodes_mmaps.push(mm);
        }
        let leaves_file = File::open(&path_leaves).map_err(io_err)?;
        fadvise_random(&leaves_file);
        Ok(Self {
            path_nodes,
            path_leaves,
            layout,
            num_rows,
            num_nodes,
            num_leaves,
            root,
            bbox_min,
            bbox_max,
            nodes_mmaps,
            leaves_file,
        })
    }

    #[inline]
    pub fn box_sq_dist(&self, query: &[f64], inv_scale: &[f64]) -> f64 {
        if self.bbox_min.len() != query.len() || self.bbox_max.len() != query.len() {
            return 0.0;
        }
        let mut lb = 0.0f64;
        for j in 0..query.len() {
            let gap = if query[j] < self.bbox_min[j] {
                self.bbox_min[j] - query[j]
            } else if query[j] > self.bbox_max[j] {
                query[j] - self.bbox_max[j]
            } else {
                0.0
            };
            let sgap = gap * inv_scale[j];
            lb += sgap * sgap;
        }
        lb
    }

    #[inline]
    pub fn node(&self, idx: u32) -> KdNode {
        let mm = &self.nodes_mmaps[node_band(idx)];
        let off = (idx & BAND_INDEX_MASK) as usize * NODE_BYTES;
        debug_assert!(off + NODE_BYTES <= mm.len());
        unsafe { std::ptr::read_unaligned(mm.as_ptr().add(off) as *const KdNode) }
    }

    #[inline]
    pub fn leaf_offset(&self, leaf_id: u32) -> u64 {
        (leaf_id as u64) * (self.layout.page_bytes as u64)
    }

    pub fn prefetch_leaf(&self, leaf_id: u32) {
        fadvise_willneed(
            &self.leaves_file,
            self.leaf_offset(leaf_id),
            self.layout.page_bytes as u64,
        );
    }

    pub fn node_page(idx: u32) -> usize {
        let page = (idx & BAND_INDEX_MASK) as usize * NODE_BYTES / NODE_PAGE_BYTES;
        (node_band(idx) << PAGE_KEY_SHIFT) | page
    }

    pub fn prefetch_node_page(&self, page_key: usize) {
        let band = page_key >> PAGE_KEY_SHIFT;
        let page = page_key & ((1usize << PAGE_KEY_SHIFT) - 1);
        if let Some(mm) = self.nodes_mmaps.get(band) {
            let off = page * NODE_PAGE_BYTES;
            if off < mm.len() {
                let len = NODE_PAGE_BYTES.min(mm.len() - off);
                let _ = mm.advise_range(memmap2::Advice::WillNeed, off, len);
            }
        }
    }

    pub fn read_leaf(&self, leaf_id: u32, buf: &mut [u8]) -> Result<(), BpannError> {
        let off = self.leaf_offset(leaf_id);
        self.leaves_file
            .read_exact_at(&mut buf[..self.layout.page_bytes], off)
            .map_err(io_err)
    }

    pub fn release_leaves_cache(&self) {
        fadvise_dontneed(
            &self.leaves_file,
            0,
            (self.num_leaves * self.layout.page_bytes) as u64,
        );
    }

    pub fn delete_files(&self) {
        remove_node_files(&self.path_nodes);
        let _ = fs::remove_file(&self.path_leaves);
    }

    pub fn nodes_bytes(&self) -> usize {
        self.num_nodes * NODE_BYTES
    }
}

pub fn run_paths(dir: &Path, gen_id: u64) -> (PathBuf, PathBuf) {
    let pid = std::process::id();
    (
        dir.join(format!("lsm_{pid}_{gen_id}.nodes")),
        dir.join(format!("lsm_{pid}_{gen_id}.leaves")),
    )
}
