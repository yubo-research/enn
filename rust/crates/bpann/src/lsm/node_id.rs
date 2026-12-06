use std::fs;
use std::path::{Path, PathBuf};

pub const LEAF_BIT: u32 = 1 << 31;
pub const BAND_LEVELS: u32 = 7;
pub const BAND_SHIFT: u32 = 28;
pub const MAX_BANDS: usize = 8;
pub const BLOCK_BAND: usize = MAX_BANDS - 1;
pub const MAX_NODE_BAND: usize = MAX_BANDS - 2;
pub const BLOCK_INDEX_LIMIT: u32 = 1 << 27;
pub const BAND_INDEX_MASK: u32 = (1 << BAND_SHIFT) - 1;

#[inline]
pub fn block_id(index: u32) -> u32 {
    debug_assert!(index < BLOCK_INDEX_LIMIT);
    band_node_id(BLOCK_BAND, index)
}

#[inline]
pub fn is_block_id(id: u32) -> bool {
    id & LEAF_BIT == 0 && node_band(id) == BLOCK_BAND
}

#[inline]
pub fn block_index(id: u32) -> u32 {
    id & BAND_INDEX_MASK
}

pub fn blocks_path(path_nodes: &Path) -> PathBuf {
    let mut name = path_nodes.as_os_str().to_owned();
    name.push(".blk");
    PathBuf::from(name)
}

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

pub fn cells_path(path_nodes: &Path) -> PathBuf {
    let mut name = path_nodes.as_os_str().to_owned();
    name.push(".cells");
    PathBuf::from(name)
}

pub fn remove_node_files(path_nodes: &Path, num_bands: usize) {
    for band in 0..num_bands.clamp(1, MAX_BANDS) {
        let _ = fs::remove_file(band_path(path_nodes, band));
    }
    let _ = fs::remove_file(blocks_path(path_nodes));
    let _ = fs::remove_file(cells_path(path_nodes));
}

#[inline]
pub fn band_index(id: u32) -> u32 {
    id & BAND_INDEX_MASK
}
