use std::fs;
use std::path::{Path, PathBuf};

pub const LEAF_BIT: u32 = 1 << 31;
pub const BAND_SHIFT: u32 = 28;
pub const BLOCK_BAND: usize = 7;
pub const BLOCK_INDEX_LIMIT: u32 = 1 << 27;
pub const BAND_INDEX_MASK: u32 = (1 << BAND_SHIFT) - 1;

#[inline]
pub fn block_id(index: u32) -> u32 {
    debug_assert!(index < BLOCK_INDEX_LIMIT);
    ((BLOCK_BAND as u32) << BAND_SHIFT) | index
}

#[inline]
pub fn pending_block_id(key: u32) -> u32 {
    debug_assert!(BLOCK_INDEX_LIMIT + key <= BAND_INDEX_MASK);
    ((BLOCK_BAND as u32) << BAND_SHIFT) | (BLOCK_INDEX_LIMIT + key)
}

#[inline]
pub fn is_block_id(id: u32) -> bool {
    id & LEAF_BIT == 0 && ((id & !LEAF_BIT) >> BAND_SHIFT) as usize == BLOCK_BAND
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

pub fn cells_path(path_nodes: &Path) -> PathBuf {
    let mut name = path_nodes.as_os_str().to_owned();
    name.push(".cells");
    PathBuf::from(name)
}

pub fn remove_node_files(path_nodes: &Path) {
    let _ = fs::remove_file(path_nodes);
    let _ = fs::remove_file(blocks_path(path_nodes));
    let _ = fs::remove_file(cells_path(path_nodes));
}
