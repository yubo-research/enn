pub const NODE_PAGE_BYTES: usize = 4096;
pub const MAX_COALESCED_BYTES: usize = 128 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RunFile {
    Nodes,
    Blocks,
    Leaves,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRange {
    pub file: RunFile,
    pub off: usize,
    pub len: usize,
}
