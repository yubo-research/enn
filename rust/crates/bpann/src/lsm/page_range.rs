#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RunFile {
    Band(usize),
    Blocks,
    Leaves,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRange {
    pub file: RunFile,
    pub off: usize,
    pub len: usize,
}
