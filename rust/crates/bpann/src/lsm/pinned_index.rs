use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::error::{io_err, BpannError};
use crate::lsm::advise::fadvise_dontneed;
use crate::lsm::page_range::{RunFile, NODE_PAGE_BYTES};
use crate::memory::Reservation;

pub(crate) struct PinnedIndex {
    nodes: Vec<u8>,
    blocks: Vec<u8>,
    whole: bool,
    _memory: Reservation,
}

impl PinnedIndex {
    pub(crate) fn read(nodes: (&Path, usize), blocks: (&Path, usize), limit: usize) -> Result<Self, BpannError> {
        let nodes_take = prefix_len(nodes.1, limit);
        let blocks_take = prefix_len(blocks.1, limit - nodes_take);
        let memory = Reservation::new(nodes_take + blocks_take)?;
        Ok(Self {
            nodes: read_and_release(nodes.0, nodes_take).map_err(io_err)?,
            blocks: read_and_release(blocks.0, blocks_take).map_err(io_err)?,
            whole: nodes_take == nodes.1 && blocks_take == blocks.1,
            _memory: memory,
        })
    }

    pub(crate) fn covers(&self, file: RunFile, end: usize) -> bool {
        self.whole
            || end
                <= match file {
                    RunFile::Nodes => self.nodes.len(),
                    RunFile::Blocks => self.blocks.len(),
                    RunFile::Leaves => 0,
                }
    }

    pub(crate) fn whole(&self) -> bool {
        self.whole
    }

    pub(crate) fn bytes(&self) -> usize {
        self.nodes.len() + self.blocks.len()
    }

    pub(crate) fn nodes(&self) -> &[u8] {
        &self.nodes
    }

    pub(crate) fn blocks(&self) -> &[u8] {
        &self.blocks
    }
}

pub(crate) fn scale_to_batch(requested: usize, last_queries: usize, num_queries: usize) -> usize {
    (requested * num_queries).checked_div(last_queries).unwrap_or(0)
}

fn read_and_release(path: &Path, len: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    if len == 0 {
        return Ok(buf);
    }
    let f = File::open(path)?;
    f.read_exact_at(&mut buf, 0)?;
    fadvise_dontneed(&f, 0, len as u64);
    Ok(buf)
}

fn prefix_len(len: usize, room: usize) -> usize {
    if len <= room {
        len
    } else {
        room / NODE_PAGE_BYTES * NODE_PAGE_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::{prefix_len, PinnedIndex};
    use crate::lsm::page_range::RunFile;

    #[test]
    fn a_pinned_prefix_covers_exactly_its_own_bytes_of_each_index_file() {
        let p = PinnedIndex { nodes: vec![0; 4096], blocks: vec![0; 8192], whole: false, _memory: Default::default() };
        assert!(p.covers(RunFile::Nodes, 4096) && !p.covers(RunFile::Nodes, 4097));
        assert!(p.covers(RunFile::Blocks, 8192) && !p.covers(RunFile::Blocks, 8193));
        assert!(!p.covers(RunFile::Leaves, 1));
        let whole = PinnedIndex { whole: true, ..p };
        assert!(whole.covers(RunFile::Blocks, 1 << 30));
    }

    #[test]
    fn a_prefix_is_the_whole_file_when_it_fits_and_whole_pages_otherwise() {
        assert_eq!(prefix_len(5_000, 5_000), 5_000);
        assert_eq!(prefix_len(5_000, 4_999), 4_096);
        assert_eq!(prefix_len(5_000, 4_095), 0);
        assert_eq!(prefix_len(0, 0), 0);
    }
}
