use std::fs::File;
use std::io::{BufReader, Read};

use crate::error::{io_err, BpannError};
use crate::lsm::advise::{fadvise_dontneed, Readahead};
use crate::lsm::coords::{block_bytes, coords_path, unpack_rows, Coords};
use crate::lsm::leaf::RowBatch;
use crate::lsm::run::{LeafStream, LsmRun};

const STREAM_BUF_BYTES: usize = 256 * 1024;

impl LsmRun {
    pub(crate) fn read_leaf_rows(&self, leaf_id: u32, page: &mut [u8], block: &mut Vec<u8>, out: &mut RowBatch) -> Result<(), BpannError> {
        self.read_leaf(leaf_id, page)?;
        self.coords.read_span(&self.layout, u64::from(leaf_id), 1, block)?;
        unpack_rows(&self.layout, page, block, out);
        Ok(())
    }

    pub(crate) fn read_span_rows(&self, first_leaf: u64, leaves: u64, page: &mut [u8], out: &mut RowBatch) -> Result<(), BpannError> {
        let mut block = Vec::new();
        for leaf in first_leaf..first_leaf + leaves {
            self.read_leaf_rows(leaf as u32, page, &mut block, out)?;
        }
        Ok(())
    }

    pub(crate) fn read_all_rows(&self, out: &mut RowBatch) -> Result<(), BpannError> {
        let mut page = vec![0u8; self.layout.page_bytes];
        self.read_span_rows(0, self.num_leaves as u64, &mut page, out)?;
        self.release_leaves_cache();
        Ok(())
    }
}

pub(crate) struct RowStream {
    leaves: LeafStream,
    coords: Option<(BufReader<File>, Readahead, u64, u64)>,
    next_leaf: u32,
    page: Vec<u8>,
    block: Vec<u8>,
}

impl RowStream {
    pub(crate) fn open(run: &LsmRun) -> Result<Self, BpannError> {
        let coords = match &run.coords {
            Coords::Disk(_, len) => {
                let f = File::open(coords_path(&run.path_leaves)).map_err(io_err)?;
                let mut ahead = Readahead::default();
                ahead.advance(&f, 0, *len);
                Some((BufReader::with_capacity(STREAM_BUF_BYTES, f), ahead, 0, *len))
            }
            Coords::Memory(_) => None,
        };
        Ok(Self {
            leaves: run.leaf_stream()?,
            coords,
            next_leaf: 0,
            page: vec![0u8; run.layout.page_bytes],
            block: vec![0u8; block_bytes(&run.layout)],
        })
    }

    pub(crate) fn next_rows(&mut self, run: &LsmRun, out: &mut RowBatch) -> Result<(), BpannError> {
        self.leaves.next_leaf(run, &mut self.page)?;
        match &mut self.coords {
            Some((r, ahead, pos, len)) => {
                let bb = block_bytes(&run.layout);
                let have = (*len - (*pos).min(*len)).min(bb as u64) as usize;
                self.block.clear();
                self.block.resize(bb, 0);
                r.read_exact(&mut self.block[..have]).map_err(io_err)?;
                *pos += have as u64;
                ahead.advance(r.get_ref(), *pos, *len);
            }
            None => run.coords.read_span(&run.layout, u64::from(self.next_leaf), 1, &mut self.block)?,
        }
        self.next_leaf += 1;
        unpack_rows(&run.layout, &self.page, &self.block, out);
        Ok(())
    }

    pub(crate) fn release_consumed(&self, run: &LsmRun, leaves: usize) {
        self.leaves.release_consumed(run, leaves);
        if let Some((r, ..)) = &self.coords {
            fadvise_dontneed(r.get_ref(), 0, (leaves * block_bytes(&run.layout)) as u64);
        }
    }
}
