use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;

use crate::error::BpannError;
use crate::lsm::dyadic::{Cell, Grid};
use crate::lsm::page_sink::create_truncated;
use crate::lsm::run::io_err;

const DIR_BUF_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirEntry {
    pub(crate) cell: Cell,
    pub(crate) leaf_start: u64,
    pub(crate) leaves: u64,
    pub(crate) rows: u64,
}

pub(crate) struct DirWriter {
    w: BufWriter<File>,
    entries: u64,
}

impl DirWriter {
    pub(crate) fn create(path: &Path, grid: &Grid) -> Result<Self, BpannError> {
        let mut w = BufWriter::with_capacity(DIR_BUF_BYTES, create_truncated(path)?);
        grid.write_header(&mut w)?;
        Ok(Self { w, entries: 0 })
    }

    pub(crate) fn push(&mut self, e: &DirEntry) -> Result<(), BpannError> {
        e.cell.write_to(&mut self.w)?;
        for v in [e.leaf_start, e.leaves, e.rows] {
            self.w.write_all(&v.to_le_bytes()).map_err(io_err)?;
        }
        self.entries += 1;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<u64, BpannError> {
        self.w.flush().map_err(io_err)?;
        Ok(self.entries)
    }
}

pub(crate) struct DirReader {
    r: BufReader<File>,
    pub(crate) grid: Grid,
    num_dim: usize,
    ahead: VecDeque<DirEntry>,
    done: bool,
}

impl DirReader {
    pub(crate) fn open(path: &Path) -> Result<Self, BpannError> {
        let mut r = BufReader::with_capacity(DIR_BUF_BYTES, File::open(path).map_err(io_err)?);
        let grid = Grid::read_header(&mut r)?;
        let num_dim = grid.num_dim();
        Ok(Self { r, grid, num_dim, ahead: VecDeque::new(), done: false })
    }

    fn read_one(&mut self) -> Result<Option<DirEntry>, BpannError> {
        if self.done {
            return Ok(None);
        }
        let mut probe = [0u8; 1];
        match self.r.read(&mut probe) {
            Ok(0) => {
                self.done = true;
                return Ok(None);
            }
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::Interrupted => return self.read_one(),
            Err(e) => return Err(io_err(e)),
        }
        let mut rest = probe.chain(&mut self.r);
        let cell = Cell::read_from(&mut rest, self.num_dim)?;
        let mut v = [0u64; 3];
        let mut b8 = [0u8; 8];
        for slot in &mut v {
            rest.read_exact(&mut b8).map_err(io_err)?;
            *slot = u64::from_le_bytes(b8);
        }
        Ok(Some(DirEntry { cell, leaf_start: v[0], leaves: v[1], rows: v[2] }))
    }

    pub(crate) fn peek(&mut self, i: usize) -> Result<Option<&DirEntry>, BpannError> {
        while self.ahead.len() <= i {
            match self.read_one()? {
                Some(e) => self.ahead.push_back(e),
                None => return Ok(None),
            }
        }
        Ok(self.ahead.get(i))
    }

    pub(crate) fn pop(&mut self) -> Result<Option<DirEntry>, BpannError> {
        if let Some(e) = self.ahead.pop_front() {
            return Ok(Some(e));
        }
        self.read_one()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_round_trip_in_order_with_lookahead() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("x.cells");
        let g = Grid::from_inv_scale(&[1.0, 4.0, 0.5]);
        let mut c = g.root();
        let mut want = Vec::new();
        for i in 0..50u64 {
            c = g.child(&c, i % 3 == 0);
            want.push(DirEntry { cell: c.clone(), leaf_start: i * 7, leaves: i + 1, rows: 100 * i });
        }
        let mut w = DirWriter::create(&path, &g).unwrap();
        for e in &want {
            w.push(e).unwrap();
        }
        assert_eq!(w.finish().unwrap(), 50);
        let mut r = DirReader::open(&path).unwrap();
        assert_eq!(r.grid, g);
        assert_eq!(r.peek(4).unwrap().unwrap(), &want[4]);
        for e in &want {
            assert_eq!(&r.pop().unwrap().unwrap(), e);
        }
        assert!(r.pop().unwrap().is_none() && r.peek(0).unwrap().is_none());
    }
}
