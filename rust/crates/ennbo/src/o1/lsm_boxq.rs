use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use super::lsh::io_error;
use super::lsm_key::{empty_box, union_box};
use crate::error::ENNError;

const TOP: u8 = 255;

pub(crate) fn boxq_path(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("o1l_boxq_{id}.bin"))
}

fn level(lo: f64, hi: f64, q: u8) -> f64 {
    match q {
        0 => lo,
        TOP => hi,
        _ => lo + f64::from(q) * ((hi - lo) / f64::from(TOP)),
    }
}

fn down(lo: f64, hi: f64, v: f64) -> u8 {
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return 0;
    }
    let mut q = (((v - lo) / (hi - lo)) * f64::from(TOP)).floor().clamp(0.0, f64::from(TOP)) as u8;
    while q > 0 && level(lo, hi, q) > v {
        q -= 1;
    }
    q
}

fn up(lo: f64, hi: f64, v: f64) -> u8 {
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return TOP;
    }
    let mut q = (((v - lo) / (hi - lo)) * f64::from(TOP)).ceil().clamp(0.0, f64::from(TOP)) as u8;
    while q < TOP && level(lo, hi, q) < v {
        q += 1;
    }
    q
}

pub(crate) fn encode(parent: &[f64], child: &[f64], out: &mut Vec<u8>) {
    let m = parent.len() / 2;
    for i in 0..m {
        out.push(down(parent[i], parent[m + i], child[i]));
    }
    for i in 0..m {
        out.push(up(parent[i], parent[m + i], child[m + i]));
    }
}

pub(crate) fn decode(parent: &[f64], codes: &[u8], out: &mut [f64]) {
    let m = parent.len() / 2;
    for i in 0..m {
        let (lo, hi) = (parent[i], parent[m + i]);
        out[i] = level(lo, hi, codes[i]);
        out[m + i] = level(lo, hi, codes[m + i]);
    }
}

pub(crate) struct GroupWriter {
    leaves: BufWriter<File>,
    group: Vec<Vec<f64>>,
    bm: usize,
    fanout: usize,
}

impl GroupWriter {
    pub(crate) fn create(dir: &Path, id: u64, bm: usize, fanout: usize) -> Result<Self, ENNError> {
        let f = File::create(boxq_path(dir, id)).map_err(io_error)?;
        Ok(Self { leaves: BufWriter::with_capacity(1 << 16, f), group: Vec::with_capacity(fanout), bm, fanout })
    }

    pub(crate) fn push(&mut self, bx: &[f64]) -> Result<Option<Vec<f64>>, ENNError> {
        self.group.push(bx.to_vec());
        match self.group.len() == self.fanout {
            true => self.flush().map(Some),
            false => Ok(None),
        }
    }

    pub(crate) fn flush(&mut self) -> Result<Vec<f64>, ENNError> {
        let mut parent = empty_box(self.bm);
        self.group.iter().for_each(|c| union_box(&mut parent, c));
        let mut out = Vec::with_capacity(self.group.len() * 2 * self.bm);
        self.group.iter().for_each(|c| encode(&parent, c, &mut out));
        self.leaves.write_all(&out).map_err(io_error)?;
        self.group.clear();
        Ok(parent)
    }

    pub(crate) fn pending(&self) -> bool {
        !self.group.is_empty()
    }

    pub(crate) fn finish(self) -> Result<File, ENNError> {
        self.leaves.into_inner().map_err(|e| io_error(e.into_error()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FANOUT: usize = 16;

    #[test]
    fn decoded_box_contains_child() {
        let parent = vec![-1.0, 0.3, 2.0, 5.0, 0.3, 2.0];
        let children = [vec![-0.7, 0.3, 2.0, 1.3, 0.3, 2.0], vec![0.1234567, 0.3, 2.0, 4.999999, 0.3, 2.0], parent.clone()];
        let mut out = vec![0.0; 6];
        for c in &children {
            let mut codes = Vec::new();
            encode(&parent, c, &mut codes);
            decode(&parent, &codes, &mut out);
            for i in 0..3 {
                assert!(out[i] <= c[i] && out[3 + i] >= c[3 + i]);
                assert!(out[i] >= parent[i] && out[3 + i] <= parent[3 + i]);
                assert!(c[i] - out[i] <= (parent[3 + i] - parent[i]) / 254.0 + 1e-12);
            }
        }
    }

    #[test]
    fn group_writer_returns_union() {
        let dir = tempfile::tempdir().unwrap();
        let mut w = GroupWriter::create(dir.path(), 1, 1, FANOUT).unwrap();
        for i in 0..FANOUT - 1 {
            assert!(w.push(&[i as f64, i as f64 + 1.0]).unwrap().is_none());
        }
        let p = w.push(&[-3.0, 0.0]).unwrap().unwrap();
        assert_eq!(p, vec![-3.0, FANOUT as f64 - 1.0]);
        assert!(!w.pending());
        let f = w.finish().unwrap();
        assert_eq!(f.metadata().unwrap().len(), (2 * FANOUT) as u64);
    }
}
