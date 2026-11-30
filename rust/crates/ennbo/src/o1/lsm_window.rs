use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

use super::lsh::io_error;
use crate::error::ENNError;

pub(crate) struct Windows {
    pub w: usize,
    held: HashMap<(usize, usize), Vec<u8>>,
}

impl Windows {
    pub(crate) fn new(w: usize) -> Self {
        Self { w: w.max(1), held: HashMap::new() }
    }

    pub(crate) fn take(&mut self, f: &File, (r, u): (usize, usize), units: usize, size: usize) -> Result<(Vec<u8>, bool), ENNError> {
        if let Some(buf) = self.held.remove(&(r, u)) {
            return Ok((buf, false));
        }
        let lo = u - u % self.w;
        let hi = (lo + self.w).min(units).max(u + 1);
        let mut buf = vec![0u8; (hi - lo) * size];
        f.read_exact_at(&mut buf, (lo * size) as u64).map_err(io_error)?;
        let mut out = Vec::new();
        for (v, chunk) in (lo..hi).zip(buf.chunks_exact(size)) {
            match v == u {
                true => out = chunk.to_vec(),
                false => {
                    self.held.entry((r, v)).or_insert_with(|| chunk.to_vec());
                }
            }
        }
        Ok((out, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn file_of(units: usize, size: usize) -> (tempfile::TempDir, File) {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("w.bin");
        let mut f = File::create(&p).unwrap();
        for u in 0..units {
            f.write_all(&vec![u as u8; size]).unwrap();
        }
        (dir, File::open(&p).unwrap())
    }

    #[test]
    fn window_serves_neighbours_without_reads() {
        let (_d, f) = file_of(10, 16);
        let mut w = Windows::new(4);
        let (a, fresh) = w.take(&f, (0, 5), 10, 16).unwrap();
        assert!(fresh && a == vec![5u8; 16]);
        for u in [4, 6, 7] {
            let (b, fresh) = w.take(&f, (0, u), 10, 16).unwrap();
            assert!(!fresh && b == vec![u as u8; 16]);
        }
        let (c, fresh) = w.take(&f, (0, 9), 10, 16).unwrap();
        assert!(fresh && c == vec![9u8; 16]);
        let (_, fresh) = w.take(&f, (1, 9), 10, 16).unwrap();
        assert!(fresh, "windows are per run");
    }

    #[test]
    fn width_one_reads_every_unit() {
        let (_d, f) = file_of(3, 8);
        let mut w = Windows::new(1);
        for u in 0..3 {
            let (b, fresh) = w.take(&f, (0, u), 3, 8).unwrap();
            assert!(fresh && b == vec![u as u8; 8]);
        }
    }
}
