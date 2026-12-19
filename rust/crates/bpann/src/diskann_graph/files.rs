use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use memmap2::MmapMut;

use crate::error::{io_err, io_err_at, BpannError};

use super::pq::PqCodebook;

const CODEBOOK_FILE: &str = "pq_codebook.json";
const CODES_FILE: &str = "pq_codes.u8";

const MIN_CAPACITY: usize = 1024;

pub(crate) struct GrowableMap {
    path: PathBuf,
    file: File,
    map: Option<MmapMut>,
    record_bytes: usize,
    capacity: usize,
}

impl GrowableMap {
    pub(crate) fn open(path: PathBuf, record_bytes: usize) -> Result<Self, BpannError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| io_err_at(&path, e))?;
        let bytes = file.metadata().map_err(io_err)?.len() as usize;
        let mut out = Self {
            path,
            file,
            map: None,
            record_bytes,
            capacity: bytes / record_bytes,
        };
        out.remap()?;
        Ok(out)
    }

    fn remap(&mut self) -> Result<(), BpannError> {
        self.map = None;
        if self.capacity == 0 {
            return Ok(());
        }
        self.map = Some(crate::mmap_store::map_random(&self.file)?);
        Ok(())
    }

    pub(crate) fn ensure_records(&mut self, records: usize) -> Result<(), BpannError> {
        if records <= self.capacity {
            return Ok(());
        }
        let mut cap = self.capacity.max(MIN_CAPACITY);
        while cap < records {
            cap *= 2;
        }
        if let Some(map) = self.map.as_ref() {
            map.flush_async().map_err(io_err)?;
        }
        self.file
            .set_len((cap * self.record_bytes) as u64)
            .map_err(|e| io_err_at(&self.path, e))?;
        self.capacity = cap;
        self.remap()
    }

    pub(crate) fn record(&self, i: usize) -> &[u8] {
        let start = i * self.record_bytes;
        &self.map.as_ref().expect("mapped")[start..start + self.record_bytes]
    }

    pub(crate) fn record_mut(&mut self, i: usize) -> &mut [u8] {
        let start = i * self.record_bytes;
        &mut self.map.as_mut().expect("mapped")[start..start + self.record_bytes]
    }

    pub(crate) fn flush(&self) -> Result<(), BpannError> {
        match self.map.as_ref() {
            Some(map) => map.flush().map_err(io_err),
            None => Ok(()),
        }
    }
}

pub(crate) struct GraphFiles {
    pub(crate) dim: usize,
    pub(crate) max_degree: usize,
    pub(crate) len: usize,
    vectors: GrowableMap,
    adjacency: GrowableMap,
    codes: Option<GrowableMap>,
    pub(crate) codebook: Option<PqCodebook>,
    dir: PathBuf,
}

impl GraphFiles {
    pub(crate) fn open(
        dir: &Path,
        dim: usize,
        max_degree: usize,
        len: usize,
    ) -> Result<Self, BpannError> {
        std::fs::create_dir_all(dir).map_err(|e| io_err_at(dir, e))?;
        let vectors = GrowableMap::open(dir.join("vectors.f32"), dim * 4)?;
        let adjacency = GrowableMap::open(dir.join("adjacency.u32"), (max_degree + 1) * 4)?;
        let codebook = crate::store_file::bpann_read_json::<PqCodebook>(&dir.join(CODEBOOK_FILE))?
            .filter(|cb| cb.dim == dim);
        let codes = match codebook.as_ref() {
            Some(cb) => Some(GrowableMap::open(dir.join(CODES_FILE), cb.code_bytes())?),
            None => None,
        };
        Ok(Self {
            dim,
            max_degree,
            len,
            vectors,
            adjacency,
            codes,
            codebook,
            dir: dir.to_path_buf(),
        })
    }

    pub(crate) fn push(&mut self, vector: &[f32]) -> Result<u32, BpannError> {
        let id = self.len;
        self.vectors.ensure_records(id + 1)?;
        self.adjacency.ensure_records(id + 1)?;
        self.vectors
            .record_mut(id)
            .copy_from_slice(bytemuck::cast_slice(vector));
        self.adjacency.record_mut(id)[..4].copy_from_slice(&0u32.to_ne_bytes());
        if let (Some(cb), Some(codes)) = (self.codebook.as_ref(), self.codes.as_mut()) {
            codes.ensure_records(id + 1)?;
            cb.encode(vector, codes.record_mut(id));
        }
        self.len += 1;
        Ok(id as u32)
    }

    pub(crate) fn vector(&self, id: u32) -> &[f32] {
        bytemuck::cast_slice(self.vectors.record(id as usize))
    }

    pub(crate) fn neighbors(&self, id: u32) -> &[u32] {
        let words: &[u32] = bytemuck::cast_slice(self.adjacency.record(id as usize));
        let count = (words[0] as usize).min(self.max_degree);
        &words[1..1 + count]
    }

    pub(crate) fn set_neighbors(&mut self, id: u32, neighbors: &[u32]) {
        let words: &mut [u32] = bytemuck::cast_slice_mut(self.adjacency.record_mut(id as usize));
        words[0] = neighbors.len() as u32;
        words[1..1 + neighbors.len()].copy_from_slice(neighbors);
    }

    pub(crate) fn code(&self, id: u32) -> &[u8] {
        self.codes.as_ref().expect("pq codes").record(id as usize)
    }

    pub(crate) fn install_codebook(&mut self, codebook: PqCodebook) -> Result<(), BpannError> {
        let path = self.dir.join(CODES_FILE);
        let _ = std::fs::remove_file(&path);
        let mut codes = GrowableMap::open(path, codebook.code_bytes())?;
        codes.ensure_records(self.len.max(1))?;
        let mut v = vec![0.0f32; self.dim];
        for id in 0..self.len {
            v.copy_from_slice(self.vector(id as u32));
            codebook.encode(&v, codes.record_mut(id));
        }
        self.codes = Some(codes);
        crate::store_file::bpann_write_json(&self.dir.join(CODEBOOK_FILE), &codebook)?;
        self.codebook = Some(codebook);
        Ok(())
    }

    pub(crate) fn flush(&self) -> Result<(), BpannError> {
        self.vectors.flush()?;
        self.adjacency.flush()?;
        self.codes.as_ref().map_or(Ok(()), GrowableMap::flush)
    }
}
