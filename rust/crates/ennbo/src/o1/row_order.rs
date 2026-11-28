use std::borrow::Cow;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use ennbo_bpann::bpann_read_json;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use super::lsh::io_error;
use super::row_codes::RowCodes;
use crate::backend::MmapColumnStore;
use crate::error::ENNError;

pub(crate) const ROW_ORDER_FILE: &str = "o1f_rows.json";
pub(super) const PREFIX: &str = "o1f_xo_";
pub(super) const CHUNK: usize = 256;
pub(super) const UNSET: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderParams {
    pub rows_per_insert: usize,
    pub grow: f64,
    pub min_rows: usize,
    pub sort_bytes: usize,
}

impl Default for OrderParams {
    fn default() -> Self {
        Self {
            rows_per_insert: 10,
            grow: 1.3,
            min_rows: 4096,
            sort_bytes: 4 << 20,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct OrderState {
    pub(super) generation: u64,
    pub(super) rows: usize,
}

pub(crate) struct RowOrder {
    pub(super) copy: MmapColumnStore,
    pub(super) map: Mmap,
    pub(super) codes: Option<RowCodes>,
    pub(super) rows: usize,
    pub(super) generation: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub x: &'a MmapColumnStore,
    pub order: Option<&'a RowOrder>,
    pub near: Option<&'a super::forest_lrows::NearRows>,
}

pub(super) fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or([0xff; 4]))
}

pub(super) fn file_path(dir: &Path, generation: u64, what: &str) -> PathBuf {
    dir.join(format!("{PREFIX}{what}_{generation}.bin"))
}

pub(super) fn open_rw(path: &Path, create: bool) -> Result<File, ENNError> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(create)
        .truncate(create)
        .open(path)
        .map_err(io_error)
}

pub(super) fn remove_if_present(path: &Path) -> Result<(), ENNError> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io_error(e)),
        _ => Ok(()),
    }
}

pub(crate) fn remove_other_generations(dir: &Path, keep: Option<u64>) -> Result<(), ENNError> {
    let kept: Vec<String> = keep.map_or_else(Vec::new, |g| {
        ["copy", "map", "code"]
            .iter()
            .map(|w| format!("{PREFIX}{w}_{g}.bin"))
            .collect()
    });
    for entry in std::fs::read_dir(dir).map_err(io_error)? {
        let name = entry
            .map_err(io_error)?
            .file_name()
            .to_string_lossy()
            .into_owned();
        if name.starts_with(PREFIX) && !kept.contains(&name) {
            remove_if_present(&dir.join(name))?;
        }
    }
    Ok(())
}

impl RowOrder {
    pub(crate) fn advise_now(&self) {
        self.copy.advise_now();
        let name = Path::new("o1f_xo_map.bin");
        crate::backend::advise_random(name, &self.map, |a| self.map.advise(a));
        if let Some(c) = &self.codes {
            c.advise_now();
        }
    }

    pub(crate) fn open(dir: &Path, ncols: usize, nrows: usize) -> Result<Option<Self>, ENNError> {
        let state: Option<OrderState> = bpann_read_json(&dir.join(ROW_ORDER_FILE)).ok().flatten();
        let opened = state
            .filter(|s| s.rows <= nrows)
            .map(|s| Self::open_files(dir, s, ncols));
        let order = match opened {
            Some(Ok(o)) => Some(o),
            _ => None,
        };
        remove_other_generations(dir, order.as_ref().map(|o| o.generation))?;
        Ok(order)
    }

    fn open_files(dir: &Path, s: OrderState, ncols: usize) -> Result<Self, ENNError> {
        let copy = MmapColumnStore::mmap_open_or_create(
            file_path(dir, s.generation, "copy"),
            ncols,
            Some(s.rows),
        )?;
        let map_path = file_path(dir, s.generation, "map");
        let map = unsafe { Mmap::map(&open_rw(&map_path, false)?) }.map_err(io_error)?;
        crate::backend::advise_random(&map_path, &map, |a| map.advise(a));
        if map.len() != 4 * s.rows {
            return Err(io_error("row order map has the wrong length"));
        }
        let codes = RowCodes::open(&file_path(dir, s.generation, "code"), ncols, s.rows);
        Ok(Self {
            copy,
            map,
            codes,
            rows: s.rows,
            generation: s.generation,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    fn slot(&self, id: usize) -> usize {
        word(&self.map, id) as usize
    }
}

impl<'a> Rows<'a> {
    pub(crate) fn plain(x: &'a MmapColumnStore) -> Self {
        Self {
            x,
            order: None,
            near: None,
        }
    }

    pub(crate) fn code_dist2(&self, i: u32, query: &[f32], weights: &[f32]) -> Option<f64> {
        let o = self.order.filter(|o| (i as usize) < o.rows)?;
        o.codes
            .as_ref()
            .map(|c| c.dist2(o.slot(i as usize), query, weights))
    }

    fn locate(&self, i: usize) -> (&'a MmapColumnStore, usize) {
        match self.order {
            Some(o) if i < o.rows => (&o.copy, o.slot(i)),
            _ => (self.x, i),
        }
    }

    pub(crate) fn mapped(&self, i: usize) -> Result<Cow<'a, [f64]>, ENNError> {
        self.fetch(i, crate::backend::store_pread())
    }

    pub(crate) fn fetch(&self, i: usize, pread: bool) -> Result<Cow<'a, [f64]>, ENNError> {
        if let Some(v) = self.near.and_then(|m| m.get(&(i as u32))) {
            return Ok(Cow::Borrowed(v));
        }
        let (store, at) = self.locate(i);
        if pread {
            return store.pread_row(at).map(Cow::Owned);
        }
        store.mmap_row_slice(at).map(Cow::Borrowed)
    }

    pub(crate) fn pread(&self, i: usize) -> Result<Vec<f64>, ENNError> {
        let (store, at) = self.locate(i);
        store.pread_row(at)
    }

    pub(crate) fn source(&self, i: usize) -> usize {
        self.locate(i).1
    }

    pub(crate) fn read_sources(&self, lo: usize, hi: usize) -> Result<Vec<u8>, ENNError> {
        let split = self.order.map_or(0, |o| o.rows).clamp(lo, hi);
        let mut bytes = match self.order {
            Some(o) if split > lo => o.copy.pread_bytes(lo, split)?,
            _ => Vec::new(),
        };
        bytes.extend(self.x.pread_bytes(split, hi)?);
        Ok(bytes)
    }

    pub(crate) fn position(&self, i: u32) -> u64 {
        match self.order {
            Some(o) if (i as usize) < o.rows => o.slot(i as usize) as u64,
            _ => (1u64 << 32) + u64::from(i),
        }
    }

    pub(crate) fn covers(&self, i: u32) -> bool {
        self.order.is_some_and(|o| (i as usize) < o.rows)
    }

    pub(crate) fn nrows(&self) -> usize {
        self.x.nrows
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.x.row_bytes()
    }
}
