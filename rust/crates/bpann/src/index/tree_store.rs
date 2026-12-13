use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use memmap2::MmapMut;

use crate::error::BpannError;
use crate::index::file_reserve::reserve_pages;
use crate::index::tree_frames::Frames;
use crate::index::tree_residency::Residency;

pub const TREE_LEAF_CAPACITY: usize = 64;
pub const TREE_RESIDENT_BUDGET_BYTES: usize = 1 << 30;

pub const SLOT_ENTRIES: usize = TREE_LEAF_CAPACITY + 1;

const META_WORDS: usize = 4;
const GROW_MIN_SLOTS: usize = 64;
const NO_PARENT: u32 = u32::MAX;
const LEN_MASK: u32 = 0x00FF_FFFF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Leaf,
    Internal,
}

static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

fn io_err(e: std::io::Error) -> BpannError {
    BpannError::InvalidParameter(e.to_string())
}

fn scratch_file(dir: &Path, tag: &str) -> Result<File, BpannError> {
    fs::create_dir_all(dir).map_err(io_err)?;
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("{tag}.{}.{seq}.scratch", std::process::id()));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(io_err)?;
    let _ = fs::remove_file(&path);
    Ok(file)
}

fn kind_tag(kind: Kind) -> u32 {
    match kind {
        Kind::Leaf => 1 << 24,
        Kind::Internal => 2 << 24,
    }
}

fn map(file: Option<&File>, bytes: usize) -> Result<MmapMut, BpannError> {
    match file {
        Some(f) => {
            f.set_len(bytes as u64).map_err(io_err)?;
            unsafe { MmapMut::map_mut(f) }.map_err(io_err)
        }
        None => MmapMut::map_anon(bytes).map_err(io_err),
    }
}

fn grow_anon(region: &mut MmapMut, bytes: usize) -> Result<(), BpannError> {
    #[cfg(target_os = "linux")]
    {
        unsafe { region.remap(bytes, memmap2::RemapOptions::new().may_move(true)) }.map_err(io_err)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut out = map(None, bytes)?;
        out[..region.len()].copy_from_slice(region);
        *region = out;
        Ok(())
    }
}

pub struct TreeStore {
    num_dim: usize,
    slot_words: usize,
    num_pages: usize,
    capacity: usize,
    dir: PathBuf,
    files: Option<(File, File)>,
    meta: MmapMut,
    slots: MmapMut,
    residency: Residency,
    pub(super) frames: Frames,
}

impl TreeStore {
    pub fn create(dir: &Path, num_dim: usize) -> Result<Self, BpannError> {
        let slot_words = SLOT_ENTRIES * (1 + num_dim.max(1));
        Ok(Self {
            num_dim: num_dim.max(1),
            slot_words,
            num_pages: 0,
            capacity: GROW_MIN_SLOTS,
            dir: dir.to_path_buf(),
            files: None,
            meta: map(None, GROW_MIN_SLOTS * META_WORDS * 4)?,
            slots: map(None, GROW_MIN_SLOTS * slot_words * 4)?,
            residency: Residency::new(TREE_RESIDENT_BUDGET_BYTES),
            frames: Frames::new(num_dim),
        })
    }

    pub fn num_dim(&self) -> usize {
        self.num_dim
    }

    pub fn num_pages(&self) -> usize {
        self.num_pages
    }

    pub fn file_bytes(&self) -> usize {
        self.meta.len() + self.slots.len()
    }

    pub fn set_resident_budget(&mut self, bytes: usize) -> Result<(), BpannError> {
        self.residency.set_budget(bytes);
        self.update_tracking()
    }

    fn update_tracking(&mut self) -> Result<(), BpannError> {
        if self.files.is_none() && self.file_bytes() > self.residency.budget() {
            self.spill()?;
        }
        self.residency
            .update_tracking(self.file_bytes(), self.meta.len());
        Ok(())
    }

    fn spill(&mut self) -> Result<(), BpannError> {
        let files = (
            scratch_file(&self.dir, "tree_meta")?,
            scratch_file(&self.dir, "tree_slots")?,
        );
        let (meta_used, slot_used) = reserve_pages(
            &files,
            (META_WORDS * 4, self.slot_words * 4),
            0,
            self.num_pages,
        )
        .map_err(io_err)?;
        let mut meta = map(Some(&files.0), self.meta.len())?;
        let mut slots = map(Some(&files.1), self.slots.len())?;
        Residency::copy_released(&self.meta, &mut meta, meta_used);
        Residency::copy_released(&self.slots, &mut slots, slot_used);
        (self.meta, self.slots, self.files) = (meta, slots, Some(files));
        Ok(())
    }

    pub fn try_clone(&self) -> Result<Self, BpannError> {
        let mut out = Self::create(&self.dir, self.num_dim)?;
        out.residency.set_budget(self.residency.budget());
        out.grow(self.capacity)?;
        out.num_pages = self.num_pages;
        out.frames = self.frames.clone();
        let (meta_len, slot_len) = (
            self.num_pages * META_WORDS * 4,
            self.num_pages * self.slot_words * 4,
        );
        if self.files.is_none() {
            out.meta[..meta_len].copy_from_slice(&self.meta[..meta_len]);
            out.slots[..slot_len].copy_from_slice(&self.slots[..slot_len]);
            return Ok(out);
        }
        match &out.files {
            None => out.spill()?,
            Some(files) => {
                reserve_pages(
                    files,
                    (META_WORDS * 4, out.slot_words * 4),
                    0,
                    out.num_pages,
                )
                .map_err(io_err)?;
            }
        }
        Residency::copy_released(&self.meta, &mut out.meta, meta_len);
        Residency::copy_released(&self.slots, &mut out.slots, slot_len);
        Ok(out)
    }

    pub fn release_resident(&self) {
        if self.files.is_some() {
            self.residency.release(&[&self.meta, &self.slots]);
        }
    }

    pub fn alloc(&mut self, kind: Kind) -> Result<u32, BpannError> {
        if self.num_pages == self.capacity {
            self.grow(self.capacity * 2)?;
        }
        let id = self.num_pages as u32;
        if let Some(files) = &self.files {
            let n = id as usize;
            reserve_pages(files, (META_WORDS * 4, self.slot_words * 4), n, n + 1)
                .map_err(io_err)?;
        }
        self.num_pages += 1;
        self.meta_words_mut(id).copy_from_slice(&[
            kind_tag(kind),
            0,
            f32::INFINITY.to_bits(),
            NO_PARENT,
        ]);
        self.frames.on_alloc();
        Ok(id)
    }

    pub fn set_kind(&mut self, id: u32, kind: Kind) {
        let m = self.meta_words_mut(id);
        m[0] = kind_tag(kind) | (m[0] & LEN_MASK);
    }

    fn grow(&mut self, capacity: usize) -> Result<(), BpannError> {
        let (meta_bytes, slot_bytes) = (capacity * META_WORDS * 4, capacity * self.slot_words * 4);
        if self.files.is_none() && meta_bytes + slot_bytes > self.residency.budget() {
            self.spill()?;
        }
        match &self.files {
            Some((meta_file, slot_file)) => {
                self.meta = map(Some(meta_file), meta_bytes)?;
                self.slots = map(Some(slot_file), slot_bytes)?;
            }
            None => {
                grow_anon(&mut self.meta, meta_bytes)?;
                grow_anon(&mut self.slots, slot_bytes)?;
            }
        }
        self.capacity = capacity;
        self.update_tracking()
    }

    #[inline]
    fn meta_words(&self, id: u32) -> &[u32] {
        let i = id as usize;
        assert!(i < self.num_pages, "tree page {id} out of range");
        unsafe {
            std::slice::from_raw_parts(
                (self.meta.as_ptr() as *const u32).add(i * META_WORDS),
                META_WORDS,
            )
        }
    }

    #[inline]
    fn meta_words_mut(&mut self, id: u32) -> &mut [u32] {
        let i = id as usize;
        assert!(i < self.num_pages, "tree page {id} out of range");
        unsafe {
            std::slice::from_raw_parts_mut(
                (self.meta.as_mut_ptr() as *mut u32).add(i * META_WORDS),
                META_WORDS,
            )
        }
    }

    #[inline]
    fn slot_words(&self, id: u32) -> &[u32] {
        let i = id as usize;
        assert!(i < self.num_pages, "tree page {id} out of range");
        self.residency.touch(
            i * self.slot_words * 4,
            self.slot_words * 4,
            &[&self.meta, &self.slots],
        );
        let n = self.slot_words;
        unsafe { std::slice::from_raw_parts((self.slots.as_ptr() as *const u32).add(i * n), n) }
    }

    #[inline]
    fn slot_words_mut(&mut self, id: u32) -> &mut [u32] {
        let i = id as usize;
        assert!(i < self.num_pages, "tree page {id} out of range");
        self.residency.touch(
            i * self.slot_words * 4,
            self.slot_words * 4,
            &[&self.meta, &self.slots],
        );
        let n = self.slot_words;
        unsafe {
            std::slice::from_raw_parts_mut((self.slots.as_mut_ptr() as *mut u32).add(i * n), n)
        }
    }

    pub fn is_leaf(&self, id: u32) -> bool {
        self.meta_words(id)[0] & !LEN_MASK == kind_tag(Kind::Leaf)
    }

    pub fn len(&self, id: u32) -> usize {
        (self.meta_words(id)[0] & LEN_MASK) as usize
    }

    pub fn ids(&self, id: u32) -> &[u32] {
        let n = self.len(id);
        &self.slot_words(id)[..n]
    }

    pub(super) fn raw_block(&self, id: u32) -> &[f32] {
        let n = self.len(id) * self.num_dim;
        let words = &self.slot_words(id)[SLOT_ENTRIES..SLOT_ENTRIES + n];
        unsafe { std::slice::from_raw_parts(words.as_ptr() as *const f32, n) }
    }

    pub(super) fn block_mut(&mut self, id: u32) -> &mut [f32] {
        let n = self.len(id) * self.num_dim;
        let words = &mut self.slot_words_mut(id)[SLOT_ENTRIES..SLOT_ENTRIES + n];
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut f32, n) }
    }

    pub fn entry_mut(&mut self, id: u32, slot: usize) -> &mut [f32] {
        self.make_current(id);
        let d = self.num_dim;
        &mut self.block_mut(id)[slot * d..(slot + 1) * d]
    }

    pub fn set_entries(&mut self, id: u32, ids: &[u32], block: &[f32]) {
        let n = ids.len();
        assert!(
            n <= SLOT_ENTRIES && block.len() == n * self.num_dim,
            "bad entries for page {id}"
        );
        let words = self.slot_words_mut(id);
        words[..n].copy_from_slice(ids);
        for (w, &v) in words[SLOT_ENTRIES..].iter_mut().zip(block) {
            *w = v.to_bits();
        }
        let m = self.meta_words_mut(id);
        m[0] = (m[0] & !LEN_MASK) | n as u32;
        self.frames.stamp_block(id);
    }

    pub fn push_entry(&mut self, id: u32, entry_id: u32, v: &[f32]) {
        let (n, d) = (self.len(id), self.num_dim);
        assert!(n < SLOT_ENTRIES && v.len() == d, "page {id} is full");
        self.make_current(id);
        let words = self.slot_words_mut(id);
        words[n] = entry_id;
        for (w, &x) in words[SLOT_ENTRIES + n * d..].iter_mut().zip(v) {
            *w = x.to_bits();
        }
        self.meta_words_mut(id)[0] += 1;
    }

    pub fn count(&self, id: u32) -> usize {
        self.meta_words(id)[1] as usize
    }

    pub fn set_count(&mut self, id: u32, n: usize) {
        self.meta_words_mut(id)[1] = n as u32;
    }

    pub fn radius(&self, id: u32) -> f32 {
        self.frames
            .radius_bound(id, f32::from_bits(self.meta_words(id)[2]))
    }

    pub fn set_radius(&mut self, id: u32, r: f32) {
        self.meta_words_mut(id)[2] = r.to_bits();
        self.frames.stamp_radius(id);
    }

    pub fn parent(&self, id: u32) -> Option<u32> {
        Some(self.meta_words(id)[3]).filter(|&p| p != NO_PARENT)
    }

    pub fn set_parent(&mut self, id: u32, parent: Option<u32>) {
        self.meta_words_mut(id)[3] = parent.unwrap_or(NO_PARENT);
    }
}

#[cfg(test)]
#[path = "tree_store_tests.rs"]
mod tests;
