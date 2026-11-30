use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::lsh::io_error;
use super::lsm_key::Frame;
use super::lsm_key::MAX_AXES;
use super::lsm_keying::Keying;
use super::lsm_merge::{sort_rows, write_sorted, MergeIo, MergeJob};
use super::lsm_pace::Job;
use super::lsm_pbuild::PtBuild;
use super::lsm_run::{remove_run, Run, RunMeta, RunWriter, Shape};
use crate::backend::MmapColumnStore;
use crate::error::ENNError;

pub(crate) const STOP_EPS: f64 = 0.3;

pub(crate) const LSM_META: &str = "o1l_meta.json";

pub(crate) fn selected(work_dir: &Path) -> bool {
    work_dir.join(LSM_META).exists()
        || std::env::var("ENN_O1_KIND").is_ok_and(|v| v.eq_ignore_ascii_case("lsm"))
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok()).map(|v| v as usize)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Variant {
    pub ptree: bool,
    pub pt_axis: bool,
    pub raw_boxes: bool,
    pub float_keys: bool,
    pub no_rekey: bool,
    pub axis_proj: bool,
    pub step: u64,
}

impl Variant {
    pub(crate) const KD: Self = Self { ptree: true, pt_axis: true, raw_boxes: true, float_keys: false, no_rekey: false, axis_proj: false, step: 1 };
}

#[cfg(test)]
thread_local! {
    static TEST_VARIANT: std::cell::Cell<Option<Variant>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn use_variant(v: Variant) {
    TEST_VARIANT.with(|c| c.set(Some(v)));
}

fn new_variant() -> Variant {
    #[cfg(test)]
    if let Some(v) = TEST_VARIANT.with(std::cell::Cell::get) {
        return v;
    }
    Variant::KD
}

fn step_of(meta: &LsmMeta) -> u64 {
    #[cfg(test)]
    if let Some(v) = TEST_VARIANT.with(std::cell::Cell::get) {
        return v.step;
    }
    match meta.ptree {
        true => Variant::KD.step,
        false => 0,
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct LsmStats {
    pub flushes: u64,
    pub merges: u64,
    pub flush_ns: u64,
    pub merge_ns: u64,
    pub max_merge_ns: u64,
    pub max_merge_rows: u64,
    pub merged_rows: u64,
    pub resorted_rows: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub rehashes: u64,
    #[serde(default)]
    pub backlog: u64,
    #[serde(default)]
    pub sync_ns: u64,
    #[serde(default)]
    pub refreshes: u64,
    #[serde(default)]
    pub refreshed_rows: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LsmMeta {
    pub d: usize,
    pub block: usize,
    pub l0_rows: usize,
    pub ratio: usize,
    pub seed: u64,
    pub flushed: u64,
    pub next_id: u64,
    pub frame: Frame,
    #[serde(default)]
    pub float_keys: bool,
    #[serde(default)]
    pub raw_boxes: bool,
    #[serde(default)]
    pub no_rekey: bool,
    #[serde(default)]
    pub axis_proj: bool,
    #[serde(default)]
    pub ptree: bool,
    #[serde(default)]
    pub pt_axis: bool,
    pub runs: Vec<RunMeta>,
    pub stats: LsmStats,
}

pub(crate) const CODE_WIN: usize = 8;
pub(crate) const BLOCK_WIN: usize = 4;

pub(crate) struct LsmIndex {
    pub(crate) dir: PathBuf,
    pub(crate) shape: Shape,
    pub(crate) keying: Keying,
    pub(crate) meta: LsmMeta,
    pub(crate) runs: Vec<Run>,
    pub(crate) max_rows: usize,
    pub(crate) stop_eps: f64,
    pub(crate) span: usize,
    pub(crate) code_win: usize,
    pub(crate) block_win: usize,
    pub(crate) n: usize,
    pub(crate) step: u64,
    pub(crate) active: Vec<Job>,
    pub(crate) refresh_credit: u64,
}

impl LsmIndex {
    pub(crate) fn open(work_dir: &Path, seed: u64, fallback_scale: &[f64], rows: &MmapColumnStore) -> Result<Self, ENNError> {
        let d = rows.ncols;
        let stored: Option<LsmMeta> = ennbo_bpann::bpann_read_json(&work_dir.join(LSM_META)).map_err(io_error)?;
        let meta = stored.unwrap_or_else(|| {
            let v = new_variant();
            let block = env_usize("ENN_LSM_BLOCK").unwrap_or(4096);
            let l0 = env_usize("ENN_LSM_L0").unwrap_or((1usize << 20) / (8 * d.max(1)));
            LsmMeta {
                d,
                block,
                l0_rows: l0.max(256),
                ratio: env_usize("ENN_LSM_T").unwrap_or(4).max(2),
                seed,
                flushed: 0,
                next_id: 0,
                frame: Frame { scale: fallback_scale.to_vec(), ..Frame::default() },
                float_keys: v.float_keys,
                raw_boxes: v.raw_boxes,
                no_rekey: v.no_rekey,
                axis_proj: v.axis_proj && d <= MAX_AXES,
                ptree: v.ptree,
                pt_axis: v.pt_axis,
                runs: Vec::new(),
                stats: LsmStats::default(),
            }
        });
        let keying = Keying::open(d, meta.seed, meta.axis_proj, meta.raw_boxes);
        let shape = Shape::new(d, keying.proj.m, keying.bdim(), meta.block);
        let runs = meta.runs.iter().map(|r| Run::open(work_dir, &shape, r.clone())).collect::<Result<_, _>>()?;
        let step = step_of(&meta);
        let mut index = Self {
            dir: work_dir.to_path_buf(),
            shape,
            keying,
            meta,
            runs,
            max_rows: 3200,
            stop_eps: STOP_EPS,
            span: env_usize("ENN_LSM_SPAN").unwrap_or(1).max(1),
            code_win: CODE_WIN,
            block_win: BLOCK_WIN,
            n: 0,
            step,
            active: Vec::new(),
            refresh_credit: 0,
        };
        index.save()?;
        index.insert_rows(rows, 0)?;
        Ok(index)
    }

    fn save(&mut self) -> Result<(), ENNError> {
        self.meta.stats.sync_ns = super::lsm_wb::SYNC_NS.load(std::sync::atomic::Ordering::Relaxed);
        ennbo_bpann::bpann_write_json(&self.dir.join(LSM_META), &self.meta).map_err(io_error)
    }

    pub(crate) fn hash_scale(&self) -> &[f64] {
        &self.meta.frame.scale
    }

    pub(crate) fn rehash(&mut self, scale: &[f64]) -> Result<(), ENNError> {
        if !self.meta.no_rekey && scale != self.meta.frame.scale.as_slice() {
            self.meta.frame = Frame { scale: scale.to_vec(), ..Frame::default() };
            self.meta.stats.rehashes += 1;
            self.save()?;
        }
        Ok(())
    }

    pub(crate) fn insert_rows(&mut self, rows: &MmapColumnStore, _start: usize) -> Result<(), ENNError> {
        let new = rows.nrows.saturating_sub(self.n) as u64;
        self.n = rows.nrows;
        while rows.nrows as u64 - self.meta.flushed >= self.meta.l0_rows as u64 {
            self.flush(rows)?;
            self.compact()?;
        }
        if self.step > 0 {
            self.advance(new, 0)?;
            self.refresh(new)?;
        }
        Ok(())
    }

    pub(crate) fn maintain(&mut self, rows: u64) -> Result<usize, ENNError> {
        self.compact()?;
        if !self.active.is_empty() {
            self.advance(0, rows)?;
        }
        self.save()?;
        Ok(self.active.iter().map(Job::left).sum::<u64>() as usize)
    }

    fn advance(&mut self, new: u64, extra: u64) -> Result<(), ENNError> {
        let t0 = Instant::now();
        let z_rows = self.step.saturating_mul(new).saturating_add(extra);
        let mut i = 0;
        while i < self.active.len() {
            match matches!(self.active[i], Job::Z(_)) && self.active[i].step(z_rows)?.is_some() {
                true => {
                    let mg = self.active.swap_remove(i);
                    self.publish(mg, &t0)?;
                }
                false => i += 1,
            }
        }
        let mut credit = extra.saturating_add(self.active.iter().map(|j| j.need(new, self.step)).sum());
        while let (true, Some(i)) = (credit > 0, super::lsm_pace::next_pt(&self.active)) {
            let Some(unspent) = self.active[i].step(credit)? else {
                break;
            };
            credit = unspent;
            let mg = self.active.swap_remove(i);
            self.publish(mg, &t0)?;
        }
        self.meta.stats.merge_ns += t0.elapsed().as_nanos() as u64;
        self.compact()?;
        self.meta.stats.backlog = self.active.iter().map(Job::left).sum();
        Ok(())
    }

    fn publish(&mut self, mg: Job, t0: &Instant) -> Result<(), ENNError> {
        let inputs = mg.inputs().to_vec();
        let (meta, io) = mg.finish()?;
        self.runs.retain(|r| !inputs.contains(&r.meta.id));
        self.meta.runs.retain(|r| !inputs.contains(&r.id));
        self.runs.push(Run::open(&self.dir, &self.shape, meta.clone())?);
        self.meta.runs.push(meta);
        self.account(io, t0.elapsed().as_nanos() as u64, 0);
        self.save()?;
        inputs.iter().for_each(|&i| remove_run(&self.dir, i));
        Ok(())
    }

    fn account(&mut self, io: MergeIo, ns: u64, rows: u64) {
        let st = &mut self.meta.stats;
        st.max_merge_ns = st.max_merge_ns.max(ns);
        st.max_merge_rows = st.max_merge_rows.max(rows);
        st.merged_rows += rows;
        st.resorted_rows += io.resorted;
        st.bytes_written += io.written;
        st.bytes_read += io.read;
    }

    pub(crate) fn take_id(&mut self) -> u64 {
        self.meta.next_id += 1;
        self.meta.next_id - 1
    }

    fn flush(&mut self, rows: &MmapColumnStore) -> Result<(), ENNError> {
        let t0 = Instant::now();
        let lo = self.meta.flushed as usize;
        let hi = lo + self.meta.l0_rows;
        let x = rows.mmap_row_range(lo, hi)?;
        let x: Vec<f64> = x.iter().copied().collect();
        let ids: Vec<u32> = (lo as u32..hi as u32).collect();
        if self.meta.frame.center.is_empty() && !self.meta.float_keys {
            let mut zs = vec![0.0; ids.len() * self.shape.m];
            for (z, r) in zs.chunks_exact_mut(self.shape.m).zip(x.chunks_exact(self.shape.d)) {
                self.keying.proj.project(r, &self.meta.frame.scale, z);
            }
            self.meta.frame.fit(&zs, self.shape.m);
        }
        let id = self.take_id();
        let mut w = RunWriter::create(&self.dir, id, self.shape, true)?;
        match self.meta.ptree {
            true => self.pt_build(0).write_ordered(&mut w, &ids, &x)?,
            false => {
                let (order, zs) = sort_rows(&self.keying, &self.meta.frame, &ids, &x);
                write_sorted(&mut w, &self.keying, &order, &ids, &x, &zs)?;
            }
        }
        let (n, bytes) = w.finish()?;
        let meta = RunMeta { id, level: 0, rows: n, frame: self.meta.frame.clone() };
        self.runs.push(Run::open(&self.dir, &self.shape, meta.clone())?);
        self.meta.runs.push(meta);
        self.meta.flushed = hi as u64;
        let st = &mut self.meta.stats;
        st.flushes += 1;
        st.bytes_written += bytes;
        st.flush_ns += t0.elapsed().as_nanos() as u64;
        self.save()
    }

    fn pt_build(&self, next_tmp: u64) -> PtBuild<'_> {
        let (dir, shape, keying, frame, axis) = (&self.dir, self.shape, &self.keying, &self.meta.frame, self.meta.pt_axis);
        PtBuild { dir, shape, keying, frame, axis, next_tmp, pace: None, credit: std::cell::Cell::new(0) }
    }

    fn busy(&self, id: u64) -> bool {
        self.active.iter().any(|m| m.inputs().contains(&id))
    }

    fn full_level(&self) -> Option<u32> {
        let top = self.meta.runs.iter().map(|r| r.level).max()?;
        (0..=top)
            .filter(|&l| !self.active.iter().any(|m| m.level() == l + 1 && !m.refreshing()))
            .find(|&l| self.meta.runs.iter().filter(|r| r.level == l && !self.busy(r.id)).count() >= self.meta.ratio)
    }

    fn compact(&mut self) -> Result<(), ENNError> {
        while let Some(level) = self.full_level() {
            match self.step == 0 || self.small_merge(level) {
                true => self.merge_level(level)?,
                false => self.start_level(level)?,
            }
        }
        Ok(())
    }

    fn small_merge(&self, level: u32) -> bool {
        let rows: u64 = self.meta.runs.iter().filter(|r| r.level == level).map(|r| r.rows).sum();
        self.meta.ptree && rows <= 2 * super::lsm_pbuild::mem_rows_of(&self.shape)
    }

    fn start_level(&mut self, level: u32) -> Result<(), ENNError> {
        let inputs: Vec<Run> = self
            .meta
            .runs
            .iter()
            .filter(|r| r.level == level && !self.busy(r.id))
            .map(|r| Run::open_bare(&self.dir, r.clone()))
            .collect::<Result<_, _>>()?;
        let rows: u64 = inputs.iter().map(|r| r.meta.rows).sum();
        let out_id = self.take_id();
        let mut next_tmp = (1u64 << 62) | (out_id << 20);
        let mg = match self.meta.ptree {
            true => {
                let spec = super::lsm_pacer::PtSpec { dir: self.dir.clone(), shape: self.shape, keying: self.keying.clone(), frame: self.meta.frame.clone(), axis: self.meta.pt_axis, next_tmp };
                Job::Pt(super::lsm_pace::PtJob::spawn(spec, inputs, out_id, level + 1, (self.n as u64, super::lsm_pace::window_of(rows)))?)
            }
            false => {
                let job = MergeJob { dir: &self.dir, shape: self.shape, keying: &self.keying, frame: &self.meta.frame };
                Job::Z(Box::new(job.start(inputs, out_id, level + 1, &mut next_tmp)?))
            }
        };
        self.meta.stats.merges += 1;
        self.meta.stats.max_merge_rows = self.meta.stats.max_merge_rows.max(rows);
        self.meta.stats.merged_rows += rows;
        self.active.push(mg);
        self.save()
    }

    fn merge_level(&mut self, level: u32) -> Result<(), ENNError> {
        let t0 = Instant::now();
        let (inputs, keep): (Vec<Run>, Vec<Run>) = std::mem::take(&mut self.runs).into_iter().partition(|r| r.meta.level == level);
        self.runs = keep;
        let ids: Vec<u64> = inputs.iter().map(|r| r.meta.id).collect();
        let rows: u64 = inputs.iter().map(|r| r.meta.rows).sum();
        let out_id = self.take_id();
        let mut next_tmp = (1u64 << 62) | (out_id << 20);
        let (meta, io) = match self.meta.ptree {
            true => self.pt_build(next_tmp).build(inputs, out_id, level + 1)?,
            false => {
                let job = MergeJob { dir: &self.dir, shape: self.shape, keying: &self.keying, frame: &self.meta.frame };
                job.merge(inputs, out_id, level + 1, &mut next_tmp)?
            }
        };
        self.runs.push(Run::open(&self.dir, &self.shape, meta.clone())?);
        self.meta.runs.retain(|r| r.level != level);
        self.meta.runs.push(meta);
        let ns = t0.elapsed().as_nanos() as u64;
        self.meta.stats.merges += 1;
        self.meta.stats.merge_ns += ns;
        self.account(io, ns, rows);
        self.save()?;
        ids.iter().for_each(|&i| remove_run(&self.dir, i));
        Ok(())
    }

    pub(crate) fn blocks(&self) -> usize {
        self.runs.iter().map(|r| self.shape.blocks(r.meta.rows)).sum()
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.runs.len() * 256 + self.meta.frame.scale.len() * 8 * (1 + self.runs.len())
    }

    pub(crate) fn set_budget(&mut self, _max_leaves: usize, max_candidates: usize) {
        self.max_rows = max_candidates.max(1);
    }

    pub(crate) fn set_stop_eps(&mut self, eps: f64) {
        self.stop_eps = eps.max(0.0);
    }

    pub(crate) fn set_read_windows(&mut self, code: usize, block: usize) {
        self.code_win = code.max(1);
        self.block_win = block.max(1);
    }

    pub(crate) fn near_enough(&self, lb: f64, t: f64) -> bool {
        self.stop_eps > 0.0 && t.is_finite() && lb * (1.0 + self.stop_eps).powi(2) >= t
    }
}
