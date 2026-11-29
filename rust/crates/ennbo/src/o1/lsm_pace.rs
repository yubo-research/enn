use std::sync::Arc;
use std::thread::JoinHandle;

use super::lsm_merge::{MergeIo, Merger};
use super::lsm_pacer::{Pacer, PtSpec};
use super::lsm_pbuild::PtBuild;
use super::lsm_run::{remove_run, Run, RunMeta};
use crate::error::ENNError;

type BuildResult = Result<(RunMeta, MergeIo), ENNError>;

pub(crate) struct PtJob {
    pace: Arc<Pacer>,
    handle: Option<JoinHandle<BuildResult>>,
    inputs: Vec<u64>,
    level: u32,
    total: u64,
    deadline: u64,
    window: u64,
    refresh: bool,
}

impl PtJob {
    pub(crate) fn spawn(spec: PtSpec, inputs: Vec<Run>, out_id: u64, level: u32, (now, window): (u64, u64)) -> Result<Self, ENNError> {
        let ids = inputs.iter().map(|r| r.meta.id).collect();
        let rows: u64 = inputs.iter().map(|r| r.meta.rows).sum();
        let total = super::lsm_pbuild::work_rows(&spec.shape, rows);
        let pace = Arc::new(Pacer::default());
        let p = Arc::clone(&pace);
        let handle = std::thread::Builder::new()
            .name("enn-ptree".into())
            .spawn(move || run_job(spec, inputs, out_id, level, &p))
            .map_err(super::lsh::io_error)?;
        Ok(Self { pace, handle: Some(handle), inputs: ids, level, total, deadline: now + window, window, refresh: false })
    }

    pub(crate) fn refreshing(mut self) -> Self {
        self.refresh = true;
        self
    }

    fn join(&mut self) -> BuildResult {
        let h = self.handle.take().ok_or_else(|| ENNError::InvalidParameter("paced build already joined".into()))?;
        h.join().map_err(|_| ENNError::InvalidParameter("paced build panicked".into()))?
    }
}

impl Drop for PtJob {
    fn drop(&mut self) {
        if self.handle.is_some() {
            self.pace.set(|s| s.abort = true);
            let _ = self.join();
        }
    }
}

pub(crate) enum Job {
    Z(Box<Merger>),
    Pt(PtJob),
}

impl Job {
    pub(crate) fn inputs(&self) -> &[u64] {
        match self {
            Job::Z(m) => &m.inputs,
            Job::Pt(p) => &p.inputs,
        }
    }

    pub(crate) fn level(&self) -> u32 {
        match self {
            Job::Z(m) => m.level,
            Job::Pt(p) => p.level,
        }
    }

    pub(crate) fn refreshing(&self) -> bool {
        matches!(self, Job::Pt(p) if p.refresh)
    }

    pub(crate) fn left(&self) -> u64 {
        match self {
            Job::Z(m) => m.total - m.done,
            Job::Pt(p) => p.total.saturating_sub(p.pace.lock().used),
        }
    }

    pub(crate) fn step(&mut self, rows: u64) -> Result<Option<u64>, ENNError> {
        match self {
            Job::Z(m) => Ok(m.step(rows)?.then_some(0)),
            Job::Pt(p) => Ok(p.pace.grant(rows)),
        }
    }

    pub(crate) fn need(&self, new: u64, min_rate: u64) -> u64 {
        let Job::Pt(p) = self else {
            return 0;
        };
        let due = (p.total as u128 * new as u128).div_ceil(p.window.max(1) as u128) as u64;
        due.max(min_rate.saturating_mul(new))
    }

    pub(crate) fn finish(self) -> BuildResult {
        match self {
            Job::Z(m) => (*m).finish(),
            Job::Pt(mut p) => p.join(),
        }
    }
}

const WINDOW_DIV: u64 = 30;

pub(crate) fn window_of(rows: u64) -> u64 {
    (rows / WINDOW_DIV).max(1)
}

pub(crate) fn next_pt(jobs: &[Job]) -> Option<usize> {
    let max_started = std::env::var("ENN_PT_ACTIVE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).max(1);
    let pts: Vec<(usize, bool, u64)> = jobs
        .iter()
        .enumerate()
        .filter_map(|(i, j)| match j {
            Job::Pt(p) => Some((i, p.pace.lock().used > 0, p.deadline)),
            Job::Z(_) => None,
        })
        .collect();
    let room = pts.iter().filter(|p| p.1).count() < max_started;
    pts.iter().filter(|p| p.1 || room).min_by_key(|p| p.2).map(|p| p.0)
}

struct DoneGuard<'a>(&'a Pacer);

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        self.0.set(|s| s.done = true);
    }
}

fn run_job(spec: PtSpec, inputs: Vec<Run>, out_id: u64, level: u32, pace: &Pacer) -> BuildResult {
    let _done = DoneGuard(pace);
    let base = spec.next_tmp;
    let res = pace.take().and_then(|got| {
        let mut b = PtBuild::paced(&spec, pace, got);
        let r = b.build(inputs, out_id, level);
        if r.is_err() {
            (base..b.next_tmp).for_each(|t| remove_run(&spec.dir, t));
        }
        r
    });
    if res.is_err() {
        remove_run(&spec.dir, out_id);
    }
    crate::metric_auto::release_free_heap();
    res
}
