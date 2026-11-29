use super::lsm::LsmIndex;
use super::lsm_pace::{Job, PtJob};
use super::lsm_pacer::PtSpec;
use super::lsm_run::Run;
use crate::error::ENNError;

pub(crate) const STALE: f64 = 0.1;
pub(crate) const REFRESH_CREDIT: u64 = 1;

pub(crate) fn staleness(run: &[f64], now: &[f64]) -> f64 {
    let norm = |s: &[f64]| {
        let inv: Vec<f64> = s.iter().map(|v| 1.0 / v).collect();
        let top = inv.iter().copied().fold(0.0, f64::max);
        inv.into_iter().map(move |v| v / top)
    };
    norm(run).zip(norm(now)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

impl LsmIndex {
    pub(crate) fn refresh(&mut self, new: u64) -> Result<(), ENNError> {
        if !self.meta.ptree || self.step == 0 || self.meta.no_rekey {
            return Ok(());
        }
        self.refresh_credit = self.refresh_credit.saturating_add(new.saturating_mul(REFRESH_CREDIT));
        if self.active.iter().any(Job::refreshing) {
            return Ok(());
        }
        let now = &self.meta.frame.scale;
        let pick = self
            .meta
            .runs
            .iter()
            .filter(|r| !self.active.iter().any(|j| j.inputs().contains(&r.id)))
            .map(|r| (staleness(&r.frame.scale, now), r))
            .filter(|(s, _)| *s >= STALE)
            .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.rows.cmp(&b.1.rows)))
            .map(|(_, r)| r.clone());
        let Some(run) = pick else {
            return Ok(());
        };
        if self.refresh_credit < run.rows {
            return Ok(());
        }
        self.refresh_credit -= run.rows;
        let out_id = self.take_id();
        let next_tmp = (1u64 << 62) | (out_id << 20);
        let spec = PtSpec { dir: self.dir.clone(), shape: self.shape, keying: self.keying.clone(), frame: self.meta.frame.clone(), axis: self.meta.pt_axis, next_tmp };
        let (level, rows) = (run.level, run.rows);
        let input = vec![Run::open_bare(&self.dir, run)?];
        let job = PtJob::spawn(spec, input, out_id, level, (self.n as u64, (rows / 2).max(1)))?;
        self.active.push(Job::Pt(job.refreshing()));
        self.meta.stats.refreshes += 1;
        self.meta.stats.refreshed_rows += rows;
        Ok(())
    }
}
