use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::compact::CompactionJob;
use crate::lsm::dyadic::Grid;
use crate::lsm::run::LsmRun;
use crate::lsm::LsmKdIndex;

pub(crate) fn built_under(run: &LsmRun, inv_scale: &[f64]) -> bool {
    let unit;
    let built = match &run.built_inv_scale {
        Some(s) => s.as_slice(),
        None => {
            unit = vec![1.0; inv_scale.len()];
            unit.as_slice()
        }
    };
    built.len() == inv_scale.len() && Grid::from_inv_scale(built) == Grid::from_inv_scale(inv_scale)
}

impl LsmKdIndex {
    pub fn stale_rows(&self, metric: &ScaledMetric) -> usize {
        let inv_scale = metric.inv_scale();
        let jobs = self.compactions.iter().flat_map(|j| j.in_runs.iter());
        self.levels
            .iter()
            .flatten()
            .chain(jobs)
            .filter(|r| !built_under(r, inv_scale))
            .map(|r| r.num_rows)
            .sum()
    }

    pub fn rebuild_stale_runs(&mut self, inv_scale: &[f64]) -> Result<(), BpannError> {
        let all = usize::MAX / 4;
        loop {
            self.start_stale_rebuild(inv_scale)?;
            if self.compactions.is_empty() {
                return Ok(());
            }
            for job in &mut self.compactions {
                job.credit = all;
            }
            self.step_compactions(usize::MAX, inv_scale, all)?;
        }
    }

    pub(crate) fn start_stale_rebuild(&mut self, inv_scale: &[f64]) -> Result<(), BpannError> {
        if self.compactions.iter().any(CompactionJob::is_rebuild) {
            return Ok(());
        }
        let pick = self
            .levels
            .iter()
            .enumerate()
            .flat_map(|(lvl, runs)| runs.iter().enumerate().map(move |(i, r)| (lvl, i, r)))
            .filter(|(_, _, r)| !built_under(r, inv_scale))
            .max_by_key(|(_, _, r)| r.num_rows)
            .map(|(lvl, i, _)| (lvl, i));
        let Some((lvl, i)) = pick else {
            return Ok(());
        };
        let run = self.levels[lvl].remove(i);
        let gen_id = self.next_gen;
        self.next_gen += 1;
        let mut job = CompactionJob::start(
            lvl,
            vec![run],
            self.index_dir.clone(),
            gen_id,
            self.layout,
            inv_scale.to_vec(),
        )?;
        job.out_level = lvl;
        self.compactions.push(job);
        Ok(())
    }
}
