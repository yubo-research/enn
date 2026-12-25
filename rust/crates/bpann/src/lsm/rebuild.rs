use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::compact::CompactionJob;
use crate::lsm::dyadic::scales_share_a_grid;
use crate::lsm::run::LsmRun;
use crate::lsm::LsmKdIndex;

pub(crate) fn built_under(run: &LsmRun, inv_scale: &[f64]) -> bool {
    match &run.built_inv_scale {
        Some(built) => scales_share_a_grid(built, inv_scale),
        None => scales_share_a_grid(&vec![1.0; inv_scale.len()], inv_scale),
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::build::build_run;
    use crate::lsm::leaf::{LeafLayout, RowBatch};
    use crate::lsm::page_sink::RunMedium;

    #[test]
    fn a_run_without_a_recorded_scale_counts_as_built_unscaled() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut rows = RowBatch::with_capacity(2, 1, 2);
        rows.push(0, &[0.1, 0.2], &[0.0]);
        rows.push(1, &[0.3, 0.4], &[1.0]);
        let scaled = [8.0, 1.0];
        let mut run =
            build_run(dir.path(), 0, LeafLayout::new(2, 1), &rows, &[], &scaled, RunMedium::Memory).unwrap();
        assert!(built_under(&run, &scaled) && !built_under(&run, &[1.0, 1.0]));
        run.built_inv_scale = None;
        assert!(built_under(&run, &[1.0, 1.0]) && !built_under(&run, &scaled));
    }
}
