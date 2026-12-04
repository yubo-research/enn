pub mod advise;
pub mod block;
pub mod block_build;
pub mod bucket_io;
pub mod build;
pub mod build_stack;
pub mod cell_dir;
pub mod cell_emit;
pub mod cell_merge;
#[cfg(test)]
mod cell_merge_tests;
pub mod cell_plan;
pub mod compact;
pub mod dyadic;
#[cfg(test)]
mod merge_probe;
#[cfg(test)]
mod path_probe;
pub mod leaf;
pub mod node_id;
pub mod node_ref;
pub mod output;
pub mod page_range;
pub mod page_sink;
pub mod prefetch;
pub mod profile;
pub mod quant;
pub mod query;
pub mod run;
pub mod sample_tree;
pub mod scan;
pub mod temp_rows;

pub use profile::LsmProfile;

use std::fs;
use std::path::PathBuf;

use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};

use crate::error::BpannError;
use crate::lsm::build::build_run;
use crate::lsm::compact::{CompactionJob, StepOutcome};
use crate::lsm::profile::STEP_ROWS;
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::query::{search_batch, LsmSearchResult};
use crate::lsm::run::{io_err, LsmRun, RunShape};
use crate::mmap_store::MmapColumnStore;

const BULK_CHUNK: usize = 16_384;
const MANIFEST_FILE: &str = "pages.bin";

#[derive(Serialize, Deserialize)]
struct RunMeta {
    nodes_name: String,
    leaves_name: String,
    num_rows: usize,
    num_nodes: usize,
    num_leaves: usize,
    #[serde(default)]
    block_bytes: usize,
    root: u32,
    #[serde(default)]
    bbox_min: Vec<f64>,
    #[serde(default)]
    bbox_max: Vec<f64>,
    #[serde(default)]
    has_cells: bool,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    num_dim: usize,
    num_metrics: usize,
    indexed_rows: usize,
    next_gen: u64,
    levels: Vec<Vec<RunMeta>>,
    #[serde(default)]
    profile: LsmProfile,
}

pub struct LsmKdIndex {
    index_dir: PathBuf,
    layout: LeafLayout,
    profile: LsmProfile,
    l0: RowBatch,
    levels: Vec<Vec<LsmRun>>,
    compactions: Vec<CompactionJob>,
    indexed_rows: usize,
    next_gen: u64,
}

impl LsmKdIndex {
    pub fn new(index_dir: PathBuf, num_dim: usize, num_metrics: usize) -> Self {
        Self::new_with_profile(index_dir, num_dim, num_metrics, LsmProfile::Standard)
    }

    pub fn new_with_profile(
        index_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
        profile: LsmProfile,
    ) -> Self {
        let layout = LeafLayout::new(num_dim, num_metrics);
        Self {
            index_dir,
            layout,
            profile,
            l0: RowBatch::with_capacity(num_dim, num_metrics, profile.l0_cap()),
            levels: Vec::new(),
            compactions: Vec::new(),
            indexed_rows: 0,
            next_gen: 1,
        }
    }

    pub fn indexed_rows(&self) -> usize {
        self.indexed_rows
    }

    fn all_runs(&self) -> Vec<&LsmRun> {
        let mut runs: Vec<&LsmRun> = self.levels.iter().flat_map(|lvl| lvl.iter()).collect();
        for job in &self.compactions {
            runs.extend(job.in_runs.iter());
        }
        runs
    }

    pub fn memory_bytes(&self) -> usize {
        let l0_bytes =
            self.l0.len() * (4 + 8 * self.layout.num_dim + 8 * self.layout.num_metrics);
        let runs_bytes: usize = self
            .all_runs()
            .iter()
            .map(|r| r.nodes_bytes() + r.memory_page_bytes())
            .sum();
        l0_bytes + runs_bytes
    }

    pub fn reset(&mut self) {
        self.l0.clear();
        for job in self.compactions.drain(..) {
            for run in job.abort_into_runs() {
                run.delete_files();
            }
        }
        for lvl in self.levels.drain(..) {
            for run in lvl {
                run.delete_files();
            }
        }
        self.indexed_rows = 0;
        let _ = fs::remove_file(self.index_dir.join(MANIFEST_FILE));
    }

    pub fn adopt_persisted(&mut self) -> Result<bool, BpannError> {
        let path = self.index_dir.join(MANIFEST_FILE);
        if !path.exists() {
            return Ok(false);
        }
        let text = fs::read_to_string(&path).map_err(io_err)?;
        let Ok(m) = serde_json::from_str::<Manifest>(&text) else {
            return Ok(false);
        };
        if m.num_dim != self.layout.num_dim || m.num_metrics != self.layout.num_metrics {
            return Ok(false);
        }
        let mut levels = Vec::with_capacity(m.levels.len());
        for lvl in m.levels {
            let mut runs = Vec::with_capacity(lvl.len());
            for rm in lvl {
                let pn = self.index_dir.join(&rm.nodes_name);
                let pl = self.index_dir.join(&rm.leaves_name);
                let blocks_missing = rm.block_bytes > 0 && !run::blocks_path(&pn).exists();
                if !pl.exists() || (rm.num_nodes > 0 && !pn.exists()) || blocks_missing {
                    return Ok(false);
                }
                let shape = RunShape {
                    num_rows: rm.num_rows,
                    num_nodes: rm.num_nodes,
                    num_leaves: rm.num_leaves,
                    block_bytes: rm.block_bytes,
                    root: rm.root,
                    bbox_min: rm.bbox_min,
                    bbox_max: rm.bbox_max,
                };
                let has_cells = rm.has_cells && run::cells_path(&pn).exists();
                let mut run = LsmRun::open_shape(pn, pl, self.layout, shape)?;
                run.has_cells = has_cells;
                runs.push(run);
            }
            levels.push(runs);
        }
        self.l0.clear();
        self.compactions.clear();
        self.levels = levels;
        self.indexed_rows = m.indexed_rows;
        self.next_gen = m.next_gen;
        self.profile = m.profile;
        Ok(true)
    }

    fn push_run(&mut self, level: usize, run: LsmRun) {
        if level >= self.levels.len() {
            self.levels.resize_with(level + 1, Vec::new);
        }
        self.levels[level].push(run);
    }

    fn flush_l0_only(&mut self, inv_scale: &[f64]) -> Result<(), BpannError> {
        if self.l0.is_empty() {
            return Ok(());
        }
        let l0_cap = self.profile.l0_cap();
        let fan_in = self.profile.fan_in();
        let level = (self.l0.len() / l0_cap).max(1).ilog(fan_in) as usize;
        let gen_id = self.next_gen;
        self.next_gen += 1;
        let format = self.profile.run_format(self.l0.len());
        let run = build_run(
            &self.index_dir,
            gen_id,
            self.layout,
            &self.l0,
            &[],
            inv_scale,
            format,
        )?;
        self.l0.clear();
        self.push_run(level, run);
        Ok(())
    }

    fn start_ready_compactions(
        &mut self,
        inv_scale: &[f64],
        init_credit: usize,
    ) -> Result<(), BpannError> {
        let fan_in = self.profile.fan_in();
        for lvl in 0..self.levels.len() {
            if self.levels[lvl].len() < fan_in {
                continue;
            }
            if self.compactions.iter().any(|j| j.level == lvl) {
                continue;
            }
            let in_runs: Vec<LsmRun> = self.levels[lvl].drain(..fan_in).collect();
            let gen_id = self.next_gen;
            self.next_gen += 1;
            let mut job = CompactionJob::start(
                lvl,
                in_runs,
                self.index_dir.clone(),
                gen_id,
                self.layout,
                inv_scale.to_vec(),
                self.profile,
            )?;
            job.credit = init_credit;
            self.compactions.push(job);
        }
        Ok(())
    }

    fn step_compactions(
        &mut self,
        max_steps: usize,
        inv_scale: &[f64],
        init_credit: usize,
    ) -> Result<(), BpannError> {
        for _ in 0..max_steps {
            self.start_ready_compactions(inv_scale, init_credit)?;
            let best = self
                .compactions
                .iter()
                .enumerate()
                .filter(|(_, j)| j.credit >= STEP_ROWS)
                .max_by_key(|(_, j)| j.credit)
                .map(|(i, _)| i);
            let Some(idx) = best else {
                break;
            };
            let (outcome, work) = self.compactions[idx].step()?;
            self.compactions[idx].credit = self.compactions[idx].credit.saturating_sub(work);
            if let StepOutcome::Done(new_run) = outcome {
                let done = self.compactions.remove(idx);
                self.push_run(done.level + 1, *new_run);
            }
        }
        Ok(())
    }

    pub fn sync_from_stores(
        &mut self,
        train_x: &MmapColumnStore,
        train_y: &MmapColumnStore,
        scale_x: bool,
        x_scale: &[f64],
        end: usize,
    ) -> Result<(), BpannError> {
        if self.indexed_rows >= end {
            return Ok(());
        }
        let inv_scale: Vec<f64> = if scale_x {
            x_scale.iter().map(|&s| 1.0 / s).collect()
        } else {
            vec![1.0; self.layout.num_dim]
        };
        let l0_cap = self.profile.l0_cap();
        let work_rate = self.profile.compact_work_rate();
        let bulk = end - self.indexed_rows >= 2 * l0_cap;
        while self.indexed_rows < end {
            let rem = end - self.indexed_rows;
            let cap = if self.l0.is_empty() && rem >= 2 * l0_cap {
                rem.min(BULK_CHUNK)
            } else {
                l0_cap
            };
            let take = cap.saturating_sub(self.l0.len()).min(rem);
            for row in self.indexed_rows..self.indexed_rows + take {
                let x = train_x.mmap_row_slice(row)?;
                let y = train_y.mmap_row_slice(row)?;
                self.l0.push(row as u32, x, y);
            }
            self.indexed_rows += take;
            if self.l0.len() >= l0_cap {
                self.flush_l0_only(&inv_scale)?;
            }
            self.start_ready_compactions(&inv_scale, 0)?;
            for job in &mut self.compactions {
                job.credit += take * work_rate;
            }
            let (budget, init_credit) = if bulk {
                ((take * work_rate / 512).max(16), take * work_rate)
            } else {
                ((take / 32).max(1), 0)
            };
            self.step_compactions(budget, &inv_scale, init_credit)?;
        }
        Ok(())
    }

    pub fn persist(&mut self, scale_x: bool, x_scale: &[f64]) -> Result<(), BpannError> {
        let inv_scale: Vec<f64> = if scale_x {
            x_scale.iter().map(|&s| 1.0 / s).collect()
        } else {
            vec![1.0; self.layout.num_dim]
        };
        if !self.l0.is_empty() && self.indexed_rows >= self.profile.l0_cap() {
            self.flush_l0_only(&inv_scale)?;
        }
        for job in self.compactions.drain(..) {
            let lvl = job.level;
            for run in job.abort_into_runs() {
                if lvl >= self.levels.len() {
                    self.levels.resize_with(lvl + 1, Vec::new);
                }
                self.levels[lvl].push(run);
            }
        }
        for run in self.levels.iter_mut().flatten() {
            run.persist_to_disk()?;
        }
        let persisted_rows: usize = self
            .levels
            .iter()
            .flat_map(|l| l.iter())
            .map(|r| r.num_rows)
            .sum();
        fs::create_dir_all(&self.index_dir).map_err(io_err)?;
        let levels: Vec<Vec<RunMeta>> = self
            .levels
            .iter()
            .map(|lvl| {
                lvl.iter()
                    .map(|r| RunMeta {
                        nodes_name: r.path_nodes.file_name().unwrap().to_string_lossy().into(),
                        leaves_name: r.path_leaves.file_name().unwrap().to_string_lossy().into(),
                        num_rows: r.num_rows,
                        num_nodes: r.num_nodes,
                        num_leaves: r.num_leaves,
                        block_bytes: r.block_bytes,
                        root: r.root,
                        bbox_min: r.bbox_min.clone(),
                        bbox_max: r.bbox_max.clone(),
                        has_cells: r.has_cells,
                    })
                    .collect()
            })
            .collect();
        let manifest = Manifest {
            num_dim: self.layout.num_dim,
            num_metrics: self.layout.num_metrics,
            indexed_rows: persisted_rows,
            next_gen: self.next_gen,
            levels,
            profile: self.profile,
        };
        let text = serde_json::to_string(&manifest)
            .map_err(|e| BpannError::InvalidParameter(e.to_string()))?;
        fs::write(self.index_dir.join(MANIFEST_FILE), text).map_err(io_err)?;
        let header = format!("{{\"lsm\": true, \"indexed_rows\": {}}}\n", self.indexed_rows);
        fs::write(self.index_dir.join("header.json"), header).map_err(io_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        train_x: &MmapColumnStore,
        train_y: &MmapColumnStore,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
        scale_x: bool,
        x_scale: &[f64],
    ) -> Result<LsmSearchResult, BpannError> {
        let runs = self.all_runs();
        let ctx = query::LsmSearchCtx {
            l0: &self.l0,
            runs: &runs,
            layout: &self.layout,
            train_x,
            train_y,
            indexed_rows: self.indexed_rows,
            scale_x,
            x_scale,
            leaf_budget: self.profile.leaf_budget(train_x.nrows),
        };
        search_batch(&ctx, queries, search_k, exclude_nearest)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_trimmed(
        &self,
        train_x: &MmapColumnStore,
        train_y: &MmapColumnStore,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
        scale_x: bool,
        x_scale: &[f64],
    ) -> Result<query::SearchWithYResult, BpannError> {
        let res = self.search(
            train_x,
            train_y,
            queries,
            search_k,
            exclude_nearest,
            scale_x,
            x_scale,
        )?;
        let orig_k = res.indices.ncols();
        let (d, i) = query::trim_trailing_invalid_neighbor_cols(res.dist2s, res.indices);
        let y = res
            .y_neighbors
            .map(|ya| query::trim_y_neighbors(ya, i.nrows(), orig_k, i.ncols()));
        Ok((d, i, y))
    }
}
