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
pub mod coords;
pub mod dyadic;
pub(crate) mod exact;
mod exact_cols;
#[cfg(test)]
mod exact_scan_tests;
mod gram;
mod gram_cols;
mod index_cache;
pub mod leaf;
pub(crate) mod leaf_score;
mod leaf_simd;
mod leaf_wave;
#[cfg(test)]
mod merge_probe;
pub mod node_id;
pub mod node_ref;
mod orphans;
pub mod output;
pub mod page_range;
pub mod page_sink;
#[cfg(test)]
mod path_probe;
#[cfg(test)]
mod persist_tests;
mod pinned_index;
pub mod prefetch;
pub mod profile;
pub mod quant;
pub mod query;
#[cfg(test)]
mod query_tests;
pub(crate) mod query_threads;
#[cfg(test)]
mod query_threads_tests;
mod rebuild;
pub(crate) mod route;
pub mod row_batch;
pub mod row_stream;
pub mod run;
#[cfg(test)]
mod run_count_tests;
#[cfg(test)]
mod run_reach_tests;
pub mod sample_tree;
pub mod scan;
pub mod search_ctx;
pub mod temp_rows;
pub mod topk;

use std::fs;
use std::path::PathBuf;

use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::build::build_run;
use crate::lsm::compact::{CompactionJob, StepOutcome};
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::query::{search_batch, LsmSearchResult};
use crate::lsm::run::{io_err, LsmRun, RunShape};
use crate::mmap_store::MmapColumnStore;

const BULK_CHUNK: usize = 16_384;
pub const MANIFEST_FILE: &str = "lnn_manifest.json";
const LEGACY_MANIFEST_FILE: &str = "pages.bin";
const MANIFEST_FORMAT: &str = "lnn";
const MANIFEST_VERSION: u32 = 5;
const LEGACY_NO_COORDS_VERSION: u32 = 4;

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
    #[serde(default)]
    built_inv_scale: Option<Vec<f64>>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    #[serde(default = "legacy_format")]
    format: String,
    #[serde(default)]
    version: u32,
    num_dim: usize,
    num_metrics: usize,
    #[serde(default)]
    page_bytes: usize,
    indexed_rows: usize,
    next_gen: u64,
    levels: Vec<Vec<RunMeta>>,
}

fn legacy_format() -> String {
    MANIFEST_FORMAT.to_string()
}

impl Manifest {
    fn read(index_dir: &std::path::Path) -> Result<Option<Self>, BpannError> {
        for name in [MANIFEST_FILE, LEGACY_MANIFEST_FILE] {
            let path = index_dir.join(name);
            if !path.exists() {
                continue;
            }
            let bytes = fs::read(&path).map_err(io_err)?;
            return Ok(serde_json::from_slice::<Self>(&bytes)
                .ok()
                .filter(|m| m.format == MANIFEST_FORMAT && m.version <= MANIFEST_VERSION));
        }
        Ok(None)
    }
}

pub struct LsmKdIndex {
    index_dir: PathBuf,
    layout: LeafLayout,
    l0: RowBatch,
    levels: Vec<Vec<LsmRun>>,
    compactions: Vec<CompactionJob>,
    indexed_rows: usize,
    next_gen: u64,
    search_scope: profile::SearchScope,
}

impl LsmKdIndex {
    pub fn new(index_dir: PathBuf, num_dim: usize, num_metrics: usize) -> Self {
        let layout = LeafLayout::new(num_dim, num_metrics);
        Self {
            index_dir,
            layout,
            l0: RowBatch::with_capacity(num_dim, num_metrics, profile::L0_CAP),
            levels: Vec::new(),
            compactions: Vec::new(),
            indexed_rows: 0,
            next_gen: 1,
            search_scope: profile::SearchScope::Budgeted,
        }
    }

    pub fn set_search_scope(&mut self, scope: profile::SearchScope) {
        self.search_scope = scope;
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
        let pinned: usize = self.all_runs().iter().map(|r| r.pinned_index_bytes()).sum();
        self.page_memory_bytes() + pinned
    }

    pub fn page_memory_bytes(&self) -> usize {
        let l0_bytes = self.l0.len() * (4 + 8 * self.layout.num_dim + 8 * self.layout.num_metrics);
        let runs_bytes: usize = self
            .all_runs()
            .iter()
            .map(|r| r.memory_page_bytes())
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
        let _ = fs::remove_file(self.index_dir.join(LEGACY_MANIFEST_FILE));
    }

    pub fn remove_unreferenced_files(&self) {
        orphans::remove_unreferenced_run_files(&self.index_dir, &self.all_runs());
    }

    pub fn adopt_persisted(&mut self) -> Result<bool, BpannError> {
        let Some(m) = Manifest::read(&self.index_dir)? else {
            return Ok(false);
        };
        if m.num_dim != self.layout.num_dim || m.num_metrics != self.layout.num_metrics {
            return Ok(false);
        }
        if m.page_bytes > 0 && m.page_bytes != self.layout.page_bytes {
            return Ok(false);
        }
        if m.version <= LEGACY_NO_COORDS_VERSION {
            return Ok(false);
        }
        let mut levels = Vec::with_capacity(m.levels.len());
        for lvl in m.levels {
            let mut runs = Vec::with_capacity(lvl.len());
            for rm in lvl {
                let pn = self.index_dir.join(&rm.nodes_name);
                let pl = self.index_dir.join(&rm.leaves_name);
                let shape = RunShape {
                    num_rows: rm.num_rows,
                    num_nodes: rm.num_nodes,
                    num_leaves: rm.num_leaves,
                    block_bytes: rm.block_bytes,
                    root: rm.root,
                    bbox_min: rm.bbox_min,
                    bbox_max: rm.bbox_max,
                };
                if !LsmRun::files_complete(&pn, &pl, &self.layout, &shape) {
                    return Ok(false);
                }
                let has_cells = rm.has_cells && run::cells_path(&pn).exists();
                let mut run = LsmRun::open_shape(pn, pl, self.layout, shape)?;
                run.has_cells = has_cells;
                run.built_inv_scale = rm.built_inv_scale;
                runs.push(run);
            }
            levels.push(runs);
        }
        self.l0.clear();
        self.compactions.clear();
        self.levels = levels;
        self.indexed_rows = m.indexed_rows;
        self.next_gen = m.next_gen;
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
        let level = profile::level_for_rows(self.l0.len());
        let gen_id = self.next_gen;
        self.next_gen += 1;
        let medium =
            profile::run_medium(self.l0.len(), self.layout.num_dim, self.layout.num_metrics);
        let run = build_run(
            &self.index_dir,
            gen_id,
            self.layout,
            &self.l0,
            &[],
            inv_scale,
            medium,
        )?;
        self.l0.clear();
        self.push_run(level, run);
        Ok(())
    }

    fn merge_runs(&self, lvl: usize) -> usize {
        let runs = &self.levels[lvl];
        let merged: usize = runs.iter().map(|r| r.num_rows).sum();
        let on_disk = runs.iter().any(|r| !r.is_in_memory())
            || profile::run_medium(merged, self.layout.num_dim, self.layout.num_metrics)
                == page_sink::RunMedium::Disk;
        profile::merge_runs(on_disk)
    }

    fn start_ready_compactions(
        &mut self,
        inv_scale: &[f64],
        init_credit: usize,
    ) -> Result<(), BpannError> {
        for lvl in 0..self.levels.len() {
            if self.levels[lvl].len() < self.merge_runs(lvl) {
                continue;
            }
            if self
                .compactions
                .iter()
                .any(|j| j.level == lvl && !j.is_rebuild())
            {
                continue;
            }
            let in_runs = std::mem::take(&mut self.levels[lvl]);
            let out_rows: usize = in_runs.iter().map(|r| r.num_rows).sum();
            let gen_id = self.next_gen;
            self.next_gen += 1;
            let mut job = CompactionJob::start(
                lvl,
                in_runs,
                self.index_dir.clone(),
                gen_id,
                self.layout,
                inv_scale.to_vec(),
            )?;
            job.out_level = profile::level_for_rows(out_rows).max(lvl);
            job.credit = init_credit;
            self.compactions.push(job);
        }
        Ok(())
    }

    pub(crate) fn step_compactions(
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
                .filter(|(_, j)| j.credit >= j.step_credit())
                .max_by_key(|(_, j)| j.credit)
                .map(|(i, _)| i);
            let Some(idx) = best else {
                break;
            };
            let (outcome, work) = self.compactions[idx].step()?;
            self.compactions[idx].credit = self.compactions[idx].credit.saturating_sub(work);
            if let StepOutcome::Done(new_run) = outcome {
                let done = self.compactions.remove(idx);
                let level = done.out_level;
                drop(done);
                if !new_run.is_in_memory() {
                    crate::heap::release_free_heap();
                }
                self.push_run(level, *new_run);
            }
        }
        Ok(())
    }

    pub fn sync_from_stores(
        &mut self,
        train_x: &MmapColumnStore,
        train_y: &MmapColumnStore,
        metric: &ScaledMetric,
        end: usize,
    ) -> Result<(), BpannError> {
        if self.indexed_rows >= end {
            return Ok(());
        }
        let inv_scale = metric.inv_scale();
        let l0_cap = profile::L0_CAP;
        let work_rate = profile::COMPACT_WORK_RATE;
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
                self.flush_l0_only(inv_scale)?;
            }
            self.start_ready_compactions(inv_scale, 0)?;
            self.start_stale_rebuild(inv_scale)?;
            for job in &mut self.compactions {
                job.credit += take * work_rate;
            }
            let (budget, init_credit) = if bulk {
                ((take * work_rate / 512).max(16), take * work_rate)
            } else {
                ((take / 32).max(1), 0)
            };
            self.step_compactions(budget, inv_scale, init_credit)?;
        }
        Ok(())
    }

    pub fn persist(&mut self) -> Result<(), BpannError> {
        for job in &mut self.compactions {
            for run in &mut job.in_runs {
                run.persist_to_disk()?;
            }
        }
        for run in self.levels.iter_mut().flatten() {
            run.persist_to_disk()?;
        }
        let mut manifest_levels: Vec<Vec<&LsmRun>> =
            self.levels.iter().map(|lvl| lvl.iter().collect()).collect();
        for job in &self.compactions {
            if job.level >= manifest_levels.len() {
                manifest_levels.resize_with(job.level + 1, Vec::new);
            }
            manifest_levels[job.level].extend(job.in_runs.iter());
        }
        let persisted_rows: usize = manifest_levels.iter().flatten().map(|r| r.num_rows).sum();
        fs::create_dir_all(&self.index_dir).map_err(io_err)?;
        let levels: Vec<Vec<RunMeta>> = manifest_levels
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
                        built_inv_scale: r.built_inv_scale.clone(),
                    })
                    .collect()
            })
            .collect();
        let manifest = Manifest {
            format: MANIFEST_FORMAT.to_string(),
            version: MANIFEST_VERSION,
            num_dim: self.layout.num_dim,
            num_metrics: self.layout.num_metrics,
            page_bytes: self.layout.page_bytes,
            indexed_rows: persisted_rows,
            next_gen: self.next_gen,
            levels,
        };
        crate::store_file::bpann_write_json(&self.index_dir.join(MANIFEST_FILE), &manifest)?;
        for stale in [LEGACY_MANIFEST_FILE, "header.json"] {
            let _ = fs::remove_file(self.index_dir.join(stale));
        }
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
        metric: &ScaledMetric,
    ) -> Result<LsmSearchResult, BpannError> {
        let runs = self.all_runs();
        let ctx = query::LsmSearchCtx {
            l0: &self.l0,
            runs: &runs,
            layout: &self.layout,
            train_x,
            train_y,
            indexed_rows: self.indexed_rows,
            metric,
            leaves_per_query: self.search_scope.leaves_per_query(),
            threads: query_threads::ThreadLimit::IdleCpus,
        };
        search_batch(&ctx, queries, search_k, exclude_nearest)
    }

    pub fn search_trimmed(
        &self,
        train_x: &MmapColumnStore,
        train_y: &MmapColumnStore,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
        metric: &ScaledMetric,
    ) -> Result<query::SearchWithYResult, BpannError> {
        let res = self.search(train_x, train_y, queries, search_k, exclude_nearest, metric)?;
        let orig_k = res.indices.ncols();
        let (d, i) = query::trim_trailing_invalid_neighbor_cols(res.dist2s, res.indices);
        let y = res
            .y_neighbors
            .map(|ya| query::trim_y_neighbors(ya, i.nrows(), orig_k, i.ncols()));
        Ok((d, i, y))
    }
}
