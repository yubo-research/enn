use std::fs;
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::bucket_io;
use crate::lsm::build_stack::{advance_build_stack, BuildFrame};
use crate::lsm::cell_dir::DirWriter;
use crate::lsm::cell_merge::{CellMerge, CellOutcome};
use crate::lsm::cell_plan;
use crate::lsm::coords::coords_path;
use crate::lsm::row_stream::RowStream;
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::output::OutputWriter;
use crate::lsm::profile::{self, STEP_ROWS};
use crate::lsm::run::{self, LsmRun};
use crate::lsm::sample_tree::SampleTree;
use crate::lsm::scan;
use crate::lsm::temp_rows;


pub(crate) enum StepOutcome {
    Progressed,
    Done(Box<LsmRun>),
}

enum JobPhase {
    Small {
        cells: Option<Box<cell_plan::SmallCells>>,
    },
    Scan {
        merge: Box<scan::ScanMerge>,
        part_depth: usize,
    },
    Partition {
        stree: Box<SampleTree>,
        buckets: temp_rows::BucketFiles,
        counts: Vec<usize>,
        part_depth: usize,
        run_idx: usize,
        leaf_idx: usize,
        reader: Option<Box<RowStream>>,
    },
    Build {
        stack: Vec<BuildFrame>,
    },
    Cells {
        merge: Box<CellMerge>,
    },
    Finished,
}

pub(crate) struct CompactionJob {
    pub(crate) level: usize,
    pub(crate) out_level: usize,
    pub(crate) in_runs: Vec<LsmRun>,
    pub(crate) credit: usize,
    dir: PathBuf,
    path_nodes: PathBuf,
    path_leaves: PathBuf,
    layout: LeafLayout,
    inv_scale: Vec<f64>,
    total_rows: usize,
    out: Option<OutputWriter>,
    cells_out: Option<DirWriter>,
    writes_cells: bool,
    phase: JobPhase,
}

impl CompactionJob {
    pub(crate) fn start(
        level: usize,
        in_runs: Vec<LsmRun>,
        dir: PathBuf,
        gen_id: u64,
        layout: LeafLayout,
        inv_scale: Vec<f64>,
    ) -> Result<Self, BpannError> {
        fs::create_dir_all(&dir).map_err(run::io_err)?;
        let total_rows: usize = in_runs.iter().map(|r| r.num_rows).sum();
        let (path_nodes, path_leaves) = run::run_paths(&dir, gen_id);
        let out = OutputWriter::with_medium(
            &path_nodes,
            &path_leaves,
            layout,
            profile::run_medium(total_rows, layout.num_dim, layout.num_metrics),
        )?;
        let (phase, cells_out) = choose_phase(&in_runs, &out, &dir, total_rows, &inv_scale)?;
        let writes_cells = cells_out.is_some() || matches!(phase, JobPhase::Cells { .. });
        Ok(Self {
            level,
            out_level: level + 1,
            in_runs,
            credit: 0,
            dir,
            path_nodes,
            path_leaves,
            layout,
            inv_scale,
            total_rows,
            out: Some(out),
            cells_out,
            writes_cells,
            phase,
        })
    }

    pub(crate) fn step_credit(&self) -> usize {
        let next_step_rows = match self.phase {
            JobPhase::Small { .. } => self.total_rows,
            _ => STEP_ROWS.min(self.total_rows),
        };
        next_step_rows.max(1)
    }

    pub(crate) fn is_rebuild(&self) -> bool {
        self.out_level == self.level
    }

    pub(crate) fn step(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        match &mut self.phase {
            JobPhase::Small { .. } => self.step_small(),
            JobPhase::Scan { .. } => self.step_scan(),
            JobPhase::Partition { .. } => self.step_partition(),
            JobPhase::Build { .. } => self.step_build(),
            JobPhase::Cells { .. } => self.step_cells(),
            JobPhase::Finished => Ok((StepOutcome::Progressed, 0)),
        }
    }

    fn finish_run(&mut self, root: u32, work: usize) -> Result<(StepOutcome, usize), BpannError> {
        let out = self.out.take().expect("output writer");
        self.cells_out.take().map(DirWriter::finish).transpose()?;
        let mut run = out.into_run(self.total_rows, root)?;
        run.has_cells = self.writes_cells;
        run.built_inv_scale = Some(self.inv_scale.clone());
        self.phase = JobPhase::Finished;
        for old in self.in_runs.drain(..) {
            old.delete_files();
        }
        Ok((StepOutcome::Done(Box::new(run)), work))
    }

    fn step_small(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        let d = self.layout.num_dim;
        let m = self.layout.num_metrics;
        let mut batch = RowBatch::with_capacity(d, m, self.total_rows);
        for run in &self.in_runs {
            run.read_all_rows(&mut batch)?;
        }
        let out = self.out.as_mut().expect("output writer");
        let cells = match &self.phase {
            JobPhase::Small { cells } => cells.as_deref(),
            _ => None,
        };
        let root = cell_plan::SmallCells::build(cells, self.cells_out.as_mut(), &batch, &self.inv_scale, out)?;
        let work = self.total_rows;
        self.finish_run(root, work)
    }

    fn step_scan(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        let JobPhase::Scan { merge, .. } = &mut self.phase else {
            return Ok((StepOutcome::Progressed, 0));
        };
        let out = self.out.as_mut().expect("output writer");
        match merge.step(&self.in_runs, &self.inv_scale, out, STEP_ROWS, self.cells_out.as_mut())? {
            scan::ScanOutcome::Progressed(work) => Ok((StepOutcome::Progressed, work)),
            scan::ScanOutcome::Built(root) => self.finish_run(root, 512),
            scan::ScanOutcome::TooSkewed => {
                self.scan_to_partition()?;
                Ok((StepOutcome::Progressed, 512))
            }
        }
    }

    fn step_cells(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        let JobPhase::Cells { merge } = &mut self.phase else {
            return Ok((StepOutcome::Progressed, 0));
        };
        let out = self.out.as_mut().expect("output writer");
        match merge.step(&self.in_runs, &self.inv_scale, out)? {
            CellOutcome::Progressed(work) => Ok((StepOutcome::Progressed, work)),
            CellOutcome::Built(root) if merge.rows_out() == self.total_rows => self.finish_run(root, 512),
            CellOutcome::Built(_) => Err(BpannError::InvalidParameter("cell merge lost rows".into())),
        }
    }

    fn scan_to_partition(&mut self) -> Result<(), BpannError> {
        if let JobPhase::Scan { merge, part_depth } = std::mem::replace(&mut self.phase, JobPhase::Finished) {
            self.phase = partition_phase(&self.dir, merge.into_tree(), part_depth, self.layout.num_dim)?;
        }
        Ok(())
    }

    fn step_partition(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        let JobPhase::Partition {
            stree,
            buckets,
            counts,
            run_idx,
            leaf_idx,
            reader,
            ..
        } = &mut self.phase
        else {
            return Ok((StepOutcome::Progressed, 0));
        };
        let mut tmp =
            RowBatch::with_capacity(self.layout.num_dim, self.layout.num_metrics, self.layout.capacity);
        let mut dest = Vec::with_capacity(self.layout.capacity);
        let mut groups = temp_rows::Groups::default();
        let mut done_rows = 0usize;
        while *run_idx < self.in_runs.len() && done_rows < STEP_ROWS {
            let run = &self.in_runs[*run_idx];
            if *leaf_idx >= run.num_leaves {
                *reader = None;
                run.release_leaves_cache();
                *run_idx += 1;
                *leaf_idx = 0;
                continue;
            }
            if reader.is_none() {
                *reader = Some(Box::new(RowStream::open(run)?));
            }
            tmp.clear();
            reader.as_mut().unwrap().next_rows(run, &mut tmp)?;
            dest.clear();
            dest.extend((0..tmp.len()).map(|i| stree.route(tmp.x_row(i), tmp.ids[i])));
            groups.write_batch(buckets, counts, &tmp, 0, &dest)?;
            done_rows += tmp.len();
            *leaf_idx += 1;
            if (*leaf_idx).is_multiple_of(2048) {
                bucket_io::flush_bucket_writeback(buckets)?;
                if let Some(r) = reader.as_ref() {
                    r.release_consumed(run, *leaf_idx);
                }
            }
        }
        if *run_idx >= self.in_runs.len() {
            let prev = std::mem::replace(&mut self.phase, JobPhase::Finished);
            if let JobPhase::Partition {
                stree,
                buckets,
                counts,
                part_depth,
                ..
            } = prev
            {
                let paths = bucket_io::flush_buckets(buckets)?;
                crate::heap::release_free_heap();
                let frame = BuildFrame::new(*stree, paths, counts, part_depth);
                self.phase = JobPhase::Build { stack: vec![frame] };
            }
        }
        Ok((StepOutcome::Progressed, done_rows.max(512)))
    }

    fn step_build(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        let d = self.layout.num_dim;
        let m = self.layout.num_metrics;
        let (finished_root, work) = {
            let JobPhase::Build { stack } = &mut self.phase else {
                return Ok((StepOutcome::Progressed, 0));
            };
            let out = self.out.as_mut().expect("output writer");
            let cells = self.cells_out.as_mut();
            advance_build_stack(stack, &self.dir, d, m, &self.inv_scale, out, cells)?
        };
        if let Some(root) = finished_root {
            return self.finish_run(root, work);
        }
        Ok((StepOutcome::Progressed, work))
    }

    #[cfg(test)]
    pub(crate) fn phase_name(&self) -> &'static str {
        match self.phase {
            JobPhase::Small { .. } => "small",
            JobPhase::Scan { .. } => "scan",
            JobPhase::Partition { .. } => "partition",
            JobPhase::Build { .. } => "build",
            JobPhase::Cells { .. } => "cells",
            JobPhase::Finished => "finished",
        }
    }

    pub(crate) fn abort_into_runs(mut self) -> Vec<LsmRun> {
        self.cleanup_temp_files();
        std::mem::take(&mut self.in_runs)
    }

    fn cleanup_temp_files(&mut self) {
        if matches!(self.phase, JobPhase::Finished) {
            return;
        }
        let prev = std::mem::replace(&mut self.phase, JobPhase::Finished);
        match prev {
            JobPhase::Partition { buckets, .. } => {
                for (p, _) in buckets {
                    let _ = fs::remove_file(p);
                }
            }
            JobPhase::Build { stack } => stack.into_iter().for_each(BuildFrame::remove_temp_files),
            JobPhase::Small { .. } | JobPhase::Scan { .. } | JobPhase::Cells { .. } | JobPhase::Finished => {}
        }
        self.out.take();
        self.cells_out.take();
        run::remove_node_files(&self.path_nodes);
        let _ = fs::remove_file(&self.path_leaves);
        let _ = fs::remove_file(coords_path(&self.path_leaves));
    }
}

impl Drop for CompactionJob {
    fn drop(&mut self) {
        self.cleanup_temp_files();
    }
}

fn choose_phase(
    in_runs: &[LsmRun],
    out: &OutputWriter,
    dir: &Path,
    total_rows: usize,
    inv_scale: &[f64],
) -> Result<(JobPhase, Option<DirWriter>), BpannError> {
    let (d, m) = (out.layout.num_dim, out.layout.num_metrics);
    let in_mem_rows = profile::in_mem_build_rows(d, m);
    if total_rows <= in_mem_rows {
        let (cells, cells_out) = if out.is_in_memory() {
            (None, None)
        } else {
            cell_plan::SmallCells::plan(in_runs, out, inv_scale)?
        };
        return Ok((JobPhase::Small { cells }, cells_out));
    }
    if let Some(merge) = cell_plan::cell_merge(in_runs, out, inv_scale)? {
        return Ok((JobPhase::Cells { merge: Box::new(merge) }, None));
    }
    let part_depth = profile::adaptive_compact_depth(total_rows, d, m);
    let n_buckets = 1usize << part_depth;
    let empty = RowBatch::with_capacity(out.layout.num_dim, out.layout.num_metrics, 0);
    let refs: Vec<&LsmRun> = in_runs.iter().collect();
    let sample = bucket_io::sample_sources(&empty, &refs, total_rows, profile::sample_cap_for(n_buckets, d, m))?;
    let dyadic = cell_plan::dyadic_tree(in_runs, &sample, total_rows, inv_scale);
    let scan = scan::scan_beats_temp_files(in_runs, n_buckets)
        && dyadic.as_ref().is_none_or(|t| t.num_buckets() <= scan::SCAN_MAX_BUCKETS);
    let cells_out = match dyadic.as_ref().and_then(|t| t.grid.as_ref()) {
        Some(grid) => Some(DirWriter::create(&run::cells_path(out.path_nodes()), grid)?),
        None => None,
    };
    let stree = dyadic.unwrap_or_else(|| SampleTree::build(&sample, inv_scale, part_depth));
    let phase = if scan {
        let n = if stree.is_dyadic() { stree.num_buckets() } else { n_buckets };
        JobPhase::Scan { merge: Box::new(scan::ScanMerge::new(stree, n, in_mem_rows)), part_depth }
    } else {
        partition_phase(dir, stree, part_depth, d)?
    };
    Ok((phase, cells_out))
}

fn partition_phase(
    dir: &Path,
    stree: SampleTree,
    part_depth: usize,
    num_dim: usize,
) -> Result<JobPhase, BpannError> {
    let n_buckets = if stree.is_dyadic() { stree.num_buckets() } else { 1usize << part_depth };
    let buckets = bucket_io::create_bucket_files_buf(dir, n_buckets, profile::compact_io_buf_for_dim(n_buckets, num_dim))?;
    Ok(JobPhase::Partition {
        stree: Box::new(stree),
        buckets,
        counts: vec![0; n_buckets],
        part_depth,
        run_idx: 0,
        leaf_idx: 0,
        reader: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::page_sink::RunMedium;
    use crate::lsm::build::build_run;
    use tempfile::TempDir;

    fn uniform(seed: u64, rows: usize, id0: usize) -> RowBatch {
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut batch = RowBatch::with_capacity(4, 1, rows);
        for i in 0..rows {
            let x = [next(), next() * 3.0, next(), next()];
            batch.push((id0 + i) as u32, &x, &[next()]);
        }
        batch
    }

    fn merged_files(force_partition: bool) -> Vec<(String, Vec<u8>)> {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(4, 1);
        let inv = vec![1.0, 0.5, 1.0, 2.0];
        let disk = RunMedium::Disk;
        // 8 * per just exceeds SUB_BUILD_MAX, the smallest merge that is not built in memory.
        let per = 16_400;
        let runs: Vec<LsmRun> = (0..8u64)
            .map(|r| {
                let rows = uniform(r + 1, per, r as usize * per);
                build_run(dir.path(), r, layout, &rows, &[], &inv, disk).unwrap()
            })
            .collect();
        let mut job =
            CompactionJob::start(1, runs, dir.path().to_path_buf(), 99, layout, inv)
                .unwrap();
        assert!(matches!(job.phase, JobPhase::Scan { .. }));
        if force_partition {
            job.scan_to_partition().unwrap();
            assert!(matches!(job.phase, JobPhase::Partition { .. }));
        }
        let run = loop {
            if let (StepOutcome::Done(run), _) = job.step().unwrap() {
                break run;
            }
        };
        assert_eq!(run.num_rows, 8 * per);
        drop(run);
        let mut files: Vec<(String, Vec<u8>)> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), fs::read(&p).unwrap()))
            .collect();
        files.sort();
        files
    }

    #[test]
    fn scanning_cached_inputs_writes_the_same_run_as_partitioning_through_temp_files() {
        let scanned = merged_files(false);
        let partitioned = merged_files(true);
        assert!(!scanned.is_empty());
        assert!(scanned.iter().all(|(name, _)| !name.starts_with("lsm_tmp_")));
        assert_eq!(scanned.len(), partitioned.len());
        for (a, b) in scanned.iter().zip(&partitioned) {
            assert_eq!(a.0, b.0);
            if a.1 != b.1 {
                let first = a.1.iter().zip(&b.1).position(|(x, y)| x != y);
                panic!("{} differs: len {} vs {}, first diff at {:?}", a.0, a.1.len(), b.1.len(), first);
            }
        }
    }

    #[test]
    fn a_finished_merge_leaves_only_the_output_run_files_and_deleting_it_leaves_none() {
        for medium in [RunMedium::Disk, RunMedium::Memory] {
            let dir = TempDir::new().unwrap();
            let layout = LeafLayout::new(4, 1);
            let inv = vec![1.0; 4];
            let per = 2_100;
            let runs: Vec<LsmRun> = (0..8u64)
                .map(|r| build_run(dir.path(), r + 1, layout, &uniform(r + 1, per, r as usize * per), &[], &inv, medium).unwrap())
                .collect();
            let mut job = CompactionJob::start(1, runs, dir.path().to_path_buf(), 99, layout, inv).unwrap();
            let run = loop {
                if let (StepOutcome::Done(run), _) = job.step().unwrap() {
                    break run;
                }
            };
            let prefix = format!("lsm_{}_99.", std::process::id());
            let names: Vec<String> =
                fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
            assert!(!names.is_empty() && names.iter().all(|n| n.starts_with(&prefix)), "{names:?}");
            run.delete_files();
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn an_in_memory_small_merge_writes_no_files_to_disk() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(4, 1);
        let inv = vec![1.0; 4];
        let per = 500;
        let runs: Vec<LsmRun> = (0..8u64)
            .map(|r| {
                build_run(
                    dir.path(),
                    r + 1,
                    layout,
                    &uniform(r + 1, per, r as usize * per),
                    &[],
                    &inv,
                    RunMedium::Memory,
                )
                .unwrap()
            })
            .collect();
        let mut job = CompactionJob::start(1, runs, dir.path().to_path_buf(), 99, layout, inv).unwrap();
        let run = loop {
            if let (StepOutcome::Done(run), _) = job.step().unwrap() {
                break run;
            }
        };
        assert!(run.is_in_memory() && !run.has_cells);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_merge_built_in_memory_writes_cells_that_the_next_level_can_stream() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(4, 1);
        let inv = vec![1.0, 0.5, 1.0, 2.0];
        let per = 2_100;
        let merged: Vec<LsmRun> = (0..8u64)
            .map(|g| {
                let runs: Vec<LsmRun> = (0..8u64)
                    .map(|r| {
                        let id0 = ((g * 8 + r) as usize) * per;
                        let rows = uniform(g * 8 + r + 1, per, id0);
                        build_run(dir.path(), 1000 + g * 8 + r, layout, &rows, &[], &inv, RunMedium::Disk).unwrap()
                    })
                    .collect();
                let mut job = CompactionJob::start(1, runs, dir.path().to_path_buf(), 2000 + g, layout, inv.clone()).unwrap();
                assert_eq!(job.phase_name(), "small");
                loop {
                    if let (StepOutcome::Done(run), _) = job.step().unwrap() {
                        break *run;
                    }
                }
            })
            .collect();
        assert!(merged.iter().all(|r| r.has_cells && r.num_rows == 8 * per));
        let job = CompactionJob::start(2, merged, dir.path().to_path_buf(), 3000, layout, inv).unwrap();
        assert_eq!(job.phase_name(), "cells");
    }
}
