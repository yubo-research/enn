use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read};
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::bucket_io::{self, OutputWriter};
use crate::lsm::build::{build_in_mem_rec, SampleTree};
use crate::lsm::leaf::{unpack_leaf, LeafLayout, RowBatch};
use crate::lsm::profile::LsmProfile;
use crate::lsm::run::{fadvise_dontneed, io_err, run_paths, LsmRun};

pub(crate) const STEP_ROWS: usize = 2_048;

pub(crate) enum StepOutcome {
    Progressed,
    Done(Box<LsmRun>),
}

struct SubSplit {
    src_path: PathBuf,
    reader: BufReader<File>,
    remaining: usize,
    stree: SampleTree,
    buckets: Vec<(PathBuf, BufWriter<File>)>,
    counts: Vec<usize>,
    depth: usize,
    split_depth: usize,
}

struct BuildFrame {
    stree: SampleTree,
    paths: Vec<PathBuf>,
    counts: Vec<usize>,
    roots: Vec<u32>,
    next_b: usize,
    depth: usize,
    split: Option<SubSplit>,
}

enum JobPhase {
    Small,
    Partition {
        stree: SampleTree,
        buckets: Vec<(PathBuf, BufWriter<File>)>,
        counts: Vec<usize>,
        part_depth: usize,
        run_idx: usize,
        leaf_idx: usize,
        reader: Option<BufReader<File>>,
    },
    Build {
        stack: Vec<BuildFrame>,
    },
    Finished,
}

pub(crate) struct CompactionJob {
    pub(crate) level: usize,
    pub(crate) in_runs: Vec<LsmRun>,
    pub(crate) credit: usize,
    dir: PathBuf,
    path_nodes: PathBuf,
    path_leaves: PathBuf,
    layout: LeafLayout,
    profile: LsmProfile,
    inv_scale: Vec<f64>,
    total_rows: usize,
    out: Option<OutputWriter>,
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
        profile: LsmProfile,
    ) -> Result<Self, BpannError> {
        fs::create_dir_all(&dir).map_err(io_err)?;
        let total_rows: usize = in_runs.iter().map(|r| r.num_rows).sum();
        let (path_nodes, path_leaves) = run_paths(&dir, gen_id);
        let out = OutputWriter::new(&path_nodes, &path_leaves, layout)?;
        let phase = if total_rows <= profile.sub_build_max() {
            JobPhase::Small
        } else {
            let part_depth = profile.adaptive_compact_depth(total_rows);
            let n_buckets = 1usize << part_depth;
            let empty = RowBatch::with_capacity(layout.num_dim, layout.num_metrics, 0);
            let refs: Vec<&LsmRun> = in_runs.iter().collect();
            let sample = bucket_io::sample_sources(
                &empty,
                &refs,
                total_rows,
                profile.sample_cap_for(n_buckets),
            )?;
            let stree = SampleTree::build(&sample, &inv_scale, part_depth);
            let buckets = bucket_io::create_bucket_files_buf(
                &dir,
                n_buckets,
                profile.compact_io_buf_for(n_buckets),
            )?;
            JobPhase::Partition {
                stree,
                buckets,
                counts: vec![0; n_buckets],
                part_depth,
                run_idx: 0,
                leaf_idx: 0,
                reader: None,
            }
        };
        Ok(Self {
            level,
            in_runs,
            credit: 0,
            dir,
            path_nodes,
            path_leaves,
            layout,
            profile,
            inv_scale,
            total_rows,
            out: Some(out),
            phase,
        })
    }

    pub(crate) fn step(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        match &mut self.phase {
            JobPhase::Small => self.step_small(),
            JobPhase::Partition { .. } => self.step_partition(),
            JobPhase::Build { .. } => self.step_build(),
            JobPhase::Finished => Ok((StepOutcome::Progressed, 0)),
        }
    }

    fn finish_run(&mut self, root: u32, work: usize) -> Result<(StepOutcome, usize), BpannError> {
        let out = self.out.take().expect("output writer");
        let (num_nodes, num_leaves, bbox_min, bbox_max) = out.finish()?;
        self.phase = JobPhase::Finished;
        let run = LsmRun::open(
            self.path_nodes.clone(),
            self.path_leaves.clone(),
            self.layout,
            self.total_rows,
            num_nodes,
            num_leaves,
            root,
            bbox_min,
            bbox_max,
        )?;
        for old in self.in_runs.drain(..) {
            old.delete_files();
        }
        Ok((StepOutcome::Done(Box::new(run)), work))
    }

    fn step_small(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        let d = self.layout.num_dim;
        let m = self.layout.num_metrics;
        let mut batch = RowBatch::with_capacity(d, m, self.total_rows);
        let mut buf = vec![0u8; self.layout.page_bytes];
        for run in &self.in_runs {
            for leaf_id in 0..run.num_leaves {
                run.read_leaf(leaf_id as u32, &mut buf)?;
                unpack_leaf(&run.layout, &buf, &mut batch);
            }
            run.release_leaves_cache();
        }
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        let out = self.out.as_mut().expect("output writer");
        let root = build_in_mem_rec(&batch, &mut idx, &self.inv_scale, out)?;
        let work = self.total_rows;
        self.finish_run(root, work)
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
        let mut buf = vec![0u8; self.layout.page_bytes];
        let mut tmp =
            RowBatch::with_capacity(self.layout.num_dim, self.layout.num_metrics, self.layout.capacity);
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
                let f = File::open(&run.path_leaves).map_err(io_err)?;
                *reader = Some(BufReader::with_capacity(256 * 1024, f));
            }
            reader.as_mut().unwrap().read_exact(&mut buf).map_err(io_err)?;
            tmp.clear();
            unpack_leaf(&run.layout, &buf, &mut tmp);
            for i in 0..tmp.len() {
                let x = tmp.x_row(i);
                let b = stree.route(x);
                bucket_io::write_raw_row(&mut buckets[b].1, tmp.ids[i], x, tmp.y_row(i))?;
                counts[b] += 1;
            }
            done_rows += tmp.len();
            *leaf_idx += 1;
            if (*leaf_idx).is_multiple_of(2048) {
                bucket_io::flush_bucket_writeback(buckets)?;
                if let Some(r) = reader.as_ref() {
                    let done_bytes = (*leaf_idx as u64) * (run.layout.page_bytes as u64);
                    fadvise_dontneed(r.get_ref(), 0, done_bytes);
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
                let n_buckets = counts.len();
                let paths = bucket_io::flush_buckets(buckets)?;
                let frame = BuildFrame {
                    stree,
                    paths,
                    counts,
                    roots: vec![0; n_buckets],
                    next_b: 0,
                    depth: part_depth,
                    split: None,
                };
                self.phase = JobPhase::Build { stack: vec![frame] };
            }
        }
        Ok((StepOutcome::Progressed, done_rows.max(512)))
    }

    fn step_build(&mut self) -> Result<(StepOutcome, usize), BpannError> {
        let d = self.layout.num_dim;
        let m = self.layout.num_metrics;
        let profile = self.profile;
        let (finished_root, work) = {
            let JobPhase::Build { stack } = &mut self.phase else {
                return Ok((StepOutcome::Progressed, 0));
            };
            let out = self.out.as_mut().expect("output writer");
            advance_build_stack(stack, &self.dir, d, m, &self.inv_scale, profile, out)?
        };
        if let Some(root) = finished_root {
            return self.finish_run(root, work);
        }
        Ok((StepOutcome::Progressed, work))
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
            JobPhase::Build { stack } => {
                for frame in stack {
                    for p in frame.paths {
                        let _ = fs::remove_file(p);
                    }
                    if let Some(sub) = frame.split {
                        let _ = fs::remove_file(sub.src_path);
                        for (p, _) in sub.buckets {
                            let _ = fs::remove_file(p);
                        }
                    }
                }
            }
            JobPhase::Small | JobPhase::Finished => {}
        }
        self.out.take();
        let _ = fs::remove_file(&self.path_nodes);
        let _ = fs::remove_file(&self.path_leaves);
    }
}

impl Drop for CompactionJob {
    fn drop(&mut self) {
        self.cleanup_temp_files();
    }
}

fn step_sub_split(sub: &mut SubSplit, d: usize, m: usize) -> Result<(bool, usize), BpannError> {
    let take = sub.remaining.min(STEP_ROWS);
    let mut x = vec![0.0f64; d];
    let mut y = vec![0.0f64; m];
    for _ in 0..take {
        let id = bucket_io::read_raw_row(&mut sub.reader, &mut x, &mut y)?;
        let b = sub.stree.route(&x);
        bucket_io::write_raw_row(&mut sub.buckets[b].1, id, &x, &y)?;
        sub.counts[b] += 1;
    }
    sub.remaining -= take;
    if sub.remaining > 0 && sub.remaining % 32_768 < STEP_ROWS {
        bucket_io::flush_bucket_writeback(&mut sub.buckets)?;
    }
    Ok((sub.remaining == 0, take.max(512)))
}

fn finish_sub_split(
    sub: SubSplit,
    d: usize,
    m: usize,
    inv_scale: &[f64],
    out: &mut OutputWriter,
) -> Result<Result<BuildFrame, u32>, BpannError> {
    let n_buckets = sub.counts.len();
    let paths = bucket_io::flush_buckets(sub.buckets)?;
    let total: usize = sub.counts.iter().sum();
    let max_c = sub.counts.iter().copied().max().unwrap_or(0);
    if max_c > (total * 9) / 10 || sub.depth >= 24 {
        for p in &paths {
            let _ = fs::remove_file(p);
        }
        let batch = bucket_io::read_raw_batch(&sub.src_path, d, m, total)?;
        let _ = fs::remove_file(&sub.src_path);
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        let root = build_in_mem_rec(&batch, &mut idx, inv_scale, out)?;
        return Ok(Err(root));
    }
    let _ = fs::remove_file(&sub.src_path);
    Ok(Ok(BuildFrame {
        stree: sub.stree,
        paths,
        counts: sub.counts,
        roots: vec![0; n_buckets],
        next_b: 0,
        depth: sub.depth + sub.split_depth,
        split: None,
    }))
}

fn advance_build_stack(
    stack: &mut Vec<BuildFrame>,
    dir: &Path,
    d: usize,
    m: usize,
    inv_scale: &[f64],
    profile: LsmProfile,
    out: &mut OutputWriter,
) -> Result<(Option<u32>, usize), BpannError> {
    let Some(frame) = stack.last_mut() else {
        return Ok((None, 0));
    };
    if let Some(sub) = frame.split.as_mut() {
        let (done, work) = step_sub_split(sub, d, m)?;
        if done {
            let sub = frame.split.take().unwrap();
            match finish_sub_split(sub, d, m, inv_scale, out)? {
                Ok(child) => stack.push(child),
                Err(root) => {
                    let b = frame.next_b;
                    frame.roots[b] = root;
                    frame.next_b += 1;
                }
            }
        }
        return Ok((None, work));
    }
    let frame_buckets = frame.counts.len();
    while frame.next_b < frame_buckets && frame.counts[frame.next_b] == 0 {
        let b = frame.next_b;
        let _ = fs::remove_file(&frame.paths[b]);
        let empty = RowBatch::with_capacity(d, m, 0);
        frame.roots[b] = out.emit_leaf(&empty, &[])?;
        frame.next_b += 1;
    }
    if frame.next_b >= frame_buckets {
        let done = stack.pop().unwrap();
        let root = done.stree.stitch(done.stree.root, &done.roots, out)?;
        if let Some(parent) = stack.last_mut() {
            let pb = parent.next_b;
            parent.roots[pb] = root;
            parent.next_b += 1;
            return Ok((None, 512));
        }
        return Ok((Some(root), 512));
    }
    let b = frame.next_b;
    let count = frame.counts[b];
    if count <= profile.sub_build_max() {
        let batch = bucket_io::read_raw_batch(&frame.paths[b], d, m, count)?;
        let _ = fs::remove_file(&frame.paths[b]);
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        frame.roots[b] = build_in_mem_rec(&batch, &mut idx, inv_scale, out)?;
        frame.next_b += 1;
        return Ok((None, count.max(512)));
    }
    let path = frame.paths[b].clone();
    let split_depth = profile.adaptive_compact_depth(count);
    let n_buckets = 1usize << split_depth;
    let sample =
        bucket_io::sample_raw_file(&path, d, m, count, profile.sample_cap_for(n_buckets))?;
    let stree = SampleTree::build(&sample, inv_scale, split_depth);
    let io_buf = profile.compact_io_buf_for(n_buckets);
    let buckets = bucket_io::create_bucket_files_buf(dir, n_buckets, io_buf)?;
    let f = File::open(&path).map_err(io_err)?;
    frame.split = Some(SubSplit {
        src_path: path,
        reader: BufReader::with_capacity(io_buf * 4, f),
        remaining: count,
        stree,
        buckets,
        counts: vec![0; n_buckets],
        depth: frame.depth,
        split_depth,
    });
    Ok((None, 1024))
}
