use std::fs;
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::bucket_io;
use crate::lsm::build::{build_in_mem_rec, build_unsplittable, split_failed};
use crate::lsm::sample_tree::SampleTree;
use crate::lsm::cell_dir::{DirEntry, DirWriter};
use crate::lsm::cell_emit::{emit, Emit};
use crate::lsm::output::OutputWriter;
use crate::lsm::profile::{self, STEP_ROWS};
use crate::lsm::run;
use crate::lsm::temp_rows::{self, SegmentReader};

pub(crate) struct SubSplit {
    src_path: PathBuf,
    reader: SegmentReader,
    remaining: usize,
    stree: SampleTree,
    buckets: temp_rows::BucketFiles,
    counts: Vec<usize>,
    depth: usize,
    split_depth: usize,
}

pub(crate) struct BuildFrame {
    stree: SampleTree,
    pub(crate) paths: Vec<PathBuf>,
    counts: Vec<usize>,
    roots: Vec<Option<u32>>,
    next_b: usize,
    depth: usize,
    pub(crate) split: Option<SubSplit>,
    leaf_mark: u64,
}

impl BuildFrame {
    pub(crate) fn new(stree: SampleTree, paths: Vec<PathBuf>, counts: Vec<usize>, depth: usize) -> Self {
        let n = counts.len();
        Self { stree, paths, counts, roots: vec![None; n], next_b: 0, depth, split: None, leaf_mark: 0 }
    }

    fn complete(&mut self, root: Option<u32>, top: bool, out: &OutputWriter, cells: &mut Option<&mut DirWriter>) -> Result<(), BpannError> {
        let b = self.next_b;
        self.roots[b] = root;
        self.next_b += 1;
        if let (true, Some(_), Some(w), Some(cell)) = (top, root, cells.as_deref_mut(), self.stree.cells.get(b)) {
            let now = out.num_leaves();
            let rows = self.counts[b] as u64;
            w.push(&DirEntry { cell: cell.clone(), leaf_start: self.leaf_mark, leaves: now - self.leaf_mark, rows })?;
            self.leaf_mark = now;
        }
        Ok(())
    }

    fn complete_emitted(&mut self, root: u32, out: &OutputWriter) {
        self.roots[self.next_b] = Some(root);
        self.next_b += 1;
        self.leaf_mark = out.num_leaves();
    }

    pub(crate) fn remove_temp_files(self) {
        for p in self.paths {
            let _ = fs::remove_file(p);
        }
        if let Some(sub) = self.split {
            let _ = fs::remove_file(sub.src_path);
            for (p, _) in sub.buckets {
                let _ = fs::remove_file(p);
            }
        }
    }
}

fn step_sub_split(sub: &mut SubSplit) -> Result<(bool, usize), BpannError> {
    let mut take = 0;
    let stree = &sub.stree;
    while sub.remaining > take && take < STEP_ROWS {
        take += sub.reader.repartition_segment(|x, id| stree.route(x, id), &mut sub.buckets, &mut sub.counts)?;
    }
    sub.remaining -= take.min(sub.remaining);
    if sub.remaining > 0 && sub.remaining % 32_768 < STEP_ROWS {
        bucket_io::flush_bucket_writeback(&mut sub.buckets)?;
    }
    Ok((sub.remaining == 0, take.max(512)))
}

fn finish_sub_split(
    sub: SubSplit,
    inv_scale: &[f64],
    out: &mut OutputWriter,
) -> Result<Result<BuildFrame, u32>, BpannError> {
    let n_buckets = sub.counts.len();
    let paths = bucket_io::flush_buckets(sub.buckets)?;
    let total: usize = sub.counts.iter().sum();
    let max_c = sub.counts.iter().copied().max().unwrap_or(0);
    if split_failed(max_c, total) || sub.depth >= 24 {
        for p in &paths {
            let _ = fs::remove_file(p);
        }
        return Ok(Err(build_unsplittable(&sub.src_path, total, inv_scale, out)?));
    }
    let _ = fs::remove_file(&sub.src_path);
    debug_assert_eq!(paths.len(), n_buckets);
    Ok(Ok(BuildFrame::new(sub.stree, paths, sub.counts, sub.depth + sub.split_depth)))
}

fn build_bucket_in_memory(
    frame: &mut BuildFrame,
    (d, m): (usize, usize),
    top: bool,
    inv_scale: &[f64],
    out: &mut OutputWriter,
    mut cells: Option<&mut DirWriter>,
) -> Result<(), BpannError> {
    let b = frame.next_b;
    let batch = temp_rows::read_batch(&frame.paths[b], d, m, frame.counts[b], bucket_io::IO_BUF_BYTES)?;
    let _ = fs::remove_file(&frame.paths[b]);
    let mut idx: Vec<usize> = (0..batch.len()).collect();
    let cell_target = frame.stree.grid.as_deref().zip(frame.stree.cells.get(b)).filter(|_| top && !batch.is_empty());
    if let (Some((grid, cell)), Some(dir)) = (cell_target, cells.as_deref_mut()) {
        let emitted = emit(grid, cell, &batch, &mut idx, &mut Emit { inv_scale, out, dir })?;
        frame.complete_emitted(emitted.expect("a non-empty cell emits a subtree"), out);
        return Ok(());
    }
    let root = build_in_mem_rec(&batch, &mut idx, inv_scale, out)?;
    frame.complete(Some(root), top, out, &mut cells)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_build_stack(
    stack: &mut Vec<BuildFrame>,
    dir: &Path,
    d: usize,
    m: usize,
    inv_scale: &[f64],
    out: &mut OutputWriter,
    mut cells: Option<&mut DirWriter>,
) -> Result<(Option<u32>, usize), BpannError> {
    let top = stack.len() == 1;
    let Some(frame) = stack.last_mut() else {
        return Ok((None, 0));
    };
    if let Some(sub) = frame.split.as_mut() {
        let (done, work) = step_sub_split(sub)?;
        if done {
            let sub = frame.split.take().unwrap();
            match finish_sub_split(sub, inv_scale, out)? {
                Ok(child) => stack.push(child),
                Err(root) => frame.complete(Some(root), top, out, &mut cells)?,
            }
        }
        return Ok((None, work));
    }
    let frame_buckets = frame.counts.len();
    while frame.next_b < frame_buckets && frame.counts[frame.next_b] == 0 {
        let b = frame.next_b;
        let _ = fs::remove_file(&frame.paths[b]);
        frame.complete(None, top, out, &mut cells)?;
    }
    if frame.next_b >= frame_buckets {
        let done = stack.pop().unwrap();
        let parent_top = stack.len() == 1;
        if let Some(parent) = stack.last_mut() {
            let root = done.stree.stitch(done.stree.root, &done.roots, out)?;
            parent.complete(root, parent_top, out, &mut cells)?;
            return Ok((None, 512));
        }
        return Ok((Some(done.stree.stitch_root(&done.roots, out)?), 512));
    }
    let b = frame.next_b;
    let count = frame.counts[b];
    let in_mem_rows = profile::in_mem_build_rows(d, m);
    if count <= in_mem_rows {
        let next = (b + 1..frame_buckets).find(|&j| frame.counts[j] > 0);
        if let Some(j) = next.filter(|&j| frame.counts[j] <= in_mem_rows) {
            run::prefetch_file(&frame.paths[j]);
        }
        build_bucket_in_memory(frame, (d, m), top, inv_scale, out, cells)?;
        return Ok((None, count.max(512)));
    }
    let path = frame.paths[b].clone();
    let split_depth = profile::adaptive_compact_depth(count, d, m);
    let n_buckets = 1usize << split_depth;
    let sample =
        temp_rows::sample_rows(&path, d, m, count, profile::sample_cap_for(n_buckets, d, m))?;
    let stree = SampleTree::build(&sample, inv_scale, split_depth);
    let io_buf = profile::compact_io_buf_for(n_buckets);
    let buckets = bucket_io::create_bucket_files_buf(dir, n_buckets, io_buf)?;
    let reader = SegmentReader::open(&path, d, m, io_buf * 4)?;
    frame.split = Some(SubSplit {
        src_path: path,
        reader,
        remaining: count,
        stree,
        buckets,
        counts: vec![0; n_buckets],
        depth: frame.depth,
        split_depth,
    });
    Ok((None, 1024))
}
