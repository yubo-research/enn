use std::fs;
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::bucket_io;
use crate::lsm::build::{build_in_mem_rec, build_unsplittable, split_failed};
use crate::lsm::sample_tree::SampleTree;
use crate::lsm::cell_dir::{DirEntry, DirWriter};
use crate::lsm::leaf::RowBatch;
use crate::lsm::output::OutputWriter;
use crate::lsm::profile::LsmProfile;
use crate::lsm::profile::STEP_ROWS;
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
    roots: Vec<u32>,
    next_b: usize,
    depth: usize,
    pub(crate) split: Option<SubSplit>,
    leaf_mark: u64,
}

impl BuildFrame {
    pub(crate) fn new(stree: SampleTree, paths: Vec<PathBuf>, counts: Vec<usize>, depth: usize) -> Self {
        let n = counts.len();
        Self { stree, paths, counts, roots: vec![0; n], next_b: 0, depth, split: None, leaf_mark: 0 }
    }

    fn complete(&mut self, root: u32, top: bool, out: &OutputWriter, cells: &mut Option<&mut DirWriter>) -> Result<(), BpannError> {
        let b = self.next_b;
        self.roots[b] = root;
        self.next_b += 1;
        if let (true, Some(w), Some(cell)) = (top, cells.as_deref_mut(), self.stree.cells.get(b)) {
            let now = out.num_leaves();
            let rows = self.counts[b] as u64;
            w.push(&DirEntry { cell: cell.clone(), leaf_start: self.leaf_mark, leaves: now - self.leaf_mark, rows })?;
            self.leaf_mark = now;
        }
        Ok(())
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_build_stack(
    stack: &mut Vec<BuildFrame>,
    dir: &Path,
    d: usize,
    m: usize,
    inv_scale: &[f64],
    profile: LsmProfile,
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
                Err(root) => frame.complete(root, top, out, &mut cells)?,
            }
        }
        return Ok((None, work));
    }
    let frame_buckets = frame.counts.len();
    while frame.next_b < frame_buckets && frame.counts[frame.next_b] == 0 {
        let b = frame.next_b;
        let _ = fs::remove_file(&frame.paths[b]);
        let empty = RowBatch::with_capacity(d, m, 0);
        let root = out.emit_leaf(&empty, &[])?;
        frame.complete(root, top, out, &mut cells)?;
    }
    if frame.next_b >= frame_buckets {
        let done = stack.pop().unwrap();
        let root = done.stree.stitch(done.stree.root, &done.roots, out)?;
        let parent_top = stack.len() == 1;
        if let Some(parent) = stack.last_mut() {
            parent.complete(root, parent_top, out, &mut cells)?;
            return Ok((None, 512));
        }
        return Ok((Some(root), 512));
    }
    let b = frame.next_b;
    let count = frame.counts[b];
    if count <= profile.sub_build_max() {
        let next = (b + 1..frame_buckets).find(|&j| frame.counts[j] > 0);
        if let Some(j) = next.filter(|&j| frame.counts[j] <= profile.sub_build_max()) {
            run::prefetch_file(&frame.paths[j]);
        }
        let batch = temp_rows::read_batch(&frame.paths[b], d, m, count, bucket_io::IO_BUF_BYTES)?;
        let _ = fs::remove_file(&frame.paths[b]);
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        let root = build_in_mem_rec(&batch, &mut idx, inv_scale, out)?;
        frame.complete(root, top, out, &mut cells)?;
        return Ok((None, count.max(512)));
    }
    let path = frame.paths[b].clone();
    let split_depth = profile.adaptive_compact_depth(count);
    let n_buckets = 1usize << split_depth;
    let sample =
        temp_rows::sample_rows(&path, d, m, count, profile.sample_cap_for(n_buckets))?;
    let stree = SampleTree::build(&sample, inv_scale, split_depth);
    let io_buf = profile.compact_io_buf_for(n_buckets);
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
