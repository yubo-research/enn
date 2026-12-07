use crate::error::BpannError;
use crate::lsm::dyadic::{Cell, Grid};
use crate::lsm::leaf::{extend_bbox, RowBatch};
use crate::lsm::output::OutputWriter;
use crate::lsm::run::{KdNode, LEAF_BIT};

const DYADIC_MAX_BUCKETS: usize = 8_192;
const DYADIC_MAX_DEPTH: usize = 128;
const DYADIC_MAX_PATH_BYTES: usize = 4 << 20;

enum DyadicFrame {
    Enter { start: usize, end: usize, depth: usize },
    LeaveSingle(usize),
    Right { dim: u16, split: f64, r_start: usize, r_end: usize, depth: usize },
    FinishJoin { dim: u16, split: f64, left: u32 },
}

fn descend_single_sided(
    grid: &Grid,
    cover: &mut Cell,
    steps: &mut Vec<bool>,
    target: &DyadicTarget<'_>,
    max_steps: usize,
) -> usize {
    let mut skipped = 0;
    while grid.can_split(cover) && steps.len() < max_steps {
        let dim = grid.split_dim(cover);
        let split = grid.split_value(cover);
        if target.hi[dim] < split {
            grid.advance_child(cover, true);
            steps.push(true);
            skipped += 1;
        } else if target.lo[dim] >= split {
            grid.advance_child(cover, false);
            steps.push(false);
            skipped += 1;
        } else {
            break;
        }
    }
    skipped
}

pub(crate) fn pick_split_dim(batch: &RowBatch, indices: &[usize], inv_scale: &[f64]) -> usize {
    let d = batch.num_dim;
    let mut mins = vec![f64::INFINITY; d];
    let mut maxs = vec![f64::NEG_INFINITY; d];
    extend_bbox(batch, indices, &mut mins, &mut maxs);
    let mut best_dim = 0usize;
    let mut best_span = -1.0f64;
    for j in 0..d {
        let span = (maxs[j] - mins[j]) * inv_scale[j];
        if span > best_span {
            best_span = span;
            best_dim = j;
        }
    }
    best_dim
}

pub(crate) struct SampleTree {
    nodes: Vec<(u16, f64, u32, u32)>,
    pub(crate) root: u32,
    pub(crate) grid: Option<Box<Grid>>,
    cover: Option<Cell>,
    path_bits: Vec<u8>,
    cell_spans: Vec<(u32, u32)>,
    depth_sum: usize,
    max_bucket_samples: usize,
}

pub(crate) struct DyadicTarget<'a> {
    pub(crate) rows_per_sample: f64,
    pub(crate) bucket_rows: f64,
    pub(crate) lo: &'a [f64],
    pub(crate) hi: &'a [f64],
}

impl SampleTree {
    pub(crate) fn build(batch: &RowBatch, inv_scale: &[f64], depth: usize) -> Self {
        let mut indices: Vec<usize> = (0..batch.len()).collect();
        let mut nodes = Vec::new();
        let mut next_bucket = 0u32;
        let root = Self::build_rec(
            batch,
            &mut indices,
            inv_scale,
            depth,
            &mut nodes,
            &mut next_bucket,
        );
        Self {
            nodes,
            root,
            grid: None,
            cover: None,
            path_bits: Vec::new(),
            cell_spans: Vec::new(),
            depth_sum: 0,
            max_bucket_samples: 0,
        }
    }

    pub(crate) fn build_dyadic(sample: &RowBatch, grid: Grid, mut cover: Cell, target: &DyadicTarget<'_>) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            root: 0,
            grid: None,
            cover: Some(cover.clone()),
            path_bits: Vec::new(),
            cell_spans: Vec::new(),
            depth_sum: 0,
            max_bucket_samples: 0,
        };
        let mut idx: Vec<usize> = (0..sample.len()).collect();
        let mut steps: Vec<bool> = Vec::new();
        let max_steps = grid.max_levels();
        let mut stack = vec![DyadicFrame::Enter { start: 0, end: idx.len(), depth: 0 }];
        let mut results: Vec<u32> = Vec::new();
        while let Some(frame) = stack.pop() {
            match frame {
                DyadicFrame::Enter { start, end, depth } => {
                    let count = end - start;
                    let small = count as f64 * target.rows_per_sample <= target.bucket_rows;
                    let stop = small
                        || !grid.can_split(&cover)
                        || tree.cell_spans.len() >= DYADIC_MAX_BUCKETS
                        || depth >= DYADIC_MAX_DEPTH
                        || steps.len() >= max_steps
                        || tree.path_bits.len() >= DYADIC_MAX_PATH_BYTES;
                    if stop {
                        tree.depth_sum += count * depth;
                        tree.max_bucket_samples = tree.max_bucket_samples.max(count);
                        results.push(tree.push_cell_path(&steps));
                        continue;
                    }
                    let skipped = descend_single_sided(&grid, &mut cover, &mut steps, target, max_steps);
                    if skipped > 0 {
                        stack.push(DyadicFrame::LeaveSingle(skipped));
                        stack.push(DyadicFrame::Enter { start, end, depth });
                        continue;
                    }
                    let mut mid = start;
                    for i in start..end {
                        if grid.goes_left(&cover, sample.x_row(idx[i])) {
                            idx.swap(i, mid);
                            mid += 1;
                        }
                    }
                    let dim = grid.split_dim(&cover) as u16;
                    let split = grid.split_value(&cover);
                    let next_depth = depth + usize::from(mid > start && mid < end);
                    grid.advance_child(&mut cover, true);
                    steps.push(true);
                    stack.push(DyadicFrame::Right { dim, split, r_start: mid, r_end: end, depth: next_depth });
                    stack.push(DyadicFrame::Enter { start, end: mid, depth: next_depth });
                }
                DyadicFrame::LeaveSingle(n) => {
                    for _ in 0..n {
                        grid.retreat_child(&mut cover);
                        steps.pop();
                    }
                }
                DyadicFrame::Right { dim, split, r_start, r_end, depth } => {
                    let left = results.pop().expect("left dyadic child");
                    grid.retreat_child(&mut cover);
                    steps.pop();
                    grid.advance_child(&mut cover, false);
                    steps.push(false);
                    stack.push(DyadicFrame::FinishJoin { dim, split, left });
                    stack.push(DyadicFrame::Enter { start: r_start, end: r_end, depth });
                }
                DyadicFrame::FinishJoin { dim, split, left } => {
                    let right = results.pop().expect("right dyadic child");
                    grid.retreat_child(&mut cover);
                    steps.pop();
                    tree.nodes.push((dim, split, left, right));
                    results.push((tree.nodes.len() - 1) as u32);
                }
            }
        }
        tree.root = results.pop().expect("dyadic root");
        tree.grid = Some(Box::new(grid));
        tree
    }

    fn push_cell_path(&mut self, steps: &[bool]) -> u32 {
        let start = (self.path_bits.len() * 8) as u32;
        let len = steps.len() as u32;
        let bytes = steps.len().div_ceil(8);
        let base = self.path_bits.len();
        self.path_bits.resize(base + bytes, 0);
        for (i, &left) in steps.iter().enumerate() {
            if left {
                self.path_bits[base + i / 8] |= 1u8 << (i % 8);
            }
        }
        self.cell_spans.push((start, len));
        (self.cell_spans.len() - 1) as u32 | LEAF_BIT
    }

    pub(crate) fn cell_at(&self, b: usize) -> Option<Cell> {
        let (grid, cover) = (self.grid.as_deref()?, self.cover.as_ref()?);
        let &(start_bit, len) = self.cell_spans.get(b)?;
        let mut cell = cover.clone();
        let base = (start_bit / 8) as usize;
        for i in 0..len as usize {
            let left = (self.path_bits[base + i / 8] >> (i % 8)) & 1 != 0;
            grid.advance_child(&mut cell, left);
        }
        Some(cell)
    }

    pub(crate) fn mean_sample_depth(&self, sample_len: usize) -> f64 {
        self.depth_sum as f64 / sample_len.max(1) as f64
    }

    pub(crate) fn max_bucket_samples(&self) -> usize {
        self.max_bucket_samples
    }

    pub(crate) fn is_dyadic(&self) -> bool {
        self.grid.is_some()
    }

    pub(crate) fn num_buckets(&self) -> usize {
        if self.is_dyadic() {
            self.cell_spans.len()
        } else {
            self.nodes.len() + 1
        }
    }

    fn build_rec(
        batch: &RowBatch,
        indices: &mut [usize],
        inv_scale: &[f64],
        depth: usize,
        nodes: &mut Vec<(u16, f64, u32, u32)>,
        next_bucket: &mut u32,
    ) -> u32 {
        if depth == 0 || indices.len() <= 1 {
            let b = *next_bucket;
            *next_bucket += 1;
            return b | LEAF_BIT;
        }
        let dim = pick_split_dim(batch, indices, inv_scale);
        let mid = indices.len() / 2;
        indices.select_nth_unstable_by(mid, |&a, &b| {
            batch.x_row(a)[dim].total_cmp(&batch.x_row(b)[dim])
        });
        let split_val = batch.x_row(indices[mid])[dim];
        let (l, r) = indices.split_at_mut(mid);
        let left = Self::build_rec(batch, l, inv_scale, depth - 1, nodes, next_bucket);
        let right = Self::build_rec(batch, r, inv_scale, depth - 1, nodes, next_bucket);
        let id = nodes.len() as u32;
        nodes.push((dim as u16, split_val, left, right));
        id
    }

    #[inline]
    pub(crate) fn route(&self, x: &[f64], id: u32) -> usize {
        let mut cur = self.root;
        let mut tie_bits = id.wrapping_mul(0x9E37_79B1);
        while cur & LEAF_BIT == 0 {
            let (dim, split_val, left, right) = self.nodes[cur as usize];
            let v = x[dim as usize];
            let tie = (v == split_val) & (tie_bits & 1 == 1) & self.grid.is_none();
            let go_left = (v < split_val) | tie;
            tie_bits = tie_bits.rotate_right(1);
            cur = if go_left { left } else { right };
        }
        (cur & !LEAF_BIT) as usize
    }

    pub(crate) fn stitch_root(&self, bucket_roots: &[Option<u32>], out: &mut OutputWriter) -> Result<u32, BpannError> {
        match self.stitch(self.root, bucket_roots, out)? {
            Some(root) => Ok(root),
            None => out.emit_leaf(&RowBatch::with_capacity(out.layout.num_dim, out.layout.num_metrics, 0), &[]),
        }
    }

    pub(crate) fn stitch(
        &self,
        cur: u32,
        bucket_roots: &[Option<u32>],
        out: &mut OutputWriter,
    ) -> Result<Option<u32>, BpannError> {
        if cur & LEAF_BIT != 0 {
            return Ok(bucket_roots[(cur & !LEAF_BIT) as usize]);
        }
        let (dim, split_val, left, right) = self.nodes[cur as usize];
        let l = self.stitch(left, bucket_roots, out)?;
        let r = self.stitch(right, bucket_roots, out)?;
        match (l, r) {
            (Some(left), Some(right)) => out
                .push_node(KdNode {
                    split_val,
                    left,
                    right,
                    dim,
                    _pad: 0,
                })
                .map(Some),
            (one, None) | (None, one) => Ok(one),
        }
    }
}
