use crate::error::BpannError;
use crate::lsm::dyadic::{Cell, Grid};
use crate::lsm::leaf::{extend_bbox, RowBatch};
use crate::lsm::output::OutputWriter;
use crate::lsm::run::{KdNode, LEAF_BIT};

const DYADIC_MAX_BUCKETS: usize = 8_192;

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
    pub(crate) cells: Vec<Cell>,
    depth_sum: usize,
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
        Self { nodes, root, grid: None, cells: Vec::new(), depth_sum: 0 }
    }

    pub(crate) fn build_dyadic(sample: &RowBatch, grid: Grid, cover: Cell, target: &DyadicTarget<'_>) -> Self {
        let mut tree = Self { nodes: Vec::new(), root: 0, grid: None, cells: Vec::new(), depth_sum: 0 };
        let mut idx: Vec<usize> = (0..sample.len()).collect();
        tree.root = tree.dyadic_rec(&grid, sample, cover, &mut idx, target, 0);
        tree.grid = Some(Box::new(grid));
        tree
    }

    fn dyadic_rec(&mut self, g: &Grid, sample: &RowBatch, cell: Cell, idx: &mut [usize], t: &DyadicTarget<'_>, depth: usize) -> u32 {
        let small = idx.len() as f64 * t.rows_per_sample <= t.bucket_rows;
        if small || !g.can_split(&cell) || self.cells.len() >= DYADIC_MAX_BUCKETS {
            self.depth_sum += idx.len() * depth;
            self.cells.push(cell);
            return (self.cells.len() - 1) as u32 | LEAF_BIT;
        }
        let mut mid = 0;
        for i in 0..idx.len() {
            if g.goes_left(&cell, sample.x_row(idx[i])) {
                idx.swap(i, mid);
                mid += 1;
            }
        }
        let (l, r) = idx.split_at_mut(mid);
        let (lc, rc) = (g.child(&cell, true), g.child(&cell, false));
        match (g.meets_box(&lc, t.lo, t.hi), g.meets_box(&rc, t.lo, t.hi)) {
            (true, false) => return self.dyadic_rec(g, sample, lc, l, t, depth),
            (false, true) => return self.dyadic_rec(g, sample, rc, r, t, depth),
            _ => {}
        }
        let depth = depth + usize::from(!l.is_empty() && !r.is_empty());
        let left = self.dyadic_rec(g, sample, lc, l, t, depth);
        let right = self.dyadic_rec(g, sample, rc, r, t, depth);
        self.nodes.push((g.split_dim(&cell) as u16, g.split_value(&cell), left, right));
        (self.nodes.len() - 1) as u32
    }

    pub(crate) fn mean_sample_depth(&self, sample_len: usize) -> f64 {
        self.depth_sum as f64 / sample_len.max(1) as f64
    }

    pub(crate) fn is_dyadic(&self) -> bool {
        self.grid.is_some()
    }

    pub(crate) fn num_buckets(&self) -> usize {
        if self.is_dyadic() {
            self.cells.len()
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
