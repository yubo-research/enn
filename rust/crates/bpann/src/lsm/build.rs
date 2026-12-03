use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;

use crate::error::BpannError;
use crate::lsm::bucket_io::{
    create_bucket_files, flush_buckets, read_raw_batch, read_raw_row, sample_raw_file,
    sample_sources, write_raw_row, OutputWriter, IO_BUF_BYTES, SAMPLE_CAP,
};
use crate::lsm::leaf::{unpack_leaf, LeafLayout, RowBatch};
use crate::lsm::run::{io_err, run_paths, KdNode, LsmRun, LEAF_BIT};

const IN_MEM_BUILD_MAX: usize = 131_072;
const EXT_DEPTH: usize = 6;
const EXT_BUCKETS: usize = 1 << EXT_DEPTH;

fn pick_split_dim(batch: &RowBatch, indices: &[usize], inv_scale: &[f64]) -> usize {
    let d = batch.num_dim;
    let mut mins = vec![f64::INFINITY; d];
    let mut maxs = vec![f64::NEG_INFINITY; d];
    for &idx in indices {
        let x = batch.x_row(idx);
        for j in 0..d {
            if x[j] < mins[j] {
                mins[j] = x[j];
            }
            if x[j] > maxs[j] {
                maxs[j] = x[j];
            }
        }
    }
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

pub(crate) fn build_in_mem_rec(
    batch: &RowBatch,
    indices: &mut [usize],
    inv_scale: &[f64],
    out: &mut OutputWriter,
) -> Result<u32, BpannError> {
    if indices.len() <= out.layout.capacity {
        return out.emit_leaf(batch, indices);
    }
    let dim = pick_split_dim(batch, indices, inv_scale);
    let mid = indices.len() / 2;
    indices.select_nth_unstable_by(mid, |&a, &b| {
        batch.x_row(a)[dim].total_cmp(&batch.x_row(b)[dim])
    });
    let split_val = batch.x_row(indices[mid])[dim];
    let (left_slice, right_slice) = indices.split_at_mut(mid);
    let left = build_in_mem_rec(batch, left_slice, inv_scale, out)?;
    let right = build_in_mem_rec(batch, right_slice, inv_scale, out)?;
    out.push_node(KdNode {
        split_val,
        left,
        right,
        dim: dim as u16,
        _pad: 0,
    })
}

pub(crate) struct SampleTree {
    nodes: Vec<(u16, f64, u32, u32)>,
    pub(crate) root: u32,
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
        Self { nodes, root }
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
    pub(crate) fn route(&self, x: &[f64]) -> usize {
        let mut cur = self.root;
        while cur & LEAF_BIT == 0 {
            let (dim, split_val, left, right) = self.nodes[cur as usize];
            cur = if x[dim as usize] < split_val {
                left
            } else {
                right
            };
        }
        (cur & !LEAF_BIT) as usize
    }

    pub(crate) fn stitch(
        &self,
        cur: u32,
        bucket_roots: &[u32],
        out: &mut OutputWriter,
    ) -> Result<u32, BpannError> {
        if cur & LEAF_BIT != 0 {
            return Ok(bucket_roots[(cur & !LEAF_BIT) as usize]);
        }
        let (dim, split_val, left, right) = self.nodes[cur as usize];
        let l = self.stitch(left, bucket_roots, out)?;
        let r = self.stitch(right, bucket_roots, out)?;
        out.push_node(KdNode {
            split_val,
            left: l,
            right: r,
            dim,
            _pad: 0,
        })
    }
}

fn build_from_temp_chunks(
    path: &Path,
    count: usize,
    inv_scale: &[f64],
    out: &mut OutputWriter,
) -> Result<u32, BpannError> {
    let d = out.layout.num_dim;
    let m = out.layout.num_metrics;
    let f = File::open(path).map_err(io_err)?;
    let mut r = BufReader::with_capacity(IO_BUF_BYTES, f);
    let mut roots = Vec::new();
    let mut left_rows = count;
    let mut x = vec![0.0f64; d];
    let mut y = vec![0.0f64; m];
    while left_rows > 0 {
        let take = left_rows.min(IN_MEM_BUILD_MAX);
        let mut batch = RowBatch::with_capacity(d, m, take);
        for _ in 0..take {
            let id = read_raw_row(&mut r, &mut x, &mut y)?;
            batch.push(id, &x, &y);
        }
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        roots.push(build_in_mem_rec(&batch, &mut idx, inv_scale, out)?);
        left_rows -= take;
    }
    while roots.len() > 1 {
        let mut next = Vec::with_capacity(roots.len().div_ceil(2));
        for pair in roots.chunks(2) {
            if pair.len() == 2 {
                next.push(out.push_node(KdNode {
                    split_val: 0.0,
                    left: pair[0],
                    right: pair[1],
                    dim: 0,
                    _pad: 0,
                })?);
            } else {
                next.push(pair[0]);
            }
        }
        roots = next;
    }
    Ok(roots[0])
}

fn build_from_temp_file(
    dir: &Path,
    path: &Path,
    count: usize,
    inv_scale: &[f64],
    out: &mut OutputWriter,
) -> Result<u32, BpannError> {
    let d = out.layout.num_dim;
    let m = out.layout.num_metrics;
    if count <= IN_MEM_BUILD_MAX {
        let batch = read_raw_batch(path, d, m, count)?;
        let _ = fs::remove_file(path);
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        return build_in_mem_rec(&batch, &mut idx, inv_scale, out);
    }
    let sample = sample_raw_file(path, d, m, count, SAMPLE_CAP)?;
    let stree = SampleTree::build(&sample, inv_scale, EXT_DEPTH);
    let mut buckets = create_bucket_files(dir, EXT_BUCKETS)?;
    let mut counts = vec![0usize; EXT_BUCKETS];
    {
        let f = File::open(path).map_err(io_err)?;
        let mut r = BufReader::with_capacity(IO_BUF_BYTES, f);
        let mut x = vec![0.0f64; d];
        let mut y = vec![0.0f64; m];
        for _ in 0..count {
            let id = read_raw_row(&mut r, &mut x, &mut y)?;
            let b = stree.route(&x);
            write_raw_row(&mut buckets[b].1, id, &x, &y)?;
            counts[b] += 1;
        }
    }
    let bucket_paths = flush_buckets(buckets)?;
    if counts.iter().copied().max().unwrap_or(0) > (count * 9) / 10 {
        for p in &bucket_paths {
            let _ = fs::remove_file(p);
        }
        let root = build_from_temp_chunks(path, count, inv_scale, out)?;
        let _ = fs::remove_file(path);
        return Ok(root);
    }
    let _ = fs::remove_file(path);
    let mut bucket_roots = vec![0u32; EXT_BUCKETS];
    for b in 0..EXT_BUCKETS {
        if counts[b] == 0 {
            let _ = fs::remove_file(&bucket_paths[b]);
            let empty = RowBatch::with_capacity(d, m, 0);
            bucket_roots[b] = out.emit_leaf(&empty, &[])?;
        } else {
            bucket_roots[b] =
                build_from_temp_file(dir, &bucket_paths[b], counts[b], inv_scale, out)?;
        }
    }
    stree.stitch(stree.root, &bucket_roots, out)
}

fn build_external(
    dir: &Path,
    l0: &RowBatch,
    runs: &[&LsmRun],
    total_rows: usize,
    inv_scale: &[f64],
    out: &mut OutputWriter,
) -> Result<u32, BpannError> {
    let layout = out.layout;
    let sample = sample_sources(l0, runs, total_rows, SAMPLE_CAP)?;
    let stree = SampleTree::build(&sample, inv_scale, EXT_DEPTH);
    let mut buckets = create_bucket_files(dir, EXT_BUCKETS)?;
    let mut counts = vec![0usize; EXT_BUCKETS];
    for i in 0..l0.len() {
        let x = l0.x_row(i);
        let b = stree.route(x);
        write_raw_row(&mut buckets[b].1, l0.ids[i], x, l0.y_row(i))?;
        counts[b] += 1;
    }
    let mut buf = vec![0u8; layout.page_bytes];
    let mut tmp = RowBatch::with_capacity(layout.num_dim, layout.num_metrics, layout.capacity);
    for run in runs {
        for leaf_id in 0..run.num_leaves {
            run.read_leaf(leaf_id as u32, &mut buf)?;
            tmp.clear();
            unpack_leaf(&run.layout, &buf, &mut tmp);
            for i in 0..tmp.len() {
                let x = tmp.x_row(i);
                let b = stree.route(x);
                write_raw_row(&mut buckets[b].1, tmp.ids[i], x, tmp.y_row(i))?;
                counts[b] += 1;
            }
        }
        run.release_leaves_cache();
    }
    let bucket_paths = flush_buckets(buckets)?;
    let mut bucket_roots = vec![0u32; EXT_BUCKETS];
    for b in 0..EXT_BUCKETS {
        if counts[b] == 0 {
            let _ = fs::remove_file(&bucket_paths[b]);
            let empty = RowBatch::with_capacity(layout.num_dim, layout.num_metrics, 0);
            bucket_roots[b] = out.emit_leaf(&empty, &[])?;
        } else {
            bucket_roots[b] =
                build_from_temp_file(dir, &bucket_paths[b], counts[b], inv_scale, out)?;
        }
    }
    stree.stitch(stree.root, &bucket_roots, out)
}

pub fn build_run(
    dir: &Path,
    gen_id: u64,
    layout: LeafLayout,
    l0: &RowBatch,
    runs: &[&LsmRun],
    inv_scale: &[f64],
) -> Result<LsmRun, BpannError> {
    fs::create_dir_all(dir).map_err(io_err)?;
    let total_rows = l0.len() + runs.iter().map(|r| r.num_rows).sum::<usize>();
    let (path_nodes, path_leaves) = run_paths(dir, gen_id);
    let mut out = OutputWriter::new(&path_nodes, &path_leaves, layout)?;
    let root = if total_rows <= IN_MEM_BUILD_MAX {
        let mut batch = RowBatch::with_capacity(layout.num_dim, layout.num_metrics, total_rows);
        for i in 0..l0.len() {
            batch.push(l0.ids[i], l0.x_row(i), l0.y_row(i));
        }
        let mut buf = vec![0u8; layout.page_bytes];
        for run in runs {
            for leaf_id in 0..run.num_leaves {
                run.read_leaf(leaf_id as u32, &mut buf)?;
                unpack_leaf(&run.layout, &buf, &mut batch);
            }
            run.release_leaves_cache();
        }
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        build_in_mem_rec(&batch, &mut idx, inv_scale, &mut out)?
    } else {
        build_external(dir, l0, runs, total_rows, inv_scale, &mut out)?
    };
    let (num_nodes, num_leaves, bbox_min, bbox_max) = out.finish()?;
    LsmRun::open(
        path_nodes,
        path_leaves,
        layout,
        total_rows,
        num_nodes,
        num_leaves,
        root,
        bbox_min,
        bbox_max,
    )
}
