use std::fs;
use std::path::Path;

use crate::error::BpannError;
use crate::lsm::bucket_io::{create_bucket_files, flush_buckets, sample_sources, IO_BUF_BYTES, SAMPLE_CAP};
use crate::lsm::temp_rows::{read_batch, sample_rows, Groups, SegmentReader};
use crate::lsm::output::OutputWriter;
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::sample_tree::{pick_split_dim, SampleTree};
use crate::lsm::run::{io_err, run_paths, KdNode, LsmRun};
use crate::lsm::profile::in_mem_build_rows;

const EXT_DEPTH: usize = 6;
const EXT_BUCKETS: usize = 1 << EXT_DEPTH;
const EXT_CHUNK_ROWS: usize = 4_096;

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
    let mid = out.split_point(indices.len());
    indices.select_nth_unstable_by(mid, |&a, &b| {
        batch.x_row(a)[dim].total_cmp(&batch.x_row(b)[dim])
    });
    let (mid, split_val) = keep_ties_right(batch, indices, dim, mid);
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

fn keep_ties_right(batch: &RowBatch, indices: &mut [usize], dim: usize, mid: usize) -> (usize, f64) {
    let x = |i: usize| batch.x_row(i)[dim];
    let split = x(indices[mid]);
    let (left, right) = indices.split_at_mut(mid);
    let mut lt = 0;
    for k in 0..left.len() {
        if x(left[k]) < split {
            left.swap(lt, k);
            lt += 1;
        }
    }
    if lt > 0 {
        let below = left[..lt].iter().map(|&i| x(i)).fold(f64::NEG_INFINITY, f64::max);
        return (lt, mid_gap(below, split));
    }
    let mut le = 0;
    for k in 0..right.len() {
        if x(right[k]) <= split {
            right.swap(le, k);
            le += 1;
        }
    }
    match right[le..].iter().map(|&i| x(i)).min_by(f64::total_cmp) {
        Some(next) => (mid + le, mid_gap(split, next)),
        None => (mid, split),
    }
}

const MID_GAP_MIN_REL: f64 = 8.0 * f32::EPSILON as f64;

fn mid_gap(below: f64, above: f64) -> f64 {
    let m = below + 0.5 * (above - below);
    let wide = above - below > MID_GAP_MIN_REL * below.abs().max(above.abs());
    if wide && below < m && m < above {
        m
    } else {
        above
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
    let mut r = SegmentReader::open(path, d, m, IO_BUF_BYTES)?;
    let mut roots = Vec::new();
    let mut left_rows = count;
    let mut x = vec![0.0f64; d];
    let mut y = vec![0.0f64; m];
    while left_rows > 0 {
        let take = left_rows.min(in_mem_build_rows(d, m));
        let mut batch = RowBatch::with_capacity(d, m, take);
        for _ in 0..take {
            let id = r.next_row(&mut x, &mut y)?;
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

pub(crate) fn split_failed(max_count: usize, total: usize) -> bool {
    max_count > (total * 9) / 10
}

pub(crate) fn build_unsplittable(
    path: &Path,
    count: usize,
    inv_scale: &[f64],
    out: &mut OutputWriter,
) -> Result<u32, BpannError> {
    let root = if count <= in_mem_build_rows(out.layout.num_dim, out.layout.num_metrics) {
        let batch = read_batch(path, out.layout.num_dim, out.layout.num_metrics, count, IO_BUF_BYTES)?;
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        build_in_mem_rec(&batch, &mut idx, inv_scale, out)?
    } else {
        build_from_temp_chunks(path, count, inv_scale, out)?
    };
    let _ = fs::remove_file(path);
    Ok(root)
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
    if count <= in_mem_build_rows(d, m) {
        let batch = read_batch(path, d, m, count, IO_BUF_BYTES)?;
        let _ = fs::remove_file(path);
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        return build_in_mem_rec(&batch, &mut idx, inv_scale, out);
    }
    let sample = sample_rows(path, d, m, count, SAMPLE_CAP)?;
    let stree = SampleTree::build(&sample, inv_scale, EXT_DEPTH);
    let mut buckets = create_bucket_files(dir, EXT_BUCKETS)?;
    let mut counts = vec![0usize; EXT_BUCKETS];
    {
        let mut r = SegmentReader::open(path, d, m, IO_BUF_BYTES)?;
        let mut done = 0;
        while done < count {
            done += r.repartition_segment(|x, id| stree.route(x, id), &mut buckets, &mut counts)?;
        }
    }
    let bucket_paths = flush_buckets(buckets)?;
    if split_failed(counts.iter().copied().max().unwrap_or(0), count) {
        for p in &bucket_paths {
            let _ = fs::remove_file(p);
        }
        return build_unsplittable(path, count, inv_scale, out);
    }
    let _ = fs::remove_file(path);
    let mut bucket_roots = vec![None; EXT_BUCKETS];
    for b in 0..EXT_BUCKETS {
        if counts[b] == 0 {
            let _ = fs::remove_file(&bucket_paths[b]);
        } else {
            bucket_roots[b] =
                Some(build_from_temp_file(dir, &bucket_paths[b], counts[b], inv_scale, out)?);
        }
    }
    stree.stitch_root(&bucket_roots, out)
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
    let mut groups = Groups::default();
    let mut dest = Vec::new();
    for start in (0..l0.len()).step_by(EXT_CHUNK_ROWS) {
        let end = (start + EXT_CHUNK_ROWS).min(l0.len());
        dest.clear();
        dest.extend((start..end).map(|i| stree.route(l0.x_row(i), l0.ids[i])));
        groups.write_batch(&mut buckets, &mut counts, l0, start, &dest)?;
    }
    let (mut page, mut block) = (vec![0u8; layout.page_bytes], Vec::new());
    let mut tmp = RowBatch::with_capacity(layout.num_dim, layout.num_metrics, layout.capacity);
    for run in runs {
        for leaf_id in 0..run.num_leaves {
            tmp.clear();
            run.read_leaf_rows(leaf_id as u32, &mut page, &mut block, &mut tmp)?;
            dest.clear();
            dest.extend((0..tmp.len()).map(|i| stree.route(tmp.x_row(i), tmp.ids[i])));
            groups.write_batch(&mut buckets, &mut counts, &tmp, 0, &dest)?;
        }
        run.release_leaves_cache();
    }
    let bucket_paths = flush_buckets(buckets)?;
    let mut bucket_roots = vec![None; EXT_BUCKETS];
    for b in 0..EXT_BUCKETS {
        if counts[b] == 0 {
            let _ = fs::remove_file(&bucket_paths[b]);
        } else {
            bucket_roots[b] =
                Some(build_from_temp_file(dir, &bucket_paths[b], counts[b], inv_scale, out)?);
        }
    }
    stree.stitch_root(&bucket_roots, out)
}

pub(crate) fn build_run(
    dir: &Path,
    gen_id: u64,
    layout: LeafLayout,
    l0: &RowBatch,
    runs: &[&LsmRun],
    inv_scale: &[f64],
    medium: crate::lsm::page_sink::RunMedium,
) -> Result<LsmRun, BpannError> {
    fs::create_dir_all(dir).map_err(io_err)?;
    let total_rows = l0.len() + runs.iter().map(|r| r.num_rows).sum::<usize>();
    let (path_nodes, path_leaves) = run_paths(dir, gen_id);
    let mut out = OutputWriter::with_medium(&path_nodes, &path_leaves, layout, medium)?;
    let root = if total_rows <= in_mem_build_rows(layout.num_dim, layout.num_metrics) {
        let mut batch = RowBatch::with_capacity(layout.num_dim, layout.num_metrics, total_rows);
        for i in 0..l0.len() {
            batch.push(l0.ids[i], l0.x_row(i), l0.y_row(i));
        }
        for run in runs {
            run.read_all_rows(&mut batch)?;
        }
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        build_in_mem_rec(&batch, &mut idx, inv_scale, &mut out)?
    } else {
        build_external(dir, l0, runs, total_rows, inv_scale, &mut out)?
    };
    let mut run = out.into_run(total_rows, root)?;
    run.built_inv_scale = Some(inv_scale.to_vec());
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::leaf::unpack_leaf;
    use tempfile::TempDir;

    #[test]
    fn sample_tree_spreads_exact_ties_across_buckets() {
        let mut batch = RowBatch::with_capacity(2, 1, 4096);
        for id in 0..4096u32 {
            batch.push(id, &[0.25, 0.75], &[1.0]);
        }
        let depth = 4;
        let stree = SampleTree::build(&batch, &[1.0, 1.0], depth);
        let mut counts = vec![0usize; 1 << depth];
        for id in 0..65_536u32 {
            counts[stree.route(&[0.25, 0.75], id)] += 1;
        }
        let mean = 65_536 / counts.len();
        assert!(!split_failed(*counts.iter().max().unwrap(), 65_536));
        assert!(counts.iter().all(|&c| c > mean / 2 && c < mean * 2), "{counts:?}");
    }

    #[test]
    fn unsplittable_file_above_memory_limit_keeps_every_row() {
        let dir = TempDir::new().unwrap();
        let count = in_mem_build_rows(2, 1) + 3_000;
        let mut files = create_bucket_files(dir.path(), 1).unwrap();
        let mut rows = RowBatch::with_capacity(2, 1, count);
        for id in 0..count as u32 {
            rows.push(id, &[0.5, 0.5], &[1.0]);
        }
        let mut counts = vec![0];
        Groups::default().write_batch(&mut files, &mut counts, &rows, 0, &vec![0; count]).unwrap();
        let path = flush_buckets(files).unwrap().remove(0);
        let layout = LeafLayout::new(2, 1);
        let (pn, pl) = (dir.path().join("r.nodes"), dir.path().join("r.leaves"));
        let mut out = OutputWriter::new(&pn, &pl, layout).unwrap();
        assert!(split_failed(count, count) && !split_failed(count / 2, count));
        let root = build_unsplittable(&path, count, &[1.0, 1.0], &mut out).unwrap();
        let run = out.into_run(count, root).unwrap();
        assert!(!path.exists());
        let num_leaves = run.num_leaves;
        let mut buf = vec![0u8; layout.page_bytes];
        let mut rows = 0;
        for leaf in 0..num_leaves as u32 {
            run.read_leaf(leaf, &mut buf).unwrap();
            let mut batch = RowBatch::with_capacity(2, 1, layout.capacity);
            unpack_leaf(&layout, &buf, &mut batch);
            rows += batch.len();
        }
        assert_eq!(rows, count);
    }
}
