use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::BpannError;
use crate::lsm::leaf::{pack_leaf, unpack_leaf, LeafLayout, RowBatch};
use crate::lsm::run::{self, io_err, KdNode, LsmRun, LEAF_BIT};

pub(crate) const SAMPLE_CAP: usize = 4_096;
pub(crate) const IO_BUF_BYTES: usize = 32 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) struct OutputWriter {
    pub(crate) layout: LeafLayout,
    path_nodes: PathBuf,
    band_writers: Vec<BufWriter<File>>,
    band_counts: Vec<u32>,
    pending_heights: HashMap<u32, u32>,
    leaves_writer: BufWriter<File>,
    num_leaves: u32,
    leaf_buf: Vec<u8>,
    bbox_min: Vec<f64>,
    bbox_max: Vec<f64>,
}

impl OutputWriter {
    pub(crate) fn new(
        path_nodes: &Path,
        path_leaves: &Path,
        layout: LeafLayout,
    ) -> Result<Self, BpannError> {
        run::remove_node_files(path_nodes);
        let nf = create_truncated(path_nodes)?;
        let lf = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path_leaves)
            .map_err(io_err)?;
        Ok(Self {
            layout,
            path_nodes: path_nodes.to_path_buf(),
            band_writers: vec![BufWriter::with_capacity(32 * 1024, nf)],
            band_counts: vec![0],
            pending_heights: HashMap::new(),
            leaves_writer: BufWriter::with_capacity(32 * 1024, lf),
            num_leaves: 0,
            leaf_buf: vec![0u8; layout.page_bytes],
            bbox_min: vec![f64::INFINITY; layout.num_dim],
            bbox_max: vec![f64::NEG_INFINITY; layout.num_dim],
        })
    }

    pub(crate) fn emit_leaf(&mut self, batch: &RowBatch, indices: &[usize]) -> Result<u32, BpannError> {
        let d = self.layout.num_dim;
        for &idx in indices {
            let x = batch.x_row(idx);
            for (j, &xj) in x.iter().enumerate().take(d) {
                if xj < self.bbox_min[j] {
                    self.bbox_min[j] = xj;
                }
                if xj > self.bbox_max[j] {
                    self.bbox_max[j] = xj;
                }
            }
        }
        pack_leaf(&self.layout, batch, indices, &mut self.leaf_buf);
        self.leaves_writer.write_all(&self.leaf_buf).map_err(io_err)?;
        let id = self.num_leaves;
        self.num_leaves += 1;
        if self.num_leaves.is_multiple_of(1024) {
            self.leaves_writer.flush().map_err(io_err)?;
            let f = self.leaves_writer.get_ref();
            run::advise_writeback(f);
            let written = (self.num_leaves as usize) * self.layout.page_bytes;
            if written > run::COLD_RUN_BYTES {
                let release_end = ((self.num_leaves - 1024) as u64) * (self.layout.page_bytes as u64);
                run::fadvise_dontneed(f, 0, release_end);
            }
        }
        Ok(id | LEAF_BIT)
    }

    fn take_height(&mut self, child: u32) -> u32 {
        if child & LEAF_BIT != 0 {
            0
        } else {
            self.pending_heights.remove(&child).unwrap_or(0)
        }
    }

    fn band_writer(&mut self, band: usize) -> Result<&mut BufWriter<File>, BpannError> {
        while self.band_writers.len() <= band {
            let path = run::band_path(&self.path_nodes, self.band_writers.len());
            let f = create_truncated(&path)?;
            self.band_writers.push(BufWriter::with_capacity(8 * 1024, f));
            self.band_counts.push(0);
        }
        Ok(&mut self.band_writers[band])
    }

    pub(crate) fn push_node(&mut self, node: KdNode) -> Result<u32, BpannError> {
        let height = 1 + self.take_height(node.left).max(self.take_height(node.right));
        let band = (((height - 1) / run::BAND_LEVELS) as usize).min(run::MAX_BANDS - 1);
        let bytes = unsafe {
            std::slice::from_raw_parts(&node as *const KdNode as *const u8, run::NODE_BYTES)
        };
        self.band_writer(band)?.write_all(bytes).map_err(io_err)?;
        let id = run::band_node_id(band, self.band_counts[band]);
        self.band_counts[band] += 1;
        self.pending_heights.insert(id, height);
        Ok(id)
    }

    pub(crate) fn finish(mut self) -> Result<(usize, usize, Vec<f64>, Vec<f64>), BpannError> {
        self.leaves_writer.flush().map_err(io_err)?;
        let leaves_bytes = (self.num_leaves as usize) * self.layout.page_bytes;
        if leaves_bytes > run::COLD_RUN_BYTES {
            if let Ok(f) = self.leaves_writer.into_inner() {
                run::advise_writeback(&f);
                run::fadvise_dontneed(&f, 0, 0);
            }
        }
        for w in &mut self.band_writers {
            w.flush().map_err(io_err)?;
        }
        let num_nodes: usize = self.band_counts.iter().map(|&c| c as usize).sum();
        Ok((
            num_nodes,
            self.num_leaves as usize,
            self.bbox_min,
            self.bbox_max,
        ))
    }
}

fn create_truncated(path: &Path) -> Result<File, BpannError> {
    OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)
        .map_err(io_err)
}

pub(crate) const fn raw_row_bytes(num_dim: usize, num_metrics: usize) -> usize {
    4 + 4 * num_dim + 8 * num_metrics
}

const RAW_STACK_BYTES: usize = 4 + 4 * 64 + 8 * 8;

fn encode_raw_row(buf: &mut [u8], id: u32, x: &[f64], y: &[f64]) {
    buf[0..4].copy_from_slice(&id.to_le_bytes());
    let mut off = 4;
    for &xj in x {
        buf[off..off + 4].copy_from_slice(&(xj as f32).to_le_bytes());
        off += 4;
    }
    for &yj in y {
        buf[off..off + 8].copy_from_slice(&yj.to_le_bytes());
        off += 8;
    }
}

fn decode_raw_row(raw: &[u8], x: &mut [f64], y: &mut [f64]) -> u32 {
    let d = x.len();
    for (j, slot) in x.iter_mut().enumerate() {
        let off = 4 + j * 4;
        *slot = f64::from(f32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
    }
    for (j, slot) in y.iter_mut().enumerate() {
        let off = 4 + d * 4 + j * 8;
        *slot = f64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
    }
    u32::from_le_bytes(raw[0..4].try_into().unwrap())
}

pub(crate) fn write_raw_row(
    w: &mut BufWriter<File>,
    id: u32,
    x: &[f64],
    y: &[f64],
) -> Result<(), BpannError> {
    let n = raw_row_bytes(x.len(), y.len());
    if n <= RAW_STACK_BYTES {
        let mut raw = [0u8; RAW_STACK_BYTES];
        encode_raw_row(&mut raw[..n], id, x, y);
        return w.write_all(&raw[..n]).map_err(io_err);
    }
    let mut big = vec![0u8; n];
    encode_raw_row(&mut big, id, x, y);
    w.write_all(&big).map_err(io_err)
}

pub(crate) fn read_raw_row(
    r: &mut BufReader<File>,
    x: &mut [f64],
    y: &mut [f64],
) -> Result<u32, BpannError> {
    let mut raw = [0u8; RAW_STACK_BYTES];
    let n = raw_row_bytes(x.len(), y.len());
    if n <= RAW_STACK_BYTES {
        r.read_exact(&mut raw[..n]).map_err(io_err)?;
        return Ok(decode_raw_row(&raw[..n], x, y));
    }
    let mut big = vec![0u8; n];
    r.read_exact(&mut big).map_err(io_err)?;
    Ok(decode_raw_row(&big, x, y))
}

pub(crate) fn read_raw_batch(
    path: &Path,
    num_dim: usize,
    num_metrics: usize,
    count: usize,
) -> Result<RowBatch, BpannError> {
    let f = File::open(path).map_err(io_err)?;
    let mut r = BufReader::with_capacity(IO_BUF_BYTES, f);
    let mut batch = RowBatch::with_capacity(num_dim, num_metrics, count);
    let mut x = vec![0.0f64; num_dim];
    let mut y = vec![0.0f64; num_metrics];
    for _ in 0..count {
        let id = read_raw_row(&mut r, &mut x, &mut y)?;
        batch.push(id, &x, &y);
    }
    Ok(batch)
}

pub(crate) fn sample_raw_file(
    path: &Path,
    num_dim: usize,
    num_metrics: usize,
    count: usize,
    sample_cap: usize,
) -> Result<RowBatch, BpannError> {
    let mut f = File::open(path).map_err(io_err)?;
    let row_bytes = raw_row_bytes(num_dim, num_metrics) as u64;
    let stride = (count / sample_cap).max(1);
    let want = sample_cap.min(count);
    let mut batch = RowBatch::with_capacity(num_dim, num_metrics, want);
    let mut raw = vec![0u8; row_bytes as usize];
    let mut x = vec![0.0f64; num_dim];
    let mut y = vec![0.0f64; num_metrics];
    for k in 0..want {
        let idx = k * stride;
        if idx >= count {
            break;
        }
        f.seek(SeekFrom::Start((idx as u64) * row_bytes)).map_err(io_err)?;
        f.read_exact(&mut raw).map_err(io_err)?;
        let id = decode_raw_row(&raw, &mut x, &mut y);
        batch.push(id, &x, &y);
    }
    Ok(batch)
}

pub(crate) fn create_bucket_files(
    dir: &Path,
    n: usize,
) -> Result<Vec<(PathBuf, BufWriter<File>)>, BpannError> {
    create_bucket_files_buf(dir, n, IO_BUF_BYTES)
}

pub(crate) fn create_bucket_files_buf(
    dir: &Path,
    n: usize,
    buf_bytes: usize,
) -> Result<Vec<(PathBuf, BufWriter<File>)>, BpannError> {
    let pid = std::process::id();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = dir.join(format!("lsm_tmp_{pid}_{seq}.raw"));
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&p)
            .map_err(io_err)?;
        out.push((p, BufWriter::with_capacity(buf_bytes, f)));
    }
    Ok(out)
}

pub(crate) fn flush_bucket_writeback(
    buckets: &mut [(PathBuf, BufWriter<File>)],
) -> Result<(), BpannError> {
    for (_, w) in buckets.iter_mut() {
        w.flush().map_err(io_err)?;
        run::advise_writeback(w.get_ref());
        run::fadvise_dontneed(w.get_ref(), 0, 0);
    }
    Ok(())
}

pub(crate) fn flush_buckets(
    buckets: Vec<(PathBuf, BufWriter<File>)>,
) -> Result<Vec<PathBuf>, BpannError> {
    let mut paths = Vec::with_capacity(buckets.len());
    for (p, mut w) in buckets {
        w.flush().map_err(io_err)?;
        if let Ok(f) = w.into_inner() {
            run::advise_writeback(&f);
            run::fadvise_dontneed(&f, 0, 0);
        }
        paths.push(p);
    }
    Ok(paths)
}

pub(crate) fn sample_sources(
    l0: &RowBatch,
    runs: &[&LsmRun],
    total_rows: usize,
    sample_cap: usize,
) -> Result<RowBatch, BpannError> {
    let mut sample = RowBatch::with_capacity(l0.num_dim, l0.num_metrics, sample_cap.min(total_rows));
    let stride = (total_rows / sample_cap).max(1);
    for i in 0..l0.len() {
        if i.is_multiple_of(stride) && sample.len() < sample_cap {
            sample.push(l0.ids[i], l0.x_row(i), l0.y_row(i));
        }
    }
    let mut buf = Vec::new();
    let mut tmp = RowBatch::with_capacity(l0.num_dim, l0.num_metrics, 256);
    let total = total_rows.max(1);
    for run in runs {
        if run.num_leaves == 0 {
            continue;
        }
        let quota = (sample_cap * run.num_rows).div_ceil(total).max(1);
        let n_read = ((sample_cap / 4) * run.num_rows)
            .div_ceil(total)
            .clamp(1, run.num_leaves);
        let per_leaf = quota.div_ceil(n_read);
        buf.resize(run.layout.page_bytes, 0);
        for j in 0..n_read {
            let leaf_id = j * run.num_leaves / n_read;
            run.read_leaf(leaf_id as u32, &mut buf)?;
            tmp.clear();
            unpack_leaf(&run.layout, &buf, &mut tmp);
            let take = per_leaf.min(tmp.len());
            for t in 0..take {
                let i = t * tmp.len() / take;
                sample.push(tmp.ids[i], tmp.x_row(i), tmp.y_row(i));
            }
        }
    }
    Ok(sample)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::build::{build_run, SampleTree};
    use tempfile::TempDir;

    fn push_complete(out: &mut OutputWriter, height: u32, next_leaf: &mut u32) -> u32 {
        if height == 0 {
            *next_leaf += 1;
            return (*next_leaf - 1) | LEAF_BIT;
        }
        let left = push_complete(out, height - 1, next_leaf);
        let right = push_complete(out, height - 1, next_leaf);
        out.push_node(KdNode {
            split_val: f64::from(height),
            left,
            right,
            dim: 0,
            _pad: 0,
        })
        .unwrap()
    }

    fn check_subtree(run: &LsmRun, id: u32, height: u32, leaves: &mut u32) {
        if height == 0 {
            assert_eq!(id, *leaves | LEAF_BIT);
            *leaves += 1;
            return;
        }
        assert_eq!(run::node_band(id), ((height - 1) / run::BAND_LEVELS) as usize);
        let node = run.node(id);
        assert_eq!(node.split_val, f64::from(height));
        check_subtree(run, node.left, height - 1, leaves);
        check_subtree(run, node.right, height - 1, leaves);
    }

    #[test]
    fn banded_node_files_round_trip_and_cluster_bands() {
        let dir = TempDir::new().unwrap();
        let (pn, pl) = (dir.path().join("r.nodes"), dir.path().join("r.leaves"));
        let layout = LeafLayout::new(2, 1);
        let mut out = OutputWriter::new(&pn, &pl, layout).unwrap();
        let height = 2 * run::BAND_LEVELS + 2;
        let mut next_leaf = 0;
        let root = push_complete(&mut out, height, &mut next_leaf);
        let (num_nodes, _, _, _) = out.finish().unwrap();
        assert_eq!(num_nodes, (1usize << height) - 1);
        assert_eq!(run::node_band(root), 2);
        let bottom = (1usize << height) - (1usize << (height - run::BAND_LEVELS));
        let band0 = std::fs::metadata(&pn).unwrap().len() as usize;
        assert_eq!(band0, bottom * run::NODE_BYTES);
        assert!(run::band_path(&pn, 2).exists() && !run::band_path(&pn, 3).exists());
        let opened = LsmRun::open(
            pn.clone(), pl, layout, 0, num_nodes, 0, root, vec![], vec![],
        )
        .unwrap();
        let mut leaves = 0;
        check_subtree(&opened, root, height, &mut leaves);
        assert_eq!(leaves, next_leaf);
        opened.delete_files();
        assert!(!run::band_path(&pn, 1).exists() && !pn.exists());
    }

    fn uniform_batch(seed: u64, rows: usize) -> RowBatch {
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut batch = RowBatch::with_capacity(2, 1, rows);
        for i in 0..rows {
            batch.push(i as u32, &[next(), next()], &[0.0]);
        }
        batch
    }

    #[test]
    fn sample_sources_spans_every_run_so_partition_buckets_balance() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(2, 1);
        let inv_scale = [1.0, 1.0];
        let batches: Vec<RowBatch> = (0..8).map(|s| uniform_batch(s, 20_000)).collect();
        let runs: Vec<LsmRun> = batches
            .iter()
            .enumerate()
            .map(|(g, b)| build_run(dir.path(), g as u64, layout, b, &[], &inv_scale).unwrap())
            .collect();
        let refs: Vec<&LsmRun> = runs.iter().collect();
        let empty = RowBatch::with_capacity(2, 1, 0);
        let sample = sample_sources(&empty, &refs, 160_000, SAMPLE_CAP).unwrap();
        let stree = SampleTree::build(&sample, &inv_scale, 4);
        let mut counts = [0usize; 16];
        for b in &batches {
            for i in 0..b.len() {
                counts[stree.route(b.x_row(i), b.ids[i])] += 1;
            }
        }
        let max = *counts.iter().max().unwrap();
        assert!(max * 16 < 160_000 * 3 / 2, "max bucket {max} of mean 10000");
    }
}
