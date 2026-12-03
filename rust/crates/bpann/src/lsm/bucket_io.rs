use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::BpannError;
use crate::lsm::leaf::{pack_leaf, unpack_leaf, LeafLayout, RowBatch};
use crate::lsm::run::{
    advise_writeback, fadvise_dontneed, io_err, KdNode, LsmRun, COLD_RUN_BYTES, LEAF_BIT,
    NODE_BYTES,
};

pub(crate) const SAMPLE_CAP: usize = 4_096;
pub(crate) const IO_BUF_BYTES: usize = 32 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) struct OutputWriter {
    pub(crate) layout: LeafLayout,
    nodes: Vec<KdNode>,
    leaves_writer: BufWriter<File>,
    num_leaves: u32,
    leaf_buf: Vec<u8>,
    bbox_min: Vec<f64>,
    bbox_max: Vec<f64>,
}

impl OutputWriter {
    pub(crate) fn new(path_leaves: &Path, layout: LeafLayout) -> Result<Self, BpannError> {
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path_leaves)
            .map_err(io_err)?;
        Ok(Self {
            layout,
            nodes: Vec::new(),
            leaves_writer: BufWriter::with_capacity(32 * 1024, f),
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
            advise_writeback(self.leaves_writer.get_ref());
        }
        Ok(id | LEAF_BIT)
    }

    pub(crate) fn push_node(&mut self, node: KdNode) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        id
    }

    pub(crate) fn finish(
        mut self,
        path_nodes: &Path,
    ) -> Result<(usize, usize, Vec<f64>, Vec<f64>), BpannError> {
        self.leaves_writer.flush().map_err(io_err)?;
        let leaves_bytes = (self.num_leaves as usize) * self.layout.page_bytes;
        if leaves_bytes > COLD_RUN_BYTES {
            if let Ok(f) = self.leaves_writer.into_inner() {
                advise_writeback(&f);
            }
        }
        let nf = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path_nodes)
            .map_err(io_err)?;
        let mut nw = BufWriter::with_capacity(256 * 1024, nf);
        for node in &self.nodes {
            let bytes = unsafe {
                std::slice::from_raw_parts(node as *const KdNode as *const u8, NODE_BYTES)
            };
            nw.write_all(bytes).map_err(io_err)?;
        }
        nw.flush().map_err(io_err)?;
        Ok((
            self.nodes.len(),
            self.num_leaves as usize,
            self.bbox_min,
            self.bbox_max,
        ))
    }
}

pub(crate) fn write_raw_row(
    w: &mut BufWriter<File>,
    id: u32,
    x: &[f64],
    y: &[f64],
) -> Result<(), BpannError> {
    w.write_all(&id.to_le_bytes()).map_err(io_err)?;
    let xb = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) };
    w.write_all(xb).map_err(io_err)?;
    let yb = unsafe { std::slice::from_raw_parts(y.as_ptr() as *const u8, std::mem::size_of_val(y)) };
    w.write_all(yb).map_err(io_err)?;
    Ok(())
}

pub(crate) fn read_raw_row(
    r: &mut BufReader<File>,
    x: &mut [f64],
    y: &mut [f64],
) -> Result<u32, BpannError> {
    let mut id_b = [0u8; 4];
    r.read_exact(&mut id_b).map_err(io_err)?;
    let xb = unsafe {
        std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, std::mem::size_of_val(x))
    };
    r.read_exact(xb).map_err(io_err)?;
    let yb = unsafe {
        std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, std::mem::size_of_val(y))
    };
    r.read_exact(yb).map_err(io_err)?;
    Ok(u32::from_le_bytes(id_b))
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
) -> Result<RowBatch, BpannError> {
    let f = File::open(path).map_err(io_err)?;
    let mut r = BufReader::with_capacity(IO_BUF_BYTES, f);
    let stride = (count / SAMPLE_CAP).max(1);
    let mut batch = RowBatch::with_capacity(num_dim, num_metrics, SAMPLE_CAP.min(count));
    let mut x = vec![0.0f64; num_dim];
    let mut y = vec![0.0f64; num_metrics];
    for i in 0..count {
        let id = read_raw_row(&mut r, &mut x, &mut y)?;
        if i.is_multiple_of(stride) && batch.len() < SAMPLE_CAP {
            batch.push(id, &x, &y);
        }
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
        advise_writeback(w.get_ref());
        fadvise_dontneed(w.get_ref(), 0, 0);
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
            advise_writeback(&f);
            fadvise_dontneed(&f, 0, 0);
        }
        paths.push(p);
    }
    Ok(paths)
}

pub(crate) fn sample_sources(
    l0: &RowBatch,
    runs: &[&LsmRun],
    total_rows: usize,
) -> Result<RowBatch, BpannError> {
    let mut sample = RowBatch::with_capacity(l0.num_dim, l0.num_metrics, SAMPLE_CAP.min(total_rows));
    let stride = (total_rows / SAMPLE_CAP).max(1);
    for i in 0..l0.len() {
        if i.is_multiple_of(stride) && sample.len() < SAMPLE_CAP {
            sample.push(l0.ids[i], l0.x_row(i), l0.y_row(i));
        }
    }
    let mut buf = Vec::new();
    let mut tmp = RowBatch::with_capacity(l0.num_dim, l0.num_metrics, 256);
    for run in runs {
        buf.resize(run.layout.page_bytes, 0);
        let leaf_stride = (run.num_leaves / (SAMPLE_CAP / 4).max(1)).max(1);
        for leaf_id in (0..run.num_leaves).step_by(leaf_stride) {
            run.read_leaf(leaf_id as u32, &mut buf)?;
            tmp.clear();
            unpack_leaf(&run.layout, &buf, &mut tmp);
            for i in 0..tmp.len() {
                if sample.len() < SAMPLE_CAP {
                    sample.push(tmp.ids[i], tmp.x_row(i), tmp.y_row(i));
                }
            }
            if sample.len() >= SAMPLE_CAP {
                break;
            }
        }
    }
    Ok(sample)
}
