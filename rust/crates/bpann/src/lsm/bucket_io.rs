use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::BpannError;
use crate::lsm::leaf::{unpack_leaf, RowBatch};
use crate::lsm::run::{self, io_err, LsmRun};

pub(crate) const SAMPLE_CAP: usize = 4_096;
pub(crate) const IO_BUF_BYTES: usize = 32 * 1024;
const SAMPLE_PREFETCH_LEAVES: usize = 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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
        let len = w.get_ref().metadata().map_err(io_err)?.len();
        let whole_pages = len - len % crate::page::os_page_bytes() as u64;
        run::advise_writeback_range(w.get_ref(), whole_pages);
        run::fadvise_dontneed(w.get_ref(), 0, whole_pages);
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
        let leaf_of = |j: usize| (j * run.num_leaves / n_read) as u32;
        let mut ahead = 0;
        for j in 0..n_read {
            while ahead < n_read && ahead < j + SAMPLE_PREFETCH_LEAVES {
                run.prefetch_range(run.leaf_range(leaf_of(ahead)));
                ahead += 1;
            }
            let leaf_id = leaf_of(j);
            run.read_leaf(leaf_id, &mut buf)?;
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
    use crate::lsm::page_sink::RunMedium;
    use crate::lsm::leaf::LeafLayout;
    use crate::lsm::node_ref::NodeRef;
    use crate::lsm::build::build_run;
    use crate::lsm::sample_tree::SampleTree;
    use tempfile::TempDir;

    fn descend(run: &LsmRun, q: &[f64]) -> u32 {
        let mut node = NodeRef::id(run.root);
        while node.leaf().is_none() {
            let split = node.split(run);
            node = split.children(q[split.dim], 1.0, 0.0)[0].0;
        }
        node.leaf().unwrap()
    }

    fn leaf_pages(run: &LsmRun) -> Vec<Vec<u8>> {
        (0..run.num_leaves as u32)
            .map(|leaf| {
                let mut buf = vec![0u8; run.layout.page_bytes];
                run.read_leaf(leaf, &mut buf).unwrap();
                buf
            })
            .collect()
    }

    #[test]
    fn memory_run_matches_disk_run_and_persists_on_demand() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(2, 1);
        let batch = uniform_batch(3, 5_000);
        let inv_scale = [1.0, 1.0];
        let disk = build_run(dir.path(), 1, layout, &batch, &[], &inv_scale, RunMedium::Disk).unwrap();
        let mem = build_run(dir.path(), 2, layout, &batch, &[], &inv_scale, RunMedium::Memory).unwrap();
        assert!(mem.is_in_memory() && !disk.is_in_memory());
        assert!(!mem.path_leaves.exists() && !mem.path_nodes.exists());
        assert!(mem.memory_page_bytes() >= mem.num_leaves * layout.page_bytes);
        assert_eq!(
            (mem.num_nodes, mem.num_leaves, mem.root, mem.block_bytes),
            (disk.num_nodes, disk.num_leaves, disk.root, disk.block_bytes)
        );
        assert_eq!(leaf_pages(&mem), leaf_pages(&disk));
        let queries = uniform_batch(4, 200);
        let routes = |run: &LsmRun| -> Vec<u32> {
            (0..queries.len()).map(|i| descend(run, queries.x_row(i))).collect()
        };
        assert_eq!(routes(&mem), routes(&disk));
        let mut stream = mem.leaf_stream().unwrap();
        let mut buf = vec![0u8; layout.page_bytes];
        stream.next_leaf(&mem, &mut buf).unwrap();
        assert_eq!(buf, leaf_pages(&disk)[0]);
        mem.delete_files();
        let mut persisted = mem;
        persisted.persist_to_disk().unwrap();
        assert!(!persisted.is_in_memory() && persisted.path_leaves.exists());
        assert_eq!(std::fs::read(&persisted.path_leaves).unwrap(), std::fs::read(&disk.path_leaves).unwrap());
        assert_eq!(leaf_pages(&persisted), leaf_pages(&disk));
        assert_eq!(routes(&persisted), routes(&disk));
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
            .map(|(g, b)| build_run(dir.path(), g as u64, layout, b, &[], &inv_scale, RunMedium::Disk).unwrap())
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
