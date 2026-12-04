use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::BpannError;
pub(crate) use crate::lsm::page_sink::RunMedium;
use crate::lsm::leaf::{unpack_leaf, RowBatch};
use crate::lsm::run::{self, io_err, LsmRun};

pub(crate) const SAMPLE_CAP: usize = 4_096;
pub(crate) const IO_BUF_BYTES: usize = 32 * 1024;
const SAMPLE_PREFETCH_LEAVES: usize = 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LeafFill {
    Median,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeLayout {
    Banded,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunFormat {
    pub(crate) medium: RunMedium,
    pub(crate) fill: LeafFill,
    pub(crate) nodes: NodeLayout,
}

#[cfg(test)]
impl RunFormat {
    pub(crate) const DISK_MEDIAN: Self = Self {
        medium: RunMedium::Disk,
        fill: LeafFill::Median,
        nodes: NodeLayout::Banded,
    };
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
        let len = w.get_ref().metadata().map_err(io_err)?.len();
        let whole_pages = len - len % run::WRITEBACK_PAGE;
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
    use crate::lsm::leaf::LeafLayout;
    use crate::lsm::output::OutputWriter;
    use crate::lsm::run::{KdNode, LEAF_BIT};
    use crate::lsm::build::build_run;
    use crate::lsm::sample_tree::SampleTree;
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
        let opened = out.into_run(0, root).unwrap();
        assert_eq!(opened.num_nodes, (1usize << height) - 1);
        assert_eq!(run::node_band(root), 2);
        let bottom = (1usize << height) - (1usize << (height - run::BAND_LEVELS));
        let band0 = std::fs::metadata(&pn).unwrap().len() as usize;
        assert_eq!(band0, bottom * run::NODE_BYTES);
        assert!(run::band_path(&pn, 2).exists() && !run::band_path(&pn, 3).exists());
        let mut leaves = 0;
        check_subtree(&opened, root, height, &mut leaves);
        assert_eq!(leaves, next_leaf);
        opened.delete_files();
        assert!(!run::band_path(&pn, 1).exists() && !pn.exists());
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
    fn memory_run_matches_disk_run_writes_no_file_and_persists() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(2, 1);
        let batch = uniform_batch(3, 5_000);
        let inv_scale = [1.0, 1.0];
        let disk = build_run(dir.path(), 1, layout, &batch, &[], &inv_scale, RunFormat::DISK_MEDIAN).unwrap();
        let mem = build_run(dir.path(), 2, layout, &batch, &[], &inv_scale, RunFormat { medium: RunMedium::Memory, fill: LeafFill::Median, nodes: NodeLayout::Banded }).unwrap();
        assert!(mem.is_in_memory() && !disk.is_in_memory());
        assert!(!mem.path_leaves.exists() && !mem.path_nodes.exists());
        assert!(mem.memory_page_bytes() >= mem.num_leaves * layout.page_bytes);
        assert_eq!((mem.num_nodes, mem.num_leaves, mem.root), (disk.num_nodes, disk.num_leaves, disk.root));
        assert_eq!(leaf_pages(&mem), leaf_pages(&disk));
        for id in 0..mem.num_nodes as u32 {
            let (a, b) = (mem.node(id), disk.node(id));
            assert_eq!((a.split_val, a.left, a.right, a.dim), (b.split_val, b.left, b.right, b.dim));
        }
        let mut stream = mem.leaf_stream().unwrap();
        let mut buf = vec![0u8; layout.page_bytes];
        stream.next_leaf(&mem, &mut buf).unwrap();
        assert_eq!(buf, leaf_pages(&disk)[0]);
        mem.delete_files();
        let mut persisted = mem;
        persisted.persist_to_disk().unwrap();
        assert!(!persisted.is_in_memory() && persisted.path_leaves.exists());
        assert_eq!(leaf_pages(&persisted), leaf_pages(&disk));
        assert_eq!(persisted.node(persisted.root).split_val, disk.node(disk.root).split_val);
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
            .map(|(g, b)| build_run(dir.path(), g as u64, layout, b, &[], &inv_scale, RunFormat::DISK_MEDIAN).unwrap())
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
