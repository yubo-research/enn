use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::block_build::{self, BlockWriter};
use crate::lsm::bucket_io::{LeafFill, NodeLayout, RunFormat};
use crate::lsm::leaf::{pack_leaf_into_bbox, LeafLayout, RowBatch};
use crate::lsm::page_sink::{PageSink, RunMedium};
use crate::lsm::run::{self, io_err, KdNode, LsmRun, LEAF_BIT};

pub(crate) struct OutputWriter {
    pub(crate) layout: LeafLayout,
    medium: RunMedium,
    fill: LeafFill,
    path_nodes: PathBuf,
    path_leaves: PathBuf,
    band_writers: Vec<PageSink>,
    band_counts: Vec<u32>,
    pending_heights: HashMap<u32, u32>,
    blocks: Option<BlockWriter>,
    leaves_writer: PageSink,
    num_leaves: u32,
    leaf_buf: Vec<u8>,
    bbox_min: Vec<f64>,
    bbox_max: Vec<f64>,
}

impl OutputWriter {
    #[cfg(test)]
    pub(crate) fn new(
        path_nodes: &Path,
        path_leaves: &Path,
        layout: LeafLayout,
    ) -> Result<Self, BpannError> {
        Self::with_format(path_nodes, path_leaves, layout, RunFormat::DISK_MEDIAN)
    }

    pub(crate) fn with_format(
        path_nodes: &Path,
        path_leaves: &Path,
        layout: LeafLayout,
        format: RunFormat,
    ) -> Result<Self, BpannError> {
        let medium = format.medium;
        if medium == RunMedium::Disk {
            run::remove_node_files(path_nodes);
        }
        Ok(Self {
            layout,
            medium,
            fill: format.fill,
            path_nodes: path_nodes.to_path_buf(),
            path_leaves: path_leaves.to_path_buf(),
            band_writers: vec![PageSink::create(path_nodes, medium, 32 * 1024)?],
            band_counts: vec![0],
            pending_heights: HashMap::new(),
            blocks: match format.nodes {
                NodeLayout::Banded => None,
                NodeLayout::Blocked => Some(BlockWriter::create(path_nodes, medium, layout.num_dim)?),
            },
            leaves_writer: PageSink::create(path_leaves, medium, 32 * 1024)?,
            num_leaves: 0,
            leaf_buf: vec![0u8; layout.page_bytes],
            bbox_min: vec![f64::INFINITY; layout.num_dim],
            bbox_max: vec![f64::NEG_INFINITY; layout.num_dim],
        })
    }

    pub(crate) fn num_leaves(&self) -> u64 {
        u64::from(self.num_leaves)
    }

    pub(crate) fn path_nodes(&self) -> &Path {
        &self.path_nodes
    }

    pub(crate) fn split_point(&self, n: usize) -> usize {
        match self.fill {
            LeafFill::Median => n / 2,
            LeafFill::Full => crate::lsm::leaf::full_leaf_split(n, self.layout.capacity),
        }
    }

    pub(crate) fn emit_leaf(&mut self, batch: &RowBatch, indices: &[usize]) -> Result<u32, BpannError> {
        pack_leaf_into_bbox(&self.layout, batch, indices, &mut self.leaf_buf, &mut self.bbox_min, &mut self.bbox_max);
        self.leaves_writer.write_all(&self.leaf_buf)?;
        let id = self.num_leaves;
        self.num_leaves += 1;
        if self.num_leaves.is_multiple_of(1024) {
            let page_bytes = self.layout.page_bytes;
            let num_leaves = self.num_leaves;
            if let Some(w) = self.leaves_writer.file_mut() {
                w.flush().map_err(io_err)?;
                let f = w.get_ref();
                run::advise_writeback(f);
                let written = (num_leaves as usize) * page_bytes;
                if written > run::COLD_RUN_BYTES {
                    let release_end = ((num_leaves - 1024) as u64) * (page_bytes as u64);
                    run::fadvise_dontneed(f, 0, release_end);
                }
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

    fn band_writer(&mut self, band: usize) -> Result<&mut PageSink, BpannError> {
        while self.band_writers.len() <= band {
            let path = run::band_path(&self.path_nodes, self.band_writers.len());
            self.band_writers.push(PageSink::create(&path, self.medium, 8 * 1024)?);
            self.band_counts.push(0);
        }
        Ok(&mut self.band_writers[band])
    }

    pub(crate) fn push_node(&mut self, mut node: KdNode) -> Result<u32, BpannError> {
        let num_dim = self.layout.num_dim;
        if let Some(bw) = self.blocks.as_mut() {
            let (left, right) = (bw.take(node.left), bw.take(node.right));
            match block_build::join(&node, left, right, num_dim) {
                Ok(b) => return bw.hold(b),
                Err((left, right)) => {
                    node.left = bw.place(left)?;
                    node.right = bw.place(right)?;
                }
            }
        }
        self.write_node(node)
    }

    fn write_node(&mut self, node: KdNode) -> Result<u32, BpannError> {
        let height = 1 + self.take_height(node.left).max(self.take_height(node.right));
        let band = (((height - 1) / run::BAND_LEVELS) as usize).min(run::MAX_NODE_BAND);
        self.band_writer(band)?.write_all(&node.to_bytes())?;
        let id = run::band_node_id(band, self.band_counts[band]);
        self.band_counts[band] += 1;
        self.pending_heights.insert(id, height);
        Ok(id)
    }

    pub(crate) fn into_run(mut self, num_rows: usize, root: u32) -> Result<LsmRun, BpannError> {
        let (root, blocks) = match self.blocks.take() {
            Some(mut bw) => {
                let s = bw.take(root);
                let root = bw.place(s)?;
                debug_assert!(bw.pending.is_empty() && bw.flushed.is_empty());
                (root, Some((bw.len, bw.sink)))
            }
            None => (root, None),
        };
        let (block_bytes, blocks) = match blocks {
            Some((len, sink)) => (len, sink.into_bytes()?),
            None => (0, Vec::new()),
        };
        let leaves_bytes = (self.num_leaves as usize) * self.layout.page_bytes;
        let leaves = match self.leaves_writer {
            PageSink::File(mut w) => {
                w.flush().map_err(io_err)?;
                if leaves_bytes > run::COLD_RUN_BYTES {
                    if let Ok(f) = w.into_inner() {
                        run::advise_writeback(&f);
                        run::fadvise_dontneed(&f, 0, 0);
                    }
                }
                Vec::new()
            }
            PageSink::Memory(v) => v,
        };
        let mut bands = Vec::with_capacity(self.band_writers.len());
        for w in self.band_writers {
            bands.push(w.into_bytes()?);
        }
        let shape = run::RunShape {
            num_rows,
            num_nodes: self.band_counts.iter().map(|&c| c as usize).sum(),
            num_leaves: self.num_leaves as usize,
            block_bytes,
            root,
            bbox_min: self.bbox_min,
            bbox_max: self.bbox_max,
        };
        match self.medium {
            RunMedium::Disk => LsmRun::open_shape(self.path_nodes, self.path_leaves, self.layout, shape),
            RunMedium::Memory => Ok(LsmRun::in_memory(
                self.path_nodes,
                self.path_leaves,
                self.layout,
                shape,
                bands,
                blocks,
                leaves,
            )),
        }
    }
}
