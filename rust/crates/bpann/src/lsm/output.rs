use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::block_build::{self, BlockWriter};
use crate::lsm::leaf::{pack_leaf_into_bbox, LeafLayout, RowBatch};
use crate::lsm::page_sink::{PageSink, RunMedium};
use crate::lsm::run::{self, io_err, KdNode, LsmRun, LEAF_BIT};

const LEAF_RELEASE_BYTES: usize = 4 << 20;

pub(crate) struct OutputWriter {
    pub(crate) layout: LeafLayout,
    medium: RunMedium,
    path_nodes: PathBuf,
    path_leaves: PathBuf,
    nodes_writer: PageSink,
    num_nodes: u32,
    blocks: BlockWriter,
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
        Self::with_medium(path_nodes, path_leaves, layout, RunMedium::Disk)
    }

    pub(crate) fn with_medium(
        path_nodes: &Path,
        path_leaves: &Path,
        layout: LeafLayout,
        medium: RunMedium,
    ) -> Result<Self, BpannError> {
        Ok(Self {
            layout,
            medium,
            path_nodes: path_nodes.to_path_buf(),
            path_leaves: path_leaves.to_path_buf(),
            nodes_writer: PageSink::create(path_nodes, medium, 32 * 1024)?,
            num_nodes: 0,
            blocks: BlockWriter::create(path_nodes, medium, layout.num_dim)?,
            leaves_writer: PageSink::create(path_leaves, medium, 32 * 1024)?,
            num_leaves: 0,
            leaf_buf: vec![0u8; layout.page_bytes],
            bbox_min: vec![f64::INFINITY; layout.num_dim],
            bbox_max: vec![f64::NEG_INFINITY; layout.num_dim],
        })
    }

    pub(crate) fn is_in_memory(&self) -> bool {
        self.medium == RunMedium::Memory
    }

    pub(crate) fn num_leaves(&self) -> u64 {
        u64::from(self.num_leaves)
    }

    pub(crate) fn path_nodes(&self) -> &Path {
        &self.path_nodes
    }

    pub(crate) fn split_point(&self, n: usize) -> usize {
        crate::lsm::leaf::full_leaf_split(n, self.layout.capacity)
    }

    pub(crate) fn emit_leaf(&mut self, batch: &RowBatch, indices: &[usize]) -> Result<u32, BpannError> {
        pack_leaf_into_bbox(&self.layout, batch, indices, &mut self.leaf_buf, &mut self.bbox_min, &mut self.bbox_max);
        self.leaves_writer.write_all(&self.leaf_buf)?;
        let id = self.num_leaves;
        self.num_leaves += 1;
        let page_bytes = self.layout.page_bytes;
        let stride = (LEAF_RELEASE_BYTES / page_bytes).max(1) as u32;
        if self.num_leaves.is_multiple_of(stride) {
            let num_leaves = self.num_leaves;
            if let Some(w) = self.leaves_writer.file_mut() {
                w.flush().map_err(io_err)?;
                let f = w.get_ref();
                run::advise_writeback(f);
                let written = (num_leaves as usize) * page_bytes;
                if written > run::COLD_RUN_BYTES {
                    let release_end = ((num_leaves - stride) as u64) * (page_bytes as u64);
                    run::fadvise_dontneed(f, 0, release_end);
                }
            }
        }
        Ok(id | LEAF_BIT)
    }

    pub(crate) fn push_node(&mut self, mut node: KdNode) -> Result<u32, BpannError> {
        let num_dim = self.layout.num_dim;
        let bw = &mut self.blocks;
        let (left, right) = (bw.take(node.left), bw.take(node.right));
        match block_build::join(&node, left, right, num_dim) {
            Ok(b) => return bw.hold(b),
            Err((left, right)) => {
                node.left = bw.place(left)?;
                node.right = bw.place(right)?;
            }
        }
        self.nodes_writer.write_all(&node.to_bytes())?;
        let id = self.num_nodes;
        self.num_nodes += 1;
        Ok(id)
    }

    pub(crate) fn into_run(self, num_rows: usize, root: u32) -> Result<LsmRun, BpannError> {
        let mut bw = self.blocks;
        let s = bw.take(root);
        let root = bw.place(s)?;
        debug_assert!(bw.pending.is_empty() && bw.flushed.is_empty());
        let (block_bytes, blocks) = (bw.len, bw.sink.into_bytes()?);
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
        let nodes = self.nodes_writer.into_bytes()?;
        let shape = run::RunShape {
            num_rows,
            num_nodes: self.num_nodes as usize,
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
                nodes,
                blocks,
                leaves,
            )),
        }
    }
}
