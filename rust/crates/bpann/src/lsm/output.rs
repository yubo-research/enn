use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::lsm::block_build::{self, BlockWriter};
use crate::lsm::coords::{self, coords_path};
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
    coords_writer: PageSink,
    num_leaves: u32,
    leaf_buf: Vec<u8>,
    block_buf: Vec<u8>,
    last_block_rows: usize,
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
            coords_writer: PageSink::create(&coords_path(path_leaves), medium, 64 * 1024)?,
            num_leaves: 0,
            leaf_buf: vec![0u8; layout.page_bytes],
            block_buf: vec![0u8; coords::block_bytes(&layout)],
            last_block_rows: 0,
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
        coords::fill_block(&self.layout, batch, indices, &mut self.block_buf);
        self.coords_writer.write_all(&self.block_buf)?;
        self.last_block_rows = indices.len();
        let id = self.num_leaves;
        self.num_leaves += 1;
        let stride = (LEAF_RELEASE_BYTES / self.layout.page_bytes).max(1) as u32;
        if self.num_leaves.is_multiple_of(stride) {
            let leaves = self.num_leaves as usize;
            release_written(&mut self.leaves_writer, leaves, stride as usize, self.layout.page_bytes)?;
            release_written(&mut self.coords_writer, leaves, stride as usize, self.block_buf.len())?;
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
        let leaves = finish_sink(self.leaves_writer, leaves_bytes)?;
        let pad = (self.layout.capacity - self.last_block_rows) * self.layout.num_dim * 8;
        let coords_bytes = (self.num_leaves as usize * self.block_buf.len()).saturating_sub(pad);
        let coords = finish_sink(trim_sink(self.coords_writer, coords_bytes)?, leaves_bytes)?;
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
                run::MemoryRunBytes { nodes, blocks, leaves, coords },
            )),
        }
    }
}

fn release_written(sink: &mut PageSink, items: usize, stride: usize, item_bytes: usize) -> Result<(), BpannError> {
    if let Some(w) = sink.file_mut() {
        w.flush().map_err(io_err)?;
        let f = w.get_ref();
        run::advise_writeback(f);
        if items * item_bytes > run::COLD_RUN_BYTES {
            run::fadvise_dontneed(f, 0, ((items - stride) * item_bytes) as u64);
        }
    }
    Ok(())
}

fn trim_sink(sink: PageSink, bytes: usize) -> Result<PageSink, BpannError> {
    Ok(match sink {
        PageSink::File(mut w) => {
            w.flush().map_err(io_err)?;
            w.get_ref().set_len(bytes as u64).map_err(io_err)?;
            PageSink::File(w)
        }
        PageSink::Memory(mut v) => {
            v.truncate(bytes);
            v.shrink_to_fit();
            PageSink::Memory(v)
        }
    })
}

fn finish_sink(sink: PageSink, leaves_bytes: usize) -> Result<Vec<u8>, BpannError> {
    match sink {
        PageSink::File(mut w) => {
            w.flush().map_err(io_err)?;
            if leaves_bytes > run::COLD_RUN_BYTES {
                if let Ok(f) = w.into_inner() {
                    run::advise_writeback(&f);
                    run::fadvise_dontneed(&f, 0, 0);
                }
            }
            Ok(Vec::new())
        }
        PageSink::Memory(v) => Ok(v),
    }
}
