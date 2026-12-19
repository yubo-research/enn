use std::path::PathBuf;

use diskann::graph::{config, search::Knn, DiskANNIndex};
use diskann::neighbor::{BackInserter, Neighbor};
use diskann::provider::DefaultContext;
use diskann_vector::distance::Metric;

use super::files::GraphFiles;
use super::pq::{configured_code_bytes, PqCodebook, PQ_DEFAULT_CODE_BYTES};
use super::provider::{GraphProvider, START_POINT};
use super::strategy::GraphStrategy;
use crate::distance::ScaledMetric;
use crate::error::{io_err, io_err_at, BpannError};
use crate::lsm::query::SearchWithYResult;
use crate::mmap_store::MmapColumnStore;
use crate::store_file::bpann_write_json;

use super::rescore::search_rescored;

pub const DISKANN_INDEX_DIR: &str = "diskann";
const META_FILE: &str = "graph.json";
const META_FORMAT: &str = "ennbo_diskann_graph_v1";
const PQ_TRAIN_AT_NODES: [usize; 3] = [10_000, 100_000, 1_000_000];
const PQ_SAMPLE_ROWS: usize = 20_000;
const PQ_SAMPLE_BYTES: usize = 16 << 20;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiskAnnParams {
    pub pruned_degree: usize,
    pub l_build: usize,
    pub l_search: usize,
    pub alpha: f32,
    pub pq_code_bytes: usize,
}

pub const DISKANN_DEFAULT_PARAMS: DiskAnnParams = DiskAnnParams {
    pruned_degree: 64,
    l_build: 100,
    l_search: 100,
    alpha: 1.2,
    pq_code_bytes: PQ_DEFAULT_CODE_BYTES,
};

#[derive(serde::Serialize, serde::Deserialize)]
struct GraphMeta {
    format: String,
    num_dim: usize,
    nodes: usize,
    max_degree: usize,
}

pub struct DiskAnnIndex {
    dir: PathBuf,
    num_dim: usize,
    params: DiskAnnParams,
    index: DiskANNIndex<GraphProvider>,
    runtime: tokio::runtime::Runtime,
}

fn graph_err(e: impl std::fmt::Display) -> BpannError {
    BpannError::InvalidParameter(format!("diskann: {e}"))
}

pub(super) fn build_index(
    dir: &std::path::Path,
    num_dim: usize,
    params: DiskAnnParams,
    nodes: usize,
) -> Result<DiskANNIndex<GraphProvider>, BpannError> {
    let max_degree = config::MaxDegree::default_slack();
    let mut builder = config::Builder::new(
        params.pruned_degree,
        max_degree,
        params.l_build,
        Metric::L2.into(),
    );
    builder.alpha(params.alpha);
    let cfg = builder.build().map_err(graph_err)?;
    let files = GraphFiles::open(dir, num_dim, cfg.max_degree().get(), nodes)?;
    Ok(DiskANNIndex::new(cfg, GraphProvider::new(files), None))
}

fn read_meta(dir: &std::path::Path, num_dim: usize) -> Option<GraphMeta> {
    let text = std::fs::read_to_string(dir.join(META_FILE)).ok()?;
    let meta: GraphMeta = serde_json::from_str(&text).ok()?;
    (meta.format == META_FORMAT && meta.num_dim == num_dim).then_some(meta)
}

impl DiskAnnIndex {
    pub fn open(dir: PathBuf, num_dim: usize, stored_rows: usize) -> Result<Self, BpannError> {
        let params = DiskAnnParams {
            pq_code_bytes: configured_code_bytes(num_dim),
            ..DISKANN_DEFAULT_PARAMS
        };
        let nodes = match read_meta(&dir, num_dim) {
            Some(meta) if meta.nodes <= stored_rows + 1 => meta.nodes,
            _ => {
                remove_dir(&dir)?;
                0
            }
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .map_err(io_err)?;
        let index = build_index(&dir, num_dim, params, nodes)?;
        Ok(Self {
            dir,
            num_dim,
            params,
            index,
            runtime,
        })
    }

    pub fn params(&self) -> DiskAnnParams {
        self.params
    }

    pub fn indexed_rows(&self) -> usize {
        self.index.provider().read().len.saturating_sub(1)
    }

    pub fn reset(&mut self) -> Result<(), BpannError> {
        remove_dir(&self.dir)?;
        self.index = build_index(&self.dir, self.num_dim, self.params, 0)?;
        Ok(())
    }

    pub fn sync_from_stores(
        &mut self,
        train_x: &MmapColumnStore,
        end: usize,
    ) -> Result<(), BpannError> {
        let mut v = vec![0.0f32; self.num_dim];
        for row in self.indexed_rows()..end {
            let x = train_x.mmap_row_slice(row)?;
            for (dst, &src) in v.iter_mut().zip(x) {
                *dst = src as f32;
            }
            let nodes = self.index.provider().read().len;
            if nodes == 0 {
                self.index.provider().write().push(&v)?;
            }
            if PQ_TRAIN_AT_NODES.contains(&nodes) && self.params.pq_code_bytes > 0 {
                self.train_pq(train_x, row)?;
            }
            let id = (row + 1) as u32;
            let fut = self
                .index
                .insert(&GraphStrategy, &DefaultContext, &id, v.as_slice());
            self.runtime.block_on(fut).map_err(graph_err)?;
        }
        Ok(())
    }

    fn train_pq(&mut self, train_x: &MmapColumnStore, rows: usize) -> Result<(), BpannError> {
        let max_samples = PQ_SAMPLE_ROWS
            .min(PQ_SAMPLE_BYTES / (4 * self.num_dim))
            .max(1);
        let step = rows.div_ceil(max_samples).max(1);
        let samples: Vec<Vec<f32>> = (0..rows)
            .step_by(step)
            .map(|r| {
                train_x
                    .mmap_row_slice(r)
                    .map(|x| x.iter().map(|&a| a as f32).collect())
            })
            .collect::<Result<_, _>>()?;
        let codebook = PqCodebook::train(self.num_dim, self.params.pq_code_bytes, &samples);
        self.index.provider().write().install_codebook(codebook)
    }

    pub fn has_codebook(&self) -> bool {
        self.index.provider().read().codebook.is_some()
    }

    pub fn candidates(&self, query: &[f64], count: usize) -> Result<Vec<usize>, BpannError> {
        if self.indexed_rows() == 0 || count == 0 {
            return Ok(Vec::new());
        }
        let q: Vec<f32> = query.iter().map(|&x| x as f32).collect();
        let l = self.params.l_search.max(count);
        let params = Knn::new(l, None).map_err(graph_err)?;
        let mut out = vec![Neighbor::<u32>::default(); count];
        let mut sink = BackInserter::new(out.as_mut_slice());
        let fut = self.index.search(
            params,
            &GraphStrategy,
            &DefaultContext,
            q.as_slice(),
            &mut sink,
        );
        let stats = self.runtime.block_on(fut).map_err(graph_err)?;
        let found = (stats.result_count as usize).min(count);
        Ok(out[..found]
            .iter()
            .filter(|n| *n.id() != START_POINT)
            .map(|n| (*n.id() - 1) as usize)
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_trimmed(
        &self,
        train_x: &MmapColumnStore,
        train_y: &MmapColumnStore,
        queries: &ndarray::ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
        metric: &ScaledMetric,
    ) -> Result<SearchWithYResult, BpannError> {
        let floor = if self.has_codebook() {
            self.params.l_search
        } else {
            0
        };
        search_rescored(
            (self.indexed_rows(), floor),
            |q, count| self.candidates(q, count),
            (train_x, train_y),
            queries,
            search_k,
            exclude_nearest,
            metric,
        )
    }

    pub fn persist(&mut self) -> Result<(), BpannError> {
        let files = self.index.provider().read();
        files.flush()?;
        let meta = GraphMeta {
            format: META_FORMAT.to_string(),
            num_dim: self.num_dim,
            nodes: files.len,
            max_degree: files.max_degree,
        };
        bpann_write_json(&self.dir.join(META_FILE), &meta)
    }
}

fn remove_dir(dir: &std::path::Path) -> Result<(), BpannError> {
    match std::fs::remove_dir_all(dir) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io_err_at(dir, e)),
        _ => Ok(()),
    }
}
