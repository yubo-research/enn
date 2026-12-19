use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use diskann::graph::AdjacencyList;
use diskann::provider::{self, DefaultContext, NoopGuard};
use diskann::{ANNError, ANNResult};

use super::files::GraphFiles;

#[derive(Debug, thiserror::Error)]
pub enum GraphError {
    #[error("diskann graph: id {0} is out of range")]
    InvalidId(u32),
    #[error("diskann graph: expected id {expected}, got {got}")]
    OutOfOrder { expected: u32, got: u32 },
    #[error("diskann graph: vector has dim {got}, expected {expected}")]
    WrongDim { expected: usize, got: usize },
    #[error("diskann graph: {0}")]
    Storage(String),
}

diskann::always_escalate!(GraphError);
diskann::convert_error!(GraphError);

pub const START_POINT: u32 = 0;

pub struct GraphProvider {
    files: RwLock<GraphFiles>,
}

impl GraphProvider {
    pub(crate) fn new(files: GraphFiles) -> Self {
        Self {
            files: RwLock::new(files),
        }
    }

    pub(crate) fn read(&self) -> RwLockReadGuard<'_, GraphFiles> {
        self.files.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn write(&self) -> RwLockWriteGuard<'_, GraphFiles> {
        self.files.write().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn check_id(files: &GraphFiles, id: u32) -> Result<(), GraphError> {
        if (id as usize) < files.len {
            Ok(())
        } else {
            Err(GraphError::InvalidId(id))
        }
    }

    pub(crate) fn copy_neighbors(&self, id: u32, out: &mut AdjacencyList<u32>) -> ANNResult<()> {
        let files = self.read();
        Self::check_id(&files, id)?;
        out.clear();
        let len = files.len as u32;
        for &n in files.neighbors(id).iter().filter(|&&n| n < len) {
            out.push(n);
        }
        Ok(())
    }

    fn store_neighbors(&self, id: u32, neighbors: &[u32], append: bool) -> ANNResult<()> {
        let mut files = self.write();
        Self::check_id(&files, id)?;
        let mut list: Vec<u32> = if append {
            files.neighbors(id).to_vec()
        } else {
            Vec::with_capacity(neighbors.len())
        };
        for &n in neighbors {
            if !list.contains(&n) {
                list.push(n);
            }
        }
        if list.len() > files.max_degree {
            return Err(ANNError::message(format!(
                "diskann graph: {} neighbors exceed max degree {}",
                list.len(),
                files.max_degree
            )));
        }
        files.set_neighbors(id, &list);
        Ok(())
    }
}

impl provider::DataProvider for GraphProvider {
    type Context = DefaultContext;
    type InternalId = u32;
    type ExternalId = u32;
    type Error = GraphError;
    type Guard = NoopGuard<u32>;

    fn to_internal_id(&self, _context: &DefaultContext, gid: &u32) -> Result<u32, GraphError> {
        Self::check_id(&self.read(), *gid).map(|()| *gid)
    }
}

impl provider::SetElement<&[f32]> for GraphProvider {
    type SetError = GraphError;

    async fn set_element(
        &self,
        _context: &DefaultContext,
        id: &u32,
        element: &[f32],
    ) -> Result<NoopGuard<u32>, GraphError> {
        let mut files = self.write();
        if element.len() != files.dim {
            return Err(GraphError::WrongDim {
                expected: files.dim,
                got: element.len(),
            });
        }
        if *id as usize != files.len {
            return Err(GraphError::OutOfOrder {
                expected: files.len as u32,
                got: *id,
            });
        }
        let got = files
            .push(element)
            .map_err(|e| GraphError::Storage(e.to_string()))?;
        Ok(NoopGuard::new(got))
    }
}

impl provider::DefaultAccessor for GraphProvider {
    type Accessor<'a> = NeighborRef<'a>;

    fn default_accessor(&self) -> NeighborRef<'_> {
        NeighborRef { provider: self }
    }
}

#[derive(Clone, Copy)]
pub struct NeighborRef<'a> {
    pub(crate) provider: &'a GraphProvider,
}

impl provider::HasId for NeighborRef<'_> {
    type Id = u32;
}

impl provider::NeighborAccessor for NeighborRef<'_> {
    async fn get_neighbors(
        &mut self,
        id: u32,
        neighbors: &mut AdjacencyList<u32>,
    ) -> ANNResult<()> {
        self.provider.copy_neighbors(id, neighbors)
    }
}

impl provider::NeighborAccessorMut for NeighborRef<'_> {
    async fn set_neighbors(&mut self, id: u32, neighbors: &[u32]) -> ANNResult<()> {
        self.provider.store_neighbors(id, neighbors, false)
    }

    async fn append_vector(&mut self, id: u32, neighbors: &[u32]) -> ANNResult<()> {
        self.provider.store_neighbors(id, neighbors, true)
    }
}
