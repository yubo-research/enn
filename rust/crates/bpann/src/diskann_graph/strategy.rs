use std::future::Future;

use diskann::error::Infallible;
use diskann::graph::{glue, workingset, AdjacencyList};
use diskann::provider::{self, DefaultContext};
use diskann::utils::VectorRepr;
use diskann::ANNResult;
use diskann_vector::distance::Metric;
use diskann_vector::PreprocessedDistanceFunction;

use super::pq::table_distance;
use super::provider::{GraphError, GraphProvider, NeighborRef, START_POINT};

type WorkingSet = workingset::Map<u32, Box<[f32]>, workingset::map::Ref<[f32]>>;
type View<'a> = workingset::map::View<'a, u32, Box<[f32]>, workingset::map::Ref<[f32]>>;

pub struct SearchRef<'a> {
    provider: &'a GraphProvider,
    distance: <f32 as VectorRepr>::QueryDistance,
    table: Option<Vec<f32>>,
    neighbors: AdjacencyList<u32>,
}

impl<'a> SearchRef<'a> {
    fn new(provider: &'a GraphProvider, query: &[f32]) -> Result<Self, GraphError> {
        let files = provider.read();
        if query.len() != files.dim {
            return Err(GraphError::WrongDim {
                expected: files.dim,
                got: query.len(),
            });
        }
        let table = files.codebook.as_ref().map(|cb| cb.query_table(query));
        drop(files);
        Ok(Self {
            provider,
            distance: f32::query_distance(query, Metric::L2),
            table,
            neighbors: AdjacencyList::new(),
        })
    }

    fn distance_to(&self, id: u32) -> Result<f32, GraphError> {
        let files = self.provider.read();
        GraphProvider::check_id(&files, id)?;
        Ok(match self.table.as_deref() {
            Some(table) => table_distance(table, files.code(id)),
            None => self.distance.evaluate_similarity(files.vector(id)),
        })
    }
}

impl provider::HasId for SearchRef<'_> {
    type Id = u32;
}

impl glue::SearchAccessor for SearchRef<'_> {
    fn starting_points(&self) -> impl Future<Output = ANNResult<Vec<u32>>> + Send {
        std::future::ready(Ok(vec![START_POINT]))
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(u32, f32) + Send,
    {
        f(START_POINT, self.distance_to(START_POINT)?);
        Ok(())
    }

    async fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = u32> + Send,
        P: glue::HybridPredicate<u32> + Send + Sync,
        F: FnMut(u32, f32) + Send,
    {
        let mut neighbors = std::mem::take(&mut self.neighbors);
        for id in ids {
            self.provider.copy_neighbors(id, &mut neighbors)?;
            for &n in neighbors.iter().filter(|i| pred.eval_mut(i)) {
                on_neighbors(n, self.distance_to(n)?);
            }
        }
        self.neighbors = neighbors;
        Ok(())
    }
}

pub struct PruneRef<'a> {
    provider: &'a GraphProvider,
    distance: <f32 as VectorRepr>::Distance,
    set: WorkingSet,
}

impl provider::HasId for PruneRef<'_> {
    type Id = u32;
}

impl glue::PruneAccessor for PruneRef<'_> {
    type ElementRef<'a> = &'a [f32];
    type View<'a>
        = View<'a>
    where
        Self: 'a;
    type Distance<'a>
        = <f32 as VectorRepr>::Distance
    where
        Self: 'a;
    type Neighbors<'a>
        = NeighborRef<'a>
    where
        Self: 'a;

    async fn fill<Itr>(&mut self, itr: Itr) -> ANNResult<(Self::View<'_>, Self::Distance<'_>)>
    where
        Itr: ExactSizeIterator<Item = u32> + Clone + Send + Sync,
    {
        let provider = self.provider;
        let view = self.set.fill(itr, |i| {
            let files = provider.read();
            GraphProvider::check_id(&files, i)?;
            let v = match files.codebook.as_ref() {
                Some(cb) => cb.decode(files.code(i)),
                None => Box::from(files.vector(i)),
            };
            Ok::<_, GraphError>(Some(v))
        })?;
        Ok((view, self.distance))
    }

    fn neighbors(&mut self) -> NeighborRef<'_> {
        NeighborRef {
            provider: self.provider,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GraphStrategy;

impl<'a> glue::SearchStrategy<'a, GraphProvider, &'a [f32]> for GraphStrategy {
    type SearchAccessorError = GraphError;
    type SearchAccessor = SearchRef<'a>;

    fn search_accessor(
        &'a self,
        provider: &'a GraphProvider,
        _context: &'a DefaultContext,
        query: &'a [f32],
    ) -> Result<SearchRef<'a>, GraphError> {
        SearchRef::new(provider, query)
    }
}

impl<'a> glue::DefaultPostProcessor<'a, GraphProvider, &'a [f32]> for GraphStrategy {
    diskann::default_post_processor!(glue::Pipeline<glue::FilterStartPoints, glue::CopyIds>);
}

impl glue::PruneStrategy<GraphProvider> for GraphStrategy {
    type PruneAccessor<'a> = PruneRef<'a>;
    type PruneAccessorError = Infallible;

    fn prune_accessor<'a>(
        &'a self,
        provider: &'a GraphProvider,
        _context: &'a DefaultContext,
        capacity: usize,
    ) -> Result<PruneRef<'a>, Infallible> {
        let dim = provider.read().dim;
        Ok(PruneRef {
            provider,
            distance: f32::distance(Metric::L2, Some(dim)),
            set: workingset::map::Builder::new(workingset::map::Capacity::Default).build(capacity),
        })
    }
}

impl<'a> glue::InsertStrategy<'a, GraphProvider, &'a [f32]> for GraphStrategy {
    type SearchAccessor = SearchRef<'a>;
    type SearchAccessorError = GraphError;
    type PruneStrategy = Self;

    fn insert_search_accessor(
        &'a self,
        provider: &'a GraphProvider,
        _context: &'a DefaultContext,
        vector: &'a [f32],
    ) -> Result<SearchRef<'a>, GraphError> {
        SearchRef::new(provider, vector)
    }

    fn prune_strategy(&self) -> Self {
        *self
    }
}
