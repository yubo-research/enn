use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use ndarray::{ArrayView1, ArrayView2};

use crate::distance::HeavyDims;
use crate::lsm::node_ref::NodeRef;
use crate::lsm::prefetch::prefetch_coalesced;
use crate::lsm::query_threads::{map_chunks, worthwhile_threads, ThreadLimit};
use crate::lsm::run::LsmRun;
use crate::lsm::topk::TopK;
use crate::ordered::OrderedFloat;

const ROUTE_QUERY_NS: usize = 3_000;

type RouteEntry = Reverse<(OrderedFloat<f64>, u16, u16, NodeRef)>;
const _: () = assert!(std::mem::size_of::<RouteEntry>() == 24);

#[derive(Default)]
struct FastHash(u64);

impl Hasher for FastHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastPageSet = HashSet<(u16, usize), BuildHasherDefault<FastHash>>;

#[inline]
pub(crate) fn copy_query_row<'a>(row: ArrayView1<'a, f64>, scratch: &'a mut [f64]) -> &'a [f64] {
    if let Some(s) = row.to_slice() {
        return s;
    }
    for (dst, &src) in scratch.iter_mut().zip(row.iter()) {
        *dst = src;
    }
    scratch
}

pub(crate) struct RouteCtx<'a, 'r, 'v> {
    pub(crate) runs: &'a [&'r LsmRun],
    pub(crate) queries: &'a ArrayView2<'v, f64>,
    pub(crate) inv_scale: &'a [f64],
    pub(crate) heavy: &'a HeavyDims,
}

pub(crate) struct Route {
    pub(crate) q_idx: u32,
    heap: BinaryHeap<RouteEntry>,
    pub(crate) collected: usize,
    pub(crate) wave_cap: usize,
    pub(crate) limit: usize,
    loaded: usize,
    large_left: usize,
    small_rows: usize,
    deferred: Vec<RouteEntry>,
    pub(crate) done: bool,
}

impl Route {
    fn new(
        runs: &[&LsmRun],
        order: &[usize],
        query: &[f64],
        inv_scale: &[f64],
        q_idx: u32,
        (limit, large_limit, small_rows): (usize, usize, usize),
    ) -> Self {
        let cap = if limit < usize::MAX {
            limit.saturating_mul(8).min(runs.len() * 4)
        } else {
            runs.len() * 4
        };
        let mut heap: BinaryHeap<RouteEntry> = BinaryHeap::with_capacity(cap.max(8));
        let mut zeros = 0usize;
        let mut loaded = order.len();
        for (rank, &r_idx) in order.iter().enumerate() {
            let run = runs[r_idx];
            if run.num_rows == 0 {
                continue;
            }
            let d = run.box_sq_dist(query, inv_scale);
            heap.push(Reverse((
                OrderedFloat(d),
                rank as u16,
                r_idx as u16,
                NodeRef::id(run.root),
            )));
            if d == 0.0 {
                zeros += 1;
                if limit < usize::MAX && zeros >= limit {
                    loaded = rank + 1;
                    break;
                }
            }
        }
        Self {
            q_idx,
            heap,
            collected: 0,
            wave_cap: limit,
            limit,
            loaded,
            large_left: large_limit,
            small_rows,
            deferred: Vec::new(),
            done: limit == 0,
        }
    }

    pub(crate) fn load_remaining(
        &mut self,
        ctx: &RouteCtx<'_, '_, '_>,
        order: &[usize],
        q_row: &mut [f64],
    ) {
        if self.loaded >= order.len() {
            return;
        }
        let q_slice = copy_query_row(ctx.queries.row(self.q_idx as usize), q_row);
        for (rank, &r_idx) in order.iter().enumerate().skip(self.loaded) {
            let run = ctx.runs[r_idx];
            if run.num_rows > 0 {
                let d = run.box_sq_dist(q_slice, ctx.inv_scale);
                self.heap.push(Reverse((
                    OrderedFloat(d),
                    rank as u16,
                    r_idx as u16,
                    NodeRef::id(run.root),
                )));
            }
        }
        self.loaded = order.len();
    }

    pub(crate) fn grant_large_leaves(&mut self, n: usize) {
        self.large_left = self.large_left.saturating_add(n);
        self.heap.extend(self.deferred.drain(..));
    }

    pub(crate) fn can_continue(&self) -> bool {
        !self.heap.is_empty()
    }

    pub(crate) fn can_beat(&self, dist_limit: f64) -> bool {
        self.heap
            .peek()
            .is_some_and(|Reverse((lb, ..))| lb.0 <= dist_limit)
    }

    fn next_node_page(&self, runs: &[&LsmRun]) -> Option<(u16, usize)> {
        let Reverse((_, _, r_idx, node)) = *self.heap.peek()?;
        let run = runs[r_idx as usize];
        if run.index_resident() {
            return None;
        }
        node.page().filter(|&page| !run.page_resident(page)).map(|page| (r_idx, page))
    }

    fn step(
        &mut self,
        ctx: &RouteCtx<'_, '_, '_>,
        dist_limit: f64,
        requests: &mut Vec<(u16, u32, u32)>,
    ) -> bool {
        let Some(Reverse((lb, rank, r_idx, mut node))) = self.heap.pop() else {
            return false;
        };
        if lb.0 > dist_limit {
            self.heap.clear();
            return false;
        }
        let run = ctx.runs[r_idx as usize];
        let large = run.num_rows > self.small_rows;
        if large && self.large_left == 0 {
            self.deferred.push(Reverse((lb, rank, r_idx, node)));
            return true;
        }
        let in_mem = run.index_resident();
        let cur_page = node.page();
        loop {
            if let Some(leaf) = node.leaf() {
                if large {
                    self.large_left = self.large_left.saturating_sub(1);
                }
                requests.push((r_idx, leaf, self.q_idx));
                self.collected += 1;
                return self.collected < self.wave_cap;
            }
            let split = node.split(run);
            let dim = split.dim;
            let [(near, _), (far, far_lb)] =
                split.children(ctx.queries[[self.q_idx as usize, dim]], ctx.inv_scale[dim], lb.0);
            let far_lb = if far_lb > lb.0 { far_lb } else { far_lb.next_up() };
            if far_lb <= dist_limit {
                self.heap.push(Reverse((OrderedFloat(far_lb), rank, r_idx, far)));
            }
            let stay = far_lb > lb.0 && (near.leaf().is_some() || in_mem || near.page() == cur_page);
            if stay {
                node = near;
                continue;
            }
            self.heap.push(Reverse((lb, rank, r_idx, near)));
            return true;
        }
    }
}

pub(crate) fn new_routes(
    ctx: &RouteCtx<'_, '_, '_>,
    order: &[usize],
    num_queries: usize,
    limits: (usize, usize, usize),
) -> Vec<Route> {
    let mut q_row = vec![0.0f64; ctx.queries.ncols()];
    (0..num_queries)
        .map(|q| {
            let q_slice = copy_query_row(ctx.queries.row(q), &mut q_row);
            Route::new(ctx.runs, order, q_slice, ctx.inv_scale, q as u32, limits)
        })
        .collect()
}
pub(crate) fn advance_routes(
    ctx: &RouteCtx<'_, '_, '_>,
    routes: &mut [Route],
    tops: &[TopK],
    requests: &mut Vec<(u16, u32, u32)>,
    limit: ThreadLimit,
) {
    let threads = if ctx.runs.iter().all(|r| r.index_resident()) {
        let active = routes.iter().filter(|r| !r.done).count();
        worthwhile_threads(active, ROUTE_QUERY_NS, limit)
    } else {
        1
    };
    if threads == 1 {
        advance_together(ctx, routes, tops, requests);
        return;
    }
    requests.extend(
        map_chunks(routes, threads, |_, chunk| {
            let mut found = Vec::new();
            advance_together(ctx, chunk, tops, &mut found);
            found
        })
        .into_iter()
        .flatten(),
    );
}

fn advance_together(
    ctx: &RouteCtx<'_, '_, '_>,
    routes: &mut [Route],
    tops: &[TopK],
    requests: &mut Vec<(u16, u32, u32)>,
) {
    let mut active: Vec<usize> = (0..routes.len()).filter(|&i| !routes[i].done).collect();
    let mut issued: FastPageSet = FastPageSet::default();
    let mut fresh = Vec::new();
    while !active.is_empty() {
        fresh.clear();
        for &i in &active {
            if let Some((r_idx, page)) = routes[i].next_node_page(ctx.runs) {
                if issued.insert((r_idx, page)) {
                    ctx.runs[r_idx as usize].note_node_pages_requested(1);
                    fresh.push((r_idx, LsmRun::node_page_range(page)));
                }
            }
        }
        if !fresh.is_empty() {
            prefetch_coalesced(ctx.runs, std::mem::take(&mut fresh));
        }
        active.retain(|&i| {
            let dist_limit = tops[routes[i].q_idx as usize].limit();
            let more = routes[i].step(ctx, dist_limit, requests);
            routes[i].done = !more;
            more
        });
    }
}
