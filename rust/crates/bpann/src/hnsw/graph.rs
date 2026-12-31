use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::lists::Lists;
use super::visited::Visited;
use crate::distance::ScaledMetric;
use crate::mmap_store::MmapColumnStore;
use crate::ordered::OrderedFloat;

type Near = (OrderedFloat<f64>, u32);

#[derive(Debug, Clone, Copy)]
pub(super) struct GraphParams {
    pub links: usize,
    pub build_width: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Space<'a> {
    pub train_x: &'a MmapColumnStore,
    pub metric: &'a ScaledMetric,
}

impl<'a> Space<'a> {
    fn row(&self, row: u32) -> &'a [f64] {
        self.train_x.mmap_row_slice(row as usize).expect("the graph links stored rows only")
    }

    fn within(&self, query: &[f64], row: u32, limit: f64) -> Option<f64> {
        self.metric.sq_dist_within(query, self.row(row), limit)
    }

    fn near(&self, query: &[f64], row: u32) -> Near {
        (OrderedFloat(self.metric.sq_dist(query, self.row(row))), row)
    }
}

pub(super) struct Scratch {
    visited: Visited,
    open: BinaryHeap<Reverse<Near>>,
    found: BinaryHeap<Near>,
    fresh: Vec<u32>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        Self { visited: Visited::new(), open: BinaryHeap::new(), found: BinaryHeap::new(), fresh: Vec::new() }
    }

    pub(super) fn found(&self) -> impl Iterator<Item = (f64, u32)> + '_ {
        self.found.iter().map(|&(dist, row)| (dist.0, row))
    }

    fn start_at(&mut self, starts: &[Near]) {
        self.visited.clear();
        self.open.clear();
        self.found.clear();
        for &near in starts {
            if self.visited.insert(near.1) {
                self.open.push(Reverse(near));
                self.found.push(near);
            }
        }
    }

    fn limit(&self, width: usize) -> f64 {
        match self.found.peek() {
            Some(worst) if self.found.len() >= width => worst.0 .0,
            _ => f64::INFINITY,
        }
    }

    fn offer(&mut self, near: Near, width: usize) {
        self.open.push(Reverse(near));
        self.found.push(near);
        if self.found.len() > width {
            self.found.pop();
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    row: u32,
    level: usize,
}

pub(super) struct Graph {
    params: GraphParams,
    base: Lists,
    upper: Lists,
    entry: Option<Entry>,
}

pub(super) fn level_of(row: usize, links: usize) -> usize {
    let mut z = (row as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let uniform = (z as f64 + 1.0) / 2f64.powi(64);
    (-uniform.ln() / (links as f64).ln()) as usize
}

impl Graph {
    pub(super) fn new(params: GraphParams) -> Self {
        Self { params, base: Lists::new(2 * params.links), upper: Lists::new(params.links), entry: None }
    }

    pub(super) fn num_rows(&self) -> usize {
        self.base.len()
    }

    #[cfg(test)]
    pub(super) fn unlink_all(&mut self) {
        (0..self.base.len()).for_each(|row| self.base.set(row, &[]));
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.base.memory_bytes() + self.upper.memory_bytes()
    }

    pub(super) fn memory_bytes_for(&self, num_rows: usize) -> usize {
        let levels = |row| level_of(row, self.params.links);
        let upper = self.upper.len() + (self.num_rows()..num_rows).map(levels).sum::<usize>();
        let base = self.base.memory_bytes_for(num_rows.max(self.num_rows()));
        base.saturating_add(self.upper.memory_bytes_for(upper))
    }

    fn list_of(&self, row: u32, level: usize) -> (&Lists, usize) {
        match level {
            0 => (&self.base, row as usize),
            _ => (&self.upper, self.base.tag(row as usize) as usize + level - 1),
        }
    }

    fn list_mut(&mut self, row: u32, level: usize) -> (&mut Lists, usize) {
        let at = self.list_of(row, level).1;
        match level {
            0 => (&mut self.base, at),
            _ => (&mut self.upper, at),
        }
    }

    #[inline]
    fn links(&self, row: u32, level: usize) -> &[u32] {
        let (lists, at) = self.list_of(row, level);
        lists.get(at)
    }

    pub(super) fn search(&self, space: Space, query: &[f64], width: usize, scratch: &mut Scratch) {
        let Some(entry) = self.entry else {
            scratch.start_at(&[]);
            return;
        };
        let start = self.descend(space, query, space.near(query, entry.row), entry.level, 0);
        self.explore(space, query, 0, width, &[start], scratch);
    }

    fn descend(&self, space: Space, query: &[f64], start: Near, from: usize, to: usize) -> Near {
        let mut best = start;
        for level in (to + 1..=from).rev() {
            loop {
                let better = self.links(best.1, level).iter().map(|&row| space.near(query, row)).min();
                match better {
                    Some(near) if near.0 < best.0 => best = near,
                    _ => break,
                }
            }
        }
        best
    }

    fn explore(&self, space: Space, query: &[f64], level: usize, width: usize, starts: &[Near], scratch: &mut Scratch) {
        scratch.start_at(starts);
        while let Some(Reverse(near)) = scratch.open.pop() {
            if near.0 .0 > scratch.limit(width) {
                break;
            }
            let mut fresh = std::mem::take(&mut scratch.fresh);
            fresh.clear();
            fresh.extend(self.links(near.1, level).iter().filter(|&&row| scratch.visited.insert(row)));
            for &row in &fresh {
                prefetch(space.row(row));
            }
            for &row in &fresh {
                if let Some(dist) = space.within(query, row, scratch.limit(width)) {
                    scratch.offer((OrderedFloat(dist), row), width);
                }
            }
            scratch.fresh = fresh;
        }
    }

    pub(super) fn copies(&self, row: u32) -> impl Iterator<Item = u32> + '_ {
        std::iter::successors(self.base.next_copy(row as usize), |&copy| self.base.next_copy(copy as usize))
    }

    pub(super) fn insert_next(&mut self, space: Space, scratch: &mut Scratch) {
        let (row, level) = (self.num_rows() as u32, level_of(self.num_rows(), self.params.links));
        let near = self.near_at_levels(space, row, level, scratch);
        self.base.push(self.upper.len() as u32);
        let nearest = near.first().and_then(|(_, near)| near.first());
        if let Some(&(_, same)) = nearest.filter(|&&(_, other)| space.row(other) == space.row(row)) {
            self.base.add_copy(same as usize, row as usize);
            return;
        }
        (0..level).for_each(|_| self.upper.push(row));
        for (at, near) in near {
            self.link(space, row, at, &near);
        }
        if self.entry.is_none_or(|entry| level > entry.level) {
            self.entry = Some(Entry { row, level });
        }
    }

    fn near_at_levels(&self, space: Space, row: u32, level: usize, scratch: &mut Scratch) -> Vec<(usize, Vec<Near>)> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        let query = space.row(row);
        let mut starts = vec![self.descend(space, query, space.near(query, entry.row), entry.level, level)];
        let mut near = Vec::new();
        for at in (0..=level.min(entry.level)).rev() {
            self.explore(space, query, at, self.params.build_width, &starts, scratch);
            starts.clear();
            starts.extend(scratch.found.drain());
            starts.sort_unstable();
            near.push((at, starts.clone()));
        }
        near.reverse();
        near
    }

    fn link(&mut self, space: Space, row: u32, level: usize, near: &[Near]) {
        let chosen = spread_out(space, near, self.params.links);
        let (lists, at) = self.list_mut(row, level);
        lists.set(at, &chosen);
        for other in chosen {
            let (lists, at) = self.list_mut(other, level);
            if !lists.append_if_room(at, row) {
                let kept = replaced_links(space, other, lists.get(at), row);
                lists.set(at, &kept);
            }
        }
    }
}

fn replaced_links(space: Space, row: u32, links: &[u32], added: u32) -> Vec<u32> {
    let x = space.row(row);
    let mut near: Vec<Near> = links.iter().chain([&added]).map(|&other| space.near(x, other)).collect();
    near.sort_unstable();
    spread_out(space, &near, links.len())
}

fn spread_out(space: Space, near: &[Near], at_most: usize) -> Vec<u32> {
    let mut kept: Vec<u32> = Vec::with_capacity(at_most);
    for &(dist, row) in near {
        if kept.len() == at_most {
            break;
        }
        let x = space.row(row);
        let covered = kept.iter().any(|&other| space.within(x, other, dist.0).is_some_and(|d| d < dist.0));
        if !covered {
            kept.push(row);
        }
    }
    kept
}

#[inline]
fn prefetch(values: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    for line in values.chunks(8).take(PREFETCHED_LINES) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = values;
}

#[cfg(target_arch = "x86_64")]
const PREFETCHED_LINES: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tenth_of_the_rows_reach_each_next_level() {
        let n = 100_000;
        let levels: Vec<usize> = (0..n).map(|row| level_of(row, 10)).collect();
        for level in 1..=3 {
            let share = levels.iter().filter(|&&l| l >= level).count() as f64 / n as f64;
            assert!((share * 10f64.powi(level as i32) - 1.0).abs() < 0.3, "level {level}: {share}");
        }
        assert!(levels.iter().all(|&l| l < 20));
    }

    #[test]
    fn every_link_joins_two_rows_of_its_level_once_and_none_joins_a_row_to_itself() {
        let (n, d, params) = (1_200, 3, GraphParams { links: 3, build_width: 10 });
        let mut train_x = MmapColumnStore::in_memory(d).unwrap();
        train_x.mmap_append(&crate::test_rows::uniform(n, d, 5).view()).unwrap();
        let metric = ScaledMetric::unscaled(d);
        let (mut graph, mut scratch) = (Graph::new(params), Scratch::new());
        for _ in 0..n {
            graph.insert_next(Space { train_x: &train_x, metric: &metric }, &mut scratch);
        }
        let level = |row: u32| level_of(row as usize, params.links);
        let top = (0..n as u32).map(level).max().unwrap();
        assert_eq!((graph.entry.unwrap().level, level(graph.entry.unwrap().row)), (top, top));
        for row in 0..n as u32 {
            for at in 0..=level(row) {
                let mut links = graph.links(row, at).to_vec();
                assert!(!links.is_empty() || at == top, "row {row} has no links at level {at}");
                assert!(links.iter().all(|&other| other != row && level(other) >= at), "row {row} level {at}");
                let len = links.len();
                links.sort_unstable();
                links.dedup();
                assert_eq!(links.len(), len, "row {row} level {at}");
            }
        }
    }
}
