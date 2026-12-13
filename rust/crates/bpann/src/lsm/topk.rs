use std::collections::BinaryHeap;

use crate::ordered::OrderedFloat;

const POOL_PRUNE_SLACK: usize = 64;

pub const DIST_REL_TOL: f64 = 1e-3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub dist: f64,
    pub lb: f64,
    pub ub: f64,
}

impl Bounds {
    #[inline]
    pub fn exact(dist: f64) -> Self {
        Self {
            dist,
            lb: dist,
            ub: dist,
        }
    }

    #[inline]
    pub fn quantised(dist: f64, err: f64) -> Self {
        if err <= 0.0 {
            return Self::exact(dist);
        }
        let s = dist.max(0.0).sqrt();
        let lo = (s - err).max(0.0);
        let hi = s + err;
        Self {
            dist,
            lb: lo * lo,
            ub: hi * hi,
        }
    }

    #[inline]
    pub fn admit_limit(limit: f64, err: f64) -> f64 {
        if err <= 0.0 {
            return limit;
        }
        let r = limit.sqrt() + err;
        r * r
    }

    #[inline]
    fn uncertain(&self) -> bool {
        self.lb < self.ub
    }
}

#[derive(Clone, Debug)]
enum InlineY {
    Empty,
    One(f64),
    Many(Box<[f64]>),
}

impl InlineY {
    #[inline]
    fn from_slice(y: &[f64]) -> Self {
        match y {
            [] => Self::Empty,
            [v] => Self::One(*v),
            _ => Self::Many(y.into()),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Empty => &[],
            Self::One(v) => std::slice::from_ref(v),
            Self::Many(b) => b,
        }
    }

    #[inline]
    fn into_vec(self) -> Vec<f64> {
        match self {
            Self::Empty => Vec::new(),
            Self::One(v) => vec![v],
            Self::Many(b) => b.into_vec(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TopKItem {
    pub ub: OrderedFloat<f64>,
    pub row_id: u32,
    pub dist: f64,
    pub lb: f64,
    y: InlineY,
}

impl TopKItem {
    #[inline]
    fn new(row_id: u32, b: Bounds, y: &[f64]) -> Self {
        Self {
            ub: OrderedFloat(b.ub),
            row_id,
            dist: b.dist,
            lb: b.lb,
            y: InlineY::from_slice(y),
        }
    }

    #[inline]
    pub fn y_slice(&self) -> &[f64] {
        self.y.as_slice()
    }

    fn settle(&mut self, exact: f64) {
        self.dist = exact;
        self.lb = exact;
        self.ub = OrderedFloat(exact);
    }
}

fn sort_by_dist(items: &mut [TopKItem]) {
    items.sort_by(|a, b| {
        OrderedFloat(a.dist)
            .cmp(&OrderedFloat(b.dist))
            .then_with(|| a.row_id.cmp(&b.row_id))
    });
}

fn settle_overlapping_neighbours<E>(
    items: &mut [TopKItem],
    rescore: &mut impl FnMut(u32) -> Result<f64, E>,
) -> Result<(), E> {
    loop {
        sort_by_dist(items);
        let pair = (1..items.len()).find(|&i| {
            let (a, b) = (&items[i - 1], &items[i]);
            (a.lb < a.ub.0 || b.lb < b.ub.0) && a.ub.0 > b.lb
        });
        let Some(i) = pair else {
            return Ok(());
        };
        for j in [i - 1, i] {
            if items[j].lb < items[j].ub.0 {
                let exact = rescore(items[j].row_id)?;
                items[j].settle(exact);
            }
        }
    }
}

impl PartialEq for TopKItem {
    fn eq(&self, other: &Self) -> bool {
        self.ub == other.ub && self.row_id == other.row_id
    }
}
impl Eq for TopKItem {}

impl PartialOrd for TopKItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ub.cmp(&other.ub).then_with(|| self.row_id.cmp(&other.row_id))
    }
}

pub struct TopK {
    pub k: usize,
    heap: BinaryHeap<TopKItem>,
    pool: Vec<TopKItem>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
            pool: Vec::new(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.heap.len() >= self.k
    }

    #[inline]
    pub fn limit(&self) -> f64 {
        if self.heap.len() < self.k {
            f64::INFINITY
        } else {
            self.heap.peek().map_or(f64::INFINITY, |p| p.ub.0)
        }
    }

    pub fn num_pooled(&self) -> usize {
        self.pool.len()
    }

    #[inline]
    pub fn offer(&mut self, row_id: u32, dist: f64, y: &[f64]) {
        self.offer_bounded(row_id, Bounds::exact(dist), y);
    }

    #[inline]
    pub fn offer_bounded(&mut self, row_id: u32, b: Bounds, y: &[f64]) {
        if b.lb > self.limit() || self.contains(row_id) {
            return;
        }
        self.insert_checked(row_id, b, y);
    }

    #[inline]
    pub fn offer_bounded_unique(&mut self, row_id: u32, b: Bounds, y: &[f64]) {
        if b.lb > self.limit() {
            return;
        }
        self.insert_checked(row_id, b, y);
    }

    #[inline]
    fn insert_checked(&mut self, row_id: u32, b: Bounds, y: &[f64]) {
        if self.heap.len() < self.k {
            self.heap.push(TopKItem::new(row_id, b, y));
            return;
        }
        let key = (OrderedFloat(b.ub), row_id);
        let beats_worst = self
            .heap
            .peek()
            .is_some_and(|worst| key < (worst.ub, worst.row_id));
        if !beats_worst {
            if b.uncertain() {
                self.park(TopKItem::new(row_id, b, y));
            }
            return;
        }
        let evicted = self.heap.peek_mut().map(|mut worst| {
            let old = std::mem::replace(&mut *worst, TopKItem::new(row_id, b, y));
            drop(worst);
            old
        });
        if let Some(old) = evicted.filter(|o| o.lb < o.ub.0) {
            self.park(old);
        }
    }

    fn park(&mut self, item: TopKItem) {
        let limit = self.limit();
        if item.lb > limit {
            return;
        }
        self.pool.push(item);
        if self.pool.len() > 4 * self.k + POOL_PRUNE_SLACK {
            self.pool.retain(|p| p.lb <= limit);
        }
    }

    fn contains(&self, row_id: u32) -> bool {
        self.heap.iter().any(|it| it.row_id == row_id)
    }

    pub fn rescore_candidates(&self, out: &mut Vec<u32>) {
        let t = self.limit();
        let pooled = self.pool.iter().filter(|p| p.lb <= t);
        let min_lb = pooled.clone().map(|p| p.lb).reduce(f64::min);
        out.extend(pooled.map(|p| p.row_id));
        out.extend(
            self.heap
                .iter()
                .filter(|h| min_lb.is_some_and(|m| h.ub.0 >= m) || h.ub.0 - h.lb > DIST_REL_TOL * h.lb)
                .map(|h| h.row_id),
        );
        out.extend(
            self.heap
                .iter()
                .filter(|h| h.lb < h.ub.0 && self.heap.iter().any(|o| o.row_id != h.row_id && o.lb < h.ub.0 && h.lb < o.ub.0))
                .map(|h| h.row_id),
        );
    }

    pub fn resolve_items<E>(
        self,
        mut rescore: impl FnMut(u32) -> Result<f64, E>,
    ) -> Result<Vec<TopKItem>, E> {
        let t = self.limit();
        let k = self.k;
        let mut items = self.heap.into_vec();
        if !self.pool.is_empty() {
            let mut pool: Vec<TopKItem> = self
                .pool
                .into_iter()
                .filter(|p| p.lb <= t && !items.iter().any(|h| h.row_id == p.row_id))
                .collect();
            pool.sort_by_key(|p| p.row_id);
            pool.dedup_by_key(|p| p.row_id);
            if let Some(min_lb) = pool.iter().map(|p| p.lb).reduce(f64::min) {
                for it in items.iter_mut().filter(|h| h.ub.0 >= min_lb) {
                    it.settle(rescore(it.row_id)?);
                }
                for p in &mut pool {
                    p.settle(rescore(p.row_id)?);
                }
                items.extend(pool);
                sort_by_dist(&mut items);
                items.truncate(k);
            }
        }
        for it in items.iter_mut().filter(|it| it.ub.0 - it.lb > DIST_REL_TOL * it.lb) {
            it.settle(rescore(it.row_id)?);
        }
        settle_overlapping_neighbours(&mut items, &mut rescore)?;
        Ok(items)
    }

    pub fn resolve<E>(
        self,
        rescore: impl FnMut(u32) -> Result<f64, E>,
    ) -> Result<Vec<(u32, f64, Vec<f64>)>, E> {
        let items = self.resolve_items(rescore)?;
        Ok(items.into_iter().map(|it| (it.row_id, it.dist, it.y.into_vec())).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::{Bounds, TopK};

    fn no_rescore(_: u32) -> Result<f64, ()> {
        Err(())
    }

    #[test]
    fn exact_offers_never_pool_and_resolve_without_rescoring() {
        let mut top = TopK::new(2);
        for (row, d) in [(5u32, 3.0), (1, 1.0), (7, 2.0), (2, 2.0), (9, 0.5)] {
            top.offer(row, d, &[f64::from(row)]);
        }
        assert_eq!(top.num_pooled(), 0);
        let out = top.resolve(no_rescore).unwrap();
        assert_eq!(out, vec![(9, 0.5, vec![9.0]), (1, 1.0, vec![1.0])]);
    }

    #[test]
    fn overlapping_bounds_are_rescored_and_the_true_nearest_wins() {
        let truth = |row: u32| -> Result<f64, ()> { Ok([0.0, 0.9, 0.2, 0.5][row as usize]) };
        let mut top = TopK::new(1);
        top.offer_bounded(1, Bounds::quantised(0.04, 0.5), &[]);
        top.offer_bounded(2, Bounds::quantised(0.30, 0.5), &[]);
        top.offer_bounded(3, Bounds::exact(0.5), &[]);
        assert!(top.num_pooled() >= 1);
        let out = top.resolve(truth).unwrap();
        assert_eq!(out, vec![(2, 0.2, vec![])]);
    }

    #[test]
    fn rows_certainly_inside_keep_their_quantised_distance() {
        let mut calls = Vec::new();
        let mut top = TopK::new(2);
        top.offer_bounded(1, Bounds::quantised(0.01, 1e-7), &[]);
        top.offer_bounded(2, Bounds::quantised(1.0, 0.5), &[]);
        top.offer_bounded(3, Bounds::quantised(1.1, 0.5), &[]);
        let out = top
            .resolve(|row| {
                calls.push(row);
                Ok::<f64, ()>(f64::from(row))
            })
            .unwrap();
        calls.sort_unstable();
        assert_eq!(calls, vec![2, 3]);
        assert_eq!(out, vec![(1, 0.01, vec![]), (2, 2.0, vec![])]);
    }

    #[test]
    fn rescore_candidates_cover_every_row_that_resolve_rescores() {
        for (k, offers) in [
            (1, vec![(1u32, 0.04, 0.5), (2, 0.30, 0.5), (3, 0.5, 0.0)]),
            (2, vec![(1, 0.01, 1e-7), (2, 1.0, 0.5), (3, 1.1, 0.5)]),
            (2, vec![(4, 1.0, 0.0), (5, 2.0, 0.0), (6, 3.0, 0.0)]),
        ] {
            let mut top = TopK::new(k);
            for &(row, d, err) in &offers {
                top.offer_bounded(row, Bounds::quantised(d, err), &[]);
            }
            let mut listed = Vec::new();
            top.rescore_candidates(&mut listed);
            let mut called = Vec::new();
            top.resolve(|row| {
                called.push(row);
                Ok::<f64, ()>(f64::from(row) / 10.0)
            })
            .unwrap();
            assert!(called.iter().all(|r| listed.contains(r)), "called {called:?} listed {listed:?}");
        }
    }

    #[test]
    fn neighbours_whose_bounds_overlap_are_returned_in_exact_order() {
        let truth = |row: u32| Ok::<f64, ()>(if row == 1 { 1.0002 } else { 1.0001 });
        let mut top = TopK::new(2);
        top.offer_bounded(1, Bounds::quantised(1.0000, 1e-4), &[]);
        top.offer_bounded(2, Bounds::quantised(1.0003, 1e-4), &[]);
        let mut listed = Vec::new();
        top.rescore_candidates(&mut listed);
        listed.sort_unstable();
        assert_eq!(listed, vec![1, 2], "both near-tied rows are prefetched");
        let out = top.resolve(truth).unwrap();
        assert_eq!(out, vec![(2, 1.0001, vec![]), (1, 1.0002, vec![])], "exact order, not quantised order");
    }

    #[test]
    fn bounds_contain_the_estimate_and_widen_with_error() {
        let b = Bounds::quantised(4.0, 0.5);
        assert!((b.lb - 2.25).abs() < 1e-12 && (b.ub - 6.25).abs() < 1e-12);
        assert_eq!(Bounds::quantised(0.01, 1.0).lb, 0.0);
        assert_eq!(Bounds::quantised(3.0, 0.0), Bounds::exact(3.0));
        assert!((Bounds::admit_limit(4.0, 0.5) - 6.25).abs() < 1e-12);
        assert_eq!(Bounds::admit_limit(4.0, 0.0), 4.0);
    }
}
