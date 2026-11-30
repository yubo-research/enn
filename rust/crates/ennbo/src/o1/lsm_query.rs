use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::disk_index::O1Occupancy;
use super::forest_query::Scored;
use super::lsm::LsmIndex;
use super::lsm_key::{box_dist2, metric_factor, wbox_dist2};
use super::lsm_codes::{CodeLayout, PAGE};
use super::lsm_window::Windows;
use super::lsm_run::{block_row, FANOUT};
use super::profile::QueryProfile;
use super::row_fetch::weighted_dist2;
use super::row_order::Rows;
use crate::error::ENNError;

#[derive(Clone, Copy)]
pub(crate) struct Cand {
    pub lb: f64,
    pub run: u32,
    pub level: u32,
    pub idx: u32,
}

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.lb.total_cmp(&o.lb)
    }
}

const ROW: u32 = u32::MAX;

struct Scan {
    scanned: usize,
    block: Vec<u8>,
    seen: HashSet<(u32, u32)>,
    x: Vec<f64>,
    pages: HashMap<(usize, usize), Vec<u8>>,
    ub: TopK,
    cwin: Windows,
    bwin: Windows,
}

fn offer_est(est: &mut Vec<(f64, u32, u32)>, need: usize, e: (f64, u32, u32)) {
    if est.len() < need {
        est.push(e);
    } else if let Some(at) = (0..est.len()).max_by(|&a, &b| est[a].0.total_cmp(&est[b].0)).filter(|&at| e.0 < est[at].0) {
        est[at] = e;
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Hit(pub f64, pub u32);
impl Eq for Hit {}
impl PartialOrd for Hit {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Hit {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

pub(crate) struct TopK {
    pub need: usize,
    pub heap: BinaryHeap<Hit>,
}

impl TopK {
    pub(crate) fn offer(&mut self, d: f64, id: u32) {
        if self.heap.len() < self.need {
            self.heap.push(Hit(d, id));
        } else if self.heap.peek().is_some_and(|h| d < h.0) {
            self.heap.pop();
            self.heap.push(Hit(d, id));
        }
    }

    pub(crate) fn sorted(self) -> Vec<(f64, u32)> {
        let mut out: Vec<(f64, u32)> = self.heap.into_iter().map(|h| (h.0, h.1)).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out
    }

    pub(crate) fn bound(&self) -> f64 {
        match self.heap.len() < self.need {
            true => f64::INFINITY,
            false => self.heap.peek().map_or(f64::INFINITY, |h| h.0),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct QueryIo {
    pub blocks: u64,
    pub nodes: u64,
    pub reads: u64,
}

pub(crate) fn profiled((exact, io): (Vec<(f64, u32)>, QueryIo), prof: &QueryProfile) -> Scored {
    prof.count_visits(io.nodes, io.blocks, io.reads);
    Scored { exact, coded: Vec::new(), rerank: 0 }
}

impl LsmIndex {
    fn span_of(&self, r: usize, b: usize) -> (usize, usize) {
        let lo = b - b % self.span;
        (lo, (lo + self.span).min(self.shape.blocks(self.runs[r].meta.rows)))
    }

    pub(crate) fn scored(&self, query: &[f64], rows: Rows<'_>, weights: &[f64], need: usize) -> Result<(Vec<(f64, u32)>, QueryIo), ENNError> {
        let mut top = TopK { need: need.max(1), heap: BinaryHeap::new() };
        for i in self.meta.flushed as usize..rows.nrows() {
            let x = rows.fetch(i, false)?;
            top.offer(weighted_dist2(query, &x, weights), i as u32);
        }
        let io = self.search_runs(query, weights, &mut top)?;
        Ok((top.sorted(), io))
    }

    fn box_lb(&self, zq: &[f64], cr: f64, query: &[f64], weights: &[f64], bx: &[f64]) -> f64 {
        match self.keying.raw {
            true => (1.0 - 1e-9) * wbox_dist2(query, bx, weights),
            false => cr * box_dist2(zq, bx),
        }
    }

    fn search_runs(&self, query: &[f64], weights: &[f64], top: &mut TopK) -> Result<QueryIo, ENNError> {
        let (m, d) = (self.shape.m, self.shape.d);
        let mut zq = vec![0.0; self.runs.len() * m];
        let mut cr = vec![0.0; self.runs.len()];
        let mut heap = BinaryHeap::new();
        let mut bx = vec![0.0; 2 * self.shape.bm];
        for (r, run) in self.runs.iter().enumerate() {
            let z = &mut zq[r * m..(r + 1) * m];
            self.keying.proj.project(query, &run.meta.frame.scale, z);
            cr[r] = metric_factor(&run.meta.frame.scale, weights) * (1.0 - 1e-9);
            let level = run.levels.len() - 1;
            for idx in 0..run.levels[level].1 {
                run.bx(&self.shape, level, idx, &mut bx);
                let lb = self.box_lb(z, cr[r], query, weights, &bx);
                heap.push(Reverse(Cand { lb, run: r as u32, level: level as u32, idx: idx as u32 }));
            }
        }
        let mut io = QueryIo::default();
        let mut ranked = false;
        let mut st = Scan { scanned: 0, block: Vec::new(), seen: HashSet::new(), x: vec![0.0; d], pages: HashMap::new(), ub: TopK { need: top.need, heap: BinaryHeap::new() }, cwin: Windows::new(self.code_win), bwin: Windows::new(self.block_win) };
        while let Some(Reverse(c)) = heap.pop() {
            if c.lb >= top.bound() {
                break;
            }
            let (r, run) = (c.run as usize, &self.runs[c.run as usize]);
            if c.level == ROW {
                self.read_full(r, c.idx as usize, query, weights, top, &mut st, &mut io)?;
                continue;
            }
            let near = self.near_enough(c.lb, top.bound().min(st.ub.bound()));
            if near || st.scanned >= self.max_rows && (top.bound().is_finite() || !st.pages.is_empty()) {
                if st.pages.is_empty() {
                    break;
                }
                if !ranked {
                    self.rerank(query, weights, top, &mut st, &mut io)?;
                    ranked = true;
                }
                continue;
            }
            if c.level == 0 {
                match run.codes() {
                    Some(&(ref f, lay)) => {
                        if let Some(lb) = self.code_leaf(r, c.idx as usize, (f, lay), query, weights, &mut st, &mut io)? {
                            if lb < top.bound().min(st.ub.bound()) {
                                heap.push(Reverse(Cand { lb, run: c.run, level: ROW, idx: c.idx }));
                            }
                        }
                    }
                    None => self.read_span(r, c.idx as usize, query, weights, top, &mut st, &mut io)?,
                }
                continue;
            }
            io.nodes += 1;
            let child = c.level as usize - 1;
            let lo = c.idx as usize * FANOUT;
            let hi = (lo + FANOUT).min(run.levels[child].1);
            for idx in lo..hi {
                run.bx(&self.shape, child, idx, &mut bx);
                let lb = self.box_lb(&zq[r * m..(r + 1) * m], cr[r], query, weights, &bx);
                if lb < top.bound().min(st.ub.bound()) {
                    heap.push(Reverse(Cand { lb, run: c.run, level: child as u32, idx: idx as u32 }));
                }
            }
        }
        Ok(io)
    }
}

impl LsmIndex {
    fn rerank(&self, query: &[f64], weights: &[f64], top: &mut TopK, st: &mut Scan, io: &mut QueryIo) -> Result<(), ENNError> {
        let need = top.need;
        let mut keys: Vec<(usize, usize)> = st.pages.keys().copied().collect();
        keys.sort_unstable();
        let mut est = Vec::with_capacity(need);
        for (r, p) in keys {
            let (run, buf) = (&self.runs[r], &st.pages[&(r, p)]);
            let Some(&(_, lay)) = run.codes() else { continue };
            for b in (p * lay.lpp..(p + 1) * lay.lpp).filter(|&b| b < self.shape.blocks(run.meta.rows)) {
                lay.estimate_rows(&buf[lay.slot(b)], run.rows_in(&self.shape, b), query, weights, &mut |e| offer_est(&mut est, need, (e, r as u32, b as u32)));
            }
        }
        let mut picks: Vec<(u32, u32)> = est.into_iter().map(|e| (e.1, e.2)).collect();
        picks.sort_unstable();
        picks.dedup();
        for (r, b) in picks {
            self.read_full(r as usize, b as usize, query, weights, top, st, io)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_span(&self, r: usize, b: usize, query: &[f64], weights: &[f64], top: &mut TopK, st: &mut Scan, io: &mut QueryIo) -> Result<(), ENNError> {
        if !st.seen.insert((r as u32, b as u32)) {
            return Ok(());
        }
        let (lo, hi) = self.span_of(r, b);
        (lo..hi).for_each(|b| {
            st.seen.insert((r as u32, b as u32));
        });
        self.score_blocks(r, (lo, hi), query, weights, top, st, io)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_full(&self, r: usize, b: usize, query: &[f64], weights: &[f64], top: &mut TopK, st: &mut Scan, io: &mut QueryIo) -> Result<(), ENNError> {
        match st.seen.insert((r as u32, b as u32)) {
            true => self.score_blocks(r, (b, b + 1), query, weights, top, st, io),
            false => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn score_blocks(&self, r: usize, (lo, hi): (usize, usize), query: &[f64], weights: &[f64], top: &mut TopK, st: &mut Scan, io: &mut QueryIo) -> Result<(), ENNError> {
        let run = &self.runs[r];
        let (n, fresh) = match hi - lo == 1 && st.bwin.w > 1 {
            true => {
                let (buf, fresh) = st.bwin.take(run.file(), (r, lo), self.shape.blocks(run.meta.rows), self.shape.block)?;
                st.block = buf;
                (run.rows_in(&self.shape, lo), fresh)
            }
            false => (run.read_blocks(&self.shape, lo, hi, &mut st.block)?, true),
        };
        for i in 0..n {
            let at = (i / self.shape.per) * self.shape.block;
            let id = block_row(&self.shape, &st.block[at..], i % self.shape.per, &mut st.x);
            top.offer(weighted_dist2(query, &st.x, weights), id);
        }
        st.scanned += n;
        io.blocks += (hi - lo) as u64;
        io.reads += u64::from(fresh);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn code_leaf(&self, r: usize, b: usize, (f, lay): (&std::fs::File, CodeLayout), query: &[f64], weights: &[f64], st: &mut Scan, io: &mut QueryIo) -> Result<Option<f64>, ENNError> {
        if st.seen.contains(&(r as u32, b as u32)) {
            return Ok(None);
        }
        let p = lay.page_of(b);
        if let std::collections::hash_map::Entry::Vacant(e) = st.pages.entry((r, p)) {
            let pages = self.shape.blocks(self.runs[r].meta.rows).div_ceil(lay.lpp);
            let (buf, fresh) = st.cwin.take(f, (r, p), pages, PAGE)?;
            e.insert(buf);
            st.scanned += self.shape.per;
            io.blocks += 1;
            io.reads += u64::from(fresh);
        }
        let rec = &st.pages[&(r, p)][lay.slot(b)];
        let ub = &mut st.ub;
        let n = self.runs[r].rows_in(&self.shape, b);
        Ok(Some(lay.bound_rows(rec, n, query, weights, &mut |u| ub.offer(u, 0))))
    }
}

impl LsmIndex {
    pub(crate) fn scored_at(&self, query: &[f64], prof: &QueryProfile, rows: Rows<'_>, weights: &[f64], need: usize) -> Result<Scored, ENNError> {
        Ok(profiled(self.scored(query, rows, weights, need)?, prof))
    }

    pub(crate) fn candidate_ids(&self, query: &[f64], rows: Rows<'_>) -> Result<Vec<u32>, ENNError> {
        let w: Vec<f64> = self.meta.frame.scale.iter().map(|s| 1.0 / (s * s)).collect();
        let (hits, _) = self.scored(query, rows, &w, 32)?;
        let mut ids: Vec<u32> = hits.into_iter().map(|h| h.1).collect();
        ids.sort_unstable();
        Ok(ids)
    }

    pub(crate) fn occupancy(&self) -> O1Occupancy {
        O1Occupancy {
            num_rows: self.n,
            reachable_rows: self.n,
            disk_nodes: self.blocks(),
            node_bytes: self.shape.block,
            splits: self.meta.stats.merges,
            rebuilt_rows: self.meta.stats.merged_rows,
            max_rebuild_rows: self.meta.stats.max_merge_rows,
            ..O1Occupancy::default()
        }
    }
}
