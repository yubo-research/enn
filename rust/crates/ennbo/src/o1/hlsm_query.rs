use std::collections::{BinaryHeap, HashMap};
use std::hash::BuildHasherDefault;

use super::disk_index::O1Occupancy;
use super::forest_query::Scored;
use super::hlsm::HlsmIndex;
use super::cache_shard::MixHasher;
use super::hlsm_hash::{byte_lut, byte_score, lut_score};
use super::hlsm_io::par_map;
use super::hlsm_run::{entry_hash, entry_id, ENTRY_HEAD};
use super::lsm_key::metric_factor;
use super::lsm_query::{profiled, QueryIo, TopK};
use super::profile::QueryProfile;
use super::row_fetch::weighted_dist2;
use super::row_order::Rows;
use crate::error::ENNError;

const READ_BYTES: usize = 1 << 20;
const BYTE_LUT_BYTES: usize = 8 << 20;

struct Plan {
    zq: Vec<f64>,
    cr: Vec<f64>,
    reads: Vec<(usize, usize, usize)>,
}

struct Luts {
    coord: Vec<Option<Vec<f64>>>,
    byte: Vec<Option<Vec<f64>>>,
    byte_bytes: usize,
}

impl Luts {
    fn new(books: usize) -> Self {
        Self { coord: vec![None; books], byte: vec![None; books], byte_bytes: 0 }
    }

    fn score(&mut self, index: &HlsmIndex, id: u32, query: &[f64], weights: &[f64], code: &[u8]) -> f64 {
        let (b, d) = (index.book_of(id), index.meta.d);
        if let Some(t) = &self.byte[b] {
            return byte_score(t, code);
        }
        let coord = self.coord[b].get_or_insert_with(|| index.books[b].lut_lb(query, weights));
        let size = 8 * 256 * code.len();
        if self.byte_bytes + size > BYTE_LUT_BYTES {
            return lut_score(coord, code, d);
        }
        self.byte_bytes += size;
        byte_score(self.byte[b].insert(byte_lut(coord, d)), code)
    }
}

impl HlsmIndex {
    fn plan(&self, query: &[f64], weights: &[f64]) -> Plan {
        let (k, nr) = (self.meta.k, self.runs.len());
        let mut zq = vec![0.0; nr * k];
        let mut cr = vec![0.0; nr];
        let step = (READ_BYTES / self.entry).max(1);
        let mut plan = Vec::new();
        for (r, run) in self.runs.iter().enumerate() {
            let key = self.hashes[run.meta.table].key(query, &run.frame, &mut zq[r * k..(r + 1) * k]);
            cr[r] = metric_factor(&run.frame.scale, weights) * (1.0 - 1e-9);
            let (lo, hi) = run.window(key, self.window, self.entry);
            plan.extend((lo..hi).step_by(step).map(|a| (r, a, (a + step).min(hi))));
        }
        Plan { zq, cr, reads: plan }
    }

    fn coded(&self, query: &[f64], weights: &[f64], keep: usize, io: &mut QueryIo) -> Result<Vec<(f64, u32)>, ENNError> {
        let k = self.meta.k;
        let Plan { zq, cr, reads: plan } = self.plan(query, weights);
        let mut luts = Luts::new(self.books.len());
        let mut top = TopK { need: keep.max(1), heap: BinaryHeap::new() };
        let mut slot: HashMap<u32, usize, BuildHasherDefault<MixHasher>> = HashMap::default();
        let mut out: Vec<(f64, f64, u32)> = Vec::new();
        let single = self.tables() <= 1;
        for group in plan.chunks(self.io.max(1)) {
            let bufs = par_map(group, self.io, |&(r, lo, hi)| {
                let mut b = Vec::new();
                self.runs[r].read(lo, hi, self.entry, &mut b).map(|_| b)
            });
            for (&(r, lo, hi), buf) in group.iter().zip(bufs) {
                let (buf, run) = (buf?, &self.runs[r]);
                let (t, zr) = (run.meta.table, &zq[r * k..(r + 1) * k]);
                io.reads += 1;
                io.blocks += ((hi - lo) * self.entry).div_ceil(4096) as u64;
                for e in buf.chunks_exact(self.entry) {
                    let id = entry_id(e);
                    if single {
                        let c = luts.score(self, id, query, weights, &e[ENTRY_HEAD..]);
                        io.nodes += 1;
                        if c < top.bound() {
                            top.offer(c.max(cr[r] * self.hashes[t].proj_lb2(zr, entry_hash(e), &run.frame)), id);
                        }
                        continue;
                    }
                    let hb = cr[r] * self.hashes[t].proj_lb2(zr, entry_hash(e), &run.frame);
                    if let Some(&i) = slot.get(&id) {
                        out[i].1 = out[i].1.max(hb);
                        continue;
                    }
                    slot.insert(id, out.len());
                    out.push((luts.score(self, id, query, weights, &e[ENTRY_HEAD..]), hb, id));
                }
            }
        }
        if single {
            return Ok(top.sorted());
        }
        io.nodes += out.len() as u64;
        Ok(out.into_iter().map(|(c, h, id)| (c.max(h), id)).collect())
    }

    pub(crate) fn scored(&self, query: &[f64], rows: Rows<'_>, weights: &[f64], need: usize) -> Result<(Vec<(f64, u32)>, QueryIo), ENNError> {
        let mut top = TopK { need: need.max(1), heap: BinaryHeap::new() };
        for i in self.meta.flushed as usize..rows.nrows() {
            let x = rows.fetch(i, false)?;
            top.offer(weighted_dist2(query, &x, weights), i as u32);
        }
        let mut io = QueryIo::default();
        let mut cands = self.coded(query, weights, self.rerank.max(need), &mut io)?;
        let take = self.rerank.max(need).min(cands.len());
        if take < cands.len() {
            cands.select_nth_unstable_by(take, |a, b| a.0.total_cmp(&b.0));
            cands.truncate(take);
        }
        let exact = par_map(&cands, self.io, |&(_, id)| rows.pread(id as usize).map(|x| (weighted_dist2(query, &x, weights), id)));
        for hit in exact {
            let (dist, id) = hit?;
            top.offer(dist, id);
        }
        Ok((top.sorted(), io))
    }

    pub(crate) fn scored_at(&self, query: &[f64], prof: &QueryProfile, rows: Rows<'_>, weights: &[f64], need: usize) -> Result<Scored, ENNError> {
        Ok(profiled(self.scored(query, rows, weights, need)?, prof))
    }

    pub(crate) fn candidate_ids(&self, query: &[f64], rows: Rows<'_>) -> Result<Vec<u32>, ENNError> {
        let w: Vec<f64> = self.meta.target.iter().map(|s| 1.0 / (s * s)).collect();
        let (hits, _) = self.scored(query, rows, &w, 32)?;
        let mut ids: Vec<u32> = hits.into_iter().map(|h| h.1).collect();
        ids.sort_unstable();
        Ok(ids)
    }

    pub(crate) fn occupancy(&self) -> O1Occupancy {
        O1Occupancy {
            num_rows: self.n,
            reachable_rows: self.n,
            disk_nodes: self.runs.len(),
            node_bytes: self.entry,
            splits: self.meta.stats.merges,
            rebuilt_rows: self.meta.stats.merged_rows,
            max_rebuild_rows: self.meta.stats.max_merge_rows,
            ..O1Occupancy::default()
        }
    }
}
