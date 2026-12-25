use std::cmp::Reverse;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::s;

use crate::error::BpannError;
use crate::lsm::leaf_score::{score_decoded_leaf, LeafScratch};
use crate::lsm::page_range::PageRange;
use crate::lsm::prefetch::merge_adjacent;
use crate::lsm::search_ctx::{score_pending_l0, LsmSearchCtx};
use crate::lsm::query_threads::{map_chunks, worthwhile_threads};
use crate::lsm::route::{copy_query_row, RouteCtx};
use crate::lsm::run::LsmRun;
use crate::lsm::topk::TopK;

pub(super) const PREFETCH_WINDOW: usize = 64;
const LEAF_REQUEST_NS: usize = 2_000;

pub(super) type PageSpan = (u16, u32, usize, usize);

fn split_unique_pages(
    runs: &[&LsmRun],
    requests: &mut [(u16, u32, u32)],
) -> (Vec<PageSpan>, Vec<PageSpan>) {
    requests.sort_unstable_by_key(|&(r, l, q)| {
        (runs[r as usize].is_in_memory(), Reverse(runs[r as usize].num_rows), r, l, q)
    });
    let mut disk_pages = Vec::new();
    let mut mem_pages = Vec::new();
    let mut i = 0;
    while i < requests.len() {
        let (r, l, _) = requests[i];
        let start = i;
        while i < requests.len() && requests[i].0 == r && requests[i].1 == l {
            i += 1;
        }
        if runs[r as usize].is_in_memory() {
            mem_pages.push((r, l, start, i));
        } else {
            disk_pages.push((r, l, start, i));
        }
    }
    (disk_pages, mem_pages)
}
pub(super) struct LeafReadahead<'a> {
    runs: &'a [&'a LsmRun],
    pub(super) groups: Vec<(usize, u16, PageRange)>,
    pub(super) next: AtomicUsize,
}

impl<'a> LeafReadahead<'a> {
    pub(super) fn new(runs: &'a [&'a LsmRun], pages: &[PageSpan]) -> Self {
        let groups = merge_adjacent(pages.iter().map(|&(r, l, _, _)| (r, runs[r as usize].leaf_range(l))));
        Self { runs, groups, next: AtomicUsize::new(0) }
    }

    pub(super) fn reach(&self, page: usize) {
        loop {
            let next = self.next.load(Ordering::Relaxed);
            let Some(&(_, r, range)) = self.groups.get(next).filter(|g| g.0 < page + PREFETCH_WINDOW) else {
                return;
            };
            if self.next.compare_exchange(next, next + 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                self.runs[r as usize].prefetch_range(range);
            }
        }
    }
}

struct LeafWave<'a, 'r, 'v> {
    search: &'a LsmSearchCtx<'a>,
    route: &'a RouteCtx<'a, 'r, 'v>,
    requests: &'a [(u16, u32, u32)],
    disk_pages: Vec<PageSpan>,
    mem_pages: Vec<PageSpan>,
    ahead: LeafReadahead<'a>,
    with_l0: bool,
}

fn requests_of<'a>(page: &'a [(u16, u32, u32)], queries: &Range<usize>) -> &'a [(u16, u32, u32)] {
    let from = page.partition_point(|&(_, _, q)| (q as usize) < queries.start);
    let len = page[from..].partition_point(|&(_, _, q)| (q as usize) < queries.end);
    &page[from..from + len]
}

impl LeafWave<'_, '_, '_> {
    fn score_queries(&self, first_query: usize, tops: &mut [TopK]) -> Result<(), BpannError> {
        let (runs, queries) = (self.route.runs, self.route.queries);
        let mine = first_query..first_query + tops.len();
        if self.with_l0 {
            score_pending_l0(self.search, &queries.slice(s![mine.clone(), ..]), tops)?;
        }
        let max_page = runs.iter().map(|r| r.layout.page_bytes).max().unwrap_or(crate::page::FORMAT_PAGE_BYTES);
        let mut buf = vec![0u8; max_page];
        let mut q_row = vec![0.0f64; queries.ncols()];
        let mut scratch = LeafScratch::new(self.search.layout.num_dim, self.search.layout.num_metrics);
        let disk_pages = self.disk_pages.iter().enumerate().map(|(i, page)| (Some(i), page));
        for (disk_idx, &(r_idx, leaf_id, start, end)) in self.mem_pages.iter().map(|p| (None, p)).chain(disk_pages) {
            let reqs = requests_of(&self.requests[start..end], &mine);
            if reqs.is_empty() {
                continue;
            }
            if let Some(i) = disk_idx {
                self.ahead.reach(i);
            }
            let run = runs[r_idx as usize];
            let page = run.leaf_bytes(leaf_id, &mut buf)?;
            let (inv_scale, heavy) = (self.route.inv_scale, self.route.heavy);
            scratch.decode_header(&run.layout, page, inv_scale);
            for &(_, _, q) in reqs {
                let q_slice = copy_query_row(queries.row(q as usize), &mut q_row);
                let top = &mut tops[q as usize - first_query];
                score_decoded_leaf(&run.layout, &mut scratch, page, q_slice, inv_scale, heavy, top);
            }
        }
        Ok(())
    }
}

pub(super) fn execute_batched_reads(
    search_ctx: &LsmSearchCtx<'_>,
    route: &RouteCtx<'_, '_, '_>,
    requests: &mut [(u16, u32, u32)],
    tops: &mut [TopK],
    with_l0: bool,
) -> Result<(), BpannError> {
    let (disk_pages, mem_pages) = split_unique_pages(route.runs, requests);
    let ahead = LeafReadahead::new(route.runs, &disk_pages);
    ahead.reach(0);
    let threads = worthwhile_threads(requests.len(), LEAF_REQUEST_NS, search_ctx.threads);
    let wave = LeafWave { search: search_ctx, route, requests, disk_pages, mem_pages, ahead, with_l0 };
    map_chunks(tops, threads, |first, chunk| wave.score_queries(first, chunk)).into_iter().collect()
}
