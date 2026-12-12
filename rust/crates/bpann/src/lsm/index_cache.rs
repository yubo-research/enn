use crate::error::BpannError;
use crate::lsm::pinned_index::{scale_to_batch, PinnedIndex};
use crate::lsm::run::{blocks_path, io_err, LsmRun, NODE_PAGE_BYTES, SEQ_PAGES_PER_RANDOM_READ};

pub const INDEX_CACHE_BYTES: usize = 32 << 20;
const MIN_PREFIX_BYTES: usize = 1 << 20;

impl LsmRun {
    pub fn index_resident(&self) -> bool {
        self.is_in_memory() || self.pinned.get().is_some_and(PinnedIndex::whole)
    }

    pub fn page_resident(&self, page_key: usize) -> bool {
        if self.index_resident() {
            return true;
        }
        let range = Self::node_page_range(page_key);
        self.pinned.get().is_some_and(|p| p.covers(range.file, range.off + range.len))
    }

    pub fn pinned_index_bytes(&self) -> usize {
        self.pinned.get().map_or(0, PinnedIndex::bytes)
    }

    pub(crate) fn pin_index(&self, limit: usize) -> Result<(), BpannError> {
        let Some((nodes_len, blocks_len)) = self.index_file_lens() else {
            return Ok(());
        };
        if self.pinned.get().is_some() {
            return Ok(());
        }
        let blocks = blocks_path(&self.path_nodes);
        let pinned = PinnedIndex::read((&self.path_nodes, nodes_len), (&blocks, blocks_len), limit).map_err(io_err)?;
        let _ = self.pinned.set(pinned);
        Ok(())
    }

    pub(crate) fn index_io_pages(&self, num_queries: usize) -> usize {
        if self.is_in_memory() || self.pinned.get().is_some() {
            return 0;
        }
        let requested = scale_to_batch(
            self.node_pages_requested.load(std::sync::atomic::Ordering::Relaxed),
            self.last_batch_queries.load(std::sync::atomic::Ordering::Relaxed),
            num_queries,
        );
        let pages = self.nodes_bytes().div_ceil(NODE_PAGE_BYTES);
        (SEQ_PAGES_PER_RANDOM_READ * requested.min(pages)).min(pages)
    }
}

pub(crate) fn pin_for_batch(runs: &[&LsmRun], num_queries: usize) -> usize {
    pin_within(runs, num_queries, INDEX_CACHE_BYTES)
}

pub(crate) fn pin_within(runs: &[&LsmRun], num_queries: usize, budget: usize) -> usize {
    let mut used: usize = runs.iter().map(|r| r.pinned_index_bytes()).sum();
    let mut candidates: Vec<(usize, usize, &LsmRun)> = runs
        .iter()
        .filter_map(|&r| {
            let saved = r.index_io_pages(num_queries);
            (saved > 0).then(|| (saved, r.nodes_bytes(), r))
        })
        .collect();
    candidates.sort_by(|a, b| (b.0 * a.1).cmp(&(a.0 * b.1)).then(a.1.cmp(&b.1)));
    let mut left_over = None;
    for &(_, bytes, run) in &candidates {
        if used + bytes <= budget {
            if run.pin_index(bytes).is_ok() {
                used += run.pinned_index_bytes();
            }
        } else if left_over.is_none() {
            left_over = Some(run);
        }
    }
    if let Some(run) = left_over {
        let room = budget.saturating_sub(used);
        if room >= MIN_PREFIX_BYTES && run.pin_index(room).is_ok() {
            used += run.pinned_index_bytes();
        }
    }
    used
}
