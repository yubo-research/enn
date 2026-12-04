use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::lsm::leaf::{unpack_leaf, RowBatch};
use crate::lsm::node_ref::NodeRef;
use crate::lsm::profile::LsmProfile;
use crate::lsm::run::LsmRun;
use crate::lsm::LsmKdIndex;

const QUERIES: usize = 2_000;
const IO_PAGE: usize = 4_096;

fn page_count(key: usize) -> usize {
    let range = LsmRun::node_page_range(key);
    range.len.div_ceil(IO_PAGE)
}

fn path_pages(run: &LsmRun, x: &[f64], inv: &[f64]) -> BTreeSet<usize> {
    let mut pages = BTreeSet::new();
    let mut node = NodeRef::id(run.root);
    while node.leaf().is_none() {
        if let Some(p) = node.page() {
            pages.insert(p);
        }
        let split = node.split(run);
        node = split.children(x[split.dim], inv[split.dim], 0.0)[0].0;
    }
    pages
}

#[test]
#[ignore]
fn print_path_pages() {
    let dir = PathBuf::from(std::env::var("PROBE_INDEX_DIR").expect("PROBE_INDEX_DIR"));
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("pages.bin")).unwrap()).unwrap();
    let shape = |k: &str| manifest[k].as_u64().unwrap() as usize;
    let (d, m) = (shape("num_dim"), shape("num_metrics"));
    let mut index = LsmKdIndex::new_with_profile(dir, d, m, LsmProfile::Lnn);
    assert!(index.adopt_persisted().unwrap());
    let inv = vec![1.0; d];
    let mut runs: Vec<&LsmRun> = index.levels.iter().flatten().collect();
    runs.sort_by_key(|r| std::cmp::Reverse(r.num_rows));
    for run in runs.iter().take(3) {
        let mut buf = vec![0u8; run.layout.page_bytes];
        let mut batch = RowBatch::with_capacity(d, m, 0);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let (mut per_path, mut union) = (0usize, BTreeSet::new());
        let queries = QUERIES;
        for _ in 0..queries {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            batch.clear();
            run.read_leaf((s % run.num_leaves as u64) as u32, &mut buf).unwrap();
            unpack_leaf(&run.layout, &buf, &mut batch);
            let pages = path_pages(run, batch.x_row(0), &inv);
            per_path += pages.iter().map(|&p| page_count(p)).sum::<usize>();
            union.extend(pages);
        }
        let total: usize = union.iter().map(|&p| page_count(p)).sum();
        eprintln!(
            "rows {} leaves {} node_pages_per_path {:.2} distinct_pages_{}q {} block_bytes {}",
            run.num_rows, run.num_leaves, per_path as f64 / queries as f64, queries, total, run.block_bytes
        );
    }
}
