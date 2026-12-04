use std::cmp::Reverse;

use crate::lsm::block::{BlockChild, BlockPos};
use crate::lsm::run::{block_index, is_block_id, LsmRun, LEAF_BIT};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct NodeRef(u64);

#[derive(Clone, Copy)]
enum NodeKind {
    Id(u32),
    InBlock(BlockPos),
}

const IN_BLOCK_TAG: u64 = 1 << 63;
const FIELD_BITS: u32 = 11;
const FIELD_MASK: u64 = (1 << FIELD_BITS) - 1;

pub(crate) struct Split {
    pub(crate) dim: usize,
    value: f64,
    slack: f64,
    left: NodeRef,
    right: NodeRef,
}

impl Split {
    pub(crate) fn children(&self, value: f64, inv: f64, lb: f64) -> [(NodeRef, f64); 2] {
        let diff = (value - self.value) * inv;
        let (near, far) = if diff < 0.0 {
            (self.left, self.right)
        } else {
            (self.right, self.left)
        };
        let gap = (diff.abs() - self.slack * inv).max(0.0);
        [(near, lb), (far, lb + gap * gap)]
    }
}

impl NodeRef {
    pub(crate) fn id(id: u32) -> Self {
        Self(u64::from(id))
    }

    fn in_block(p: BlockPos) -> Self {
        debug_assert!(u64::from(p.node.max(p.nodes).max(p.leaf)) <= FIELD_MASK);
        let fields = (u64::from(p.node) << (2 * FIELD_BITS)) | (u64::from(p.nodes) << FIELD_BITS) | u64::from(p.leaf);
        Self(IN_BLOCK_TAG | (u64::from(p.block) << (3 * FIELD_BITS)) | fields)
    }

    fn kind(self) -> NodeKind {
        if self.0 & IN_BLOCK_TAG == 0 {
            return NodeKind::Id(self.0 as u32);
        }
        let field = |shift: u32| ((self.0 >> shift) & FIELD_MASK) as u16;
        NodeKind::InBlock(BlockPos {
            block: ((self.0 & !IN_BLOCK_TAG) >> (3 * FIELD_BITS)) as u32,
            node: field(2 * FIELD_BITS),
            nodes: field(FIELD_BITS),
            leaf: field(0),
        })
    }

    pub(crate) fn from_child(c: BlockChild) -> Self {
        match c {
            BlockChild::Leaf(id) => Self::id(id | LEAF_BIT),
            BlockChild::Node(p) => Self::in_block(p),
        }
    }

    pub(crate) fn leaf(self) -> Option<u32> {
        match self.kind() {
            NodeKind::Id(id) if id & LEAF_BIT != 0 => Some(id & !LEAF_BIT),
            _ => None,
        }
    }

    pub(crate) fn page(self) -> Option<usize> {
        match self.kind() {
            NodeKind::Id(id) if id & LEAF_BIT != 0 => None,
            NodeKind::Id(id) if is_block_id(id) => Some(LsmRun::block_page(block_index(id))),
            NodeKind::Id(id) => Some(LsmRun::node_page(id)),
            NodeKind::InBlock(p) => Some(LsmRun::block_page(p.block)),
        }
    }

    pub(crate) fn split(self, run: &LsmRun) -> Split {
        let pos = match self.kind() {
            NodeKind::Id(id) if is_block_id(id) => run.block(block_index(id)).root(block_index(id)),
            NodeKind::InBlock(p) => p,
            NodeKind::Id(id) => {
                let node = run.node(id);
                return Split {
                    dim: node.dim as usize,
                    value: node.split_val,
                    slack: 0.0,
                    left: Self::id(node.left),
                    right: Self::id(node.right),
                };
            }
        };
        let node = run.block(pos.block).node(pos);
        Split {
            dim: node.dim,
            value: node.split,
            slack: node.slack,
            left: Self::from_child(node.left),
            right: Self::from_child(node.right),
        }
    }
}

pub(crate) fn size_ranks(runs: &[&LsmRun]) -> Vec<u16> {
    let mut order: Vec<usize> = (0..runs.len()).collect();
    order.sort_by_key(|&i| (Reverse(runs[i].num_rows), i));
    let mut ranks = vec![0u16; runs.len()];
    for (rank, &i) in order.iter().enumerate() {
        ranks[i] = rank as u16;
    }
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_ranks_order_runs_by_rows_then_index() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(2, 1);
        let run_of = |gen: u64, rows: u32| {
            let mut b = RowBatch::with_capacity(2, 1, rows as usize);
            for id in 0..rows {
                b.push(id, &[f64::from(id), 0.0], &[0.0]);
            }
            crate::lsm::build::build_run(dir.path(), gen, layout, &b, &[], &[1.0, 1.0], crate::lsm::bucket_io::RunFormat::DISK_MEDIAN).unwrap()
        };
        let runs = [run_of(1, 50), run_of(2, 90), run_of(3, 50), run_of(4, 10)];
        let refs: Vec<&LsmRun> = runs.iter().collect();
        assert_eq!(size_ranks(&refs), vec![1, 0, 2, 3]);
    }

    #[test]
    fn packed_refs_round_trip_and_order_like_the_unpacked_fields() {
        let pos = |block, node, nodes, leaf| BlockPos { block, node, nodes, leaf };
        let refs = [
            NodeRef::id(3),
            NodeRef::id(LEAF_BIT | 9),
            NodeRef::in_block(pos(0, 5, 7, 2)),
            NodeRef::in_block(pos(0, 6, 1, 0)),
            NodeRef::in_block(pos((1 << 27) - 1, 1158, 1158, 1159)),
        ];
        for w in refs.windows(2) {
            assert!(w[0] < w[1]);
        }
        match refs[4].kind() {
            NodeKind::InBlock(p) => assert_eq!(p, pos((1 << 27) - 1, 1158, 1158, 1159)),
            NodeKind::Id(_) => panic!("tag lost"),
        }
        assert_eq!(refs[1].leaf(), Some(9));
        assert_eq!(std::mem::size_of::<NodeRef>(), 8);
    }
    use crate::lsm::leaf::{LeafLayout, RowBatch};
    use tempfile::TempDir;

    #[test]
    fn split_gaps_never_exceed_the_distance_to_any_row_on_the_far_side() {
        use crate::lsm::bucket_io::{LeafFill, NodeLayout, RunFormat, RunMedium};
        use crate::lsm::build::build_run;
        use crate::lsm::leaf::unpack_leaf;
        let dir = TempDir::new().unwrap();
        let (d, m) = (3, 1);
        let layout = LeafLayout::new(d, m);
        let inv = [1.0, 3.0, 0.3];
        let mut state = 99u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 40_000u32;
        let mut batch = RowBatch::with_capacity(d, m, n as usize);
        for id in 0..n {
            let x = [next() * 1e3 + 1.0 / 3.0, (next() * 64.0).floor() / 64.0, next() - 0.5];
            batch.push(id, &x, &[next()]);
        }
        let format = RunFormat {
            medium: RunMedium::Disk,
            fill: LeafFill::Full,
            nodes: NodeLayout::Blocked,
        };
        let run = build_run(dir.path(), 1, layout, &batch, &[], &inv, format).unwrap();
        assert!(run.block_bytes > 0);
        let mut buf = vec![0u8; layout.page_bytes];
        let mut rows = RowBatch::with_capacity(d, m, layout.capacity);
        for _ in 0..40 {
            let q = [next() * 1e3, next(), next() - 0.5];
            let mut seen = vec![false; run.num_leaves];
            let mut stack = vec![(NodeRef::id(run.root), 0.0f64)];
            while let Some((node, lb)) = stack.pop() {
                if let Some(leaf) = node.leaf() {
                    assert!(!std::mem::replace(&mut seen[leaf as usize], true));
                    run.read_leaf(leaf, &mut buf).unwrap();
                    rows.clear();
                    unpack_leaf(&layout, &buf, &mut rows);
                    for &id in &rows.ids {
                        let x = batch.x_row(id as usize);
                        let d2: f64 = (0..d).map(|j| ((q[j] - x[j]) * inv[j]).powi(2)).sum();
                        assert!(d2 >= lb, "row {id}: {d2} < {lb}");
                    }
                    continue;
                }
                let split = node.split(&run);
                let [(near, _), (far, gap2)] = split.children(q[split.dim], inv[split.dim], 0.0);
                stack.push((near, lb));
                stack.push((far, lb.max(gap2)));
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    #[test]
    fn blocked_and_banded_runs_route_queries_to_the_same_leaf_inside_a_tight_cluster() {
        use crate::lsm::bucket_io::{LeafFill, NodeLayout, RunFormat, RunMedium};
        use crate::lsm::build::build_run;
        let dir = TempDir::new().unwrap();
        let (d, m) = (4, 1);
        let layout = LeafLayout::new(d, m);
        let inv = [1.0; 4];
        let mut state = 7u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut batch = RowBatch::with_capacity(d, m, 60_000);
        for id in 0..60_000u32 {
            let x: Vec<f64> = (0..d).map(|_| 0.618_034 + 1e-9 * next()).collect();
            batch.push(id, &x, &[next()]);
        }
        let run_with = |nodes, gen| {
            let format = RunFormat {
                medium: RunMedium::Disk,
                fill: LeafFill::Full,
                nodes,
            };
            build_run(dir.path(), gen, layout, &batch, &[], &inv, format).unwrap()
        };
        let (banded, blocked) = (run_with(NodeLayout::Banded, 1), run_with(NodeLayout::Blocked, 2));
        assert!(blocked.block_bytes > 0 && banded.block_bytes == 0);
        let descend = |run: &LsmRun, q: &[f64]| {
            let mut node = NodeRef::id(run.root);
            while node.leaf().is_none() {
                let split = node.split(run);
                node = split.children(q[split.dim], 1.0, 0.0)[0].0;
            }
            node.leaf().unwrap()
        };
        for _ in 0..500 {
            let q: Vec<f64> = (0..d).map(|_| 0.618_034 + 1e-9 * next()).collect();
            assert_eq!(descend(&banded, &q), descend(&blocked, &q));
        }
    }
}
