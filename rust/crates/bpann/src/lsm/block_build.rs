use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::error::BpannError;
use crate::lsm::block::{block_max_nodes, encode_block, BlockSpan, BLOCK_ALIGN, MAX_ABS_SPLIT};
use crate::lsm::page_sink::{PageSink, RunMedium};
use crate::lsm::run::{self, KdNode, LEAF_BIT};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Inner {
    split: f64,
    dim: u8,
    left_nodes: u16,
}

#[derive(Debug, PartialEq)]
pub(crate) struct PendingBlock {
    nodes: Vec<Inner>,
    first_leaf: u32,
    end_leaf: u32,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Subtree {
    Leaf(u32),
    Pending(PendingBlock),
    Placed(u32),
}

impl Subtree {
    fn block_parts(&self) -> Option<(usize, u32, u32)> {
        match self {
            Self::Leaf(id) => Some((0, *id, id + 1)),
            Self::Pending(b) => Some((b.nodes.len(), b.first_leaf, b.end_leaf)),
            Self::Placed(_) => None,
        }
    }

    fn append_nodes(self, out: &mut Vec<Inner>) {
        if let Self::Pending(b) = self {
            out.extend(b.nodes);
        }
    }
}

fn block_split(node: &KdNode, num_dim: usize) -> Option<(f64, u8)> {
    let dim = u8::try_from(node.dim).ok().filter(|&d| usize::from(d) < num_dim)?;
    let fits = node.split_val.is_finite() && node.split_val.abs() <= MAX_ABS_SPLIT;
    fits.then_some((node.split_val, dim))
}

pub(crate) fn join(
    node: &KdNode,
    left: Subtree,
    right: Subtree,
    num_dim: usize,
) -> Result<PendingBlock, (Subtree, Subtree)> {
    let parts = left.block_parts().zip(right.block_parts());
    let Some(((ln, lfirst, lend), (rn, rfirst, rend))) = parts else {
        return Err((left, right));
    };
    let Some((split, dim)) = block_split(node, num_dim) else {
        return Err((left, right));
    };
    if lend != rfirst || ln + rn + 1 > block_max_nodes(num_dim) {
        return Err((left, right));
    }
    let mut nodes = Vec::with_capacity(ln + rn + 1);
    nodes.push(Inner {
        split,
        dim,
        left_nodes: ln as u16,
    });
    left.append_nodes(&mut nodes);
    right.append_nodes(&mut nodes);
    Ok(PendingBlock {
        nodes,
        first_leaf: lfirst,
        end_leaf: rend,
    })
}

impl PendingBlock {
    pub(crate) fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn encode(&self, num_dim: usize) -> Vec<u8> {
        let mut lo = vec![f64::INFINITY; num_dim];
        let mut hi = vec![f64::NEG_INFINITY; num_dim];
        for n in &self.nodes {
            let d = usize::from(n.dim);
            lo[d] = lo[d].min(n.split);
            hi[d] = hi[d].max(n.split);
        }
        let origins: Vec<f64> = lo
            .iter()
            .zip(&hi)
            .map(|(&l, &h)| if l <= h { 0.5 * l + 0.5 * h } else { 0.0 })
            .collect();
        let nodes: Vec<(f32, u8, u16)> = self
            .nodes
            .iter()
            .map(|n| ((n.split - origins[usize::from(n.dim)]) as f32, n.dim, n.left_nodes))
            .collect();
        encode_block(self.first_leaf, &origins, &nodes)
    }
}

const PENDING_NODES_CAP: usize = 1 << 12;

pub(crate) struct BlockWriter {
    num_dim: usize,
    pub(crate) sink: PageSink,
    pub(crate) len: usize,
    pub(crate) pending: BTreeMap<u32, PendingBlock>,
    pending_nodes: usize,
    next_pending: u32,
    pub(crate) flushed: HashMap<u32, u32>,
}

impl BlockWriter {
    pub(crate) fn create(path_nodes: &Path, medium: RunMedium, num_dim: usize) -> Result<Self, BpannError> {
        Ok(Self {
            num_dim,
            sink: PageSink::create(&run::blocks_path(path_nodes), medium, 32 * 1024)?,
            len: 0,
            pending: BTreeMap::new(),
            pending_nodes: 0,
            next_pending: 0,
            flushed: HashMap::new(),
        })
    }

    fn is_pending(id: u32) -> bool {
        run::is_block_id(id) && run::block_index(id) >= run::BLOCK_INDEX_LIMIT
    }

    pub(crate) fn take(&mut self, id: u32) -> Subtree {
        if id & LEAF_BIT != 0 {
            return Subtree::Leaf(id & !LEAF_BIT);
        }
        if !Self::is_pending(id) {
            return Subtree::Placed(id);
        }
        let key = run::block_index(id) - run::BLOCK_INDEX_LIMIT;
        match self.pending.remove(&key) {
            Some(b) => {
                self.pending_nodes -= b.num_nodes();
                Subtree::Pending(b)
            }
            None => Subtree::Placed(self.flushed.remove(&key).expect("pending block id used twice")),
        }
    }

    pub(crate) fn hold(&mut self, b: PendingBlock) -> Result<u32, BpannError> {
        let key = self.next_pending;
        self.next_pending += 1;
        self.pending_nodes += b.num_nodes();
        self.pending.insert(key, b);
        while self.pending_nodes > PENDING_NODES_CAP {
            let Some((old, b)) = self.pending.pop_first() else {
                break;
            };
            self.pending_nodes -= b.num_nodes();
            let id = self.write(&b)?;
            self.flushed.insert(old, id);
        }
        Ok(run::band_node_id(run::BLOCK_BAND, run::BLOCK_INDEX_LIMIT + key))
    }

    fn write(&mut self, b: &PendingBlock) -> Result<u32, BpannError> {
        let bytes = b.encode(self.num_dim);
        let span = BlockSpan::place(self.len, bytes.len());
        let off = span.offset;
        let Some(addr) = span.addr() else {
            return Err(BpannError::InvalidParameter("node block file too large".into()));
        };
        let end = (off + bytes.len()).next_multiple_of(BLOCK_ALIGN);
        self.sink.write_all(&vec![0u8; off - self.len])?;
        self.sink.write_all(&bytes)?;
        self.sink.write_all(&vec![0u8; end - off - bytes.len()])?;
        self.len = end;
        Ok(run::block_id(addr))
    }

    pub(crate) fn place(&mut self, s: Subtree) -> Result<u32, BpannError> {
        match s {
            Subtree::Leaf(id) => Ok(id | LEAF_BIT),
            Subtree::Placed(id) => Ok(id),
            Subtree::Pending(b) => self.write(&b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::block::{BlockChild, BlockView};

    fn kd(split: f64) -> KdNode {
        KdNode {
            split_val: split,
            left: 0,
            right: 0,
            dim: 3,
            _pad: 0,
        }
    }

    fn pending(s: Subtree) -> PendingBlock {
        match s {
            Subtree::Pending(b) => b,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn joined_subtrees_decode_to_the_same_leaves_in_order() {
        let a = join(&kd(1.0), Subtree::Leaf(10), Subtree::Leaf(11), 4).unwrap();
        let b = join(&kd(3.0), Subtree::Leaf(12), Subtree::Leaf(13), 4).unwrap();
        let ab = join(&kd(2.0), Subtree::Pending(a), Subtree::Pending(b), 4).unwrap();
        let root = join(&kd(4.0), Subtree::Pending(ab), Subtree::Leaf(14), 4).unwrap();
        let bytes = root.encode(4);
        let view = BlockView::new(&bytes);
        let mut leaves = Vec::new();
        let mut stack = vec![BlockChild::Node(view.root(5))];
        while let Some(c) = stack.pop() {
            match c {
                BlockChild::Leaf(id) => leaves.push(id),
                BlockChild::Node(p) => {
                    let n = view.node(p);
                    assert_eq!(n.dim, 3);
                    stack.push(n.right);
                    stack.push(n.left);
                }
            }
        }
        assert_eq!(leaves, vec![10, 11, 12, 13, 14]);
        let top = view.node(view.root(5));
        assert_eq!(top.split, 4.0);
        assert_eq!(top.right, BlockChild::Leaf(14));
    }

    #[test]
    fn join_refuses_gaps_placed_children_wide_dims_and_full_blocks() {
        assert!(join(&kd(1.0), Subtree::Leaf(1), Subtree::Leaf(3), 4).is_err());
        assert!(join(&kd(1.0), Subtree::Placed(7), Subtree::Leaf(3), 4).is_err());
        let mut wide = kd(1.0);
        wide.dim = 300;
        assert!(join(&wide, Subtree::Leaf(1), Subtree::Leaf(2), 4).is_err());
        assert!(join(&kd(1e300), Subtree::Leaf(1), Subtree::Leaf(2), 4).is_err());
        let mut s = Subtree::Leaf(0);
        let mut next = 1;
        loop {
            match join(&kd(0.5), s, Subtree::Leaf(next), 4) {
                Ok(b) => s = Subtree::Pending(b),
                Err((l, _)) => {
                    assert_eq!(pending(l).num_nodes(), crate::lsm::block::block_max_nodes(4));
                    break;
                }
            }
            next += 1;
        }
    }

    #[test]
    fn small_blocks_stay_in_one_page_wide_blocks_start_on_an_aligned_pair() {
        use crate::lsm::block::BLOCK_IO_PAGE as P;
        let small = BlockSpan::place(P - 50, 100);
        assert_eq!((small.offset, small.pages), (P, 1));
        assert_eq!(BlockSpan::place(P - 100, 100).pages, 1);
        let wide = BlockSpan::place(P + 8, P + 100);
        assert_eq!((wide.offset, wide.first_page, wide.pages), (2 * P, 2, 2));
        let at_edge = BlockSpan::place(3 * P, 2 * P);
        assert_eq!((at_edge.offset, at_edge.pages), (4 * P, 2));
        assert_eq!(BlockSpan::place(4 * P, 2 * P).offset, 4 * P);
        for s in [small, wide, at_edge] {
            assert_eq!(BlockSpan::from_addr(s.addr().unwrap()), s);
        }
        assert!(BlockSpan::place(1 << 30, 100).addr().is_none());
    }
}
