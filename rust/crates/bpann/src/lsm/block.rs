pub const BLOCK_MAX_BYTES: usize = 8192;
pub const BLOCK_IO_PAGE: usize = crate::page::FORMAT_PAGE_BYTES;
const WIDE_BIT: u32 = 1 << 26;
pub const BLOCK_ALIGN: usize = 8;
const FIXED_HEADER_BYTES: usize = 8;
const NODE_BYTES: usize = 7;
pub const MAX_ABS_SPLIT: f64 = 1e38;

pub(crate) const fn header_bytes(num_dim: usize) -> usize {
    FIXED_HEADER_BYTES + 8 * num_dim
}

const BLOCK_MAX_DIM: usize = 256;

pub const fn block_max_nodes(num_dim: usize) -> usize {
    if num_dim > BLOCK_MAX_DIM {
        return 0;
    }
    BLOCK_MAX_BYTES.saturating_sub(header_bytes(num_dim)) / NODE_BYTES
}

pub(crate) fn encode_block(first_leaf: u32, origins: &[f64], nodes: &[(f32, u8, u16)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(header_bytes(origins.len()) + NODE_BYTES * nodes.len());
    out.extend_from_slice(&first_leaf.to_le_bytes());
    out.extend_from_slice(&(nodes.len() as u16).to_le_bytes());
    out.extend_from_slice(&(origins.len() as u16).to_le_bytes());
    for o in origins {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for &(delta, dim, left_nodes) in nodes {
        out.extend_from_slice(&delta.to_le_bytes());
        out.push(dim);
        out.extend_from_slice(&left_nodes.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockPos {
    pub block: u32,
    pub node: u16,
    pub nodes: u16,
    pub leaf: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockChild {
    Leaf(u32),
    Node(BlockPos),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockNode {
    pub split: f64,
    pub slack: f64,
    pub dim: usize,
    pub left: BlockChild,
    pub right: BlockChild,
}

pub struct BlockView<'a> {
    bytes: &'a [u8],
}

impl<'a> BlockView<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn u16_at(&self, off: usize) -> u16 {
        u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]])
    }

    fn first_leaf(&self) -> u32 {
        u32::from_le_bytes([self.bytes[0], self.bytes[1], self.bytes[2], self.bytes[3]])
    }

    pub fn root(&self, block: u32) -> BlockPos {
        BlockPos {
            block,
            node: 0,
            nodes: self.u16_at(4),
            leaf: 0,
        }
    }

    fn origin(&self, dim: usize) -> f64 {
        let off = FIXED_HEADER_BYTES + 8 * dim;
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.bytes[off..off + 8]);
        f64::from_le_bytes(b)
    }

    pub fn node(&self, pos: BlockPos) -> BlockNode {
        let off = header_bytes(self.u16_at(6) as usize) + NODE_BYTES * pos.node as usize;
        let b = &self.bytes[off..off + NODE_BYTES];
        let delta = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let dim = b[4] as usize;
        let split = self.origin(dim) + f64::from(delta);
        let left_nodes = u16::from_le_bytes([b[5], b[6]]);
        let right_nodes = pos.nodes - left_nodes - 1;
        let first = self.first_leaf();
        let child = |node: u16, nodes: u16, leaf: u16| {
            if nodes == 0 {
                BlockChild::Leaf(first + u32::from(leaf))
            } else {
                BlockChild::Node(BlockPos {
                    block: pos.block,
                    node,
                    nodes,
                    leaf,
                })
            }
        };
        BlockNode {
            split,
            slack: split_slack(delta, split),
            dim,
            left: child(pos.node + 1, left_nodes, pos.leaf),
            right: child(pos.node + 1 + left_nodes, right_nodes, pos.leaf + left_nodes + 1),
        }
    }
}

fn split_slack(delta: f32, split: f64) -> f64 {
    f64::from(delta.abs()) * f64::from(f32::EPSILON)
        + split.abs() * 2.0 * f64::EPSILON
        + f64::from(f32::from_bits(1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSpan {
    pub offset: usize,
    pub first_page: usize,
    pub pages: usize,
}

impl BlockSpan {
    pub fn place(bytes_written: usize, len: usize) -> Self {
        let fits_in_page = bytes_written % BLOCK_IO_PAGE + len <= BLOCK_IO_PAGE;
        let offset = if len > BLOCK_IO_PAGE {
            bytes_written.next_multiple_of(BLOCK_MAX_BYTES)
        } else if fits_in_page {
            bytes_written
        } else {
            bytes_written.next_multiple_of(BLOCK_IO_PAGE)
        };
        Self {
            offset,
            first_page: offset / BLOCK_IO_PAGE,
            pages: (offset + len).div_ceil(BLOCK_IO_PAGE) - offset / BLOCK_IO_PAGE,
        }
    }

    pub fn addr(self) -> Option<u32> {
        let index = u32::try_from(self.offset / BLOCK_ALIGN).ok().filter(|&i| i < WIDE_BIT)?;
        Some(if self.pages > 1 { index | WIDE_BIT } else { index })
    }

    pub fn from_addr(addr: u32) -> Self {
        let offset = (addr & !WIDE_BIT) as usize * BLOCK_ALIGN;
        Self {
            offset,
            first_page: offset / BLOCK_IO_PAGE,
            pages: if addr & WIDE_BIT != 0 { 2 } else { 1 },
        }
    }

    pub fn end(self) -> usize {
        (self.first_page + self.pages) * BLOCK_IO_PAGE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_splits_stay_within_their_slack_and_keep_tiny_differences() {
        let origin = 0.731_234_567_890_123_4;
        let splits = [origin, origin + 1e-12, origin - 3e-11, origin + 0.25, origin - 1e-15];
        let nodes: Vec<(f32, u8, u16)> = splits.iter().map(|&s| ((s - origin) as f32, 1, 0)).collect();
        let bytes = encode_block(9, &[0.0, origin], &nodes);
        let view = BlockView::new(&bytes);
        let mut decoded = Vec::new();
        for (i, &s) in splits.iter().enumerate() {
            let pos = BlockPos {
                block: 0,
                node: i as u16,
                nodes: (splits.len() - i) as u16,
                leaf: 0,
            };
            let n = view.node(pos);
            assert_eq!(n.dim, 1);
            assert!((n.split - s).abs() <= n.slack, "{s}: {} slack {}", n.split, n.slack);
            assert!(n.slack < 1e-14 + (s - origin).abs() * 1e-6);
            decoded.push(n.split);
        }
        assert!(decoded[1] > decoded[0] && decoded[2] < decoded[0] && decoded[4] < decoded[0]);
    }

    #[test]
    fn splits_of_coordinates_near_1e40_keep_a_slack_far_below_their_spacing() {
        let origin = 5e-40;
        let splits: Vec<f64> = (-4..=4).map(|i| origin + f64::from(i) * 1e-40).collect();
        let nodes: Vec<(f32, u8, u16)> = splits.iter().map(|&s| ((s - origin) as f32, 0, 0)).collect();
        let bytes = encode_block(0, &[origin], &nodes);
        let view = BlockView::new(&bytes);
        for (i, &s) in splits.iter().enumerate() {
            let pos = BlockPos {
                block: 0,
                node: i as u16,
                nodes: (splits.len() - i) as u16,
                leaf: 0,
            };
            let n = view.node(pos);
            assert!((n.split - s).abs() <= n.slack, "{s:e}: decoded {:e} slack {:e}", n.split, n.slack);
            assert!(n.slack <= 1e-41, "{s:e}: slack {:e} hides splits 1e-40 apart", n.slack);
        }
    }

    #[test]
    fn block_max_nodes_disables_compressed_blocks_above_256_dims() {
        assert!(block_max_nodes(10) > 1_000);
        assert!(block_max_nodes(100) > 1_000);
        assert!(block_max_nodes(256) > 800);
        assert_eq!(block_max_nodes(257), 0);
        assert_eq!(block_max_nodes(1_000), 0);
    }

}
