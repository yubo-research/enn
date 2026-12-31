const BLOCK_BYTES: usize = 256 << 10;
const LEN: usize = 0;
const TAG: usize = 1;
const NEXT_COPY: usize = 2;
const HEADER: usize = 3;
const NONE: u32 = u32::MAX;

pub(super) struct Lists {
    max_len: usize,
    lists_per_block: usize,
    num_lists: usize,
    blocks: Vec<Vec<u32>>,
}

impl Lists {
    pub(super) fn new(max_len: usize) -> Self {
        let fit = BLOCK_BYTES / ((HEADER + max_len) * std::mem::size_of::<u32>());
        Self { max_len, lists_per_block: fit.max(1), num_lists: 0, blocks: Vec::new() }
    }

    pub(super) fn len(&self) -> usize {
        self.num_lists
    }

    pub(super) fn push(&mut self, tag: u32) {
        let stride = HEADER + self.max_len;
        if self.num_lists.is_multiple_of(self.lists_per_block) {
            self.blocks.push(Vec::with_capacity(self.lists_per_block * stride));
        }
        let block = self.blocks.last_mut().expect("a block was just made if none had room");
        let start = block.len();
        block.resize(start + stride, 0);
        block[start + TAG] = tag;
        block[start + NEXT_COPY] = NONE;
        self.num_lists += 1;
    }

    fn position(&self, list: usize) -> (usize, usize) {
        (list / self.lists_per_block, list % self.lists_per_block * (HEADER + self.max_len))
    }

    pub(super) fn tag(&self, list: usize) -> u32 {
        let (block, start) = self.position(list);
        self.blocks[block][start + TAG]
    }

    pub(super) fn next_copy(&self, list: usize) -> Option<u32> {
        let (block, start) = self.position(list);
        Some(self.blocks[block][start + NEXT_COPY]).filter(|&copy| copy != NONE)
    }

    pub(super) fn add_copy(&mut self, first: usize, copy: usize) {
        let newest = self.next_copy(first).unwrap_or(NONE);
        for (list, next) in [(copy, newest), (first, copy as u32)] {
            let (block, start) = self.position(list);
            self.blocks[block][start + NEXT_COPY] = next;
        }
    }

    #[inline]
    pub(super) fn get(&self, list: usize) -> &[u32] {
        let (block, start) = self.position(list);
        let record = &self.blocks[block][start..start + HEADER + self.max_len];
        &record[HEADER..HEADER + record[LEN] as usize]
    }

    pub(super) fn set(&mut self, list: usize, links: &[u32]) {
        let (block, start) = self.position(list);
        let record = &mut self.blocks[block][start..start + HEADER + self.max_len];
        record[HEADER..HEADER + links.len()].copy_from_slice(links);
        record[LEN] = links.len() as u32;
    }

    pub(super) fn append_if_room(&mut self, list: usize, link: u32) -> bool {
        let (block, start) = self.position(list);
        let record = &mut self.blocks[block][start..start + HEADER + self.max_len];
        let len = record[LEN] as usize;
        if len == self.max_len {
            return false;
        }
        record[HEADER + len] = link;
        record[LEN] += 1;
        true
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.memory_bytes_for(self.num_lists)
    }

    pub(super) fn memory_bytes_for(&self, num_lists: usize) -> usize {
        let block_bytes = self.lists_per_block * (HEADER + self.max_len) * std::mem::size_of::<u32>();
        num_lists.div_ceil(self.lists_per_block).saturating_mul(block_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_in_many_blocks_keep_their_links_and_refuse_more_than_fit() {
        let mut lists = Lists::new(3);
        let n = 2 * lists.lists_per_block + 5;
        for i in 0..n {
            lists.push(7 * i as u32);
            lists.set(i, &[i as u32]);
        }
        for i in 0..n {
            assert!(lists.append_if_room(i, 1) && lists.append_if_room(i, 2));
            assert!(!lists.append_if_room(i, 3), "list {i} is full");
        }
        for i in 0..n {
            assert_eq!((lists.tag(i), lists.get(i)), (7 * i as u32, &[i as u32, 1, 2][..]));
        }
        lists.set(n - 1, &[9]);
        assert_eq!((lists.get(n - 1), lists.get(n - 2).len(), lists.len()), (&[9][..], 3, n));
    }

    #[test]
    fn the_reported_bytes_are_the_allocated_bytes() {
        for max_len in [1, 32, 200] {
            let mut lists = Lists::new(max_len);
            for i in 0..=2 * lists.lists_per_block {
                let expected = lists.memory_bytes_for(i + 1);
                lists.push(0);
                let held: usize = lists.blocks.iter().map(|b| b.capacity() * 4).sum();
                assert_eq!((lists.memory_bytes(), held), (expected, expected), "{i} lists of {max_len}");
            }
        }
    }
}
