const EMPTY: u32 = u32::MAX;
const FIRST_SLOTS: usize = 1 << 10;
const GOLDEN: u32 = 0x9E37_79B9;

pub(super) struct Visited {
    slots: Vec<u32>,
    num_rows: usize,
}

impl Visited {
    pub(super) fn new() -> Self {
        Self { slots: vec![EMPTY; FIRST_SLOTS], num_rows: 0 }
    }

    pub(super) fn clear(&mut self) {
        self.slots.fill(EMPTY);
        self.num_rows = 0;
    }

    #[inline]
    pub(super) fn insert(&mut self, row: u32) -> bool {
        let mask = self.slots.len() - 1;
        let mut at = (row.wrapping_mul(GOLDEN) >> (32 - self.slots.len().ilog2())) as usize;
        while self.slots[at] != EMPTY {
            if self.slots[at] == row {
                return false;
            }
            at = (at + 1) & mask;
        }
        self.slots[at] = row;
        self.num_rows += 1;
        if 2 * self.num_rows > self.slots.len() {
            self.grow();
        }
        true
    }

    fn grow(&mut self) {
        let twice = vec![EMPTY; 2 * self.slots.len()];
        let old = std::mem::replace(&mut self.slots, twice);
        self.num_rows = 0;
        for row in old.into_iter().filter(|&row| row != EMPTY) {
            self.insert(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_row_is_new_once_until_the_set_is_cleared() {
        let mut visited = Visited::new();
        for _ in 0..2 {
            for step in [1, 1024, 65_536] {
                let rows = (0..5_000u32).map(|i| i.wrapping_mul(step) + 3 * step);
                let new = rows.clone().filter(|&row| visited.insert(row)).count();
                let distinct = rows.clone().collect::<std::collections::HashSet<_>>().len();
                assert!(new <= distinct && rows.clone().all(|row| !visited.insert(row)), "step {step}");
            }
            let expected: std::collections::HashSet<u32> =
                [1u32, 1024, 65_536].iter().flat_map(|s| (0..5_000u32).map(move |i| i.wrapping_mul(*s) + 3 * s)).collect();
            assert_eq!(visited.num_rows, expected.len());
            visited.clear();
        }
    }
}
