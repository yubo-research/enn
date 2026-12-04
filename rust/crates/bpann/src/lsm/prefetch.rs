use crate::lsm::page_range::PageRange;
use crate::lsm::run::LsmRun;

pub const MAX_COALESCED_BYTES: usize = 128 * 1024;

pub(crate) fn merge_adjacent(ranges: impl IntoIterator<Item = (u16, PageRange)>) -> Vec<(usize, u16, PageRange)> {
    let mut out: Vec<(usize, u16, PageRange)> = Vec::new();
    for (i, (r, p)) in ranges.into_iter().enumerate() {
        if let Some((_, lr, last)) = out.last_mut() {
            let joins = *lr == r && last.file == p.file && p.off >= last.off && p.off <= last.off + last.len;
            let end = (p.off + p.len).max(last.off + last.len);
            if joins && end - last.off <= MAX_COALESCED_BYTES {
                last.len = end - last.off;
                continue;
            }
        }
        out.push((i, r, p));
    }
    out
}

pub(crate) fn prefetch_coalesced(runs: &[&LsmRun], mut ranges: Vec<(u16, PageRange)>) {
    ranges.sort_unstable_by_key(|&(r, p)| (r, p.file, p.off));
    for (_, r, p) in merge_adjacent(ranges) {
        runs[r as usize].prefetch_range(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::page_range::RunFile;

    fn page(file: RunFile, off: usize) -> PageRange {
        PageRange { file, off, len: 4096 }
    }

    #[test]
    fn adjacent_pages_of_one_file_merge_up_to_the_cap_and_nothing_else_does() {
        let ranges = vec![
            (0, page(RunFile::Blocks, 0)),
            (0, page(RunFile::Blocks, 4096)),
            (0, page(RunFile::Blocks, 12_288)),
            (0, page(RunFile::Leaves, 16_384)),
            (1, page(RunFile::Leaves, 20_480)),
        ];
        let merged: Vec<(u16, PageRange)> = merge_adjacent(ranges).into_iter().map(|(_, r, p)| (r, p)).collect();
        assert_eq!(merged[0], (0, PageRange { file: RunFile::Blocks, off: 0, len: 8192 }));
        assert_eq!(merged.len(), 4);
        let long: Vec<(u16, PageRange)> = (0..100).map(|i| (0, page(RunFile::Leaves, i * 4096))).collect();
        let merged = merge_adjacent(long);
        assert_eq!(merged.len(), (100 * 4096usize).div_ceil(MAX_COALESCED_BYTES));
        assert!(merged.iter().all(|(_, _, p)| p.len <= MAX_COALESCED_BYTES));
        assert_eq!(merged[1].0, MAX_COALESCED_BYTES / 4096);
    }
}
