use crate::error::BpannError;
use crate::lsm::output::OutputWriter;
use crate::lsm::build::build_in_mem_rec;
use crate::lsm::sample_tree::SampleTree;
use crate::lsm::cell_dir::{DirEntry, DirWriter};
use crate::lsm::leaf::{unpack_leaf, LeafLayout, RowBatch};
use crate::lsm::run::{self, LeafStream, LsmRun};

pub(crate) enum ScanOutcome {
    Progressed(usize),
    TooSkewed,
    Built(u32),
}

pub(crate) struct ScanMerge {
    stree: SampleTree,
    counts: Vec<usize>,
    groups: Vec<(usize, usize)>,
    pass: usize,
    run_idx: usize,
    leaf_idx: usize,
    leaf_seq: usize,
    reader: Option<LeafStream>,
    leaf_masks: Vec<u64>,
    group_rows: Vec<RowBatch>,
    roots: Vec<u32>,
    max_group_rows: usize,
}

pub(crate) const SCAN_MAX_BUCKETS: usize = 64;
const SCAN_MAX_INPUT_BYTES: usize = 4 * run::COLD_RUN_BYTES;

pub(crate) fn scan_beats_temp_files(in_runs: &[LsmRun], n_buckets: usize) -> bool {
    let bytes: usize = in_runs
        .iter()
        .map(|r| r.num_leaves.saturating_mul(r.layout.page_bytes))
        .sum();
    n_buckets <= SCAN_MAX_BUCKETS && bytes <= SCAN_MAX_INPUT_BYTES
}

fn bucket_mask(g0: usize, g1: usize) -> u64 {
    let below = |b: usize| if b >= 64 { u64::MAX } else { (1u64 << b) - 1 };
    below(g1) & !below(g0)
}

fn temp_row_x(x: &[f64], out: &mut [f64]) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = f64::from(v as f32);
    }
}

fn group_buckets(counts: &[usize], max_rows: usize) -> Vec<(usize, usize)> {
    let mut groups = Vec::new();
    let mut start = 0;
    let mut rows = 0;
    for (b, &c) in counts.iter().enumerate() {
        if b > start && rows + c > max_rows {
            groups.push((start, b));
            start = b;
            rows = 0;
        }
        rows += c;
    }
    groups.push((start, counts.len()));
    groups
}

impl ScanMerge {
    pub(crate) fn new(stree: SampleTree, n_buckets: usize, max_group_rows: usize) -> Self {
        assert!(n_buckets <= SCAN_MAX_BUCKETS, "leaf masks hold at most {SCAN_MAX_BUCKETS} buckets");
        Self {
            stree,
            counts: vec![0; n_buckets],
            groups: Vec::new(),
            pass: 0,
            run_idx: 0,
            leaf_idx: 0,
            leaf_seq: 0,
            reader: None,
            leaf_masks: Vec::new(),
            group_rows: Vec::new(),
            roots: vec![0; n_buckets],
            max_group_rows,
        }
    }

    pub(crate) fn into_tree(self) -> SampleTree {
        self.stree
    }

    fn next_leaf(&mut self, in_runs: &[LsmRun], buf: &mut [u8]) -> Result<Option<usize>, BpannError> {
        while self.run_idx < in_runs.len() {
            let run = &in_runs[self.run_idx];
            if self.leaf_idx >= run.num_leaves {
                self.reader = None;
                self.run_idx += 1;
                self.leaf_idx = 0;
                continue;
            }
            let seq = self.leaf_seq;
            self.leaf_seq += 1;
            self.leaf_idx += 1;
            if self.pass == 0 {
                if self.reader.is_none() {
                    self.reader = Some(run.leaf_stream()?);
                }
                self.reader.as_mut().unwrap().next_leaf(run, buf)?;
                return Ok(Some(self.run_idx));
            }
            let (g0, g1) = self.groups[self.pass - 1];
            if self.leaf_masks[seq] & bucket_mask(g0, g1) != 0 {
                run.read_leaf((self.leaf_idx - 1) as u32, buf)?;
                return Ok(Some(self.run_idx));
            }
        }
        Ok(None)
    }

    fn scan_rows(&mut self, in_runs: &[LsmRun], layout: &LeafLayout, step_rows: usize) -> Result<usize, BpannError> {
        let mut buf = vec![0u8; layout.page_bytes];
        let mut tmp = RowBatch::with_capacity(layout.num_dim, layout.num_metrics, layout.capacity);
        let mut x = vec![0.0f64; layout.num_dim];
        let (g0, g1) = if self.pass == 0 { (0, 0) } else { self.groups[self.pass - 1] };
        let mut done = 0usize;
        while done < step_rows {
            let Some(r) = self.next_leaf(in_runs, &mut buf)? else {
                break;
            };
            tmp.clear();
            unpack_leaf(&in_runs[r].layout, &buf, &mut tmp);
            let mut mask = 0u64;
            for i in 0..tmp.len() {
                let b = self.stree.route(tmp.x_row(i), tmp.ids[i]);
                if self.pass == 0 {
                    self.counts[b] += 1;
                    mask |= 1u64 << b;
                } else if (g0..g1).contains(&b) {
                    temp_row_x(tmp.x_row(i), &mut x);
                    self.group_rows[b - g0].push(tmp.ids[i], &x, tmp.y_row(i));
                }
            }
            if self.pass == 0 {
                self.leaf_masks.push(mask);
            }
            done += tmp.len();
        }
        Ok(done)
    }

    fn start_group(&mut self, layout: &LeafLayout) {
        let (g0, g1) = self.groups[self.pass - 1];
        self.group_rows = (g0..g1)
            .map(|b| RowBatch::with_capacity(layout.num_dim, layout.num_metrics, self.counts[b]))
            .collect();
    }

    fn build_group(
        &mut self,
        inv_scale: &[f64],
        out: &mut OutputWriter,
        mut cells: Option<&mut DirWriter>,
    ) -> Result<usize, BpannError> {
        let (g0, _) = self.groups[self.pass - 1];
        let mut built = 0;
        for (k, batch) in std::mem::take(&mut self.group_rows).into_iter().enumerate() {
            let mut idx: Vec<usize> = (0..batch.len()).collect();
            let leaf_start = out.num_leaves();
            self.roots[g0 + k] = build_in_mem_rec(&batch, &mut idx, inv_scale, out)?;
            if let (Some(w), Some(cell)) = (cells.as_deref_mut(), self.stree.cells.get(g0 + k)) {
                let leaves = out.num_leaves() - leaf_start;
                w.push(&DirEntry { cell: cell.clone(), leaf_start, leaves, rows: batch.len() as u64 })?;
            }
            built += batch.len();
        }
        Ok(built)
    }

    pub(crate) fn step(
        &mut self,
        in_runs: &[LsmRun],
        inv_scale: &[f64],
        out: &mut OutputWriter,
        step_rows: usize,
        cells: Option<&mut DirWriter>,
    ) -> Result<ScanOutcome, BpannError> {
        let layout = out.layout;
        let limit = if self.pass == 0 {
            step_rows
        } else {
            self.start_group(&layout);
            usize::MAX
        };
        let scanned = self.scan_rows(in_runs, &layout, limit)?;
        if self.run_idx < in_runs.len() {
            return Ok(ScanOutcome::Progressed((scanned / 2).max(512)));
        }
        self.run_idx = 0;
        self.leaf_idx = 0;
        self.leaf_seq = 0;
        self.reader = None;
        let built = if self.pass == 0 {
            if self.counts.iter().any(|&c| c > self.max_group_rows) {
                return Ok(ScanOutcome::TooSkewed);
            }
            self.groups = group_buckets(&self.counts, self.max_group_rows);
            0
        } else {
            self.build_group(inv_scale, out, cells)?
        };
        self.pass += 1;
        if self.pass > self.groups.len() {
            return Ok(ScanOutcome::Built(self.stree.stitch(self.stree.root, &self.roots, out)?));
        }
        Ok(ScanOutcome::Progressed((scanned / 2 + built).max(512)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::bucket_io::{LeafFill, NodeLayout, RunFormat, RunMedium};
    use crate::lsm::build::build_run;
    use tempfile::TempDir;

    #[test]
    fn a_bucket_above_the_row_cap_reports_too_skewed_after_the_counting_pass() {
        let dir = TempDir::new().unwrap();
        let layout = LeafLayout::new(2, 1);
        let inv = [1.0, 1.0];
        let disk = RunFormat {
            medium: RunMedium::Disk,
            fill: LeafFill::Full,
            nodes: NodeLayout::Blocked,
        };
        let runs: Vec<LsmRun> = (0..2u32)
            .map(|r| {
                let mut rows = RowBatch::with_capacity(2, 1, 3_000);
                for i in 0..3_000u32 {
                    let v = f64::from(i % 97) / 97.0;
                    rows.push(r * 3_000 + i, &[v, 1.0 - v], &[v]);
                }
                build_run(dir.path(), u64::from(r), layout, &rows, &[], &inv, disk).unwrap()
            })
            .collect();
        let mut sample = RowBatch::with_capacity(2, 1, 64);
        for i in 0..64 {
            let v = f64::from(i) / 64.0;
            sample.push(i as u32, &[v, 1.0 - v], &[v]);
        }
        let stree = SampleTree::build(&sample, &inv, 1);
        let mut merge = ScanMerge::new(stree, 2, 1_000);
        let (pn, pl) = (dir.path().join("o.nodes"), dir.path().join("o.leaves"));
        let mut out = OutputWriter::new(&pn, &pl, layout).unwrap();
        let outcome = loop {
            match merge.step(&runs, &inv, &mut out, 512, None).unwrap() {
                ScanOutcome::Progressed(_) => continue,
                other => break other,
            }
        };
        assert!(matches!(outcome, ScanOutcome::TooSkewed));
        assert_eq!(merge.counts.iter().sum::<usize>(), 6_000);
    }

    #[test]
    fn bucket_mask_selects_the_group_range() {
        assert_eq!(bucket_mask(0, 0), 0);
        assert_eq!(bucket_mask(0, 3), 0b111);
        assert_eq!(bucket_mask(2, 4), 0b1100);
        assert_eq!(bucket_mask(60, 64), 0xF000_0000_0000_0000);
        assert_eq!(bucket_mask(0, 64), u64::MAX);
    }

    #[test]
    fn group_buckets_covers_every_bucket_in_order_within_the_row_cap() {
        let counts = [5, 0, 7, 3, 9, 1, 0, 0];
        let groups = group_buckets(&counts, 10);
        assert_eq!(groups, vec![(0, 2), (2, 4), (4, 8)]);
        for &(a, b) in &groups {
            assert!(counts[a..b].iter().sum::<usize>() <= 10);
        }
        assert_eq!(group_buckets(&[0, 0], 10), vec![(0, 2)]);
        assert_eq!(group_buckets(&[10, 10], 10), vec![(0, 1), (1, 2)]);
    }
}
