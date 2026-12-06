use std::path::Path;

use tempfile::TempDir;

use crate::lsm::page_sink::RunMedium;
use crate::lsm::build::build_run;
use crate::lsm::cell_dir::DirReader;
use crate::lsm::cell_emit::CELL_ROWS;
use crate::lsm::compact::{CompactionJob, StepOutcome};
use crate::lsm::leaf::{unpack_leaf, LeafLayout, RowBatch};
use crate::lsm::node_id::cells_path;
use crate::lsm::run::LsmRun;

const D: usize = 4;

fn rows(seed: u64, n: usize, id0: usize) -> RowBatch {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut b = RowBatch::with_capacity(D, 1, n);
    for i in 0..n {
        let x = [next(), next() * 3.0 - 1.0, next() * next(), next()];
        b.push((id0 + i) as u32, &x, &[next()]);
    }
    b
}

fn merge(dir: &Path, runs: Vec<LsmRun>, gen: u64) -> (LsmRun, Vec<&'static str>) {
    merge_with(dir, runs, gen, vec![1.0; D])
}

fn merge_with(dir: &Path, runs: Vec<LsmRun>, gen: u64, inv: Vec<f64>) -> (LsmRun, Vec<&'static str>) {
    let layout = LeafLayout::new(D, 1);
    let mut job = CompactionJob::start(1, runs, dir.to_path_buf(), gen, layout, inv).unwrap();
    let mut phases = vec![job.phase_name()];
    loop {
        let (o, _) = job.step().unwrap();
        if phases.last() != Some(&job.phase_name()) {
            phases.push(job.phase_name());
        }
        if let StepOutcome::Done(run) = o {
            return (*run, phases);
        }
    }
}

fn disk_runs(dir: &Path, first_gen: u64, count: u64, per: usize) -> Vec<LsmRun> {
    let disk = RunMedium::Disk;
    let layout = LeafLayout::new(D, 1);
    (first_gen..first_gen + count)
        .map(|g| build_run(dir, g, layout, &rows(g, per, g as usize * per), &[], &[1.0; D], disk).unwrap())
        .collect()
}

/// Walks the run's cell directory, checks that cells tile the leaves in order, that every
/// row lies in its cell, and that no cell nests in its predecessor. Returns all row ids, sorted.
fn check_directory(run: &LsmRun) -> Vec<u32> {
    let mut r = DirReader::open(&cells_path(&run.path_nodes)).unwrap();
    let g = r.grid.clone();
    let mut buf = vec![0u8; run.layout.page_bytes];
    let (mut lo, mut hi) = (vec![0.0; D], vec![0.0; D]);
    let mut ids = Vec::with_capacity(run.num_rows);
    let (mut next_leaf, mut total, mut prev) = (0u64, 0u64, None);
    while let Some(e) = r.pop().unwrap() {
        assert_eq!(e.leaf_start, next_leaf);
        next_leaf += e.leaves;
        total += e.rows;
        let mut got = RowBatch::with_capacity(D, 1, 0);
        for l in e.leaf_start..e.leaf_start + e.leaves {
            run.read_leaf(l as u32, &mut buf).unwrap();
            unpack_leaf(&run.layout, &buf, &mut got);
        }
        assert_eq!(got.len() as u64, e.rows);
        for i in 0..got.len() {
            for (j, v) in got.x_row(i).iter().enumerate() {
                (lo[j], hi[j]) = (v - 1e-3, v + 1e-3);
            }
            assert!(g.meets_box(&e.cell, &lo, &hi), "row outside its cell");
        }
        ids.extend_from_slice(&got.ids);
        if let Some(p) = prev.replace(e.cell.clone()) {
            assert!(!g.contains(&e.cell, &p) && !g.contains(&p, &e.cell));
        }
    }
    assert_eq!((next_leaf, total), (run.num_leaves as u64, run.num_rows as u64));
    ids.sort_unstable();
    ids
}

/// Rows per input run. Each first-level merge sees `4 * PER_RUN` rows, the smallest
/// round count above `SUB_BUILD_MAX`, so it takes the partitioned path that writes cells.
const PER_RUN: usize = 33_000;
const _: () = assert!(4 * PER_RUN > crate::lsm::profile::SUB_BUILD_MAX);

/// Two first-level merges (generations 1-4 and 5-8) whose outputs carry cell directories.
fn cell_runs(dir: &Path) -> (LsmRun, LsmRun) {
    let (a, pa) = merge(dir, disk_runs(dir, 1, 4, PER_RUN), 50);
    let (b, pb) = merge(dir, disk_runs(dir, 5, 4, PER_RUN), 51);
    assert!(!pa.contains(&"cells") && !pb.contains(&"cells"), "{pa:?} {pb:?}");
    assert!(a.has_cells && b.has_cells);
    (a, b)
}

#[test]
fn aligned_runs_merge_cell_by_cell_without_temp_files_and_keep_every_row() {
    let dir = TempDir::new().unwrap();
    let (a, b) = cell_runs(dir.path());
    let (c, pc) = merge(dir.path(), vec![a, b], 52);
    assert_eq!(pc, vec!["cells", "finished"]);
    assert!(c.has_cells);
    let first = PER_RUN as u32;
    assert_eq!(check_directory(&c), (first..first + 8 * PER_RUN as u32).collect::<Vec<_>>());
    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("lsm_tmp_"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    // The cell-by-cell output still respects the per-cell row target.
    let mut r = DirReader::open(&cells_path(&c.path_nodes)).unwrap();
    let mut n = 0;
    while let Some(e) = r.pop().unwrap() {
        assert!(e.rows as usize <= CELL_ROWS, "cell of {} rows exceeds {CELL_ROWS}", e.rows);
        n += 1;
    }
    assert!(n >= 8 * PER_RUN / CELL_ROWS, "{n} cells");
}

#[test]
fn a_metric_change_falls_back_to_temp_files_and_realigns_the_output() {
    let dir = TempDir::new().unwrap();
    let (a, b) = cell_runs(dir.path());
    let inv = vec![8.0, 0.25, 1.0, 2.0];
    let (c, pc) = merge_with(dir.path(), vec![a, b], 52, inv.clone());
    assert!(!pc.contains(&"cells") && c.has_cells, "{pc:?}");
    let first = PER_RUN as u32;
    assert_eq!(check_directory(&c), (first..first + 8 * PER_RUN as u32).collect::<Vec<_>>());
    let r = DirReader::open(&cells_path(&c.path_nodes)).unwrap();
    assert_eq!(r.grid, crate::lsm::dyadic::Grid::from_inv_scale(&inv));
}

fn clustered_rows(seed: u64, n: usize, id0: usize) -> RowBatch {
    let spread = rows(seed, n, id0);
    let mut b = RowBatch::with_capacity(D, 1, n);
    for i in 0..n {
        let x: Vec<f64> = spread.x_row(i).iter().map(|v| 0.37 + 1e-3 * v).collect();
        b.push(spread.ids[i], &x, &spread.ys[i..i + 1]);
    }
    b
}

/// One run spread over the space and three packed into a tiny cluster, as an optimizer's
/// early and late observations are.
fn skewed_runs(dir: &Path, first_gen: u64, per: usize) -> Vec<LsmRun> {
    let layout = LeafLayout::new(D, 1);
    (first_gen..first_gen + 4)
        .map(|g| {
            let id0 = g as usize * per;
            let batch = if g == first_gen { rows(g, per, id0) } else { clustered_rows(g, per, id0) };
            build_run(dir, g, layout, &batch, &[], &[1.0; D], RunMedium::Disk).unwrap()
        })
        .collect()
}

#[test]
fn skewed_runs_keep_a_complete_cell_directory_and_then_merge_cell_by_cell() {
    let dir = TempDir::new().unwrap();
    let (a, pa) = merge(dir.path(), skewed_runs(dir.path(), 1, PER_RUN), 50);
    let (b, pb) = merge(dir.path(), skewed_runs(dir.path(), 5, PER_RUN), 51);
    assert!(a.has_cells && b.has_cells, "{pa:?} {pb:?}");
    let first = PER_RUN as u32;
    assert_eq!(check_directory(&a), (first..first + 4 * PER_RUN as u32).collect::<Vec<_>>());
    let job = CompactionJob::start(1, vec![a, b], dir.path().to_path_buf(), 52, LeafLayout::new(D, 1), vec![1.0; D]).unwrap();
    assert_eq!(job.phase_name(), "cells");
}
