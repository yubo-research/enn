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
    let d = run.layout.num_dim;
    let mut r = DirReader::open(&cells_path(&run.path_nodes)).unwrap();
    let g = r.grid.clone();
    let mut buf = vec![0u8; run.layout.page_bytes];
    let (mut lo, mut hi) = (vec![0.0; d], vec![0.0; d]);
    let mut ids = Vec::with_capacity(run.num_rows);
    let (mut next_leaf, mut total, mut prev) = (0u64, 0u64, None);
    while let Some(e) = r.pop().unwrap() {
        assert_eq!(e.leaf_start, next_leaf);
        next_leaf += e.leaves;
        total += e.rows;
        let mut got = RowBatch::with_capacity(d, 1, 0);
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

/// Rows the compactor builds in memory at `D`; a merge of more rows takes a disk path.
const IN_MEM_ROWS: usize = crate::lsm::profile::in_mem_build_rows(D, 1);

/// Rows per input run of the skewed test. Each first-level merge sees `4 * PER_RUN` rows,
/// the smallest round count above `IN_MEM_ROWS`, so it takes the partitioned path that writes cells.
const PER_RUN: usize = 33_000;
const _: () = assert!(4 * PER_RUN > IN_MEM_ROWS);

/// Rows per input run of the cell-run fixture: the fewest for which the second-level merge
/// (`8 * CELL_PER_RUN` rows) exceeds `IN_MEM_ROWS`. Each first-level merge (`4 * CELL_PER_RUN`)
/// fits in memory and writes its cell directory on the small path, which halves the fixture's
/// rows compared with first-level merges that must themselves exceed `IN_MEM_ROWS`.
const CELL_PER_RUN: usize = IN_MEM_ROWS / 8 + 1;
const _: () = assert!(4 * CELL_PER_RUN <= IN_MEM_ROWS && 8 * CELL_PER_RUN > IN_MEM_ROWS);

/// Two first-level merges (generations 1-4 and 5-8) whose outputs carry cell directories.
fn cell_runs(dir: &Path) -> (LsmRun, LsmRun) {
    let (a, pa) = merge(dir, disk_runs(dir, 1, 4, CELL_PER_RUN), 50);
    let (b, pb) = merge(dir, disk_runs(dir, 5, 4, CELL_PER_RUN), 51);
    assert_eq!((pa.as_slice(), pb.as_slice()), (&["small", "finished"][..], &["small", "finished"][..]));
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
    let first = CELL_PER_RUN as u32;
    assert_eq!(check_directory(&c), (first..first + 8 * CELL_PER_RUN as u32).collect::<Vec<_>>());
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
    assert!(n >= 8 * CELL_PER_RUN / CELL_ROWS, "{n} cells");
}

#[test]
fn a_metric_change_falls_back_to_temp_files_and_realigns_the_output() {
    let dir = TempDir::new().unwrap();
    let (a, b) = cell_runs(dir.path());
    let inv = vec![8.0, 0.25, 1.0, 2.0];
    let (c, pc) = merge_with(dir.path(), vec![a, b], 52, inv.clone());
    assert!(!pc.contains(&"cells") && c.has_cells, "{pc:?}");
    let first = CELL_PER_RUN as u32;
    assert_eq!(check_directory(&c), (first..first + 8 * CELL_PER_RUN as u32).collect::<Vec<_>>());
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
    // The second input only needs a cell directory, which the small path also writes.
    let (b, pb) = merge(dir.path(), skewed_runs(dir.path(), 5, CELL_PER_RUN), 51);
    assert!(pa.contains(&"partition") || pa.contains(&"scan"), "{pa:?}");
    assert!(a.has_cells && b.has_cells, "{pa:?} {pb:?}");
    let first = PER_RUN as u32;
    assert_eq!(check_directory(&a), (first..first + 4 * PER_RUN as u32).collect::<Vec<_>>());
    let job = CompactionJob::start(1, vec![a, b], dir.path().to_path_buf(), 52, LeafLayout::new(D, 1), vec![1.0; D]).unwrap();
    assert_eq!(job.phase_name(), "cells");
}

#[test]
fn high_dim_cell_merge_handles_boundary_crossing_and_matches_exact_rows() {
    use crate::lsm::cell_dir::DirWriter;
    use crate::lsm::cell_emit::{emit, Emit};
    use crate::lsm::cell_merge::{CellMerge, CellOutcome};
    use crate::lsm::dyadic::Grid;
    use crate::lsm::output::OutputWriter;
    use crate::lsm::run::run_paths;

    let dir = TempDir::new().unwrap();
    let d = 1_000;
    let layout = LeafLayout::new(d, 1);
    let mut inv = vec![0.125; d];
    for w in inv.iter_mut().take(5) {
        *w = 64.0;
    }
    let grid = Grid::from_inv_scale(&inv);
    let build_cell_run = |gen: u64, n: usize, id0: usize, cross_zero: bool| {
        let mut s = gen.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let mut next = move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut b = RowBatch::with_capacity(d, 1, n);
        let mut lo = vec![f64::INFINITY; d];
        let mut hi = vec![f64::NEG_INFINITY; d];
        for i in 0..n {
            let mut x: Vec<f64> = (0..d).map(|_| next()).collect();
            if cross_zero && i == 0 {
                x[883] = -1e-7;
            }
            for j in 0..d {
                lo[j] = lo[j].min(x[j]);
                hi[j] = hi[j].max(x[j]);
            }
            b.push((id0 + i) as u32, &x, &[next()]);
        }
        let (pn, pl) = run_paths(dir.path(), gen);
        let mut out = OutputWriter::new(&pn, &pl, layout).unwrap();
        let mut dir_w = DirWriter::create(&cells_path(&pn), &grid).unwrap();
        let cover = grid.smallest_holding(&lo, &hi).unwrap();
        let mut idx: Vec<usize> = (0..n).collect();
        let root = emit(&grid, &cover, &b, &mut idx, &mut Emit { inv_scale: &inv, out: &mut out, dir: &mut dir_w }).unwrap().unwrap();
        dir_w.finish().unwrap();
        let mut run = out.into_run(n, root).unwrap();
        run.has_cells = true;
        run
    };
    let per = 1_100;
    let mut a = build_cell_run(10, per, 0, true);
    let b = build_cell_run(20, per, per, false);
    for v in &mut a.bbox_max {
        *v = (*v).min(0.49);
    }
    let (pn, pl) = run_paths(dir.path(), 30);
    let mut out = OutputWriter::new(&pn, &pl, layout).unwrap();
    let runs = [a, b];
    let mut cm = CellMerge::open(&runs, &out, grid).unwrap().expect("cell merge opens");
    let root = loop {
        if let CellOutcome::Built(r) = cm.step(&runs, &inv, &mut out).unwrap() {
            break r;
        }
    };
    let mut merged = out.into_run(2 * per, root).unwrap();
    merged.has_cells = true;
    assert_eq!(cm.rows_out(), 2 * per);
    assert_eq!(check_directory(&merged), (0..(2 * per) as u32).collect::<Vec<_>>());
}
