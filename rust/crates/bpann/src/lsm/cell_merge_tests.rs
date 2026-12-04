use std::path::Path;

use tempfile::TempDir;

use crate::lsm::bucket_io::{LeafFill, NodeLayout, RunFormat, RunMedium};
use crate::lsm::build::build_run;
use crate::lsm::cell_dir::DirReader;
use crate::lsm::cell_emit::CELL_ROWS;
use crate::lsm::compact::{CompactionJob, StepOutcome};
use crate::lsm::leaf::{unpack_leaf, LeafLayout, RowBatch};
use crate::lsm::node_id::cells_path;
use crate::lsm::profile::LsmProfile;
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
    let mut job = CompactionJob::start(1, runs, dir.to_path_buf(), gen, layout, inv, LsmProfile::Lnn).unwrap();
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
    let disk = RunFormat { medium: RunMedium::Disk, fill: LeafFill::Full, nodes: NodeLayout::Blocked };
    let layout = LeafLayout::new(D, 1);
    (first_gen..first_gen + count)
        .map(|g| build_run(dir, g, layout, &rows(g, per, g as usize * per), &[], &[1.0; D], disk).unwrap())
        .collect()
}

fn check_directory(run: &LsmRun) {
    let mut r = DirReader::open(&cells_path(&run.path_nodes)).unwrap();
    let g = r.grid.clone();
    let mut buf = vec![0u8; run.layout.page_bytes];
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
            let lo: Vec<f64> = got.x_row(i).iter().map(|v| v - 1e-3).collect();
            let hi: Vec<f64> = got.x_row(i).iter().map(|v| v + 1e-3).collect();
            assert!(g.meets_box(&e.cell, &lo, &hi), "row outside its cell");
        }
        if let Some(p) = prev.replace(e.cell.clone()) {
            assert!(!g.contains(&e.cell, &p) && !g.contains(&p, &e.cell));
        }
    }
    assert_eq!((next_leaf, total), (run.num_leaves as u64, run.num_rows as u64));
}

fn all_ids(run: &LsmRun) -> Vec<u32> {
    let mut buf = vec![0u8; run.layout.page_bytes];
    let mut b = RowBatch::with_capacity(D, 1, 0);
    for l in 0..run.num_leaves {
        run.read_leaf(l as u32, &mut buf).unwrap();
        unpack_leaf(&run.layout, &buf, &mut b);
    }
    let mut ids = b.ids;
    ids.sort_unstable();
    ids
}

#[test]
fn aligned_runs_merge_cell_by_cell_without_temp_files_and_keep_every_row() {
    let dir = TempDir::new().unwrap();
    let (a, pa) = merge(dir.path(), disk_runs(dir.path(), 1, 4, 40_000), 50);
    let (b, pb) = merge(dir.path(), disk_runs(dir.path(), 5, 4, 40_000), 51);
    assert!(!pa.contains(&"cells") && !pb.contains(&"cells"), "{pa:?}");
    assert!(a.has_cells && b.has_cells);
    check_directory(&a);
    check_directory(&b);
    let (c, pc) = merge(dir.path(), vec![a, b], 52);
    assert_eq!(pc, vec!["cells", "finished"]);
    assert!(c.has_cells);
    check_directory(&c);
    assert_eq!(all_ids(&c), (40_000u32..360_000).collect::<Vec<_>>());
    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("lsm_tmp_"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn cell_merge_output_cells_respect_the_row_target() {
    let dir = TempDir::new().unwrap();
    let (a, _) = merge(dir.path(), disk_runs(dir.path(), 1, 4, 40_000), 50);
    let (b, _) = merge(dir.path(), disk_runs(dir.path(), 5, 4, 40_000), 51);
    let (c, _) = merge(dir.path(), vec![a, b], 52);
    let mut r = DirReader::open(&cells_path(&c.path_nodes)).unwrap();
    let mut n = 0;
    while let Some(e) = r.pop().unwrap() {
        assert!(e.rows as usize <= CELL_ROWS);
        n += 1;
    }
    assert!(n >= 320_000 / CELL_ROWS, "{n} cells");
}

#[test]
fn a_metric_change_falls_back_to_temp_files_and_realigns_the_output() {
    let dir = TempDir::new().unwrap();
    let (a, _) = merge(dir.path(), disk_runs(dir.path(), 1, 4, 40_000), 50);
    let (b, _) = merge(dir.path(), disk_runs(dir.path(), 5, 4, 40_000), 51);
    let inv = vec![8.0, 0.25, 1.0, 2.0];
    let (c, pc) = merge_with(dir.path(), vec![a, b], 52, inv.clone());
    assert!(!pc.contains(&"cells") && c.has_cells, "{pc:?}");
    check_directory(&c);
    assert_eq!(all_ids(&c).len(), 320_000);
    let r = DirReader::open(&cells_path(&c.path_nodes)).unwrap();
    assert_eq!(r.grid, crate::lsm::dyadic::Grid::from_inv_scale(&inv));
}
