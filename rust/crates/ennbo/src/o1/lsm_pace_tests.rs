use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

use super::lsm_boxq::boxq_path;
use super::lsm_key::Frame;
use super::lsm_keying::Keying;
use super::lsm_pace::{window_of, Job, PtJob};
use super::lsm_pacer::PtSpec;
use super::lsm_pbuild::PtBuild;
use super::lsm_run::{run_path, Run, RunMeta, RunWriter, Shape};

const D: usize = 4;

fn spec(dir: &TempDir, next_tmp: u64) -> PtSpec {
    let keying = Keying::open(D, 5, false, true);
    let shape = Shape::new(D, keying.proj.m, keying.bdim(), 4096);
    PtSpec { dir: dir.path().to_path_buf(), shape, keying, frame: Frame { scale: vec![1.0, 2.0, 0.5, 1.0], ..Frame::default() }, axis: false, next_tmp }
}

fn inputs(sp: &PtSpec, rng: &mut StdRng) -> Vec<RunMeta> {
    (0..4u64)
        .map(|r| {
            let mut w = RunWriter::create(&sp.dir, r, sp.shape, false).unwrap();
            for i in 0..1500u32 {
                let x: Vec<f64> = (0..D).map(|_| rng.gen::<f64>()).collect();
                w.push(r as u32 * 1500 + i, &x, &[]).unwrap();
            }
            let (rows, _) = w.finish().unwrap();
            RunMeta { id: r, level: 0, rows, frame: sp.frame.clone() }
        })
        .collect()
}

fn open(sp: &PtSpec, metas: &[RunMeta]) -> Vec<Run> {
    metas.iter().map(|m| Run::open_bare(&sp.dir, m.clone()).unwrap()).collect()
}

#[test]
fn paced_pivot_build_writes_the_same_run_as_a_synchronous_build() {
    std::env::set_var("ENN_PT_MEM", "20000");
    std::env::set_var("ENN_PT_F", "4");
    let dir = TempDir::new().unwrap();
    let sp = spec(&dir, 1 << 40);
    let metas = inputs(&sp, &mut StdRng::seed_from_u64(9));
    let mut sync = PtBuild { dir: &sp.dir, shape: sp.shape, keying: &sp.keying, frame: &sp.frame, axis: false, next_tmp: 1 << 41, pace: None, credit: std::cell::Cell::new(0) };
    let (a, _) = sync.build(open(&sp, &metas), 100, 1).unwrap();
    let mut job = Job::Pt(PtJob::spawn(sp, open(&spec(&dir, 1 << 42), &metas), 101, 1, (0, 1)).unwrap());
    let (mut steps, mut last) = (0, job.left());
    assert!(last > 2 * 6000, "external build streams every row more than once");
    while job.step(7).unwrap().is_none() {
        steps += 1;
        assert!(job.left() <= last);
        last = job.left();
    }
    let (b, _) = job.finish().unwrap();
    assert!(steps > 1000, "the build advanced in small steps ({steps})");
    assert_eq!((a.rows, a.level), (b.rows, b.level));
    let read = |id| std::fs::read(run_path(dir.path(), id)).unwrap();
    assert_eq!(read(100), read(101));
    let leaves = |id| std::fs::read(boxq_path(dir.path(), id)).unwrap();
    assert_eq!(leaves(100), leaves(101));
    let temps = std::fs::read_dir(dir.path()).unwrap().count();
    assert_eq!(temps, 4 + 2 * 4, "inputs plus two runs with leaf boxes, upper boxes and codes; no partition files left");
}

#[test]
fn dropping_an_active_paced_build_removes_its_files() {
    std::env::set_var("ENN_PT_MEM", "20000");
    std::env::set_var("ENN_PT_F", "4");
    let dir = TempDir::new().unwrap();
    let sp = spec(&dir, 1 << 40);
    let metas = inputs(&sp, &mut StdRng::seed_from_u64(2));
    let mut job = Job::Pt(PtJob::spawn(sp, open(&spec(&dir, 1 << 40), &metas), 7, 1, (0, 1)).unwrap());
    assert!(job.step(3000).unwrap().is_none());
    drop(job);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 4);
}

#[test]
fn build_window_is_a_thirtieth_of_the_input_rows() {
    assert_eq!(window_of(3_000_000), 100_000);
    assert_eq!(window_of(29), 1);
    assert_eq!(window_of(0), 1);
}
