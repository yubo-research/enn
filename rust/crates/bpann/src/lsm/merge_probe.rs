use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::lsm::compact::{CompactionJob, StepOutcome};
use crate::lsm::leaf::LeafLayout;
use crate::lsm::profile::LsmProfile;
use crate::lsm::run::{self, LsmRun, RunShape};

fn cpu_s() -> f64 {
    let stat = fs::read_to_string("/proc/self/stat").unwrap();
    let rest = &stat[stat.rfind(')').unwrap() + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

fn io_bytes() -> (f64, f64) {
    let text = fs::read_to_string("/proc/self/io").unwrap();
    let get = |k: &str| {
        text.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split(": ").nth(1))
            .map_or(0.0, |v| v.trim().parse::<f64>().unwrap())
    };
    (get("read_bytes"), get("write_bytes"))
}

fn link_run(src: &Path, dst: &Path, meta: &serde_json::Value) -> (PathBuf, PathBuf) {
    let nodes = meta["nodes_name"].as_str().unwrap();
    let leaves = meta["leaves_name"].as_str().unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        if name == leaves || name.starts_with(nodes) {
            let to = dst.join(&name);
            let _ = fs::remove_file(&to);
            fs::hard_link(src.join(&name), &to).unwrap();
            let f = fs::File::open(&to).unwrap();
            run::fadvise_dontneed(&f, 0, 0);
        }
    }
    (dst.join(nodes), dst.join(leaves))
}

#[test]
#[ignore]
fn probe_merge() {
    let src = PathBuf::from(std::env::var("ENN_PROBE_INDEX").unwrap());
    let work = PathBuf::from(std::env::var("ENN_PROBE_WORK").unwrap());
    let level: usize = std::env::var("ENN_PROBE_LEVEL").unwrap().parse().unwrap();
    let count: usize = std::env::var("ENN_PROBE_RUNS").unwrap().parse().unwrap();
    fs::create_dir_all(&work).unwrap();
    let text = fs::read_to_string(src.join("pages.bin")).unwrap();
    let m: serde_json::Value = serde_json::from_str(&text).unwrap();
    let d = m["num_dim"].as_u64().unwrap() as usize;
    let layout = LeafLayout::new(d, m["num_metrics"].as_u64().unwrap() as usize);
    let runs: Vec<LsmRun> = m["levels"][level].as_array().unwrap()[..count]
        .iter()
        .map(|r| {
            let (pn, pl) = link_run(&src, &work, r);
            let f = |k: &str| r[k].as_f64().unwrap();
            let v = |k: &str| r[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let shape = RunShape {
                num_rows: f("num_rows") as usize,
                num_nodes: f("num_nodes") as usize,
                num_leaves: f("num_leaves") as usize,
                block_bytes: f("block_bytes") as usize,
                root: f("root") as u32,
                bbox_min: v("bbox_min"),
                bbox_max: v("bbox_max"),
            };
            LsmRun::open_shape(pn, pl, layout, shape).unwrap()
        })
        .collect();
    let rows: usize = runs.iter().map(|r| r.num_rows).sum();
    let (t0, c0, io0) = (Instant::now(), cpu_s(), io_bytes());
    let mut job =
        CompactionJob::start(level, runs, work.clone(), 9_999_999, layout, vec![1.0; d], LsmProfile::Lnn).unwrap();
    let mut acc: BTreeMap<&'static str, [f64; 5]> = BTreeMap::new();
    let mut last = (Instant::now(), cpu_s(), io_bytes());
    let mut record = |name: &'static str, last: &mut (Instant, f64, (f64, f64))| {
        let now = (Instant::now(), cpu_s(), io_bytes());
        let e = acc.entry(name).or_default();
        e[0] += (now.0 - last.0).as_secs_f64();
        e[1] += now.1 - last.1;
        e[2] += (now.2).0 - (last.2).0;
        e[3] += (now.2).1 - (last.2).1;
        e[4] += 1.0;
        *last = now;
    };
    record("start", &mut last);
    let out = loop {
        let name = job.phase_name();
        let (o, _) = job.step().unwrap();
        record(name, &mut last);
        if let StepOutcome::Done(run) = o {
            break run;
        }
    };
    let (wall, cpu, io) = (t0.elapsed().as_secs_f64(), cpu_s() - c0, io_bytes());
    for (k, e) in &acc {
        println!(
            "PHASE {k:10} wall {:8.2} s cpu {:8.2} s wait {:7.2} s read {:7.0} MB write {:7.0} MB steps {}",
            e[0], e[1], e[0] - e[1], e[2] / 1e6, e[3] / 1e6, e[4]
        );
    }
    println!(
        "PROBE rows {rows} wall {wall:.2} s cpu {cpu:.2} s wait {:.2} s us_per_row {:.3} cpu_us_per_row {:.3} read_B_per_row {:.1} write_B_per_row {:.1} out_leaves {}",
        wall - cpu,
        wall / rows as f64 * 1e6,
        cpu / rows as f64 * 1e6,
        (io.0 - io0.0) / rows as f64,
        (io.1 - io0.1) / rows as f64,
        out.path_leaves.display()
    );
}
