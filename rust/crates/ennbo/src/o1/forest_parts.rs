use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use super::forest_tree::Tree;

pub(crate) fn buffer_rows() -> usize {
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("ENN_O1_BUFFER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

pub(crate) fn io_marks() -> [u64; 2] {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let tail = stat.rsplit_once(')').map_or("", |(_, t)| t);
    let faults = tail
        .split_whitespace()
        .nth(9)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let read = io
        .lines()
        .find_map(|l| l.strip_prefix("read_bytes: "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    [faults, read]
}

pub(crate) fn diag_marks() -> [u64; 2] {
    if diag_on() {
        io_marks()
    } else {
        [0, 0]
    }
}

fn diag_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ENN_DIAG_FAULTS").is_some())
}

pub(crate) fn diag_faults() -> u64 {
    diag_marks()[0]
}

pub(crate) const FOREST_METRICS_FILE: &str = "o1f_metrics.json";

pub(crate) fn inverse(scale: &[f64]) -> Vec<f64> {
    scale.iter().map(|s| 1.0 / s).collect()
}

pub(crate) fn shadow_path(work_dir: &Path, t: usize) -> PathBuf {
    work_dir.join(format!("o1f_tree_{t}.new.bin"))
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ForestMetrics {
    pub version: u64,
    pub target: Vec<f64>,
    pub tree_scales: Vec<Vec<f64>>,
    pub repair: Option<(usize, Vec<f64>)>,
}

pub(crate) struct Repair {
    pub tree: usize,
    pub inv: Vec<f64>,
    pub shadow: Tree,
    pub cursor: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct RepairStats {
    pub started: u64,
    pub finished: u64,
    pub abandoned: u64,
    pub rows: u64,
}
