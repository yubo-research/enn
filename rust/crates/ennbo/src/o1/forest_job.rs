use super::forest_cut::NIL;
use super::forest_extern::{Sample, Scratch, Task};

pub(crate) enum Phase {
    Scan(Scan),
    Load {
        ids: Vec<u32>,
        at: usize,
        sample: Sample,
    },
    Build(Vec<Task>),
    Replay(usize),
    Free(Vec<u32>),
}

pub(crate) struct Job {
    pub anc: Vec<u32>,
    pub k: usize,
    pub late: Vec<(u32, usize)>,
    pub credit: i64,
    pub phase: Phase,
    pub inv: Vec<f64>,
    pub alpha: f64,
    pub scratch: Option<Scratch>,
    pub root: u32,
    pub rows: usize,
    pub dedupe: bool,
}

impl Job {
    pub(crate) fn new(anc: &[u32], scan: Scan, inv: &[f64], alpha: f64) -> Self {
        let dedupe = scan.start == u32::MAX;
        Self {
            anc: anc.to_vec(),
            k: 0,
            late: Vec::new(),
            credit: 0,
            phase: Phase::Scan(scan),
            inv: inv.to_vec(),
            alpha,
            scratch: None,
            root: NIL,
            rows: 0,
            dedupe,
        }
    }

    pub(crate) fn bulk(root: u32, n: usize, inv: &[f64], alpha: f64) -> Self {
        let mut job = Self::new(&[root], Scan::new(&[root], 0), inv, alpha);
        job.phase = Phase::Load {
            ids: (0..n as u32).collect(),
            at: 0,
            sample: Sample::default(),
        };
        job.rows = n;
        job
    }

    pub(crate) fn shared(&self, path: &[u32]) -> usize {
        path.iter()
            .zip(&self.anc)
            .take_while(|(a, b)| a == b)
            .count()
    }

    pub(crate) fn freezes(&self, shared: usize) -> bool {
        matches!(&self.phase, Phase::Scan(s) if s.i >= 1 && shared >= s.i)
    }

    pub(crate) fn covers(&self, shared: usize) -> bool {
        !matches!(self.phase, Phase::Scan(_) | Phase::Free(_)) && shared > self.k
    }

    pub(crate) fn log(&mut self, id: u32, shared: usize) {
        match self.phase {
            Phase::Scan(_) => self.late.push((id, shared)),
            Phase::Free(_) => {}
            _ if shared > self.k => self.late.push((id, shared)),
            _ => {}
        }
    }

    pub(crate) fn phase_index(&self) -> usize {
        match self.phase {
            Phase::Scan(_) => 0,
            Phase::Load { .. } => 1,
            Phase::Build(_) => 2,
            Phase::Replay(_) => 3,
            Phase::Free(_) => 4,
        }
    }

    pub(crate) fn size(&self) -> usize {
        match &self.phase {
            Phase::Scan(s) => s.ids.len(),
            _ => self.rows,
        }
    }

    pub(crate) fn found(&mut self, k: usize) {
        let mut ids = match std::mem::replace(&mut self.phase, Phase::Free(Vec::new())) {
            Phase::Scan(s) => s.ids,
            _ => Vec::new(),
        };
        self.late.retain(|&(_, m)| m > k);
        if self.dedupe && !self.late.is_empty() {
            let replayed: std::collections::HashSet<u32> = self.late.iter().map(|l| l.0).collect();
            ids.retain(|id| !replayed.contains(id));
        }
        ids.sort_unstable();
        self.rows = ids.len();
        self.k = k;
        self.phase = Phase::Load {
            ids,
            at: 0,
            sample: Sample::default(),
        };
    }
}

pub(crate) struct Scan {
    pub i: usize,
    pub below: Option<usize>,
    pub ids: Vec<u32>,
    pub stack: Vec<u32>,
    pub start: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScanStep {
    Busy,
    Found(usize),
    Balanced,
    Broken,
}

impl Scan {
    pub(crate) fn new(anc: &[u32], start: u32) -> Self {
        let i = anc.len() - 1;
        Self {
            i,
            below: None,
            ids: Vec::new(),
            stack: vec![anc[i]],
            start,
        }
    }
}
