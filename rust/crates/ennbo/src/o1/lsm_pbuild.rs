use std::cell::Cell;
use std::path::Path;

use super::lsm_key::Frame;
use super::lsm_keying::Keying;
use super::lsm_merge::{MergeIo, Stream};
use super::lsm_pacer::{Pacer, PtSpec};
use super::lsm_ptree::{Layout, Top};
use super::lsm_run::{block_row, remove_run, Run, RunMeta, RunWriter, Shape};
use crate::error::ENNError;

const PART_BUF: usize = 32 << 10;
const MAX_DEPTH: u32 = 8;

fn env_num(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok()).map_or(default, |v| v as usize)
}

pub(crate) fn ptree_selected() -> bool {
    std::env::var("ENN_LSM_LAYOUT").is_ok_and(|v| v == "ptree" || v == "kd")
}

pub(crate) fn ptree_axis() -> bool {
    std::env::var("ENN_LSM_LAYOUT").is_ok_and(|v| v == "kd")
}

struct Sampler {
    cap: usize,
    d: usize,
    seen: u64,
    state: u64,
    rows: Vec<f64>,
}

impl Sampler {
    fn new(cap: usize, d: usize, seed: u64) -> Self {
        Self { cap: cap.max(2), d, seen: 0, state: seed | 1, rows: Vec::new() }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn offer(&mut self, x: &[f64]) {
        self.seen += 1;
        if self.rows.len() < self.cap * self.d {
            self.rows.extend_from_slice(x);
            return;
        }
        let j = (self.next() % self.seen) as usize;
        if j < self.cap {
            self.rows[j * self.d..(j + 1) * self.d].copy_from_slice(x);
        }
    }
}

pub(crate) struct PtBuild<'a> {
    pub dir: &'a Path,
    pub shape: Shape,
    pub keying: &'a Keying,
    pub frame: &'a Frame,
    pub axis: bool,
    pub next_tmp: u64,
    pub pace: Option<&'a Pacer>,
    pub credit: Cell<u64>,
}

pub(crate) fn mem_rows_of(shape: &Shape) -> u64 {
    (env_num("ENN_PT_MEM", 4 << 20) / shape.row_bytes()).max(2 * shape.per) as u64
}

fn fan_of(rows: u64, mem: u64) -> u64 {
    (2 * rows).div_ceil(mem).next_power_of_two().clamp(2, env_num("ENN_PT_F", 64).max(2) as u64)
}

pub(crate) fn work_rows(shape: &Shape, rows: u64) -> u64 {
    let mem = mem_rows_of(shape);
    let (mut m, mut passes) = (rows, 1);
    while m > mem && passes <= MAX_DEPTH as u64 {
        m /= fan_of(m, mem);
        passes += 1;
    }
    rows * passes
}

fn total_rows(runs: &[Run]) -> u64 {
    runs.iter().map(|r| r.meta.rows).sum()
}

impl<'a> PtBuild<'a> {
    pub(crate) fn paced(spec: &'a PtSpec, pace: &'a Pacer, credit: u64) -> Self {
        let (dir, shape, keying, frame, axis, next_tmp) = (&spec.dir, spec.shape, &spec.keying, &spec.frame, spec.axis, spec.next_tmp);
        Self { dir, shape, keying, frame, axis, next_tmp, pace: Some(pace), credit: Cell::new(credit) }
    }

    fn tick(&self) -> Result<(), ENNError> {
        let Some(p) = self.pace else {
            return Ok(());
        };
        while self.credit.get() == 0 {
            self.credit.set(p.take()?);
        }
        self.credit.set(self.credit.get() - 1);
        Ok(())
    }

    fn layout(&self) -> Layout<'_> {
        Layout { d: self.shape.d, per: self.shape.per, scale: &self.frame.scale, axis: self.axis }
    }

    fn mem_rows(&self) -> u64 {
        mem_rows_of(&self.shape)
    }

    fn sample_rows(&self, fan: usize) -> usize {
        ((2usize << 20) / fan.max(1) / self.shape.row_bytes()).clamp(4, 4096)
    }

    pub(crate) fn build(&mut self, inputs: Vec<Run>, out_id: u64, level: u32) -> Result<(RunMeta, MergeIo), ENNError> {
        let mut io = MergeIo::default();
        let mut w = RunWriter::create(self.dir, out_id, self.shape, true)?;
        let sample = match total_rows(&inputs) > self.mem_rows() {
            true => self.sample_runs(&inputs, &mut io)?,
            false => Vec::new(),
        };
        self.place(inputs, sample, &mut w, &mut io, 0)?;
        let (rows, bytes) = w.finish()?;
        io.written += bytes;
        io.resorted += rows;
        Ok((RunMeta { id: out_id, level, rows, frame: self.frame.clone() }, io))
    }

    pub(crate) fn write_ordered(&self, w: &mut RunWriter, ids: &[u32], x: &[f64]) -> Result<(), ENNError> {
        let (d, m) = (self.shape.d, self.shape.m);
        let order = self.layout().order(x, w.rows());
        let mut z = vec![0.0; m];
        for i in order {
            let xi = &x[i * d..(i + 1) * d];
            if !self.keying.raw {
                self.keying.proj.project(xi, &self.frame.scale, &mut z);
            }
            w.push(ids[i], xi, self.keying.box_coords(xi, &z))?;
        }
        Ok(())
    }

    fn sample_runs(&self, runs: &[Run], io: &mut MergeIo) -> Result<Vec<f64>, ENNError> {
        let want = self.sample_rows(1);
        let blocks: usize = runs.iter().map(|r| self.shape.blocks(r.meta.rows)).sum();
        let stride = (blocks * self.shape.per / want).max(1);
        let (mut out, mut buf, mut x) = (Vec::new(), Vec::new(), vec![0.0; self.shape.d]);
        for run in runs {
            for b in (0..self.shape.blocks(run.meta.rows)).step_by(stride) {
                let n = run.read_blocks(&self.shape, b, b + 1, &mut buf)?;
                io.read += buf.len() as u64;
                for i in 0..n {
                    block_row(&self.shape, &buf, i, &mut x);
                    out.extend_from_slice(&x);
                }
            }
        }
        Ok(out)
    }

    fn for_each_row(&self, src: Vec<Run>, io: &mut MergeIo, mut f: impl FnMut(u32, &[f64]) -> Result<(), ENNError>) -> Result<(), ENNError> {
        for run in src {
            let mut st = Stream::new(run, &self.shape, 1 << 20);
            while st.advance(&self.shape, io)? {
                self.tick()?;
                f(st.id, &st.x)?;
            }
        }
        Ok(())
    }

    fn place(&mut self, src: Vec<Run>, sample: Vec<f64>, w: &mut RunWriter, io: &mut MergeIo, depth: u32) -> Result<(), ENNError> {
        let n = total_rows(&src);
        if n <= self.mem_rows() || depth >= MAX_DEPTH || sample.len() < 2 * self.shape.d {
            return self.place_chunks(src, w, io);
        }
        let fan = fan_of(n, self.mem_rows()) as usize;
        let top = Top::fit(&self.layout(), &sample, w.rows(), n, fan);
        let parts = self.route(src, &top, fan, io)?;
        for (part, samp) in parts {
            let id = part.meta.id;
            match part.meta.rows == n {
                true => self.place_chunks(vec![part], w, io)?,
                false => self.place(vec![part], samp, w, io, depth + 1)?,
            }
            remove_run(self.dir, id);
        }
        Ok(())
    }

    fn place_chunks(&self, src: Vec<Run>, w: &mut RunWriter, io: &mut MergeIo) -> Result<(), ENNError> {
        let cap = self.mem_rows() as usize;
        let (mut ids, mut x) = (Vec::with_capacity(cap), Vec::with_capacity(cap * self.shape.d));
        self.for_each_row(src, io, |id, row| {
            ids.push(id);
            x.extend_from_slice(row);
            if ids.len() == cap {
                self.write_ordered(w, &ids, &x)?;
                ids.clear();
                x.clear();
            }
            Ok(())
        })?;
        self.write_ordered(w, &ids, &x)
    }

    fn route(&mut self, src: Vec<Run>, top: &Top, fan: usize, io: &mut MergeIo) -> Result<Vec<(Run, Vec<f64>)>, ENNError> {
        let leaves = 1usize << top.depth;
        let mut writers = Vec::with_capacity(leaves);
        let mut samplers = Vec::with_capacity(leaves);
        for k in 0..leaves {
            let id = self.next_tmp;
            self.next_tmp += 1;
            writers.push((id, RunWriter::create_cap(self.dir, id, self.shape, false, PART_BUF)?));
            samplers.push(Sampler::new(self.sample_rows(fan), self.shape.d, id ^ k as u64));
        }
        let lay = self.layout();
        self.for_each_row(src, io, |id, row| {
            let k = top.route(&lay, row);
            samplers[k].offer(row);
            writers[k].1.push(id, row, &[])
        })?;
        let mut out = Vec::new();
        for ((id, w), s) in writers.into_iter().zip(samplers) {
            let (rows, bytes) = w.finish()?;
            io.written += bytes;
            if rows == 0 {
                remove_run(self.dir, id);
                continue;
            }
            let meta = RunMeta { id, level: 0, rows, frame: self.frame.clone() };
            out.push((Run::open_bare(self.dir, meta)?, s.rows));
        }
        Ok(out)
    }
}
