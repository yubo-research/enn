use std::fs::File;
use std::os::unix::fs::FileExt;

use crate::error::BpannError;
use crate::lsm::cell_dir::{DirEntry, DirReader, DirWriter};
use crate::lsm::cell_emit::{emit, join, split_rows, Emit, HELD_UNITS};
use crate::lsm::dyadic::{Cell, Grid};
use crate::lsm::leaf::{unpack_leaf, RowBatch};
use crate::lsm::node_id::cells_path;
use crate::lsm::output::OutputWriter;
use crate::lsm::profile::in_mem_build_rows;
use crate::lsm::run::{self, LsmRun, Readahead};

const LOOKAHEAD: usize = 64;
const INPUT_READAHEAD: u64 = 2 << 20;

enum Stage {
    Enter,
    AwaitLeft,
    AwaitRight(Option<u32>),
}

struct Frame {
    cell: Cell,
    held: RowBatch,
    stage: Stage,
}

struct Input {
    dir: DirReader,
    ahead: Readahead,
    consumed: u64,
    stream: Option<File>,
}

pub(crate) struct CellMerge {
    grid: Grid,
    inputs: Vec<Input>,
    stack: Vec<Frame>,
    dir_out: Option<DirWriter>,
    root: Option<u32>,
    rows_out: usize,
    buf: Vec<u8>,
    span: Vec<u8>,
    unit_rows: usize,
}

pub(crate) enum CellOutcome {
    Progressed(usize),
    Built(u32),
}

struct DirSummary {
    cover: Cell,
    max_rows: usize,
}

fn summarize(run: &LsmRun, grid: &Grid) -> Result<Option<DirSummary>, BpannError> {
    let path = cells_path(&run.path_nodes);
    if !run.has_cells || run.leaves_file().is_none() || !path.exists() {
        return Ok(None);
    }
    let mut r = DirReader::open(&path)?;
    if r.grid != *grid {
        return Ok(None);
    }
    let (mut cover, mut max_rows, mut rows, mut next_leaf): (Option<Cell>, usize, usize, u64) = (None, 0, 0, 0);
    while let Some(e) = r.pop()? {
        if e.leaf_start != next_leaf {
            return Ok(None);
        }
        next_leaf = e.leaf_start + e.leaves;
        rows += e.rows as usize;
        max_rows = max_rows.max(e.rows as usize);
        cover = Some(cover.map_or_else(|| e.cell.clone(), |c| grid.common_ancestor(&c, &e.cell)));
    }
    let complete = rows == run.num_rows && next_leaf == run.num_leaves as u64;
    Ok(cover.filter(|_| complete).map(|cover| DirSummary { cover, max_rows }))
}

impl CellMerge {
    pub(crate) fn open(runs: &[LsmRun], out: &OutputWriter, grid: Grid) -> Result<Option<Self>, BpannError> {
        let mut cover: Option<Cell> = None;
        let mut held_worst = 0usize;
        for run in runs {
            let Some(s) = summarize(run, &grid)? else {
                return Ok(None);
            };
            held_worst += s.max_rows;
            cover = Some(cover.map_or(s.cover.clone(), |c| grid.common_ancestor(&c, &s.cover)));
        }
        let d = out.layout.num_dim;
        let unit_rows = in_mem_build_rows(d, out.layout.num_metrics);
        let Some(cover) = cover.filter(|_| held_worst <= HELD_UNITS * unit_rows) else {
            return Ok(None);
        };
        let mut inputs = Vec::with_capacity(runs.len());
        for run in runs {
            let dir = DirReader::open(&cells_path(&run.path_nodes))?;
            let stream = match run.leaves_file() {
                Some(_) => Some(File::open(&run.path_leaves).map_err(run::io_err)?),
                None => None,
            };
            inputs.push(Input { dir, ahead: Readahead::with_window(INPUT_READAHEAD), consumed: 0, stream });
        }
        let held = RowBatch::with_capacity(d, out.layout.num_metrics, 0);
        let dir_out = Some(DirWriter::create(&cells_path(out.path_nodes()), &grid)?);
        Ok(Some(Self {
            grid,
            inputs,
            stack: vec![Frame { cell: cover, held, stage: Stage::Enter }],
            dir_out,
            root: None,
            rows_out: 0,
            buf: vec![0u8; out.layout.page_bytes],
            span: Vec::new(),
            unit_rows,
        }))
    }

    pub(crate) fn step(
        &mut self,
        runs: &[LsmRun],
        inv_scale: &[f64],
        out: &mut OutputWriter,
    ) -> Result<CellOutcome, BpannError> {
        while let Some(f) = self.stack.last_mut() {
            if !matches!(f.stage, Stage::Enter) {
                return Err(BpannError::InvalidParameter("cell merge: frame not entered".into()));
            }
            let cell = f.cell.clone();
            let mut held = std::mem::replace(&mut f.held, RowBatch::with_capacity(0, 0, 0));
            self.absorb(runs, &cell, &mut held)?;
            let finer = self.finer_rows(&cell, self.unit_rows.saturating_sub(held.len()))?;
            if finer == Some(0) && held.is_empty() {
                self.skip_empty(&cell)?;
                self.stack.pop();
                self.deliver(None, out)?;
                continue;
            }
            if finer.is_some() || !self.grid.can_split(&cell) {
                held.reserve_rows(finer.unwrap_or(0));
                self.stack.pop();
                let work = self.unit(runs, &cell, held, inv_scale, out)?;
                return Ok(CellOutcome::Progressed(work.max(512)));
            }
            let (left, right) = split_rows(&self.grid, held, &cell);
            let f = self.stack.last_mut().unwrap();
            f.held = right;
            f.stage = Stage::AwaitLeft;
            let child = self.grid.child(&cell, true);
            self.stack.push(Frame { cell: child, held: left, stage: Stage::Enter });
        }
        let root = self.root.ok_or_else(|| BpannError::InvalidParameter("cell merge: empty output".into()))?;
        self.dir_out.take().map(DirWriter::finish).transpose()?;
        for (input, run) in self.inputs.iter_mut().zip(runs) {
            if input.dir.peek(0)?.is_some() {
                return Err(BpannError::InvalidParameter("cell merge: unconsumed input cells".into()));
            }
            if let Some(f) = run.leaves_file() {
                run::fadvise_dontneed(f, 0, input.consumed);
            }
        }
        Ok(CellOutcome::Built(root))
    }

    pub(crate) fn rows_out(&self) -> usize {
        self.rows_out
    }

    fn deliver(&mut self, mut res: Option<u32>, out: &mut OutputWriter) -> Result<(), BpannError> {
        loop {
            let Some(p) = self.stack.last_mut() else {
                self.root = res;
                return Ok(());
            };
            match p.stage {
                Stage::AwaitLeft => {
                    p.stage = Stage::AwaitRight(res);
                    let held = std::mem::replace(&mut p.held, RowBatch::with_capacity(0, 0, 0));
                    let cell = self.grid.child(&p.cell, false);
                    self.stack.push(Frame { cell, held, stage: Stage::Enter });
                    return Ok(());
                }
                Stage::AwaitRight(left) => {
                    let cell = p.cell.clone();
                    self.stack.pop();
                    res = join(&self.grid, &cell, left, res, out)?;
                }
                Stage::Enter => return Err(BpannError::InvalidParameter("cell merge: bad frame".into())),
            }
        }
    }

    fn absorb(&mut self, runs: &[LsmRun], cell: &Cell, held: &mut RowBatch) -> Result<(), BpannError> {
        for (i, run) in runs.iter().enumerate() {
            while self.inputs[i].dir.peek(0)?.is_some_and(|e| self.grid.contains(&e.cell, cell)) {
                let e = self.inputs[i].dir.pop()?.unwrap();
                self.load(run, i, &e, held)?;
            }
        }
        Ok(())
    }

    fn skip_empty(&mut self, cell: &Cell) -> Result<(), BpannError> {
        for input in &mut self.inputs {
            while input.dir.peek(0)?.is_some_and(|e| self.grid.contains(cell, &e.cell)) {
                input.dir.pop()?;
            }
        }
        Ok(())
    }

    fn finer_rows(&mut self, cell: &Cell, budget: usize) -> Result<Option<usize>, BpannError> {
        let mut sum = 0usize;
        for input in &mut self.inputs {
            for j in 0..=LOOKAHEAD {
                let Some(e) = input.dir.peek(j)? else { break };
                if !self.grid.contains(cell, &e.cell) {
                    break;
                }
                sum += e.rows as usize;
                if j == LOOKAHEAD || sum > budget {
                    return Ok(None);
                }
            }
        }
        Ok(Some(sum))
    }

    fn load(&mut self, run: &LsmRun, i: usize, e: &DirEntry, batch: &mut RowBatch) -> Result<(), BpannError> {
        let page = run.layout.page_bytes as u64;
        let input = &mut self.inputs[i];
        match &input.stream {
            Some(f) => {
                input.ahead.advance(f, e.leaf_start * page, run.num_leaves as u64 * page);
                let span = (e.leaves * page) as usize;
                self.span.resize(span, 0);
                f.read_exact_at(&mut self.span, e.leaf_start * page).map_err(run::io_err)?;
                for leaf in self.span.chunks_exact(page as usize) {
                    unpack_leaf(&run.layout, leaf, batch);
                }
            }
            None => {
                for leaf in e.leaf_start..e.leaf_start + e.leaves {
                    run.read_leaf(leaf as u32, &mut self.buf)?;
                    unpack_leaf(&run.layout, &self.buf, batch);
                }
            }
        }
        input.consumed = (e.leaf_start + e.leaves) * page;
        Ok(())
    }

    fn unit(
        &mut self,
        runs: &[LsmRun],
        cell: &Cell,
        mut batch: RowBatch,
        inv_scale: &[f64],
        out: &mut OutputWriter,
    ) -> Result<usize, BpannError> {
        for (i, run) in runs.iter().enumerate() {
            while self.inputs[i].dir.peek(0)?.is_some_and(|e| self.grid.contains(cell, &e.cell)) {
                let e = self.inputs[i].dir.pop()?.unwrap();
                self.load(run, i, &e, &mut batch)?;
            }
            if let Some(f) = run.leaves_file() {
                run::fadvise_dontneed(f, 0, self.inputs[i].consumed);
            }
        }
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        let dir = self.dir_out.as_mut().expect("cell directory writer");
        let res = emit(&self.grid, cell, &batch, &mut idx, &mut Emit { inv_scale, out, dir })?;
        self.rows_out += batch.len();
        self.deliver(res, out)?;
        Ok(batch.len())
    }
}
