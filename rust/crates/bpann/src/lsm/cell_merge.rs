use std::fs::File;
use std::os::unix::fs::FileExt;

use crate::error::BpannError;
use crate::lsm::cell_dir::{DirEntry, DirReader, DirWriter};
use crate::lsm::cell_emit::{cell_unit_rows, emit, join, split_rows, Emit, HELD_UNITS};
use crate::lsm::dyadic::{Cell, Grid};
use crate::lsm::coords;
use crate::lsm::leaf::RowBatch;
use crate::lsm::node_id::cells_path;
use crate::lsm::output::OutputWriter;
use crate::lsm::run::{self, LsmRun, Readahead};

const LOOKAHEAD_MAX: usize = 64;
const LOOKAHEAD_BYTES: usize = 1 << 20;
const INPUT_READAHEAD: u64 = 2 << 20;
const EVICT_STRIDE: u64 = 4 << 20;
const SPAN_KEEP_MAX: usize = 2 << 20;
const TRIM_STRIDE_BYTES: usize = 8 << 20;

fn lookahead_for(num_dim: usize) -> usize {
    (LOOKAHEAD_BYTES / (8 * num_dim.max(1))).clamp(4, LOOKAHEAD_MAX)
}

enum Stage {
    Enter,
    AwaitLeft,
    AwaitRight(Option<u32>),
}

struct Frame {
    held: RowBatch,
    stage: Stage,
    skipped: u32,
}

struct Input {
    dir: DirReader,
    last_cell: Cell,
    ahead: Readahead,
    consumed: u64,
    evicted: u64,
    stream: Option<File>,
}

pub(crate) struct CellMerge {
    grid: Grid,
    cur: Cell,
    inputs: Vec<Input>,
    stack: Vec<Frame>,
    dir_out: Option<DirWriter>,
    root: Option<u32>,
    rows_out: usize,
    buf: Vec<u8>,
    span: Vec<u8>,
    block_span: Vec<u8>,
    unit_rows: usize,
    lookahead: usize,
    emitted_since_trim: usize,
}

pub(crate) enum CellOutcome {
    Progressed(usize),
    Built(u32),
}

struct DirSummary {
    cover: Cell,
    last_cell: Cell,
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
    let (mut cover, mut last_cell): (Option<Cell>, Option<Cell>) = (None, None);
    let (mut max_rows, mut rows, mut next_leaf) = (0usize, 0usize, 0u64);
    while let Some(e) = r.pop()? {
        if e.leaf_start != next_leaf {
            return Ok(None);
        }
        next_leaf = e.leaf_start + e.leaves;
        rows += e.rows as usize;
        max_rows = max_rows.max(e.rows as usize);
        cover = Some(cover.map_or_else(|| e.cell.clone(), |c| grid.common_ancestor(&c, &e.cell)));
        last_cell = Some(e.cell);
    }
    let complete = rows == run.num_rows && next_leaf == run.num_leaves as u64;
    Ok(cover
        .zip(last_cell)
        .filter(|_| complete)
        .map(|(cover, last_cell)| DirSummary { cover, last_cell, max_rows }))
}

impl CellMerge {
    pub(crate) fn open(runs: &[LsmRun], out: &OutputWriter, grid: Grid) -> Result<Option<Self>, BpannError> {
        let d = out.layout.num_dim;
        let mut cover: Option<Cell> = None;
        let mut held_worst = 0usize;
        let mut last_cells = Vec::with_capacity(runs.len());
        for run in runs {
            let Some(s) = summarize(run, &grid)? else {
                return Ok(None);
            };
            held_worst += s.max_rows;
            cover = Some(cover.map_or(s.cover.clone(), |c| grid.common_ancestor(&c, &s.cover)));
            last_cells.push(s.last_cell);
        }
        let unit_rows = cell_unit_rows(d, out.layout.num_metrics);
        let Some(cover) = cover.filter(|_| held_worst <= HELD_UNITS * unit_rows) else {
            return Ok(None);
        };
        let mut inputs = Vec::with_capacity(runs.len());
        for (run, last_cell) in runs.iter().zip(last_cells) {
            let dir = DirReader::open(&cells_path(&run.path_nodes))?;
            let stream = match run.leaves_file() {
                Some(_) => Some(File::open(&run.path_leaves).map_err(run::io_err)?),
                None => None,
            };
            inputs.push(Input {
                dir,
                last_cell,
                ahead: Readahead::with_window(INPUT_READAHEAD),
                consumed: 0,
                evicted: 0,
                stream,
            });
        }
        let held = RowBatch::with_capacity(d, out.layout.num_metrics, 0);
        let dir_out = Some(DirWriter::create(&cells_path(out.path_nodes()), &grid)?);
        let lookahead = lookahead_for(d);
        Ok(Some(Self {
            grid,
            cur: cover,
            inputs,
            stack: vec![Frame { held, stage: Stage::Enter, skipped: 0 }],
            dir_out,
            root: None,
            rows_out: 0,
            buf: vec![0u8; out.layout.page_bytes],
            span: Vec::new(),
            block_span: Vec::new(),
            unit_rows,
            lookahead,
            emitted_since_trim: 0,
        }))
    }

    fn retreat(&mut self, steps: u32) {
        for _ in 0..steps {
            self.grid.retreat_child(&mut self.cur);
        }
    }

    fn skip_single_sided_empty(&mut self) -> Result<u32, BpannError> {
        let mut lca: Option<Cell> = None;
        let mut all_contained = true;
        for input in &mut self.inputs {
            let Some(e) = input.dir.peek(0)? else {
                continue;
            };
            if !self.grid.contains(&self.cur, &e.cell) {
                continue;
            }
            if !self.grid.contains(&self.cur, &input.last_cell) {
                all_contained = false;
                break;
            }
            let span_lca = self.grid.common_ancestor(&e.cell, &input.last_cell);
            lca = Some(lca.map_or(span_lca.clone(), |c| self.grid.common_ancestor(&c, &span_lca)));
        }
        if all_contained {
            if let Some(target) = lca {
                if target.level > self.cur.level {
                    let delta = target.level - self.cur.level;
                    self.cur = target;
                    return Ok(delta);
                }
            }
        }
        self.grid.advance_child(&mut self.cur, true);
        let has_left = self.any_in_cur()?;
        self.grid.retreat_child(&mut self.cur);
        if !has_left {
            self.grid.advance_child(&mut self.cur, false);
            return Ok(1);
        }
        Ok(0)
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
            let mut held = std::mem::replace(&mut f.held, RowBatch::with_capacity(0, 0, 0));
            self.absorb(runs, &mut held)?;
            let finer = self.finer_rows(self.unit_rows.saturating_sub(held.len()))?;
            if finer == Some(0) && held.is_empty() {
                self.skip_empty()?;
                let skipped = self.stack.pop().unwrap().skipped;
                self.retreat(skipped);
                self.deliver(None, out)?;
                continue;
            }
            if finer.is_some() || !self.grid.can_split(&self.cur) {
                held.reserve_rows(finer.unwrap_or(0));
                let work = self.unit(runs, held, inv_scale, out)?;
                return Ok(CellOutcome::Progressed(work.max(512)));
            }
            if held.is_empty() {
                let skipped = self.skip_single_sided_empty()?;
                if skipped > 0 {
                    let f = self.stack.last_mut().unwrap();
                    f.skipped += skipped;
                    f.held = held;
                    continue;
                }
            }
            let (left, right) = split_rows(&self.grid, held, &self.cur);
            let f = self.stack.last_mut().unwrap();
            f.held = right;
            f.stage = Stage::AwaitLeft;
            self.grid.advance_child(&mut self.cur, true);
            self.stack.push(Frame { held: left, stage: Stage::Enter, skipped: 0 });
        }
        let root = self.root.ok_or_else(|| BpannError::InvalidParameter("cell merge: empty output".into()))?;
        self.dir_out.take().map(DirWriter::finish).transpose()?;
        for (input, run) in self.inputs.iter_mut().zip(runs) {
            if input.dir.peek(0)?.is_some() {
                return Err(BpannError::InvalidParameter("cell merge: unconsumed input cells".into()));
            }
            if let Some(f) = run.leaves_file() {
                if input.consumed > input.evicted {
                    run::fadvise_dontneed(f, input.evicted, input.consumed - input.evicted);
                    input.evicted = input.consumed;
                }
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
                    self.grid.retreat_child(&mut self.cur);
                    p.stage = Stage::AwaitRight(res);
                    let held = std::mem::replace(&mut p.held, RowBatch::with_capacity(0, 0, 0));
                    self.grid.advance_child(&mut self.cur, false);
                    self.stack.push(Frame { held, stage: Stage::Enter, skipped: 0 });
                    return Ok(());
                }
                Stage::AwaitRight(left) => {
                    self.grid.retreat_child(&mut self.cur);
                    let skipped = p.skipped;
                    self.stack.pop();
                    res = join(&self.grid, &self.cur, left, res, out)?;
                    self.retreat(skipped);
                }
                Stage::Enter => return Err(BpannError::InvalidParameter("cell merge: bad frame".into())),
            }
        }
    }

    fn absorb(&mut self, runs: &[LsmRun], held: &mut RowBatch) -> Result<(), BpannError> {
        for (i, run) in runs.iter().enumerate() {
            while self.inputs[i].dir.peek(0)?.is_some_and(|e| self.grid.contains(&e.cell, &self.cur)) {
                let e = self.inputs[i].dir.pop()?.unwrap();
                self.load(run, i, &e, held)?;
            }
        }
        Ok(())
    }

    fn any_in_cur(&mut self) -> Result<bool, BpannError> {
        for input in &mut self.inputs {
            if input.dir.peek(0)?.is_some_and(|e| self.grid.contains(&self.cur, &e.cell)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn skip_empty(&mut self) -> Result<(), BpannError> {
        for input in &mut self.inputs {
            while input.dir.peek(0)?.is_some_and(|e| self.grid.contains(&self.cur, &e.cell)) {
                input.dir.pop()?;
            }
        }
        Ok(())
    }

    fn finer_rows(&mut self, budget: usize) -> Result<Option<usize>, BpannError> {
        let mut sum = 0usize;
        let lookahead = self.lookahead;
        for input in &mut self.inputs {
            for j in 0..=lookahead {
                let Some(e) = input.dir.peek(j)? else { break };
                if !self.grid.contains(&self.cur, &e.cell) {
                    break;
                }
                sum += e.rows as usize;
                if j == lookahead || sum > budget {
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
                run.coords.read_span(&run.layout, e.leaf_start, e.leaves, &mut self.block_span)?;
                coords::unpack_span(&run.layout, &self.span, &self.block_span, batch);
            }
            None => run.read_span_rows(e.leaf_start, e.leaves, &mut self.buf, batch)?,
        }
        input.consumed = (e.leaf_start + e.leaves) * page;
        Ok(())
    }

    fn unit(
        &mut self,
        runs: &[LsmRun],
        mut batch: RowBatch,
        inv_scale: &[f64],
        out: &mut OutputWriter,
    ) -> Result<usize, BpannError> {
        for (i, run) in runs.iter().enumerate() {
            while self.inputs[i].dir.peek(0)?.is_some_and(|e| self.grid.contains(&self.cur, &e.cell)) {
                let e = self.inputs[i].dir.pop()?.unwrap();
                self.load(run, i, &e, &mut batch)?;
            }
            if let Some(f) = run.leaves_file() {
                let input = &mut self.inputs[i];
                if input.consumed.saturating_sub(input.evicted) >= EVICT_STRIDE {
                    run::fadvise_dontneed(f, input.evicted, input.consumed - input.evicted);
                    let page = run.layout.page_bytes as u64;
                    run.coords.release_leaves(&run.layout, input.evicted / page, input.consumed / page);
                    input.evicted = input.consumed;
                }
            }
        }
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        let dir = self.dir_out.as_mut().expect("cell directory writer");
        let res = emit(&self.grid, &self.cur, &batch, &mut idx, &mut Emit { inv_scale, out, dir })?;
        let n = batch.len();
        let row_bytes = crate::lsm::profile::mem_row_bytes(batch.num_dim, batch.num_metrics);
        drop(batch);
        if self.span.capacity().max(self.block_span.capacity()) > SPAN_KEEP_MAX {
            (self.span, self.block_span) = (Vec::new(), Vec::new());
        }
        self.rows_out += n;
        self.emitted_since_trim += n * row_bytes;
        if self.emitted_since_trim >= TRIM_STRIDE_BYTES {
            self.emitted_since_trim = 0;
            crate::heap::release_free_heap();
        }
        let skipped = self.stack.pop().unwrap().skipped;
        self.retreat(skipped);
        self.deliver(res, out)?;
        Ok(n)
    }
}
