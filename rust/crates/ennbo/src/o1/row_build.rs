use std::io::{BufWriter, Write};
use std::path::Path;
use std::thread::JoinHandle;

use ennbo_bpann::bpann_write_json;
use memmap2::{Mmap, MmapMut};
use ndarray::Array2;

use super::forest_tree::Tree;
use super::lsh::io_error;
use super::row_codes::{CodeWriter, RowCodes};
use super::row_order::{self, PREFIX};
use super::row_sort::{OrderSort, Sink};
use crate::backend::MmapColumnStore;
use crate::error::ENNError;

pub(crate) struct OrderBuild {
    generation: u64,
    order: Mmap,
    map: MmapMut,
    copy: MmapColumnStore,
    codes: CodeWriter,
    done: usize,
    rows: usize,
    flusher: Option<JoinHandle<std::io::Result<()>>>,
    sort: Option<OrderSort>,
}

impl OrderBuild {
    pub(crate) fn start(
        dir: &Path,
        generation: u64,
        trees: &[&Tree],
        rows: usize,
        ncols: usize,
        sort_bytes: usize,
    ) -> Result<Option<Self>, ENNError> {
        let order_path = row_order::file_path(dir, generation, "order");
        let mut out = BufWriter::new(row_order::open_rw(&order_path, true)?);
        let (mut count, mut failed) = (0usize, None);
        for tree in trees {
            tree.walk(|leaf| {
                for &id in leaf.ids {
                    count += 1;
                    if let Err(e) = out.write_all(&id.to_le_bytes()) {
                        failed = Some(e);
                    }
                }
            })?;
        }
        out.flush().map_err(io_error)?;
        drop(out);
        if let Some(e) = failed {
            return Err(io_error(e));
        }
        if count != rows || rows == 0 {
            row_order::remove_if_present(&order_path)?;
            return Ok(None);
        }
        let order =
            unsafe { Mmap::map(&row_order::open_rw(&order_path, false)?) }.map_err(io_error)?;
        let map_path = row_order::file_path(dir, generation, "map");
        let map_file = row_order::open_rw(&map_path, true)?;
        map_file.set_len(4 * rows as u64).map_err(io_error)?;
        let mut map = unsafe { MmapMut::map_mut(&map_file) }.map_err(io_error)?;
        crate::backend::advise_random(&map_path, &map, |a| map.advise(a));
        map.fill(0xff);
        let copy_path = row_order::file_path(dir, generation, "copy");
        row_order::remove_if_present(&copy_path)?;
        let copy = MmapColumnStore::mmap_open_or_create(copy_path, ncols, Some(0))?;
        let codes = CodeWriter::create(&row_order::file_path(dir, generation, "code"), ncols)?;
        let tag = format!("{PREFIX}sort_{generation}");
        let sort = if sort_bytes > 0 {
            Some(OrderSort::start(dir, &tag, rows, ncols, sort_bytes)?)
        } else {
            None
        };
        Ok(Some(Self {
            generation,
            order,
            map,
            copy,
            codes,
            done: 0,
            rows,
            flusher: None,
            sort,
        }))
    }

    pub(crate) fn step(
        &mut self,
        src: row_order::Rows<'_>,
        budget: usize,
    ) -> Result<usize, ENNError> {
        if let Some(sort) = self.sort.as_mut() {
            let mut sink = Sink {
                order: &self.order,
                map: &mut self.map,
                copy: &mut self.copy,
                codes: &mut self.codes,
            };
            let moved = sort.step(src, budget, &mut sink)?;
            self.done += moved;
            self.sync_copy()?;
            return Ok(moved);
        }
        self.step_gather(src, budget)
    }

    fn step_gather(&mut self, src: row_order::Rows<'_>, budget: usize) -> Result<usize, ENNError> {
        let end = self.done.saturating_add(budget).min(self.rows);
        let ncols = self.copy.ncols;
        let mut at = self.done;
        while at < end {
            let stop = (at + row_order::CHUNK).min(end);
            let mut buf = Array2::zeros((stop - at, ncols));
            for (r, k) in (at..stop).enumerate() {
                let id = row_order::word(&self.order, k) as usize;
                if id >= self.rows || row_order::word(&self.map, id) != row_order::UNSET {
                    return Err(io_error("tree order lists a row twice or out of range"));
                }
                let row = src.mapped(id)?;
                self.codes.push(&row)?;
                buf.row_mut(r).assign(&ndarray::ArrayView1::from(&*row));
                self.map[4 * id..4 * id + 4].copy_from_slice(&(k as u32).to_le_bytes());
            }
            self.copy.mmap_append(&buf.view())?;
            at = stop;
        }
        let moved = end - self.done;
        self.done = end;
        self.sync_copy()?;
        Ok(moved)
    }

    fn sync_copy(&mut self) -> Result<(), ENNError> {
        if self.flusher.as_ref().is_none_or(|f| f.is_finished()) {
            self.join_flusher()?;
            let file = self.copy.file_handle()?;
            self.flusher = Some(std::thread::spawn(move || file.sync_data()));
        }
        Ok(())
    }

    pub(crate) fn finished(&self) -> bool {
        self.done == self.rows && self.sort.as_ref().is_none_or(OrderSort::finished)
    }

    fn join_flusher(&mut self) -> Result<(), ENNError> {
        match self.flusher.take().map(JoinHandle::join) {
            Some(Ok(Err(e))) => Err(io_error(e)),
            Some(Err(_)) => Err(io_error("row order flusher panicked")),
            _ => Ok(()),
        }
    }

    pub(crate) fn finish(mut self, dir: &Path) -> Result<row_order::RowOrder, ENNError> {
        self.join_flusher()?;
        self.copy.flush()?;
        self.map.flush().map_err(io_error)?;
        self.codes.finish()?;
        bpann_write_json(
            &dir.join(row_order::ROW_ORDER_FILE),
            &row_order::OrderState {
                generation: self.generation,
                rows: self.rows,
            },
        )
        .map_err(io_error)?;
        let map = self.map.make_read_only().map_err(io_error)?;
        drop(self.order);
        row_order::remove_other_generations(dir, Some(self.generation))?;
        let codes = RowCodes::open(
            &row_order::file_path(dir, self.generation, "code"),
            self.copy.ncols,
            self.rows,
        );
        Ok(row_order::RowOrder {
            copy: self.copy,
            map,
            codes,
            rows: self.rows,
            generation: self.generation,
        })
    }
}
