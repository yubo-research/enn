use super::kernel::LANES;
use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::mmap_store::MmapColumnStore;

const BLOCK_BYTES: usize = 256 << 10;
const MAX_BLOCK_ROWS: usize = 8192;
const CENTER_SAMPLE_ROWS: usize = 256;

fn block_rows(num_dim: usize) -> usize {
    let fit = BLOCK_BYTES / (std::mem::size_of::<f32>() * num_dim.max(1));
    (fit / LANES * LANES).clamp(LANES, MAX_BLOCK_ROWS)
}

pub(super) struct Block {
    pub first_row: usize,
    pub num_rows: usize,
    pub max_norm: f64,
    values: Vec<f32>,
}

impl Block {
    pub(super) fn num_panels(&self) -> usize {
        self.num_rows.div_ceil(LANES)
    }

    pub(super) fn panel(&self, p: usize, num_dim: usize) -> &[f32] {
        &self.values[p * num_dim * LANES..(p + 1) * num_dim * LANES]
    }
}

struct Projection {
    metric: ScaledMetric,
    center: Vec<f64>,
    order: Vec<usize>,
    built_at_rows: usize,
}

impl Projection {
    fn new(train_x: &MmapColumnStore, metric: &ScaledMetric, end: usize) -> Result<Self, BpannError> {
        let step = end.div_ceil(CENTER_SAMPLE_ROWS).max(1);
        let mut center = vec![0.0; train_x.ncols];
        let sample = (0..end).step_by(step);
        let weight = 1.0 / sample.len().max(1) as f64;
        for row in sample {
            for (c, &v) in center.iter_mut().zip(train_x.mmap_row_slice(row)?) {
                *c += v * weight;
            }
        }
        for c in center.iter_mut().filter(|c| !c.is_finite()) {
            *c = 0.0;
        }
        let inv = metric.inv_scale();
        let mut order: Vec<usize> = (0..train_x.ncols).collect();
        order.sort_by(|&a, &b| inv[b].total_cmp(&inv[a]).then(a.cmp(&b)));
        Ok(Self { metric: metric.clone(), center, order, built_at_rows: end })
    }

    fn is_current(&self, metric: &ScaledMetric, end: usize) -> bool {
        self.metric == *metric && end <= 2 * self.built_at_rows
    }

    fn project(&self, row: &[f64], mut put: impl FnMut(usize, f32)) -> f64 {
        let inv = self.metric.inv_scale();
        let mut norm = 0.0;
        for (at, &j) in self.order.iter().enumerate() {
            let v = (row[j] - self.center[j]) * inv[j];
            norm += v * v;
            put(at, v as f32);
        }
        norm.sqrt()
    }
}

pub(super) struct Panels {
    num_dim: usize,
    num_rows: usize,
    projection: Option<Projection>,
    blocks: Vec<Block>,
}

impl Panels {
    pub(super) fn new(num_dim: usize) -> Self {
        Self { num_dim, num_rows: 0, projection: None, blocks: Vec::new() }
    }

    pub(super) fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub(super) fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.values.capacity() * std::mem::size_of::<f32>()).sum()
    }

    pub(super) fn memory_bytes_for(&self, num_rows: usize) -> usize {
        let cap = block_rows(self.num_dim);
        num_rows.div_ceil(cap).saturating_mul(cap * self.num_dim * std::mem::size_of::<f32>())
    }

    pub(super) fn clear(&mut self) {
        *self = Self::new(self.num_dim);
    }

    pub(super) fn sync(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric, end: usize) -> Result<(), BpannError> {
        if end == 0 {
            self.clear();
            return Ok(());
        }
        if self.projection.as_ref().is_some_and(|p| !p.is_current(metric, end)) {
            self.clear();
        }
        let projection = match self.projection.take() {
            Some(projection) => projection,
            None => Projection::new(train_x, metric, end)?,
        };
        for row in self.num_rows..end {
            self.push(&projection, train_x.mmap_row_slice(row)?);
        }
        self.projection = Some(projection);
        Ok(())
    }

    fn push(&mut self, projection: &Projection, row: &[f64]) {
        let (d, cap) = (self.num_dim, block_rows(self.num_dim));
        if self.num_rows.is_multiple_of(cap) {
            let values = Vec::with_capacity(cap * d);
            self.blocks.push(Block { first_row: self.num_rows, num_rows: 0, max_norm: 0.0, values });
        }
        let block = self.blocks.last_mut().expect("a block was just made if none had room");
        let (panel, lane) = (block.num_rows / LANES, block.num_rows % LANES);
        if lane == 0 {
            block.values.resize((panel + 1) * d * LANES, 0.0);
        }
        let start = panel * d * LANES + lane;
        let norm = projection.project(row, |at, v| block.values[start + at * LANES] = v);
        block.max_norm = if norm.is_nan() { f64::INFINITY } else { block.max_norm.max(norm) };
        block.num_rows += 1;
        self.num_rows += 1;
    }

    pub(super) fn project_query(&self, query: &[f64], out: &mut Vec<f32>) -> f64 {
        self.projection.as_ref().map_or(0.0, |p| p.project(query, |_, v| out.push(v)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn panels_hold_every_row_once_with_heavy_coordinates_first() {
        let (n, d) = (100, 3);
        let mut x = MmapColumnStore::in_memory(d).unwrap();
        let rows = Array2::from_shape_fn((n, d), |(i, j)| i as f64 + 0.25 * j as f64);
        let metric = ScaledMetric::scaled(&[1.0, 0.5, 2.0]);
        let mut panels = Panels::new(d);
        for i in 0..n {
            x.mmap_append(&rows.slice(ndarray::s![i..i + 1, ..])).unwrap();
            panels.sync(&x, &metric, i + 1).unwrap();
        }
        assert_eq!((panels.num_rows(), panels.blocks().len()), (n, 1));
        let projection = panels.projection.as_ref().unwrap();
        assert_eq!(projection.order, [1, 0, 2]);
        assert!(projection.built_at_rows > n / 2, "the centre follows the data as the store grows");
        for i in 0..n {
            let mut want = Vec::new();
            let norm = panels.project_query(rows.row(i).as_slice().unwrap(), &mut want);
            assert!(norm <= panels.blocks()[0].max_norm, "row {i}");
            let panel = panels.blocks()[0].panel(i / LANES, d);
            let got: Vec<f32> = (0..d).map(|j| panel[j * LANES + i % LANES]).collect();
            assert_eq!(got, want, "row {i}");
        }
        panels.sync(&x, &ScaledMetric::unscaled(d), n).unwrap();
        assert_eq!(panels.projection.as_ref().unwrap().order, [0, 1, 2]);
        panels.clear();
        assert_eq!((panels.num_rows(), panels.memory_bytes()), (0, 0));
    }

    #[test]
    fn blocks_are_whole_panels_at_every_dimension() {
        for d in [0, 1, 10, 100, 1000, 100_000] {
            let rows = block_rows(d);
            assert!((LANES..=MAX_BLOCK_ROWS).contains(&rows) && rows.is_multiple_of(LANES), "d={d} rows={rows}");
        }
    }
}
