#[derive(Clone, Debug)]
pub struct Frames {
    scales: Vec<Vec<f64>>,
    to_current: Vec<Vec<f64>>,
    growth: Vec<f32>,
    block_epoch: Vec<u32>,
    radius_epoch: Vec<u32>,
}

impl Frames {
    pub fn new(num_dim: usize) -> Self {
        let d = num_dim.max(1);
        Self {
            scales: vec![vec![1.0; d]],
            to_current: vec![vec![1.0; d]],
            growth: vec![1.0],
            block_epoch: Vec::new(),
            radius_epoch: Vec::new(),
        }
    }

    pub fn current(&self) -> u32 {
        (self.scales.len() - 1) as u32
    }

    pub fn num_frames(&self) -> usize {
        self.scales.len()
    }

    pub fn on_alloc(&mut self) {
        self.block_epoch.push(self.current());
        self.radius_epoch.push(self.current());
    }

    pub fn is_current(&self, id: u32) -> bool {
        self.block_epoch[id as usize] == self.current()
    }

    pub fn num_stale_blocks(&self) -> usize {
        let cur = self.current();
        self.block_epoch.iter().filter(|&&e| e != cur).count()
    }

    pub fn stamp_block(&mut self, id: u32) {
        self.block_epoch[id as usize] = self.current();
    }

    pub fn stamp_radius(&mut self, id: u32) {
        self.radius_epoch[id as usize] = self.current();
    }

    pub fn ratio(&self, id: u32) -> &[f64] {
        &self.to_current[self.block_epoch[id as usize] as usize]
    }

    pub fn radius_bound(&self, id: u32, stored: f32) -> f32 {
        let e = self.radius_epoch[id as usize];
        if e == self.current() {
            stored
        } else {
            stored * self.growth[e as usize]
        }
    }

    pub fn scale_block(ratio: &[f64], block: &mut [f32]) {
        for row in block.chunks_mut(ratio.len().max(1)) {
            for (v, &r) in row.iter_mut().zip(ratio) {
                *v = (f64::from(*v) * r) as f32;
            }
        }
    }

    pub fn convert(&self, id: u32, block: &mut [f32]) {
        Self::scale_block(self.ratio(id), block);
    }

    pub fn view<'a>(&self, id: u32, block: &'a [f32], buf: &'a mut Vec<f32>) -> &'a [f32] {
        if self.is_current(id) {
            return block;
        }
        buf.clear();
        buf.extend_from_slice(block);
        self.convert(id, buf);
        buf
    }

    pub fn push(&mut self, ratio: &[f64]) {
        let cur = &self.scales[self.scales.len() - 1];
        let next: Vec<f64> = cur.iter().zip(ratio).map(|(&s, &r)| s / r).collect();
        self.to_current = self
            .scales
            .iter()
            .chain(std::iter::once(&next))
            .map(|s| s.iter().zip(&next).map(|(&a, &b)| a / b).collect())
            .collect();
        self.growth = self
            .to_current
            .iter()
            .map(|r: &Vec<f64>| {
                let m = r.iter().copied().fold(0.0f64, f64::max);
                (m * (1.0 + 4.0 * f64::from(f32::EPSILON))) as f32
            })
            .collect();
        self.scales.push(next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_pages_are_current_and_convert_after_a_push() {
        let mut f = Frames::new(2);
        f.on_alloc();
        assert!(f.is_current(0));
        assert_eq!(f.radius_bound(0, 3.0), 3.0);
        f.push(&[2.0, 0.5]);
        assert_eq!(f.num_frames(), 2);
        assert!(!f.is_current(0));
        assert_eq!(f.num_stale_blocks(), 1);
        let mut block = vec![1.0f32, 4.0, 3.0, 8.0];
        f.convert(0, &mut block);
        assert_eq!(block, vec![2.0, 2.0, 6.0, 4.0]);
        assert!(f.radius_bound(0, 1.0) >= 2.0);
        f.on_alloc();
        assert!(f.is_current(1));
    }

    #[test]
    fn ratios_compose_across_pushes_without_compounding_the_bound() {
        let mut f = Frames::new(1);
        f.on_alloc();
        f.push(&[2.0]);
        f.push(&[0.5]);
        assert!((f.ratio(0)[0] - 1.0).abs() < 1e-12);
        assert!(f.radius_bound(0, 1.0) < 1.0 + 1e-6);
        let mut buf = Vec::new();
        assert_eq!(f.view(0, &[3.0], &mut buf), &[3.0]);
    }
}
