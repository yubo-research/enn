use crate::index::tree_frames::Frames;
use crate::index::tree_store::TreeStore;

impl TreeStore {
    pub fn view_block<'a>(&'a self, id: u32, buf: &'a mut Vec<f32>) -> &'a [f32] {
        self.frames.view(id, self.raw_block(id), buf)
    }

    pub fn block_current(&mut self, id: u32) -> &[f32] {
        self.make_current(id);
        self.raw_block(id)
    }

    pub fn make_current(&mut self, id: u32) {
        if self.frames.is_current(id) {
            return;
        }
        let ratio = self.frames.ratio(id).to_vec();
        Frames::scale_block(&ratio, self.block_mut(id));
        self.frames.stamp_block(id);
    }

    pub fn push_frame(&mut self, ratio: &[f64]) {
        self.frames.push(ratio);
    }

    pub fn num_stale_blocks(&self) -> usize {
        self.frames.num_stale_blocks()
    }
}
