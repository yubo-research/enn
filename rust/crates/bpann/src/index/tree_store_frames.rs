use crate::index::tree_frames::Frames;
use crate::index::tree_store::TreeStore;

impl TreeStore {
    pub fn make_current(&mut self, id: u32) {
        if self.frames.is_current(id) {
            return;
        }
        let ratio = self.frames.ratio(id).to_vec();
        Frames::scale_block(&ratio, self.block_mut(id));
        self.frames.stamp_block(id);
    }
}
