use super::EpistemicNearestNeighbors;
use crate::likelihood::Likelihood;


impl EpistemicNearestNeighbors {
    pub(crate) fn moments(&self) -> &super::YMoments {
        &self.y_moments
    }

    pub(crate) fn refresh_y_scale(&mut self) {
        self.y_scale = self.y_moments.scale(&self.families);
    }

    pub fn families(&self) -> &[Likelihood] {
        &self.families
    }

    pub fn layout(&self) -> &crate::layout::EnnLayout {
        &self.layout
    }
}
