use super::EpistemicNearestNeighbors;
use crate::error::ENNError;
use crate::likelihood::Likelihood;


impl EpistemicNearestNeighbors {
    pub(crate) fn moments(&self) -> &super::YMoments {
        &self.y_moments
    }

    pub(crate) fn restore_moments(&mut self, saved: super::YMoments) -> Result<(), ENNError> {
        let later: Vec<usize> = (saved.n()..self.len()).collect();
        let (_, y, _) = self.rows().train_rows_at(&later)?;
        self.y_moments = saved;
        self.y_moments.accumulate(y.view());
        self.refresh_y_scale();
        Ok(())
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
