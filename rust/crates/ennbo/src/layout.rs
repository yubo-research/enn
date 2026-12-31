use crate::error::ENNError;
use crate::metric_auto::MetricLearning;
use ennbo_bpann::neighbor_index::{DiskIndex, MemoryIndex};
use ennbo_bpann::Placement;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct EnnLayout {
    placement: Placement,
    weighting: bool,
}

impl EnnLayout {
    pub fn new(work_dir: impl Into<PathBuf>, weighting: bool) -> Result<Self, ENNError> {
        let placement = Placement::on_disk(work_dir.into(), DiskIndex::default())?;
        Ok(Self { placement, weighting })
    }

    pub fn in_memory(index: MemoryIndex, weighting: bool) -> Self {
        Self { placement: Placement::InMemory(index), weighting }
    }

    pub fn for_store(placement: Placement, weighting: bool) -> Result<Self, ENNError> {
        let layout = Self { placement, weighting };
        layout.validate()?;
        Ok(layout)
    }

    pub(crate) fn of_stored_rows(work_dir: PathBuf, weighting: bool) -> Result<Self, ENNError> {
        let index = DiskIndex::load(&work_dir)?.unwrap_or_default();
        Ok(Self { placement: Placement::on_disk(work_dir, index)?, weighting })
    }

    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    pub fn validate(&self) -> Result<(), ENNError> {
        match self.weighting {
            true => Ok(self.placement.check_metric_learning()?),
            false => Ok(()),
        }
    }

    pub fn with_weighting(mut self, weighting: bool) -> Self {
        self.weighting = weighting;
        self
    }

    pub fn weighting(&self) -> bool {
        self.weighting
    }

    pub fn work_dir(&self) -> Option<&Path> {
        self.placement.work_dir()
    }

    pub(crate) fn on_disk(&self, save: impl FnOnce(&Path) -> Result<(), ENNError>) -> Result<(), ENNError> {
        self.work_dir().map_or(Ok(()), save)
    }

    pub fn metric_learning(&self) -> MetricLearning {
        if self.weighting() {
            MetricLearning::Auto
        } else {
            MetricLearning::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighting_selects_metric_learning() {
        for weighting in [false, true] {
            let layout = EnnLayout::new("rows", weighting).unwrap();
            assert_eq!(layout.weighting(), weighting);
            assert_eq!(layout.metric_learning() == MetricLearning::Auto, weighting);
            assert_eq!(layout.work_dir(), Some(Path::new("rows")));
        }
    }

    #[test]
    fn with_weighting_keeps_the_work_dir() {
        let layout = EnnLayout::new("rows", false).unwrap().with_weighting(true);
        assert!(layout.weighting());
        assert_eq!(layout.work_dir(), Some(Path::new("rows")));
    }

    #[test]
    fn diskann_backing_store_rejects_metric_learning() {
        let placed = |name| Placement::new(name, Some(PathBuf::from("rows"))).unwrap();
        assert_eq!(EnnLayout::new("rows", false).unwrap().placement(), &placed("lsm"));
        let diskann = EnnLayout::for_store(placed("diskann"), false).unwrap();
        assert!(EnnLayout::for_store(placed("diskann"), true).is_err());
        assert!(diskann.validate().is_ok());
        let err = diskann.with_weighting(true).validate().unwrap_err();
        assert!(err.to_string().contains("does not support metric learning"));
        assert!(EnnLayout::new("rows", true).unwrap().validate().is_ok());
    }

    #[test]
    fn a_store_in_memory_saves_nothing_and_may_learn_a_metric() {
        for (index, weighting) in [(MemoryIndex::Flat, false), (MemoryIndex::Flat, true), (MemoryIndex::Hnsw, true)] {
            let held = EnnLayout::for_store(Placement::InMemory(index), weighting).unwrap();
            assert_eq!(held, EnnLayout::in_memory(index, weighting));
            assert_eq!((held.work_dir(), held.weighting()), (None, weighting));
            held.on_disk(|dir| panic!("nothing is saved, not even in {dir:?}")).unwrap();
        }
    }

    #[test]
    fn empty_work_dir_is_rejected() {
        let err = EnnLayout::new("", false).unwrap_err();
        assert!(err.to_string().contains("work_dir"));
    }
}
