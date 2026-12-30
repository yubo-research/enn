use crate::error::ENNError;
use crate::metric_auto::MetricLearning;
use ennbo_bpann::neighbor_index::{IndexKind, FLAT_HAS_NO_WORK_DIR};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct EnnLayout {
    work_dir: Option<PathBuf>,
    weighting: bool,
    backing_store: IndexKind,
}

fn invalid(message: impl Into<String>) -> ENNError {
    ENNError::InvalidParameter(message.into())
}

impl EnnLayout {
    pub fn new(work_dir: impl Into<PathBuf>, weighting: bool) -> Result<Self, ENNError> {
        let work_dir = work_dir.into();
        if work_dir.as_os_str().is_empty() {
            return Err(invalid("work_dir must not be empty"));
        }
        Ok(Self {
            work_dir: Some(work_dir),
            weighting,
            backing_store: IndexKind::Lsm,
        })
    }

    pub fn in_memory(weighting: bool) -> Self {
        Self {
            work_dir: None,
            weighting,
            backing_store: IndexKind::Flat,
        }
    }

    pub fn for_store(
        backing_store: IndexKind,
        work_dir: Option<PathBuf>,
        weighting: bool,
    ) -> Result<Self, ENNError> {
        match (backing_store.is_on_disk(), work_dir) {
            (true, Some(work_dir)) => {
                let layout = Self { backing_store, ..Self::new(work_dir, weighting)? };
                backing_store.check_metric_learning(weighting)?;
                Ok(layout)
            }
            (true, None) => Err(invalid(format!(
                "backing_store={:?} keeps its rows on disk and needs a work_dir; only backing_store=\"flat\" works without one",
                backing_store.name()
            ))),
            (false, None) => Ok(Self::in_memory(weighting)),
            (false, Some(_)) => Err(invalid(FLAT_HAS_NO_WORK_DIR)),
        }
    }

    pub(crate) fn stored_as(self, backing_store: IndexKind) -> Self {
        debug_assert_eq!(backing_store.is_on_disk(), self.work_dir.is_some());
        Self { backing_store, ..self }
    }

    pub fn backing_store(&self) -> IndexKind {
        self.backing_store
    }

    pub fn validate(&self) -> Result<(), ENNError> {
        Ok(self.backing_store.check_metric_learning(self.weighting)?)
    }

    pub fn with_weighting(mut self, weighting: bool) -> Self {
        self.weighting = weighting;
        self
    }

    pub fn weighting(&self) -> bool {
        self.weighting
    }

    pub fn work_dir(&self) -> Option<&Path> {
        self.work_dir.as_deref()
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
        let plain = EnnLayout::new("rows", false).unwrap();
        assert_eq!(plain.backing_store(), IndexKind::Lsm);
        let rows = || Some(PathBuf::from("rows"));
        let diskann = EnnLayout::for_store(IndexKind::DiskAnn, rows(), false).unwrap();
        assert!(EnnLayout::for_store(IndexKind::DiskAnn, rows(), true).is_err());
        assert!(diskann.validate().is_ok());
        let err = diskann.with_weighting(true).validate().unwrap_err();
        assert!(err.to_string().contains("does not support metric learning"));
        assert!(EnnLayout::new("rows", true).unwrap().validate().is_ok());
    }

    #[test]
    fn only_a_store_in_memory_goes_without_a_work_dir() {
        for weighting in [false, true] {
            let flat = EnnLayout::for_store(IndexKind::Flat, None, weighting).unwrap();
            assert_eq!((flat.work_dir(), flat.backing_store(), flat.weighting()), (None, IndexKind::Flat, weighting));
            assert!(flat.validate().is_ok());
            flat.on_disk(|dir| panic!("nothing is saved, not even in {dir:?}")).unwrap();
        }
        let message = |kind, dir: Option<&str>| {
            EnnLayout::for_store(kind, dir.map(PathBuf::from), false).unwrap_err().to_string()
        };
        assert!(message(IndexKind::Flat, Some("rows")).contains("takes no work_dir"));
        assert!(message(IndexKind::Lsm, None).contains("needs a work_dir"));
        assert!(message(IndexKind::DiskAnn, None).contains("needs a work_dir"));
    }

    #[test]
    fn empty_work_dir_is_rejected() {
        let err = EnnLayout::new("", false).unwrap_err();
        assert!(err.to_string().contains("work_dir"));
    }
}
