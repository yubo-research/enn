use crate::error::ENNError;
use crate::metric_auto::MetricLearning;
use ennbo_bpann::neighbor_index::IndexKind;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct EnnLayout {
    work_dir: PathBuf,
    weighting: bool,
    backing_store: IndexKind,
}

impl EnnLayout {
    pub fn new(work_dir: impl Into<PathBuf>, weighting: bool) -> Result<Self, ENNError> {
        let work_dir = work_dir.into();
        if work_dir.as_os_str().is_empty() {
            return Err(ENNError::InvalidParameter(
                "work_dir must not be empty".into(),
            ));
        }
        Ok(Self {
            work_dir,
            weighting,
            backing_store: IndexKind::Lsm,
        })
    }

    pub fn with_backing_store(mut self, backing_store: IndexKind) -> Self {
        self.backing_store = backing_store;
        self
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

    pub fn work_dir(&self) -> &Path {
        &self.work_dir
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
            assert_eq!(layout.work_dir(), Path::new("rows"));
        }
    }

    #[test]
    fn with_weighting_keeps_the_work_dir() {
        let layout = EnnLayout::new("rows", false).unwrap().with_weighting(true);
        assert!(layout.weighting());
        assert_eq!(layout.work_dir(), Path::new("rows"));
    }

    #[test]
    fn diskann_backing_store_rejects_metric_learning() {
        let plain = EnnLayout::new("rows", false).unwrap();
        assert_eq!(plain.backing_store(), IndexKind::Lsm);
        let diskann = plain.with_backing_store(IndexKind::DiskAnn);
        assert!(diskann.validate().is_ok());
        let err = diskann.with_weighting(true).validate().unwrap_err();
        assert!(err.to_string().contains("does not support metric learning"));
        assert!(EnnLayout::new("rows", true).unwrap().validate().is_ok());
    }

    #[test]
    fn empty_work_dir_is_rejected() {
        let err = EnnLayout::new("", false).unwrap_err();
        assert!(err.to_string().contains("work_dir"));
    }
}
