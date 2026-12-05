use crate::error::ENNError;
use crate::metric_auto::MetricLearning;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StoreType {
    #[default]
    #[serde(rename = "LNN")]
    Lnn,
}

impl StoreType {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "LNN" | "lnn" => Some(Self::Lnn),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Lnn => "LNN",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnnLayout {
    work_dir: PathBuf,
    weighting: bool,
    store: StoreType,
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
            store: StoreType::Lnn,
        })
    }

    pub fn with_weighting(mut self, weighting: bool) -> Self {
        self.weighting = weighting;
        self
    }

    pub fn with_store(mut self, store: StoreType) -> Self {
        self.store = store;
        self
    }

    pub fn store(&self) -> StoreType {
        self.store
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
    fn lnn_is_the_only_store_and_honors_weighting() {
        let layout = EnnLayout::new("rows", false)
            .unwrap()
            .with_store(StoreType::Lnn);
        assert_eq!(layout.store(), StoreType::Lnn);
        assert!(!layout.weighting());
        assert_eq!(layout.metric_learning(), MetricLearning::None);
        assert_eq!(StoreType::parse(StoreType::Lnn.name()), Some(StoreType::Lnn));
        for gone in ["OLOGN", "O1", "O1F", "nope"] {
            assert_eq!(StoreType::parse(gone), None);
        }
    }

    #[test]
    fn empty_work_dir_is_rejected() {
        let err = EnnLayout::new("", false).unwrap_err();
        assert!(err.to_string().contains("work_dir"));
    }
}
