use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::neighbor_index::DiskIndex;

pub const IN_MEMORY_STORE: &str = "flat";

pub const IN_MEMORY_HAS_NO_WORK_DIR: &str = "backing_store='flat' keeps everything in memory and saves nothing, so it takes no work_dir. Omit work_dir, or use backing_store='lsm' to keep the rows on disk.";

pub const IN_MEMORY_CANNOT_BE_SAVED: &str = "backing_store='flat' keeps everything in memory and cannot be saved; use backing_store='lsm' to keep the rows on disk";

#[derive(Debug, Clone, PartialEq)]
pub enum Placement {
    OnDisk { work_dir: PathBuf, index: DiskIndex },
    InMemory,
}

impl Placement {
    pub fn new(backing_store: &str, work_dir: Option<PathBuf>) -> Result<Self, BpannError> {
        match (Self::needs_work_dir(backing_store)?, work_dir) {
            (true, Some(work_dir)) => Self::on_disk(work_dir, DiskIndex::parse(backing_store)?),
            (false, None) => Ok(Self::InMemory),
            (true, None) => Err(BpannError::WorkDirMismatch(format!(
                "backing_store={backing_store:?} keeps its rows on disk and requires work_dir; only backing_store={IN_MEMORY_STORE:?} works without one"
            ))),
            (false, Some(_)) => Err(BpannError::WorkDirMismatch(IN_MEMORY_HAS_NO_WORK_DIR.to_string())),
        }
    }

    pub fn on_disk(work_dir: PathBuf, index: DiskIndex) -> Result<Self, BpannError> {
        if work_dir.as_os_str().is_empty() {
            return Err(BpannError::InvalidParameter("work_dir must not be empty".to_string()));
        }
        Ok(Self::OnDisk { work_dir, index })
    }

    pub fn needs_work_dir(backing_store: &str) -> Result<bool, BpannError> {
        match backing_store {
            IN_MEMORY_STORE => Ok(false),
            other => DiskIndex::parse(other).map(|_| true),
        }
    }

    pub fn store_name(&self) -> &'static str {
        match self {
            Self::OnDisk { index, .. } => index.name(),
            Self::InMemory => IN_MEMORY_STORE,
        }
    }

    pub fn work_dir(&self) -> Option<&Path> {
        match self {
            Self::OnDisk { work_dir, .. } => Some(work_dir),
            Self::InMemory => None,
        }
    }

    pub fn check_metric_learning(&self) -> Result<(), BpannError> {
        match self {
            Self::OnDisk { index, .. } => index.check_metric_learning(),
            Self::InMemory => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_work_dir_is_given_exactly_when_the_rows_live_on_disk() {
        let dir = || Some(PathBuf::from("rows"));
        for (name, index) in [("lsm", DiskIndex::Lsm), ("diskann", DiskIndex::DiskAnn)] {
            let placed = Placement::new(name, dir()).unwrap();
            assert_eq!(placed, Placement::OnDisk { work_dir: "rows".into(), index });
            assert_eq!((placed.store_name(), placed.work_dir()), (name, Some(Path::new("rows"))));
            let missing = Placement::new(name, None).unwrap_err();
            assert!(matches!(&missing, BpannError::WorkDirMismatch(m) if m.contains("requires work_dir")), "{missing}");
        }
        let flat = Placement::new("flat", None).unwrap();
        assert_eq!((&flat, flat.store_name(), flat.work_dir()), (&Placement::InMemory, "flat", None));
        let extra = Placement::new("flat", dir()).unwrap_err();
        assert!(matches!(&extra, BpannError::WorkDirMismatch(m) if m.contains("takes no work_dir")), "{extra}");
    }

    #[test]
    fn unknown_stores_and_empty_directories_are_refused() {
        let unknown = Placement::new("btree", None).unwrap_err().to_string();
        assert!(["'lsm'", "'diskann'", "'flat'"].iter().all(|name| unknown.contains(name)), "{unknown}");
        assert!(Placement::new("lsm", Some(PathBuf::new())).unwrap_err().to_string().contains("work_dir"));
    }
}
