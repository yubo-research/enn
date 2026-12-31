use std::path::{Path, PathBuf};

use crate::error::BpannError;
use crate::neighbor_index::{DiskIndex, MemoryIndex};

pub const IN_MEMORY_CANNOT_BE_SAVED: &str = "a store that keeps everything in memory cannot be saved; use backing_store='lsm' to keep the rows on disk";

#[derive(Debug, Clone, PartialEq)]
pub enum Placement {
    OnDisk { work_dir: PathBuf, index: DiskIndex },
    InMemory(MemoryIndex),
}

impl Placement {
    pub fn new(backing_store: &str, work_dir: Option<PathBuf>) -> Result<Self, BpannError> {
        match (MemoryIndex::parse(backing_store), work_dir) {
            (Some(index), None) => Ok(Self::InMemory(index)),
            (Some(_), Some(_)) => Err(BpannError::WorkDirMismatch(format!(
                "backing_store={backing_store:?} keeps everything in memory and saves nothing, so it takes no work_dir. Omit work_dir, or use backing_store='lsm' to keep the rows on disk."
            ))),
            (None, work_dir) => {
                let index = DiskIndex::parse(backing_store)?;
                let work_dir = work_dir.ok_or_else(|| BpannError::WorkDirMismatch(format!(
                    "backing_store={backing_store:?} keeps its rows on disk and requires work_dir; only backing_store='flat' and backing_store='hnsw' work without one"
                )))?;
                Self::on_disk(work_dir, index)
            }
        }
    }

    pub fn on_disk(work_dir: PathBuf, index: DiskIndex) -> Result<Self, BpannError> {
        if work_dir.as_os_str().is_empty() {
            return Err(BpannError::InvalidParameter("work_dir must not be empty".to_string()));
        }
        Ok(Self::OnDisk { work_dir, index })
    }

    pub fn needs_work_dir(backing_store: &str) -> Result<bool, BpannError> {
        match MemoryIndex::parse(backing_store) {
            Some(_) => Ok(false),
            None => DiskIndex::parse(backing_store).map(|_| true),
        }
    }

    pub fn store_name(&self) -> &'static str {
        match self {
            Self::OnDisk { index, .. } => index.name(),
            Self::InMemory(index) => index.name(),
        }
    }

    pub fn work_dir(&self) -> Option<&Path> {
        match self {
            Self::OnDisk { work_dir, .. } => Some(work_dir),
            Self::InMemory(_) => None,
        }
    }

    pub fn check_metric_learning(&self) -> Result<(), BpannError> {
        match self {
            Self::OnDisk { index, .. } => index.check_metric_learning(),
            Self::InMemory(_) => Ok(()),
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
        for (name, index) in [("flat", MemoryIndex::Flat), ("hnsw", MemoryIndex::Hnsw)] {
            let held = Placement::new(name, None).unwrap();
            assert_eq!((&held, held.store_name(), held.work_dir()), (&Placement::InMemory(index), name, None));
            assert!(!Placement::needs_work_dir(name).unwrap() && held.check_metric_learning().is_ok());
            let extra = Placement::new(name, dir()).unwrap_err();
            assert!(matches!(&extra, BpannError::WorkDirMismatch(m) if m.contains("takes no work_dir")), "{extra}");
        }
    }

    #[test]
    fn unknown_stores_and_empty_directories_are_refused() {
        let unknown = Placement::new("btree", None).unwrap_err().to_string();
        assert!(["'lsm'", "'diskann'", "'flat'", "'hnsw'"].iter().all(|name| unknown.contains(name)), "{unknown}");
        assert!(Placement::new("lsm", Some(PathBuf::new())).unwrap_err().to_string().contains("work_dir"));
    }
}
