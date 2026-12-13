use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::Path;

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::error::BpannError;

const STORE_LOCK_FILE: &str = "store.lock";

use crate::error::io_err_at;

fn unparsable(path: &Path, e: serde_json::Error) -> BpannError {
    BpannError::InvalidParameter(format!("{}: {e}", path.display()))
}

pub fn bpann_lock_store(work_dir: &Path) -> Result<File, BpannError> {
    let path = work_dir.join(STORE_LOCK_FILE);
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|e| io_err_at(&path, e))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => Err(BpannError::InvalidParameter(format!(
            "work_dir {} is already open by another model; release that model or use a different work_dir",
            work_dir.display()
        ))),
        Err(TryLockError::Error(e)) => Err(io_err_at(&path, e)),
    }
}

pub fn bpann_store_still_present(work_dir: &Path, held: &File) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(work_dir.join(STORE_LOCK_FILE)), held.metadata()) {
        (Ok(on_disk), Ok(open)) => on_disk.dev() == open.dev() && on_disk.ino() == open.ino(),
        _ => false,
    }
}

pub fn bpann_write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), BpannError> {
    let body = serde_json::to_string(value).map_err(|e| unparsable(path, e))?;
    bpann_replace_json_text(path, &body)
}

pub fn bpann_replace_json_text(path: &Path, body: &str) -> Result<(), BpannError> {
    let staged = path.with_extension("json.tmp");
    fs::write(&staged, body).map_err(|e| io_err_at(&staged, e))?;
    fs::rename(&staged, path).map_err(|e| io_err_at(path, e))
}

pub fn bpann_read_json<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, BpannError> {
    match fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| unparsable(path, e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_err_at(path, e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn lock_is_exclusive_until_the_holder_is_dropped() {
        let dir = TempDir::new().unwrap();
        let holder = bpann_lock_store(dir.path()).unwrap();
        let err = bpann_lock_store(dir.path()).unwrap_err();
        assert!(err.to_string().contains("already open"), "{err}");
        drop(holder);
        assert!(bpann_lock_store(dir.path()).is_ok());
    }

    #[test]
    fn store_presence_tracks_the_held_lock_file_not_the_path() {
        let dir = TempDir::new().unwrap();
        let work_dir = dir.path().join("store");
        fs::create_dir(&work_dir).unwrap();
        let held = bpann_lock_store(&work_dir).unwrap();
        assert!(bpann_store_still_present(&work_dir, &held));
        fs::remove_dir_all(&work_dir).unwrap();
        assert!(!bpann_store_still_present(&work_dir, &held));
        fs::create_dir(&work_dir).unwrap();
        let _other = bpann_lock_store(&work_dir).unwrap();
        assert!(!bpann_store_still_present(&work_dir, &held));
    }

    #[test]
    fn json_round_trips_and_a_missing_file_reads_as_none() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("state.json");
        assert_eq!(bpann_read_json::<Vec<f64>>(&path).unwrap(), None);
        bpann_write_json(&path, &vec![1.0, 2.5]).unwrap();
        assert_eq!(
            bpann_read_json::<Vec<f64>>(&path).unwrap(),
            Some(vec![1.0, 2.5])
        );
        assert!(!path.with_extension("json.tmp").exists());
    }

    #[test]
    fn replacing_text_keeps_no_staged_copy_and_leaves_old_text_if_a_stage_is_abandoned() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("header.json");
        bpann_replace_json_text(&path, "[1]").unwrap();
        assert!(!path.with_extension("json.tmp").exists());
        fs::write(path.with_extension("json.tmp"), "").unwrap();
        assert_eq!(bpann_read_json::<Vec<f64>>(&path).unwrap(), Some(vec![1.0]));
        bpann_replace_json_text(&path, "[2]").unwrap();
        assert_eq!(bpann_read_json::<Vec<f64>>(&path).unwrap(), Some(vec![2.0]));
    }

    #[test]
    fn corrupt_json_is_an_error_not_a_missing_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("state.json");
        fs::write(&path, "[1.0,").unwrap();
        assert!(bpann_read_json::<Vec<f64>>(&path).is_err());
    }
}
