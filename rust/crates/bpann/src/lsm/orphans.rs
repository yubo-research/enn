use std::collections::HashSet;
use std::ffi::OsString;
use std::fs;
use std::path::Path;

use crate::lsm::node_id::{blocks_path, cells_path};
use crate::lsm::run::LsmRun;

const RUN_FILE_PREFIX: &str = "lsm_";

pub(crate) fn remove_unreferenced_run_files(index_dir: &Path, runs: &[&LsmRun]) {
    let Ok(entries) = fs::read_dir(index_dir) else {
        return;
    };
    let keep: HashSet<OsString> = runs
        .iter()
        .flat_map(|r| {
            [
                r.path_nodes.clone(),
                blocks_path(&r.path_nodes),
                cells_path(&r.path_nodes),
                r.path_leaves.clone(),
                crate::lsm::coords::coords_path(&r.path_leaves),
            ]
        })
        .filter_map(|p| p.file_name().map(|n| n.to_owned()))
        .collect();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with(RUN_FILE_PREFIX) && !keep.contains(&name) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::bpann_backend::BpannBackend;
    use ndarray::Array2;
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;
    use tempfile::TempDir;

    fn names(dir: &Path) -> BTreeSet<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn reopen_deletes_run_files_left_by_a_dead_writer_and_keeps_live_and_foreign_files() {
        let dir = TempDir::new().unwrap();
        let work = dir.path().to_path_buf();
        let index = work.join("index");
        let n = 5000;
        let x = Array2::from_shape_fn((n, 4), |(i, j)| ((i * 7919 + j * 104_729) % 10_007) as f64 / 10_007.0);
        let y = Array2::from_shape_fn((n, 1), |(i, _)| x[[i, 0]]);
        {
            let mut b = BpannBackend::new_empty(work.clone(), 4, 1).unwrap();
            b.append_rows(&x.view(), &y.view(), None).unwrap();
            b.ensure_index_sync().unwrap();
            b.persist_index_to_disk().unwrap();
        }
        let live = names(&index);
        let leaves = live.iter().find(|n| n.ends_with(".leaves")).expect("precondition: a run on disk").clone();
        let stem = leaves.trim_end_matches(".leaves").to_string();
        let mut dead = vec!["lsm_tmp_4000000001_3.raw".to_string()];
        fs::copy(index.join(&leaves), index.join(&dead[0])).unwrap();
        for src in live.iter().filter(|n| n.starts_with(&format!("{stem}."))) {
            let name = src.replacen(&stem, "lsm_4000000001_7", 1);
            fs::copy(index.join(src), index.join(&name)).unwrap();
            dead.push(name);
        }
        fs::write(index.join("operator_notes.txt"), "not ours").unwrap();

        let b = BpannBackend::reopen(work.clone()).unwrap();
        assert_eq!(b.indexed_rows(), n, "the persisted index was adopted, not rebuilt");
        let after = names(&index);
        let still_there: Vec<&String> = dead.iter().filter(|d| after.contains(*d)).collect();
        assert!(still_there.is_empty(), "files of the dead writer survived reopen: {still_there:?}");
        let lost: Vec<&String> = live.iter().filter(|l| !after.contains(*l)).collect();
        assert!(lost.is_empty(), "reopen deleted files the manifest uses: {lost:?}");
        assert!(after.contains("operator_notes.txt"), "reopen deleted a file it did not write");
        let (_, idx) = b.search(&x.slice(ndarray::s![0..3, ..]), 1, false).unwrap();
        assert_eq!(idx.column(0).to_vec(), vec![0, 1, 2]);
    }
}
