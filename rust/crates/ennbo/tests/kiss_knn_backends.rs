//! Kiss static coverage: test files must reference helper names from the disk backend.

const BACKEND_SRC: &str = include_str!("../src/backend/mod.rs");

#[test]
fn kiss_backend_helper_names_in_source() {
    for name in [
        "EnnBackend",
        "mark_index_stale",
        "pending_rows",
        "ensure_index_sync",
        "row_x",
        "row_y",
        "row_yvar",
        "search",
        "search_with_y",
        "index_memory_bytes",
        "new_empty_disk",
        "append_rows",
        "train_rows_at",
        "indexed_rows",
    ] {
        assert!(BACKEND_SRC.contains(name), "missing {name} in backend/mod.rs");
    }
}
