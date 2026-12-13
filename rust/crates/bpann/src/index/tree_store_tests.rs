use super::*;
use tempfile::TempDir;

fn store(dir: &TempDir, d: usize) -> TreeStore {
    TreeStore::create(dir.path(), d).unwrap()
}

#[test]
fn pages_keep_their_fields_entries_and_kind() {
    let dir = TempDir::new().unwrap();
    let mut s = store(&dir, 2);
    assert_eq!((s.num_dim(), s.num_pages()), (2, 0));
    let leaf = s.alloc(Kind::Leaf).unwrap();
    let node = s.alloc(Kind::Internal).unwrap();
    assert!(s.is_leaf(leaf) && !s.is_leaf(node));
    assert_eq!((s.len(leaf), s.count(leaf), s.parent(leaf)), (0, 0, None));
    assert_eq!(s.radius(leaf), f32::INFINITY);
    s.push_entry(leaf, 7, &[1.0, 2.0]);
    s.push_entry(leaf, 9, &[3.0, 4.0]);
    assert_eq!(s.ids(leaf), &[7, 9]);
    assert_eq!(s.raw_block(leaf), &[1.0, 2.0, 3.0, 4.0]);
    s.entry_mut(leaf, 1)[0] = 5.0;
    assert_eq!(s.raw_block(leaf), &[1.0, 2.0, 5.0, 4.0]);
    s.set_entries(node, &[leaf], &[0.5, 0.5]);
    s.set_count(node, 2);
    s.set_radius(node, 1.5);
    s.set_parent(leaf, Some(node));
    assert_eq!(
        (s.ids(node), s.count(node), s.radius(node)),
        (&[leaf][..], 2, 1.5)
    );
    assert_eq!(s.parent(leaf), Some(node));
    s.set_kind(node, Kind::Leaf);
    assert!(s.is_leaf(node) && s.len(node) == 1);
    s.block_mut(leaf).iter_mut().for_each(|v| *v = 0.0);
    assert_eq!(s.raw_block(leaf), &[0.0; 4]);
}

#[test]
fn growing_past_the_first_mapping_keeps_every_page() {
    let dir = TempDir::new().unwrap();
    let mut s = store(&dir, 3);
    for i in 0..1000u32 {
        let id = s.alloc(Kind::Leaf).unwrap();
        s.push_entry(id, i, &[i as f32, 0.0, 1.0]);
        s.set_count(id, i as usize);
    }
    assert_eq!(s.num_pages(), 1000);
    assert!(s.file_bytes() >= 1000 * SLOT_ENTRIES * 4 * 4);
    assert!((0..1000u32)
        .all(|i| s.ids(i) == [i] && s.raw_block(i)[0] == i as f32 && s.count(i) == i as usize));
    let copy = s.try_clone().unwrap();
    s.set_count(3, 99);
    assert_eq!((copy.count(3), copy.ids(999)), (3, &[999u32][..]));
}

#[test]
fn a_small_budget_moves_pages_to_files_releases_them_and_keeps_the_data() {
    let dir = TempDir::new().unwrap();
    let mut s = store(&dir, 8);
    s.set_resident_budget(256 << 10).unwrap();
    assert!(s.files.is_none() && !s.residency.tracking());
    for i in 0..4000u32 {
        let id = s.alloc(Kind::Leaf).unwrap();
        s.push_entry(id, i, &[i as f32; 8]);
        assert!(s.residency.estimate() <= 256 << 10);
    }
    assert!(s.files.is_some() && s.residency.tracking());
    s.release_resident();
    assert_eq!(s.residency.estimate(), 0);
    assert!((0..4000u32).all(|i| s.ids(i) == [i] && s.raw_block(i) == [i as f32; 8]));
    s.set_resident_budget(usize::MAX).unwrap();
    assert!(!s.residency.tracking());
    let copy = s.try_clone().unwrap();
    assert!(
        copy.files.is_some(),
        "a copy of a file-backed store is file-backed"
    );
    assert!((0..4000u32).all(|i| copy.ids(i) == [i] && copy.raw_block(i) == [i as f32; 8]));
}

#[test]
fn lowering_the_budget_moves_a_store_to_files() {
    let dir = TempDir::new().unwrap();
    let mut s = store(&dir, 2);
    let id = s.alloc(Kind::Leaf).unwrap();
    s.push_entry(id, 5, &[1.0, 2.0]);
    s.release_resident();
    assert_eq!(s.ids(id), &[5], "releasing anonymous pages keeps them");
    s.set_resident_budget(1024).unwrap();
    assert!(s.files.is_some() && s.residency.tracking());
    assert_eq!((s.ids(id), s.raw_block(id)), (&[5u32][..], &[1.0f32, 2.0][..]));
}

#[test]
#[should_panic(expected = "out of range")]
fn a_page_past_the_end_panics() {
    let dir = TempDir::new().unwrap();
    store(&dir, 1).count(0);
}

#[test]
fn file_backed_pages_are_allocated_before_they_are_written() {
    use std::os::unix::fs::MetadataExt;
    let allocated = |t: &TreeStore| {
        let (meta, slots) = t.files.as_ref().unwrap();
        let used = [META_WORDS * 4, t.slot_words * 4].map(|b| (700 * b) as u64);
        let alloc = [meta, slots].map(|f| f.metadata().unwrap().blocks() * 512);
        assert!(
            alloc[0] >= used[0] && alloc[1] >= used[1],
            "{alloc:?} < {used:?}"
        );
    };
    let dir = TempDir::new().unwrap();
    let mut s = store(&dir, 8);
    for i in 0..300u32 {
        let id = s.alloc(Kind::Leaf).unwrap();
        s.push_entry(id, i, &[i as f32; 8]);
    }
    s.set_resident_budget(64 << 10).unwrap();
    for _ in 300..700u32 {
        s.alloc(Kind::Leaf).unwrap();
    }
    allocated(&s);
    let copy = s.try_clone().unwrap();
    allocated(&copy);
    for t in [&s, &copy] {
        assert!((0..300u32).all(|i| t.ids(i) == [i] && t.raw_block(i) == [i as f32; 8]));
        assert!((300..700u32).all(|i| t.ids(i).is_empty()));
    }
}
