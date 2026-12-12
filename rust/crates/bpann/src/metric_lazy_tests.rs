use super::tests::{assert_exact_top5, backend_with_rows, leaves_fit, page_radii, random_rows};
use super::*;
use ndarray::Array2;
use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};
use tempfile::TempDir;

fn stale_blocks(b: &BpannBackend) -> usize {
    b.index
        .tree
        .as_ref()
        .expect("tree")
        .store
        .frames
        .num_stale_blocks()
}

fn pages_converted_by_one_add(n: usize, rebuild: bool) -> (usize, usize) {
    let x = random_rows(n + 1, 3, 31);
    let dir = TempDir::new().unwrap();
    let mut b = backend_with_rows(&dir, &x.slice(ndarray::s![..n, ..]).to_owned());
    let scale = Array1::from(vec![0.3, 1.0, 2.5]);
    if rebuild {
        b.rebuild_metric(&scale).unwrap();
    } else {
        b.rescale_metric(&scale).unwrap();
    }
    let pages = b.index.tree.as_ref().expect("tree").num_pages();
    let stale = stale_blocks(&b);
    assert_eq!(stale, pages, "a metric change must not convert any page");
    let y = Array2::zeros((1, 1));
    b.append_rows(&x.slice(ndarray::s![n.., ..]), &y.view(), None)
        .unwrap();
    b.ensure_index_sync().unwrap();
    (stale - stale_blocks(&b), pages)
}

#[test]
fn an_add_after_a_metric_change_converts_a_bounded_number_of_pages() {
    for rebuild in [false, true] {
        let (small, small_pages) = pages_converted_by_one_add(3_000, rebuild);
        let (large, large_pages) = pages_converted_by_one_add(48_000, rebuild);
        assert!(large_pages > 10 * small_pages);
        let bound = 4 * crate::index::tree_morph::MORPH_POOL_LEAVES + 16;
        assert!(
            small <= bound && large <= bound,
            "{small} {large} > {bound}"
        );
    }
}

#[test]
fn the_rescale_pass_restores_tight_radii() {
    let x = random_rows(6000, 3, 9);
    let scale = Array1::from(vec![0.05, 1.0, 8.0]);
    let dir = TempDir::new().unwrap();
    let mut b = backend_with_rows(&dir, &x.slice(ndarray::s![..4500, ..]).to_owned());
    let before = page_radii(&b);
    b.rescale_metric(&scale).unwrap();
    assert!(b.index.morphing());
    let y = Array2::zeros((1, 1));
    let mut n = 4500;
    while b.index.morphing() {
        assert!(n < x.nrows(), "rescale pass still running at {n} rows");
        b.append_rows(&x.slice(ndarray::s![n..n + 1, ..]), &y.view(), None)
            .unwrap();
        b.ensure_index_sync().unwrap();
        n += 1;
    }
    assert!(leaves_fit(&b));
    let grow = scale.iter().map(|s| 1.0 / s).fold(0.0, f64::max) as f32;
    let after = page_radii(&b);
    let tighter = before
        .iter()
        .zip(&after)
        .filter(|(&old, &new)| new < old * grow * 0.8)
        .count();
    assert!(
        tighter > before.len() / 2,
        "{tighter} of {} radii are below 0.8 of the max-factor bound",
        before.len()
    );
}

#[test]
fn persisting_a_partly_converted_tree_writes_current_coordinates() {
    let x = random_rows(4500, 3, 5);
    let dir = TempDir::new().unwrap();
    let mut b = backend_with_rows(&dir, &x);
    b.rescale_metric(&Array1::from(vec![0.5, 2.0, 1.25]))
        .unwrap();
    let tree = b.index.tree.as_ref().expect("tree");
    let mut converted = tree.try_clone().unwrap();
    for page in 0..converted.num_pages() as u32 {
        converted.store.make_current(page);
    }
    assert_eq!(converted.store.frames.num_stale_blocks(), 0);
    assert!(tree.store.frames.num_stale_blocks() > 0);
    assert_eq!(tree.page_bytes(), converted.page_bytes());
}

#[test]
fn interleaved_metric_changes_adds_and_queries_stay_exact() {
    let mut rng = ChaCha8Rng::seed_from_u64(41);
    let x = random_rows(7000, 4, 43);
    let q = random_rows(8, 4, 44);
    let dir = TempDir::new().unwrap();
    let mut b = backend_with_rows(&dir, &x.slice(ndarray::s![..3000, ..]).to_owned());
    let mut scale = vec![1.0; 4];
    let y = Array2::zeros((50, 1));
    let mut n = 3000;
    for step in 0..40 {
        if step % 3 == 0 {
            scale = (0..4)
                .map(|_| 10f64.powf(rng.random::<f64>() * 2.0 - 1.0))
                .collect();
            let s = Array1::from(scale.clone());
            if rng.random::<bool>() {
                b.rebuild_metric(&s).unwrap();
            } else {
                b.rescale_metric(&s).unwrap();
            }
        }
        b.append_rows(&x.slice(ndarray::s![n..n + 50, ..]), &y.view(), None)
            .unwrap();
        b.ensure_index_sync().unwrap();
        n += 50;
        assert_exact_top5(&mut b, &x, n, &scale, &q);
        assert!(
            leaves_fit(&b),
            "a leaf radius stopped bounding its rows at step {step}"
        );
    }
}
