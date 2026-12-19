use diskann::graph::search::Knn;
use diskann::neighbor::{BackInserter, Neighbor};
use diskann::provider::DefaultContext;
use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};

use super::index::{build_index, DISKANN_DEFAULT_PARAMS};
use super::pq::{table_distance, PqCodebook};
use super::strategy::GraphStrategy;

fn points(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|_| (0..d).map(|_| rng.random::<f32>()).collect())
        .collect()
}

fn sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

#[test]
fn pq_table_distance_equals_distance_to_decoded_point() {
    let data = points(600, 12, 1);
    let cb = PqCodebook::train(12, 4, &data);
    assert_eq!(cb.code_bytes(), 4);
    let q = &points(1, 12, 2)[0];
    let table = cb.query_table(q);
    let mut code = vec![0u8; 4];
    for p in data.iter().take(20) {
        cb.encode(p, &mut code);
        let decoded = cb.decode(&code);
        assert!((table_distance(&table, &code) - sq(q, &decoded)).abs() < 1e-4);
        assert!(sq(p, &decoded) < sq(p, &[0.5; 12]) + 1.0);
    }
}

#[test]
fn graph_search_with_pq_navigation_finds_true_neighbours() {
    let (n, d, k) = (700, 8, 10);
    let dir = tempfile::TempDir::new().unwrap();
    let data = points(n, d, 3);
    let index = build_index(dir.path(), d, DISKANN_DEFAULT_PARAMS, 0).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    index.provider().write().push(&data[0]).unwrap();
    for (i, p) in data.iter().enumerate() {
        if i == 200 {
            let cb = PqCodebook::train(d, 4, &data[..200]);
            index.provider().write().install_codebook(cb).unwrap();
        }
        let id = (i + 1) as u32;
        rt.block_on(index.insert(&GraphStrategy, &DefaultContext, &id, p.as_slice()))
            .unwrap();
    }
    let mut hits = 0;
    let queries = points(30, d, 4);
    for q in &queries {
        let mut out = vec![Neighbor::<u32>::default(); 100];
        let mut sink = BackInserter::new(out.as_mut_slice());
        let params = Knn::new(100, None).unwrap();
        rt.block_on(index.search(
            params,
            &GraphStrategy,
            &DefaultContext,
            q.as_slice(),
            &mut sink,
        ))
        .unwrap();
        let mut found: Vec<(f32, usize)> = out
            .iter()
            .filter(|nb| *nb.id() > 0)
            .map(|nb| {
                let row = (*nb.id() - 1) as usize;
                (sq(q, &data[row]), row)
            })
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut truth: Vec<(f32, usize)> = data
            .iter()
            .enumerate()
            .map(|(i, p)| (sq(q, p), i))
            .collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0));
        let truth: Vec<usize> = truth.iter().take(k).map(|t| t.1).collect();
        hits += found
            .iter()
            .take(k)
            .filter(|f| truth.contains(&f.1))
            .count();
    }
    let recall = hits as f64 / (queries.len() * k) as f64;
    assert!(recall >= 0.9, "recall with PQ navigation = {recall}");
}
