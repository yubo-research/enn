use ennbo_bpann::{distance::ScaledMetric, lsm::LsmKdIndex, mmap_store::MmapColumnStore};
use ndarray::Array2;
use std::io::{self, Read};

fn read_matrix(rows: usize, cols: usize) -> Array2<f64> {
    let mut bytes = vec![0; rows * cols * 8];
    io::stdin().read_exact(&mut bytes).unwrap();
    let values = bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
    Array2::from_shape_vec((rows, cols), values.collect()).unwrap()
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    let [n, d, count, k] = args[..] else {
        panic!("need N D queries k")
    };
    let mut x = MmapColumnStore::mmap_open_or_create("x.bin".into(), d, None).unwrap();
    let mut y = MmapColumnStore::mmap_open_or_create("y.bin".into(), 1, None).unwrap();
    x.mmap_append(&read_matrix(n, d).view()).unwrap();
    y.mmap_append(&read_matrix(n, 1).view()).unwrap();
    let queries = read_matrix(count, d);
    let metric = ScaledMetric::unscaled(d);
    let mut index = LsmKdIndex::new("index".into(), d, 1);
    for end in 1..=n {
        index.sync_from_stores(&x, &y, &metric, end).unwrap();
    }
    let (dist, ids, _) = index
        .search_trimmed(&x, &y, &queries.view(), k, false, &metric)
        .unwrap();
    for ((i, j), id) in ids.indexed_iter() {
        println!("{} {}", id, dist[[i, j]]);
    }
}
