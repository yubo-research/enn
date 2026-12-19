use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};

pub const PQ_CENTERS: usize = 256;
pub const PQ_BYTES_ENV: &str = "ENNBO_DISKANN_PQ_BYTES";
pub const PQ_DEFAULT_CODE_BYTES: usize = 0;
const KMEANS_ITERS: usize = 10;
const KMEANS_SEED: u64 = 0x5eed_d15c;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PqCodebook {
    pub dim: usize,
    pub bounds: Vec<(usize, usize)>,
    pub centers: Vec<Vec<f32>>,
}

pub fn configured_code_bytes(dim: usize) -> usize {
    let wanted = std::env::var(PQ_BYTES_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(PQ_DEFAULT_CODE_BYTES);
    wanted.min(dim)
}

fn chunk_bounds(dim: usize, m: usize) -> Vec<(usize, usize)> {
    (0..m).map(|c| (c * dim / m, (c + 1) * dim / m)).collect()
}

fn sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn nearest(centers: &[f32], width: usize, v: &[f32]) -> usize {
    let mut best = (f32::INFINITY, 0usize);
    for (c, center) in centers.chunks_exact(width).enumerate() {
        let d = sq(center, v);
        if d < best.0 {
            best = (d, c);
        }
    }
    best.1
}

fn kmeans(samples: &[&[f32]], width: usize, rng: &mut ChaCha8Rng) -> Vec<f32> {
    let k = PQ_CENTERS.min(samples.len()).max(1);
    let mut centers: Vec<f32> = (0..k)
        .flat_map(|_| samples[rng.random_range(0..samples.len())].to_vec())
        .collect();
    let mut sums = vec![0.0f64; k * width];
    let mut counts = vec![0usize; k];
    for _ in 0..KMEANS_ITERS {
        sums.iter_mut().for_each(|s| *s = 0.0);
        counts.iter_mut().for_each(|c| *c = 0);
        for s in samples {
            let c = nearest(&centers, width, s);
            counts[c] += 1;
            for (acc, &x) in sums[c * width..(c + 1) * width].iter_mut().zip(s.iter()) {
                *acc += x as f64;
            }
        }
        for c in (0..k).filter(|&c| counts[c] > 0) {
            for j in 0..width {
                centers[c * width + j] = (sums[c * width + j] / counts[c] as f64) as f32;
            }
        }
    }
    centers.resize(PQ_CENTERS * width, f32::INFINITY);
    centers
}

impl PqCodebook {
    pub fn train(dim: usize, code_bytes: usize, samples: &[Vec<f32>]) -> Self {
        let bounds = chunk_bounds(dim, code_bytes.clamp(1, dim));
        let mut rng = ChaCha8Rng::seed_from_u64(KMEANS_SEED);
        let centers = bounds
            .iter()
            .map(|&(lo, hi)| {
                let parts: Vec<&[f32]> = samples.iter().map(|s| &s[lo..hi]).collect();
                kmeans(&parts, hi - lo, &mut rng)
            })
            .collect();
        Self {
            dim,
            bounds,
            centers,
        }
    }

    pub fn code_bytes(&self) -> usize {
        self.bounds.len()
    }

    pub fn encode(&self, v: &[f32], out: &mut [u8]) {
        for (c, &(lo, hi)) in self.bounds.iter().enumerate() {
            out[c] = nearest(&self.centers[c], hi - lo, &v[lo..hi]) as u8;
        }
    }

    pub fn decode(&self, code: &[u8]) -> Box<[f32]> {
        let mut out = vec![0.0f32; self.dim];
        for (c, &(lo, hi)) in self.bounds.iter().enumerate() {
            let w = hi - lo;
            let k = code[c] as usize;
            out[lo..hi].copy_from_slice(&self.centers[c][k * w..(k + 1) * w]);
        }
        out.into_boxed_slice()
    }

    pub fn query_table(&self, q: &[f32]) -> Vec<f32> {
        let mut table = Vec::with_capacity(self.bounds.len() * PQ_CENTERS);
        for (c, &(lo, hi)) in self.bounds.iter().enumerate() {
            let w = hi - lo;
            table.extend(
                self.centers[c]
                    .chunks_exact(w)
                    .map(|center| sq(center, &q[lo..hi])),
            );
        }
        table
    }
}

pub fn table_distance(table: &[f32], code: &[u8]) -> f32 {
    code.iter()
        .enumerate()
        .map(|(c, &k)| table[c * PQ_CENTERS + k as usize])
        .sum()
}
