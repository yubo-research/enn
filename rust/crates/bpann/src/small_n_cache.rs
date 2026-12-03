use crate::bpann_backend::BpannBackend;
use crate::error::BpannError;
use crate::small_n_search::{scaled_row, SMALL_N_INCORE_SEARCH_LIMIT};

pub fn load_or_build_small_n_cache(
    backend: &BpannBackend,
    n: usize,
) -> Result<std::sync::Arc<[f64]>, BpannError> {
    assert!(n <= SMALL_N_INCORE_SEARCH_LIMIT);
    {
        let guard = backend.small_n_x_cache.lock().expect("small_n_x_cache");
        if let Some((cached_n, ref data)) = *guard {
            if cached_n == n && data.len() == n * backend.num_dim {
                return Ok(std::sync::Arc::clone(data));
            }
        }
    }
    let mut flat = Vec::with_capacity(n * backend.num_dim);
    let mut buf = Vec::with_capacity(backend.num_dim);
    let x_scale = backend.x_scale.as_slice().unwrap();
    for i in 0..n {
        let row = backend.train_x.mmap_row_slice(i)?;
        scaled_row(row, backend.scale_x, x_scale, &mut buf);
        flat.extend_from_slice(&buf);
    }
    let arc: std::sync::Arc<[f64]> = std::sync::Arc::from(flat.into_boxed_slice());
    *backend.small_n_x_cache.lock().expect("small_n_x_cache") =
        Some((n, std::sync::Arc::clone(&arc)));
    Ok(arc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use tempfile::TempDir;

    #[test]
    fn small_n_cache_rebuilds_after_append() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 1, 1).unwrap();
        b.append_rows(&array![[0.0]].view(), &array![[0.0]].view(), None)
            .unwrap();
        let c1 = load_or_build_small_n_cache(&b, 1).unwrap();
        assert_eq!(c1.len(), 1);
        b.append_rows(&array![[5.0]].view(), &array![[1.0]].view(), None)
            .unwrap();
        let c2 = load_or_build_small_n_cache(&b, 2).unwrap();
        assert_eq!(c2.len(), 2);
        assert!((c2[1] - 5.0).abs() < 1e-5);
    }
}
