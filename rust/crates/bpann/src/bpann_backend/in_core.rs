use ndarray::Array2;

use super::{BpannBackend, SmallNCache};
use crate::error::BpannError;
use crate::large_n_search::fill_neighbor_rows;
use crate::prefix_scan::{score_queries_flat, PrefixPlan, ScoreQueriesFlat};
use crate::small_n_search::{scaled_row, SMALL_N_INCORE_SEARCH_LIMIT};

fn scale_key(backend: &BpannBackend) -> Option<Vec<f64>> {
    backend
        .scale_x
        .then(|| backend.x_scale.as_slice().unwrap().to_vec())
}

pub fn load_or_build_small_n_cache(
    backend: &BpannBackend,
    n: usize,
) -> Result<std::sync::Arc<[f64]>, BpannError> {
    assert!(n <= SMALL_N_INCORE_SEARCH_LIMIT);
    let scale = scale_key(backend);
    {
        let guard = backend.small_n_x_cache.lock().expect("small_n_x_cache");
        if let Some(cache) = guard.as_ref() {
            if cache.n == n && cache.scale == scale {
                return Ok(std::sync::Arc::clone(&cache.rows));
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
    let rows: std::sync::Arc<[f64]> = std::sync::Arc::from(flat.into_boxed_slice());
    *backend.small_n_x_cache.lock().expect("small_n_x_cache") = Some(SmallNCache {
        n,
        scale,
        rows: std::sync::Arc::clone(&rows),
    });
    Ok(rows)
}

impl BpannBackend {
    pub(super) fn search_shared_prefix(
        &self,
        query_rows: &[Vec<f64>],
        out: (&mut Array2<f64>, &mut Array2<i64>),
        k_eff: usize,
        exclude_nearest: bool,
    ) -> Result<bool, BpannError> {
        let total = self.len();
        if total > SMALL_N_INCORE_SEARCH_LIMIT
            || !PrefixPlan::new(query_rows, self.num_dim).reuses_prefix()
        {
            return Ok(false);
        }
        let flat = load_or_build_small_n_cache(self, total)?;
        let args = ScoreQueriesFlat {
            flat: &flat,
            total,
            num_dim: self.num_dim,
            scale_x: self.scale_x,
            x_scale: self.x_scale.as_slice().unwrap(),
            k_eff,
            pool_k: if exclude_nearest {
                (k_eff + 1).min(total)
            } else {
                k_eff
            },
            exclude_nearest,
        };
        fill_neighbor_rows(out.0, out.1, score_queries_flat(query_rows, &args));
        Ok(true)
    }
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

    #[test]
    fn small_n_cache_rebuilds_after_a_scale_change() {
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 1, 1).unwrap();
        b.append_rows(&array![[6.0]].view(), &array![[0.0]].view(), None)
            .unwrap();
        assert_eq!(load_or_build_small_n_cache(&b, 1).unwrap()[0], 6.0);
        b.ensure_index_sync_with_scale(true, &array![2.0]).unwrap();
        assert_eq!(load_or_build_small_n_cache(&b, 1).unwrap()[0], 3.0);
    }
}
