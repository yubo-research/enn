use std::borrow::Cow;

use ndarray::ArrayView1;

pub const SAME_POINT_D2: f64 = 1e-15;

#[derive(Clone, Debug)]
pub struct ScaledMetric {
    scale: Option<Vec<f64>>,
    inv_scale: Vec<f64>,
}

impl ScaledMetric {
    pub fn new(scale_x: bool, x_scale: &[f64], num_dim: usize) -> Self {
        if scale_x {
            Self {
                scale: Some(x_scale.to_vec()),
                inv_scale: x_scale.iter().map(|&s| 1.0 / s).collect(),
            }
        } else {
            Self {
                scale: None,
                inv_scale: vec![1.0; num_dim],
            }
        }
    }

    pub fn inv_scale(&self) -> &[f64] {
        &self.inv_scale
    }

    #[inline]
    pub fn sq_dist(&self, a: &[f64], b: &[f64]) -> f64 {
        scaled_sq_l2(a, b, self.scale.as_deref())
    }

    #[inline]
    pub fn is_same_point(&self, a: &[f64], b: &[f64]) -> bool {
        self.sq_dist(a, b) <= SAME_POINT_D2
    }
}

#[inline]
fn scaled_sq_l2(a: &[f64], b: &[f64], scale: Option<&[f64]>) -> f64 {
    let mut dist = 0.0f64;
    if let Some(scale) = scale {
        for ((&ai, &bi), &s) in a.iter().zip(b.iter()).zip(scale.iter()) {
            let delta = ai / s - bi / s;
            dist += delta * delta;
        }
    } else {
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            let delta = ai - bi;
            dist += delta * delta;
        }
    }
    dist.max(0.0)
}

pub fn row_sq_l2(
    x: ArrayView1<f64>,
    y: ArrayView1<f64>,
    scale_x: bool,
    x_scale: ArrayView1<f64>,
) -> f64 {
    let a = contiguous(&x);
    let b = contiguous(&y);
    let scale = scale_x.then(|| contiguous(&x_scale));
    scaled_sq_l2(&a, &b, scale.as_deref())
}

fn contiguous<'a>(v: &'a ArrayView1<'_, f64>) -> Cow<'a, [f64]> {
    v.as_slice().map_or_else(|| Cow::Owned(v.to_vec()), Cow::Borrowed)
}

pub fn dist(a: &[f32], b: &[f32]) -> f32 {
    l2_sq_f32(a, b).sqrt()
}

pub fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let mut acc = [0.0f32; LANES];
    let (a_chunks, a_rem) = a.as_chunks::<LANES>();
    let (b_chunks, b_rem) = b.as_chunks::<LANES>();
    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        for ((lane, &x), &y) in acc.iter_mut().zip(ca).zip(cb) {
            let d = x - y;
            *lane += d * d;
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

pub fn bpann_row_to_f32(row: &[f64], scale_x: bool, x_scale: &[f64], out: &mut Vec<f32>) {
    out.clear();
    if scale_x {
        out.extend(
            row.iter()
                .zip(x_scale.iter())
                .map(|(&v, &s)| (v / s) as f32),
        );
    } else {
        out.extend(row.iter().map(|&v| v as f32));
    }
}

pub fn batched_sq_l2_f32(query: &[f32], rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().map(|r| l2_sq_f32(query, r)).collect()
}

pub fn batched_sq_l2_f64_rows(
    query: &[f64],
    train_x: &crate::mmap_store::MmapColumnStore,
    row_ids: &[u32],
    scale_x: bool,
    x_scale: &[f64],
) -> Result<Vec<f64>, crate::error::BpannError> {
    let mut out = Vec::with_capacity(row_ids.len());
    for &id in row_ids {
        let row = train_x.mmap_row_slice(id as usize)?;
        out.push(row_sq_l2(
            ndarray::ArrayView1::from(query),
            ndarray::ArrayView1::from(row),
            scale_x,
            ndarray::ArrayView1::from(x_scale),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod kiss_coverage_tests {
    use crate::mmap_store::MmapColumnStore;
    use ndarray::array;
    use tempfile::TempDir;

    #[test]
    fn distance_units_are_linked() {
        let mut buf = Vec::new();
        crate::distance::bpann_row_to_f32(&[1.0, 2.0], false, &[1.0, 1.0], &mut buf);
        assert_eq!(buf, vec![1.0, 2.0]);
        assert!((crate::distance::l2_sq_f32(&[0.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        let a = array![0.0, 0.0];
        let b = array![1.0, 0.0];
        let s = array![1.0, 1.0];
        let _ = crate::distance::row_sq_l2(a.view(), b.view(), false, s.view());
        let dir = TempDir::new().unwrap();
        let mut store =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), 2, None).unwrap();
        store
            .mmap_append(&array![[0.0, 0.0], [1.0, 0.0]].view())
            .unwrap();
        let _ = crate::distance::batched_sq_l2_f32(&[0.0, 0.0], &[vec![1.0, 0.0]]);
        let _ = crate::distance::batched_sq_l2_f64_rows(
            &[0.0, 0.0],
            &store,
            &[0, 1],
            false,
            &[1.0, 1.0],
        )
        .unwrap();
    }
}
