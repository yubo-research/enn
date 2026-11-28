use std::ops::Deref;
use std::sync::Arc;

use super::cache::ObjCache;
use super::cache_shard::{CacheKey, Cached};
use super::row_order::Rows;
use crate::error::ENNError;

pub(crate) const X_COLUMN: u8 = 0;

pub(crate) enum RowRef<'a> {
    Mapped(&'a [f64]),
    Shared(Arc<[f64]>),
}

impl Deref for RowRef<'_> {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match self {
            Self::Mapped(r) => r,
            Self::Shared(r) => r,
        }
    }
}

pub(crate) fn fetch_row<'a>(
    store: Rows<'a>,
    cache: Option<&ObjCache>,
    column: u8,
    i: usize,
) -> Result<RowRef<'a>, ENNError> {
    let Some(cache) = cache.filter(|c| c.caches_rows()) else {
        return store
            .fetch(i, crate::backend::query_pread())
            .map(|r| match r {
                std::borrow::Cow::Borrowed(r) => RowRef::Mapped(r),
                std::borrow::Cow::Owned(r) => RowRef::Shared(r.into()),
            });
    };
    let key = CacheKey::Row {
        column,
        row: i as u32,
    };
    match cache.get_or_load(key, || store.pread(i).map(|r| Cached::Row(r.into())))? {
        Cached::Row(r) => Ok(RowRef::Shared(r)),
        Cached::Node(_) => Err(ENNError::InvalidParameter(
            "row cache entry holds a node".into(),
        )),
    }
}

pub(crate) fn weighted_dist2(a: &[f64], b: &[f64], weights: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let body = a.len() - a.len() % 4;
    for ((ca, cb), cw) in a[..body]
        .chunks_exact(4)
        .zip(b[..body].chunks_exact(4))
        .zip(weights[..body].chunks_exact(4))
    {
        for (l, slot) in acc.iter_mut().enumerate() {
            let d = ca[l] - cb[l];
            *slot += cw[l] * d * d;
        }
    }
    let tail: f64 = (body..a.len())
        .map(|j| weights[j] * (a[j] - b[j]) * (a[j] - b[j]))
        .sum();
    acc.iter().sum::<f64>() + tail
}
