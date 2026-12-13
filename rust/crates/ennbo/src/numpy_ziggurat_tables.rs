#![allow(clippy::unreadable_literal, clippy::excessive_precision)]

#[path = "numpy_ziggurat_ki.rs"]
mod numpy_ziggurat_ki;
#[path = "numpy_ziggurat_wi.rs"]
mod numpy_ziggurat_wi;

pub use numpy_ziggurat_ki::KI_DOUBLE;
pub use numpy_ziggurat_wi::{FI_DOUBLE, WI_DOUBLE, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R};
