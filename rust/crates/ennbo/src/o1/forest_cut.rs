use std::sync::Arc;

pub(crate) const NIL: u32 = 0;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dir {
    pub scale: f32,
    pub code: Box<[i8]>,
}

impl Dir {
    pub(crate) fn quantize(dir: &[f64]) -> Self {
        let top = dir.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = (top / 127.0) as f32;
        let inv = if scale > 0.0 {
            1.0 / f64::from(scale)
        } else {
            0.0
        };
        Self {
            scale,
            code: dir
                .iter()
                .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
                .collect(),
        }
    }

    pub(crate) fn dot(&self, x: &[f64]) -> f64 {
        f64::from(self.scale)
            * self
                .code
                .iter()
                .zip(x)
                .map(|(&a, b)| f64::from(a) * b)
                .sum::<f64>()
    }

    pub(crate) fn len(&self) -> usize {
        self.code.len()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Cut {
    Seed(u32),
    Pivot(u32, u32),
    Dir(Arc<Dir>),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Leaf {
        ids: Vec<u32>,
        next: u32,
    },
    Split {
        cut: Cut,
        thr: f64,
        left: u32,
        right: u32,
    },
    Free {
        next: u32,
    },
}

pub(crate) fn dual_norm(dir: &Dir, weights: &[f64]) -> f64 {
    f64::from(dir.scale)
        * dir
            .code
            .iter()
            .zip(weights)
            .map(|(&a, w)| f64::from(a) * f64::from(a) / w)
            .sum::<f64>()
            .sqrt()
}
