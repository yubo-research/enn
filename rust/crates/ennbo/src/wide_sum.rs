#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct WideSum {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

fn exact_sum(a: f64, b: f64) -> WideSum {
    let hi = a + b;
    let b_part = hi - a;
    WideSum {
        hi,
        lo: (a - (hi - b_part)) + (b - b_part),
    }
}

impl WideSum {
    pub(crate) fn difference(a: f64, b: f64) -> Self {
        exact_sum(a, -b)
    }

    pub(crate) fn plus(self, other: Self) -> Self {
        let sum = exact_sum(self.hi, other.hi);
        Self {
            hi: sum.hi,
            lo: self.lo + (other.lo + sum.lo),
        }
    }

    pub(crate) fn minus(self, other: Self) -> Self {
        self.plus(Self {
            hi: -other.hi,
            lo: -other.lo,
        })
    }

    pub(crate) fn square(self) -> Self {
        let hi = self.hi * self.hi;
        Self {
            hi,
            lo: self.hi.mul_add(self.hi, -hi) + 2.0 * self.hi * self.lo + self.lo * self.lo,
        }
    }

    pub(crate) fn times(self, factor: f64) -> Self {
        let hi = self.hi * factor;
        Self {
            hi,
            lo: self.hi.mul_add(factor, -hi) + self.lo * factor,
        }
    }

    pub(crate) fn value(self) -> f64 {
        self.hi + self.lo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_term_that_is_taken_away_again_leaves_the_small_ones() {
        let term = |v: f64| WideSum::difference(v, 0.1);
        let mut sum = WideSum::default();
        for v in [1.0, 2.0, 1e12, 3.0] {
            sum = sum.plus(term(v).square());
        }
        let left = sum.minus(term(1e12).square());
        let expected = 0.9f64.powi(2) + 1.9f64.powi(2) + 2.9f64.powi(2);
        assert!((left.value() / expected - 1.0).abs() < 1e-6, "{} vs {expected}", left.value());
        assert!((left.hi / expected - 1.0).abs() > 0.1, "precondition: a plain sum loses them");
        assert_eq!(WideSum { hi: 3.0, lo: 1e-20 }.times(2.0).value(), 6.0);
    }
}
