use crate::error::ENNError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Uncertainty {
    Epistemic,
    Aleatoric,
    #[default]
    Total,
}

impl Uncertainty {
    pub fn from_name(name: &str) -> Result<Self, ENNError> {
        match name.to_ascii_lowercase().as_str() {
            "epistemic" => Ok(Self::Epistemic),
            "aleatoric" => Ok(Self::Aleatoric),
            "total" => Ok(Self::Total),
            other => Err(ENNError::InvalidParameter(format!(
                "unknown uncertainty kind {other:?}; expected 'epistemic', 'aleatoric' or 'total'"
            ))),
        }
    }

    #[inline]
    pub fn combine(self, s_epi: f64, s_ale: f64) -> f64 {
        match self {
            Self::Epistemic => s_epi,
            Self::Aleatoric => s_ale,
            Self::Total => (s_epi * s_epi + s_ale * s_ale).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_parse_and_components_combine() {
        assert_eq!(Uncertainty::from_name("Epistemic").unwrap(), Uncertainty::Epistemic);
        assert_eq!(Uncertainty::from_name("aleatoric").unwrap(), Uncertainty::Aleatoric);
        assert_eq!(Uncertainty::from_name("total").unwrap(), Uncertainty::Total);
        assert!(Uncertainty::from_name("both").is_err());
        assert_eq!(Uncertainty::default(), Uncertainty::Total);
        assert_eq!(Uncertainty::Epistemic.combine(3.0, 4.0), 3.0);
        assert_eq!(Uncertainty::Aleatoric.combine(3.0, 4.0), 4.0);
        assert_eq!(Uncertainty::Total.combine(3.0, 4.0), 5.0);
    }
}
