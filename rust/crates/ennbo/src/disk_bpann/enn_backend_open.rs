use std::path::PathBuf;

use ennbo_bpann::lsm::LsmProfile;
use ennbo_bpann::BpannBackend;
use ndarray::{Array1, Array2};

use super::enn_backend::{apply_config_flush_threshold, bpann_err, DiskBpannEnnBackend};
use crate::error::ENNError;
use crate::file_config::install_bpann_tuning_from_config;

impl DiskBpannEnnBackend {
    pub fn new(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        scale_x: bool,
        x_scale: Array1<f64>,
    ) -> Result<Self, ENNError> {
        Self::new_with_profile(
            work_dir,
            train_x,
            train_y,
            train_yvar,
            (scale_x, x_scale),
            LsmProfile::Standard,
        )
    }

    pub fn new_with_profile(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        (scale_x, x_scale): (bool, Array1<f64>),
        profile: LsmProfile,
    ) -> Result<Self, ENNError> {
        install_bpann_tuning_from_config();
        let inner = if train_x.nrows() == 0
            && train_y.nrows() == 0
            && work_dir.join("metadata.json").exists()
        {
            BpannBackend::reopen_lsm(work_dir, profile).map_err(bpann_err)?
        } else {
            BpannBackend::new_lsm(
                work_dir, train_x, train_y, train_yvar, scale_x, x_scale, profile,
            )
            .map_err(bpann_err)?
        };
        let inner = apply_config_flush_threshold(inner);
        let num_metrics = inner.num_metrics();
        Ok(Self { inner, num_metrics })
    }

    pub fn new_empty(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
    ) -> Result<Self, ENNError> {
        Self::new_empty_with_profile(work_dir, num_dim, num_metrics, None, LsmProfile::Standard)
    }

    pub fn new_empty_with_profile(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
        pending_flush_threshold: Option<usize>,
        profile: LsmProfile,
    ) -> Result<Self, ENNError> {
        install_bpann_tuning_from_config();
        let Some(threshold) = pending_flush_threshold else {
            let inner = apply_config_flush_threshold(
                BpannBackend::new_empty_lsm(work_dir, num_dim, num_metrics, profile)
                    .map_err(bpann_err)?,
            );
            return Ok(Self { inner, num_metrics });
        };
        let hard = ennbo_bpann::current_tuning().pending_hard_flush_threshold;
        Self::open_empty_with_thresholds(
            work_dir,
            (num_dim, num_metrics),
            (threshold, hard.max(threshold)),
            profile,
        )
    }

    pub fn new_empty_with_flush_threshold(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
        pending_flush_threshold: usize,
    ) -> Result<Self, ENNError> {
        Self::new_empty_with_profile(
            work_dir,
            num_dim,
            num_metrics,
            Some(pending_flush_threshold),
            LsmProfile::Standard,
        )
    }

    pub fn new_empty_with_flush_thresholds(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
        pending_flush_threshold: usize,
        pending_hard_flush_threshold: usize,
    ) -> Result<Self, ENNError> {
        install_bpann_tuning_from_config();
        Self::open_empty_with_thresholds(
            work_dir,
            (num_dim, num_metrics),
            (pending_flush_threshold, pending_hard_flush_threshold),
            LsmProfile::Standard,
        )
    }

    fn open_empty_with_thresholds(
        work_dir: PathBuf,
        (num_dim, num_metrics): (usize, usize),
        (pending_flush_threshold, pending_hard_flush_threshold): (usize, usize),
        profile: LsmProfile,
    ) -> Result<Self, ENNError> {
        if pending_flush_threshold == 0 {
            return Err(ENNError::InvalidParameter(
                "pending_flush_threshold must be >= 1".to_string(),
            ));
        }
        if pending_hard_flush_threshold == 0 {
            return Err(ENNError::InvalidParameter(
                "pending_hard_flush_threshold must be >= 1".to_string(),
            ));
        }
        if pending_hard_flush_threshold < pending_flush_threshold {
            return Err(ENNError::InvalidParameter(
                "pending_hard_flush_threshold must be >= pending_flush_threshold".to_string(),
            ));
        }
        let inner = BpannBackend::new_empty_lsm(work_dir, num_dim, num_metrics, profile)
            .map_err(bpann_err)?
            .with_pending_flush_threshold(pending_flush_threshold)
            .with_pending_hard_flush_threshold(pending_hard_flush_threshold)
            .with_defer_append_indexing(true);
        Ok(Self { inner, num_metrics })
    }
}
