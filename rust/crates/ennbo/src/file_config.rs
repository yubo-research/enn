use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};

static CONFIG_PATH_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

pub fn set_config_path(path: Option<PathBuf>) {
    *CONFIG_PATH_OVERRIDE.write().expect("config path lock") = path;
    install_bpann_tuning_from_config();
}

pub fn ensure_config_file() -> PathBuf {
    install_bpann_tuning_from_config();
    let cfg = Config::new();
    let _ = cfg.load();
    cfg.path().to_path_buf()
}

pub fn default_config_path() -> PathBuf {
    home_dir().join(".ennbo").join("config.toml")
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn active_config_path() -> PathBuf {
    CONFIG_PATH_OVERRIDE
        .read()
        .expect("config path lock")
        .clone()
        .unwrap_or_else(default_config_path)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BpannConfig {
    pub pending_flush_threshold: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_hard_flush_threshold: Option<usize>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub io_pace_bytes_per_s: u64,
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

impl Default for BpannConfig {
    fn default() -> Self {
        ennbo_bpann::BpannTuning::default().into()
    }
}

impl From<ennbo_bpann::BpannTuning> for BpannConfig {
    fn from(t: ennbo_bpann::BpannTuning) -> Self {
        Self {
            pending_flush_threshold: t.pending_flush_threshold,
            pending_hard_flush_threshold: Some(t.pending_hard_flush_threshold),
            io_pace_bytes_per_s: t.io_pace_bytes_per_s,
        }
    }
}

impl BpannConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.to_tuning().validate()
    }

    pub fn resolved_pending_hard_flush_threshold(&self) -> usize {
        self.pending_hard_flush_threshold.unwrap_or_else(|| {
            std::cmp::max(
                ennbo_bpann::DEFAULT_PENDING_HARD_FLUSH_THRESHOLD,
                self.pending_flush_threshold,
            )
        })
    }

    fn to_tuning(&self) -> ennbo_bpann::BpannTuning {
        ennbo_bpann::BpannTuning {
            pending_flush_threshold: self.pending_flush_threshold,
            pending_hard_flush_threshold: self.resolved_pending_hard_flush_threshold(),
            io_pace_bytes_per_s: self.io_pace_bytes_per_s,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConfigFile {
    pub bpann: BpannConfig,
}

#[derive(Debug, Clone)]
pub struct Config {
    path: PathBuf,
}

impl Default for Config {
    fn default() -> Self {
        Self::new()
    }
}

impl Config {
    pub fn new() -> Self {
        Self {
            path: active_config_path(),
        }
    }

    pub fn with_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> ConfigFile {
        self.ensure_exists();
        let file = match fs::read_to_string(&self.path) {
            Ok(text) => toml::from_str(&text).unwrap_or_default(),
            Err(_) => ConfigFile::default(),
        };
        if file.bpann.validate().is_ok() {
            file
        } else {
            ConfigFile::default()
        }
    }

    pub fn save(&self, file: &ConfigFile) -> Result<(), String> {
        file.bpann.validate()?;
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = toml::to_string_pretty(file).map_err(|e| e.to_string())?;
        fs::write(&self.path, text).map_err(|e| e.to_string())
    }

    fn ensure_exists(&self) {
        if self.path.exists() {
            return;
        }
        let _ = self.save(&ConfigFile::default());
    }

    pub fn pending_flush_threshold(&self) -> usize {
        self.load().bpann.pending_flush_threshold
    }

    pub fn pending_hard_flush_threshold(&self) -> usize {
        self.load().bpann.resolved_pending_hard_flush_threshold()
    }

}

pub fn install_bpann_tuning_from_config() {
    let cached = Config::new().load().bpann.to_tuning();
    ennbo_bpann::set_tuning_provider(Box::new(move || cached));
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn creates_default_file_when_missing() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        assert!(!path.exists());
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 250);
        assert_eq!(cfg.pending_hard_flush_threshold(), 3000);
        assert!(path.exists());
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("pending_flush_threshold = 250"));
        assert!(text.contains("pending_hard_flush_threshold = 3000"));
    }

    #[test]
    fn accessors_reread_updated_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 250);
        let mut file = ConfigFile::default();
        file.bpann.pending_flush_threshold = 2_000;
        file.bpann.pending_hard_flush_threshold = Some(4_000);
        cfg.save(&file).unwrap();
        assert_eq!(cfg.pending_flush_threshold(), 2_000);
        assert_eq!(cfg.pending_hard_flush_threshold(), 4_000);
    }

    #[test]
    fn missing_hard_key_with_soft_above_default_preserves_soft() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "[bpann]\npending_flush_threshold = 2000\n",
        )
        .unwrap();
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 2_000);
        assert_eq!(cfg.pending_hard_flush_threshold(), 3_000);
    }

    #[test]
    fn missing_hard_key_with_soft_above_default_hard_uses_soft() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "[bpann]\npending_flush_threshold = 5000\n",
        )
        .unwrap();
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 5_000);
        assert_eq!(cfg.pending_hard_flush_threshold(), 5_000);
    }

    #[test]
    fn missing_hard_key_with_default_soft_uses_default_hard() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "[bpann]\npending_flush_threshold = 250\n",
        )
        .unwrap();
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 250);
        assert_eq!(cfg.pending_hard_flush_threshold(), 3000);
    }

    #[test]
    fn explicit_hard_below_soft_falls_back_to_defaults() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "[bpann]\npending_flush_threshold = 2000\npending_hard_flush_threshold = 1000\n",
        )
        .unwrap();
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 250);
        assert_eq!(cfg.pending_hard_flush_threshold(), 3000);
    }

    #[test]
    fn save_rejects_hard_below_soft() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        let mut file = ConfigFile::default();
        file.bpann.pending_flush_threshold = 500;
        file.bpann.pending_hard_flush_threshold = Some(100);
        let err = cfg.save(&file).unwrap_err();
        assert!(err.contains("pending_hard_flush_threshold"));
    }

    #[test]
    fn save_rejects_invalid_parameters() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        let mut file = ConfigFile::default();
        file.bpann.pending_flush_threshold = 0;
        let err = cfg.save(&file).unwrap_err();
        assert!(err.contains("pending_flush_threshold"));
    }

    #[test]
    fn load_falls_back_to_defaults_on_invalid_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "[bpann]\npending_flush_threshold = 0\n").unwrap();
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 250);
    }

    #[test]
    fn retired_keys_in_an_existing_file_are_ignored() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "[bpann]\npending_flush_threshold = 400\nsearch_beam_width = 4\nindex_compact_fragment_max = 32\n",
        )
        .unwrap();
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.pending_flush_threshold(), 400);
        assert_eq!(cfg.pending_hard_flush_threshold(), 3000);
    }

    #[test]
    fn set_config_path_overrides_default() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("override.toml");
        set_config_path(Some(path.clone()));
        let cfg = Config::new();
        assert_eq!(cfg.path(), path.as_path());
        assert_eq!(cfg.pending_flush_threshold(), 250);
        set_config_path(None);
    }

    #[test]
    fn default_bpann_config_is_valid() {
        assert!(BpannConfig::default().validate().is_ok());
    }

    #[test]
    fn default_config_path_is_home_ennbo() {
        let expected = home_dir().join(".ennbo").join("config.toml");
        assert_eq!(default_config_path(), expected);
        assert!(default_config_path().ends_with("config.toml"));
    }

    #[test]
    fn active_config_path_reflects_override() {
        assert_eq!(active_config_path(), default_config_path());
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("override.toml");
        set_config_path(Some(path.clone()));
        assert_eq!(active_config_path(), path);
        set_config_path(None);
        assert_eq!(active_config_path(), default_config_path());
    }

    #[test]
    fn install_tuning_picks_up_threshold_overrides() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cfg = Config::with_path(&path);
        let mut file = ConfigFile::default();
        file.bpann.pending_flush_threshold = 700;
        file.bpann.pending_hard_flush_threshold = Some(9_000);
        cfg.save(&file).unwrap();
        let t = cfg.load().bpann.to_tuning();
        assert_eq!((t.pending_flush_threshold, t.pending_hard_flush_threshold), (700, 9_000));
    }
}
