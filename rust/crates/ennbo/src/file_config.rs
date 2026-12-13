use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};

static CONFIG_PATH_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

pub fn set_config_path(path: Option<PathBuf>) -> Result<(), String> {
    *CONFIG_PATH_OVERRIDE.write().expect("config path lock") = path;
    install_bpann_tuning_from_config()
}

pub fn ensure_config_file() -> Result<PathBuf, String> {
    install_bpann_tuning_from_config()?;
    Ok(Config::new().path().to_path_buf())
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

const RETIRED_BPANN_KEYS: &[&str] = &[
    "index_compact_rows_per_fragment",
    "index_compact_fragment_max",
    "search_rows_per_fragment",
    "small_fragment_merge_rows",
    "search_fragment_budget_max",
    "build_seed",
    "structured_build_row_limit",
    "search_beam_width",
    "exhaustive_search_row_limit",
    "skip_refinement_row_limit",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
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
#[serde(default, deny_unknown_fields)]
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

    pub fn load(&self) -> Result<ConfigFile, String> {
        self.ensure_exists()?;
        self.parse().map_err(|e| {
            let msg = format!("invalid ennbo config file {}: {e}", self.path.display());
            eprintln!("ennbo: {msg}");
            msg
        })
    }

    fn parse(&self) -> Result<ConfigFile, String> {
        let text = fs::read_to_string(&self.path).map_err(|e| e.to_string())?;
        let mut table: toml::Table = toml::from_str(&text).map_err(|e| e.to_string())?;
        if let Some(toml::Value::Table(bpann)) = table.get_mut("bpann") {
            for key in RETIRED_BPANN_KEYS {
                bpann.remove(*key);
            }
        }
        let file = ConfigFile::deserialize(table).map_err(|e| e.to_string())?;
        file.bpann.validate()?;
        Ok(file)
    }

    pub fn save(&self, file: &ConfigFile) -> Result<(), String> {
        file.bpann.validate()?;
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = toml::to_string_pretty(file).map_err(|e| e.to_string())?;
        fs::write(&self.path, text).map_err(|e| e.to_string())
    }

    fn ensure_exists(&self) -> Result<(), String> {
        if self.path.exists() {
            return Ok(());
        }
        self.save(&ConfigFile::default()).map_err(|e| {
            let msg = format!("cannot create ennbo config file {}: {e}", self.path.display());
            eprintln!("ennbo: {msg}");
            msg
        })
    }

    fn bpann(&self) -> Result<BpannConfig, String> {
        Ok(self.load()?.bpann)
    }

    pub fn pending_flush_threshold(&self) -> Result<usize, String> {
        Ok(self.bpann()?.pending_flush_threshold)
    }

    pub fn pending_hard_flush_threshold(&self) -> Result<usize, String> {
        Ok(self.bpann()?.resolved_pending_hard_flush_threshold())
    }
}

pub fn install_bpann_tuning_from_config() -> Result<(), String> {
    let cached = Config::new().load()?.bpann.to_tuning();
    ennbo_bpann::set_tuning_provider(Box::new(move || cached));
    Ok(())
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
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 250);
        assert_eq!(cfg.pending_hard_flush_threshold().unwrap(), 3000);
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
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 250);
        let mut file = ConfigFile::default();
        file.bpann.pending_flush_threshold = 2_000;
        file.bpann.pending_hard_flush_threshold = Some(4_000);
        cfg.save(&file).unwrap();
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 2_000);
        assert_eq!(cfg.pending_hard_flush_threshold().unwrap(), 4_000);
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
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 2_000);
        assert_eq!(cfg.pending_hard_flush_threshold().unwrap(), 3_000);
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
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 5_000);
        assert_eq!(cfg.pending_hard_flush_threshold().unwrap(), 5_000);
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
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 250);
        assert_eq!(cfg.pending_hard_flush_threshold().unwrap(), 3000);
    }

    #[test]
    fn explicit_hard_below_soft_is_rejected() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "[bpann]\npending_flush_threshold = 2000\npending_hard_flush_threshold = 1000\n",
        )
        .unwrap();
        let err = Config::with_path(&path).load().unwrap_err();
        assert!(err.contains("pending_hard_flush_threshold"), "{err}");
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

    fn load_error(text: &str) -> String {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, text).unwrap();
        let cfg = Config::with_path(&path);
        let err = cfg.load().unwrap_err();
        assert!(cfg.pending_flush_threshold().is_err());
        assert!(err.contains(path.to_str().unwrap()), "{err}");
        err
    }

    #[test]
    fn load_rejects_out_of_range_value() {
        let err = load_error("[bpann]\npending_flush_threshold = 0\n");
        assert!(err.contains("pending_flush_threshold"), "{err}");
    }

    #[test]
    fn load_rejects_unknown_key() {
        let err = load_error("[bpann]\npending_flush_treshold = 10\n");
        assert!(err.contains("pending_flush_treshold"), "{err}");
    }

    #[test]
    fn load_rejects_unknown_section() {
        let err = load_error("[bpan]\npending_flush_threshold = 10\n");
        assert!(err.contains("bpan"), "{err}");
    }

    #[test]
    fn load_rejects_bad_type() {
        let err = load_error("[bpann]\npending_flush_threshold = \"wide\"\n");
        assert!(err.contains("pending_flush_threshold"), "{err}");
    }

    #[test]
    fn load_rejects_unparseable_file() {
        load_error("[bpann\npending_flush_threshold = 10\n");
    }

    #[test]
    fn load_accepts_valid_override() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "[bpann]\npending_flush_threshold = 10\n").unwrap();
        assert_eq!(Config::with_path(&path).pending_flush_threshold().unwrap(), 10);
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
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 400);
        assert_eq!(cfg.pending_hard_flush_threshold().unwrap(), 3000);
    }

    #[test]
    fn set_config_path_overrides_default() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("override.toml");
        set_config_path(Some(path.clone())).unwrap();
        let cfg = Config::new();
        assert_eq!(cfg.path(), path.as_path());
        assert_eq!(cfg.pending_flush_threshold().unwrap(), 250);
        let _ = set_config_path(None);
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
        set_config_path(Some(path.clone())).unwrap();
        assert_eq!(active_config_path(), path);
        let _ = set_config_path(None);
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
        let t = cfg.load().unwrap().bpann.to_tuning();
        assert_eq!((t.pending_flush_threshold, t.pending_hard_flush_threshold), (700, 9_000));
    }
}
