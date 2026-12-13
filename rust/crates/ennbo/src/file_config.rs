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
    "pending_flush_threshold",
    "pending_hard_flush_threshold",
];

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BpannConfig {
    #[serde(default, skip_serializing_if = "is_zero")]
    pub io_pace_bytes_per_s: u64,
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

impl BpannConfig {
    fn to_tuning(&self) -> ennbo_bpann::BpannTuning {
        ennbo_bpann::BpannTuning {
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
        ConfigFile::deserialize(table).map_err(|e| e.to_string())
    }

    pub fn save(&self, file: &ConfigFile) -> Result<(), String> {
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

    pub fn io_pace_bytes_per_s(&self) -> Result<u64, String> {
        Ok(self.bpann()?.io_pace_bytes_per_s)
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

    fn write_config(dir: &TempDir, text: &str) -> Config {
        let path = dir.path().join("config.toml");
        fs::write(&path, text).unwrap();
        Config::with_path(&path)
    }

    #[test]
    fn creates_default_file_when_missing() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        assert!(!path.exists());
        let cfg = Config::with_path(&path);
        assert_eq!(cfg.io_pace_bytes_per_s().unwrap(), 0);
        assert!(path.exists());
        let text = fs::read_to_string(&path).unwrap();
        assert!(!text.contains("flush_threshold"), "{text}");
    }

    #[test]
    fn accessors_reread_updated_file() {
        let dir = TempDir::new().unwrap();
        let cfg = Config::with_path(dir.path().join("config.toml"));
        assert_eq!(cfg.io_pace_bytes_per_s().unwrap(), 0);
        let file = ConfigFile {
            bpann: BpannConfig {
                io_pace_bytes_per_s: 1_000,
            },
        };
        cfg.save(&file).unwrap();
        assert_eq!(cfg.io_pace_bytes_per_s().unwrap(), 1_000);
        assert!(fs::read_to_string(cfg.path()).unwrap().contains("io_pace_bytes_per_s = 1000"));
    }

    #[test]
    fn retired_flush_threshold_keys_in_an_existing_file_are_ignored() {
        let dir = TempDir::new().unwrap();
        let cfg = write_config(
            &dir,
            "[bpann]\npending_flush_threshold = 2000\npending_hard_flush_threshold = 1000\nio_pace_bytes_per_s = 30\n",
        );
        assert_eq!(cfg.load().unwrap().bpann.io_pace_bytes_per_s, 30);
    }

    #[test]
    fn retired_keys_in_an_existing_file_are_ignored() {
        let dir = TempDir::new().unwrap();
        let cfg = write_config(
            &dir,
            "[bpann]\nsearch_beam_width = 4\nindex_compact_fragment_max = 32\n",
        );
        assert_eq!(cfg.load().unwrap(), ConfigFile::default());
    }

    fn load_error(text: &str) -> String {
        let dir = TempDir::new().unwrap();
        let cfg = write_config(&dir, text);
        let err = cfg.load().unwrap_err();
        assert!(cfg.io_pace_bytes_per_s().is_err());
        assert!(err.contains(cfg.path().to_str().unwrap()), "{err}");
        err
    }

    #[test]
    fn load_rejects_unknown_key() {
        let err = load_error("[bpann]\nio_pace_byte_per_s = 10\n");
        assert!(err.contains("io_pace_byte_per_s"), "{err}");
    }

    #[test]
    fn load_rejects_unknown_section() {
        let err = load_error("[bpan]\nio_pace_bytes_per_s = 10\n");
        assert!(err.contains("bpan"), "{err}");
    }

    #[test]
    fn load_rejects_bad_type() {
        let err = load_error("[bpann]\nio_pace_bytes_per_s = \"wide\"\n");
        assert!(err.contains("io_pace_bytes_per_s"), "{err}");
    }

    #[test]
    fn load_rejects_unparseable_file() {
        load_error("[bpann\nio_pace_bytes_per_s = 10\n");
    }

    #[test]
    fn set_config_path_overrides_default() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("override.toml");
        set_config_path(Some(path.clone())).unwrap();
        let cfg = Config::new();
        assert_eq!(cfg.path(), path.as_path());
        assert_eq!(cfg.io_pace_bytes_per_s().unwrap(), 0);
        let _ = set_config_path(None);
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
    fn install_tuning_picks_up_io_pace() {
        let dir = TempDir::new().unwrap();
        let cfg = write_config(&dir, "[bpann]\nio_pace_bytes_per_s = 300\n");
        let t = cfg.load().unwrap().bpann.to_tuning();
        assert_eq!(t.io_pace_bytes_per_s, 300);
    }
}
