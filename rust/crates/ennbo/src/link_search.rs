use std::path::{Path, PathBuf};

pub fn has_blas_for_link(dir: &Path) -> bool {
    dir.join("libblas.so").exists()
        || dir.join("libopenblas.so").exists()
        || dir.join("libopenblas.so.0").exists()
}

pub fn openblas_for_link(dir: &Path) -> Option<PathBuf> {
    ["libopenblas.so", "libopenblas.so.0"]
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.exists())
}

pub fn emit_openblas_link(dir: &Path) {
    if let Some(openblas) = openblas_for_link(dir) {
        println!("cargo:rustc-link-arg={}", openblas.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
}

pub fn enclosing_pixi_prefix(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .map(|dir| dir.join(".pixi/envs/default"))
        .find(|prefix| prefix.is_dir())
}

pub fn library_prefix() -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    std::env::var_os("CONDA_PREFIX")
        .map(PathBuf::from)
        .or_else(|| enclosing_pixi_prefix(Path::new(env!("CARGO_MANIFEST_DIR"))))
}

pub fn emit_blas_lapack_link_search_linux() {
    if let Some(prefix) = library_prefix() {
        let lib = prefix.join("lib");
        if has_blas_for_link(&lib) {
            println!(
                "cargo:rustc-link-search=native={}",
                lib.to_str().expect("utf-8 conda lib path")
            );
            emit_openblas_link(&lib);
        }
    }
    for p in ["/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"] {
        if has_blas_for_link(Path::new(p)) {
            println!("cargo:rustc-link-search=native={p}");
            emit_openblas_link(Path::new(p));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn has_blas_for_link_empty_dir() {
        let dir = std::env::temp_dir().join(format!("enn_blas_link_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!has_blas_for_link(Path::new(&dir)));
        assert!(openblas_for_link(Path::new(&dir)).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn enclosing_pixi_prefix_takes_the_nearest_ancestor() {
        let root = std::env::temp_dir().join(format!("enn_pixi_prefix_{}", std::process::id()));
        let (outer, inner) = (root.join(".pixi/envs/default"), root.join("a/.pixi/envs/default"));
        std::fs::create_dir_all(&outer).unwrap();
        std::fs::create_dir_all(&inner).unwrap();
        assert_eq!(enclosing_pixi_prefix(&root.join("b/c")), Some(outer));
        assert_eq!(enclosing_pixi_prefix(&root.join("a/c")), Some(inner));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn emits_directives_for_the_current_prefix() {
        emit_blas_lapack_link_search_linux();
    }

    fn directives_with_conda_prefix(prefix: Option<&Path>) -> Vec<String> {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "link_search::tests::emits_directives_for_the_current_prefix", "--nocapture"]);
        match prefix {
            Some(dir) => child.env("CONDA_PREFIX", dir),
            None => child.env_remove("CONDA_PREFIX"),
        };
        let out = child.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        text.lines()
            .filter_map(|line| line.find("cargo:").map(|at| line[at..].to_string()))
            .collect()
    }

    #[test]
    fn cargo_is_told_to_relink_when_conda_prefix_changes() {
        let root = std::env::temp_dir().join(format!("enn_prefix_switch_{}", std::process::id()));
        let (with_blas, without_blas) = (root.join("with"), root.join("without"));
        std::fs::create_dir_all(with_blas.join("lib")).unwrap();
        std::fs::create_dir_all(without_blas.join("lib")).unwrap();
        std::fs::write(with_blas.join("lib/libopenblas.so"), b"").unwrap();
        let search = format!("cargo:rustc-link-search=native={}", with_blas.join("lib").display());
        for (prefix, finds_blas) in [(Some(&with_blas), true), (Some(&without_blas), false), (None, false)] {
            let directives = directives_with_conda_prefix(prefix.map(PathBuf::as_path));
            assert_eq!(directives.contains(&search), finds_blas, "{prefix:?}: {directives:?}");
            assert!(
                directives.iter().any(|d| d == "cargo:rerun-if-env-changed=CONDA_PREFIX"),
                "{prefix:?}: {directives:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
