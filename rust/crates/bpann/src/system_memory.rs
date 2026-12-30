use std::path::{Path, PathBuf};

const CGROUP_ROOT: &str = "/sys/fs/cgroup";
const CGROUP_V2_LIMIT_FILE: &str = "memory.max";
const CGROUP_V1_LIMIT_FILE: &str = "memory.limit_in_bytes";

pub fn available_ram_bytes() -> Option<usize> {
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let container = container_limit_bytes(&cgroup, Path::new(CGROUP_ROOT));
    physical_ram_bytes().into_iter().chain(container).min()
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn physical_ram_bytes() -> Option<usize> {
    extern "C" {
        fn sysconf(name: std::os::raw::c_int) -> std::os::raw::c_long;
    }
    #[cfg(target_os = "linux")]
    const SC_PHYS_PAGES: std::os::raw::c_int = 85;
    #[cfg(target_os = "macos")]
    const SC_PHYS_PAGES: std::os::raw::c_int = 200;
    let pages = usize::try_from(unsafe { sysconf(SC_PHYS_PAGES) }).ok()?;
    pages.checked_mul(crate::page::os_page_bytes()).filter(|&bytes| bytes > 0)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn physical_ram_bytes() -> Option<usize> {
    None
}

fn container_limit_bytes(proc_self_cgroup: &str, root: &Path) -> Option<usize> {
    proc_self_cgroup.lines().filter_map(|line| smallest_limit(line, root)).min()
}

fn smallest_limit(line: &str, root: &Path) -> Option<usize> {
    let mut fields = line.splitn(3, ':').skip(1);
    let (controllers, path) = (fields.next()?, fields.next()?);
    let (mount, file): (PathBuf, &str) = match controllers {
        "" => (root.to_path_buf(), CGROUP_V2_LIMIT_FILE),
        v1 if v1.split(',').any(|c| c == "memory") => (root.join("memory"), CGROUP_V1_LIMIT_FILE),
        _ => return None,
    };
    let own = mount.join(path.trim_start_matches('/'));
    own.ancestors()
        .take_while(|dir| dir.starts_with(&mount))
        .filter_map(|dir| std::fs::read_to_string(dir.join(file)).ok()?.trim().parse().ok())
        .min()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write(root: &Path, file: &str, text: &str) {
        let path = root.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn the_smallest_limit_of_the_cgroup_and_its_ancestors_counts() {
        let root = TempDir::new().unwrap();
        write(root.path(), "a/memory.max", "3000\n");
        write(root.path(), "a/b/memory.max", "1000\n");
        write(root.path(), "a/b/c/memory.max", "max\n");
        let limit = |text| container_limit_bytes(text, root.path());
        assert_eq!(limit("0::/a/b/c\n"), Some(1000));
        assert_eq!(limit("0::/a\n"), Some(3000));
        assert_eq!(limit("0::/\n"), None);
        assert_eq!(limit(""), None);
    }

    #[test]
    fn a_container_that_sees_only_its_own_cgroup_is_limited_by_the_mount_root() {
        let root = TempDir::new().unwrap();
        write(root.path(), "memory.max", "700\n");
        write(root.path(), "memory/memory.limit_in_bytes", "500\n");
        assert_eq!(container_limit_bytes("0::/\n", root.path()), Some(700));
        let version_1 = "5:cpu,cpuacct:/docker/x\n4:memory:/docker/x\n";
        assert_eq!(container_limit_bytes(version_1, root.path()), Some(500));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn physical_ram_matches_the_kernel_report() {
        let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap();
        let kib: usize = meminfo.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert_eq!(physical_ram_bytes(), Some(kib * 1024));
        assert!(available_ram_bytes().unwrap() <= kib * 1024);
    }
}
