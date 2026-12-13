pub const FORMAT_PAGE_BYTES: usize = 4096;

pub fn os_page_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(read_os_page_bytes)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn read_os_page_bytes() -> usize {
    extern "C" {
        fn sysconf(name: std::os::raw::c_int) -> std::os::raw::c_long;
    }
    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: std::os::raw::c_int = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: std::os::raw::c_int = 29;
    let bytes = unsafe { sysconf(SC_PAGESIZE) };
    if bytes > 0 {
        bytes as usize
    } else {
        FORMAT_PAGE_BYTES
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn read_os_page_bytes() -> usize {
    FORMAT_PAGE_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn os_page_size_matches_getconf_and_is_a_power_of_two() {
        let bytes = os_page_bytes();
        assert!(bytes.is_power_of_two() && bytes >= 4096, "{bytes}");
        let out = std::process::Command::new("getconf").arg("PAGESIZE").output().unwrap();
        let expected: usize = String::from_utf8(out.stdout).unwrap().trim().parse().unwrap();
        assert_eq!(bytes, expected);
    }
}
