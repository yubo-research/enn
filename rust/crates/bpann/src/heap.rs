pub const MMAP_THRESHOLD_BYTES: i32 = 1 << 20;
pub const TRIM_THRESHOLD_BYTES: i32 = 4 << 20;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod glibc {
    extern "C" {
        pub fn mallopt(param: i32, value: i32) -> i32;
        pub fn malloc_trim(pad: usize) -> i32;
    }
    pub const M_TRIM_THRESHOLD: i32 = -1;
    pub const M_MMAP_THRESHOLD: i32 = -3;
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn set_thresholds() -> bool {
    unsafe {
        glibc::mallopt(glibc::M_MMAP_THRESHOLD, MMAP_THRESHOLD_BYTES) == 1
            && glibc::mallopt(glibc::M_TRIM_THRESHOLD, TRIM_THRESHOLD_BYTES) == 1
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn set_thresholds() -> bool {
    false
}

pub fn bound_heap_retention() -> bool {
    static APPLIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *APPLIED.get_or_init(set_thresholds)
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn release_free_heap() -> bool {
    unsafe { glibc::malloc_trim(0) == 1 }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn release_free_heap() -> bool {
    false
}

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod tests {
    use super::*;

    fn resident_bytes() -> usize {
        let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
        let pages: usize = statm.split_whitespace().nth(1).unwrap().parse().unwrap();
        pages * crate::page::os_page_bytes()
    }

    #[test]
    fn freed_heap_between_live_allocations_goes_back_to_the_os() {
        let mut big = Vec::new();
        let mut keep = Vec::new();
        for i in 0..1024u32 {
            big.push(vec![i | 1; 16 << 10]);
            keep.push(Box::new([i; 16]));
        }
        drop(std::hint::black_box(big));
        let before = resident_bytes();
        assert!(release_free_heap());
        let after = resident_bytes();
        assert!(after + (32 << 20) < before, "after {after} before {before}");
        drop(keep);
    }

    #[test]
    fn buffers_above_the_threshold_go_back_to_the_os_when_freed() {
        assert!(bound_heap_retention());
        let warm_up = vec![1u8; 8 << 20];
        drop(std::hint::black_box(warm_up));
        let before = resident_bytes();
        let mut big = Vec::new();
        let mut keep = Vec::new();
        for i in 0..64u8 {
            big.push(vec![i | 1; MMAP_THRESHOLD_BYTES as usize]);
            keep.push(Box::new([i; 64]));
        }
        let peak = resident_bytes();
        drop(std::hint::black_box(big));
        let after = resident_bytes();
        assert!(peak >= before + (48 << 20), "peak {peak} before {before}");
        assert!(after < before + (8 << 20), "after {after} before {before}");
        drop(keep);
    }
}
