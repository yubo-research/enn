pub const WANTED_OPEN_FILES: u64 = 1 << 20;

#[cfg(target_os = "linux")]
mod sys {
    #[repr(C)]
    pub struct Rlimit {
        pub cur: u64,
        pub max: u64,
    }
    pub const RLIMIT_NOFILE: i32 = 7;
    extern "C" {
        pub fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
        pub fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
    }
}

#[cfg(target_os = "linux")]
pub fn open_file_limit() -> Option<(u64, u64)> {
    let mut r = sys::Rlimit { cur: 0, max: 0 };
    (unsafe { sys::getrlimit(sys::RLIMIT_NOFILE, &mut r) } == 0).then_some((r.cur, r.max))
}

#[cfg(target_os = "linux")]
pub fn raise_open_file_limit() -> Option<u64> {
    let (cur, max) = open_file_limit()?;
    let want = max.min(WANTED_OPEN_FILES);
    if cur < want && unsafe { sys::setrlimit(sys::RLIMIT_NOFILE, &sys::Rlimit { cur: want, max }) } == 0 {
        return Some(want);
    }
    Some(cur)
}

#[cfg(not(target_os = "linux"))]
pub fn raise_open_file_limit() -> Option<u64> {
    None
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn the_soft_open_file_limit_is_raised_to_the_hard_limit() {
        let (_, max) = open_file_limit().unwrap();
        let low = max.min(256);
        assert_eq!(unsafe { sys::setrlimit(sys::RLIMIT_NOFILE, &sys::Rlimit { cur: low, max }) }, 0);
        let raised = raise_open_file_limit().unwrap();
        assert_eq!(raised, max.min(WANTED_OPEN_FILES));
        assert_eq!(open_file_limit().unwrap(), (raised, max));
    }
}
