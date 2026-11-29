use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const TOKENS: [&str; 3] = ["lrows", "nowb", "wb"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hygiene {
    LeafRows = 0,
    NoWriteback = 1,
    AlwaysWriteback = 2,
}

fn parse(spec: &str) -> [bool; TOKENS.len()] {
    let mut on = [false; TOKENS.len()];
    for t in spec.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if let Some(k) = TOKENS.iter().position(|&n| n == t) {
            on[k] = true;
        } else {
            panic!("ENN_HYGIENE: unknown token {t:?} (expected {TOKENS:?})");
        }
    }
    on
}

pub(crate) fn enabled(h: Hygiene) -> bool {
    static ON: std::sync::OnceLock<[bool; TOKENS.len()]> = std::sync::OnceLock::new();
    ON.get_or_init(|| parse(&std::env::var("ENN_HYGIENE").unwrap_or_default()))[h as usize]
}

static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub fn counts() -> [u64; 4] {
    std::array::from_fn(|k| COUNTS[k].load(Ordering::Relaxed))
}

#[cfg(target_os = "linux")]
mod sys {
    use std::os::fd::AsRawFd;

    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        fn sync_file_range(fd: i32, offset: i64, nbytes: i64, flags: u32) -> i32;
    }
    const SYNC_FILE_RANGE_WRITE: u32 = 2;
    const POSIX_FADV_DONTNEED: i32 = 4;

    pub(super) fn dont_need(file: &std::fs::File) -> bool {
        unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) == 0 }
    }

    pub(super) fn start_writeback(file: &std::fs::File) -> bool {
        unsafe { sync_file_range(file.as_raw_fd(), 0, 0, SYNC_FILE_RANGE_WRITE) == 0 }
    }
}

#[cfg(not(target_os = "linux"))]
mod sys {
    pub(super) fn dont_need(_: &std::fs::File) -> bool {
        false
    }

    pub(super) fn start_writeback(_: &std::fs::File) -> bool {
        false
    }
}

pub(crate) fn drop_cached(file: &File) {
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if !sys::dont_need(file) {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn start_writeback(file: &File) {
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    if !sys::start_writeback(file) {
        COUNTS[3].fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn writeback_due() -> bool {
    if enabled(Hygiene::AlwaysWriteback) {
        return true;
    }
    !enabled(Hygiene::NoWriteback) && io_pressure::stalled()
}

mod io_pressure {
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    const MIN_SPAN: Duration = Duration::from_millis(100);
    const STALLED: f64 = 0.3;

    struct State {
        at: Instant,
        total_us: u64,
        last: bool,
        stalled: bool,
    }

    fn path() -> Option<&'static PathBuf> {
        static PATH: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
        PATH.get_or_init(|| {
            let rel = std::fs::read_to_string("/proc/self/cgroup").ok()?;
            let rel = rel.lines().find_map(|l| l.strip_prefix("0::"))?.trim().to_string();
            let cg = PathBuf::from("/sys/fs/cgroup").join(rel.trim_start_matches('/')).join("io.pressure");
            let sys = PathBuf::from("/proc/pressure/io");
            [cg, sys].into_iter().find(|p| total_us(p).is_some())
        })
        .as_ref()
    }

    fn total_us(p: &std::path::Path) -> Option<u64> {
        parse(&std::fs::read_to_string(p).ok()?)
    }

    pub(super) fn parse(text: &str) -> Option<u64> {
        let some = text.lines().find(|l| l.starts_with("some "))?;
        some.split_whitespace().find_map(|kv| kv.strip_prefix("total="))?.parse().ok()
    }

    pub(super) fn share(stall_us: u64, span: Duration) -> bool {
        stall_us as f64 >= STALLED * span.as_micros() as f64
    }

    pub(super) fn stalled() -> bool {
        static STATE: Mutex<Option<State>> = Mutex::new(None);
        let (Some(p), Ok(mut st)) = (path(), STATE.lock()) else {
            return false;
        };
        let now = Instant::now();
        match st.as_mut() {
            Some(s) if now.duration_since(s.at) < MIN_SPAN => s.stalled,
            _ => {
                let Some(total) = total_us(p) else {
                    return false;
                };
                let last = st
                    .as_ref()
                    .is_some_and(|s| share(total.saturating_sub(s.total_us), now.duration_since(s.at)));
                let stalled = last && st.as_ref().is_some_and(|s| s.last);
                *st = Some(State { at: now, total_us: total, last, stalled });
                stalled
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::FileExt;

    #[test]
    fn parse_accepts_tokens() {
        assert_eq!(parse(""), [false; 3]);
        assert_eq!(parse("lrows"), [true, false, false]);
        assert_eq!(parse(" lrows , nowb"), [true, true, false]);
        assert_eq!(parse("nowb,wb"), [false, true, true]);
    }

    #[test]
    fn io_pressure_reads_some_total_and_needs_thirty_percent() {
        let text = "some avg10=0.00 avg60=0.00 avg300=0.00 total=1234\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=99\n";
        assert_eq!(io_pressure::parse(text), Some(1234));
        assert_eq!(io_pressure::parse("full total=3\n"), None);
        let span = std::time::Duration::from_millis(100);
        assert!(!io_pressure::share(29_999, span));
        assert!(io_pressure::share(30_000, span));
        let _ = io_pressure::stalled();
    }

    #[test]
    #[should_panic(expected = "unknown token")]
    fn parse_rejects_unknown_tokens() {
        parse("lrows,bogus");
    }

    #[test]
    fn drop_cached_keeps_contents() {
        let mut f = tempfile::tempfile().expect("tempfile");
        f.write_all(&[1, 2, 3, 4]).expect("write");
        drop_cached(&f);
        start_writeback(&f);
        let mut buf = [0u8; 4];
        f.read_exact_at(&mut buf, 0).expect("read");
        assert_eq!(buf, [1, 2, 3, 4]);
    }
}
