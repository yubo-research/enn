use std::fs::File;
use std::path::Path;
use std::time::{Duration, Instant};

const SPIN_BELOW: Duration = Duration::from_micros(200);
const IO_STATS_PATH: &str = "/proc/self/io";
const READ_FIELD: &str = "rchar:";
const WRITTEN_FIELD: &str = "wchar:";

pub const SYNC_AFTER_BYTES: u64 = 4 << 20;

pub struct IoPacer {
    bytes_per_s: f64,
    io_stats: File,
    store_dir: File,
}

pub struct PaceWindow {
    started: Instant,
    moved: u64,
    stats_read: u64,
}

impl IoPacer {
    pub fn open(bytes_per_s: u64, store_dir: &Path) -> Option<Self> {
        if bytes_per_s == 0 {
            return None;
        }
        let pacer = Self {
            bytes_per_s: bytes_per_s as f64,
            io_stats: File::open(IO_STATS_PATH).ok()?,
            store_dir: File::open(store_dir).ok()?,
        };
        pacer.moved()?;
        Some(pacer)
    }

    #[cfg(unix)]
    fn moved(&self) -> Option<(u64, u64)> {
        use std::os::unix::fs::FileExt;
        let mut buf = [0u8; 512];
        let n = self.io_stats.read_at(&mut buf, 0).ok()?;
        Some((parse_moved(std::str::from_utf8(&buf[..n]).ok()?)?, n as u64))
    }

    #[cfg(not(unix))]
    fn moved(&self) -> Option<(u64, u64)> {
        None
    }

    pub fn start(&self) -> PaceWindow {
        let (moved, stats_read) = self.moved().unwrap_or((0, 0));
        PaceWindow {
            started: Instant::now(),
            moved,
            stats_read,
        }
    }

    pub fn finish(&self, window: PaceWindow, mapped_bytes: u64) -> Duration {
        let moved = self
            .moved()
            .map_or(0, |(now, _)| now.saturating_sub(window.moved + window.stats_read))
            + mapped_bytes;
        if moved >= SYNC_AFTER_BYTES {
            sync_filesystem(&self.store_dir);
        }
        let due = window.started + Duration::from_secs_f64(moved as f64 / self.bytes_per_s);
        wait_until(due)
    }
}

fn sync_filesystem(dir: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn syncfs(fd: i32) -> i32;
        }
        unsafe {
            syncfs(dir.as_raw_fd());
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = dir.sync_all();
    }
}

fn parse_moved(stats: &str) -> Option<u64> {
    let field = |name: &str| {
        stats
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .and_then(|v| v.trim().parse::<u64>().ok())
    };
    Some(field(READ_FIELD)? + field(WRITTEN_FIELD)?)
}

fn wait_until(due: Instant) -> Duration {
    let begin = Instant::now();
    loop {
        let now = Instant::now();
        if now >= due {
            return now - begin;
        }
        let left = due - now;
        if left > SPIN_BELOW {
            std::thread::sleep(left - SPIN_BELOW);
        } else {
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_rate_disables_pacing() {
        assert!(IoPacer::open(0, Path::new(".")).is_none());
    }

    #[test]
    fn parses_bytes_read_plus_written() {
        let stats = "rchar: 10\nwchar: 1234\nsyscr: 3\n";
        assert_eq!(parse_moved(stats), Some(1244));
        assert_eq!(parse_moved("rchar: 1\n"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_window_lasts_at_least_its_bytes_at_the_paced_rate() {
        let pacer = IoPacer::open(1_000_000, Path::new(".")).unwrap();
        let window = pacer.start();
        let t0 = Instant::now();
        pacer.finish(window, 2_000);
        assert!(t0.elapsed() >= Duration::from_micros(2_000));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_window_that_already_took_long_enough_does_not_wait() {
        let pacer = IoPacer::open(u64::MAX, Path::new(".")).unwrap();
        let window = pacer.start();
        assert!(pacer.finish(window, 1) < Duration::from_millis(1));
    }

    #[test]
    fn a_store_dir_that_cannot_be_opened_disables_pacing() {
        assert!(IoPacer::open(1_000_000, Path::new("/nonexistent/store/dir")).is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_window_that_moves_enough_to_sync_still_lasts_its_bytes() {
        let dir = tempfile::TempDir::new().unwrap();
        let pacer = IoPacer::open(1_000_000_000, dir.path()).unwrap();
        let window = pacer.start();
        let t0 = Instant::now();
        std::fs::write(dir.path().join("burst.bin"), vec![1u8; SYNC_AFTER_BYTES as usize]).unwrap();
        pacer.finish(window, 0);
        let due = Duration::from_secs_f64(SYNC_AFTER_BYTES as f64 / 1e9);
        assert!(t0.elapsed() >= due);
    }
}
