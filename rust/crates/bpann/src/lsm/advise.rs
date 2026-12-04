use std::fs::File;
use std::path::Path;

pub struct Readahead {
    issued: u64,
    window: u64,
}

pub(crate) const READAHEAD_WINDOW: u64 = 4 << 20;
const READAHEAD_CHUNK: u64 = 1 << 20;

impl Default for Readahead {
    fn default() -> Self {
        Self::with_window(READAHEAD_WINDOW)
    }
}

impl Readahead {
    pub(crate) const fn with_window(window: u64) -> Self {
        Self { issued: 0, window }
    }

    pub fn advance(&mut self, file: &File, pos: u64, len: u64) {
        self.issued = self.issued.max(pos);
        let want = pos.saturating_add(self.window).min(len);
        while self.issued < want {
            let n = READAHEAD_CHUNK.min(len - self.issued);
            fadvise_willneed(file, self.issued, n);
            self.issued += n;
        }
    }
}

pub fn prefetch_file(path: &Path) {
    if let Ok(f) = File::open(path) {
        fadvise_willneed(&f, 0, 0);
    }
}

pub fn fadvise_random(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_RANDOM: i32 = 1;
        unsafe {
            posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
    }
}

pub const WRITEBACK_PAGE: u64 = 4096;

pub fn advise_writeback_range(file: &File, end: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn sync_file_range(fd: i32, offset: i64, nbytes: i64, flags: u32) -> i32;
        }
        const SYNC_FILE_RANGE_WRITE: u32 = 2;
        if end > 0 {
            unsafe {
                sync_file_range(file.as_raw_fd(), 0, end as i64, SYNC_FILE_RANGE_WRITE);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, end);
    }
}

pub fn advise_writeback(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn sync_file_range(fd: i32, offset: i64, nbytes: i64, flags: u32) -> i32;
        }
        const SYNC_FILE_RANGE_WRITE: u32 = 2;
        unsafe {
            sync_file_range(file.as_raw_fd(), 0, 0, SYNC_FILE_RANGE_WRITE);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
    }
}

pub fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_DONTNEED: i32 = 4;
        unsafe {
            posix_fadvise(file.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

pub fn fadvise_willneed(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_WILLNEED: i32 = 3;
        unsafe {
            posix_fadvise(file.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_WILLNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}
