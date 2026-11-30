use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::lsh::io_error;
use crate::error::ENNError;

pub(crate) static SYNC_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn sync(file: &File) -> Result<(), ENNError> {
    let t0 = Instant::now();
    let r = file.sync_data().map_err(io_error);
    SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

const ALIGN: usize = 4096;
const O_DIRECT: i32 = 0o40000;
const WRITERS: usize = 8;
const IN_FLIGHT: usize = 4 << 20;

struct Aligned {
    ptr: std::ptr::NonNull<u8>,
    cap: usize,
}

impl Aligned {
    fn new(cap: usize) -> Self {
        let cap = cap.max(ALIGN).div_ceil(ALIGN) * ALIGN;
        let layout = std::alloc::Layout::from_size_align(cap, ALIGN)
            .unwrap_or_else(|_| std::alloc::handle_alloc_error(std::alloc::Layout::new::<u8>()));
        let ptr = std::ptr::NonNull::new(unsafe { std::alloc::alloc(layout) })
            .unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self { ptr, cap }
    }

    fn slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.cap) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(
                self.ptr.as_ptr(),
                std::alloc::Layout::from_size_align_unchecked(self.cap, ALIGN),
            )
        }
    }
}

unsafe impl Send for Aligned {}
unsafe impl Sync for Aligned {}

type Shared<T> = std::sync::Arc<T>;

#[derive(Default)]
struct Pending {
    st: std::sync::Mutex<(usize, Option<String>)>,
    cv: std::sync::Condvar,
}

impl Pending {
    fn add(&self) {
        self.st.lock().unwrap_or_else(|e| e.into_inner()).0 += 1;
    }

    fn done(&self, err: Option<String>) {
        let mut g = self.st.lock().unwrap_or_else(|e| e.into_inner());
        g.0 -= 1;
        if g.1.is_none() {
            g.1 = err;
        }
        self.cv.notify_all();
    }

    fn wait(&self) -> Result<(), ENNError> {
        let mut g = self.st.lock().unwrap_or_else(|e| e.into_inner());
        while g.0 > 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.1.take()
            .map_or(Ok(()), |e| Err(ENNError::InvalidParameter(e)))
    }
}

struct Job {
    file: Shared<File>,
    off: u64,
    buf: Aligned,
    n: usize,
    done: Shared<Pending>,
}

#[derive(Default)]
struct Queue {
    st: std::sync::Mutex<(std::collections::VecDeque<Job>, usize)>,
    cv: std::sync::Condvar,
}

impl Queue {
    fn lock(&self) -> std::sync::MutexGuard<'_, (std::collections::VecDeque<Job>, usize)> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, job: Job) {
        let mut g = self.lock();
        while g.1 > 0 && g.1 + job.buf.cap > IN_FLIGHT {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.1 += job.buf.cap;
        g.0.push_back(job);
        self.cv.notify_all();
    }

    fn work(&self) {
        use std::os::unix::fs::FileExt;
        loop {
            let mut job = {
                let mut g = self.lock();
                loop {
                    match g.0.pop_front() {
                        Some(j) => break j,
                        None => g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner()),
                    }
                }
            };
            let n = job.n;
            let r = job.file.write_all_at(&job.buf.slice()[..n], job.off);
            let cap = job.buf.cap;
            drop(job.buf);
            job.done.done(r.err().map(|e| e.to_string()));
            self.lock().1 -= cap;
            self.cv.notify_all();
        }
    }
}

fn queue() -> &'static Queue {
    static Q: std::sync::OnceLock<&'static Queue> = std::sync::OnceLock::new();
    Q.get_or_init(|| {
        let q: &'static Queue = Box::leak(Box::default());
        for k in 0..WRITERS {
            let _ = std::thread::Builder::new()
                .name(format!("enn-dio{k}"))
                .spawn(move || q.work());
        }
        q
    })
}

pub(crate) struct DirectFile {
    file: Shared<File>,
    buf: Aligned,
    len: usize,
    off: u64,
    direct: bool,
    pending: Shared<Pending>,
}

impl DirectFile {
    pub(crate) fn create(path: &std::path::Path, cap: usize) -> Result<Self, ENNError> {
        Self::open(path, cap, O_DIRECT)
    }

    fn open(path: &std::path::Path, cap: usize, flags: i32) -> Result<Self, ENNError> {
        use std::os::unix::fs::OpenOptionsExt;
        let open = |flags: i32| {
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(flags)
                .open(path)
        };
        let (file, direct) = match open(flags) {
            Ok(f) => (f, flags & O_DIRECT != 0),
            Err(_) => (open(0).map_err(io_error)?, false),
        };
        Ok(Self {
            file: Shared::new(file),
            buf: Aligned::new(cap),
            len: 0,
            off: 0,
            direct,
            pending: Shared::default(),
        })
    }

    pub(crate) fn is_direct(&self) -> bool {
        self.direct
    }

    pub(crate) fn write_all(&mut self, mut data: &[u8]) -> Result<(), ENNError> {
        while !data.is_empty() {
            let take = (self.buf.cap - self.len).min(data.len());
            let at = self.len;
            self.buf.slice()[at..at + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len == self.buf.cap {
                self.drain()?;
            }
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<(), ENNError> {
        use std::os::unix::fs::FileExt;
        let n = self.len;
        if n == 0 {
            return Ok(());
        }
        if !self.direct {
            self.file
                .write_all_at(&self.buf.slice()[..n], self.off)
                .map_err(io_error)?;
        } else if n.is_multiple_of(ALIGN) {
            let fresh = Aligned::new(self.buf.cap);
            let buf = std::mem::replace(&mut self.buf, fresh);
            self.pending.add();
            queue().push(Job {
                file: Shared::clone(&self.file),
                off: self.off,
                buf,
                n,
                done: Shared::clone(&self.pending),
            });
        } else {
            self.pending.wait()?;
            let padded = n.div_ceil(ALIGN) * ALIGN;
            self.buf.slice()[n..padded].fill(0);
            self.file
                .write_all_at(&self.buf.slice()[..padded], self.off)
                .map_err(io_error)?;
            self.file.set_len(self.off + n as u64).map_err(io_error)?;
        }
        self.off += n as u64;
        self.len = 0;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<File, ENNError> {
        self.drain()?;
        self.pending.wait()?;
        let file = Shared::clone(&self.file);
        drop(self);
        Shared::try_unwrap(file).or_else(|f| f.try_clone().map_err(io_error))
    }
}

#[cfg(test)]
mod tests {
    use super::{DirectFile, O_DIRECT};

    fn roundtrip(dir: &std::path::Path, flags: i32) -> bool {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(format!("dio_test_{}_{flags}.bin", std::process::id()));
        let data: Vec<u8> = (0..3 * 8192 + 1000).map(|i| (i * 7 % 251) as u8).collect();
        let mut w = DirectFile::open(&path, 8192, flags).unwrap();
        let direct = w.is_direct();
        for c in data.chunks(1500) {
            w.write_all(c).unwrap();
        }
        drop(w.finish().unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), data);
        std::fs::remove_file(&path).unwrap();
        direct
    }

    #[test]
    fn direct_file_round_trips_unaligned_lengths() {
        let disk = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dio_test");
        for dir in [std::env::temp_dir(), disk] {
            roundtrip(&dir, O_DIRECT);
            assert!(!roundtrip(&dir, 0));
        }
    }
}
