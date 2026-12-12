use memmap2::MmapMut;
use std::fs::File;
use std::io;

const ZERO_CHUNK_BYTES: usize = 1 << 16;

pub fn reserve_file_range(file: &File, offset: u64, len: u64) -> io::Result<()> {
    let zeros = vec![0u8; ZERO_CHUNK_BYTES.min(len as usize)];
    let end = offset + len;
    let mut at = offset;
    while at < end {
        let n = (end - at).min(zeros.len() as u64) as usize;
        write_at(file, &zeros[..n], at)?;
        at += n as u64;
    }
    Ok(())
}

pub fn reserve_pages(
    files: &(File, File),
    page_bytes: (usize, usize),
    first: usize,
    end: usize,
) -> io::Result<(usize, usize)> {
    let ((m, s), n) = (page_bytes, end - first);
    reserve_file_range(&files.0, (first * m) as u64, (n * m) as u64)?;
    reserve_file_range(&files.1, (first * s) as u64, (n * s) as u64)?;
    Ok((end * m, end * s))
}

pub fn grow_file(file: &File, new_len: u64) -> io::Result<()> {
    let old_len = file.metadata()?.len();
    file.set_len(new_len)?;
    if new_len > old_len {
        reserve_file_range(file, old_len, new_len - old_len)?;
    }
    Ok(())
}

pub fn remap_file(file: &File, map: &mut MmapMut, new_len: usize) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    if !map.is_empty() {
        return unsafe { map.remap(new_len, memmap2::RemapOptions::new().may_move(true)) };
    }
    *map = unsafe { MmapMut::map_mut(file) }?;
    Ok(())
}

#[cfg(unix)]
fn write_at(file: &File, buf: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, at)
}

#[cfg(not(unix))]
fn write_at(mut file: &File, buf: &[u8], at: u64) -> io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    file.seek(SeekFrom::Start(at))?;
    file.write_all(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn grow_file_allocates_the_new_range_and_keeps_the_old_bytes() {
        let f = tempfile::tempfile().unwrap();
        std::os::unix::fs::FileExt::write_all_at(&f, &[7u8; 10], 0).unwrap();
        grow_file(&f, 3 * ZERO_CHUNK_BYTES as u64 + 5).unwrap();
        let meta = f.metadata().unwrap();
        assert_eq!(meta.len(), 3 * ZERO_CHUNK_BYTES as u64 + 5);
        assert!(
            meta.blocks() * 512 >= meta.len(),
            "the grown range is allocated, not sparse"
        );
        let mut head = [0u8; 12];
        std::os::unix::fs::FileExt::read_exact_at(&f, &mut head, 0).unwrap();
        assert_eq!(head, [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 0, 0]);
    }

    #[test]
    fn reserve_allocates_only_the_requested_range() {
        let f = tempfile::tempfile().unwrap();
        f.set_len(1 << 22).unwrap();
        reserve_file_range(&f, 1 << 21, 8192).unwrap();
        let blocks = f.metadata().unwrap().blocks() * 512;
        assert!(
            (8192..1 << 20).contains(&blocks),
            "allocated {blocks} bytes"
        );
    }

    #[test]
    fn shrinking_or_equal_length_writes_nothing() {
        let f = tempfile::tempfile().unwrap();
        grow_file(&f, 4096).unwrap();
        grow_file(&f, 4096).unwrap();
        grow_file(&f, 100).unwrap();
        assert_eq!(f.metadata().unwrap().len(), 100);
    }
}
