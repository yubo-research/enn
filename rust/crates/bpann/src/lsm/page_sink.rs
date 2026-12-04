use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::BpannError;
use crate::lsm::run::io_err;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RunMedium {
    Disk,
    Memory,
}

pub(crate) enum PageSink {
    File(BufWriter<File>),
    Memory(Vec<u8>),
}

impl PageSink {
    pub(crate) fn create(path: &Path, medium: RunMedium, buf_bytes: usize) -> Result<Self, BpannError> {
        Ok(match medium {
            RunMedium::Disk => Self::File(BufWriter::with_capacity(buf_bytes, create_truncated(path)?)),
            RunMedium::Memory => Self::Memory(Vec::new()),
        })
    }

    pub(crate) fn write_all(&mut self, bytes: &[u8]) -> Result<(), BpannError> {
        match self {
            Self::File(w) => w.write_all(bytes).map_err(io_err),
            Self::Memory(v) => {
                v.extend_from_slice(bytes);
                Ok(())
            }
        }
    }

    pub(crate) fn file_mut(&mut self) -> Option<&mut BufWriter<File>> {
        match self {
            Self::File(w) => Some(w),
            Self::Memory(_) => None,
        }
    }

    pub(crate) fn into_bytes(self) -> Result<Vec<u8>, BpannError> {
        match self {
            Self::File(mut w) => {
                w.flush().map_err(io_err)?;
                Ok(Vec::new())
            }
            Self::Memory(v) => Ok(v),
        }
    }
}

pub(crate) fn create_truncated(path: &Path) -> Result<File, BpannError> {
    OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)
        .map_err(io_err)
}
