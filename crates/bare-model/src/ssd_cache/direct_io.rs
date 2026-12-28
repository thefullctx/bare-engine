//! `O_DIRECT` file I/O for page-aligned SSD cache buffers.
//!
//! `O_DIRECT` requires the file offset, the buffer length and the buffer address
//! all to be multiples of the alignment (4096 bytes). [`AlignedBuf`] provides a
//! zero-initialized buffer whose address is aligned without any `unsafe` code,
//! and the helpers below fall back transparently to ordinary buffered I/O when
//! the platform or filesystem does not support `O_DIRECT`.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

#[cfg(not(target_os = "linux"))]
use std::io::Seek;
#[cfg(target_os = "linux")]
use std::os::unix::fs::{FileExt, OpenOptionsExt};

/// Alignment required by `O_DIRECT`: file offsets, buffer lengths and buffer
/// addresses must all be multiples of this.
pub const DIRECT_ALIGN: usize = 4096;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT_FLAG: i32 = 0o200000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const O_DIRECT_FLAG: i32 = 0o40000;

/// A zero-initialized byte buffer whose starting address is aligned to
/// [`DIRECT_ALIGN`].
///
/// The buffer is backed by a `Vec<u8>` overallocated by [`DIRECT_ALIGN`] bytes;
/// the usable window starts at the first aligned address inside that allocation.
/// No method exposes the underlying allocation's length or capacity, so it can
/// never reallocate and the aligned window stays valid for the buffer's life.
/// This avoids any `unsafe` code.
///
/// An empty buffer has no allocation; [`AlignedBuf::is_aligned`] reports `true`
/// for it by definition, since there is no address to misalign.
#[derive(Debug)]
pub struct AlignedBuf {
    storage: Vec<u8>,
    start: usize,
    len: usize,
}

impl AlignedBuf {
    /// Allocate a zero-initialized buffer of exactly `len` bytes whose starting
    /// address is aligned to [`DIRECT_ALIGN`].
    pub fn new_zeroed(len: usize) -> Self {
        if len == 0 {
            return Self {
                storage: Vec::new(),
                start: 0,
                len: 0,
            };
        }
        let storage = vec![
            0u8;
            len.checked_add(DIRECT_ALIGN)
                .expect("AlignedBuf size overflow")
        ];
        let addr = storage.as_ptr() as usize;
        let rem = addr % DIRECT_ALIGN;
        let start = if rem == 0 { 0 } else { DIRECT_ALIGN - rem };
        debug_assert!(start + len <= storage.len());
        Self {
            storage,
            start,
            len,
        }
    }

    /// Number of bytes in the buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The buffer contents as a byte slice.
    pub fn as_slice(&self) -> &[u8] {
        &self.storage[self.start..self.start + self.len]
    }

    /// The buffer contents as a mutable byte slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.storage[self.start..self.start + self.len]
    }

    /// Whether the buffer's starting address is aligned to [`DIRECT_ALIGN`].
    ///
    /// Always `true` for an empty buffer, which has no address to check.
    pub fn is_aligned(&self) -> bool {
        self.len == 0 || (self.as_slice().as_ptr() as usize).is_multiple_of(DIRECT_ALIGN)
    }
}

/// Whether `offset` and `buf` satisfy the `O_DIRECT` alignment rules: the offset
/// and the buffer length are multiples of [`DIRECT_ALIGN`] and the buffer's
/// starting address is a multiple of [`DIRECT_ALIGN`].
pub fn is_direct_aligned(offset: u64, buf: &[u8]) -> bool {
    offset.is_multiple_of(DIRECT_ALIGN as u64)
        && buf.len().is_multiple_of(DIRECT_ALIGN)
        && (buf.as_ptr() as usize).is_multiple_of(DIRECT_ALIGN)
}

/// Whether `err` indicates that `O_DIRECT` is not supported by the filesystem
/// or kernel, as opposed to a genuine I/O failure.
#[cfg(target_os = "linux")]
fn is_direct_unsupported(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::EINVAL) | Some(libc::EOPNOTSUPP) | Some(libc::ENOSYS)
    )
}

/// `fsync` an open file, unwrapping the shared lock helper's error type.
fn sync_file(file: &File) -> io::Result<()> {
    match super::lock::fsync_file(file) {
        Ok(()) => Ok(()),
        Err(super::lock::LockError::Io(err)) => Err(err),
        Err(other) => Err(io::Error::other(other.to_string())),
    }
}

/// Write `data` to `path`, creating or truncating it.
///
/// On Linux, when `data` is `O_DIRECT`-aligned, the write is attempted with
/// `O_DIRECT` first; if opening or writing fails because the filesystem does
/// not support `O_DIRECT`, the write is retried with ordinary buffered I/O.
/// When `sync` is true the file is `fsync`ed before returning.
///
/// Returns `Ok(true)` when the write completed via `O_DIRECT`, or `Ok(false)`
/// when it used buffered I/O.
pub fn write_aligned_file(path: &Path, data: &[u8], sync: bool) -> io::Result<bool> {
    #[cfg(target_os = "linux")]
    if is_direct_aligned(0, data) {
        match OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(O_DIRECT_FLAG | libc::O_CLOEXEC)
            .open(path)
        {
            Ok(mut file) => match file.write_all(data) {
                Ok(()) => {
                    if sync {
                        sync_file(&file)?;
                    }
                    return Ok(true);
                }
                Err(err) if is_direct_unsupported(&err) => {
                    // Fall through to the buffered retry below; reopening with
                    // truncation discards any partial `O_DIRECT` write.
                }
                Err(err) => return Err(err),
            },
            Err(err) if is_direct_unsupported(&err) => {
                // Fall through to the buffered retry below.
            }
            Err(err) => return Err(err),
        }
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.write_all(data)?;
    if sync {
        sync_file(&file)?;
    }
    Ok(false)
}

/// Read the full contents of `path` into `buf`, which must match the file's
/// length.
///
/// On Linux, when `buf` is `O_DIRECT`-aligned, the read is attempted with
/// `O_DIRECT` first; if opening or reading fails because the filesystem does
/// not support `O_DIRECT`, the read is retried with ordinary buffered I/O.
///
/// Returns `Ok(true)` when the read completed via `O_DIRECT`, or `Ok(false)`
/// when it used buffered I/O.
pub fn read_aligned_file(path: &Path, buf: &mut [u8]) -> io::Result<bool> {
    #[cfg(target_os = "linux")]
    if is_direct_aligned(0, buf) {
        match OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT_FLAG | libc::O_CLOEXEC)
            .open(path)
        {
            Ok(file) => match file.read_exact_at(buf, 0) {
                Ok(()) => return Ok(true),
                Err(err) if is_direct_unsupported(&err) => {
                    // Fall through to the buffered retry below.
                }
                Err(err) => return Err(err),
            },
            Err(err) if is_direct_unsupported(&err) => {
                // Fall through to the buffered retry below.
            }
            Err(err) => return Err(err),
        }
    }
    let mut file = File::open(path)?;
    file.read_exact(buf)?;
    Ok(false)
}

/// Positional read from `path` at `offset`, filling `buf`.
///
/// On Linux, when `offset` and `buf` are `O_DIRECT`-aligned, the read is
/// attempted with `O_DIRECT` first; if opening or reading fails because the
/// filesystem does not support `O_DIRECT`, the read is retried with ordinary
/// buffered positional I/O.
///
/// Returns `Ok(true)` when the read completed via `O_DIRECT`, or `Ok(false)`
/// when it used buffered I/O.
pub fn pread_aligned(path: &Path, offset: u64, buf: &mut [u8]) -> io::Result<bool> {
    #[cfg(target_os = "linux")]
    if is_direct_aligned(offset, buf) {
        match OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT_FLAG | libc::O_CLOEXEC)
            .open(path)
        {
            Ok(file) => match file.read_exact_at(buf, offset) {
                Ok(()) => return Ok(true),
                Err(err) if is_direct_unsupported(&err) => {
                    // Fall through to the buffered retry below.
                }
                Err(err) => return Err(err),
            },
            Err(err) if is_direct_unsupported(&err) => {
                // Fall through to the buffered retry below.
            }
            Err(err) => return Err(err),
        }
    }
    #[cfg(target_os = "linux")]
    {
        let file = File::open(path)?;
        file.read_exact_at(buf, offset)?;
        Ok(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut file = File::open(path)?;
        file.seek(io::SeekFrom::Start(offset))?;
        file.read_exact(buf)?;
        Ok(false)
    }
}

/// Cached read handle that keeps a single descriptor open across positional reads.
///
/// On Linux it opens with `O_DIRECT | O_CLOEXEC` when supported by the filesystem
/// and otherwise opens a normal buffered descriptor so repeated reads never reopen
/// the file.
#[derive(Debug)]
pub struct DirectFile {
    path: PathBuf,
    file: File,
    direct: bool,
}

impl DirectFile {
    /// Open `path` for read-only positional access, preferring `O_DIRECT` on Linux.
    pub fn open_read(path: &Path) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            match OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT_FLAG | libc::O_CLOEXEC)
                .open(path)
            {
                Ok(file) => {
                    return Ok(Self {
                        path: path.to_path_buf(),
                        file,
                        direct: true,
                    });
                }
                Err(err) if is_direct_unsupported(&err) => {}
                Err(err) => return Err(err),
            }
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_CLOEXEC)
                .open(path)?;
            Ok(Self {
                path: path.to_path_buf(),
                file,
                direct: false,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let file = File::open(path)?;
            Ok(Self {
                path: path.to_path_buf(),
                file,
                direct: false,
            })
        }
    }

    /// Whether the cached descriptor was opened with `O_DIRECT`.
    pub fn is_direct(&self) -> bool {
        self.direct
    }

    /// Length of the underlying file in bytes.
    pub fn file_len(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    /// Positional read at `offset`, filling `buf`, reusing the open descriptor on
    /// aligned `O_DIRECT` reads and on non-`O_DIRECT` filesystems.
    ///
    /// Returns `Ok(true)` when read via `O_DIRECT`, or `Ok(false)` when buffered.
    pub fn pread_aligned(&self, offset: u64, buf: &mut [u8]) -> io::Result<bool> {
        #[cfg(target_os = "linux")]
        {
            if self.direct && is_direct_aligned(offset, buf) {
                match self.file.read_exact_at(buf, offset) {
                    Ok(()) => return Ok(true),
                    Err(err) if is_direct_unsupported(&err) => {}
                    Err(err) => return Err(err),
                }
            }
            if !self.direct {
                self.file.read_exact_at(buf, offset)?;
                return Ok(false);
            }
            let file = File::open(&self.path)?;
            file.read_exact_at(buf, offset)?;
            Ok(false)
        }
        #[cfg(not(target_os = "linux"))]
        {
            pread_aligned(&self.path, offset, buf)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    /// Unique temporary directory, removed when dropped.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "bare-direct-io-test-{}-{nanos}-{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn file(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn aligned_buf_alignment_and_zeroed() {
        for len in [0usize, 1, 4096, 8192, 65536] {
            let mut buf = AlignedBuf::new_zeroed(len);
            assert_eq!(buf.len(), len);
            assert_eq!(buf.is_empty(), len == 0);
            assert!(buf.is_aligned(), "len {len} not aligned");
            assert_eq!(buf.as_slice().len(), len);
            assert!(
                buf.as_slice().iter().all(|&b| b == 0),
                "len {len} not zeroed"
            );
            if len > 0 {
                for (i, byte) in buf.as_mut_slice().iter_mut().enumerate() {
                    *byte = (i % 251) as u8;
                }
                assert_eq!(buf.as_slice(), &pattern(len)[..]);
            }
        }
    }

    #[test]
    fn is_direct_aligned_checks() {
        let aligned = AlignedBuf::new_zeroed(8192);
        assert!(is_direct_aligned(0, aligned.as_slice()));
        assert!(is_direct_aligned(4096, aligned.as_slice()));
        assert!(is_direct_aligned(8192, aligned.as_slice()));

        for offset in [1u64, 512, 4095] {
            assert!(
                !is_direct_aligned(offset, aligned.as_slice()),
                "offset {offset}"
            );
        }
        for len in [4095usize, 4097] {
            let buf = AlignedBuf::new_zeroed(len);
            assert!(!is_direct_aligned(0, buf.as_slice()), "len {len}");
        }
        // Right length, wrong address: a subslice shifted by one byte.
        assert!(!is_direct_aligned(0, &aligned.as_slice()[1..4097]));
    }

    #[test]
    fn write_and_read_aligned_roundtrip() {
        let dir = TempDir::new();
        let path = dir.file("roundtrip.bin");
        let expected = pattern(16 * 1024);
        let mut src = AlignedBuf::new_zeroed(expected.len());
        src.as_mut_slice().copy_from_slice(&expected);

        assert!(write_aligned_file(&path, src.as_slice(), true).is_ok());

        let mut dst = AlignedBuf::new_zeroed(expected.len());
        assert!(read_aligned_file(&path, dst.as_mut_slice()).is_ok());
        assert_eq!(dst.as_slice(), &expected[..]);
    }

    #[test]
    fn pread_aligned_and_unaligned_fallback() {
        let dir = TempDir::new();
        let path = dir.file("pread.bin");
        let expected = pattern(32 * 1024);
        let mut src = AlignedBuf::new_zeroed(expected.len());
        src.as_mut_slice().copy_from_slice(&expected);
        assert!(write_aligned_file(&path, src.as_slice(), false).is_ok());

        let mut buf = AlignedBuf::new_zeroed(8192);
        let _ = pread_aligned(&path, 8192, buf.as_mut_slice()).expect("aligned pread");
        assert_eq!(buf.as_slice(), &expected[8192..16384]);

        let mut unaligned = vec![0u8; 4096];
        assert!(!pread_aligned(&path, 4097, &mut unaligned).expect("unaligned pread"));
        assert_eq!(&unaligned[..], &expected[4097..8193]);

        let mut eof = AlignedBuf::new_zeroed(4096);
        let err = pread_aligned(&path, 32 * 1024, eof.as_mut_slice()).expect_err("EOF pread");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn write_unaligned_falls_back_to_buffered() {
        let dir = TempDir::new();
        let path = dir.file("unaligned.bin");
        let data = pattern(5000);
        assert!(!write_aligned_file(&path, &data, true).expect("unaligned write"));
        assert_eq!(std::fs::read(&path).expect("read back"), data);
    }

    #[test]
    fn direct_file_reuses_handle_for_aligned_and_unaligned_reads() {
        let dir = TempDir::new();
        let path = dir.file("cached.bin");
        let expected = pattern(32 * 1024);
        let mut src = AlignedBuf::new_zeroed(expected.len());
        src.as_mut_slice().copy_from_slice(&expected);
        assert!(write_aligned_file(&path, src.as_slice(), false).is_ok());

        let file = DirectFile::open_read(&path).expect("open_read");
        assert_eq!(file.file_len().expect("file_len"), expected.len() as u64);
        let _ = file.is_direct();

        let mut buf = AlignedBuf::new_zeroed(8192);
        let _ = file
            .pread_aligned(0, buf.as_mut_slice())
            .expect("first aligned read");
        assert_eq!(buf.as_slice(), &expected[..8192]);
        let _ = file
            .pread_aligned(8192, buf.as_mut_slice())
            .expect("second aligned read");
        assert_eq!(buf.as_slice(), &expected[8192..16384]);

        let mut unaligned = vec![0u8; 4096];
        assert!(!file
            .pread_aligned(4097, &mut unaligned)
            .expect("unaligned fallback"));
        assert_eq!(&unaligned[..], &expected[4097..8193]);

        let mut eof = AlignedBuf::new_zeroed(4096);
        let err = file
            .pread_aligned(expected.len() as u64, eof.as_mut_slice())
            .expect_err("EOF read");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }
}
