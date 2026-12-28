//! File lock, `fsync` and atomic-write helpers for the NVMe SSD cache directory.
//!
//! The cache directory is shared by every engine process, so it needs one writer at a
//! time (an exclusive `flock` on `state.lock`) and every write has to become visible as
//! a whole: write `<name>.tmp`, `fsync` it, `rename` it over the target, then `fsync`
//! the directory so the rename itself is durable.

use std::error::Error;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

/// Name of the lock file inside the cache directory.
const LOCK_FILE_NAME: &str = "state.lock";
/// Suffix of the scratch file used by [`atomic_write_and_sync`].
const TEMP_SUFFIX: &str = ".tmp";

/// Errors produced by the helpers in this module.
#[derive(Debug)]
pub enum LockError {
    /// Another open file description already holds the exclusive lock.
    AlreadyLocked(PathBuf),
    /// A `std::io` failure.
    Io(std::io::Error),
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyLocked(path) => write!(f, "lock file {} is already held", path.display()),
            Self::Io(err) => write!(f, "{err}"),
        }
    }
}

impl Error for LockError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::AlreadyLocked(_) => None,
        }
    }
}

impl From<std::io::Error> for LockError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Exclusive `flock` on `<dir>/state.lock`, held for as long as the value lives.
#[derive(Debug)]
pub struct StoreLock {
    file: File,
    path: PathBuf,
}

impl StoreLock {
    /// Take the exclusive, non-blocking lock of `dir`, creating `dir` when missing.
    pub fn acquire_exclusive(dir: &Path) -> Result<Self, LockError> {
        fs::create_dir_all(dir).map_err(LockError::Io)?;
        let path = dir.join(LOCK_FILE_NAME);
        let mut opts = OpenOptions::new();
        opts.read(true)
            .write(true)
            .create(true)
            .truncate(false);
        #[cfg(unix)]
        opts.custom_flags(libc::O_CLOEXEC);
        let file = opts.open(&path).map_err(LockError::Io)?;
        let rc = raw_flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB);
        if rc == 0 {
            return Ok(Self { file, path });
        }
        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN => {
                Err(LockError::AlreadyLocked(path))
            }
            _ => Err(LockError::Io(err)),
        }
    }

    /// Path of the `state.lock` inode backing this lock.
    pub fn lock_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        let _ = raw_flock(self.file.as_raw_fd(), libc::LOCK_UN);
        // `state.lock` is deliberately *not* unlinked: keeping the inode stable means a
        // later `open()` in any process refers to the very same lock. The `File` drops
        // right after, which closes the descriptor and releases the lock as well.
    }
}

/// An open directory handle, so its metadata can be `fsync`ed after a rename.
#[derive(Debug)]
pub struct DirHandle {
    file: File,
}

impl DirHandle {
    /// Open `dir` read-only as a directory.
    pub fn open(dir: &Path) -> Result<Self, LockError> {
        #[cfg(unix)]
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(dir)
            .map_err(LockError::Io)?;
        #[cfg(not(unix))]
        let file = File::open(dir).map_err(LockError::Io)?;
        Ok(Self { file })
    }

    /// Flush the directory entry itself (names and inode numbers).
    pub fn fsync(&self) -> Result<(), LockError> {
        fsync_file(&self.file)
    }
}

/// `fsync` an already open file: data *and* metadata are on disk when this returns.
pub fn fsync_file(file: &File) -> Result<(), LockError> {
    file.sync_all().map_err(LockError::Io)
}

/// `fdatasync` an already open file: data is on disk, metadata may still be pending.
pub fn fdatasync_file(file: &File) -> Result<(), LockError> {
    file.sync_data().map_err(LockError::Io)
}

/// Write `bytes` to `path` atomically and durably via a sibling `<name>.tmp` file.
pub fn atomic_write_and_sync(
    dir: &DirHandle,
    path: &Path,
    bytes: &[u8],
) -> Result<(), LockError> {
    let tmp_path = temp_path_for(path)?;
    if let Err(err) = write_then_rename(&tmp_path, path, bytes) {
        // Best effort: the scratch file is never left behind next to the target.
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    dir.fsync()
}

/// Scratch name: the real file name plus `.tmp`, so `foo.bckpt` becomes `foo.bckpt.tmp`.
fn temp_path_for(path: &Path) -> Result<PathBuf, LockError> {
    let mut tmp_name = path
        .file_name()
        .ok_or_else(|| {
            LockError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "atomic write target has no file name",
            ))
        })?
        .to_os_string();
    tmp_name.push(TEMP_SUFFIX);
    Ok(match path.parent() {
        Some(parent) => parent.join(tmp_name),
        None => PathBuf::from(tmp_name),
    })
}

/// Steps 1..3 of [`atomic_write_and_sync`]; the scratch file is removed on any failure.
fn write_then_rename(tmp_path: &Path, path: &Path, bytes: &[u8]) -> Result<(), LockError> {
    let mut tmp = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(tmp_path)
        .map_err(LockError::Io)?;
    tmp.write_all(bytes).map_err(LockError::Io)?;
    tmp.flush().map_err(LockError::Io)?;
    fsync_file(&tmp)?;
    drop(tmp);
    fs::rename(tmp_path, path).map_err(LockError::Io)
}

/// One `flock` call, so every `unsafe` block sits next to its justification.
#[cfg(unix)]
fn raw_flock(fd: i32, op: i32) -> i32 {
    loop {
        // SAFETY: `fd` is a valid descriptor owned by the `File` that is alive for the whole
        // call, and `flock` takes two plain integers (no pointers to dereference).
        let rc = unsafe { libc::flock(fd, op) };
        if rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
            return rc;
        }
    }
}

#[cfg(not(unix))]
fn raw_flock(fd: i32, op: i32) -> i32 {
    let _ = (fd, op);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("bare_ssd_lock_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn exclusive_lock_is_held_then_released() {
        let dir = scratch_dir("exclusive");
        let lock_path = dir.join("state.lock");

        let first = StoreLock::acquire_exclusive(&dir).expect("first acquire");
        assert_eq!(first.lock_path(), lock_path.as_path());

        let second = StoreLock::acquire_exclusive(&dir);
        match second {
            Err(LockError::AlreadyLocked(path)) => assert_eq!(path, lock_path),
            other => panic!("expected AlreadyLocked, got {other:?}"),
        }

        drop(first);
        let again = StoreLock::acquire_exclusive(&dir).expect("re-acquire after drop");
        assert!(lock_path.exists(), "state.lock must exist while held");
        drop(again);
        assert!(lock_path.exists(), "state.lock must survive drop (stable inode)");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_handle_fsyncs_and_reports_missing_dirs() {
        let dir = scratch_dir("dirhandle");
        fs::create_dir_all(&dir).expect("create dir");

        let handle = DirHandle::open(&dir).expect("open dir");
        handle.fsync().expect("fsync dir");

        assert!(DirHandle::open(&dir.join("missing")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_creates_overwrites_and_leaves_no_tmp() {
        let dir = scratch_dir("atomic");
        fs::create_dir_all(&dir).expect("create dir");
        let handle = DirHandle::open(&dir).expect("open dir");

        let target = dir.join("foo.bckpt");
        let tmp = dir.join("foo.bckpt.tmp");

        atomic_write_and_sync(&handle, &target, b"first").expect("first write");
        assert_eq!(fs::read(&target).expect("read first"), b"first");
        assert!(!tmp.exists(), "no .tmp after create");

        atomic_write_and_sync(&handle, &target, b"second bytes").expect("second write");
        assert_eq!(fs::read(&target).expect("read second"), b"second bytes");
        assert!(!tmp.exists(), "no .tmp after overwrite");

        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("read dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(entries, vec![target.clone()], "only the target is left");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_rejects_path_without_file_name() {
        let dir = scratch_dir("no_name");
        fs::create_dir_all(&dir).expect("create dir");
        let handle = DirHandle::open(&dir).expect("open dir");
        assert!(atomic_write_and_sync(&handle, Path::new("/"), b"x").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fsync_and_fdatasync_succeed_on_a_temp_file() {
        let dir = scratch_dir("sync");
        fs::create_dir_all(&dir).expect("create dir");
        let path = dir.join("payload.bin");

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("open payload");
        file.write_all(b"payload").expect("write payload");
        fsync_file(&file).expect("fsync");
        fdatasync_file(&file).expect("fdatasync");
        drop(file);

        assert_eq!(fs::read(&path).expect("read payload"), b"payload");

        let _ = fs::remove_dir_all(&dir);
    }
}
