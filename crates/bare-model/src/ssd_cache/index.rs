//! Durable checkpoint ownership. All writers serialize through &mut PinIndex.
//! A read guard also holds the store lock so reopening cannot sweep its segment.
use std::{
    collections::{BTreeMap as Map, BTreeSet as Set},
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

use super::crc::crc32c;
use super::lock::{self, LockError, StoreLock};

fn lock_io(err: LockError) -> io::Error {
    match err {
        LockError::Io(e) => e,
        LockError::AlreadyLocked(p) => {
            io::Error::new(io::ErrorKind::WouldBlock, format!("lock held: {}", p.display()))
        }
    }
}

struct DirHandle(PathBuf, lock::DirHandle);
impl DirHandle {
    fn open(path: PathBuf) -> io::Result<Self> {
        fs::create_dir_all(&path)?;
        let handle = lock::DirHandle::open(&path).map_err(lock_io)?;
        Ok(Self(path, handle))
    }
    fn sync(&self) -> io::Result<()> {
        self.1.fsync().map_err(lock_io)
    }
    fn path(&self, name: impl AsRef<Path>) -> PathBuf {
        self.0.join(name)
    }
}
fn fsync_file(f: &File) -> io::Result<()> {
    lock::fsync_file(f).map_err(lock_io)
}
fn fdatasync_file(f: &File) -> io::Result<()> {
    lock::fdatasync_file(f).map_err(lock_io)
}

#[derive(Debug)]
pub enum IndexError {
    StoreLocked,
    NeedsRecovery,
    CommitOutcomeUnknown(String),
    CorruptLog(String),
    DurableManifestInvalid { ckpt_id: u64, reason: String },
    CheckpointNotFound,
    SegmentInUse(u128),
    InvalidTag(String),
    InvalidState(String),
    Io(io::Error),
}
impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use IndexError::*;
        match self {
            StoreLocked => write!(f, "store already locked"),
            NeedsRecovery => write!(f, "store needs recovery"),
            CommitOutcomeUnknown(s) => write!(f, "commit outcome unknown: {s}"),
            CorruptLog(s) => write!(f, "corrupt pins.log: {s}"),
            DurableManifestInvalid { ckpt_id, reason } => {
                write!(f, "invalid manifest {ckpt_id}: {reason}")
            }
            CheckpointNotFound => write!(f, "checkpoint not found"),
            SegmentInUse(id) => write!(f, "segment {id:032x} in use"),
            InvalidTag(s) => write!(f, "invalid tag {s:?}"),
            InvalidState(s) => write!(f, "invalid state: {s}"),
            Io(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for IndexError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Io(e) = self {
            Some(e)
        } else {
            None
        }
    }
}
impl From<io::Error> for IndexError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<LockError> for IndexError {
    fn from(e: LockError) -> Self {
        match e {
            LockError::AlreadyLocked(_) => Self::StoreLocked,
            LockError::Io(io) => Self::Io(io),
        }
    }
}
type Result<T> = std::result::Result<T, IndexError>;
fn bad(s: &str) -> IndexError {
    IndexError::CorruptLog(s.into())
}
fn invalid(s: &str) -> IndexError {
    IndexError::InvalidState(s.into())
}
fn next(n: u64) -> Result<u64> {
    n.checked_add(1).ok_or_else(|| invalid("counter exhausted"))
}
pub fn ckpt_filename(id: u64) -> String {
    format!("{id:016x}.bckpt")
}
pub fn seg_filename(uid: u128) -> String {
    format!("{uid:032x}.bseg")
}
fn validate_tag(s: &str) -> Result<()> {
    if !(1..=47).contains(&s.len()) || s.contains(['/', '\0']) || s.contains("..") || s.trim() != s
    {
        return Err(IndexError::InvalidTag(s.into()));
    }
    Ok(())
}

type Frame = [u8; 128];
fn seal(mut b: Frame) -> Frame {
    let crc = crc32c(&b[..124]);
    b[124..].copy_from_slice(&crc.to_le_bytes());
    b
}
fn number(b: &Frame, i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
fn put(b: &mut Frame, i: usize, n: u64) {
    b[i..i + 8].copy_from_slice(&n.to_le_bytes())
}
fn check(b: &Frame, magic: &[u8; 4]) -> Result<()> {
    if &b[..4] != magic || b[124..] != crc32c(&b[..124]).to_le_bytes() {
        return Err(bad("magic or CRC"));
    }
    Ok(())
}
fn zeros(bytes: &[u8]) -> Result<()> {
    if bytes.iter().any(|&v| v != 0) {
        return Err(bad("nonzero padding"));
    }
    Ok(())
}
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct Header {
    epoch: u64,
    high: u64,
    base: u64,
}
impl Header {
    const INITIAL: Self = Self {
        epoch: 1,
        high: 0,
        base: 0,
    };
    fn encode(self) -> Frame {
        let mut b = [0; 128];
        b[..4].copy_from_slice(b"BPLG");
        b[4] = 2;
        put(&mut b, 8, self.epoch);
        put(&mut b, 16, self.high);
        put(&mut b, 24, self.base);
        seal(b)
    }
    fn decode(b: &Frame) -> Result<Self> {
        check(b, b"BPLG")?;
        if b[4..8] != [2, 0, 0, 0] || number(b, 8) == 0 {
            return Err(bad("version, flags or epoch"));
        }
        zeros(&b[32..124])?;
        Ok(Self {
            epoch: number(b, 8),
            high: number(b, 16),
            base: number(b, 24),
        })
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub ckpt_id: u64,
    pub parent_ckpt_id: u64,
    pub manifest_sha256: [u8; 32],
    pub created_unix_ms: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum Record {
    Pin(Checkpoint, Option<String>),
    Bind(u64, String),
    Unbind(String),
    Unpin(u64),
    Deleting(u128),
    Deleted(u128),
}
fn write_tag(b: &mut Frame, i: usize, s: &str) {
    b[i] = s.len() as u8;
    b[i + 1..i + 1 + s.len()].copy_from_slice(s.as_bytes())
}
fn read_tag(b: &Frame, i: usize) -> Result<String> {
    let len = b[i] as usize;
    if len > 47 {
        return Err(bad("tag length"));
    }
    let end = i + 1 + len;
    zeros(&b[end..120])?;
    let s = std::str::from_utf8(&b[i + 1..end]).map_err(|_| bad("UTF-8"))?;
    validate_tag(s).map_err(|_| bad("tag"))?;
    Ok(s.into())
}
impl Record {
    fn encode(&self, seq: u64) -> Frame {
        let mut b = [0; 128];
        b[..4].copy_from_slice(b"BPRC");
        put(&mut b, 8, seq);
        b[4] = match self {
            Self::Pin(c, tag) => {
                put(&mut b, 16, c.ckpt_id);
                put(&mut b, 24, c.parent_ckpt_id);
                b[32..64].copy_from_slice(&c.manifest_sha256);
                put(&mut b, 64, c.created_unix_ms);
                if let Some(t) = tag {
                    write_tag(&mut b, 72, t)
                }
                1
            }
            Self::Bind(id, t) => {
                put(&mut b, 16, *id);
                write_tag(&mut b, 24, t);
                2
            }
            Self::Unbind(t) => {
                write_tag(&mut b, 16, t);
                3
            }
            Self::Unpin(id) => {
                put(&mut b, 16, *id);
                4
            }
            Self::Deleting(uid) | Self::Deleted(uid) => {
                b[16..32].copy_from_slice(&uid.to_le_bytes());
                if matches!(self, Self::Deleting(_)) {
                    5
                } else {
                    6
                }
            }
        };
        seal(b)
    }
    fn decode(b: &Frame, prev: u64) -> Result<Self> {
        check(b, b"BPRC")?;
        zeros(&b[5..8])?;
        zeros(&b[120..124])?;
        if Some(number(b, 8)) != prev.checked_add(1) {
            return Err(bad("sequence gap"));
        }
        let id = number(b, 16);
        Ok(match b[4] {
            1 if number(b, 24) < id => {
                let tag = if b[72] == 0 {
                    zeros(&b[73..120])?;
                    None
                } else {
                    Some(read_tag(b, 72)?)
                };
                Self::Pin(
                    Checkpoint {
                        ckpt_id: id,
                        parent_ckpt_id: number(b, 24),
                        manifest_sha256: b[32..64].try_into().unwrap(),
                        created_unix_ms: number(b, 64),
                    },
                    tag,
                )
            }
            2 if id != 0 => Self::Bind(id, read_tag(b, 24)?),
            3 => Self::Unbind(read_tag(b, 16)?),
            4 if id != 0 => {
                zeros(&b[24..120])?;
                Self::Unpin(id)
            }
            5 | 6 => {
                zeros(&b[32..120])?;
                let uid = u128::from_le_bytes(b[16..32].try_into().unwrap());
                if uid == 0 {
                    return Err(bad("zero uid"));
                }
                if b[4] == 5 {
                    Self::Deleting(uid)
                } else {
                    Self::Deleted(uid)
                }
            }
            _ => return Err(bad("record type or checkpoint id")),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SegmentLifecycle {
    Live,
    Deleting,
    Deleted,
}
use SegmentLifecycle::*;
#[derive(Debug)]
pub struct SegmentRecord {
    pub seg_uid: u128,
    pub state: SegmentLifecycle,
    pub pinned_ckpt_refs: u32,
    pub active_read_pins: u32,
}
#[derive(Default)]
struct Segment {
    refs: u32,
    readers: Arc<AtomicU32>,
}
pub struct ReadPinGuard {
    readers: Arc<AtomicU32>,
    _lock: Arc<StoreLock>,
}
impl Drop for ReadPinGuard {
    fn drop(&mut self) {
        self.readers.fetch_sub(1, Ordering::Release);
    }
}
pub trait ManifestValidator:
    Fn(u64, &Path, &[u8; 32]) -> std::result::Result<Vec<u128>, String>
{
}
impl<F: Fn(u64, &Path, &[u8; 32]) -> std::result::Result<Vec<u128>, String>> ManifestValidator
    for F
{
}

#[derive(Default)]
struct State {
    high: u64,
    seq: u64,
    epoch: u64,
    live: Map<u64, Checkpoint>,
    tags: Map<String, u64>,
    links: Map<u64, Set<u128>>,
    segments: Map<u128, Segment>,
    deleting: Set<u128>,
    deleted: Set<u128>,
}
impl State {
    fn fold(&mut self, r: Record) -> Result<()> {
        match r {
            Record::Pin(c, tag) => {
                let id = c.ckpt_id;
                if self.live.insert(id, c).is_some() {
                    return Err(bad("duplicate checkpoint"));
                }
                self.high = self.high.max(id);
                if let Some(t) = tag {
                    self.tags.insert(t, id);
                }
            }
            Record::Bind(id, t) => {
                if !self.live.contains_key(&id) {
                    return Err(bad("binding missing checkpoint"));
                }
                self.tags.insert(t, id);
            }
            Record::Unbind(t) => {
                self.tags.remove(&t);
            }
            Record::Unpin(id) => {
                if self.live.remove(&id).is_none() {
                    return Err(bad("unpin missing checkpoint"));
                }
                self.tags.retain(|_, v| *v != id);
                if let Some(links) = self.links.remove(&id) {
                    for uid in links {
                        self.segments.get_mut(&uid).unwrap().refs -= 1;
                    }
                }
            }
            Record::Deleting(uid) => {
                if self.deleted.contains(&uid) || !self.deleting.insert(uid) {
                    return Err(bad("invalid deletion"));
                }
                self.segments.remove(&uid);
            }
            Record::Deleted(uid) => {
                if !self.deleting.remove(&uid) {
                    return Err(bad("missing deletion intent"));
                }
                self.deleted.insert(uid);
            }
        }
        Ok(())
    }
    fn attach(&mut self, id: u64, links: Set<u128>) {
        for &uid in &links {
            self.segments.entry(uid).or_default().refs += 1;
        }
        self.links.insert(id, links);
    }
    fn replay(mut log: &File) -> Result<Self> {
        let len = log.metadata()?.len();
        if len < 128 {
            return Err(bad("short header"));
        }
        let mut frame = [0; 128];
        log.read_exact(&mut frame)?;
        let h = Header::decode(&frame)?;
        let mut state = Self {
            seq: h.base,
            epoch: h.epoch,
            high: h.high,
            ..Self::default()
        };
        let mut pos = 128;
        while len - pos >= 128 {
            log.read_exact(&mut frame)?;
            match Record::decode(&frame, state.seq) {
                Ok(r) => state.fold(r)?,
                Err(_) if len - pos == 128 => break,
                Err(e) => return Err(e),
            }
            state.seq += 1;
            pos += 128;
        }
        if pos < len {
            log.set_len(pos)?;
        }
        // Also flush a complete record left behind by a failed fdatasync before
        // using it to authorize destructive recovery.
        fdatasync_file(log)?;
        Ok(state)
    }
}
const LOG: &str = "pins.log";
const COMPACT: &str = "pins.log.compact.tmp";
const INIT: &str = "pins.log.init.tmp";
const LIMIT: u64 = 16 * 1024 * 1024;

fn unlink(path: &Path) -> io::Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}
fn sweep(dir: &DirHandle, extension: &str, keep: Set<String>) -> io::Result<()> {
    let mut changed = false;
    for entry in fs::read_dir(&dir.0)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.ends_with(".tmp") || (s.ends_with(extension) && !keep.contains(s.as_ref())) {
            changed |= unlink(&entry.path())?;
        }
    }
    if changed {
        dir.sync()?
    }
    Ok(())
}
fn open_log(root: &DirHandle) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .append(true)
        .open(root.path(LOG))
}
fn initialize(root: &DirHandle, ckpt: &DirHandle) -> Result<File> {
    unlink(&root.path(COMPACT))?;
    unlink(&root.path(INIT))?;
    let fresh = match fs::metadata(root.path(LOG)) {
        Ok(meta) if meta.len() == 0 => {
            for entry in fs::read_dir(&ckpt.0)? {
                if entry?.file_name().to_string_lossy().ends_with(".bckpt") {
                    return Err(bad("empty log with manifests"));
                }
            }
            true
        }
        Ok(_) => false,
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Err(e) => return Err(e.into()),
    };
    if fresh {
        let mut f = File::create_new(root.path(INIT))?;
        f.write_all(&Header::INITIAL.encode())?;
        fsync_file(&f)?;
        fs::rename(root.path(INIT), root.path(LOG))?;
    }
    // Persist the selected log, even after a previous rename with uncertain sync.
    root.sync()?;
    Ok(open_log(root)?)
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FailPoint {
    BeforeSegRename,
    AfterSegRename,
    BeforeCkptRename,
    AfterCkptRename,
    DuringLogWritePartial(usize),
    OnLogFdatasyncAfterFullWrite,
    OnLogFdatasyncAfterPartialWrite(usize),
    AfterSegDeletingBeforeUnlink,
    AfterSegUnlinkBeforeDeletedLog,
    DuringCompactBeforeRename,
    AfterCompactRename,
}
#[cfg(test)]
thread_local! {static FAULT:std::cell::Cell<Option<FailPoint>>=const{std::cell::Cell::new(None)};}
macro_rules! crash {
    ($point:ident) => {{
        #[cfg(test)]
        if FAULT.get() == Some(FailPoint::$point) {
            FAULT.set(None);
            panic!(stringify!($point))
        }
    }};
}
fn append_sync(mut log: &File, b: &Frame) -> io::Result<()> {
    #[cfg(test)]
    let bytes = match FAULT.get() {
        Some(FailPoint::DuringLogWritePartial(n)) => {
            FAULT.set(None);
            log.write_all(&b[..n])?;
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }
        Some(FailPoint::OnLogFdatasyncAfterPartialWrite(n)) => &b[..n],
        _ => &b[..],
    };
    #[cfg(not(test))]
    let bytes = b;
    log.write_all(bytes)?;
    #[cfg(test)]
    if matches!(
        FAULT.get(),
        Some(
            FailPoint::OnLogFdatasyncAfterFullWrite | FailPoint::OnLogFdatasyncAfterPartialWrite(_)
        )
    ) {
        FAULT.set(None);
        return Err(io::Error::from_raw_os_error(libc::EIO));
    }
    fdatasync_file(log)
}

pub struct PinIndex {
    root: DirHandle,
    seg: DirHandle,
    ckpt: DirHandle,
    log: File,
    state: State,
    allocated: u64,
    needs_recovery: bool,
    lock: Arc<StoreLock>,
}
impl PinIndex {
    pub fn open_and_recover(
        store_dir: impl AsRef<Path>,
        validate_manifest: impl ManifestValidator,
    ) -> Result<Self> {
        fs::create_dir_all(store_dir.as_ref())?;
        let root = DirHandle::open(store_dir.as_ref().canonicalize()?)?;
        let lock = Arc::new(StoreLock::acquire_exclusive(&root.0)?);
        let seg = DirHandle::open(root.path("seg"))?;
        let ckpt = DirHandle::open(root.path("ckpt"))?;
        let log = initialize(&root, &ckpt)?;
        let mut index = Self {
            root,
            seg,
            ckpt,
            lock,
            log,
            state: State::default(),
            allocated: 0,
            needs_recovery: true,
        };
        index.rebuild(validate_manifest)?;
        Ok(index)
    }
    pub fn recover_in_place(&mut self, validate_manifest: impl ManifestValidator) -> Result<()> {
        self.needs_recovery = true;
        self.log = initialize(&self.root, &self.ckpt)?;
        self.rebuild(validate_manifest)
    }
    fn rebuild(&mut self, validate: impl ManifestValidator) -> Result<()> {
        let mut state = State::replay(&self.log)?;
        for (&uid, old) in &self.state.segments {
            if old.readers.load(Ordering::Acquire) > 0 {
                if state.deleting.contains(&uid) || state.deleted.contains(&uid) {
                    return Err(IndexError::SegmentInUse(uid));
                }
                state.segments.insert(
                    uid,
                    Segment {
                        refs: 0,
                        readers: old.readers.clone(),
                    },
                );
            }
        }
        for c in state.live.values().cloned().collect::<Vec<_>>() {
            let id = c.ckpt_id;
            let fail = |reason| IndexError::DurableManifestInvalid {
                ckpt_id: id,
                reason,
            };
            let path = self.ckpt.path(ckpt_filename(id));
            if !path.is_file() {
                return Err(fail("missing manifest".into()));
            }
            let links: Set<_> = validate(id, &path, &c.manifest_sha256)
                .map_err(fail)?
                .into_iter()
                .collect();
            for &uid in &links {
                if uid == 0
                    || state.deleting.contains(&uid)
                    || state.deleted.contains(&uid)
                    || !self.seg.path(seg_filename(uid)).is_file()
                    || state.segments.get(&uid).is_some_and(|s| s.refs == u32::MAX)
                {
                    return Err(fail(format!("invalid segment {uid:032x}")));
                }
            }
            state.attach(id, links);
        }
        self.allocated = self.allocated.max(state.high);
        self.state = state;
        for uid in self.state.deleting.clone() {
            self.finish_delete(uid)?;
        }
        sweep(
            &self.ckpt,
            ".bckpt",
            self.state.live.keys().copied().map(ckpt_filename).collect(),
        )?;
        sweep(
            &self.seg,
            ".bseg",
            self.state
                .segments
                .keys()
                .copied()
                .map(seg_filename)
                .collect(),
        )?;
        if self.log.metadata()?.len() > LIMIT {
            // A minimal snapshot may itself exceed LIMIT. Never rewrite it on every open.
            let minimal = 128 * (1 + self.state.live.len() + self.state.tags.len()) as u64;
            if self.log.metadata()?.len() > minimal {
                self.compact()?;
            }
        }
        self.needs_recovery = false;
        Ok(())
    }
    fn ready(&self) -> Result<()> {
        if self.needs_recovery {
            Err(IndexError::NeedsRecovery)
        } else {
            Ok(())
        }
    }
    fn unknown(&mut self, e: io::Error) -> IndexError {
        self.needs_recovery = true;
        IndexError::CommitOutcomeUnknown(e.to_string())
    }
    fn append(&mut self, r: Record) -> Result<()> {
        let seq = next(self.state.seq)?;
        let frame = r.encode(seq);
        append_sync(&self.log, &frame).map_err(|e| self.unknown(e))?;
        self.state.seq = seq;
        self.state
            .fold(r)
            .inspect_err(|_| self.needs_recovery = true)
    }
    pub fn allocate_ckpt_id(&mut self) -> Result<u64> {
        self.ready()?;
        self.allocated = next(self.allocated)?;
        Ok(self.allocated)
    }
    pub fn list_checkpoints(&self) -> Vec<Checkpoint> {
        self.state.live.values().cloned().collect()
    }
    pub fn resolve_tag(&self, tag: &str) -> Option<u64> {
        self.state.tags.get(tag).copied()
    }
    pub fn segment(&self, uid: u128) -> Option<SegmentRecord> {
        let (state, pinned_ckpt_refs, active_read_pins) =
            if let Some(s) = self.state.segments.get(&uid) {
                (Live, s.refs, s.readers.load(Ordering::Acquire))
            } else if self.state.deleting.contains(&uid) {
                (Deleting, 0, 0)
            } else if self.state.deleted.contains(&uid) {
                (Deleted, 0, 0)
            } else {
                return None;
            };
        Some(SegmentRecord {
            seg_uid: uid,
            state,
            pinned_ckpt_refs,
            active_read_pins,
        })
    }
    pub fn is_protected_from_lru(&self, uid: u128) -> bool {
        self.segment(uid).is_some_and(|s| {
            s.state != Deleted
                && (s.pinned_ckpt_refs > 0 || s.active_read_pins > 0 || s.state == Deleting)
        })
    }
    pub fn acquire_read_pin(&self, uid: u128) -> Result<ReadPinGuard> {
        self.ready()?;
        let s = self
            .state
            .segments
            .get(&uid)
            .ok_or_else(|| invalid("segment not live"))?;
        s.readers
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
            .map_err(|_| invalid("read count exhausted"))?;
        Ok(ReadPinGuard {
            readers: s.readers.clone(),
            _lock: self.lock.clone(),
        })
    }

    /// links is the complete manifest reference list. Supply bytes only for new UIDs.
    /// IDs must be allocated here and published in ascending order.
    pub fn publish_pinned_checkpoint(
        &mut self,
        c: Checkpoint,
        tag: Option<&str>,
        manifest: &[u8],
        links: &[u128],
        new_segments: &[(u128, &[u8])],
    ) -> Result<()> {
        self.publish_pin(c, tag, manifest, links, new_segments)
    }
    pub fn publish_pin(
        &mut self,
        c: Checkpoint,
        tag: Option<&str>,
        manifest: &[u8],
        links: &[u128],
        new_segments: &[(u128, &[u8])],
    ) -> Result<()> {
        self.ready()?;
        let id = c.ckpt_id;
        if id <= self.state.high || id > self.allocated || c.parent_ckpt_id >= id {
            return Err(invalid("checkpoint id or parent"));
        }
        if let Some(t) = tag {
            validate_tag(t)?
        }
        let links: Set<_> = links.iter().copied().collect();
        let mut fresh = Set::new();
        for &(uid, _) in new_segments {
            if !links.contains(&uid) || !fresh.insert(uid) || self.segment(uid).is_some() {
                return Err(invalid("unexpected new segment"));
            }
        }
        for &uid in &links {
            if uid == 0
                || (!fresh.contains(&uid)
                    && !self
                        .state
                        .segments
                        .get(&uid)
                        .is_some_and(|s| s.refs < u32::MAX))
            {
                return Err(invalid("invalid segment reference"));
            }
        }
        let seq = next(self.state.seq)?;
        let record = Record::Pin(c, tag.map(str::to_owned));
        let frame = record.encode(seq);
        let mut stage = Stage::Prepared(Vec::new());
        let prepared = (|| -> io::Result<()> {
            for &(uid, bytes) in new_segments {
                stage.install(&self.seg, seg_filename(uid), bytes, true)?;
            }
            if !fresh.is_empty() {
                self.seg.sync()?
            }
            stage.install(&self.ckpt, ckpt_filename(id), manifest, false)?;
            self.ckpt.sync()
        })();
        if let Err(e) = prepared {
            if let Stage::Prepared(paths) = stage {
                let mut failed = false;
                for p in paths.into_iter().rev() {
                    failed |= unlink(&p).is_err();
                }
                failed |= self.ckpt.sync().is_err();
                failed |= self.seg.sync().is_err();
                self.needs_recovery = failed;
            }
            return Err(e.into());
        }
        // Publishing begins immediately before the first possible log write.
        stage = Stage::Publishing;
        stage
            .publish(&self.log, &frame)
            .map_err(|e| self.unknown(e))?;
        self.state.seq = seq;
        self.state.fold(record)?;
        self.state.attach(id, links);
        Ok(())
    }
    pub fn bind_tag(&mut self, id: u64, tag: &str) -> Result<()> {
        self.ready()?;
        validate_tag(tag)?;
        if !self.state.live.contains_key(&id) {
            return Err(IndexError::CheckpointNotFound);
        }
        self.append(Record::Bind(id, tag.into()))
    }
    pub fn unbind_tag(&mut self, tag: &str) -> Result<()> {
        self.ready()?;
        validate_tag(tag)?;
        if !self.state.tags.contains_key(tag) {
            return Err(IndexError::CheckpointNotFound);
        }
        self.append(Record::Unbind(tag.into()))
    }
    pub fn unpin_checkpoint(&mut self, id: u64) -> Result<()> {
        self.ready()?;
        if !self.state.live.contains_key(&id) {
            return Err(IndexError::CheckpointNotFound);
        }
        self.append(Record::Unpin(id))?;
        let _ = unlink(&self.ckpt.path(ckpt_filename(id)));
        let _ = self.ckpt.sync();
        Ok(())
    }
    fn finish_delete(&mut self, uid: u128) -> Result<(u64, u64)> {
        let path = self.seg.path(seg_filename(uid));
        let size = match path.metadata() {
            Ok(m) => m.len(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
            Err(e) => return Err(e.into()),
        };
        let removed = unlink(&path)?;
        self.seg.sync()?;
        crash!(AfterSegUnlinkBeforeDeletedLog);
        self.append(Record::Deleted(uid))?;
        Ok(if removed { (1, size) } else { (0, 0) })
    }
    pub fn gc_unreachable_segments(&mut self) -> Result<(u64, u64)> {
        self.ready()?;
        let mut candidates = self.state.deleting.clone();
        candidates.extend(
            self.state
                .segments
                .keys()
                .copied()
                .filter(|&uid| !self.is_protected_from_lru(uid)),
        );
        let mut totals = (0, 0);
        for uid in candidates {
            if !self.state.deleting.contains(&uid) {
                self.append(Record::Deleting(uid))?;
                crash!(AfterSegDeletingBeforeUnlink);
            }
            let (n, bytes) = self.finish_delete(uid)?;
            totals.0 += n;
            totals.1 += bytes;
        }
        Ok(totals)
    }
    pub fn compact_log(&mut self) -> Result<()> {
        self.ready()?;
        self.compact()
    }
    fn compact(&mut self) -> Result<()> {
        let state = &self.state;
        let header = Header {
            epoch: next(state.epoch)?,
            high: state.high,
            base: state.seq,
        };
        let tmp = self.root.path(COMPACT);
        unlink(&tmp)?;
        let mut file = File::create_new(&tmp)?;
        file.write_all(&header.encode())?;
        let mut seq = header.base;
        let records = state
            .live
            .values()
            .cloned()
            .map(|c| Record::Pin(c, None))
            .chain(
                state
                    .tags
                    .iter()
                    .map(|(t, &id)| Record::Bind(id, t.clone())),
            )
            .chain(state.deleting.iter().copied().map(Record::Deleting));
        for record in records {
            seq = next(seq)?;
            file.write_all(&record.encode(seq))?;
        }
        fsync_file(&file)?;
        crash!(DuringCompactBeforeRename);
        fs::rename(tmp, self.root.path(LOG))?;
        crash!(AfterCompactRename);
        self.log = self
            .root
            .sync()
            .and_then(|_| open_log(&self.root))
            .map_err(|e| self.unknown(e))?;
        self.state.seq = seq;
        self.state.epoch = header.epoch;
        self.state.deleted.clear();
        Ok(())
    }
}

enum Stage {
    Prepared(Vec<PathBuf>),
    Publishing,
}
impl Stage {
    fn install(
        &mut self,
        dir: &DirHandle,
        name: String,
        bytes: &[u8],
        segment: bool,
    ) -> io::Result<()> {
        let Self::Prepared(paths) = self else {
            unreachable!()
        };
        let tmp = dir.path(format!("{name}.tmp"));
        let dst = dir.path(name);
        if dst.try_exists()? {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        let mut file = File::create_new(&tmp)?;
        paths.push(tmp.clone());
        file.write_all(bytes)?;
        fsync_file(&file)?;
        if segment {
            crash!(BeforeSegRename)
        } else {
            crash!(BeforeCkptRename)
        }
        fs::rename(tmp, &dst)?;
        *paths.last_mut().unwrap() = dst;
        if segment {
            crash!(AfterSegRename)
        } else {
            crash!(AfterCkptRename)
        }
        Ok(())
    }
    fn publish(self, log: &File, frame: &Frame) -> io::Result<()> {
        assert!(matches!(self, Self::Publishing));
        append_sync(log, frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        os::unix::fs::MetadataExt,
        panic::{catch_unwind, AssertUnwindSafe},
    };
    use FailPoint::*;
    use IndexError::*;
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            static COUNT: AtomicU32 = AtomicU32::new(0);
            let p = std::env::temp_dir().join(format!(
                "bssd-index-{}-{}",
                std::process::id(),
                COUNT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn open(&self) -> PinIndex {
            PinIndex::open_and_recover(&self.0, validate).unwrap()
        }
        fn log(&self) -> PathBuf {
            self.0.join(LOG)
        }
        fn manifest(&self, id: u64) -> PathBuf {
            self.0.join("ckpt").join(ckpt_filename(id))
        }
        fn segment(&self) -> PathBuf {
            self.0.join("seg").join(seg_filename(9))
        }
        fn snapshot(&self) -> Map<PathBuf, (u64, i64, i64, Vec<u8>)> {
            let mut files = Map::new();
            let mut pending = vec![self.0.clone()];
            while let Some(p) = pending.pop() {
                let m = p.metadata().unwrap();
                let bytes = if m.is_dir() {
                    pending.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
                    vec![]
                } else {
                    fs::read(&p).unwrap()
                };
                files.insert(p, (m.ino(), m.ctime(), m.ctime_nsec(), bytes));
            }
            files
        }
        fn twice(&self, ids: &[u64]) {
            let mut before = None;
            for _ in 0..2 {
                let i = self.open();
                assert_eq!(
                    i.list_checkpoints()
                        .iter()
                        .map(|c| c.ckpt_id)
                        .collect::<Vec<_>>(),
                    ids
                );
                let mut expected = vec![
                    self.0.clone(),
                    self.log(),
                    self.0.join("state.lock"),
                    self.0.join("seg"),
                    self.0.join("ckpt"),
                ];
                if !ids.is_empty() {
                    expected.push(self.segment());
                }
                expected.extend(ids.iter().map(|&id| self.manifest(id)));
                let now = self.snapshot();
                assert_eq!(
                    now.keys().cloned().collect::<Set<_>>(),
                    expected.into_iter().collect()
                );
                if let Some(old) = before {
                    assert_eq!(now, old)
                }
                before = Some(now);
            }
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap()
        }
    }
    fn validate(id: u64, path: &Path, hash: &[u8; 32]) -> std::result::Result<Vec<u128>, String> {
        if fs::read(path).map_err(|e| e.to_string())? != id.to_le_bytes() || hash != &[42; 32] {
            return Err("bad manifest".into());
        }
        Ok(vec![9])
    }
    fn checkpoint(id: u64) -> Checkpoint {
        Checkpoint {
            ckpt_id: id,
            parent_ckpt_id: id - 1,
            manifest_sha256: [42; 32],
            created_unix_ms: 12345,
        }
    }
    fn pin(i: &mut PinIndex) -> Result<()> {
        let id = i.allocate_ckpt_id()?;
        let fresh = [(9, &b"segment"[..])];
        i.publish_pinned_checkpoint(
            checkpoint(id),
            Some(&format!("t{id}")),
            &id.to_le_bytes(),
            &[9],
            if i.segment(9).is_none() { &fresh } else { &[] },
        )
    }
    fn records() -> [Record; 6] {
        [
            Record::Pin(checkpoint(2), Some("abc".into())),
            Record::Bind(2, "abc".into()),
            Record::Unbind("abc".into()),
            Record::Unpin(2),
            Record::Deleting(u128::MAX - 1),
            Record::Deleted(u128::MAX - 1),
        ]
    }
    #[test]
    fn golden_frames() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(ckpt_filename(10), "000000000000000a.bckpt");
        assert_eq!(seg_filename(15), "0000000000000000000000000000000f.bseg");
        let h = Header {
            epoch: 3,
            high: 4,
            base: 5,
        };
        let mut golden = [0; 128];
        golden[..8].copy_from_slice(b"BPLG\x02\0\0\0");
        golden[8] = 3;
        golden[16] = 4;
        golden[24] = 5;
        assert_eq!(h.encode(), seal(golden));
        assert_eq!(Header::decode(&h.encode()).unwrap(), h);
        for (n, r) in records().into_iter().enumerate() {
            let mut g = [0; 128];
            g[..4].copy_from_slice(b"BPRC");
            g[4] = n as u8 + 1;
            g[8] = 6;
            match n {
                0 => {
                    g[16] = 2;
                    g[24] = 1;
                    g[32..64].fill(42);
                    g[64..66].copy_from_slice(&[57, 48]);
                    g[72..76].copy_from_slice(b"\x03abc")
                }
                1 => {
                    g[16] = 2;
                    g[24..28].copy_from_slice(b"\x03abc")
                }
                2 => g[16..20].copy_from_slice(b"\x03abc"),
                3 => g[16] = 2,
                _ => {
                    g[16..32].fill(255);
                    g[16] = 254
                }
            }
            let b = r.encode(6);
            assert_eq!(b.len(), 128);
            assert_eq!(b, seal(g));
            assert_eq!(Record::decode(&b, 5).unwrap(), r);
        }
    }
    #[test]
    fn reserved_and_tags() {
        for j in (6..8).chain(32..124) {
            let mut b = Header::INITIAL.encode();
            b[j] = 1;
            assert!(Header::decode(&seal(b)).is_err());
        }
        for (r, start) in records().into_iter().zip([76, 28, 20, 24, 32, 32]) {
            for j in (5..8).chain(start..124) {
                let mut b = r.encode(1);
                b[j] = 1;
                assert!(Record::decode(&seal(b), 0).is_err());
            }
        }
        for t in [
            "",
            "a/b",
            "..",
            "a..b",
            "a\0b",
            " a",
            "a\n",
            &"é".repeat(24),
        ] {
            assert!(matches!(validate_tag(t), Err(InvalidTag(_))))
        }
        validate_tag(&format!("{}a", "é".repeat(23))).unwrap();
        let mut b = records()[1].encode(1);
        b[25] = 255;
        assert!(Record::decode(&seal(b), 0).is_err());
    }
    #[test]
    fn torn_vs_interior() {
        let d = Temp::new();
        pin(&mut d.open()).unwrap();
        let good = fs::read(d.log()).unwrap();
        let frame = Record::Bind(1, "other".into()).encode(2);
        for n in 1..=127 {
            OpenOptions::new()
                .append(true)
                .open(d.log())
                .unwrap()
                .write_all(&frame[..n])
                .unwrap();
            drop(d.open());
            assert_eq!(fs::read(d.log()).unwrap(), good);
        }
        for j in [0, 5, 8, 90, 127] {
            let mut b = frame;
            b[j] ^= 1;
            if j != 127 {
                b = seal(b)
            }
            fs::write(d.log(), [good.as_slice(), &b].concat()).unwrap();
            drop(d.open());
            assert_eq!(fs::read(d.log()).unwrap(), good);
            for n in [1, 128] {
                let bytes = [good.as_slice(), &b, &frame[..n]].concat();
                fs::write(d.log(), &bytes).unwrap();
                assert!(matches!(
                    PinIndex::open_and_recover(&d.0, validate),
                    Err(CorruptLog(_))
                ));
                assert_eq!(fs::read(d.log()).unwrap(), bytes);
            }
        }
        for n in [0, 1, 127] {
            fs::write(d.log(), &good[..n]).unwrap();
            assert!(matches!(
                PinIndex::open_and_recover(&d.0, validate),
                Err(CorruptLog(_))
            ))
        }
        assert!(d.manifest(1).exists());
    }
    fn crash_at(point: FailPoint, action: impl FnOnce()) {
        FAULT.set(Some(point));
        assert!(catch_unwind(AssertUnwindSafe(action)).is_err());
        assert_eq!(FAULT.get(), None);
    }
    #[test]
    fn crash_matrix() {
        for point in [
            BeforeSegRename,
            AfterSegRename,
            BeforeCkptRename,
            AfterCkptRename,
            DuringLogWritePartial(71),
            OnLogFdatasyncAfterFullWrite,
            OnLogFdatasyncAfterPartialWrite(27),
            AfterSegDeletingBeforeUnlink,
            AfterSegUnlinkBeforeDeletedLog,
            DuringCompactBeforeRename,
            AfterCompactRename,
        ] {
            let d = Temp::new();
            let mut i = d.open();
            let mut ids: &[u64] = &[];
            match point {
                DuringLogWritePartial(_)
                | OnLogFdatasyncAfterFullWrite
                | OnLogFdatasyncAfterPartialWrite(_) => {
                    FAULT.set(Some(point));
                    assert!(matches!(pin(&mut i), Err(CommitOutcomeUnknown(_))));
                    if point == OnLogFdatasyncAfterFullWrite {
                        ids = &[1]
                    }
                }
                AfterSegDeletingBeforeUnlink | AfterSegUnlinkBeforeDeletedLog => {
                    pin(&mut i).unwrap();
                    i.unpin_checkpoint(1).unwrap();
                    crash_at(point, || {
                        i.gc_unreachable_segments().unwrap();
                    });
                    assert!(i.is_protected_from_lru(9));
                    assert!(i.acquire_read_pin(9).is_err());
                }
                DuringCompactBeforeRename | AfterCompactRename => {
                    pin(&mut i).unwrap();
                    ids = &[1];
                    crash_at(point, || i.compact_log().unwrap());
                }
                _ => crash_at(point, || pin(&mut i).unwrap()),
            }
            drop(i);
            d.twice(ids);
        }
    }
    #[test]
    fn uncertain_commit_recovers_in_place() {
        for point in [
            OnLogFdatasyncAfterFullWrite,
            OnLogFdatasyncAfterPartialWrite(100),
        ] {
            let d = Temp::new();
            let mut i = d.open();
            FAULT.set(Some(point));
            assert!(matches!(pin(&mut i), Err(CommitOutcomeUnknown(_))));
            assert!(d.manifest(1).exists() && d.segment().exists());
            assert!(matches!(i.allocate_ckpt_id(), Err(NeedsRecovery)));
            assert!(matches!(i.bind_tag(1, "a"), Err(NeedsRecovery)));
            assert!(matches!(i.unbind_tag("a"), Err(NeedsRecovery)));
            assert!(matches!(i.unpin_checkpoint(1), Err(NeedsRecovery)));
            assert!(matches!(i.compact_log(), Err(NeedsRecovery)));
            assert!(matches!(i.gc_unreachable_segments(), Err(NeedsRecovery)));
            assert!(matches!(
                i.publish_pin(checkpoint(1), None, &[], &[], &[]),
                Err(NeedsRecovery)
            ));
            i.recover_in_place(validate).unwrap();
            let full = point == OnLogFdatasyncAfterFullWrite;
            assert_eq!(i.resolve_tag("t1"), full.then_some(1));
            assert_eq!(d.manifest(1).exists(), full);
            assert_eq!(d.segment().exists(), full);
            pin(&mut i).unwrap();
            assert_eq!(i.resolve_tag("t2"), Some(2));
        }
    }

    #[test]
    fn high_water_and_multiple_tags() {
        for fault in [
            None,
            Some(DuringCompactBeforeRename),
            Some(AfterCompactRename),
        ] {
            let d = Temp::new();
            let mut i = d.open();
            for _ in 0..3 {
                pin(&mut i).unwrap();
            }
            i.bind_tag(1, "a").unwrap();
            i.bind_tag(2, "b").unwrap();
            i.unpin_checkpoint(3).unwrap();
            if let Some(point) = fault {
                crash_at(point, || i.compact_log().unwrap())
            } else {
                i.compact_log().unwrap()
            }
            drop(i);
            d.twice(&[1, 2]);
            let mut i = d.open();
            for (tag, id) in [("t1", 1), ("a", 1), ("t2", 2), ("b", 2)] {
                assert_eq!(i.resolve_tag(tag), Some(id))
            }
            assert_eq!(i.resolve_tag("t3"), None);
            assert_eq!(i.allocate_ckpt_id().unwrap(), 4);
            if fault != Some(DuringCompactBeforeRename) {
                let bytes = fs::read(d.log()).unwrap();
                assert_eq!(bytes.len(), 7 * 128);
                assert_eq!(
                    Header::decode(bytes[..128].try_into().unwrap()).unwrap(),
                    Header {
                        epoch: 2,
                        high: 3,
                        base: 6
                    }
                );
                assert_eq!(bytes[128 + 72], 0);
                assert_eq!(bytes[256 + 72], 0);
            }
            i.unbind_tag("a").unwrap();
            drop(i);
            assert_eq!(d.open().resolve_tag("a"), None);
        }
    }
    #[test]
    fn shared_segment_guard() {
        let d = Temp::new();
        let mut i = d.open();
        pin(&mut i).unwrap();
        pin(&mut i).unwrap();
        assert_eq!(i.segment(9).unwrap().pinned_ckpt_refs, 2);
        i.unpin_checkpoint(1).unwrap();
        assert_eq!(i.gc_unreachable_segments().unwrap(), (0, 0));
        let guard = i.acquire_read_pin(9).unwrap();
        i.unpin_checkpoint(2).unwrap();
        i.recover_in_place(validate).unwrap();
        assert!(i.is_protected_from_lru(9));
        assert_eq!(i.gc_unreachable_segments().unwrap(), (0, 0));
        assert!(d.segment().exists());
        drop(guard);
        assert!(!i.is_protected_from_lru(9));
        assert_eq!(i.gc_unreachable_segments().unwrap(), (1, 7));
        assert!(!d.segment().exists());
        assert!(i.acquire_read_pin(9).is_err());
        drop(i);
        d.twice(&[]);
    }
    #[test]
    fn legacy_untouched() {
        let d = Temp::new();
        let legacy = d.0.join("legacy.bssd");
        fs::write(&legacy, b"legacy").unwrap();
        let old = d.snapshot();
        let mut i = d.open();
        pin(&mut i).unwrap();
        i.unpin_checkpoint(1).unwrap();
        i.gc_unreachable_segments().unwrap();
        assert_eq!(d.snapshot()[&legacy], old[&legacy]);
    }
    #[test]
    fn exclusive_lock() {
        let d = Temp::new();
        let i = d.open();
        fs::write(d.0.join(COMPACT), b"busy").unwrap();
        let old = d.snapshot();
        assert!(matches!(
            PinIndex::open_and_recover(&d.0, validate),
            Err(StoreLocked)
        ));
        assert_eq!(old, d.snapshot());
        drop(i);
        d.twice(&[]);
    }
    #[test]
    fn prepared_cleanup_preserves_existing_files() {
        let d = Temp::new();
        let mut i = d.open();
        fs::write(d.manifest(1), b"existing").unwrap();
        assert!(matches!(pin(&mut i), Err(Io(_))));
        assert!(!d.segment().exists());
        assert_eq!(fs::read(d.manifest(1)).unwrap(), b"existing");
        assert_eq!(i.allocate_ckpt_id().unwrap(), 2);
    }
    #[test]
    fn invalid_manifest_prevents_sweep() {
        let d = Temp::new();
        pin(&mut d.open()).unwrap();
        let orphan = d.0.join("seg/other.tmp");
        fs::write(&orphan, b"x").unwrap();
        fs::write(d.manifest(1), b"bad").unwrap();
        for _ in 0..2 {
            assert!(matches!(
                PinIndex::open_and_recover(&d.0, validate),
                Err(DurableManifestInvalid { ckpt_id: 1, .. })
            ));
            assert!(orphan.exists() && d.segment().exists());
            unlink(&d.manifest(1)).unwrap();
        }
    }
    #[test]
    fn compact_pending_deletion() {
        let d = Temp::new();
        let mut i = d.open();
        pin(&mut i).unwrap();
        i.unpin_checkpoint(1).unwrap();
        crash_at(AfterSegDeletingBeforeUnlink, || {
            i.gc_unreachable_segments().unwrap();
        });
        i.compact_log().unwrap();
        drop(i);
        d.twice(&[]);
        assert_eq!(d.open().segment(9).unwrap().state, Deleted);
    }

    #[test]
    fn automatic_compaction() {
        let d = Temp::new();
        pin(&mut d.open()).unwrap();
        let mut out = io::BufWriter::new(OpenOptions::new().append(true).open(d.log()).unwrap());
        let record = Record::Bind(1, "latest".into());
        for seq in 2..=LIMIT / 128 {
            out.write_all(&record.encode(seq)).unwrap();
        }
        out.flush().unwrap();
        drop(out);
        assert_eq!(d.log().metadata().unwrap().len(), LIMIT + 128);
        d.twice(&[1]);
        assert_eq!(d.log().metadata().unwrap().len(), 4 * 128);
        let i = d.open();
        assert_eq!(i.resolve_tag("latest"), Some(1));
        assert_eq!(i.state.epoch, 2);
    }
    #[test]
    fn conflicting_delete_intent_fails_closed() {
        let d = Temp::new();
        pin(&mut d.open()).unwrap();
        let mut log = OpenOptions::new().append(true).open(d.log()).unwrap();
        for (seq, r) in [(2, Record::Deleting(9)), (3, Record::Deleted(9))] {
            log.write_all(&r.encode(seq)).unwrap();
            assert!(matches!(
                PinIndex::open_and_recover(&d.0, validate),
                Err(DurableManifestInvalid { ckpt_id: 1, .. })
            ));
            assert!(d.segment().exists());
        }
    }
}
