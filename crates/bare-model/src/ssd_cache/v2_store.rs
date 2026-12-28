//! Hybrid checkpoints. PinIndex owns the store lock and durable pinned writes.
//! Page callbacks receive PAGE_ALIGN-aligned slices of stored_page_bytes.
//! Only full, immutable pages can be shared. Tail state travels with each manifest.
use super::{
    crc::crc32c,
    direct_io::{pread_aligned, AlignedBuf, DirectFile},
    format::{
        decode_checkpoint_header_block, decode_segment_meta, encode_checkpoint_file,
        encode_segment_meta, evaluate_compatibility, peek_header_block_bytes,
        verify_mutable_state_payload, BareCompatSpec, CheckpointManifest, CkptId, ExecModeWire,
        FormatError, GuaranteeTier, ManifestPageRef, SamplerWire, SegUid, SegmentHeader,
        SegmentPageEntry, MAX_COMMITTED_TOKENS, MAX_SEG_PAGES, PAGE_ALIGN, SEG_PAYLOAD_OFFSET,
    },
    index::{
        ckpt_filename, seg_filename, Checkpoint, IndexError, PinIndex, ReadPinGuard,
        SegmentLifecycle,
    },
    page_state::{PageBackingState, PageMetaTable, PageStateError, ScopedPageId},
};
use std::{
    collections::{BTreeSet, HashSet},
    fmt,
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub trait HybridPageSource {
    fn compat_spec(&self) -> BareCompatSpec;
    fn committed_tokens(&self) -> &[u32];
    fn full_page_count(&self) -> usize;
    fn tail_kv_tokens(&self) -> u16;
    fn scoped_page_id(&self, logical_page: usize) -> Result<ScopedPageId, String>;
    fn page_meta_table(&self) -> &PageMetaTable;
    fn page_meta_table_mut(&mut self) -> &mut PageMetaTable;
    fn gather_full_page(
        &self,
        logical_page: usize,
        expected_id: ScopedPageId,
        dst_aligned: &mut [u8],
    ) -> Result<(), String>;
    fn mutable_state_bytes(&self) -> usize;
    fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String>;
    fn export_sampler(&self) -> Option<SamplerWire> {
        None
    }
    fn begin_restore(
        &mut self,
        committed_tokens: &[u32],
        full_page_count: usize,
        tail_kv_tokens: u16,
        sampler: Option<&SamplerWire>,
    ) -> Result<Vec<ScopedPageId>, String>;
    fn scatter_full_page(
        &mut self,
        logical_page: usize,
        target_id: ScopedPageId,
        src_aligned: &[u8],
    ) -> Result<(), String>;
    fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String>;
    fn finish_restore(&mut self) -> Result<(), String>;
    fn abort_and_invalidate(&mut self);
}

#[derive(Debug)]
pub enum StoreError {
    Lock(LockError),
    Index(IndexError),
    Format(FormatError),
    Page(PageStateError),
    Io(io::Error),
    Source(String),
    Invalid(&'static str),
}
impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lock(e) => e.fmt(f),
            Self::Index(e) => e.fmt(f),
            Self::Format(e) => e.fmt(f),
            Self::Page(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
            Self::Source(s) => write!(f, "page source: {s}"),
            Self::Invalid(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Lock(e) => Some(e),
            Self::Index(e) => Some(e),
            Self::Format(e) => Some(e),
            Self::Page(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}
macro_rules! convert {
    ($ty:ty,$variant:ident) => {
        impl From<$ty> for StoreError {
            fn from(e: $ty) -> Self {
                Self::$variant(e)
            }
        }
    };
}
convert!(IndexError, Index);
convert!(FormatError, Format);
convert!(PageStateError, Page);
convert!(io::Error, Io);
convert!(LockError, Lock);
pub type StoreResult<T> = Result<T, StoreError>;
use StoreError::{Invalid, Source};

use super::lock::{atomic_write_and_sync, DirHandle, LockError};
use std::{
    cell::Cell,
    collections::{BTreeMap, HashMap},
    fs,
    sync::mpsc,
    thread,
};

#[derive(Debug, Clone)]
pub struct V2StoreConfig {
    pub dir: PathBuf,
    pub max_bytes: u64,
    pub max_segment_bytes: u64,
    pub max_writer_queue_bytes: u64,
}
impl Default for V2StoreConfig {
    fn default() -> Self {
        Self {
            dir: "bssd".into(),
            max_bytes: 256 << 30,
            max_segment_bytes: 64 << 20,
            max_writer_queue_bytes: 8 << 30,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum V2Selector<'a> {
    Id(CkptId),
    Tag(&'a str),
}
#[derive(Debug)]
pub struct V2SaveReport {
    pub ckpt_id: CkptId,
    pub parent_ckpt_id: Option<CkptId>,
    pub reused_pages: usize,
    pub written_pages: usize,
    pub new_segments: usize,
    /// Encoded manifest and newly created segment files, excluding the pin log.
    pub bytes_written: u64,
    pub mutable_state_bytes: usize,
}
#[derive(Debug)]
pub struct V2RestoreReport {
    pub ckpt_id: CkptId,
    pub achieved_tier: GuaranteeTier,
    pub restored_tokens: usize,
    pub restored_pages: usize,
    pub tail_kv_tokens: u16,
    pub committed_tokens: Vec<u32>,
    pub sampler: Option<SamplerWire>,
}
#[derive(Debug)]
pub struct V2VerifyReport {
    pub ckpt_id: CkptId,
    pub verified_segments: usize,
    pub verified_pages: usize,
    pub mutable_state_ok: bool,
}
#[derive(Debug)]
pub struct V2PrefixHit {
    pub ckpt_id: Option<CkptId>,
    pub lru_id: Option<u64>,
    pub matched_tokens: usize,
    pub source_tier: GuaranteeTier,
}
#[derive(Debug, Default)]
pub struct V2Stats {
    pub pinned_checkpoints: usize,
    pub lru_entries: usize,
    pub total_disk_bytes: u64,
    pub pending_spill_bytes: u64,
    pub spills_completed: u64,
    pub spills_dropped_stale: u64,
}

struct Snapshot {
    manifest: CheckpointManifest,
    bytes: Vec<u8>,
    segments: Vec<PendingSegment>,
    ids: Vec<ScopedPageId>,
}
impl Snapshot {
    fn size(&self) -> u64 {
        self.bytes.len() as u64
            + self
                .segments
                .iter()
                .map(|s| s.bytes.len() as u64)
                .sum::<u64>()
    }
    fn report(&self) -> V2SaveReport {
        let written_pages = self.segments.iter().map(|s| s.entries.len()).sum::<usize>();
        V2SaveReport {
            ckpt_id: self.manifest.ckpt_id,
            parent_ckpt_id: self.manifest.parent_ckpt_id,
            reused_pages: self.ids.len() - written_pages,
            written_pages,
            new_segments: self.segments.len(),
            bytes_written: self.size(),
            mutable_state_bytes: self.manifest.mutable_state_bytes as usize,
        }
    }
}
struct LruEntry {
    sha: [u8; 32],
    uids: Vec<u128>,
    used: Cell<u64>,
    // Keep borrowed pinned segments alive even if the original checkpoint is unpinned.
    _guards: Vec<ReadPinGuard>,
}
struct Job {
    snapshot: Snapshot,
    entry: LruEntry,
}
struct Completion {
    job: Job,
    result: StoreResult<()>,
}
struct Writer {
    tx: Option<mpsc::Sender<Job>>,
    rx: mpsc::Receiver<Completion>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Writer {
    fn start(dir: PathBuf) -> StoreResult<Self> {
        let seg = dir.join("seg");
        let ckpt = dir.join("ckpt");
        fs::create_dir_all(&seg)?;
        fs::create_dir_all(&ckpt)?;
        let seg_dir = DirHandle::open(&seg)?;
        let ckpt_dir = DirHandle::open(&ckpt)?;
        DirHandle::open(&dir)?.fsync()?;
        let (tx, jobs) = mpsc::channel::<Job>();
        let (done, rx) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("bssd-lru".into())
            .spawn(move || {
                for job in jobs {
                    let snap = &job.snapshot;
                    let result = (|| -> StoreResult<()> {
                        for s in &snap.segments {
                            atomic_write_and_sync(
                                &seg_dir,
                                &seg.join(seg_filename(s.uid.0)),
                                &s.bytes,
                            )?;
                        }
                        atomic_write_and_sync(
                            &ckpt_dir,
                            &ckpt.join(ckpt_filename(snap.manifest.ckpt_id.0)),
                            &snap.bytes,
                        )?;
                        Ok(())
                    })();
                    if done.send(Completion { job, result }).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            rx,
            handle: Some(handle),
        })
    }
    fn shutdown(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        self.shutdown()
    }
}
fn geometry(compat: &BareCompatSpec, count: usize, tail: u16, tokens: usize) -> StoreResult<()> {
    let size = compat.page_tokens as usize;
    if tokens == 0
        || tokens > MAX_COMMITTED_TOKENS as usize
        || count != tokens / size
        || tail as usize != tokens % size
    {
        return Err(Invalid(
            "page count or tail disagrees with committed tokens",
        ));
    }
    Ok(())
}

fn read_header(
    path: &Path,
    id: u64,
    sha: &[u8; 32],
) -> StoreResult<(CheckpointManifest, DirectFile, u64, u64)> {
    let file = DirectFile::open_read(path)?;
    let len = file.file_len()?;
    let mut first = AlignedBuf::new_zeroed(PAGE_ALIGN);
    file.pread_aligned(0, first.as_mut_slice())?;
    let header = peek_header_block_bytes(first.as_slice())?;
    if header as u64 > len {
        return Err(FormatError::Truncated.into());
    }
    let full = if header > PAGE_ALIGN {
        let mut buf = AlignedBuf::new_zeroed(header);
        buf.as_mut_slice()[..PAGE_ALIGN].copy_from_slice(first.as_slice());
        file.pread_aligned(PAGE_ALIGN as u64, &mut buf.as_mut_slice()[PAGE_ALIGN..])?;
        Some(buf)
    } else {
        None
    };
    let block = full.as_ref().map_or(first.as_slice(), AlignedBuf::as_slice);
    let m = decode_checkpoint_header_block(block)?;
    if m.ckpt_id.0 != id || &block[92..124] != sha {
        return Err(Invalid("manifest identity differs from pin log"));
    }
    if m.recorded_tier != GuaranteeTier::ContextOnly {
        geometry(
            &m.compat,
            m.page_refs.len(),
            m.tail_kv_tokens,
            m.committed_tokens.len(),
        )?;
    }
    if m.recorded_tier == GuaranteeTier::BitwiseContinuation
        && (m.sampler.is_none() || m.compat.exec_mode != ExecModeWire::Exact)
    {
        return Err(Invalid(
            "bitwise checkpoint requires exact mode and sampler",
        ));
    }
    let padded = m
        .mutable_state_bytes
        .checked_next_multiple_of(PAGE_ALIGN as u64)
        .ok_or(FormatError::Truncated)?;
    if len - header as u64 != padded {
        return Err(Invalid("wrong mutable payload length"));
    }
    Ok((m, file, header as u64, padded))
}
fn read_manifest(
    path: &Path,
    id: u64,
    sha: &[u8; 32],
) -> StoreResult<(CheckpointManifest, Vec<u8>)> {
    let (m, file, header, padded) = read_header(path, id, sha)?;
    let mut buf =
        AlignedBuf::new_zeroed(usize::try_from(padded).map_err(|_| FormatError::Truncated)?);
    file.pread_aligned(header, buf.as_mut_slice())?;
    let raw = verify_mutable_state_payload(&m, buf.as_slice())?;
    Ok((m, raw.to_vec()))
}
fn links(m: &CheckpointManifest) -> Vec<u128> {
    m.page_refs
        .iter()
        .map(|r| r.seg_uid.0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}
fn validator(id: u64, path: &Path, sha: &[u8; 32]) -> Result<Vec<u128>, String> {
    read_manifest(path, id, sha)
        .map(|(m, _)| links(&m))
        .map_err(|e| e.to_string())
}

// Cache decoded metadata per operation without holding a descriptor for every segment.
#[cfg(test)]
thread_local! {static PAYLOAD_READS:Cell<usize>=const{Cell::new(0)};}
struct SegmentReader {
    path: PathBuf,
    header: SegmentHeader,
    entries: Vec<SegmentPageEntry>,
}
impl SegmentReader {
    fn open(root: &Path, uid: SegUid) -> StoreResult<Self> {
        let path = root.join("seg").join(seg_filename(uid.0));
        let file = DirectFile::open_read(&path)?;
        let mut meta = AlignedBuf::new_zeroed(SEG_PAYLOAD_OFFSET);
        file.pread_aligned(0, meta.as_mut_slice())?;
        let (header, entries) = decode_segment_meta(meta.as_slice())?;
        if header.seg_uid != uid
            || file.file_len()? != SEG_PAYLOAD_OFFSET as u64 + header.payload_bytes()
        {
            return Err(Invalid("wrong segment identity or length"));
        }
        Ok(Self {
            path,
            header,
            entries,
        })
    }
    fn check(
        cache: &mut HashMap<u128, Self>,
        root: &Path,
        compat: &BareCompatSpec,
        logical: usize,
        r: &ManifestPageRef,
    ) -> StoreResult<()> {
        let s = match cache.entry(r.seg_uid.0) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(Self::open(root, r.seg_uid)?),
        };
        let entry = s
            .entries
            .get(r.slot_idx as usize)
            .ok_or(Invalid("segment slot out of range"))?;
        if &s.header.compat != compat
            || entry.logical_page_idx as usize != logical
            || entry.valid_tokens != compat.page_tokens
            || r.valid_tokens != entry.valid_tokens
            || entry.page_crc32c != r.expected_page_crc32c
        {
            return Err(Invalid("segment entry disagrees with manifest"));
        }
        Ok(())
    }
    fn load(
        &self,
        last: &mut Option<(SegUid, DirectFile)>,
        r: &ManifestPageRef,
        dst: &mut [u8],
    ) -> StoreResult<()> {
        if last.as_ref().is_none_or(|(uid, _)| *uid != r.seg_uid) {
            *last = Some((r.seg_uid, DirectFile::open_read(&self.path)?));
        }
        let entry = &self.entries[r.slot_idx as usize];
        let compat = &self.header.compat;
        #[cfg(test)]
        PAYLOAD_READS.set(PAYLOAD_READS.get() + 1);
        last.as_ref().unwrap().1.pread_aligned(
            SEG_PAYLOAD_OFFSET as u64 + entry.rel_offset,
            dst,
        )?;
        entry.verify_page(dst, compat)?;
        Ok(())
    }
}

struct PendingSegment {
    uid: SegUid,
    entries: Vec<SegmentPageEntry>,
    bytes: Vec<u8>,
}
impl PendingSegment {
    fn new() -> StoreResult<Self> {
        // Independent stores can share a page table. Never derive UIDs from local IDs alone.
        let mut uid = [0; 16];
        let mut random = File::open("/dev/urandom")?;
        while uid == [0; 16] {
            random.read_exact(&mut uid)?;
        }
        Ok(Self {
            uid: SegUid(u128::from_le_bytes(uid)),
            entries: vec![],
            bytes: vec![0; SEG_PAYLOAD_OFFSET],
        })
    }
    fn push(
        &mut self,
        id: CkptId,
        logical: usize,
        compat: &BareCompatSpec,
        page: &[u8],
    ) -> StoreResult<ManifestPageRef> {
        let slot_idx = self.entries.len() as u32;
        let entry = SegmentPageEntry::new(
            id,
            logical as u32,
            compat.page_tokens,
            slot_idx,
            compat,
            page,
        )?;
        let reference = ManifestPageRef {
            seg_uid: self.uid,
            slot_idx,
            valid_tokens: entry.valid_tokens,
            expected_page_crc32c: entry.page_crc32c,
        };
        self.entries.push(entry);
        self.bytes.extend_from_slice(page);
        Ok(reference)
    }
    fn seal(&mut self, compat: &BareCompatSpec) -> StoreResult<()> {
        let header = SegmentHeader {
            seg_uid: self.uid,
            compat: compat.clone(),
            page_count: self.entries.len() as u32,
        };
        self.bytes[..SEG_PAYLOAD_OFFSET]
            .copy_from_slice(&encode_segment_meta(&header, &self.entries)?);
        Ok(())
    }
}

fn check_ids(table: &PageMetaTable, ids: &[ScopedPageId], count: usize) -> StoreResult<()> {
    if ids.len() != count {
        return Err(Invalid("wrong number of page IDs"));
    }
    let mut slots = HashSet::new();
    for &id in ids {
        table.backing(id)?;
        if !slots.insert(id.slot) {
            return Err(Invalid("duplicate page slot"));
        }
    }
    Ok(())
}
fn mark_pages(
    table: &mut PageMetaTable,
    ids: &[ScopedPageId],
    m: &CheckpointManifest,
) -> StoreResult<()> {
    check_ids(table, ids, m.page_refs.len())?;
    for (&id, r) in ids.iter().zip(&m.page_refs) {
        table.mark_backed(
            id,
            r.valid_tokens,
            m.compat.page_tokens,
            r.seg_uid.0,
            r.slot_idx,
            r.expected_page_crc32c,
        )?;
    }
    Ok(())
}

pub struct V2Store {
    config: V2StoreConfig,
    lru_root: PathBuf,
    lru: BTreeMap<u64, LruEntry>,
    lru_segments: HashSet<u128>,
    inflight: BTreeMap<u64, Vec<u128>>,
    writer: Writer,
    clock: Cell<u64>,
    next_lru: u64,
    pending: u64,
    completed: u64,
    stale: u64,
    root: PathBuf,
    index: PinIndex,
    needs_recovery: bool,
}
impl V2Store {
    pub fn open(dir: impl AsRef<Path>) -> StoreResult<Self> {
        Self::open_with_config(V2StoreConfig {
            dir: dir.as_ref().to_owned(),
            ..Default::default()
        })
    }
    pub fn open_with_config(config: V2StoreConfig) -> StoreResult<Self> {
        let index = PinIndex::open_and_recover(&config.dir, validator)?;
        let root = config.dir.canonicalize()?;
        let lru_root = root.join("lru");
        let writer = Writer::start(lru_root.clone())?;
        let mut store = Self {
            config,
            root,
            index,
            needs_recovery: false,
            lru_root,
            writer,
            lru: BTreeMap::new(),
            lru_segments: HashSet::new(),
            inflight: BTreeMap::new(),
            clock: Cell::new(0),
            next_lru: 1,
            pending: 0,
            completed: 0,
            stale: 0,
        };
        store.rebuild_lru()?;
        Ok(store)
    }
    pub fn recover_in_place(&mut self) -> StoreResult<()> {
        self.needs_recovery = true;
        self.index.recover_in_place(validator)?;
        self.needs_recovery = false;
        Ok(())
    }
    fn ready(&self) -> StoreResult<()> {
        if self.needs_recovery {
            return Err(IndexError::NeedsRecovery.into());
        }
        Ok(())
    }
    fn mutate<T>(
        &mut self,
        f: impl FnOnce(&mut PinIndex) -> Result<T, IndexError>,
    ) -> StoreResult<T> {
        self.ready()?;
        let result = f(&mut self.index);
        if matches!(
            result,
            Err(IndexError::CommitOutcomeUnknown(_) | IndexError::NeedsRecovery)
        ) {
            self.needs_recovery = true;
        }
        Ok(result?)
    }
    pub fn list_checkpoints(&self) -> StoreResult<Vec<Checkpoint>> {
        self.ready()?;
        Ok(self.index.list_checkpoints())
    }
    pub fn resolve_tag(&self, tag: &str) -> StoreResult<Option<CkptId>> {
        self.ready()?;
        Ok(self.index.resolve_tag(tag).map(CkptId))
    }
    pub fn bind_tag(&mut self, id: CkptId, tag: &str) -> StoreResult<()> {
        self.mutate(|i| i.bind_tag(id.0, tag))
    }
    pub fn unbind_tag(&mut self, tag: &str) -> StoreResult<()> {
        self.mutate(|i| i.unbind_tag(tag))
    }
    pub fn unpin_checkpoint(&mut self, id: CkptId) -> StoreResult<()> {
        self.mutate(|i| i.unpin_checkpoint(id.0))
    }
    pub fn compact_log(&mut self) -> StoreResult<()> {
        self.mutate(PinIndex::compact_log)
    }
    pub fn is_protected_from_lru(&self, uid: SegUid) -> bool {
        self.needs_recovery || self.index.is_protected_from_lru(uid.0)
    }
    pub fn acquire_read_pin(&self, uid: SegUid) -> StoreResult<ReadPinGuard> {
        self.ready()?;
        Ok(self.index.acquire_read_pin(uid.0)?)
    }
    pub fn gc_unreachable_segments(
        &mut self,
        table: &mut PageMetaTable,
    ) -> StoreResult<(u64, u64)> {
        let result = self.mutate(PinIndex::gc_unreachable_segments)?;
        // Other tables may still have stale hints. Save always rechecks segment liveness.
        for slot in 0..table.len() {
            let id = table.current_id(slot as u32)?;
            if let PageBackingState::Backed { seg_uid, .. } = table.backing(id)? {
                if !self.live(seg_uid) && !self.lru_segments.contains(&seg_uid) {
                    table.mark_unbacked(id)?;
                }
            }
        }
        Ok(result)
    }
    fn live(&self, uid: u128) -> bool {
        self.index
            .segment(uid)
            .is_some_and(|s| s.state == SegmentLifecycle::Live)
    }

    /// Gather pages without durable backing, including LRU-only pages. Publication is the commit point:
    /// no page table update is visible before PinIndex reports success.
    pub fn save(
        &mut self,
        source: &mut dyn HybridPageSource,
        parent: Option<CkptId>,
        tag: Option<&str>,
        tier: GuaranteeTier,
    ) -> StoreResult<V2SaveReport> {
        self.save_pinned(source, parent, tag, tier)
    }
    pub fn save_pinned(
        &mut self,
        source: &mut dyn HybridPageSource,
        parent: Option<CkptId>,
        tag: Option<&str>,
        tier: GuaranteeTier,
    ) -> StoreResult<V2SaveReport> {
        let id = CkptId(self.mutate(PinIndex::allocate_ckpt_id)?);
        let snap = self.snapshot(source, id, parent, tier, false)?;
        let report = snap.report();
        let Snapshot {
            manifest,
            bytes,
            segments,
            ids,
        } = snap;
        let created_unix_ms = manifest.created_unix_ms;
        let checkpoint = Checkpoint {
            ckpt_id: id.0,
            parent_ckpt_id: parent.map_or(0, |p| p.0),
            created_unix_ms,
            manifest_sha256: bytes[92..124].try_into().unwrap(),
        };
        let new_segments = segments
            .iter()
            .map(|s| (s.uid.0, s.bytes.as_slice()))
            .collect::<Vec<_>>();
        self.mutate(|i| {
            i.publish_pinned_checkpoint(checkpoint, tag, &bytes, &links(&manifest), &new_segments)
        })?;
        mark_pages(source.page_meta_table_mut(), &ids, &manifest)?;
        Ok(report)
    }
    fn snapshot(
        &self,
        source: &dyn HybridPageSource,
        id: CkptId,
        parent: Option<CkptId>,
        tier: GuaranteeTier,
        lru: bool,
    ) -> StoreResult<Snapshot> {
        self.ready()?;
        let compat = source.compat_spec();
        compat.validate()?;
        let tokens = source.committed_tokens();
        if tokens.is_empty() || tokens.len() > MAX_COMMITTED_TOKENS as usize {
            return Err(Invalid("invalid token count"));
        }
        let tokens = tokens.to_vec();
        let context = tier == GuaranteeTier::ContextOnly;
        let (count, tail, sampler) = if context {
            (0, 0, None)
        } else {
            let count = source.full_page_count();
            let tail = source.tail_kv_tokens();
            geometry(&compat, count, tail, tokens.len())?;
            (count, tail, source.export_sampler())
        };
        if tier == GuaranteeTier::BitwiseContinuation
            && (compat.exec_mode != ExecModeWire::Exact || sampler.is_none())
        {
            return Err(Invalid("bitwise save requires exact mode and sampler"));
        }
        let ids = (0..count)
            .map(|p| source.scoped_page_id(p).map_err(Source))
            .collect::<StoreResult<Vec<_>>>()?;
        check_ids(source.page_meta_table(), &ids, count)?;

        let mut segments: Vec<PendingSegment> = vec![];
        let mut refs = Vec::with_capacity(count);
        let mut cache = HashMap::new();
        let mut buffer = AlignedBuf::new_zeroed(compat.stored_page_bytes as usize);
        for (logical, &page_id) in ids.iter().enumerate() {
            let page = buffer.as_mut_slice();
            if let PageBackingState::Backed {
                seg_uid,
                slot_idx,
                page_crc32c,
            } = source.page_meta_table().backing(page_id)?
            {
                if self.live(seg_uid) || (lru && self.lru_segments.contains(&seg_uid)) {
                    let r = ManifestPageRef {
                        seg_uid: SegUid(seg_uid),
                        slot_idx,
                        valid_tokens: compat.page_tokens,
                        expected_page_crc32c: page_crc32c,
                    };
                    SegmentReader::check(
                        &mut cache,
                        self.segment_root(seg_uid),
                        &compat,
                        logical,
                        &r,
                    )?;
                    refs.push(r);
                    continue;
                }
            }
            page.fill(0);
            source
                .gather_full_page(logical, page_id, page)
                .map_err(Source)?;
            page[compat.raw_page_bytes as usize..].fill(0);
            if segments.last().is_none_or(|s| {
                s.entries.len() == MAX_SEG_PAGES
                    || (s.bytes.len() + page.len()) as u64 > self.config.max_segment_bytes
            }) {
                segments.push(PendingSegment::new()?);
            }
            refs.push(
                segments
                    .last_mut()
                    .unwrap()
                    .push(id, logical, &compat, page)?,
            );
        }
        for segment in &mut segments {
            segment.seal(&compat)?;
        }
        let mut state = vec![];
        if !context {
            state.resize(source.mutable_state_bytes(), 0);
            source.gather_mutable_state(&mut state).map_err(Source)?;
        }
        check_ids(source.page_meta_table(), &ids, count)?;
        for (logical, &id) in ids.iter().enumerate() {
            if source.scoped_page_id(logical).map_err(Source)? != id {
                return Err(Invalid("page mapping changed during save"));
            }
        }
        let created_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Invalid("clock before epoch"))?
            .as_millis() as u64;
        let manifest = CheckpointManifest {
            recorded_tier: tier,
            ckpt_id: id,
            parent_ckpt_id: parent,
            created_unix_ms,
            tail_kv_tokens: tail,
            mutable_state_bytes: state.len() as u64,
            mutable_state_crc32c: crc32c(&state),
            compat,
            page_refs: refs,
            committed_tokens: tokens,
            sampler,
        };
        let bytes = encode_checkpoint_file(&manifest, &state)?;
        Ok(Snapshot {
            manifest,
            bytes,
            segments,
            ids,
        })
    }
    fn load(&self, id: CkptId) -> StoreResult<(CheckpointManifest, Vec<u8>)> {
        let c = self
            .list_checkpoints()?
            .into_iter()
            .find(|c| c.ckpt_id == id.0)
            .ok_or(IndexError::CheckpointNotFound)?;
        read_manifest(
            &self.root.join("ckpt").join(ckpt_filename(id.0)),
            id.0,
            &c.manifest_sha256,
        )
    }
    pub fn manifest(&self, id: CkptId) -> StoreResult<CheckpointManifest> {
        Ok(self.load(id)?.0)
    }

    /// A context fallback returns tokens without touching the runtime. Once begin_restore
    /// is entered every failure, including a partial begin, invalidates the target.
    pub fn restore(
        &self,
        id: CkptId,
        target: &mut dyn HybridPageSource,
        min_tier: GuaranteeTier,
        allow_context_fallback: bool,
    ) -> StoreResult<V2RestoreReport> {
        self.restore_by_selector(V2Selector::Id(id), target, min_tier, allow_context_fallback)
    }
    fn select(&self, selector: V2Selector<'_>) -> StoreResult<CkptId> {
        self.ready()?;
        match selector {
            V2Selector::Id(id) => Ok(id),
            V2Selector::Tag(tag) => self
                .resolve_tag(tag)?
                .ok_or(IndexError::CheckpointNotFound.into()),
        }
    }
    fn segment_root(&self, uid: u128) -> &Path {
        if self.lru_segments.contains(&uid) {
            &self.lru_root
        } else {
            &self.root
        }
    }
    fn preflight(
        &self,
        m: &CheckpointManifest,
        lru: bool,
    ) -> StoreResult<HashMap<u128, SegmentReader>> {
        let mut cache = HashMap::new();
        for (logical, r) in m.page_refs.iter().enumerate() {
            let dir = if lru && !self.live(r.seg_uid.0) {
                &self.lru_root
            } else {
                &self.root
            };
            SegmentReader::check(&mut cache, dir, &m.compat, logical, r)?;
        }
        Ok(cache)
    }
    pub fn verify(&self, selector: V2Selector<'_>) -> StoreResult<V2VerifyReport> {
        let id = self.select(selector)?;
        let (m, _) = self.load(id)?;
        let _guards = self.guards(&m, false)?;
        let cache = self.preflight(&m, false)?;
        let mut last = None;
        let mut buffer = AlignedBuf::new_zeroed(m.compat.stored_page_bytes as usize);
        for r in &m.page_refs {
            cache[&r.seg_uid.0].load(&mut last, r, buffer.as_mut_slice())?;
        }
        Ok(V2VerifyReport {
            ckpt_id: id,
            verified_segments: cache.len(),
            verified_pages: m.page_refs.len(),
            mutable_state_ok: true,
        })
    }
    fn guards(&self, m: &CheckpointManifest, lru: bool) -> StoreResult<Vec<ReadPinGuard>> {
        links(m)
            .into_iter()
            .filter(|&uid| !lru || self.live(uid))
            .map(|uid| self.acquire_read_pin(SegUid(uid)))
            .collect()
    }
    pub fn restore_by_selector(
        &self,
        selector: V2Selector<'_>,
        target: &mut dyn HybridPageSource,
        min_tier: GuaranteeTier,
        allow_context_fallback: bool,
    ) -> StoreResult<V2RestoreReport> {
        let (m, state) = self.load(self.select(selector)?)?;
        self.apply(m, state, false, target, min_tier, allow_context_fallback)
    }
    pub fn restore_lru(
        &self,
        lru_id: u64,
        target: &mut dyn HybridPageSource,
        min_tier: GuaranteeTier,
        allow_context_fallback: bool,
    ) -> StoreResult<V2RestoreReport> {
        self.ready()?;
        let entry = self
            .lru
            .get(&lru_id)
            .ok_or(IndexError::CheckpointNotFound)?;
        let (m, state) = read_manifest(
            &self.lru_root.join("ckpt").join(ckpt_filename(lru_id)),
            lru_id,
            &entry.sha,
        )?;
        let out = self.apply(m, state, true, target, min_tier, allow_context_fallback)?;
        entry.used.set(self.tick());
        Ok(out)
    }
    fn apply(
        &self,
        m: CheckpointManifest,
        state: Vec<u8>,
        lru: bool,
        target: &mut dyn HybridPageSource,
        min_tier: GuaranteeTier,
        allow_context_fallback: bool,
    ) -> StoreResult<V2RestoreReport> {
        let runtime = target.compat_spec();
        let tier = evaluate_compatibility(
            &m.compat,
            m.recorded_tier,
            &runtime,
            min_tier,
            allow_context_fallback,
        )?;
        if tier != GuaranteeTier::ContextOnly {
            let _pins = self.guards(&m, lru)?;
            let cache = self.preflight(&m, lru)?;
            let result = (|| -> StoreResult<()> {
                let ids = target
                    .begin_restore(
                        &m.committed_tokens,
                        m.page_refs.len(),
                        m.tail_kv_tokens,
                        m.sampler.as_ref(),
                    )
                    .map_err(Source)?;
                check_ids(target.page_meta_table(), &ids, m.page_refs.len())?;
                let mut reader = None;
                let mut buffer = AlignedBuf::new_zeroed(m.compat.stored_page_bytes as usize);
                for (logical, (r, &page_id)) in m.page_refs.iter().zip(&ids).enumerate() {
                    let page = buffer.as_mut_slice();
                    cache[&r.seg_uid.0].load(&mut reader, r, page)?;
                    target.page_meta_table().backing(page_id)?;
                    target
                        .scatter_full_page(logical, page_id, page)
                        .map_err(Source)?;
                }
                target.scatter_mutable_state(&state).map_err(Source)?;
                target.finish_restore().map_err(Source)?;
                // A compatible runtime may differ in build or device. Its next save must
                // emit segments with its own complete compatibility descriptor.
                if runtime == m.compat {
                    mark_pages(target.page_meta_table_mut(), &ids, &m)?;
                } else {
                    for id in ids {
                        target.page_meta_table_mut().mark_unbacked(id)?;
                    }
                }
                Ok(())
            })();
            if let Err(e) = result {
                target.abort_and_invalidate();
                return Err(e);
            }
        }
        let kv = tier != GuaranteeTier::ContextOnly;
        Ok(V2RestoreReport {
            ckpt_id: m.ckpt_id,
            achieved_tier: tier,
            restored_tokens: if kv { m.committed_tokens.len() } else { 0 },
            restored_pages: if kv { m.page_refs.len() } else { 0 },
            tail_kv_tokens: if kv { m.tail_kv_tokens } else { 0 },
            committed_tokens: m.committed_tokens,
            sampler: m.sampler,
        })
    }

    fn tick(&self) -> u64 {
        let n = self.clock.get() + 1;
        self.clock.set(n);
        n
    }
    pub fn best_prefix_match(
        &self,
        prompt: &[u32],
        runtime: &BareCompatSpec,
        min_tier: GuaranteeTier,
        allow_context_fallback: bool,
    ) -> Option<V2PrefixHit> {
        self.ready().ok()?;
        let mut best: Option<V2PrefixHit> = None;
        let mut consider = |root: &Path, id: u64, sha: &[u8; 32], lru: bool| {
            let Ok((m, ..)) = read_header(&root.join("ckpt").join(ckpt_filename(id)), id, sha)
            else {
                return;
            };
            let n = m.committed_tokens.len();
            if n >= prompt.len() || !prompt.starts_with(&m.committed_tokens) {
                return;
            }
            let Ok(tier) = evaluate_compatibility(
                &m.compat,
                m.recorded_tier,
                runtime,
                min_tier,
                allow_context_fallback,
            ) else {
                return;
            };
            if best.as_ref().is_none_or(|b| {
                (tier >= GuaranteeTier::KvRestore, n, tier)
                    > (
                        b.source_tier >= GuaranteeTier::KvRestore,
                        b.matched_tokens,
                        b.source_tier,
                    )
            }) {
                best = Some(V2PrefixHit {
                    ckpt_id: (!lru).then_some(m.ckpt_id),
                    lru_id: lru.then_some(id),
                    matched_tokens: n,
                    source_tier: tier,
                });
            }
        };
        for c in self.index.list_checkpoints() {
            consider(&self.root, c.ckpt_id, &c.manifest_sha256, false);
        }
        for (&id, e) in &self.lru {
            consider(&self.lru_root, id, &e.sha, true);
        }
        best
    }
    fn disk_bytes(&self) -> StoreResult<u64> {
        let mut bytes = 0;
        for root in [&self.root, &self.lru_root] {
            for (dir, ext) in [("seg", "bseg"), ("ckpt", "bckpt")] {
                for entry in fs::read_dir(root.join(dir))? {
                    let entry = entry?;
                    if entry.path().extension().is_some_and(|s| s == ext) {
                        match entry.metadata() {
                            Ok(m) => bytes += m.len(),
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
            }
        }
        Ok(bytes)
    }
    pub fn stats(&self) -> V2Stats {
        V2Stats {
            pinned_checkpoints: self.index.list_checkpoints().len(),
            lru_entries: self.lru.len(),
            total_disk_bytes: self.disk_bytes().unwrap_or(u64::MAX),
            pending_spill_bytes: self.pending,
            spills_completed: self.completed,
            spills_dropped_stale: self.stale,
        }
    }
    // LRU files are disposable. A pinned segment borrowed before shutdown may have
    // been collected by PinIndex on reopen. Reject the entire affected LRU entry.
    fn rebuild_lru(&mut self) -> StoreResult<()> {
        let ckpt = self.lru_root.join("ckpt");
        let seg = self.lru_root.join("seg");
        for file in fs::read_dir(&ckpt)? {
            let path = file?.path();
            if path.extension().is_some_and(|s| s == "tmp") {
                fs::remove_file(path)?;
                continue;
            }
            if !path.extension().is_some_and(|s| s == "bckpt") {
                continue;
            }
            let Some(id) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| u64::from_str_radix(s, 16).ok())
            else {
                continue;
            };
            if path != ckpt.join(ckpt_filename(id)) {
                continue;
            }
            let load = || -> StoreResult<LruEntry> {
                let mut sha = [0; 32];
                pread_aligned(&path, 92, &mut sha)?;
                let (m, _) = read_manifest(&path, id, &sha)?;
                self.preflight(&m, true)?;
                Ok(LruEntry {
                    sha,
                    uids: links(&m),
                    used: Cell::new(id),
                    _guards: self.guards(&m, true)?,
                })
            };
            match load() {
                Ok(entry) => {
                    self.lru_segments.extend(
                        entry
                            .uids
                            .iter()
                            .copied()
                            .filter(|u| self.index.segment(*u).is_none()),
                    );
                    self.clock.set(self.clock.get().max(id));
                    self.next_lru = self.next_lru.max(id.saturating_add(1));
                    self.lru.insert(id, entry);
                }
                Err(StoreError::Io(e)) if e.kind() != io::ErrorKind::NotFound => {
                    return Err(e.into())
                }
                Err(_) => fs::remove_file(path)?,
            }
        }
        for file in fs::read_dir(&seg)? {
            let path = file?.path();
            if path.extension().is_some_and(|s| s == "tmp") {
                fs::remove_file(path)?;
                continue;
            }
            if path.extension().is_some_and(|s| s == "bseg") {
                if let Some(uid) = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| u128::from_str_radix(s, 16).ok())
                {
                    if !self.lru_segments.contains(&uid) && !self.is_protected_from_lru(SegUid(uid))
                    {
                        fs::remove_file(path)?;
                    }
                }
            }
        }
        self.evict(None)
    }

    /// The caller must poll with the same page table that supplied the spill.
    pub fn enqueue_lru_spill(&mut self, source: &dyn HybridPageSource) -> StoreResult<bool> {
        self.ready()?;
        let room = self
            .config
            .max_writer_queue_bytes
            .saturating_sub(self.pending);
        if room < PAGE_ALIGN as u64 || source.mutable_state_bytes() as u64 > room {
            return Ok(false);
        }
        let id = self.next_lru;
        // Reject oversized jobs before allocating or gathering their page payloads.
        let spec = source.compat_spec();
        spec.validate()?;
        let page = spec.stored_page_bytes as u64;
        let per_segment = (self
            .config
            .max_segment_bytes
            .saturating_sub(SEG_PAYLOAD_OFFSET as u64)
            / page)
            .clamp(1, MAX_SEG_PAGES as u64);
        let mut needed = (source.mutable_state_bytes() as u64).saturating_add(PAGE_ALIGN as u64);
        let mut fresh = 0u64;
        for logical in 0..source.full_page_count() {
            let id = source.scoped_page_id(logical).map_err(Source)?;
            if let PageBackingState::Backed { seg_uid, .. } =
                source.page_meta_table().backing(id)?
            {
                if self.live(seg_uid) || self.lru_segments.contains(&seg_uid) {
                    continue;
                }
            }
            if fresh.is_multiple_of(per_segment) {
                needed = needed.saturating_add(SEG_PAYLOAD_OFFSET as u64);
            }
            needed = needed.saturating_add(page);
            if needed > room {
                return Ok(false);
            }
            fresh += 1;
        }
        let snapshot = self.snapshot(source, CkptId(id), None, GuaranteeTier::KvRestore, true)?;
        let size = snapshot.size();
        if size > room {
            return Ok(false);
        }
        let entry = LruEntry {
            sha: snapshot.bytes[92..124].try_into().unwrap(),
            uids: links(&snapshot.manifest),
            used: Cell::new(0),
            _guards: self.guards(&snapshot.manifest, true)?,
        };
        let next = id.checked_add(1).ok_or(Invalid("LRU ID exhausted"))?;
        let borrowed = entry
            .uids
            .iter()
            .copied()
            .filter(|uid| self.lru_segments.contains(uid))
            .collect();
        self.writer
            .tx
            .as_ref()
            .ok_or(Invalid("writer closed"))?
            .send(Job { snapshot, entry })
            .map_err(|_| Invalid("writer stopped"))?;
        self.inflight.insert(id, borrowed);
        self.pending += size;
        self.next_lru = next;
        Ok(true)
    }
    pub fn poll_lru_spills(&mut self, source: &mut dyn HybridPageSource) -> StoreResult<usize> {
        self.drain(source, false)
    }
    pub fn finish_lru_spills(&mut self, source: &mut dyn HybridPageSource) -> StoreResult<usize> {
        self.drain(source, true)
    }
    fn drain(&mut self, source: &mut dyn HybridPageSource, wait: bool) -> StoreResult<usize> {
        self.ready()?;
        let mut count = 0;
        let mut error = None;
        while self.pending > 0 {
            let done = if wait {
                self.writer
                    .rx
                    .recv()
                    .map_err(|_| Invalid("writer stopped"))?
            } else {
                match self.writer.rx.try_recv() {
                    Ok(done) => done,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(_) => return Err(Invalid("writer stopped")),
                }
            };
            let Job { snapshot, entry } = done.job;
            self.pending -= snapshot.size();
            let m = &snapshot.manifest;
            self.inflight.remove(&m.ckpt_id.0);
            let fresh = snapshot
                .segments
                .iter()
                .map(|s| s.uid.0)
                .collect::<HashSet<_>>();
            self.lru_segments.extend(&fresh);
            if let Err(e) = done.result {
                error.get_or_insert(e);
                let _ =
                    fs::remove_file(self.lru_root.join("ckpt").join(ckpt_filename(m.ckpt_id.0)));
                continue;
            }
            entry.used.set(self.tick());
            self.lru.insert(m.ckpt_id.0, entry);
            count += 1;
            self.completed += 1;
            let table = source.page_meta_table_mut();
            for (&id, r) in snapshot.ids.iter().zip(&m.page_refs) {
                if !fresh.contains(&r.seg_uid.0) {
                    continue;
                }
                match table.backing(id) {
                    Err(PageStateError::StaleGeneration { .. }) => self.stale += 1,
                    Err(e) => {
                        error.get_or_insert(e.into());
                    }
                    // Never overwrite a durable backing installed while this job was in flight.
                    Ok(PageBackingState::Backed { seg_uid, .. }) if self.live(seg_uid) => {}
                    Ok(_) => table.mark_backed(
                        id,
                        r.valid_tokens,
                        m.compat.page_tokens,
                        r.seg_uid.0,
                        r.slot_idx,
                        r.expected_page_crc32c,
                    )?,
                }
            }
        }
        self.evict(Some(source.page_meta_table_mut()))?;
        if let Some(e) = error {
            return Err(e);
        }
        Ok(count)
    }
    fn evict(&mut self, mut table: Option<&mut PageMetaTable>) -> StoreResult<()> {
        let ckpt = self.lru_root.join("ckpt");
        let seg = self.lru_root.join("seg");
        if self.lru.is_empty() && self.lru_segments.is_empty() {
            return Ok(());
        }
        let mut bytes = self.disk_bytes()?;
        let mut refs = HashMap::<u128, usize>::new();
        // A queued job may outlive the installed entry it borrowed pages from.
        for uids in self
            .lru
            .values()
            .map(|e| &e.uids)
            .chain(self.inflight.values())
        {
            for &uid in uids {
                *refs.entry(uid).or_default() += 1;
            }
        }
        let mut order = self
            .lru
            .iter()
            .map(|(&id, e)| (e.used.get(), id))
            .collect::<Vec<_>>();
        order.sort_unstable();
        let mut removed_segments = false;
        for (_, id) in order {
            if bytes <= self.config.max_bytes {
                break;
            }
            let path = ckpt.join(ckpt_filename(id));
            bytes = bytes.saturating_sub(remove(&path)?);
            DirHandle::open(&ckpt)?.fsync()?;
            let entry = self.lru.remove(&id).unwrap();
            for uid in entry.uids {
                let n = refs.get_mut(&uid).unwrap();
                *n -= 1;
                if *n == 0
                    && self.lru_segments.contains(&uid)
                    && !self.is_protected_from_lru(SegUid(uid))
                {
                    bytes = bytes.saturating_sub(remove(&seg.join(seg_filename(uid)))?);
                    removed_segments = true;
                    self.lru_segments.remove(&uid);
                    if let Some(t) = table.as_deref_mut() {
                        t.invalidate_segment(uid);
                    }
                }
            }
        }
        // Retry orphan cleanup after failed writes or interrupted evictions.
        for uid in self.lru_segments.clone() {
            if refs.get(&uid).copied().unwrap_or_default() == 0
                && !self.is_protected_from_lru(SegUid(uid))
            {
                remove(&seg.join(seg_filename(uid)))?;
                removed_segments = true;
                self.lru_segments.remove(&uid);
                if let Some(t) = table.as_deref_mut() {
                    t.invalidate_segment(uid);
                }
            }
        }
        if removed_segments {
            DirHandle::open(&seg)?.fsync()?;
        }
        Ok(())
    }
}
fn remove(path: &Path) -> io::Result<u64> {
    match path.metadata() {
        Ok(meta) => {
            fs::remove_file(path)?;
            Ok(meta.len())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e),
    }
}
impl Drop for V2Store {
    fn drop(&mut self) {
        self.writer.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::super::format::{decode_checkpoint_file, ArchKind, KvFormat, RngAlgo};
    use super::*;
    use std::{
        cell::Cell,
        fs,
        sync::atomic::{AtomicUsize, Ordering},
    };
    use GuaranteeTier::*;

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "bare-store-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn open(&self) -> V2Store {
            V2Store::open(&self.0).unwrap()
        }
        fn manifest(&self, id: CkptId) -> PathBuf {
            self.0.join("ckpt").join(ckpt_filename(id.0))
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct Cpu {
        spec: BareCompatSpec,
        tokens: Vec<u32>,
        pages: Vec<u8>,
        table: PageMetaTable,
        state: Vec<u8>,
        sampler: Option<SamplerWire>,
        gathers: Cell<usize>,
        fail: &'static str,
        aborts: usize,
        begins: usize,
    }
    impl Cpu {
        fn new(count: usize) -> Self {
            Self {
                spec: BareCompatSpec {
                    arch_kind: ArchKind::Qwen4Moe,
                    kv_format: KvFormat::Bf16,
                    exec_mode: ExecModeWire::Exact,
                    quant_flags: 0,
                    num_global_layers: 1,
                    num_kv_heads: 1,
                    head_dim_k: 2,
                    head_dim_v: 2,
                    page_tokens: 4,
                    raw_page_bytes: 32,
                    stored_page_bytes: PAGE_ALIGN as u32,
                    sm_arch_code: 0,
                    model_fingerprint: [1; 16],
                    adapter_fp: [0; 16],
                    drafter_fp: [0; 16],
                    layout_sha256: [2; 32],
                    runtime_build_sha256: [3; 32],
                },
                tokens: (0..(count * 4 + 2) as u32).collect(),
                pages: (0..count).map(|p| (p + 1) as u8).collect(),
                table: PageMetaTable::new(count),
                state: vec![37; 4099],
                sampler: Some(SamplerWire {
                    rng_algo: RngAlgo::SplitMix64,
                    rng_state: 42,
                    initial_seed: Some(2),
                    temperature_bits: 1f32.to_bits(),
                    top_p_bits: 1f32.to_bits(),
                    top_k: 5,
                    presence_penalty_bits: 0,
                    repetition_penalty_bits: 1f32.to_bits(),
                    prompt_len: 1,
                    history_enabled: true,
                    prompt_only_tokens: vec![0],
                    generated_tokens: vec![1],
                }),
                gathers: Cell::new(0),
                fail: "",
                aborts: 0,
                begins: 0,
            }
        }
        fn backing(&self, p: usize) -> PageBackingState {
            self.table.backing(self.scoped_page_id(p).unwrap()).unwrap()
        }
        fn check(&self, point: &str) -> Result<(), String> {
            if self.fail == point {
                Err(point.into())
            } else {
                Ok(())
            }
        }
    }
    impl HybridPageSource for Cpu {
        fn compat_spec(&self) -> BareCompatSpec {
            self.spec.clone()
        }
        fn committed_tokens(&self) -> &[u32] {
            &self.tokens
        }
        fn full_page_count(&self) -> usize {
            self.pages.len()
        }
        fn tail_kv_tokens(&self) -> u16 {
            2
        }
        fn scoped_page_id(&self, p: usize) -> Result<ScopedPageId, String> {
            let mut id = self.table.current_id(p as u32).unwrap();
            if self.fail == "stale" {
                id.gen -= 1;
            }
            Ok(id)
        }
        fn page_meta_table(&self) -> &PageMetaTable {
            &self.table
        }
        fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
            &mut self.table
        }
        fn gather_full_page(
            &self,
            p: usize,
            id: ScopedPageId,
            dst: &mut [u8],
        ) -> Result<(), String> {
            assert_eq!(id, self.scoped_page_id(p)?);
            assert_eq!(dst.as_ptr().align_offset(PAGE_ALIGN), 0);
            self.gathers.set(self.gathers.get() + 1);
            dst[..32].fill(self.pages[p]);
            self.check("gather")
        }
        fn mutable_state_bytes(&self) -> usize {
            self.state.len()
        }
        fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
            dst.copy_from_slice(&self.state);
            self.check("mutable")
        }
        fn export_sampler(&self) -> Option<SamplerWire> {
            self.sampler.clone()
        }
        fn begin_restore(
            &mut self,
            tokens: &[u32],
            count: usize,
            tail: u16,
            sampler: Option<&SamplerWire>,
        ) -> Result<Vec<ScopedPageId>, String> {
            self.begins += 1;
            self.check("begin")?;
            assert_eq!(tail, 2);
            self.tokens = tokens.to_vec();
            self.pages = vec![0; count];
            self.sampler = sampler.cloned();
            self.table = PageMetaTable::new(count);
            (0..count)
                .map(|p| self.scoped_page_id(if self.fail == "duplicate" { 0 } else { p }))
                .collect()
        }
        fn scatter_full_page(
            &mut self,
            p: usize,
            id: ScopedPageId,
            src: &[u8],
        ) -> Result<(), String> {
            assert_eq!(id, self.scoped_page_id(p)?);
            assert_eq!(src.as_ptr().align_offset(PAGE_ALIGN), 0);
            assert!(src[32..].iter().all(|&b| b == 0));
            self.pages[p] = src[0];
            self.check("page")
        }
        fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String> {
            self.state = src.to_vec();
            self.check("state")
        }
        fn finish_restore(&mut self) -> Result<(), String> {
            self.check("finish")
        }
        fn abort_and_invalidate(&mut self) {
            self.aborts += 1;
            self.table.reset_all();
            self.tokens.clear();
        }
    }

    #[test]
    fn incremental_reopen_and_gc() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(2);
        let first = store
            .save(&mut src, None, Some("a"), BitwiseContinuation)
            .unwrap()
            .ckpt_id;
        let old = store.manifest(first).unwrap();
        src.pages[1] = 99;
        src.table.bump_slot(1).unwrap();
        src.state[0] = 10;
        let second = store
            .save(&mut src, Some(first), Some("b"), BitwiseContinuation)
            .unwrap()
            .ckpt_id;
        assert_eq!(src.gathers.get(), 3);
        let new = store.manifest(second).unwrap();
        assert_eq!(old.page_refs[0], new.page_refs[0]);
        assert_ne!(old.page_refs[1].seg_uid, new.page_refs[1].seg_uid);
        store.unpin_checkpoint(first).unwrap();
        store.compact_log().unwrap();
        drop(store);
        let mut store = d.open();
        assert_eq!(store.resolve_tag("b").unwrap(), Some(second));
        let mut dst = Cpu::new(0);
        dst.sampler = None;
        let out = store
            .restore(second, &mut dst, BitwiseContinuation, false)
            .unwrap();
        assert_eq!(out.achieved_tier, BitwiseContinuation);
        assert_eq!(out.committed_tokens, src.tokens);
        assert_eq!(dst.pages, src.pages);
        assert_eq!(dst.state, src.state);
        assert_eq!(dst.sampler, src.sampler);
        assert_eq!(dst.backing(0), src.backing(0));
        let uid = new.page_refs[0].seg_uid;
        let guard = store.acquire_read_pin(uid).unwrap();
        store.unpin_checkpoint(second).unwrap();
        assert!(store.is_protected_from_lru(uid));
        assert_eq!(store.gc_unreachable_segments(&mut dst.table).unwrap().0, 1);
        drop(guard);
        assert_eq!(store.gc_unreachable_segments(&mut dst.table).unwrap().0, 1);
        assert_eq!(dst.backing(0), PageBackingState::Unbacked);
        store.save(&mut src, None, None, KvRestore).unwrap();
        assert_eq!(src.gathers.get(), 5);
    }

    #[test]
    fn sealed_crc_and_page_corruption() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(1);
        let id = store.save(&mut src, None, None, KvRestore).unwrap().ckpt_id;
        let bytes = fs::read(d.manifest(id)).unwrap();
        let (m, _) = decode_checkpoint_file(&bytes).unwrap();
        let r = &m.page_refs[0];
        let path = d.0.join("seg").join(seg_filename(r.seg_uid.0));
        let mut seg = fs::read(&path).unwrap();
        let (_, entries) = decode_segment_meta(&seg[..SEG_PAYLOAD_OFFSET]).unwrap();
        assert_eq!(entries[0].page_crc32c, r.expected_page_crc32c);
        assert_ne!(r.expected_page_crc32c, crc32c(&seg[SEG_PAYLOAD_OFFSET..]));
        seg[SEG_PAYLOAD_OFFSET + 1] ^= 1;
        fs::write(path, seg).unwrap();
        assert!(matches!(
            store.restore(id, &mut src, KvRestore, true),
            Err(StoreError::Format(FormatError::CrcMismatch))
        ));
        assert_eq!(src.aborts, 1);
    }
    #[test]
    fn restore_errors_invalidate_once() {
        let d = Temp::new();
        let mut store = d.open();
        let id = store
            .save(&mut Cpu::new(2), None, None, KvRestore)
            .unwrap()
            .ckpt_id;
        for fail in ["begin", "stale", "duplicate", "page", "state", "finish"] {
            let mut dst = Cpu::new(0);
            dst.fail = fail;
            assert!(store.restore(id, &mut dst, KvRestore, false).is_err());
            assert_eq!(dst.aborts, 1);
            assert!(dst.tokens.is_empty());
        }
    }
    #[test]
    fn tier_policy_and_tail_only() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(0);
        src.sampler = None;
        assert!(store
            .save(&mut src, None, None, BitwiseContinuation)
            .is_err());
        let id = store.save(&mut src, None, None, KvRestore).unwrap().ckpt_id;
        let mut dst = Cpu::new(1);
        dst.spec.adapter_fp[0] = 1;
        assert!(store
            .restore(id, &mut dst, BitwiseContinuation, true)
            .is_err());
        assert!(store.restore(id, &mut dst, KvRestore, false).is_err());
        let out = store.restore(id, &mut dst, KvRestore, true).unwrap();
        assert_eq!(out.achieved_tier, ContextOnly);
        assert_eq!(out.committed_tokens, src.tokens);
        assert_eq!(dst.begins, 0);
        dst.spec = src.spec.clone();
        store.restore(id, &mut dst, KvRestore, false).unwrap();
        assert!(dst.pages.is_empty());
        let ctx = store
            .save(&mut dst, None, None, ContextOnly)
            .unwrap()
            .ckpt_id;
        assert_eq!(store.manifest(ctx).unwrap().mutable_state_bytes, 0);
    }

    #[test]
    fn failed_save_never_installs_backing() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(1);
        for fail in ["gather", "mutable", "stale", ""] {
            src.fail = fail;
            assert!(store
                .save(
                    &mut src,
                    None,
                    Some(if fail.is_empty() { ".." } else { "good" }),
                    KvRestore
                )
                .is_err());
            src.fail = "";
            assert_eq!(src.backing(0), PageBackingState::Unbacked);
            assert!(store.list_checkpoints().unwrap().is_empty());
        }
    }

    #[test]
    fn segment_rollover() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(MAX_SEG_PAGES + 1);
        let id = store.save(&mut src, None, None, KvRestore).unwrap().ckpt_id;
        let m = store.manifest(id).unwrap();
        assert_eq!(links(&m).len(), 2);
        assert_eq!(m.page_refs[MAX_SEG_PAGES].slot_idx, 0);
        let mut dst = Cpu::new(0);
        store.restore(id, &mut dst, KvRestore, false).unwrap();
        assert_eq!(dst.pages, src.pages);
    }

    #[test]
    fn recovery_rejects_bad_state_and_substitution() {
        let d = Temp::new();
        let mut store = d.open();
        let id = store
            .save(&mut Cpu::new(1), None, None, KvRestore)
            .unwrap()
            .ckpt_id;
        let mut bytes = fs::read(d.manifest(id)).unwrap();
        let (mut m, state) = decode_checkpoint_file(&bytes).unwrap();
        m.created_unix_ms += 1;
        let replacement = encode_checkpoint_file(&m, state).unwrap();
        let n = peek_header_block_bytes(&bytes).unwrap();
        bytes[n] ^= 1;
        for corrupt in [bytes, replacement] {
            fs::write(d.manifest(id), corrupt).unwrap();
            assert!(matches!(
                store.recover_in_place(),
                Err(StoreError::Index(IndexError::DurableManifestInvalid { .. }))
            ));
            assert!(matches!(
                store.unpin_checkpoint(id),
                Err(StoreError::Index(IndexError::NeedsRecovery))
            ));
        }
    }
    #[test]
    fn unknown_commit_blocks_until_recovery() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(1);
        // Simulate an ambiguous return from the index after a durable mutation.
        let id = store.save(&mut src, None, None, KvRestore).unwrap().ckpt_id;
        let result: StoreResult<()> = store.mutate(|i| {
            i.bind_tag(id.0, "committed")?;
            Err(IndexError::CommitOutcomeUnknown("injected".into()))
        });
        assert!(matches!(
            result,
            Err(StoreError::Index(IndexError::CommitOutcomeUnknown(_)))
        ));
        assert!(matches!(
            store.save(&mut src, None, None, KvRestore),
            Err(StoreError::Index(IndexError::NeedsRecovery))
        ));
        assert!(store.restore(id, &mut src, KvRestore, false).is_err());
        store.recover_in_place().unwrap();
        assert_eq!(store.resolve_tag("committed").unwrap(), Some(id));
        store.restore(id, &mut src, KvRestore, false).unwrap();
    }

    #[test]
    fn kv_restore_across_builds_regathers_before_save() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(1);
        let id = store
            .save(&mut src, None, None, BitwiseContinuation)
            .unwrap()
            .ckpt_id;
        let mut dst = Cpu::new(0);
        dst.spec.runtime_build_sha256[0] ^= 1;
        assert!(store
            .restore(id, &mut dst, BitwiseContinuation, true)
            .is_err());
        assert_eq!(dst.begins, 0);
        store.restore(id, &mut dst, KvRestore, false).unwrap();
        assert_eq!(dst.backing(0), PageBackingState::Unbacked);
        let next = store
            .save(&mut dst, Some(id), None, KvRestore)
            .unwrap()
            .ckpt_id;
        assert_eq!(dst.gathers.get(), 1);
        assert_ne!(
            links(&store.manifest(next).unwrap()),
            links(&store.manifest(id).unwrap())
        );
    }
    #[test]
    fn changed_segment_identity_cannot_be_republished() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(1);
        let id = store.save(&mut src, None, None, KvRestore).unwrap().ckpt_id;
        let uid = store.manifest(id).unwrap().page_refs[0].seg_uid;
        let path = d.0.join("seg").join(seg_filename(uid.0));
        let mut bytes = fs::read(&path).unwrap();
        let (header, mut entries) = decode_segment_meta(&bytes[..SEG_PAYLOAD_OFFSET]).unwrap();
        entries[0].logical_page_idx = 3;
        bytes[..SEG_PAYLOAD_OFFSET]
            .copy_from_slice(&encode_segment_meta(&header, &entries).unwrap());
        fs::write(path, bytes).unwrap();
        assert!(store.save(&mut src, Some(id), None, KvRestore).is_err());
        assert_eq!(store.list_checkpoints().unwrap().len(), 1);
        assert!(store.restore(id, &mut src, KvRestore, false).is_err());
        assert_eq!((src.begins, src.aborts), (0, 0));
    }

    fn limited(d: &Temp, max_bytes: u64, max_segment_bytes: u64) -> V2Store {
        V2Store::open_with_config(V2StoreConfig {
            dir: d.0.clone(),
            max_bytes,
            max_segment_bytes,
            ..Default::default()
        })
        .unwrap()
    }
    fn spill(store: &mut V2Store, src: &mut Cpu) -> u64 {
        let id = store.next_lru;
        assert!(store.enqueue_lru_spill(src).unwrap());
        assert!(store.stats().pending_spill_bytes > 0);
        assert_eq!(store.finish_lru_spills(src).unwrap(), 1);
        assert_eq!(store.stats().pending_spill_bytes, 0);
        id
    }

    #[test]
    fn save_reuses_without_reading_unchanged_payloads() {
        let d = Temp::new();
        let mut store = limited(&d, u64::MAX, (SEG_PAYLOAD_OFFSET + 2 * PAGE_ALIGN) as u64);
        let mut src = Cpu::new(5);
        let base = store.save(&mut src, None, None, KvRestore).unwrap();
        assert_eq!(
            (base.written_pages, base.reused_pages, base.new_segments),
            (5, 0, 3)
        );
        src.table.bump_slot(2).unwrap();
        src.pages[2] = 80;
        PAYLOAD_READS.set(0);
        let delta = store
            .save_pinned(&mut src, Some(base.ckpt_id), Some("delta"), KvRestore)
            .unwrap();
        assert_eq!(PAYLOAD_READS.get(), 0);
        assert_eq!(
            (delta.written_pages, delta.reused_pages, delta.new_segments),
            (1, 4, 1)
        );
        assert_eq!(src.gathers.get(), 6);
        assert_eq!(
            delta.bytes_written,
            d.manifest(delta.ckpt_id).metadata().unwrap().len()
                + (SEG_PAYLOAD_OFFSET + PAGE_ALIGN) as u64
        );
        store.verify(V2Selector::Tag("delta")).unwrap();
        assert_eq!(PAYLOAD_READS.get(), 5);
    }

    #[test]
    fn verify_detects_corrupt_page_and_validates_clean_checkpoint() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(2);
        let id = store
            .save(&mut src, None, Some("verify"), KvRestore)
            .unwrap()
            .ckpt_id;
        let report = store.verify(V2Selector::Tag("verify")).unwrap();
        assert_eq!(
            (
                report.verified_segments,
                report.verified_pages,
                report.mutable_state_ok
            ),
            (1, 2, true)
        );
        let out = store
            .restore_by_selector(V2Selector::Tag("verify"), &mut src, KvRestore, false)
            .unwrap();
        assert_eq!(
            (out.restored_pages, out.restored_tokens, out.tail_kv_tokens),
            (2, 10, 2)
        );
        let uid = links(&store.manifest(id).unwrap())[0];
        let path = d.0.join("seg").join(seg_filename(uid));
        let mut bytes = fs::read(&path).unwrap();
        bytes[SEG_PAYLOAD_OFFSET] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            store.verify(V2Selector::Id(id)),
            Err(StoreError::Format(FormatError::CrcMismatch))
        ));
        fs::remove_file(path).unwrap();
        let mut dst = Cpu::new(0);
        assert!(store.restore(id, &mut dst, KvRestore, false).is_err());
        assert_eq!((dst.begins, dst.aborts), (0, 0));
    }

    #[test]
    fn pinned_segment_survives_lru_eviction_and_legacy_untouched() {
        let d = Temp::new();
        let legacy = d.0.join("legacy.bssd");
        fs::write(&legacy, b"legacy-v1").unwrap();
        let mut store = limited(&d, 1, 1);
        let mut src = Cpu::new(2);
        let id = store.save(&mut src, None, None, KvRestore).unwrap().ckpt_id;
        src.table.bump_slot(1).unwrap();
        spill(&mut store, &mut src);
        assert_eq!(src.gathers.get(), 3);
        assert_eq!(src.backing(1), PageBackingState::Unbacked);
        assert_eq!(store.stats().lru_entries, 0);
        store.gc_unreachable_segments(&mut src.table).unwrap();
        store.restore(id, &mut src, KvRestore, false).unwrap();
        assert_eq!(src.pages, [1, 2]);
        drop(store);
        drop(d.open());
        assert_eq!(fs::read(legacy).unwrap(), b"legacy-v1");
    }

    #[test]
    fn stale_generation_dropped_on_async_lru_spill() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(2);
        assert!(store.enqueue_lru_spill(&src).unwrap());
        src.table.bump_slot(0).unwrap();
        store.finish_lru_spills(&mut src).unwrap();
        assert_eq!(store.stats().spills_dropped_stale, 1);
        assert_eq!(src.backing(0), PageBackingState::Unbacked);
        assert!(matches!(src.backing(1), PageBackingState::Backed { .. }));
    }

    #[test]
    fn lru_spill_promotes_cleanly_on_save_pinned_and_survives_eviction_and_reopen() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(2);
        spill(&mut store, &mut src);
        let id = store
            .save_pinned(&mut src, None, None, KvRestore)
            .unwrap()
            .ckpt_id;
        store.config.max_bytes = 1;
        store.poll_lru_spills(&mut src).unwrap();
        assert_eq!(store.stats().lru_entries, 0);
        assert!(matches!(src.backing(0), PageBackingState::Backed { .. }));
        drop(store);
        let store = d.open();
        let mut dst = Cpu::new(0);
        store.restore(id, &mut dst, KvRestore, false).unwrap();
        assert_eq!(src.pages, dst.pages);
    }

    #[test]
    fn best_prefix_match_picks_longest_compatible_prefix() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(1);
        let id = store
            .save(&mut src, None, None, BitwiseContinuation)
            .unwrap()
            .ckpt_id;
        let lru = spill(&mut store, &mut Cpu::new(2));
        let mut other = Cpu::new(3);
        other.spec.adapter_fp[0] = 1;
        store
            .save(&mut other, None, None, BitwiseContinuation)
            .unwrap();
        let prompt = Cpu::new(4).tokens;
        let hit = |tokens: &[u32], tier| {
            store
                .best_prefix_match(tokens, &src.spec, tier, false)
                .unwrap()
        };
        assert_eq!(hit(&prompt, KvRestore).lru_id, Some(lru));
        assert_eq!(hit(&prompt, BitwiseContinuation).ckpt_id, Some(id));
        assert_eq!(hit(&prompt[..10], KvRestore).ckpt_id, Some(id));
        assert!(store
            .best_prefix_match(&prompt[..6], &src.spec, KvRestore, false)
            .is_none());
        // A KV-reusing hit always outranks a longer ContextOnly fallback.
        let kv_hit = store
            .best_prefix_match(&prompt, &src.spec, KvRestore, true)
            .unwrap();
        assert_eq!(kv_hit.lru_id, Some(lru));
        assert_eq!(kv_hit.matched_tokens, 10);
        assert_eq!(kv_hit.source_tier, KvRestore);
        // When no checkpoint is KV-compatible, fallback selects the longest ContextOnly hit.
        let mut foreign = src.spec.clone();
        foreign.adapter_fp[0] = 2;
        assert!(store
            .best_prefix_match(&prompt, &foreign, KvRestore, false)
            .is_none());
        let fallback = store
            .best_prefix_match(&prompt, &foreign, KvRestore, true)
            .unwrap();
        assert_eq!(fallback.matched_tokens, 14);
        assert_eq!(fallback.source_tier, ContextOnly);
    }

    #[test]
    fn lru_queue_shared_reopen_and_corruption() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(2);
        let first = spill(&mut store, &mut src);
        let second = spill(&mut store, &mut src);
        assert_eq!(src.gathers.get(), 2);
        store.config.max_writer_queue_bytes = 1;
        assert!(!store.enqueue_lru_spill(&src).unwrap());
        drop(store);
        let mut store = d.open();
        assert_eq!(store.stats().lru_entries, 2);
        let mut dst = Cpu::new(0);
        store
            .restore_lru(first, &mut dst, KvRestore, false)
            .unwrap();
        assert_eq!(src.pages, dst.pages);
        store.config.max_bytes = store.stats().total_disk_bytes - 1;
        store.poll_lru_spills(&mut src).unwrap();
        assert!(!store.lru.contains_key(&second));
        let path =
            d.0.join("lru/seg")
                .join(seg_filename(store.lru[&first].uids[0]));
        let mut bytes = fs::read(&path).unwrap();
        bytes[SEG_PAYLOAD_OFFSET] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(store
            .restore_lru(first, &mut dst, KvRestore, false)
            .is_err());
        assert_eq!(dst.aborts, 1);
        bytes[0] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(store
            .restore_lru(first, &mut dst, KvRestore, false)
            .is_err());
        assert_eq!((dst.begins, dst.aborts), (2, 1));
    }

    #[test]
    fn queue_budget_and_drop_flush() {
        let d = Temp::new();
        let mut src = Cpu::new(1);
        let mut store = d.open();
        assert!(store.enqueue_lru_spill(&src).unwrap());
        let cost = store.stats().pending_spill_bytes;
        store.config.max_writer_queue_bytes = cost;
        assert!(!store.enqueue_lru_spill(&src).unwrap());
        assert_eq!(store.stats().pending_spill_bytes, cost);
        assert_eq!(src.gathers.get(), 1);
        drop(store);
        let store = d.open();
        assert_eq!(store.stats().lru_entries, 1);
        let id = store.lru.keys().copied().next().unwrap();
        store.restore_lru(id, &mut src, KvRestore, false).unwrap();
        assert_eq!(src.pages, [1]);
    }
    #[test]
    fn borrowed_pin_survives_unpin_until_lru_eviction() {
        let d = Temp::new();
        let mut store = d.open();
        let mut src = Cpu::new(1);
        let id = store.save(&mut src, None, None, KvRestore).unwrap().ckpt_id;
        let uid = SegUid(links(&store.manifest(id).unwrap())[0]);
        let lru = store.next_lru;
        assert!(store.enqueue_lru_spill(&src).unwrap());
        store.unpin_checkpoint(id).unwrap();
        assert!(store.is_protected_from_lru(uid));
        assert_eq!(store.gc_unreachable_segments(&mut src.table).unwrap().0, 0);
        store.finish_lru_spills(&mut src).unwrap();
        store.restore_lru(lru, &mut src, KvRestore, false).unwrap();
        assert_eq!(src.gathers.get(), 1);
        store.config.max_bytes = 0;
        store.poll_lru_spills(&mut src).unwrap();
        assert!(!store.is_protected_from_lru(uid));
        assert_eq!(store.gc_unreachable_segments(&mut src.table).unwrap().0, 1);
    }
}
