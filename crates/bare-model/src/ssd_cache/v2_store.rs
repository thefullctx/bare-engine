//! Synchronous hybrid checkpoints. PinIndex owns the lock and all durable writes.
//! Page callbacks receive PAGE_ALIGN-aligned slices of stored_page_bytes.
//! Only full, immutable pages can be shared. Tail state travels with each manifest.
use super::{
    crc::crc32c,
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
    os::unix::fs::FileExt,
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
type StoreResult<T> = Result<T, StoreError>;
use StoreError::{Invalid, Source};

#[derive(Debug)]
pub struct RestoreOutcome {
    pub tier: GuaranteeTier,
    /// ContextOnly requires the caller to prefill these tokens.
    pub committed_tokens: Vec<u32>,
}

// INTEGRATE: replace with super::direct_io::*
fn read_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    file.read_exact_at(dst, offset)
}
struct PageBuffer(Vec<u8>);
impl PageBuffer {
    fn new(compat: &BareCompatSpec) -> Self {
        Self(vec![0; compat.stored_page_bytes as usize + PAGE_ALIGN - 1])
    }
    fn bytes(&mut self) -> &mut [u8] {
        let start = self.0.as_ptr().align_offset(PAGE_ALIGN);
        let len = self.0.len() - (PAGE_ALIGN - 1);
        &mut self.0[start..start + len]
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

fn read_manifest(
    path: &Path,
    id: u64,
    sha: &[u8; 32],
) -> StoreResult<(CheckpointManifest, Vec<u8>)> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut block = vec![0; PAGE_ALIGN];
    read_at(&file, 0, &mut block)?;
    let header = peek_header_block_bytes(&block)?;
    if header as u64 > len {
        return Err(FormatError::Truncated.into());
    }
    block.resize(header, 0);
    read_at(&file, PAGE_ALIGN as u64, &mut block[PAGE_ALIGN..])?;
    let m = decode_checkpoint_header_block(&block)?;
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
    let mut state = vec![0; usize::try_from(padded).map_err(|_| FormatError::Truncated)?];
    read_at(&file, header as u64, &mut state)?;
    let raw = verify_mutable_state_payload(&m, &state)?.len();
    state.truncate(raw);
    Ok((m, state))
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

// Keep one descriptor and decoded index, even for checkpoints with many segments.
struct SegmentReader {
    file: File,
    header: SegmentHeader,
    entries: Vec<SegmentPageEntry>,
}
impl SegmentReader {
    fn open(root: &Path, uid: SegUid) -> StoreResult<Self> {
        let file = File::open(root.join("seg").join(seg_filename(uid.0)))?;
        let mut meta = vec![0; SEG_PAYLOAD_OFFSET];
        read_at(&file, 0, &mut meta)?;
        let (header, entries) = decode_segment_meta(&meta)?;
        if header.seg_uid != uid
            || file.metadata()?.len() != SEG_PAYLOAD_OFFSET as u64 + header.payload_bytes()
        {
            return Err(Invalid("wrong segment identity or length"));
        }
        Ok(Self {
            file,
            header,
            entries,
        })
    }
    fn load(
        cache: &mut Option<Self>,
        root: &Path,
        compat: &BareCompatSpec,
        logical: usize,
        r: &ManifestPageRef,
        dst: &mut [u8],
    ) -> StoreResult<()> {
        if cache.as_ref().is_none_or(|s| s.header.seg_uid != r.seg_uid) {
            *cache = Some(Self::open(root, r.seg_uid)?);
        }
        let s = cache.as_ref().unwrap();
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
        read_at(&s.file, SEG_PAYLOAD_OFFSET as u64 + entry.rel_offset, dst)?;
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
        File::open("/dev/urandom")?.read_exact(&mut uid)?;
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
    root: PathBuf,
    index: PinIndex,
    needs_recovery: bool,
}
impl V2Store {
    pub fn open(dir: impl AsRef<Path>) -> StoreResult<Self> {
        let index = PinIndex::open_and_recover(&dir, validator)?;
        Ok(Self {
            root: dir.as_ref().canonicalize()?,
            index,
            needs_recovery: false,
        })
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
                if !self.live(seg_uid) {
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

    /// Gather only pages without a live backing. Publication is the commit point:
    /// no page table update is visible before PinIndex reports success.
    pub fn save(
        &mut self,
        source: &mut dyn HybridPageSource,
        parent: Option<CkptId>,
        tag: Option<&str>,
        tier: GuaranteeTier,
    ) -> StoreResult<CkptId> {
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
        let id = CkptId(self.mutate(PinIndex::allocate_ckpt_id)?);
        let mut segments: Vec<PendingSegment> = vec![];
        let mut refs = Vec::with_capacity(count);
        let mut reader = None;
        let mut buffer = PageBuffer::new(&compat);
        for (logical, &page_id) in ids.iter().enumerate() {
            let page = buffer.bytes();
            if let PageBackingState::Backed {
                seg_uid,
                slot_idx,
                page_crc32c,
            } = source.page_meta_table().backing(page_id)?
            {
                if self.live(seg_uid) {
                    let r = ManifestPageRef {
                        seg_uid: SegUid(seg_uid),
                        slot_idx,
                        valid_tokens: compat.page_tokens,
                        expected_page_crc32c: page_crc32c,
                    };
                    SegmentReader::load(&mut reader, &self.root, &compat, logical, &r, page)?;
                    refs.push(r);
                    continue;
                }
            }
            page.fill(0);
            source
                .gather_full_page(logical, page_id, page)
                .map_err(Source)?;
            page[compat.raw_page_bytes as usize..].fill(0);
            if segments
                .last()
                .is_none_or(|s| s.entries.len() == MAX_SEG_PAGES)
            {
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
        Ok(id)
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
    ) -> StoreResult<RestoreOutcome> {
        let (m, state) = self.load(id)?;
        let runtime = target.compat_spec();
        let tier = evaluate_compatibility(
            &m.compat,
            m.recorded_tier,
            &runtime,
            min_tier,
            allow_context_fallback,
        )?;
        if tier != GuaranteeTier::ContextOnly {
            let _pins = links(&m)
                .into_iter()
                .map(|uid| self.acquire_read_pin(SegUid(uid)))
                .collect::<StoreResult<Vec<_>>>()?;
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
                let mut buffer = PageBuffer::new(&m.compat);
                for (logical, (r, &page_id)) in m.page_refs.iter().zip(&ids).enumerate() {
                    let page = buffer.bytes();
                    SegmentReader::load(&mut reader, &self.root, &m.compat, logical, r, page)?;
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
        Ok(RestoreOutcome {
            tier,
            committed_tokens: m.committed_tokens,
        })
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
            .unwrap();
        let old = store.manifest(first).unwrap();
        src.pages[1] = 99;
        src.table.bump_slot(1).unwrap();
        src.state[0] = 10;
        let second = store
            .save(&mut src, Some(first), Some("b"), BitwiseContinuation)
            .unwrap();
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
        assert_eq!(out.tier, BitwiseContinuation);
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
        let id = store.save(&mut src, None, None, KvRestore).unwrap();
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
        let id = store.save(&mut Cpu::new(2), None, None, KvRestore).unwrap();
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
        let id = store.save(&mut src, None, None, KvRestore).unwrap();
        let mut dst = Cpu::new(1);
        dst.spec.adapter_fp[0] = 1;
        assert!(store
            .restore(id, &mut dst, BitwiseContinuation, true)
            .is_err());
        assert!(store.restore(id, &mut dst, KvRestore, false).is_err());
        let out = store.restore(id, &mut dst, KvRestore, true).unwrap();
        assert_eq!(out.tier, ContextOnly);
        assert_eq!(out.committed_tokens, src.tokens);
        assert_eq!(dst.begins, 0);
        dst.spec = src.spec.clone();
        store.restore(id, &mut dst, KvRestore, false).unwrap();
        assert!(dst.pages.is_empty());
        let ctx = store.save(&mut dst, None, None, ContextOnly).unwrap();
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
        let id = store.save(&mut src, None, None, KvRestore).unwrap();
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
        let id = store.save(&mut Cpu::new(1), None, None, KvRestore).unwrap();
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
        let id = store.save(&mut src, None, None, KvRestore).unwrap();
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
            .unwrap();
        let mut dst = Cpu::new(0);
        dst.spec.runtime_build_sha256[0] ^= 1;
        assert!(store
            .restore(id, &mut dst, BitwiseContinuation, true)
            .is_err());
        assert_eq!(dst.begins, 0);
        store.restore(id, &mut dst, KvRestore, false).unwrap();
        assert_eq!(dst.backing(0), PageBackingState::Unbacked);
        let next = store.save(&mut dst, Some(id), None, KvRestore).unwrap();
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
        let id = store.save(&mut src, None, None, KvRestore).unwrap();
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
        assert_eq!(src.aborts, 1);
    }
}
