//! Qwen3 MoE and shared contiguous BF16 checkpoint machinery.
//! One page is K, V in layer order. Mutable regions are transferred directly
//! to/from the store's payload buffer, without a second full state allocation.

pub use crate::prefix_cache::ssd_cache::v2_store::HybridPageSource;
use crate::prefix_cache::ssd_cache::{
    format::{
        quant_flags, ArchKind, BareCompatSpec, ExecModeWire, KvFormat, SamplerWire, PAGE_ALIGN,
    },
    page_state::{PageMetaTable, ScopedPageId},
    sampler_bridge::runtime_build_sha256,
};
use crate::{dspark::DsparkEngine, Qwen3MoeEngine};
use bare_cuda::{
    copy_device_async, copy_from_device_sync, copy_to_device_sync,
    ffi::memory::RegisteredStagingBuffer, CudaStream,
};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, mem::ManuallyDrop};

pub const PAGE_TOKENS: usize = 64;
const HEADER: usize = 32;
const VERSION: u32 = 1;
const _: () = assert!(cfg!(target_endian = "little"));

#[derive(Debug, Clone)]
pub struct Qwen3MoeCompatIdentity {
    pub model_fingerprint: [u8; 16],
    pub exec_mode: ExecModeWire,
    pub quant_flags: u32,
    pub sm_arch_code: u32,
    pub adapter_fp: [u8; 16],
    pub drafter_fp: [u8; 16],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen3MoeV2Layout {
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}
impl Qwen3MoeV2Layout {
    pub fn from_engine(engine: &Qwen3MoeEngine) -> Self {
        let cfg = engine.config();
        Self {
            vocab_size: cfg.vocab_size,
            num_hidden_layers: cfg.num_hidden_layers,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
        }
    }
    pub fn sha256(&self) -> [u8; 32] {
        layout_hash(
            b"BARE-QWEN3-MOE-BSSD-V2-LAYOUT\0",
            [
                self.vocab_size,
                self.num_hidden_layers,
                self.num_kv_heads,
                self.head_dim,
            ],
        )
    }
    pub fn compat_spec(&self, id: &Qwen3MoeCompatIdentity) -> Result<BareCompatSpec, String> {
        if id.quant_flags & quant_flags::HAS_DRAFTER != 0 || id.drafter_fp != [0; 16] {
            return Err("unexpected Qwen3 drafter".into());
        }
        self.spec(id, ArchKind::Qwen3Moe, self.sha256())
    }
    pub(crate) fn spec(
        &self,
        id: &Qwen3MoeCompatIdentity,
        arch_kind: ArchKind,
        layout_sha256: [u8; 32],
    ) -> Result<BareCompatSpec, String> {
        let dim = |n| u16::try_from(n).map_err(text);
        if self.vocab_size == 0 || id.quant_flags & quant_flags::NVFP4_KV != 0 {
            return Err("invalid BF16 layout".into());
        }
        let raw = product(&[
            self.num_hidden_layers,
            2,
            PAGE_TOKENS,
            self.num_kv_heads,
            self.head_dim,
            2,
        ])?;
        let stored = raw
            .checked_next_multiple_of(PAGE_ALIGN)
            .ok_or("page size overflow")?;
        let spec = BareCompatSpec {
            arch_kind,
            kv_format: KvFormat::Bf16,
            exec_mode: id.exec_mode,
            quant_flags: id.quant_flags,
            num_global_layers: dim(self.num_hidden_layers)?,
            num_kv_heads: dim(self.num_kv_heads)?,
            head_dim_k: dim(self.head_dim)?,
            head_dim_v: dim(self.head_dim)?,
            page_tokens: PAGE_TOKENS as u16,
            raw_page_bytes: raw.try_into().map_err(text)?,
            stored_page_bytes: stored.try_into().map_err(text)?,
            sm_arch_code: id.sm_arch_code,
            model_fingerprint: id.model_fingerprint,
            adapter_fp: id.adapter_fp,
            drafter_fp: id.drafter_fp,
            layout_sha256,
            runtime_build_sha256: runtime_build_sha256(),
        };
        spec.validate().map_err(text)?;
        Ok(spec)
    }
}
pub(crate) fn layout_hash(domain: &[u8], fields: impl IntoIterator<Item = usize>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(VERSION.to_le_bytes());
    for x in [PAGE_TOKENS].into_iter().chain(fields) {
        h.update((x as u64).to_le_bytes());
    }
    h.finalize().into()
}
fn text(e: impl ToString) -> String {
    e.to_string()
}
pub(crate) fn product(ns: &[usize]) -> Result<usize, String> {
    ns.iter()
        .try_fold(1usize, |x, &n| x.checked_mul(n))
        .ok_or_else(|| "checkpoint size overflow".into())
}

/// A fixed region uses one row. DSpark context planes grow with the
/// committed position and are bounded by the engine's context capacity.
pub(crate) struct Regions {
    pub magic: [u8; 4],
    pub capacity: usize,
    pub planes: Vec<u64>,
    pub fixed: Vec<(u64, usize)>,
    /// Fixed-size local ring planes immediately following logits.
    pub ring_planes: usize,
    pub draft: Vec<(u64, usize)>,
}
impl Regions {
    pub(crate) fn mutable(&self, row: usize, pos: usize) -> Vec<(u64, usize, usize)> {
        let tail = pos % PAGE_TOKENS;
        let mut spans = self.fixed.clone();
        spans.extend(self.draft.iter().map(|&(ptr, n)| (ptr, n * pos)));
        if tail != 0 {
            spans.extend(
                self.planes
                    .iter()
                    .map(|&ptr| (ptr + ((pos - tail) * row) as u64, tail * row)),
            );
        }
        // Preserve the wire stride of each ring without reading/writing
        // unbacked rows. After wrapping, all slots are live.
        spans.into_iter().enumerate().map(|(i, (ptr, wire))| {
            let live = if (1..=self.ring_planes).contains(&i) {
                wire.min(pos * row)
            } else {
                wire
            };
            (ptr, live, wire)
        }).collect()
    }
    fn header(&self, pos: usize, len: usize) -> [u8; HEADER] {
        let mut h = [0; HEADER];
        h[..4].copy_from_slice(&self.magic);
        h[4..8].copy_from_slice(&VERSION.to_le_bytes());
        h[8..16].copy_from_slice(&(pos as u64).to_le_bytes());
        h[16..18].copy_from_slice(&((pos % PAGE_TOKENS) as u16).to_le_bytes());
        h[24..].copy_from_slice(&((len - HEADER) as u64).to_le_bytes());
        h
    }
}

pub(crate) trait Target {
    fn prepare_restore(&mut self, pos: usize) -> Result<(), String>;
    fn stream(&self) -> Result<&CudaStream, String>;
    fn publish(&mut self, tokens: Vec<u32>);
    fn reset(&mut self);
}
impl Target for Qwen3MoeEngine {
    fn prepare_restore(&mut self, pos: usize) -> Result<(), String> {
        self.ctx().set_current().map_err(text)?;
        self.ensure_kv(pos)?;
        // Mutable scatter uses synchronous copies on the default stream.
        self.v2_stream().synchronize().map_err(text)
    }
    fn stream(&self) -> Result<&CudaStream, String> {
        self.ctx().set_current().map_err(text)?;
        Ok(self.v2_stream())
    }
    fn publish(&mut self, tokens: Vec<u32>) {
        self.adopt_v2(tokens)
    }
    fn reset(&mut self) {
        let _ = self.reset_caches();
    }
}
struct Pending {
    tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pages: Vec<bool>,
    mutable: bool,
}

// Looking up a prefix, polling completions and restoring a tail-only
// checkpoint require no registered host memory.
enum Staging {
    Empty,
    Ready(RegisteredStagingBuffer),
    InFlight,
}

enum Transfer {
    Device(RefCell<Staging>),
    #[cfg(test)]
    Host(RefCell<Vec<u8>>),
}

/// The engine and optional drafter stay exclusively borrowed for the lifetime
/// of the addresses in the region list.
pub struct ContiguousAdapter<'a, E> {
    engine: &'a mut E,
    _drafter: Option<&'a mut DsparkEngine>,
    regions: Regions,
    spec: BareCompatSpec,
    row: usize,
    meta: PageMetaTable,
    transfer: Transfer,
    tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pending: Option<Pending>,
}
pub type Qwen3MoeHybridAdapter<'a> = ContiguousAdapter<'a, Qwen3MoeEngine>;

impl<'a> Qwen3MoeHybridAdapter<'a> {
    pub fn new(
        engine: &'a mut Qwen3MoeEngine,
        id: &Qwen3MoeCompatIdentity,
    ) -> Result<Self, String> {
        let spec = Qwen3MoeV2Layout::from_engine(engine).compat_spec(id)?;
        let tokens = engine.committed_tokens().to_vec();
        if tokens.len() != engine.pos {
            return Err("uncommitted Qwen3 position".into());
        }
        let regions = Regions {
            magic: *b"Q3MM",
            ring_planes: 0,
            capacity: engine.max_seq_len,
            planes: engine.v2_planes().collect(),
            fixed: vec![(engine.v2_logits_ptr(), engine.config().vocab_size * 4)],
            draft: vec![],
        };
        Self::device(engine, None, spec, regions, tokens)
    }
}

pub fn invalidate_from_pos(meta: &mut PageMetaTable, pos: usize) {
    for slot in pos / PAGE_TOKENS..meta.len() {
        meta.bump_slot(slot as u32).expect("existing page slot");
    }
}

impl<E> ContiguousAdapter<'_, E> {
    pub fn with_page_meta(mut self, meta: PageMetaTable) -> Result<Self, String> {
        if meta.len() != self.meta.len() {
            return Err("wrong page table capacity".into());
        }
        self.meta = meta;
        Ok(self)
    }
    pub fn into_page_meta(self) -> PageMetaTable {
        self.meta
    }
    pub fn invalidate_from_pos(&mut self, pos: usize) {
        invalidate_from_pos(&mut self.meta, pos)
    }
    pub fn invalidate_all(&mut self) {
        self.meta.reset_all()
    }
    pub fn set_sampler(&mut self, sampler: Option<SamplerWire>) {
        self.sampler = sampler
    }
    fn pos(&self) -> usize {
        self.pending
            .as_ref()
            .map_or(self.tokens.len(), |p| p.tokens.len())
    }
    fn page_regions(&self, page: usize) -> impl Iterator<Item = (u64, usize)> + '_ {
        let n = self.row * PAGE_TOKENS;
        self.regions
            .planes
            .iter()
            .map(move |&ptr| (ptr + (page * n) as u64, n))
    }
}
#[allow(private_bounds)]
impl<'a, E: Target> ContiguousAdapter<'a, E> {
    pub(crate) fn device(
        engine: &'a mut E,
        drafter: Option<&'a mut DsparkEngine>,
        spec: BareCompatSpec,
        regions: Regions,
        tokens: Vec<u32>,
    ) -> Result<Self, String> {
        engine.stream()?.synchronize().map_err(text)?;

        Self::build(
            engine,
            drafter,
            spec,
            regions,
            tokens,
            Transfer::Device(RefCell::new(Staging::Empty)),
        )
    }
    fn build(
        engine: &'a mut E,
        drafter: Option<&'a mut DsparkEngine>,
        spec: BareCompatSpec,
        regions: Regions,
        tokens: Vec<u32>,
        transfer: Transfer,
    ) -> Result<Self, String> {
        let row = spec.num_kv_heads as usize * spec.head_dim_k as usize * 2;
        let cap = regions.capacity;
        if regions.planes.len() != 2 * spec.num_global_layers as usize
            || tokens.len() > cap
            || cap == 0
        {
            return Err("invalid plane geometry".into());
        }
        let mut bound = HEADER;
        for (n, count) in regions
            .fixed
            .iter()
            .map(|&(_, n)| (n, 1))
            .chain(regions.draft.iter().map(|&(_, n)| (n, cap)))
            .chain(regions.planes.iter().map(|_| (row, cap)))
        {
            bound = bound
                .checked_add(product(&[n, count])?)
                .ok_or("state length overflow")?;
        }
        Ok(Self {
            engine,
            _drafter: drafter,
            spec,
            regions,
            row,
            transfer,
            tokens,
            meta: PageMetaTable::new(cap.div_ceil(PAGE_TOKENS)),
            sampler: None,
            pending: None,
        })
    }
    // Drain even after a partially queued page. If synchronization fails,
    // the driver may still be using the staging allocation.
    fn transfer_page(
        &self,
        page: usize,
        upload: Option<&[u8]>,
        download: Option<&mut [u8]>,
    ) -> Result<(), String> {
        match &self.transfer {
            Transfer::Device(slot) => {
                let stream = self.engine.stream()?;
                let mut slot = slot.borrow_mut();
                if matches!(*slot, Staging::Empty) {
                    *slot = Staging::Ready(
                        RegisteredStagingBuffer::new(self.spec.stored_page_bytes as usize)
                            .map_err(text)?,
                    );
                }
                let Staging::Ready(buffer) = std::mem::replace(&mut *slot, Staging::InFlight)
                else {
                    return Err("page transfer failed previously".into());
                };
                let mut buffer = ManuallyDrop::new(buffer);
                let raw = self.spec.raw_page_bytes as usize;
                if let Some(src) = upload {
                    buffer.as_mut_slice()[..raw].copy_from_slice(&src[..raw]);
                }
                let mut host = buffer.device_ptr();
                let queued = self.page_regions(page).try_for_each(|(device, n)| {
                    let (dst, src) = if upload.is_some() {
                        (device, host)
                    } else {
                        (host, device)
                    };
                    host += n as u64;
                    copy_device_async(dst, src, n, stream).map_err(text)
                });
                stream.synchronize().map_err(text)?;
                let buffer = ManuallyDrop::into_inner(buffer);
                queued?;
                if let Some(dst) = download {
                    dst[..raw].copy_from_slice(&buffer.as_slice()[..raw]);
                }
                *slot = Staging::Ready(buffer);
            }
            #[cfg(test)]
            Transfer::Host(bytes) => {
                if let Some(src) = upload {
                    host_upload(
                        &mut bytes.borrow_mut(),
                        src,
                        self.page_regions(page).collect(),
                    );
                    return Ok(());
                }
                let bytes = bytes.borrow();
                let mut dst = download.expect("CPU gather");
                for (offset, n) in self.page_regions(page) {
                    dst[..n].copy_from_slice(&bytes[offset as usize..][..n]);
                    dst = &mut dst[n..];
                }
            }
        }
        Ok(())
    }
    fn check(&self, page: usize, id: ScopedPageId, n: usize) -> Result<(), String> {
        if self.scoped_page_id(page)? != id || n != self.spec.stored_page_bytes as usize {
            return Err("stale page or wrong page length".into());
        }
        Ok(())
    }
}
impl<E: Target> HybridPageSource for ContiguousAdapter<'_, E> {
    fn compat_spec(&self) -> BareCompatSpec {
        self.spec.clone()
    }
    fn committed_tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn full_page_count(&self) -> usize {
        self.pos() / PAGE_TOKENS
    }
    fn tail_kv_tokens(&self) -> u16 {
        (self.pos() % PAGE_TOKENS) as u16
    }
    fn scoped_page_id(&self, page: usize) -> Result<ScopedPageId, String> {
        if page >= self.full_page_count() {
            return Err("page outside committed prefix".into());
        }
        self.meta.current_id(page as u32).map_err(text)
    }
    fn page_meta_table(&self) -> &PageMetaTable {
        &self.meta
    }
    fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
        &mut self.meta
    }
    fn export_sampler(&self) -> Option<SamplerWire> {
        self.sampler.clone()
    }
    fn gather_full_page(
        &self,
        page: usize,
        id: ScopedPageId,
        dst: &mut [u8],
    ) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("restore in progress".into());
        }
        self.check(page, id, dst.len())?;
        dst[self.spec.raw_page_bytes as usize..].fill(0);
        self.transfer_page(page, None, Some(dst))
    }
    fn mutable_state_bytes(&self) -> usize {
        HEADER
            + self
                .regions
                .mutable(self.row, self.pos())
                .iter()
                .map(|r| r.2)
                .sum::<usize>()
    }
    fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
        if self.pending.is_some() || dst.len() != self.mutable_state_bytes() {
            return Err("invalid mutable gather".into());
        }
        dst[..HEADER].copy_from_slice(&self.regions.header(self.pos(), self.mutable_state_bytes()));
        let mut dst = &mut dst[HEADER..];
        let spans = self.regions.mutable(self.row, self.pos());
        match &self.transfer {
            Transfer::Device(_) => {
                self.engine.stream()?.synchronize().map_err(text)?;
                for (ptr, n, wire) in spans {
                    copy_from_device_sync(&mut dst[..n], ptr).map_err(text)?;
                    dst[n..wire].fill(0);
                    dst = &mut dst[wire..];
                }
            }
            #[cfg(test)]
            Transfer::Host(bytes) => {
                let bytes = bytes.borrow();
                for (ptr, n, wire) in spans {
                    dst[..n].copy_from_slice(&bytes[ptr as usize..][..n]);
                    dst[n..wire].fill(0);
                    dst = &mut dst[wire..];
                }
            }
        }
        Ok(())
    }
    fn begin_restore(
        &mut self,
        tokens: &[u32],
        pages: usize,
        tail: u16,
        sampler: Option<&SamplerWire>,
    ) -> Result<Vec<ScopedPageId>, String> {
        let pos = tokens.len();
        if self.pending.is_some()
            || pos == 0
            || pos > self.regions.capacity
            || pos / PAGE_TOKENS != pages
            || pos % PAGE_TOKENS != tail as usize
        {
            return Err("invalid restore shape".into());
        }
        // A denied commit leaves the old prefix and page identities intact.
        self.engine.prepare_restore(pos)?;
        self.engine.publish(Vec::new());
        self.tokens.clear();
        self.sampler = None;
        self.invalidate_all();
        self.pending = Some(Pending {
            tokens: tokens.to_vec(),
            sampler: sampler.cloned(),
            pages: vec![false; pages],
            mutable: false,
        });
        (0..pages).map(|p| self.scoped_page_id(p)).collect()
    }
    fn scatter_full_page(
        &mut self,
        page: usize,
        id: ScopedPageId,
        src: &[u8],
    ) -> Result<(), String> {
        self.check(page, id, src.len())?;
        if self.pending.as_ref().is_none_or(|p| p.pages[page])
            || src[self.spec.raw_page_bytes as usize..]
                .iter()
                .any(|&v| v != 0)
        {
            return Err("unexpected or malformed page".into());
        }
        self.transfer_page(page, Some(src), None)?;
        self.pending.as_mut().unwrap().pages[page] = true;
        Ok(())
    }
    fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String> {
        if self.pending.as_ref().is_none_or(|p| p.mutable)
            || src.len() != self.mutable_state_bytes()
            || src[..HEADER] != self.regions.header(self.pos(), src.len())
        {
            return Err("invalid mutable header or payload size".into());
        }
        let spans = self.regions.mutable(self.row, self.pos());
        let mut payload = &src[HEADER..];
        match &mut self.transfer {
            Transfer::Device(_) => {
                self.engine.stream()?;
                for (ptr, n, wire) in spans {
                    copy_to_device_sync(ptr, &payload[..n]).map_err(text)?;
                    payload = &payload[wire..];
                }
            }
            #[cfg(test)]
            Transfer::Host(bytes) => {
                for (ptr, n, wire) in spans {
                    bytes.get_mut()[ptr as usize..][..n].copy_from_slice(&payload[..n]);
                    payload = &payload[wire..];
                }
            }
        }
        self.pending.as_mut().unwrap().mutable = true;
        Ok(())
    }
    fn finish_restore(&mut self) -> Result<(), String> {
        if self
            .pending
            .as_ref()
            .is_none_or(|p| !p.mutable || p.pages.contains(&false))
        {
            return Err("incomplete restore".into());
        }
        let p = self.pending.take().unwrap();
        self.engine.publish(p.tokens.clone());
        self.tokens = p.tokens;
        self.sampler = p.sampler;
        Ok(())
    }
    fn abort_and_invalidate(&mut self) {
        self.engine.reset();
        self.invalidate_all();
        self.tokens.clear();
        self.pending = None;
        self.sampler = None;
    }
}
#[cfg(test)]
fn host_upload(bytes: &mut [u8], mut src: &[u8], spans: Vec<(u64, usize)>) {
    for (ptr, n) in spans {
        bytes[ptr as usize..][..n].copy_from_slice(&src[..n]);
        src = &src[n..];
    }
}
#[cfg(test)]
pub(crate) mod fixture {
    use super::*;
    use crate::prefix_cache::ssd_cache::{
        format::GuaranteeTier,
        v2_store::{V2Selector, V2Store},
    };
    use std::path::PathBuf;
    pub fn identity() -> Qwen3MoeCompatIdentity {
        Qwen3MoeCompatIdentity {
            model_fingerprint: [1; 16],
            adapter_fp: [0; 16],
            drafter_fp: [0; 16],
            quant_flags: 0,
            exec_mode: ExecModeWire::Exact,
            sm_arch_code: 0,
        }
    }
    struct Cpu(Vec<u32>, Option<usize>, bool);
    impl Target for Cpu {
        fn prepare_restore(&mut self, pos: usize) -> Result<(), String> {
            if self.2 {
                return Err("denied".into());
            }
            self.1 = Some(pos);
            Ok(())
        }
        fn stream(&self) -> Result<&CudaStream, String> {
            panic!("CPU fixture must not call CUDA")
        }
        fn publish(&mut self, tokens: Vec<u32>) {
            self.0 = tokens;
        }
        fn reset(&mut self) {
            self.0.clear();
        }
    }

    pub fn mutable(spec: BareCompatSpec, regions: Regions, expected: usize) {
        let magic = regions.magic;
        let mut cpu = Cpu(vec![], None, false);
        let mut a = ContiguousAdapter::build(
            &mut cpu,
            None,
            spec,
            regions,
            vec![4; 67],
            Transfer::Host(RefCell::new((0..65536).map(|i| (i % 251) as u8).collect())),
        )
        .unwrap();
        let mut bytes = vec![0; a.mutable_state_bytes()];
        assert_eq!(bytes.len(), expected);
        a.gather_mutable_state(&mut bytes).unwrap();
        assert_eq!(bytes[..4], magic);
        assert_eq!(bytes[4..8], 1u32.to_le_bytes());
        assert_eq!(bytes[8..16], 67u64.to_le_bytes());
        assert_eq!(bytes[16..24], 3u64.to_le_bytes());
        assert_eq!(bytes[24..32], ((expected - 32) as u64).to_le_bytes());
        assert_eq!(bytes[32..48], (0u8..16).collect::<Vec<_>>());
        assert!(a.begin_restore(&[1; 67], 0, 3, None).is_err());
        assert!(a.begin_restore(&[1; 67], 1, 2, None).is_err());
        assert!(a.begin_restore(&[1; 193], 3, 1, None).is_err());
        let old = a.scoped_page_id(0).unwrap();
        let mut page = vec![0xff; a.spec.stored_page_bytes as usize];
        a.gather_full_page(0, old, &mut page).unwrap();
        assert!(page[a.spec.raw_page_bytes as usize..]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(a.engine.1, None);
        a.engine.2 = true;
        assert!(a.begin_restore(&[1; 67], 1, 3, None).is_err());
        assert_eq!(a.committed_tokens(), &[4; 67]);
        assert_eq!(a.scoped_page_id(0).unwrap(), old);
        a.engine.2 = false;
        let ids = a.begin_restore(&[1; 67], 1, 3, None).unwrap();
        assert_eq!(a.engine.1, Some(67));
        assert!(a.scatter_full_page(0, old, &page).is_err());
        assert!(a.finish_restore().is_err());
        if let Transfer::Host(memory) = &mut a.transfer {
            memory.get_mut().fill(0);
        }
        a.scatter_full_page(0, ids[0], &page).unwrap();
        for at in 0..HEADER {
            bytes[at] ^= 1;
            assert!(a.scatter_mutable_state(&bytes).is_err());
            bytes[at] ^= 1;
        }
        assert!(a.scatter_mutable_state(&bytes[1..]).is_err());
        a.scatter_mutable_state(&bytes).unwrap();
        a.finish_restore().unwrap();
        let mut actual = vec![0; bytes.len()];
        a.gather_mutable_state(&mut actual).unwrap();
        assert_eq!(bytes, actual);
        a.abort_and_invalidate();
        assert!(a.committed_tokens().is_empty());
        assert!(cpu.0.is_empty());
    }

    pub fn lifecycle(spec: BareCompatSpec, regions: Regions) {
        let mut cpu = Cpu(vec![], None, false);
        let mut a = ContiguousAdapter::build(
            &mut cpu,
            None,
            spec,
            regions,
            vec![1; 67],
            Transfer::Host(RefCell::new((0..65536).map(|i| (i % 251) as u8).collect())),
        )
        .unwrap();
        let dir = scratch();
        let mut store = V2Store::open(&dir).unwrap();
        let tier = GuaranteeTier::KvRestore;
        let one = store.save_pinned(&mut a, None, Some("one"), tier).unwrap();
        assert_eq!(one.written_pages, 1);
        a.invalidate_from_pos(67);
        a.tokens.resize(131, 2);
        let two = store
            .save_pinned(&mut a, Some(one.ckpt_id), Some("two"), tier)
            .unwrap();
        assert_eq!((two.reused_pages, two.written_pages), (1, 1));
        let mut expected = vec![0; a.mutable_state_bytes()];
        a.gather_mutable_state(&mut expected).unwrap();
        let mut page = vec![0; a.spec.stored_page_bytes as usize];
        a.gather_full_page(1, a.scoped_page_id(1).unwrap(), &mut page)
            .unwrap();
        drop(store);
        a.abort_and_invalidate();
        if let Transfer::Host(memory) = &mut a.transfer {
            memory.get_mut().fill(0);
        }
        let mut store = V2Store::open(&dir).unwrap();
        let key = V2Selector::Tag("two");
        assert_eq!(store.verify(key).unwrap().verified_pages, 2);
        let report = store.restore_by_selector(key, &mut a, tier, false).unwrap();
        assert_eq!(report.restored_tokens, 131);
        assert_eq!(a.committed_tokens(), report.committed_tokens);
        let mut actual = vec![0; expected.len()];
        a.gather_mutable_state(&mut actual).unwrap();
        assert_eq!(actual, expected);
        let mut restored = vec![0; page.len()];
        a.gather_full_page(1, a.scoped_page_id(1).unwrap(), &mut restored)
            .unwrap();
        assert_eq!(page, restored);
        a.invalidate_from_pos(64);
        let three = store.save(&mut a, None, None, tier).unwrap();
        assert_eq!((three.reused_pages, three.written_pages), (1, 1));
        a.invalidate_all();
        assert_eq!(
            store.save(&mut a, None, None, tier).unwrap().written_pages,
            2
        );
        // Complete the asynchronous write after invalidating one slot. Its
        // stale completion must not install backing on the replacement page.
        a.invalidate_all();
        a.tokens.resize(135, 3);
        let mut prompt = a.tokens.clone();
        prompt.push(4);
        assert!(store.enqueue_lru_spill(&a).unwrap());
        a.invalidate_from_pos(64);
        assert_eq!(store.finish_lru_spills(&mut a).unwrap(), 1);
        assert_eq!(store.stats().spills_dropped_stale, 1);
        let hit = store
            .best_prefix_match(&prompt, &a.spec, tier, false)
            .unwrap();
        assert_eq!(hit.matched_tokens, 135);
        a.abort_and_invalidate();
        let report = store
            .restore_lru(hit.lru_id.unwrap(), &mut a, tier, false)
            .unwrap();
        assert_eq!(report.committed_tokens, prompt[..135]);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }
    fn scratch() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bare-loop-v2-{}-{:?}-{}",
            std::process::id(),
            std::thread::current().id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        dir
    }
    pub fn gpu_roundtrip(source: &mut dyn HybridPageSource) {
        let dir = scratch();
        let mut store = V2Store::open(&dir).unwrap();
        let tier = GuaranteeTier::KvRestore;
        let saved = store.save(source, None, None, tier).unwrap();
        let mut state = vec![0; source.mutable_state_bytes()];
        source.gather_mutable_state(&mut state).unwrap();
        let mut page = vec![0; source.compat_spec().stored_page_bytes as usize];
        source
            .gather_full_page(0, source.scoped_page_id(0).unwrap(), &mut page)
            .unwrap();
        source.abort_and_invalidate();
        store
            .restore_by_selector(V2Selector::Id(saved.ckpt_id), source, tier, false)
            .unwrap();
        let mut actual = vec![0; state.len()];
        source.gather_mutable_state(&mut actual).unwrap();
        assert_eq!(actual, state);
        let mut restored = vec![0; page.len()];
        source
            .gather_full_page(0, source.scoped_page_id(0).unwrap(), &mut restored)
            .unwrap();
        assert_eq!(page, restored);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn layout() -> Qwen3MoeV2Layout {
        Qwen3MoeV2Layout {
            vocab_size: 4,
            num_hidden_layers: 2,
            num_kv_heads: 1,
            head_dim: 4,
        }
    }
    fn regions() -> Regions {
        Regions {
            capacity: 192,
            planes: vec![2048, 4096, 6144, 8192],
            magic: *b"Q3MM",
            ring_planes: 0,
            fixed: vec![(0, 16)],
            draft: vec![],
        }
    }
    #[test]
    fn layout_and_compatibility() {
        let mut l = layout();
        let mut id = fixture::identity();
        let spec = l.compat_spec(&id).unwrap();
        assert_eq!(spec.arch_kind, ArchKind::Qwen3Moe);
        assert_eq!((spec.raw_page_bytes, spec.stored_page_bytes), (2048, 4096));
        assert_eq!(spec, l.compat_spec(&id).unwrap());
        l.vocab_size += 1;
        assert_ne!(spec.layout_sha256, l.sha256());
        id.quant_flags = quant_flags::FP8_DENSE;
        assert_ne!(spec, layout().compat_spec(&id).unwrap());
        l.num_hidden_layers = usize::MAX;
        assert!(l.compat_spec(&id).is_err());
    }
    #[test]
    fn mutable_roundtrip_tamper_and_restore_shape() {
        fixture::mutable(
            layout().compat_spec(&fixture::identity()).unwrap(),
            regions(),
            32 + 16 + 4 * 3 * 8,
        );
    }
    #[test]
    fn incremental_store_lifecycle() {
        fixture::lifecycle(
            layout().compat_spec(&fixture::identity()).unwrap(),
            regions(),
        );
    }
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn gpu_roundtrip() {
        use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
        let path = std::path::PathBuf::from(std::env::var("BARE_QWEN3_MODEL_DIR").unwrap());
        let ctx = bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let mut e = Qwen3MoeEngine::load(
            &path,
            ctx,
            &MemoryGuard::new(MemoryGuardConfig::default()),
            256,
        )
        .unwrap();
        e.set_exact_prefill(true);
        e.prefill(&[1; 67]).unwrap();
        let mut source = Qwen3MoeHybridAdapter::new(&mut e, &fixture::identity()).unwrap();
        fixture::gpu_roundtrip(&mut source);
    }
}
