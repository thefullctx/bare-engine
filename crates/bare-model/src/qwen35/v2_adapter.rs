//! Qwen3.5/3.8 dense hybrid side of the `.bssd` v2 cache. Full pages of the attention KV move
//! one at a time through a single page-sized staging buffer. The boundary logits, the recurrent
//! state, the partial last page and the drafter's state travel as one mutable-state payload.
//!
//! The KV planes hold calibrated FP8 E4M3 rows, one byte per channel. They are contiguous, so a
//! logical page is also its slot in the [`PageMetaTable`]. The table lives in the adapter, which
//! borrows the engine: carry it across turns with [`Qwen35HybridAdapter::into_page_meta`] and
//! [`Qwen35HybridAdapter::with_page_meta`] to keep saves incremental.
//!
//! Sampled turns do not maintain the state of an MTP or DFlash2 drafter. Such a turn is saved
//! as target-only state, which has its own [`BareCompatSpec`].

use std::cell::RefCell;
use std::mem::ManuallyDrop;

use bare_cuda::ffi::memory::RegisteredStagingBuffer;
use bare_cuda::{copy_device_async, copy_from_device_sync, copy_to_device_sync, CudaStream};
use sha2::{Digest, Sha256};

use super::config::{
    CONV_CHANNELS, CONV_TAPS, HEAD_DIM, HIDDEN, KV_HEADS, LAYERS, LINEAR_KEY_DIM, LINEAR_VALUE_DIM,
    LINEAR_VALUE_HEADS, VOCAB,
};
use super::engine::{DraftRows, Qwen35Engine};
use crate::prefix_cache::ssd_cache::format::{
    quant_flags, ArchKind, BareCompatSpec, ExecModeWire, FormatError, KvFormat, LeReader, LeWriter,
    SamplerWire, PAGE_ALIGN,
};
use crate::prefix_cache::ssd_cache::page_state::{PageMetaTable, ScopedPageId};
use crate::BareModelEngine;

pub use crate::prefix_cache::ssd_cache::v2_store::HybridPageSource;

pub const QWEN35_V2_PAGE_TOKENS: usize = 64;
pub const QWEN35_MUTABLE_STATE_MAGIC: &[u8; 4] = b"Q35M";
/// Bump whenever the mutable-state encoding or the page byte order changes.
pub const QWEN35_MUTABLE_STATE_VERSION: u32 = 1;
/// ```text
/// 0   [u8; 4] magic "Q35M"       16  u16  tail_kv_tokens
/// 4   u32     version            18  [u8; 6] reserved
/// 8   u64     pos                24  u64  bytes after this header
/// ```
pub const QWEN35_MUTABLE_STATE_HEADER_BYTES: usize = 32;
const LAYOUT_DOMAIN: &[u8] = b"BARE-QWEN35-BSSD-V2-LAYOUT\0";

// State bytes are copied to and from the device unchanged.
const _: () = assert!(cfg!(target_endian = "little"));

fn text(error: impl ToString) -> String {
    error.to_string()
}

fn product(factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |size, &n| size.checked_mul(n))
        .ok_or_else(|| "Qwen35 v2 state size overflow".into())
}

fn expect_eq<T: PartialEq + std::fmt::Display>(what: &str, got: T, want: T) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("Qwen35 v2 {what}: got {got}, expected {want}"))
    }
}

/// Drafter state that travels with a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35DraftLayout {
    /// One BF16 hidden row, then E4M3 K and V rows for every token but the first.
    Mtp { hidden_bytes: usize, row_bytes: usize },
    /// K and V of each context ring.
    Dflash2 { layers: usize, ring_rows: usize, row_bytes: usize },
}

/// State dimensions, free of device pointers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen35V2Layout {
    pub vocab_size: usize,
    pub num_full_layers: usize,
    pub num_linear_layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub conv_channels: usize,
    /// Samples of convolution history.
    pub conv_rows: usize,
    pub ssm_heads: usize,
    pub ssm_key_dim: usize,
    pub ssm_value_dim: usize,
    pub page_size: usize,
    /// `None` for target-only state.
    pub drafter: Option<Qwen35DraftLayout>,
}

impl Qwen35V2Layout {
    /// The layout of target-only state, or with `draft`, of state that includes the drafter's.
    /// `None` if `draft` asks for a drafter that is not loaded or keeps no state.
    pub fn from_engine(engine: &Qwen35Engine, draft: bool) -> Option<Self> {
        let drafter = match draft.then(|| engine.draft_rows()) {
            Some(rows) => Some(match rows? {
                DraftRows::Mtp => Qwen35DraftLayout::Mtp {
                    hidden_bytes: HIDDEN * 2,
                    row_bytes: KV_HEADS * HEAD_DIM,
                },
                DraftRows::Dflash2 { layers, ring_rows, row_bytes } => {
                    Qwen35DraftLayout::Dflash2 { layers, ring_rows, row_bytes }
                }
            }),
            None => None,
        };
        let full = engine.full_layers();
        Some(Self {
            vocab_size: VOCAB,
            num_full_layers: full,
            num_linear_layers: LAYERS - full,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            conv_channels: CONV_CHANNELS,
            conv_rows: CONV_TAPS - 1,
            ssm_heads: LINEAR_VALUE_HEADS,
            ssm_key_dim: LINEAR_KEY_DIM,
            ssm_value_dim: LINEAR_VALUE_DIM,
            page_size: QWEN35_V2_PAGE_TOKENS,
            drafter,
        })
    }

    /// Bytes of one token's K row (or V row) in one full-attention layer.
    pub fn kv_row_bytes(&self) -> Result<usize, String> {
        product(&[self.kv_heads, self.head_dim])
    }

    fn tail_kv_tokens(&self, pos: usize) -> Result<u16, String> {
        let tail = pos.checked_rem(self.page_size).ok_or("Qwen35 v2 page size is zero")?;
        u16::try_from(tail).map_err(|_| "Qwen35 v2 page size is too large".into())
    }

    /// Bytes of every mutable region at `pos` in wire order: logits, convolution histories,
    /// recurrent matrices, tail K and V of each full layer, then the drafter's regions.
    fn regions(&self, pos: usize) -> Result<Vec<usize>, String> {
        let mut out = vec![
            product(&[self.vocab_size, 4])?,
            product(&[self.num_linear_layers, self.conv_rows, self.conv_channels, 2])?,
            product(&[
                self.num_linear_layers,
                self.ssm_heads,
                self.ssm_key_dim,
                self.ssm_value_dim,
                4,
            ])?,
        ];
        let tail = product(&[self.tail_kv_tokens(pos)?.into(), self.kv_row_bytes()?])?;
        out.extend(std::iter::repeat_n(tail, 2 * self.num_full_layers));
        match self.drafter {
            Some(Qwen35DraftLayout::Mtp { hidden_bytes, row_bytes }) => {
                let kv = product(&[pos.saturating_sub(1), row_bytes])?;
                out.extend([hidden_bytes, kv, kv]);
            }
            Some(Qwen35DraftLayout::Dflash2 { layers, ring_rows, row_bytes }) => {
                let ring = product(&[pos.min(ring_rows), row_bytes])?;
                out.extend(std::iter::repeat_n(ring, 2 * layers));
            }
            None => {}
        }
        Ok(out)
    }

    pub fn sha256(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(LAYOUT_DOMAIN);
        hash.update(QWEN35_MUTABLE_STATE_VERSION.to_le_bytes());
        let drafter = match self.drafter {
            None => [0; 4],
            Some(Qwen35DraftLayout::Mtp { hidden_bytes, row_bytes }) => [1, hidden_bytes, row_bytes, 0],
            Some(Qwen35DraftLayout::Dflash2 { layers, ring_rows, row_bytes }) => {
                [2, layers, ring_rows, row_bytes]
            }
        };
        for n in [
            self.vocab_size,
            self.num_full_layers,
            self.num_linear_layers,
            self.kv_heads,
            self.head_dim,
            self.conv_channels,
            self.conv_rows,
            self.ssm_heads,
            self.ssm_key_dim,
            self.ssm_value_dim,
            self.page_size,
        ]
        .into_iter()
        .chain(drafter)
        {
            hash.update((n as u64).to_le_bytes());
        }
        hash.finalize().into()
    }
}

/// Unpadded bytes of one page: K then V for each full-attention layer.
pub fn qwen35_raw_page_bytes(layout: &Qwen35V2Layout) -> Result<u32, String> {
    let bytes = product(&[layout.num_full_layers, 2, layout.page_size, layout.kv_row_bytes()?])?;
    u32::try_from(bytes).map_err(|_| "Qwen35 v2 page does not fit in u32".into())
}

/// Size of the adapter's only staging buffer, which is one stored page.
pub fn qwen35_staging_bytes(layout: &Qwen35V2Layout) -> Result<usize, String> {
    qwen35_raw_page_bytes(layout)?
        .checked_next_multiple_of(PAGE_ALIGN as u32)
        .map(|bytes| bytes as usize)
        .ok_or_else(|| "Qwen35 v2 stored page does not fit in u32".into())
}

/// Compatibility inputs that the state layout cannot supply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen35CompatIdentity {
    pub exec_mode: ExecModeWire,
    /// [`quant_flags`] bits. `HAS_DRAFTER` must agree with the layout.
    pub quant_flags: u32,
    pub sm_arch_code: u32,
    pub model_fingerprint: [u8; 16],
    pub adapter_fp: [u8; 16],
    /// Of the drafter whose state is stored. All zeros for target-only state.
    pub drafter_fp: [u8; 16],
    pub runtime_build_sha256: [u8; 32],
}

impl Qwen35CompatIdentity {
    /// The identity of target-only state. Drafters are lossless, so it does not matter which
    /// one was loaded.
    pub fn target_only(&self) -> Self {
        Self {
            quant_flags: self.quant_flags & !quant_flags::HAS_DRAFTER,
            drafter_fp: [0; 16],
            ..self.clone()
        }
    }
}

/// Fails if `identity` and `layout` disagree on whether there is drafter state.
pub fn qwen35_compat_spec(
    layout: &Qwen35V2Layout,
    identity: &Qwen35CompatIdentity,
) -> Result<BareCompatSpec, String> {
    let drafter = layout.drafter.is_some();
    expect_eq("HAS_DRAFTER flag", identity.quant_flags & quant_flags::HAS_DRAFTER != 0, drafter)?;
    expect_eq("drafter fingerprint", identity.drafter_fp != [0; 16], drafter)?;
    let narrow = |name: &str, n: usize| {
        u16::try_from(n).map_err(|_| format!("Qwen35 v2 {name} {n} does not fit in u16"))
    };
    let head_dim = narrow("head_dim", layout.head_dim)?;
    let spec = BareCompatSpec {
        arch_kind: ArchKind::Qwen35,
        kv_format: KvFormat::Fp8E4m3,
        exec_mode: identity.exec_mode,
        quant_flags: identity.quant_flags,
        num_global_layers: narrow("num_full_layers", layout.num_full_layers)?,
        num_kv_heads: narrow("kv_heads", layout.kv_heads)?,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        page_tokens: narrow("page_size", layout.page_size)?,
        raw_page_bytes: qwen35_raw_page_bytes(layout)?,
        stored_page_bytes: qwen35_staging_bytes(layout)? as u32,
        sm_arch_code: identity.sm_arch_code,
        model_fingerprint: identity.model_fingerprint,
        adapter_fp: identity.adapter_fp,
        drafter_fp: identity.drafter_fp,
        layout_sha256: layout.sha256(),
        runtime_build_sha256: identity.runtime_build_sha256,
    };
    spec.validate().map_err(text)?;
    Ok(spec)
}

/// The spec that `engine` saves and restores under, with or without its drafter's state.
/// `None` if `draft` asks for state that no loaded drafter keeps.
pub fn qwen35_engine_spec(
    engine: &Qwen35Engine,
    identity: &Qwen35CompatIdentity,
    draft: bool,
) -> Result<Option<BareCompatSpec>, String> {
    let Some(layout) = Qwen35V2Layout::from_engine(engine, draft) else { return Ok(None) };
    let identity = if draft { identity.clone() } else { identity.target_only() };
    qwen35_compat_spec(&layout, &identity).map(Some)
}

/// Encoded size, header included.
pub fn qwen35_mutable_state_bytes(layout: &Qwen35V2Layout, pos: usize) -> Result<usize, String> {
    layout
        .regions(pos)?
        .iter()
        .try_fold(QWEN35_MUTABLE_STATE_HEADER_BYTES, |sum, &n| sum.checked_add(n))
        .ok_or_else(|| "Qwen35 v2 state size overflow".into())
}

/// Encodes the state at `pos` into `dst`, which must be exactly [`qwen35_mutable_state_bytes`]
/// long. `fill` writes each region, given its index in wire order. It gets no empty regions.
pub fn pack_qwen35_mutable_state(
    layout: &Qwen35V2Layout,
    pos: usize,
    dst: &mut [u8],
    mut fill: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
) -> Result<(), String> {
    let total = qwen35_mutable_state_bytes(layout, pos)?;
    expect_eq("mutable state buffer bytes", dst.len(), total)?;
    let mut w = LeWriter::with_capacity(QWEN35_MUTABLE_STATE_HEADER_BYTES);
    w.bytes(QWEN35_MUTABLE_STATE_MAGIC);
    w.u32(QWEN35_MUTABLE_STATE_VERSION);
    w.u64(pos as u64);
    w.u16(layout.tail_kv_tokens(pos)?);
    w.zero_to(24);
    w.u64((total - QWEN35_MUTABLE_STATE_HEADER_BYTES) as u64);
    let (header, mut rest) = dst.split_at_mut(QWEN35_MUTABLE_STATE_HEADER_BYTES);
    header.copy_from_slice(&w.into_vec());
    for (i, n) in layout.regions(pos)?.into_iter().enumerate() {
        let (region, tail) = rest.split_at_mut(n);
        if n > 0 {
            fill(i, region)?;
        }
        rest = tail;
    }
    Ok(())
}

/// The regions of a payload saved at `expected_pos`, in wire order. Anything but an exact
/// match is an error.
pub fn unpack_qwen35_mutable_state<'a>(
    layout: &Qwen35V2Layout,
    expected_pos: usize,
    src: &'a [u8],
) -> Result<Vec<&'a [u8]>, String> {
    let wire = |e: FormatError| format!("Qwen35 v2 mutable state: {e}");
    let payload = qwen35_mutable_state_bytes(layout, expected_pos)? - QWEN35_MUTABLE_STATE_HEADER_BYTES;
    let mut r = LeReader::new(src);
    if r.bytes(4).map_err(wire)? != QWEN35_MUTABLE_STATE_MAGIC {
        return Err("Qwen35 v2 mutable state: bad magic".into());
    }
    let version = r.u32().map_err(wire)?;
    expect_eq("mutable state version", version, QWEN35_MUTABLE_STATE_VERSION)?;
    expect_eq("mutable state pos", r.u64().map_err(wire)?, expected_pos as u64)?;
    let tail = layout.tail_kv_tokens(expected_pos)?;
    expect_eq("mutable state tail_kv_tokens", r.u16().map_err(wire)?, tail)?;
    r.zeros(6).map_err(wire)?;
    expect_eq("mutable state payload bytes", r.u64().map_err(wire)?, payload as u64)?;
    let mut rest = &src[QWEN35_MUTABLE_STATE_HEADER_BYTES..];
    expect_eq("mutable state remaining bytes", rest.len(), payload)?;
    let split = |n| {
        let (region, tail) = rest.split_at(n);
        rest = tail;
        region
    };
    Ok(layout.regions(expected_pos)?.into_iter().map(split).collect())
}

/// Checks that a checkpoint's token count matches its page geometry.
fn check_restore_shape(
    tokens: usize,
    full_page_count: usize,
    tail_kv_tokens: u16,
    page_size: usize,
    max_seq_len: usize,
) -> Result<(), String> {
    let tail = tail_kv_tokens as usize;
    if tail >= page_size {
        return Err(format!("Qwen35 v2 tail of {tail} tokens fills a {page_size}-token page"));
    }
    let rows = product(&[full_page_count, page_size])?
        .checked_add(tail)
        .ok_or("Qwen35 v2 token count overflow")?;
    expect_eq("committed token count", tokens, rows)?;
    if !(1..=max_seq_len).contains(&rows) {
        return Err(format!("Qwen35 v2 checkpoint of {rows} tokens is outside 1..={max_seq_len}"));
    }
    Ok(())
}

/// Expires every page that a cut to `pos` tokens shortens or drops, for a table that no adapter
/// holds at the moment.
pub fn invalidate_page_meta_from_pos(meta: &mut PageMetaTable, pos: usize) {
    for slot in pos / QWEN35_V2_PAGE_TOKENS..meta.len() {
        // The slot is in range, so this cannot fail.
        let _ = meta.bump_slot(slot as u32);
    }
}

fn current_page_id(
    meta: &PageMetaTable,
    logical_page: usize,
    full_page_count: usize,
) -> Result<ScopedPageId, String> {
    if logical_page >= full_page_count {
        return Err(format!("Qwen35 v2 page {logical_page} is not a full page"));
    }
    meta.current_id(logical_page as u32).map_err(text)
}

struct PendingRestore {
    tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pages_received: Vec<bool>,
    /// Set once the whole mutable state has been uploaded.
    logits: Option<Vec<u8>>,
}

/// The engine's committed conversation as a [`HybridPageSource`].
///
/// While a restore is in progress the geometry methods describe the checkpoint being
/// restored, and `committed_tokens` is empty until `finish_restore` succeeds. On any
/// restore error, call `abort_and_invalidate`.
pub struct Qwen35HybridAdapter<'a> {
    engine: &'a mut Qwen35Engine,
    layout: Qwen35V2Layout,
    compat: BareCompatSpec,
    page_meta: PageMetaTable,
    /// `None` once a failed synchronize left copies that may still use the buffer.
    /// The cell also keeps the adapter `!Sync`, as gathers share the buffer.
    staging: RefCell<Option<RegisteredStagingBuffer>>,
    committed_tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pending: Option<PendingRestore>,
}

impl<'a> Qwen35HybridAdapter<'a> {
    /// The live conversation, with the drafter's state if that is up to date. Settles a
    /// speculative block that is still pending.
    pub fn new(engine: &'a mut Qwen35Engine, identity: &Qwen35CompatIdentity) -> Result<Self, String> {
        engine.settle()?;
        let tokens = engine.resident().to_vec();
        let draft = engine.draft_is_live();
        Self::build(engine, identity, draft, tokens)
    }

    /// An adapter to restore into. Does not touch the live conversation before the restore.
    /// `draft` selects checkpoints that include the drafter's state.
    pub fn for_restore(
        engine: &'a mut Qwen35Engine,
        identity: &Qwen35CompatIdentity,
        draft: bool,
    ) -> Result<Self, String> {
        Self::build(engine, identity, draft, Vec::new())
    }

    fn build(
        engine: &'a mut Qwen35Engine,
        identity: &Qwen35CompatIdentity,
        draft: bool,
        committed_tokens: Vec<u32>,
    ) -> Result<Self, String> {
        engine.cuda_ctx().set_current().map_err(text)?;
        let missing = "Qwen35 v2: no loaded drafter keeps state";
        let layout = Qwen35V2Layout::from_engine(engine, draft).ok_or(missing)?;
        let compat = qwen35_engine_spec(engine, identity, draft)?.ok_or(missing)?;
        let staging = RegisteredStagingBuffer::new(compat.stored_page_bytes as usize).map_err(text)?;
        let slots = engine.max_seq_len().div_ceil(layout.page_size);
        Ok(Self {
            engine,
            layout,
            compat,
            page_meta: PageMetaTable::new(slots),
            staging: RefCell::new(Some(staging)),
            committed_tokens,
            sampler: None,
            pending: None,
        })
    }

    /// Continues with the table of an earlier adapter for the same engine, so that pages
    /// already on disk are not written again. If the engine was cut back or reset in
    /// between, call [`Self::invalidate_from_pos`] with the shortest length it had.
    pub fn with_page_meta(mut self, page_meta: PageMetaTable) -> Result<Self, String> {
        expect_eq("page table slots", page_meta.len(), self.page_meta.len())?;
        self.page_meta = page_meta;
        Ok(self)
    }

    /// Ends the borrow of the engine but keeps the pages' generations and backing.
    pub fn into_page_meta(self) -> PageMetaTable {
        self.page_meta
    }

    /// Sets the sampler that the next checkpoint should record.
    pub fn set_sampler(&mut self, sampler: Option<SamplerWire>) {
        self.sampler = sampler;
    }

    /// Expires every page that a cut to `pos` shortens or drops. Does not change
    /// `committed_tokens`, which still describe the engine.
    pub fn invalidate_from_pos(&mut self, pos: usize) {
        invalidate_page_meta_from_pos(&mut self.page_meta, pos);
    }

    /// Tokens described by the geometry methods.
    fn pos(&self) -> usize {
        self.pending.as_ref().map_or(self.committed_tokens.len(), |p| p.tokens.len())
    }

    /// Checks that `id` still names the contents of a full page.
    fn check_page(&self, logical_page: usize, id: ScopedPageId) -> Result<(), String> {
        let current = self.scoped_page_id(logical_page)?;
        if current != id {
            return Err(format!("Qwen35 v2 page {logical_page} is {current:?}, not {id:?}"));
        }
        Ok(())
    }

    /// K then V rows `start..start + rows` of each full layer.
    fn kv_regions(&self, start: usize, rows: usize) -> impl Iterator<Item = (u64, usize)> + '_ {
        (0..self.layout.num_full_layers)
            .flat_map(move |layer| [false, true].map(|value| self.engine.kv_rows(layer, value, start, rows)))
    }

    /// Queues copies between `staging` (raw page layout) and the KV planes.
    fn queue_page_copies(&self, staging: u64, page: usize, restore: bool) -> Result<(), String> {
        let mut host = staging;
        for (device, n) in self.kv_regions(page * self.layout.page_size, self.layout.page_size) {
            let (dst, src) = if restore { (device, host) } else { (host, device) };
            copy_device_async(dst, src, n, self.engine.cuda_stream()).map_err(text)?;
            host += n as u64;
        }
        Ok(())
    }

    /// Runs `queue` on the staging buffer and waits for it. The buffer is leaked if the
    /// wait fails, since queued copies could still access it.
    fn with_staging(
        &self,
        queue: impl FnOnce(&mut RegisteredStagingBuffer) -> Result<(), String>,
        finish: impl FnOnce(&RegisteredStagingBuffer),
    ) -> Result<(), String> {
        self.engine.cuda_ctx().set_current().map_err(text)?;
        let mut slot = self.staging.borrow_mut();
        let staging = slot.take().ok_or("Qwen35 v2 staging buffer was lost to a failed synchronize")?;
        let mut staging = ManuallyDrop::new(staging);
        let queued = queue(&mut staging);
        self.engine.cuda_stream().synchronize().map_err(text)?;
        let staging = slot.insert(ManuallyDrop::into_inner(staging));
        queued?;
        finish(staging);
        Ok(())
    }

    /// Device regions behind the logits, in the order of `Qwen35V2Layout::regions`.
    fn device_regions(&self) -> Result<Vec<(u64, usize)>, String> {
        let pos = self.pos();
        let tail = pos % self.layout.page_size;
        let mut out = self.engine.recurrent_regions().to_vec();
        out.extend(self.kv_regions(pos - tail, tail));
        if self.layout.drafter.is_some() {
            out.extend(self.engine.draft_regions(pos));
        }
        // A disagreement would read or write past a buffer.
        let sizes = self.layout.regions(pos)?;
        if !out.iter().map(|r| r.1).eq(sizes[1..].iter().copied()) {
            return Err("Qwen35 v2 device regions differ from the layout".into());
        }
        Ok(out)
    }
}

impl HybridPageSource for Qwen35HybridAdapter<'_> {
    fn compat_spec(&self) -> BareCompatSpec {
        self.compat.clone()
    }

    fn committed_tokens(&self) -> &[u32] {
        &self.committed_tokens
    }

    fn full_page_count(&self) -> usize {
        self.pos() / self.layout.page_size
    }

    fn tail_kv_tokens(&self) -> u16 {
        // `qwen35_compat_spec` checked that the page size fits.
        (self.pos() % self.layout.page_size) as u16
    }

    fn scoped_page_id(&self, logical_page: usize) -> Result<ScopedPageId, String> {
        current_page_id(&self.page_meta, logical_page, self.full_page_count())
    }

    fn page_meta_table(&self) -> &PageMetaTable {
        &self.page_meta
    }

    fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
        &mut self.page_meta
    }

    fn gather_full_page(
        &self,
        logical_page: usize,
        expected_id: ScopedPageId,
        dst_aligned: &mut [u8],
    ) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("Qwen35 v2 gather during a restore".into());
        }
        self.check_page(logical_page, expected_id)?;
        expect_eq("page buffer bytes", dst_aligned.len(), self.compat.stored_page_bytes as usize)?;
        let (page, padding) = dst_aligned.split_at_mut(self.compat.raw_page_bytes as usize);
        self.with_staging(
            |staging| self.queue_page_copies(staging.device_ptr(), logical_page, false),
            |staging| page.copy_from_slice(&staging.as_slice()[..page.len()]),
        )?;
        padding.fill(0);
        Ok(())
    }

    fn mutable_state_bytes(&self) -> usize {
        // The position never exceeds the context length, so this cannot overflow.
        qwen35_mutable_state_bytes(&self.layout, self.pos()).unwrap_or(0)
    }

    fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("Qwen35 v2 gather during a restore".into());
        }
        if self.committed_tokens.is_empty() {
            return Err("Qwen35 v2 engine has no committed state".into());
        }
        let regions = self.device_regions()?;
        let logits = self.engine.logits();
        expect_eq("logits", logits.len(), self.layout.vocab_size)?;
        self.engine.cuda_ctx().set_current().map_err(text)?;
        self.engine.cuda_stream().synchronize().map_err(text)?;
        pack_qwen35_mutable_state(&self.layout, self.pos(), dst, |i, region| {
            if i > 0 {
                return copy_from_device_sync(region, regions[i - 1].0).map_err(text);
            }
            for (bytes, value) in region.as_chunks_mut().0.iter_mut().zip(logits) {
                *bytes = value.to_le_bytes();
            }
            Ok(())
        })
    }

    fn export_sampler(&self) -> Option<SamplerWire> {
        self.sampler.clone()
    }

    fn begin_restore(
        &mut self,
        committed_tokens: &[u32],
        full_page_count: usize,
        tail_kv_tokens: u16,
        sampler: Option<&SamplerWire>,
    ) -> Result<Vec<ScopedPageId>, String> {
        if self.pending.is_some() {
            return Err("Qwen35 v2 restore is already in progress".into());
        }
        let rows = committed_tokens.len();
        let (page, capacity) = (self.layout.page_size, self.engine.max_seq_len());
        check_restore_shape(rows, full_page_count, tail_kv_tokens, page, capacity)?;
        qwen35_mutable_state_bytes(&self.layout, rows)?;

        // The planes are about to be overwritten, so neither the engine nor the page table
        // may keep trusting them, even if this adapter is dropped halfway.
        self.engine.begin_restore();
        self.page_meta.reset_all();
        self.committed_tokens.clear();
        self.sampler = None;
        self.pending = Some(PendingRestore {
            tokens: committed_tokens.to_vec(),
            sampler: sampler.cloned(),
            pages_received: vec![false; full_page_count],
            logits: None,
        });
        (0..full_page_count).map(|page| self.scoped_page_id(page)).collect()
    }

    fn scatter_full_page(
        &mut self,
        logical_page: usize,
        target_id: ScopedPageId,
        src_aligned: &[u8],
    ) -> Result<(), String> {
        if self.pending.is_none() {
            return Err("Qwen35 v2 scatter without a restore in progress".into());
        }
        self.check_page(logical_page, target_id)?;
        let stored = self.compat.stored_page_bytes as usize;
        expect_eq("page buffer bytes", src_aligned.len(), stored)?;
        self.with_staging(
            |staging| {
                staging.as_mut_slice()[..stored].copy_from_slice(src_aligned);
                self.queue_page_copies(staging.device_ptr(), logical_page, true)
            },
            |_| (),
        )?;
        if let Some(pending) = &mut self.pending {
            pending.pages_received[logical_page] = true;
        }
        Ok(())
    }

    fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String> {
        if self.pending.is_none() {
            return Err("Qwen35 v2 scatter without a restore in progress".into());
        }
        let regions = unpack_qwen35_mutable_state(&self.layout, self.pos(), src)?;
        let targets = self.device_regions()?;
        self.engine.cuda_ctx().set_current().map_err(text)?;
        self.engine.cuda_stream().synchronize().map_err(text)?;
        for (region, (ptr, _)) in regions[1..].iter().zip(targets) {
            if !region.is_empty() {
                copy_to_device_sync(ptr, region).map_err(text)?;
            }
        }
        // The copies ran on the default stream, which the engine's stream does not wait for.
        CudaStream::synchronize_default().map_err(text)?;
        if let Some(pending) = &mut self.pending {
            pending.logits = Some(regions[0].to_vec());
        }
        Ok(())
    }

    fn finish_restore(&mut self) -> Result<(), String> {
        let pending = self.pending.as_ref().ok_or("Qwen35 v2 finish without a restore in progress")?;
        if let Some(page) = pending.pages_received.iter().position(|&got| !got) {
            return Err(format!("Qwen35 v2 restore is missing page {page}"));
        }
        let logits = pending.logits.as_ref().ok_or("Qwen35 v2 restore is missing the mutable state")?;
        self.engine.cuda_ctx().set_current().map_err(text)?;
        self.engine.cuda_stream().synchronize().map_err(text)?;
        self.engine.adopt_restored(&pending.tokens, logits, self.layout.drafter.is_some())?;
        if let Some(pending) = self.pending.take() {
            self.committed_tokens = pending.tokens;
            self.sampler = pending.sampler;
        }
        Ok(())
    }

    fn abort_and_invalidate(&mut self) {
        // Each step is best effort: a failure must not keep the others from running.
        let _ = self.engine.cuda_ctx().set_current();
        let _ = CudaStream::synchronize_default();
        let _ = self.engine.reset_caches();
        self.page_meta.reset_all();
        self.committed_tokens.clear();
        self.sampler = None;
        self.pending = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::ssd_cache::format::{GuaranteeTier, RngAlgo};
    use crate::prefix_cache::ssd_cache::page_state::PageBackingState;
    use crate::prefix_cache::ssd_cache::v2_store::{V2Selector, V2Store};
    use std::path::PathBuf;

    const MTP: Option<Qwen35DraftLayout> = Some(Qwen35DraftLayout::Mtp { hidden_bytes: 10, row_bytes: 8 });
    const RINGS: Option<Qwen35DraftLayout> =
        Some(Qwen35DraftLayout::Dflash2 { layers: 2, ring_rows: 40, row_bytes: 6 });
    const MAX_SEQ: usize = 256;

    fn small(drafter: Option<Qwen35DraftLayout>) -> Qwen35V2Layout {
        Qwen35V2Layout {
            vocab_size: 11,
            num_full_layers: 2,
            num_linear_layers: 3,
            kv_heads: 2,
            head_dim: 4,
            conv_channels: 5,
            conv_rows: 3,
            ssm_heads: 2,
            ssm_key_dim: 3,
            ssm_value_dim: 4,
            page_size: QWEN35_V2_PAGE_TOKENS,
            drafter,
        }
    }

    fn identity(drafter: bool) -> Qwen35CompatIdentity {
        Qwen35CompatIdentity {
            exec_mode: ExecModeWire::Exact,
            quant_flags: if drafter { quant_flags::HAS_DRAFTER } else { 0 },
            sm_arch_code: 1210,
            model_fingerprint: [1; 16],
            adapter_fp: [0; 16],
            drafter_fp: [u8::from(drafter) * 3; 16],
            runtime_build_sha256: [2; 32],
        }
    }

    fn spec(layout: &Qwen35V2Layout) -> BareCompatSpec {
        qwen35_compat_spec(layout, &identity(layout.drafter.is_some())).unwrap()
    }

    fn sampler() -> SamplerWire {
        SamplerWire {
            rng_algo: RngAlgo::SplitMix64,
            rng_state: 42,
            initial_seed: Some(7),
            temperature_bits: 0.8f32.to_bits(),
            top_p_bits: 0.9f32.to_bits(),
            top_k: 16,
            presence_penalty_bits: 0,
            repetition_penalty_bits: 1f32.to_bits(),
            prompt_len: 3,
            history_enabled: false,
            prompt_only_tokens: vec![],
            generated_tokens: vec![],
        }
    }

    fn packed(layout: &Qwen35V2Layout, pos: usize) -> Vec<u8> {
        let mut bytes = vec![0; qwen35_mutable_state_bytes(layout, pos).unwrap()];
        pack_qwen35_mutable_state(layout, pos, &mut bytes, |i, region| {
            for (j, byte) in region.iter_mut().enumerate() {
                *byte = (i * 37 + j * 7 + 1) as u8;
            }
            Ok(())
        })
        .unwrap();
        bytes
    }

    #[test]
    fn layout_sizes() {
        // The released checkpoint: 16 full and 48 linear layers.
        let real = Qwen35V2Layout {
            vocab_size: VOCAB,
            num_full_layers: 16,
            num_linear_layers: 48,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            conv_channels: CONV_CHANNELS,
            conv_rows: CONV_TAPS - 1,
            ssm_heads: LINEAR_VALUE_HEADS,
            ssm_key_dim: LINEAR_KEY_DIM,
            ssm_value_dim: LINEAR_VALUE_DIM,
            page_size: QWEN35_V2_PAGE_TOKENS,
            drafter: None,
        };
        assert_eq!(real.kv_row_bytes().unwrap(), 1024);
        assert_eq!(qwen35_raw_page_bytes(&real).unwrap(), 2 << 20);
        assert_eq!(qwen35_staging_bytes(&real).unwrap(), 2 << 20);
        let regions = real.regions(130).unwrap();
        assert_eq!(regions[..3], [VOCAB * 4, 48 * 3 * CONV_CHANNELS * 2, 48 * 48 * 128 * 128 * 4]);
        assert_eq!(regions[3..], [2048; 32]);

        // No tail on a page boundary.
        assert_eq!(small(None).regions(128).unwrap()[3..], [0; 4]);
        // The first token has no MTP row.
        assert_eq!(small(MTP).regions(65).unwrap()[3..], [8, 8, 8, 8, 10, 64 * 8, 64 * 8]);
        assert_eq!(small(MTP).regions(1).unwrap()[7..], [10, 0, 0]);
        // Rings stop growing once they are full.
        assert_eq!(small(RINGS).regions(30).unwrap()[7..], [30 * 6; 4]);
        assert_eq!(small(RINGS).regions(200).unwrap()[7..], [40 * 6; 4]);

        let mut huge = small(None);
        huge.num_full_layers = usize::MAX;
        assert!(qwen35_raw_page_bytes(&huge).is_err());
        huge = small(None);
        huge.ssm_heads = usize::MAX;
        assert!(qwen35_mutable_state_bytes(&huge, 1).is_err());
        huge = small(None);
        huge.page_size = 0;
        assert!(qwen35_mutable_state_bytes(&huge, 1).is_err());
        assert!(qwen35_compat_spec(&huge, &identity(false)).is_err());
    }

    #[test]
    fn compat_spec_determinism_and_field_sensitivity() {
        let base_layout = small(RINGS);
        let base = spec(&base_layout);
        assert_eq!(base, spec(&base_layout.clone()));
        assert_eq!((base.arch_kind, base.kv_format), (ArchKind::Qwen35, KvFormat::Fp8E4m3));
        // One byte per channel.
        assert_eq!(base.raw_page_bytes, 2 * 2 * 64 * 8);
        assert_eq!(base.stored_page_bytes, 4096);
        assert_eq!(BareCompatSpec::decode(&base.encode().unwrap()).unwrap(), base);

        type LayoutEdit = fn(&mut Qwen35V2Layout);
        let layout_edits: [(&str, LayoutEdit); 16] = [
            ("vocab_size", |l| l.vocab_size += 1),
            ("num_full_layers", |l| l.num_full_layers += 1),
            ("num_linear_layers", |l| l.num_linear_layers += 1),
            ("kv_heads", |l| l.kv_heads += 1),
            ("head_dim", |l| l.head_dim += 1),
            ("conv_channels", |l| l.conv_channels += 1),
            ("conv_rows", |l| l.conv_rows += 1),
            ("ssm_heads", |l| l.ssm_heads += 1),
            ("ssm_key_dim", |l| l.ssm_key_dim += 1),
            ("ssm_value_dim", |l| l.ssm_value_dim += 1),
            ("page_size", |l| l.page_size = 128),
            ("no drafter", |l| l.drafter = None),
            ("MTP", |l| l.drafter = MTP),
            ("ring layers", |l| {
                l.drafter = Some(Qwen35DraftLayout::Dflash2 { layers: 3, ring_rows: 40, row_bytes: 6 })
            }),
            ("ring rows", |l| {
                l.drafter = Some(Qwen35DraftLayout::Dflash2 { layers: 2, ring_rows: 41, row_bytes: 6 })
            }),
            ("ring row bytes", |l| {
                l.drafter = Some(Qwen35DraftLayout::Dflash2 { layers: 2, ring_rows: 40, row_bytes: 7 })
            }),
        ];
        let mut hashes = vec![base.layout_sha256];
        for (name, edit) in layout_edits {
            let mut layout = base_layout.clone();
            edit(&mut layout);
            let hash = spec(&layout).layout_sha256;
            assert!(!hashes.contains(&hash), "{name}");
            hashes.push(hash);
        }

        type IdentityEdit = fn(&mut Qwen35CompatIdentity);
        let identity_edits: [(&str, IdentityEdit); 7] = [
            ("exec_mode", |i| i.exec_mode = ExecModeWire::Fast),
            ("quant_flags", |i| i.quant_flags |= quant_flags::FP8_DENSE),
            ("sm_arch_code", |i| i.sm_arch_code = 0),
            ("model_fingerprint", |i| i.model_fingerprint[15] = 9),
            ("adapter_fp", |i| i.adapter_fp[0] = 9),
            ("drafter_fp", |i| i.drafter_fp[0] = 9),
            ("runtime_build_sha256", |i| i.runtime_build_sha256[31] = 9),
        ];
        for (name, edit) in identity_edits {
            let mut id = identity(true);
            edit(&mut id);
            let edited = qwen35_compat_spec(&base_layout, &id).unwrap();
            assert_ne!(edited, base, "{name}");
            assert_eq!(edited.layout_sha256, base.layout_sha256, "{name}");
        }

        // The identity has to say the same about the drafter as the layout.
        assert!(qwen35_compat_spec(&base_layout, &identity(false)).is_err());
        assert!(qwen35_compat_spec(&small(None), &identity(true)).is_err());
        assert_eq!(identity(true).target_only(), identity(false));
    }

    #[test]
    fn mutable_state_roundtrip_and_tamper() {
        for drafter in [None, MTP, RINGS] {
            let layout = small(drafter);
            for pos in [1, 63, 64, 131] {
                let bytes = packed(&layout, pos);
                assert_eq!(&bytes[..4], b"Q35M");
                let regions = unpack_qwen35_mutable_state(&layout, pos, &bytes).unwrap();
                assert!(regions.iter().map(|r| r.len()).eq(layout.regions(pos).unwrap()));
                assert_eq!(regions.concat(), bytes[QWEN35_MUTABLE_STATE_HEADER_BYTES..]);
                // Magic, version, position, tail, reserved bytes and payload length.
                for at in 0..QWEN35_MUTABLE_STATE_HEADER_BYTES {
                    let mut bad = bytes.clone();
                    bad[at] ^= 1;
                    assert!(unpack_qwen35_mutable_state(&layout, pos, &bad).is_err(), "byte {at}");
                }
                for len in [0, 5, QWEN35_MUTABLE_STATE_HEADER_BYTES, bytes.len() - 1] {
                    assert!(unpack_qwen35_mutable_state(&layout, pos, &bytes[..len]).is_err());
                }
                let longer = [&bytes[..], &[0]].concat();
                assert!(unpack_qwen35_mutable_state(&layout, pos, &longer).is_err());
                assert!(unpack_qwen35_mutable_state(&layout, pos + 1, &bytes).is_err());
                let mut short = vec![0; bytes.len() - 1];
                assert!(pack_qwen35_mutable_state(&layout, pos, &mut short, |_, _| Ok(())).is_err());
            }
        }
        assert!(unpack_qwen35_mutable_state(&small(MTP), 65, &packed(&small(None), 65)).is_err());
    }

    #[test]
    fn restore_shape_validation() {
        let check = |tokens, pages, tail| check_restore_shape(tokens, pages, tail, 64, 200);
        for (tokens, pages, tail) in [(1, 0, 1), (64, 1, 0), (131, 2, 3), (200, 3, 8)] {
            check(tokens, pages, tail).unwrap();
        }
        for (tokens, pages, tail) in
            [(0, 0, 0), (64, 0, 64), (130, 2, 3), (131, 1, 3), (201, 3, 9), (1, usize::MAX, 1)]
        {
            assert!(check(tokens, pages, tail).is_err(), "{tokens} {pages} {tail}");
        }
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("bare-qwen35-v2-{label}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// An engine whose state is a function of its tokens.
    struct CpuEngine {
        layout: Qwen35V2Layout,
        compat: BareCompatSpec,
        meta: PageMetaTable,
        tokens: Vec<u32>,
        kv: Vec<u8>,
        state: Vec<u8>,
        pending: Vec<u32>,
    }

    impl CpuEngine {
        fn new(drafter: Option<Qwen35DraftLayout>, tokens: &[u32]) -> Self {
            let layout = small(drafter);
            let row = 4 * layout.kv_row_bytes().unwrap();
            let mut engine = Self {
                compat: spec(&layout),
                meta: PageMetaTable::new(MAX_SEQ / 64),
                tokens: vec![],
                kv: vec![0; MAX_SEQ * row],
                state: vec![],
                pending: vec![],
                layout,
            };
            engine.decode(tokens);
            engine
        }

        fn decode(&mut self, tokens: &[u32]) {
            let row = self.kv.len() / MAX_SEQ;
            for (pos, &token) in tokens.iter().enumerate() {
                for (i, byte) in self.kv[pos * row..][..row].iter_mut().enumerate() {
                    *byte = (token as usize * 31 + pos * 17 + i * 7) as u8;
                }
            }
            self.tokens = tokens.to_vec();
            self.state = if tokens.is_empty() { vec![] } else { packed(&self.layout, tokens.len()) };
        }

        fn pos(&self) -> usize {
            self.tokens.len().max(self.pending.len())
        }

        fn page(&self, page: usize) -> std::ops::Range<usize> {
            let n = self.compat.raw_page_bytes as usize;
            page * n..(page + 1) * n
        }
    }

    impl HybridPageSource for CpuEngine {
        fn compat_spec(&self) -> BareCompatSpec {
            self.compat.clone()
        }
        fn committed_tokens(&self) -> &[u32] {
            &self.tokens
        }
        fn full_page_count(&self) -> usize {
            self.pos() / 64
        }
        fn tail_kv_tokens(&self) -> u16 {
            (self.pos() % 64) as u16
        }
        fn scoped_page_id(&self, page: usize) -> Result<ScopedPageId, String> {
            current_page_id(&self.meta, page, self.full_page_count())
        }
        fn page_meta_table(&self) -> &PageMetaTable {
            &self.meta
        }
        fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
            &mut self.meta
        }
        fn gather_full_page(&self, page: usize, id: ScopedPageId, dst: &mut [u8]) -> Result<(), String> {
            assert_eq!(self.scoped_page_id(page)?, id);
            let range = self.page(page);
            dst[..range.len()].copy_from_slice(&self.kv[range]);
            Ok(())
        }
        fn mutable_state_bytes(&self) -> usize {
            qwen35_mutable_state_bytes(&self.layout, self.pos()).unwrap()
        }
        fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
            dst.copy_from_slice(&self.state);
            Ok(())
        }
        fn export_sampler(&self) -> Option<SamplerWire> {
            Some(sampler())
        }
        fn begin_restore(
            &mut self,
            tokens: &[u32],
            pages: usize,
            tail: u16,
            _: Option<&SamplerWire>,
        ) -> Result<Vec<ScopedPageId>, String> {
            check_restore_shape(tokens.len(), pages, tail, 64, MAX_SEQ)?;
            self.meta.reset_all();
            self.tokens.clear();
            self.pending = tokens.to_vec();
            (0..pages).map(|p| self.scoped_page_id(p)).collect()
        }
        fn scatter_full_page(&mut self, page: usize, _: ScopedPageId, src: &[u8]) -> Result<(), String> {
            let range = self.page(page);
            let n = range.len();
            self.kv[range].copy_from_slice(&src[..n]);
            Ok(())
        }
        fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String> {
            unpack_qwen35_mutable_state(&self.layout, self.pos(), src)?;
            self.state = src.to_vec();
            Ok(())
        }
        fn finish_restore(&mut self) -> Result<(), String> {
            self.tokens = std::mem::take(&mut self.pending);
            Ok(())
        }
        fn abort_and_invalidate(&mut self) {
            self.meta.reset_all();
            self.tokens.clear();
            self.pending.clear();
        }
    }

    #[test]
    fn qwen35_v2_cpu_store_incremental_lifecycle() {
        const TIER: GuaranteeTier = GuaranteeTier::BitwiseContinuation;
        let history: Vec<u32> = (1..=197).collect();
        for (label, drafter) in [("target", None), ("mtp", MTP), ("rings", RINGS)] {
            let dir = TempDir::new(label);
            let mut store = V2Store::open(&dir.0).unwrap();
            let mut engine = CpuEngine::new(drafter, &history[..145]);
            let first = store.save_pinned(&mut engine, None, Some("turn1"), TIER).unwrap();
            assert_eq!((first.reused_pages, first.written_pages), (0, 2));
            engine.decode(&history);
            let second = store.save_pinned(&mut engine, Some(first.ckpt_id), Some("turn2"), TIER).unwrap();
            assert_eq!((second.reused_pages, second.written_pages), (2, 1));

            drop(store);
            let mut store = V2Store::open(&dir.0).unwrap();
            assert_eq!(store.verify(V2Selector::Tag("turn2")).unwrap().verified_pages, 3);
            let mut restored = CpuEngine::new(drafter, &[]);
            let report = store.restore_by_selector(V2Selector::Tag("turn2"), &mut restored, TIER, false).unwrap();
            assert_eq!((report.restored_tokens, report.restored_pages, report.tail_kv_tokens), (197, 3, 5));
            assert_eq!(restored.tokens, history);
            assert_eq!(restored.state, engine.state);
            assert!(restored.kv[..restored.page(3).start] == engine.kv[..engine.page(3).start]);

            // State with another drafter is refused before the engine is touched.
            let other_drafter = if drafter.is_some() { None } else { MTP };
            let mut other = CpuEngine::new(other_drafter, &[3; 70]);
            let refused = store.restore_by_selector(V2Selector::Tag("turn2"), &mut other, TIER, false);
            assert!(refused.is_err());
            assert_eq!(other.tokens, [3; 70]);

            // A rewind into page 1 keeps page 0 on disk and nothing else.
            invalidate_page_meta_from_pos(&mut restored.meta, 100);
            let backed = |engine: &CpuEngine, slot| {
                let id = engine.meta.current_id(slot).unwrap();
                matches!(engine.meta.backing(id), Ok(PageBackingState::Backed { .. }))
            };
            assert_eq!([0, 1, 2].map(|slot| backed(&restored, slot)), [true, false, false]);
            let branch: Vec<u32> = history[..100].iter().copied().chain(500..592).collect();
            restored.decode(&branch);
            let third = store.save_pinned(&mut restored, None, Some("branch"), TIER).unwrap();
            assert_eq!((third.reused_pages, third.written_pages), (1, 2));
        }
    }

    /// Needs `BARE_QWEN35_MODEL`; `BARE_QWEN35_DFLASH2` and `BARE_QWEN35_SOLOSPEC` add drafters.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn qwen35_hybrid_adapter_gpu_roundtrip() {
        use bare_cuda::{CudaContext, CudaDevice};
        let dir = PathBuf::from(std::env::var_os("BARE_QWEN35_MODEL").unwrap());
        let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
        let tier = GuaranteeTier::BitwiseContinuation;
        let path = |name| std::env::var_os(name).map(PathBuf::from);
        let (flash, solo) = (path("BARE_QWEN35_DFLASH2"), path("BARE_QWEN35_SOLOSPEC"));
        for kind in ["target", "mtp", "dflash2", "solospec"] {
            let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
            let mut engine = match (kind, &flash, &solo) {
                ("target", ..) => Qwen35Engine::load(&dir, ctx, &guard, 4096),
                ("mtp", ..) => Qwen35Engine::load_with_mtp_depth(&dir, ctx, &guard, 4096, 3),
                ("dflash2", Some(path), _) => Qwen35Engine::load_with_dflash2(&dir, ctx, &guard, 4096, path),
                ("solospec", _, Some(path)) => Qwen35Engine::load_with_solospec(&dir, ctx, &guard, 4096, path),
                _ => continue,
            }
            .unwrap();
            engine.configure_prefix_cache(Some(1)).unwrap();
            let stateful = matches!(kind, "mtp" | "dflash2");
            let id = identity(stateful);
            // Continue greedily through the drafter. `reuse` is what the engine must still hold.
            let run = |engine: &mut Qwen35Engine, prompt: &[u32], reuse: usize| {
                assert_eq!(engine.begin_request(prompt, true).unwrap(), reuse, "{kind}");
                let mut next = engine.prefill(&prompt[reuse..]).unwrap();
                let mut out = vec![next];
                for left in (1..=11).rev() {
                    next = engine.greedy_step(next, left).unwrap();
                    out.push(next);
                }
                engine.finish_request(prompt, &out).unwrap();
                let bits: Vec<u32> = engine.logits().iter().map(|x| x.to_bits()).collect();
                (out, bits)
            };
            for len in [117usize, 128, 2500] {
                let prompt: Vec<u32> = (0..len as u32).map(|i| 1000 + i * 7 % 5000).collect();
                let store_dir = TempDir::new(&format!("gpu-{kind}-{len}"));
                let mut store = V2Store::open(&store_dir.0).unwrap();
                engine.reset_caches().unwrap();
                run(&mut engine, &prompt, 0);
                let mut adapter = Qwen35HybridAdapter::new(&mut engine, &id).unwrap();
                adapter.set_sampler(Some(sampler()));
                let tokens = adapter.committed_tokens().to_vec();
                assert_eq!(tokens.len(), len + 11);
                // Rows accepted past the end can leave the DFlash2 ring ahead of the tokens.
                let draft = adapter.layout.drafter.is_some();
                assert!(draft == stateful || kind == "dflash2");
                let first = store.save_pinned(&mut adapter, None, Some("a"), tier).unwrap();
                assert_eq!(first.written_pages, tokens.len() / 64);
                let meta = adapter.into_page_meta();
                let mut adapter =
                    Qwen35HybridAdapter::new(&mut engine, &id).unwrap().with_page_meta(meta).unwrap();
                adapter.set_sampler(Some(sampler()));
                assert_eq!(store.save_pinned(&mut adapter, None, None, tier).unwrap().written_pages, 0);
                drop(adapter);

                let next: Vec<u32> = tokens.iter().copied().chain([198, 17, 42]).collect();
                // Overwrite everything that the checkpoint covers.
                engine.reset_caches().unwrap();
                run(&mut engine, &vec![42; 3000], 0);
                let restore = |engine: &mut Qwen35Engine| {
                    let mut adapter = Qwen35HybridAdapter::for_restore(engine, &id, draft).unwrap();
                    store.restore_by_selector(V2Selector::Tag("a"), &mut adapter, tier, false).unwrap();
                    assert_eq!(adapter.export_sampler(), Some(sampler()));
                };
                restore(&mut engine);
                assert_eq!(engine.resident(), tokens);
                // Without its drafter's rows the state cannot serve a greedy request.
                let reuse = if draft == stateful { tokens.len() } else { 0 };
                let resumed = run(&mut engine, &next, reuse);
                restore(&mut engine);
                assert!(run(&mut engine, &next, reuse) == resumed, "{kind} {len}");
                engine.reset_caches().unwrap();
                assert_eq!(run(&mut engine, &next, 0).0, resumed.0, "{kind} {len}");

                let mut adapter = Qwen35HybridAdapter::for_restore(&mut engine, &id, false).unwrap();
                adapter.abort_and_invalidate();
                drop(adapter);
                assert_eq!((engine.pos(), engine.resident()), (0, &[][..]));
            }
        }
    }
}
