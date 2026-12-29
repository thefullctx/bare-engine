//! Muse Glimmer side of the `.bssd` v2 cache. Full pages of the global (NoPE) layers move
//! one at a time through a single page-sized staging buffer. The boundary logits, the local
//! rings, the DFlash-2 rings and the partial last page travel as one mutable-state payload.
//!
//! `--nvfp4-kv` changes only the global layers. Local and drafter rings are always BF16.
//!
//! Global planes are contiguous, so a logical page is also its slot in the
//! [`PageMetaTable`]. The table lives in the adapter, which borrows the engine: carry it
//! across turns with [`MuseHybridAdapter::into_page_meta`] and
//! [`MuseHybridAdapter::with_page_meta`] to keep saves incremental.

use std::cell::RefCell;
use std::mem::ManuallyDrop;

use bare_cuda::ffi::memory::RegisteredStagingBuffer;
use bare_cuda::{copy_device_async, copy_from_device_sync, copy_to_device_sync, CudaStream};
use sha2::{Digest, Sha256};

use super::cache::PromptBoundary;
use super::engine::{DraftLayout, KvLayout, MuseGlimmerEngine};
use super::KV;
use crate::prefix_cache::ssd_cache::format::{
    quant_flags, ArchKind, BareCompatSpec, ExecModeWire, FormatError, KvFormat, LeReader, LeWriter,
    SamplerWire, PAGE_ALIGN,
};
use crate::prefix_cache::ssd_cache::page_state::{PageMetaTable, ScopedPageId};
use crate::BareModelEngine;

pub use crate::prefix_cache::ssd_cache::v2_store::HybridPageSource;

pub const MUSE_V2_PAGE_TOKENS: usize = 64;
pub const MUSE_MUTABLE_STATE_MAGIC: &[u8; 4] = b"MGMS";
/// Bump whenever the mutable-state encoding or the page byte order changes.
pub const MUSE_MUTABLE_STATE_VERSION: u32 = 1;
/// ```text
/// 0   [u8; 4] magic "MGMS"       16  u16  tail_kv_tokens
/// 4   u32     version            18  [u8; 6] reserved
/// 8   u64     pos                24  u64  bytes after this header
/// ```
pub const MUSE_MUTABLE_STATE_HEADER_BYTES: usize = 32;
const LAYOUT_DOMAIN: &[u8] = b"BARE-MUSE-BSSD-V2-LAYOUT\0";
const HEAD_DIM: usize = 128;

// State bytes are copied to and from the device unchanged.
const _: () = assert!(cfg!(target_endian = "little"));

fn text(error: impl ToString) -> String {
    error.to_string()
}

fn product(factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |size, &n| size.checked_mul(n))
        .ok_or_else(|| "Muse v2 state size overflow".into())
}

fn expect_eq<T: PartialEq + std::fmt::Display>(what: &str, got: T, want: T) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("Muse v2 {what}: got {got}, expected {want}"))
    }
}

/// State dimensions, free of device pointers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseV2Layout {
    pub vocab_size: usize,
    pub num_global_layers: usize,
    pub num_local_layers: usize,
    /// Ring capacity of the local layers in tokens, which exceeds the attention window.
    pub local_capacity: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub page_size: usize,
    /// Format of the global layers. Local layers are BF16 either way.
    pub nvfp4_kv: bool,
    /// `(layers, ring_rows, row_bytes)`.
    pub drafter: Option<(usize, usize, usize)>,
}

impl MuseV2Layout {
    pub fn from_engine(engine: &MuseGlimmerEngine, page_size: usize) -> Result<Self, String> {
        Self::from_planes(
            engine.vocab_size(),
            &engine.kv_layout(),
            engine.draft_layout().as_ref(),
            page_size,
        )
    }

    fn from_planes(
        vocab_size: usize,
        layers: &[KvLayout],
        draft: Option<&DraftLayout>,
        page_size: usize,
    ) -> Result<Self, String> {
        let first = |global| layers.iter().find(|l| l.global == global);
        let count = |global| layers.iter().filter(|l| l.global == global).count();
        let global = first(true).ok_or("Muse v2 needs at least one global layer")?;
        let uniform = |l: &KvLayout| {
            first(l.global).is_some_and(|f| f.rows == l.rows && f.is_nvfp4() == l.is_nvfp4())
        };
        if !layers.iter().all(uniform) {
            return Err("Muse v2 layers of one kind differ in KV format or capacity".into());
        }
        let layout = Self {
            vocab_size,
            num_global_layers: count(true),
            num_local_layers: count(false),
            local_capacity: first(false).map_or(0, |l| l.rows),
            kv_heads: KV / HEAD_DIM,
            head_dim: HEAD_DIM,
            page_size,
            nvfp4_kv: global.is_nvfp4(),
            drafter: draft.map(|d| (d.rings.len(), d.rows, d.row_bytes)),
        };
        layout.validate()?;
        expect_eq(
            "global row bytes",
            global.row_bytes(),
            layout.kv_row_bytes(),
        )?;
        if let Some(local) = first(false) {
            expect_eq(
                "local row bytes",
                local.row_bytes(),
                layout.local_row_bytes(),
            )?;
        }
        Ok(layout)
    }

    fn validate(&self) -> Result<(), String> {
        if self.page_size == 0 || self.page_size > u16::MAX as usize {
            return Err(format!("Muse v2 page size {} is invalid", self.page_size));
        }
        if self.num_global_layers == 0 {
            return Err("Muse v2 needs at least one global layer".into());
        }
        let channels = product(&[self.kv_heads, self.head_dim, 2])? / 2;
        // One FP8 scale covers 16 channels.
        if self.nvfp4_kv && !channels.is_multiple_of(16) {
            return Err(format!(
                "Muse v2 NVFP4 rows of {channels} channels are not a multiple of 16"
            ));
        }
        Ok(())
    }

    /// Bytes of one token's K row (or V row) in one global layer.
    pub fn kv_row_bytes(&self) -> usize {
        let channels = self.kv_heads.saturating_mul(self.head_dim);
        if self.nvfp4_kv {
            channels / 2 + channels / 16
        } else {
            channels.saturating_mul(2)
        }
    }

    /// Bytes of one token's K row (or V row) in one local layer, which is always BF16.
    pub fn local_row_bytes(&self) -> usize {
        self.kv_heads
            .saturating_mul(self.head_dim)
            .saturating_mul(2)
    }

    /// Requires a validated layout.
    fn tail_kv_tokens(&self, pos: usize) -> u16 {
        (pos % self.page_size) as u16
    }

    fn sha256(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(LAYOUT_DOMAIN);
        hash.update(MUSE_MUTABLE_STATE_VERSION.to_le_bytes());
        for n in [
            self.vocab_size,
            self.num_global_layers,
            self.num_local_layers,
            self.local_capacity,
            self.kv_heads,
            self.head_dim,
            self.page_size,
        ] {
            hash.update((n as u64).to_le_bytes());
        }
        hash.update([u8::from(self.nvfp4_kv), u8::from(self.drafter.is_some())]);
        if let Some((layers, ring_rows, row_bytes)) = self.drafter {
            for n in [layers, ring_rows, row_bytes] {
                hash.update((n as u64).to_le_bytes());
            }
        }
        hash.finalize().into()
    }
}

/// Unpadded bytes of one page: K then V for each global layer.
pub fn muse_raw_page_bytes(layout: &MuseV2Layout) -> Result<u32, String> {
    let bytes = product(&[
        layout.num_global_layers,
        2,
        layout.page_size,
        layout.kv_row_bytes(),
    ])?;
    u32::try_from(bytes).map_err(|_| "Muse v2 page does not fit in u32".into())
}

/// Size of the adapter's only staging buffer, which is one stored page.
pub fn muse_staging_bytes(layout: &MuseV2Layout) -> Result<usize, String> {
    muse_raw_page_bytes(layout)?
        .checked_next_multiple_of(PAGE_ALIGN as u32)
        .map(|bytes| bytes as usize)
        .ok_or_else(|| "Muse v2 stored page does not fit in u32".into())
}

/// Compatibility inputs that the state layout cannot supply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseCompatIdentity {
    pub exec_mode: ExecModeWire,
    /// [`quant_flags`] bits. `NVFP4_KV` must agree with the layout.
    pub quant_flags: u32,
    pub sm_arch_code: u32,
    pub model_fingerprint: [u8; 16],
    pub adapter_fp: [u8; 16],
    pub drafter_fp: [u8; 16],
    pub runtime_build_sha256: [u8; 32],
}

/// Fails if `identity` and `layout` disagree on whether the global KV is NVFP4.
pub fn muse_compat_spec(
    layout: &MuseV2Layout,
    identity: &MuseCompatIdentity,
) -> Result<BareCompatSpec, String> {
    layout.validate()?;
    let flagged = identity.quant_flags & quant_flags::NVFP4_KV != 0;
    if flagged != layout.nvfp4_kv {
        return Err(format!(
            "Muse v2 NVFP4_KV flag is {flagged}, but the layout says {}",
            layout.nvfp4_kv
        ));
    }
    let narrow = |name: &str, n: usize| {
        u16::try_from(n).map_err(|_| format!("Muse v2 {name} {n} does not fit in u16"))
    };
    let head_dim = narrow("head_dim", layout.head_dim)?;
    let spec = BareCompatSpec {
        arch_kind: ArchKind::MuseGlimmer,
        kv_format: if layout.nvfp4_kv {
            KvFormat::Nvfp4
        } else {
            KvFormat::Bf16
        },
        exec_mode: identity.exec_mode,
        quant_flags: identity.quant_flags,
        num_global_layers: narrow("num_global_layers", layout.num_global_layers)?,
        num_kv_heads: narrow("kv_heads", layout.kv_heads)?,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        page_tokens: narrow("page_size", layout.page_size)?,
        raw_page_bytes: muse_raw_page_bytes(layout)?,
        stored_page_bytes: muse_staging_bytes(layout)? as u32,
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

/// Bytes of one K (or V) plane of each kind at one position.
struct PlaneSizes {
    logits: usize,
    local: usize,
    drafter_layers: usize,
    ring: usize,
    tail: usize,
}

impl PlaneSizes {
    fn new(layout: &MuseV2Layout, pos: usize) -> Result<Self, String> {
        layout.validate()?;
        let (drafter_layers, ring_rows, row_bytes) = layout.drafter.unwrap_or_default();
        Ok(Self {
            logits: product(&[layout.vocab_size, 4])?,
            local: product(&[pos.min(layout.local_capacity), layout.local_row_bytes()])?,
            drafter_layers,
            ring: product(&[pos.min(ring_rows), row_bytes])?,
            tail: product(&[pos % layout.page_size, layout.kv_row_bytes()])?,
        })
    }

    /// Payload bytes, without allocating anything proportional to the layout.
    fn total(&self, layout: &MuseV2Layout) -> Result<usize, String> {
        [
            (layout.num_local_layers, self.local),
            (self.drafter_layers, self.ring),
            (layout.num_global_layers, self.tail),
        ]
        .iter()
        .try_fold(self.logits, |total, &(layers, bytes)| {
            total
                .checked_add(product(&[2, layers, bytes])?)
                .ok_or_else(|| "Muse v2 state size overflow".into())
        })
    }
}

/// Everything in a checkpoint except full global pages, as little-endian device bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MuseMutableState {
    /// F32 `[vocab_size]`.
    pub logits: Vec<u8>,
    /// BF16 `[min(pos, local_capacity), kv_heads, head_dim]` per local layer, in slot order.
    pub local_k: Vec<Vec<u8>>,
    pub local_v: Vec<Vec<u8>>,
    /// `[min(pos, ring_rows) * row_bytes]` per drafter layer; empty without a drafter.
    pub drafter_k: Vec<Vec<u8>>,
    pub drafter_v: Vec<Vec<u8>>,
    /// The `pos % page_size` rows after the last full page, per global layer. NVFP4 rows
    /// hold all E2M1 bytes, then all scales.
    pub tail_global_k: Vec<Vec<u8>>,
    pub tail_global_v: Vec<Vec<u8>>,
}

/// Interleaves two per-layer lists as `a0, b0, a1, b1, ...`.
fn interleave<T>(
    a: impl IntoIterator<Item = T>,
    b: impl IntoIterator<Item = T>,
) -> impl Iterator<Item = T> {
    a.into_iter().zip(b).flat_map(|(a, b)| [a, b])
}

impl MuseMutableState {
    /// Zeroed state with every region at its size for `pos`.
    pub fn zeroed(layout: &MuseV2Layout, pos: usize) -> Result<Self, String> {
        let sizes = PlaneSizes::new(layout, pos)?;
        sizes.total(layout)?;
        let per = |count: usize, bytes: usize| vec![vec![0; bytes]; count];
        Ok(Self {
            logits: vec![0; sizes.logits],
            local_k: per(layout.num_local_layers, sizes.local),
            local_v: per(layout.num_local_layers, sizes.local),
            drafter_k: per(sizes.drafter_layers, sizes.ring),
            drafter_v: per(sizes.drafter_layers, sizes.ring),
            tail_global_k: per(layout.num_global_layers, sizes.tail),
            tail_global_v: per(layout.num_global_layers, sizes.tail),
        })
    }

    fn check(&self, layout: &MuseV2Layout, pos: usize) -> Result<(), String> {
        let sizes = PlaneSizes::new(layout, pos)?;
        let (locals, globals) = (layout.num_local_layers, layout.num_global_layers);
        expect_eq("logits bytes", self.logits.len(), sizes.logits)?;
        for (name, planes, layers, bytes) in [
            ("local_k", &self.local_k, locals, sizes.local),
            ("local_v", &self.local_v, locals, sizes.local),
            (
                "drafter_k",
                &self.drafter_k,
                sizes.drafter_layers,
                sizes.ring,
            ),
            (
                "drafter_v",
                &self.drafter_v,
                sizes.drafter_layers,
                sizes.ring,
            ),
            ("tail_global_k", &self.tail_global_k, globals, sizes.tail),
            ("tail_global_v", &self.tail_global_v, globals, sizes.tail),
        ] {
            expect_eq(&format!("{name} layers"), planes.len(), layers)?;
            for plane in planes {
                expect_eq(&format!("{name} bytes"), plane.len(), bytes)?;
            }
        }
        Ok(())
    }

    /// Every plane after the logits in wire order. `state_planes` must use the same order.
    fn planes(&self) -> impl Iterator<Item = &Vec<u8>> {
        interleave(&self.local_k, &self.local_v)
            .chain(interleave(&self.drafter_k, &self.drafter_v))
            .chain(interleave(&self.tail_global_k, &self.tail_global_v))
    }

    fn planes_mut(&mut self) -> impl Iterator<Item = &mut Vec<u8>> {
        interleave(&mut self.local_k, &mut self.local_v)
            .chain(interleave(&mut self.drafter_k, &mut self.drafter_v))
            .chain(interleave(&mut self.tail_global_k, &mut self.tail_global_v))
    }
}

/// Encoded size, header included.
pub fn muse_mutable_state_bytes(layout: &MuseV2Layout, pos: usize) -> Result<usize, String> {
    PlaneSizes::new(layout, pos)?
        .total(layout)?
        .checked_add(MUSE_MUTABLE_STATE_HEADER_BYTES)
        .ok_or_else(|| "Muse v2 state size overflow".into())
}

/// Encodes `state` into `dst`, which must be exactly [`muse_mutable_state_bytes`] long.
pub fn pack_muse_mutable_state(
    layout: &MuseV2Layout,
    pos: usize,
    state: &MuseMutableState,
    dst: &mut [u8],
) -> Result<usize, String> {
    state.check(layout, pos)?;
    let total = muse_mutable_state_bytes(layout, pos)?;
    expect_eq("mutable state buffer bytes", dst.len(), total)?;
    let mut w = LeWriter::with_capacity(MUSE_MUTABLE_STATE_HEADER_BYTES);
    w.bytes(MUSE_MUTABLE_STATE_MAGIC);
    w.u32(MUSE_MUTABLE_STATE_VERSION);
    w.u64(pos as u64);
    w.u16(layout.tail_kv_tokens(pos));
    w.zero_to(24);
    w.u64((total - MUSE_MUTABLE_STATE_HEADER_BYTES) as u64);
    let (header, mut rest) = dst.split_at_mut(MUSE_MUTABLE_STATE_HEADER_BYTES);
    header.copy_from_slice(&w.into_vec());
    for region in std::iter::once(&state.logits).chain(state.planes()) {
        let (head, tail) = rest.split_at_mut(region.len());
        head.copy_from_slice(region);
        rest = tail;
    }
    Ok(total)
}

/// Decodes a payload saved at `expected_pos`; anything but an exact match is an error.
pub fn unpack_muse_mutable_state(
    layout: &MuseV2Layout,
    expected_pos: usize,
    src: &[u8],
) -> Result<MuseMutableState, String> {
    let wire = |e: FormatError| format!("Muse v2 mutable state: {e}");
    let payload = muse_mutable_state_bytes(layout, expected_pos)? - MUSE_MUTABLE_STATE_HEADER_BYTES;
    let mut r = LeReader::new(src);
    if r.bytes(4).map_err(wire)? != MUSE_MUTABLE_STATE_MAGIC {
        return Err("Muse v2 mutable state: bad magic".into());
    }
    expect_eq(
        "mutable state version",
        r.u32().map_err(wire)?,
        MUSE_MUTABLE_STATE_VERSION,
    )?;
    expect_eq(
        "mutable state pos",
        r.u64().map_err(wire)?,
        expected_pos as u64,
    )?;
    expect_eq(
        "mutable state tail_kv_tokens",
        r.u16().map_err(wire)?,
        layout.tail_kv_tokens(expected_pos),
    )?;
    r.zeros(6).map_err(wire)?;
    expect_eq(
        "mutable state payload bytes",
        r.u64().map_err(wire)?,
        payload as u64,
    )?;
    // Checked before allocating, so a short file cannot request a large state.
    expect_eq("mutable state remaining bytes", r.remaining(), payload)?;
    let mut state = MuseMutableState::zeroed(layout, expected_pos)?;
    let logits = r.bytes(state.logits.len()).map_err(wire)?;
    state.logits.copy_from_slice(logits);
    for plane in state.planes_mut() {
        let bytes = r.bytes(plane.len()).map_err(wire)?;
        plane.copy_from_slice(bytes);
    }
    Ok(state)
}

/// `(address, bytes)` pieces of a plane that hold slots `start..start + rows`.
fn plane_pieces(l: &KvLayout, base: u64, start: usize, rows: usize) -> Vec<(u64, usize)> {
    let parts = l.parts_range(start, rows).into_iter();
    parts.map(|(at, n)| (base + at as u64, n)).collect()
}

/// Device pieces of one full page in stored order: K then V for each global layer.
fn page_pieces(layers: &[KvLayout], logical_page: usize, page_size: usize) -> Vec<(u64, usize)> {
    let globals = layers.iter().filter(|l| l.global);
    globals
        .flat_map(|l| [(l, l.keys), (l, l.values)])
        .flat_map(|(l, base)| plane_pieces(l, base, logical_page * page_size, page_size))
        .collect()
}

/// Device pieces of each plane at `pos`, in `MuseMutableState::planes` order.
fn state_planes(
    layers: &[KvLayout],
    draft: Option<&DraftLayout>,
    pos: usize,
    page_size: usize,
) -> Vec<Vec<(u64, usize)>> {
    let mut out = Vec::new();
    for l in layers.iter().filter(|l| !l.global) {
        out.extend([l.keys, l.values].map(|base| plane_pieces(l, base, 0, pos)));
    }
    if let Some(d) = draft {
        let bytes = pos.min(d.rows) * d.row_bytes;
        for &(k, v) in &d.rings {
            out.extend([k, v].map(|base| vec![(base, bytes)]));
        }
    }
    let tail = pos % page_size;
    for l in layers.iter().filter(|l| l.global) {
        out.extend([l.keys, l.values].map(|base| plane_pieces(l, base, pos - tail, tail)));
    }
    out
}

/// The layouts with every ring replaced by its copy. `copies` has one entry per K or V plane,
/// target layers first; zero keeps the live plane.
fn with_copies(
    mut layers: Vec<KvLayout>,
    mut draft: Option<DraftLayout>,
    copies: &[u64],
) -> Result<(Vec<KvLayout>, Option<DraftLayout>), String> {
    let rings = draft.as_mut().map_or(&mut [][..], |d| &mut d.rings);
    expect_eq(
        "saved planes",
        copies.len(),
        2 * (layers.len() + rings.len()),
    )?;
    let planes = layers
        .iter_mut()
        .map(|l| (&mut l.keys, &mut l.values))
        .chain(rings.iter_mut().map(|(k, v)| (k, v)));
    for ((k, v), copy) in planes.zip(copies.as_chunks::<2>().0) {
        for (live, &copy) in [k, v].into_iter().zip(copy) {
            if copy != 0 {
                *live = copy;
            }
        }
    }
    if layers
        .iter()
        .zip(copies.as_chunks::<2>().0)
        .any(|(l, copy)| !l.global && copy.contains(&0))
    {
        return Err("Muse v2 prompt boundary lacks a local ring".into());
    }
    Ok((layers, draft))
}

/// Pairs each piece with its range in a host buffer that must hold them all exactly.
fn host_ranges(
    pieces: &[(u64, usize)],
    host_bytes: usize,
) -> Result<Vec<(u64, std::ops::Range<usize>)>, String> {
    let mut at = 0;
    let ranges = pieces
        .iter()
        .map(|&(ptr, n)| {
            at += n;
            (ptr, at - n..at)
        })
        .collect();
    expect_eq("device bytes", at, host_bytes)?;
    Ok(ranges)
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
        return Err(format!(
            "Muse v2 tail of {tail} tokens fills a {page_size}-token page"
        ));
    }
    let rows = product(&[full_page_count, page_size])?
        .checked_add(tail)
        .ok_or("Muse v2 token count overflow")?;
    expect_eq("committed token count", tokens, rows)?;
    if !(1..=max_seq_len).contains(&rows) {
        return Err(format!(
            "Muse v2 checkpoint of {rows} tokens is outside 1..={max_seq_len}"
        ));
    }
    Ok(())
}

/// Expires every page that a cut to `new_pos` shortens or drops.
fn bump_from_pos(meta: &mut PageMetaTable, new_pos: usize, page_size: usize) {
    for slot in new_pos / page_size..meta.len() {
        // The slot is in range, so this cannot fail.
        let _ = meta.bump_slot(slot as u32);
    }
}

/// Expires every page that a cut to `new_pos` tokens shortens or drops, for a table that no
/// adapter holds at the moment.
pub fn invalidate_page_meta_from_pos(meta: &mut PageMetaTable, new_pos: usize) {
    bump_from_pos(meta, new_pos, MUSE_V2_PAGE_TOKENS);
}

fn current_page_id(
    meta: &PageMetaTable,
    logical_page: usize,
    full_page_count: usize,
) -> Result<ScopedPageId, String> {
    if logical_page >= full_page_count {
        return Err(format!("Muse v2 page {logical_page} is not a full page"));
    }
    meta.current_id(logical_page as u32).map_err(text)
}

struct PendingRestore {
    tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pages_received: Vec<bool>,
    /// Set once the whole mutable state has been uploaded.
    logits: Option<Vec<f32>>,
}

/// The engine's live conversation as a [`HybridPageSource`].
///
/// While a restore is in progress the geometry methods describe the checkpoint being
/// restored, and `committed_tokens` is empty until `finish_restore` succeeds. On any
/// restore error, call `abort_and_invalidate`.
pub struct MuseHybridAdapter<'a> {
    engine: &'a mut MuseGlimmerEngine,
    layout: MuseV2Layout,
    compat: BareCompatSpec,
    page_meta: PageMetaTable,
    /// `None` once a failed synchronize left copies that may still use the buffer.
    /// The cell also keeps the adapter `!Sync`, as gathers share the buffer.
    staging: RefCell<Option<RegisteredStagingBuffer>>,
    committed_tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pending: Option<PendingRestore>,
}

impl<'a> MuseHybridAdapter<'a> {
    /// `committed_tokens` must be the engine's resident tokens, or empty for an engine that
    /// will only be restored into. Settles a speculative tile that is still pending.
    pub fn new(
        engine: &'a mut MuseGlimmerEngine,
        identity: &MuseCompatIdentity,
        page_size: usize,
        committed_tokens: Vec<u32>,
    ) -> Result<Self, String> {
        engine.ctx().set_current().map_err(text)?;
        // `greedy_step` leaves the host logits behind, and settling drops the tile that
        // says which row holds the current ones.
        engine.sync_logits()?;
        engine.flush_pending_settle()?;
        let layout = MuseV2Layout::from_engine(engine, page_size)?;
        let compat = muse_compat_spec(&layout, identity)?;
        let max_seq_len = engine.max_seq_len();
        if committed_tokens.len() > max_seq_len {
            return Err(format!(
                "Muse v2 history of {} tokens exceeds context {max_seq_len}",
                committed_tokens.len()
            ));
        }
        if !committed_tokens.is_empty() && committed_tokens != engine.resident() {
            return Err("Muse v2 committed tokens differ from the engine's KV state".into());
        }
        let staging =
            RegisteredStagingBuffer::new(compat.stored_page_bytes as usize).map_err(text)?;
        Ok(Self {
            engine,
            layout,
            compat,
            page_meta: PageMetaTable::new(max_seq_len.div_ceil(page_size)),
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

    /// Expires every page that a cut to `new_pos` shortens or drops. Does not change
    /// `committed_tokens`, which still describe the engine.
    pub fn invalidate_from_pos(&mut self, new_pos: usize) {
        bump_from_pos(&mut self.page_meta, new_pos, self.layout.page_size);
    }

    /// Expires every page and forgets the committed tokens and any restore in progress.
    pub fn invalidate_all(&mut self) {
        self.page_meta.reset_all();
        self.committed_tokens.clear();
        self.pending = None;
    }

    /// Tokens described by the geometry methods.
    fn pos(&self) -> usize {
        self.pending
            .as_ref()
            .map_or(self.committed_tokens.len(), |p| p.tokens.len())
    }

    /// Checks that `id` still names the contents of a full page.
    fn check_page(&self, logical_page: usize, id: ScopedPageId) -> Result<(), String> {
        let current = self.scoped_page_id(logical_page)?;
        if current != id {
            return Err(format!(
                "Muse v2 page {logical_page} is {current:?}, not {id:?}"
            ));
        }
        Ok(())
    }

    /// Queues copies between `staging` (raw page layout) and the global planes.
    fn queue_page_copies(&self, staging: u64, page: usize, restore: bool) -> Result<(), String> {
        let pieces = page_pieces(&self.engine.kv_layout(), page, self.layout.page_size);
        for (device, range) in host_ranges(&pieces, self.compat.raw_page_bytes as usize)? {
            let host = staging + range.start as u64;
            let (dst, src) = if restore {
                (device, host)
            } else {
                (host, device)
            };
            copy_device_async(dst, src, range.len(), self.engine.stream()).map_err(text)?;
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
        self.engine.ctx().set_current().map_err(text)?;
        let mut slot = self.staging.borrow_mut();
        let staging = slot
            .take()
            .ok_or("Muse v2 staging buffer was lost to a failed synchronize")?;
        let mut staging = ManuallyDrop::new(staging);
        let queued = queue(&mut staging);
        self.engine.stream().synchronize().map_err(text)?;
        let staging = slot.insert(ManuallyDrop::into_inner(staging));
        queued?;
        finish(staging);
        Ok(())
    }

    /// Packs the state at `pos` from `planes` and host `logits`.
    fn gather_state(
        &self,
        pos: usize,
        logits: &[f32],
        planes: Vec<Vec<(u64, usize)>>,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let total = muse_mutable_state_bytes(&self.layout, pos)?;
        expect_eq("mutable state buffer bytes", dst.len(), total)?;
        let mut state = MuseMutableState::zeroed(&self.layout, pos)?;
        expect_eq("logits", logits.len(), self.layout.vocab_size)?;
        for (bytes, value) in state.logits.as_chunks_mut().0.iter_mut().zip(logits) {
            *bytes = value.to_le_bytes();
        }
        self.engine.ctx().set_current().map_err(text)?;
        self.engine.stream().synchronize().map_err(text)?;
        for (plane, pieces) in state.planes_mut().zip(planes) {
            for (ptr, range) in host_ranges(&pieces, plane.len())? {
                copy_from_device_sync(&mut plane[range], ptr).map_err(text)?;
            }
        }
        pack_muse_mutable_state(&self.layout, pos, &state, dst).map(|_| ())
    }

    fn device_planes(&self) -> Vec<Vec<(u64, usize)>> {
        state_planes(
            &self.engine.kv_layout(),
            self.engine.draft_layout().as_ref(),
            self.pos(),
            self.layout.page_size,
        )
    }
}

impl HybridPageSource for MuseHybridAdapter<'_> {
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
        self.layout.tail_kv_tokens(self.pos())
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
            return Err("Muse v2 gather during a restore".into());
        }
        self.check_page(logical_page, expected_id)?;
        let stored = self.compat.stored_page_bytes as usize;
        expect_eq("page buffer bytes", dst_aligned.len(), stored)?;
        let (page, padding) = dst_aligned.split_at_mut(self.compat.raw_page_bytes as usize);
        self.with_staging(
            |staging| self.queue_page_copies(staging.device_ptr(), logical_page, false),
            |staging| page.copy_from_slice(&staging.as_slice()[..page.len()]),
        )?;
        padding.fill(0);
        Ok(())
    }

    fn mutable_state_bytes(&self) -> usize {
        // `new` and `begin_restore` bound the position by the context length.
        muse_mutable_state_bytes(&self.layout, self.pos()).unwrap_or(0)
    }

    fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("Muse v2 gather during a restore".into());
        }
        if self.committed_tokens.is_empty() {
            return Err("Muse v2 engine has no committed state".into());
        }
        self.gather_state(self.pos(), self.engine.logits(), self.device_planes(), dst)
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
            return Err("Muse v2 restore is already in progress".into());
        }
        let rows = committed_tokens.len();
        check_restore_shape(
            rows,
            full_page_count,
            tail_kv_tokens,
            self.layout.page_size,
            self.engine.max_seq_len(),
        )?;
        muse_mutable_state_bytes(&self.layout, rows)?;
        // Demand-paged BF16 planes must be backed before scatter writes K/V rows.
        // NVFP4 planes are committed up front because scales sit at capacity*128.
        // `check_restore_shape` already proved `rows == full_pages * page_size + tail`.
        self.engine.ensure_global_kv_committed(rows)?;

        // The planes are about to be overwritten, so neither the engine nor the page table
        // may keep trusting them, even if this adapter is dropped halfway.
        self.engine.set_resident(Vec::new());
        self.page_meta.reset_all();
        self.committed_tokens.clear();
        self.sampler = None;
        self.pending = Some(PendingRestore {
            tokens: committed_tokens.to_vec(),
            sampler: sampler.cloned(),
            pages_received: vec![false; full_page_count],
            logits: None,
        });
        let ids: Result<Vec<_>, String> = (0..full_page_count)
            .map(|page| self.scoped_page_id(page))
            .collect();
        if ids.is_err() {
            self.abort_and_invalidate();
        }
        ids
    }

    fn scatter_full_page(
        &mut self,
        logical_page: usize,
        target_id: ScopedPageId,
        src_aligned: &[u8],
    ) -> Result<(), String> {
        if self.pending.is_none() {
            return Err("Muse v2 scatter without a restore in progress".into());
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
            return Err("Muse v2 scatter without a restore in progress".into());
        }
        let state = unpack_muse_mutable_state(&self.layout, self.pos(), src)?;
        self.engine.ctx().set_current().map_err(text)?;
        self.engine.stream().synchronize().map_err(text)?;
        for (plane, pieces) in state.planes().zip(self.device_planes()) {
            for (ptr, range) in host_ranges(&pieces, plane.len())? {
                copy_to_device_sync(ptr, &plane[range]).map_err(text)?;
            }
        }
        // The copies ran on the default stream, which the engine's stream does not wait for.
        CudaStream::synchronize_default().map_err(text)?;
        if let Some(pending) = &mut self.pending {
            let values = state.logits.as_chunks().0.iter();
            pending.logits = Some(values.map(|&b| f32::from_le_bytes(b)).collect());
        }
        Ok(())
    }

    fn finish_restore(&mut self) -> Result<(), String> {
        let pending = self
            .pending
            .as_ref()
            .ok_or("Muse v2 finish without a restore in progress")?;
        if let Some(page) = pending.pages_received.iter().position(|&got| !got) {
            return Err(format!("Muse v2 restore is missing page {page}"));
        }
        let logits = pending
            .logits
            .as_ref()
            .ok_or("Muse v2 restore is missing the mutable state")?;
        self.engine.ctx().set_current().map_err(text)?;
        self.engine.stream().synchronize().map_err(text)?;
        self.engine.restore_host_logits(logits)?;
        if let Some(pending) = self.pending.take() {
            self.engine.set_resident(pending.tokens.clone());
            self.committed_tokens = pending.tokens;
            self.sampler = pending.sampler;
        }
        Ok(())
    }

    fn abort_and_invalidate(&mut self) {
        // Each step is best effort: a failure must not keep the others from running.
        let _ = self.engine.ctx().set_current();
        let _ = CudaStream::synchronize_default();
        let _ = self.engine.reset_caches();
        self.invalidate_all();
        self.sampler = None;
    }
}

/// The live conversation as it was at the end of its last prompt. Full pages and the partial
/// one come from the live global planes, which are append-only, and share the adapter's page
/// table. Rings and logits come from the copies in the [`PromptBoundary`]. Read-only.
pub struct MusePromptSource<'b, 'a> {
    adapter: &'b mut MuseHybridAdapter<'a>,
    boundary: PromptBoundary,
}

const READ_ONLY: &str = "Muse v2 prompt boundary cannot be restored into";

impl<'b, 'a> MusePromptSource<'b, 'a> {
    pub fn new(
        adapter: &'b mut MuseHybridAdapter<'a>,
        boundary: PromptBoundary,
    ) -> Result<Self, String> {
        let held = &adapter.committed_tokens;
        if boundary.tokens.is_empty()
            || boundary.tokens.len() >= held.len()
            || !held.starts_with(&boundary.tokens)
        {
            return Err("Muse v2 conversation no longer extends the prompt boundary".into());
        }
        Ok(Self { adapter, boundary })
    }
}

impl HybridPageSource for MusePromptSource<'_, '_> {
    fn compat_spec(&self) -> BareCompatSpec {
        self.adapter.compat_spec()
    }
    fn committed_tokens(&self) -> &[u32] {
        &self.boundary.tokens
    }
    fn full_page_count(&self) -> usize {
        self.boundary.tokens.len() / self.adapter.layout.page_size
    }
    fn tail_kv_tokens(&self) -> u16 {
        self.adapter
            .layout
            .tail_kv_tokens(self.boundary.tokens.len())
    }
    fn scoped_page_id(&self, logical_page: usize) -> Result<ScopedPageId, String> {
        current_page_id(
            &self.adapter.page_meta,
            logical_page,
            self.full_page_count(),
        )
    }
    fn page_meta_table(&self) -> &PageMetaTable {
        self.adapter.page_meta_table()
    }
    fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
        self.adapter.page_meta_table_mut()
    }
    fn gather_full_page(
        &self,
        logical_page: usize,
        expected_id: ScopedPageId,
        dst_aligned: &mut [u8],
    ) -> Result<(), String> {
        self.scoped_page_id(logical_page)?;
        self.adapter
            .gather_full_page(logical_page, expected_id, dst_aligned)
    }
    fn mutable_state_bytes(&self) -> usize {
        // Shorter than the live conversation, which fits.
        muse_mutable_state_bytes(&self.adapter.layout, self.boundary.tokens.len()).unwrap_or(0)
    }
    fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
        let (engine, pos) = (&*self.adapter.engine, self.boundary.tokens.len());
        let (layers, draft) = with_copies(
            engine.kv_layout(),
            engine.draft_layout(),
            &self.boundary.copies,
        )?;
        let planes = state_planes(&layers, draft.as_ref(), pos, self.adapter.layout.page_size);
        self.adapter
            .gather_state(pos, &self.boundary.logits, planes, dst)
    }
    fn begin_restore(
        &mut self,
        _: &[u32],
        _: usize,
        _: u16,
        _: Option<&SamplerWire>,
    ) -> Result<Vec<ScopedPageId>, String> {
        Err(READ_ONLY.into())
    }
    fn scatter_full_page(&mut self, _: usize, _: ScopedPageId, _: &[u8]) -> Result<(), String> {
        Err(READ_ONLY.into())
    }
    fn scatter_mutable_state(&mut self, _: &[u8]) -> Result<(), String> {
        Err(READ_ONLY.into())
    }
    fn finish_restore(&mut self) -> Result<(), String> {
        Err(READ_ONLY.into())
    }
    /// Nothing to undo, as no restore ever begins.
    fn abort_and_invalidate(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::ssd_cache::format::{GuaranteeTier, RngAlgo};
    use crate::prefix_cache::ssd_cache::inspect_v2::inspect_v2_store;
    use crate::prefix_cache::ssd_cache::page_state::PageBackingState;
    use crate::prefix_cache::ssd_cache::v2_store::{V2Selector, V2Store};

    const DRAFTER: Option<(usize, usize, usize)> = Some((2, 40, 16));

    /// The real model with a long context.
    fn muse_like(nvfp4_kv: bool) -> MuseV2Layout {
        MuseV2Layout {
            vocab_size: 202_048,
            num_global_layers: 13,
            num_local_layers: 39,
            local_capacity: 2048 + 127,
            kv_heads: 2,
            head_dim: 128,
            page_size: MUSE_V2_PAGE_TOKENS,
            nvfp4_kv,
            drafter: Some((5, 2048 + 1023, 2048)),
        }
    }

    fn small(nvfp4_kv: bool, drafter: Option<(usize, usize, usize)>) -> MuseV2Layout {
        MuseV2Layout {
            vocab_size: 11,
            num_global_layers: 2,
            num_local_layers: 3,
            local_capacity: 100,
            kv_heads: 2,
            head_dim: 16,
            page_size: 64,
            nvfp4_kv,
            drafter,
        }
    }

    fn identity(nvfp4_kv: bool) -> MuseCompatIdentity {
        MuseCompatIdentity {
            exec_mode: ExecModeWire::Exact,
            quant_flags: if nvfp4_kv { quant_flags::NVFP4_KV } else { 0 },
            sm_arch_code: 1210,
            model_fingerprint: [1; 16],
            adapter_fp: [0; 16],
            drafter_fp: [0; 16],
            runtime_build_sha256: [2; 32],
        }
    }

    fn patterned(layout: &MuseV2Layout, pos: usize) -> MuseMutableState {
        let mut state = MuseMutableState::zeroed(layout, pos).unwrap();
        let regions = [&mut state.logits]
            .into_iter()
            .chain(interleave(&mut state.local_k, &mut state.local_v))
            .chain(interleave(&mut state.drafter_k, &mut state.drafter_v))
            .chain(interleave(
                &mut state.tail_global_k,
                &mut state.tail_global_v,
            ));
        for (i, region) in regions.enumerate() {
            for (j, byte) in region.iter_mut().enumerate() {
                *byte = (i * 37 + j * 7 + 1) as u8;
            }
        }
        state
    }

    #[test]
    fn parts_range_covers_both_formats_and_stops_at_capacity() {
        let bf16 = KvLayout::for_test(0, 0, 300, true, false);
        assert_eq!(bf16.kv_format_wire(), KvFormat::Bf16);
        assert_eq!(bf16.parts_range(128, 64), [(128 * 512, 64 * 512)]);
        assert_eq!(bf16.parts_range(290, 64), [(290 * 512, 10 * 512)]);
        let nvfp4 = KvLayout::for_test(0, 0, 300, true, true);
        assert_eq!(nvfp4.kv_format_wire(), KvFormat::Nvfp4);
        assert_eq!(
            nvfp4.parts_range(128, 64),
            [(128 * 128, 64 * 128), (300 * 128 + 128 * 16, 64 * 16)]
        );
        assert_eq!(
            nvfp4.parts_range(299, 9),
            [(299 * 128, 128), (300 * 128 + 299 * 16, 16)]
        );
        for l in [bf16, nvfp4] {
            assert_eq!(l.parts_range(0, 77), l.parts(77));
            assert_eq!(l.parts_range(0, usize::MAX), l.parts(300));
            for (start, rows) in [(5, 0), (300, 1), (usize::MAX, usize::MAX)] {
                assert!(l.parts_range(start, rows).is_empty());
            }
        }
    }

    #[test]
    fn layout_comes_from_uniform_planes() {
        let plane = |rows, global, nvfp4| KvLayout::for_test(0, 0, rows, global, nvfp4);
        let build = |layers: &[KvLayout], page| MuseV2Layout::from_planes(11, layers, None, page);
        // As in the engine, NVFP4 applies only to the global layers.
        let mixed = [plane(100, false, false), plane(300, true, true)];
        let layout = build(&mixed, 64).unwrap();
        assert!(layout.nvfp4_kv);
        assert_eq!(
            (layout.kv_row_bytes(), layout.local_row_bytes()),
            (144, 512)
        );
        assert_eq!(layout.local_capacity, 100);

        assert!(build(&mixed, 0).is_err());
        assert!(build(&mixed[..1], 64).is_err(), "no global layer");
        assert!(build(&[mixed[1], plane(300, true, false)], 64).is_err());
        assert!(build(&[mixed[1], plane(301, true, true)], 64).is_err());
        assert!(build(&[mixed[0], mixed[1], plane(99, false, false)], 64).is_err());
        assert!(build(&[plane(100, false, true), mixed[1]], 64).is_err());
    }

    #[test]
    fn compat_spec_determinism_and_field_sensitivity() {
        for nvfp4 in [false, true] {
            let base_layout = small(nvfp4, DRAFTER);
            let base = muse_compat_spec(&base_layout, &identity(nvfp4)).unwrap();
            assert_eq!(
                base,
                muse_compat_spec(&base_layout.clone(), &identity(nvfp4)).unwrap()
            );
            assert_eq!(base.arch_kind, ArchKind::MuseGlimmer);
            let (format, row) = if nvfp4 {
                (KvFormat::Nvfp4, 18)
            } else {
                (KvFormat::Bf16, 64)
            };
            assert_eq!(base.kv_format, format);
            assert_eq!(base.raw_page_bytes, 2 * 2 * 64 * row);
            assert_eq!(
                base.stored_page_bytes,
                base.raw_page_bytes.next_multiple_of(4096)
            );
            assert_eq!(
                BareCompatSpec::decode(&base.encode().unwrap()).unwrap(),
                base
            );

            type LayoutEdit = fn(&mut MuseV2Layout);
            let layout_edits: [(&str, LayoutEdit); 12] = [
                ("vocab_size", |l| l.vocab_size += 1),
                ("num_global_layers", |l| l.num_global_layers += 1),
                ("num_local_layers", |l| l.num_local_layers += 1),
                ("local_capacity", |l| l.local_capacity += 1),
                ("kv_heads", |l| l.kv_heads += 1),
                ("head_dim", |l| l.head_dim += 16),
                ("page_size", |l| l.page_size = 256),
                ("nvfp4_kv", |l| l.nvfp4_kv ^= true),
                ("no drafter", |l| l.drafter = None),
                ("drafter layers", |l| l.drafter = Some((3, 40, 16))),
                ("drafter ring_rows", |l| l.drafter = Some((2, 41, 16))),
                ("drafter row_bytes", |l| l.drafter = Some((2, 40, 17))),
            ];
            let mut hashes = vec![base.layout_sha256];
            for (name, edit) in layout_edits {
                let mut layout = base_layout.clone();
                edit(&mut layout);
                let spec = muse_compat_spec(&layout, &identity(layout.nvfp4_kv)).unwrap();
                assert!(!hashes.contains(&spec.layout_sha256), "{name}");
                hashes.push(spec.layout_sha256);
            }

            type IdentityEdit = fn(&mut MuseCompatIdentity);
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
                let mut id = identity(nvfp4);
                edit(&mut id);
                let spec = muse_compat_spec(&base_layout, &id).unwrap();
                assert_ne!(spec, base, "{name}");
                assert_eq!(spec.layout_sha256, base.layout_sha256, "{name}");
            }

            let mismatch = muse_compat_spec(&base_layout, &identity(!nvfp4)).unwrap_err();
            assert!(mismatch.contains("NVFP4_KV"), "{mismatch}");
            let mut unknown = identity(nvfp4);
            unknown.quant_flags |= 1 << 31;
            assert!(muse_compat_spec(&base_layout, &unknown).is_err());

            let rejected: [LayoutEdit; 5] = [
                |l| l.page_size = 0,
                |l| l.num_global_layers = 0,
                |l| l.num_global_layers = usize::MAX,
                |l| l.head_dim = 70_000,
                |l| l.kv_heads = usize::MAX,
            ];
            for edit in rejected {
                let mut layout = base_layout.clone();
                edit(&mut layout);
                assert!(muse_compat_spec(&layout, &identity(nvfp4)).is_err());
            }
        }
        let mut odd = small(true, None);
        odd.head_dim = 12;
        assert!(muse_compat_spec(&odd, &identity(true)).is_err());
    }

    #[test]
    fn memory_budget_at_64k_and_262k() {
        for (nvfp4, row, staging) in [(false, 512, 832 << 10), (true, 144, 236 << 10)] {
            let layout = muse_like(nvfp4);
            assert_eq!(layout.kv_row_bytes(), row);
            assert_eq!(muse_staging_bytes(&layout).unwrap(), staging);
            assert!(staging <= 1 << 20);
            let spec = muse_compat_spec(&layout, &identity(nvfp4)).unwrap();
            assert_eq!(spec.stored_page_bytes as usize, staging);

            let bytes = |pos| muse_mutable_state_bytes(&layout, pos).unwrap();
            assert_eq!(bytes(65_536), bytes(262_144));
            let rings = 2 * 39 * layout.local_capacity * 512 + 2 * 5 * 3071 * 2048;
            assert_eq!(bytes(262_144), 32 + 202_048 * 4 + rings);
            // The largest tail adds less than one page.
            assert!(bytes(262_143) - bytes(262_144) < staging);
            assert!(bytes(262_143) < 160 << 20);
        }
        let mut huge = muse_like(false);
        huge.local_capacity = usize::MAX;
        assert!(muse_mutable_state_bytes(&huge, usize::MAX).is_err());
    }

    #[test]
    fn mutable_state_pack_unpack_roundtrip_and_tamper() {
        for (nvfp4, drafter) in [
            (false, None),
            (false, DRAFTER),
            (true, None),
            (true, DRAFTER),
        ] {
            let layout = small(nvfp4, drafter);
            for pos in [128, 128 + 17, 17] {
                let state = patterned(&layout, pos);
                let tails = state.tail_global_k.iter().chain(&state.tail_global_v);
                let row = if nvfp4 { 18 } else { 64 };
                assert_eq!(tails.map(Vec::len).sum::<usize>(), 2 * 2 * (pos % 64) * row);
                assert_eq!(state.local_k[0].len(), pos.min(100) * 64);
                assert_eq!(state.drafter_k.len(), drafter.map_or(0, |d| d.0));
                if let Some(ring) = state.drafter_k.first() {
                    assert_eq!(ring.len(), pos.min(40) * 16);
                }

                let total = muse_mutable_state_bytes(&layout, pos).unwrap();
                let mut wire = vec![0xaa; total];
                assert_eq!(
                    pack_muse_mutable_state(&layout, pos, &state, &mut wire),
                    Ok(total)
                );
                assert_eq!(&wire[..4], b"MGMS");
                assert_eq!(wire[16..18], ((pos % 64) as u16).to_le_bytes());
                let unpack = |bytes: &[u8]| unpack_muse_mutable_state(&layout, pos, bytes);
                assert_eq!(unpack(&wire).unwrap(), state);

                // Magic, version, pos, tail, reserved, payload length.
                for at in [0, 4, 8, 16, 18, 23, 24] {
                    let mut bad = wire.clone();
                    bad[at] ^= 0x40;
                    assert!(unpack(&bad).is_err(), "header byte {at}");
                }
                for len in [0, 3, 31, 32, total - 1] {
                    assert!(unpack(&wire[..len]).is_err(), "truncated to {len}");
                }
                let mut long = wire.clone();
                long.push(0);
                assert!(unpack(&long).is_err());
                // A different position, with the same tail or with another one.
                assert!(unpack_muse_mutable_state(&layout, pos + 64, &wire).is_err());
                assert!(unpack_muse_mutable_state(&layout, pos + 1, &wire).is_err());

                // Pack rejects wrong buffers, component sizes and component counts.
                assert!(pack_muse_mutable_state(&layout, pos, &state, &mut long).is_err());
                type StateEdit = fn(&mut MuseMutableState);
                let edits: [(&str, StateEdit); 7] = [
                    ("logits", |s| s.logits.push(0)),
                    ("local_k size", |s| s.local_k[1].truncate(1)),
                    ("local_v count", |s| s.local_v.truncate(2)),
                    ("drafter_k count", |s| s.drafter_k.push(vec![])),
                    ("drafter_v count", |s| s.drafter_v.push(vec![])),
                    ("tail_global_k size", |s| s.tail_global_k[0].push(0)),
                    ("tail_global_v count", |s| s.tail_global_v.truncate(1)),
                ];
                for (name, edit) in edits {
                    let mut bad = state.clone();
                    edit(&mut bad);
                    assert!(
                        pack_muse_mutable_state(&layout, pos, &bad, &mut wire).is_err(),
                        "{name}"
                    );
                }
            }
        }
        // Neither a drafter ring nor the KV format can change on restore.
        let with = small(false, DRAFTER);
        let mut wire = vec![0; muse_mutable_state_bytes(&with, 145).unwrap()];
        pack_muse_mutable_state(&with, 145, &patterned(&with, 145), &mut wire).unwrap();
        for other in [small(false, None), small(true, DRAFTER)] {
            assert!(unpack_muse_mutable_state(&other, 145, &wire).is_err());
        }
    }

    #[test]
    fn restore_shape_is_validated() {
        let check = |tokens, pages, tail| check_restore_shape(tokens, pages, tail, 64, 1000);
        assert!(check(128, 2, 0).is_ok());
        assert!(check(145, 2, 17).is_ok());
        assert!(check(17, 0, 17).is_ok());
        assert!(check(144, 2, 17).is_err());
        assert!(check(128, 1, 64).is_err());
        assert!(check(0, 0, 0).is_err());
        assert!(check(1024, 16, 0).is_err());
        assert!(check(0, usize::MAX, 0).is_err());
    }

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let name = format!("bare-muse-v2-{name}-{}", std::process::id());
            let path = std::env::temp_dir().join(name);
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sampler() -> SamplerWire {
        SamplerWire {
            rng_algo: RngAlgo::SplitMix64,
            rng_state: 0x1234_5678_9abc_def0,
            initial_seed: Some(77),
            temperature_bits: 0.8f32.to_bits(),
            top_p_bits: 0.95f32.to_bits(),
            top_k: 32,
            presence_penalty_bits: 0.1f32.to_bits(),
            repetition_penalty_bits: 1.05f32.to_bits(),
            prompt_len: 100,
            history_enabled: true,
            prompt_only_tokens: vec![1, 5, 9],
            generated_tokens: vec![2, 6],
        }
    }

    const VOCAB: usize = 11;
    const MAX_SEQ: usize = 256;
    const LOCAL_ROWS: usize = 100;
    /// Like the engine, global planes have spare rows past the context length.
    const GLOBAL_ROWS: usize = MAX_SEQ + 63;

    /// Real plane geometry over host memory; plane addresses are offsets into `memory`.
    struct CpuMuseLane {
        layout: MuseV2Layout,
        compat: BareCompatSpec,
        layers: Vec<KvLayout>,
        draft: DraftLayout,
        memory: Vec<u8>,
        logits: Vec<u8>,
        meta: PageMetaTable,
        tokens: Vec<u32>,
        sampler: Option<SamplerWire>,
        pending: Option<(Vec<u32>, Option<SamplerWire>)>,
    }

    impl CpuMuseLane {
        fn new(nvfp4: bool) -> Self {
            let mut end = 0;
            let mut alloc = |bytes: usize| {
                end += bytes;
                (end - bytes) as u64
            };
            let layers: Vec<_> = (0..8)
                .map(|i| {
                    let global = i % 4 == 3;
                    let (rows, nvfp4) = if global {
                        (GLOBAL_ROWS, nvfp4)
                    } else {
                        (LOCAL_ROWS, false)
                    };
                    let bytes = rows * if nvfp4 { 144 } else { 512 };
                    KvLayout::for_test(alloc(bytes), alloc(bytes), rows, global, nvfp4)
                })
                .collect();
            let draft = DraftLayout {
                rings: (0..2).map(|_| (alloc(40 * 16), alloc(40 * 16))).collect(),
                rows: 40,
                row_bytes: 16,
            };
            let layout = MuseV2Layout::from_planes(VOCAB, &layers, Some(&draft), 64).unwrap();
            Self {
                compat: muse_compat_spec(&layout, &identity(nvfp4)).unwrap(),
                layout,
                layers,
                draft,
                memory: vec![0; end],
                logits: vec![0; VOCAB * 4],
                meta: PageMetaTable::new(MAX_SEQ.div_ceil(64)),
                tokens: Vec::new(),
                sampler: None,
                pending: None,
            }
        }

        /// Writes the state after `tokens`, computing slots without `KvLayout`.
        fn decode(&mut self, tokens: Vec<u32>) {
            let mut planes = Vec::new();
            for l in &self.layers {
                for base in [l.keys, l.values] {
                    let arrays = if l.is_nvfp4() {
                        vec![(0, 128), (l.rows * 128, 16)]
                    } else {
                        vec![(0, 512)]
                    };
                    planes.push((base as usize, l.rows, arrays));
                }
            }
            for &(k, v) in &self.draft.rings {
                planes.extend([k, v].map(|base| (base as usize, 40, vec![(0, 16)])));
            }
            for (pos, &token) in tokens.iter().enumerate() {
                for (p, (base, rows, arrays)) in planes.iter().enumerate() {
                    for (a, &(offset, n)) in arrays.iter().enumerate() {
                        let at = base + offset + pos % rows * n;
                        for (i, byte) in self.memory[at..at + n].iter_mut().enumerate() {
                            let mix = token as usize * 31 + pos * 17 + p * 101 + a * 59 + i * 7;
                            *byte = (mix % 251) as u8 + 1;
                        }
                    }
                }
            }
            let last = *tokens.last().unwrap() as usize;
            for (i, byte) in self.logits.iter_mut().enumerate() {
                *byte = (last * 13 + tokens.len() + i * 3) as u8;
            }
            self.tokens = tokens;
        }

        fn active_pos(&self) -> usize {
            let pending = self.pending.as_ref();
            pending.map_or(self.tokens.len(), |(tokens, _)| tokens.len())
        }

        fn check_id(&self, page: usize, id: ScopedPageId) -> Result<(), String> {
            if self.scoped_page_id(page)? != id {
                return Err(format!("page {page} is not {id:?}"));
            }
            Ok(())
        }

        fn planes(&self) -> Vec<Vec<(u64, usize)>> {
            state_planes(&self.layers, Some(&self.draft), self.active_pos(), 64)
        }

        fn assert_same_state(&self, other: &Self) {
            assert_eq!(self.tokens, other.tokens);
            assert_eq!(self.logits, other.logits);
            assert_eq!(self.sampler, other.sampler);
            assert!(self.memory == other.memory, "KV memory differs");
        }
    }

    impl HybridPageSource for CpuMuseLane {
        fn compat_spec(&self) -> BareCompatSpec {
            self.compat.clone()
        }
        fn committed_tokens(&self) -> &[u32] {
            &self.tokens
        }
        fn full_page_count(&self) -> usize {
            self.active_pos() / 64
        }
        fn tail_kv_tokens(&self) -> u16 {
            self.layout.tail_kv_tokens(self.active_pos())
        }
        fn scoped_page_id(&self, logical_page: usize) -> Result<ScopedPageId, String> {
            current_page_id(&self.meta, logical_page, self.full_page_count())
        }
        fn page_meta_table(&self) -> &PageMetaTable {
            &self.meta
        }
        fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
            &mut self.meta
        }
        fn gather_full_page(
            &self,
            logical_page: usize,
            expected_id: ScopedPageId,
            dst_aligned: &mut [u8],
        ) -> Result<(), String> {
            self.check_id(logical_page, expected_id)?;
            let pieces = page_pieces(&self.layers, logical_page, 64);
            for (at, range) in host_ranges(&pieces, self.compat.raw_page_bytes as usize)? {
                let at = at as usize;
                dst_aligned[range.clone()].copy_from_slice(&self.memory[at..at + range.len()]);
            }
            dst_aligned[self.compat.raw_page_bytes as usize..].fill(0);
            Ok(())
        }
        fn mutable_state_bytes(&self) -> usize {
            muse_mutable_state_bytes(&self.layout, self.active_pos()).unwrap()
        }
        fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
            let mut state = MuseMutableState::zeroed(&self.layout, self.active_pos())?;
            state.logits.copy_from_slice(&self.logits);
            for (plane, pieces) in state.planes_mut().zip(self.planes()) {
                for (at, range) in host_ranges(&pieces, plane.len())? {
                    let at = at as usize;
                    plane[range.clone()].copy_from_slice(&self.memory[at..at + range.len()]);
                }
            }
            pack_muse_mutable_state(&self.layout, self.active_pos(), &state, dst).map(|_| ())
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
            check_restore_shape(
                committed_tokens.len(),
                full_page_count,
                tail_kv_tokens,
                64,
                MAX_SEQ,
            )?;
            self.meta.reset_all();
            self.tokens.clear();
            self.sampler = None;
            self.pending = Some((committed_tokens.to_vec(), sampler.cloned()));
            (0..full_page_count)
                .map(|p| self.scoped_page_id(p))
                .collect()
        }
        fn scatter_full_page(
            &mut self,
            logical_page: usize,
            target_id: ScopedPageId,
            src_aligned: &[u8],
        ) -> Result<(), String> {
            self.check_id(logical_page, target_id)?;
            let pieces = page_pieces(&self.layers, logical_page, 64);
            for (at, range) in host_ranges(&pieces, self.compat.raw_page_bytes as usize)? {
                let at = at as usize;
                self.memory[at..at + range.len()].copy_from_slice(&src_aligned[range]);
            }
            Ok(())
        }
        fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String> {
            let state = unpack_muse_mutable_state(&self.layout, self.active_pos(), src)?;
            for (plane, pieces) in state.planes().zip(self.planes()) {
                for (at, range) in host_ranges(&pieces, plane.len())? {
                    let at = at as usize;
                    self.memory[at..at + range.len()].copy_from_slice(&plane[range]);
                }
            }
            self.logits = state.logits;
            Ok(())
        }
        fn finish_restore(&mut self) -> Result<(), String> {
            let (tokens, sampler) = self.pending.take().ok_or("no restore in progress")?;
            (self.tokens, self.sampler) = (tokens, sampler);
            Ok(())
        }
        fn abort_and_invalidate(&mut self) {
            self.meta.reset_all();
            self.tokens.clear();
            self.sampler = None;
            self.pending = None;
        }
    }

    #[test]
    fn muse_v2_restore_precommit_covers_pages_and_tail() {
        for (pages, tail) in [(1usize, 0usize), (2, 17), (0, 5), (39, 4)] {
            let tokens = pages * MUSE_V2_PAGE_TOKENS + tail;
            check_restore_shape(tokens, pages, tail as u16, MUSE_V2_PAGE_TOKENS, 4096).unwrap();
            // `begin_restore` commits this many global-KV tokens before scatter.
            assert_eq!(tokens, pages * MUSE_V2_PAGE_TOKENS + tail);
        }
        assert!(check_restore_shape(64, 1, 0, MUSE_V2_PAGE_TOKENS, 4096).is_ok());
        assert!(check_restore_shape(65, 1, 1, MUSE_V2_PAGE_TOKENS, 4096).is_ok());
    }

    #[test]
    fn muse_v2_cpu_store_incremental_lifecycle() {
        const TIER: GuaranteeTier = GuaranteeTier::BitwiseContinuation;
        for nvfp4 in [false, true] {
            let dir = TempDir::new(if nvfp4 { "nvfp4" } else { "bf16" });
            let fresh = |tokens: &[u32]| {
                let mut lane = CpuMuseLane::new(nvfp4);
                lane.decode(tokens.to_vec());
                lane.sampler = Some(sampler());
                lane
            };
            let restore = |store: &V2Store, tag| {
                let mut lane = CpuMuseLane::new(nvfp4);
                let report = store
                    .restore_by_selector(V2Selector::Tag(tag), &mut lane, TIER, false)
                    .unwrap();
                assert_eq!(report.achieved_tier, TIER);
                (lane, report)
            };
            let history: Vec<u32> = (1..=197).collect();
            let mut store = V2Store::open(&dir.0).unwrap();

            // Turn 1: two full pages and a 17-token tail.
            let mut lane = fresh(&history[..145]);
            let turn1 = store
                .save_pinned(&mut lane, None, Some("turn1"), TIER)
                .unwrap();
            assert_eq!((turn1.reused_pages, turn1.written_pages), (0, 2));

            // Turn 2 completes one more page and writes only that one.
            lane.decode(history.clone());
            let turn2 = store
                .save_pinned(&mut lane, Some(turn1.ckpt_id), Some("turn2"), TIER)
                .unwrap();
            assert_eq!((turn2.reused_pages, turn2.written_pages), (2, 1));

            // Inspection is read-only and works while the store is open.
            let status = inspect_v2_store(&dir.0).unwrap();
            assert!(status.pins_log_valid);
            assert_eq!(status.checkpoints.len(), 2);
            for (checkpoint, tag) in status.checkpoints.iter().zip(["turn1", "turn2"]) {
                assert_eq!(checkpoint.tags, [tag]);
                assert!(checkpoint.manifest_valid);
                assert_eq!(checkpoint.missing_segments, 0);
            }

            drop(store);
            let mut store = V2Store::open(&dir.0).unwrap();
            let verified = store.verify(V2Selector::Tag("turn2")).unwrap();
            assert_eq!(verified.verified_pages, 3);
            assert!(verified.mutable_state_ok);
            let (mut restored, report) = restore(&store, "turn2");
            assert_eq!(
                (
                    report.restored_tokens,
                    report.restored_pages,
                    report.tail_kv_tokens
                ),
                (197, 3, 5)
            );
            restored.assert_same_state(&fresh(&history));
            restore(&store, "turn1")
                .0
                .assert_same_state(&fresh(&history[..145]));

            // A lane with the other KV format is refused before it is touched.
            let mut other = CpuMuseLane::new(!nvfp4);
            other.decode(vec![3; 70]);
            assert!(store
                .restore_by_selector(V2Selector::Tag("turn2"), &mut other, TIER, false)
                .is_err());
            assert_eq!(other.tokens, [3; 70]);

            // A cut on a page boundary keeps that page; a cut inside a page expires it.
            let ids = [0, 1, 2].map(|p| restored.scoped_page_id(p).unwrap());
            let is_backed = |lane: &CpuMuseLane, id| {
                matches!(lane.meta.backing(id), Ok(PageBackingState::Backed { .. }))
            };
            assert!(ids.iter().all(|&id| is_backed(&restored, id)));
            bump_from_pos(&mut restored.meta, 128, 64);
            assert_eq!(ids.map(|id| is_backed(&restored, id)), [true, true, false]);
            bump_from_pos(&mut restored.meta, 100, 64);
            assert_eq!(ids.map(|id| is_backed(&restored, id)), [true, false, false]);
            assert!(restored
                .gather_full_page(
                    1,
                    ids[1],
                    &mut vec![0; restored.compat.stored_page_bytes as usize]
                )
                .is_err());

            // The rewritten branch reuses page 0 only and leaves the old branch intact.
            let mut branch = history[..100].to_vec();
            branch.extend(500..592);
            assert_eq!(branch.len(), 192);
            restored.decode(branch.clone());
            let turn3 = store
                .save_pinned(&mut restored, Some(turn1.ckpt_id), Some("branch"), TIER)
                .unwrap();
            assert_eq!((turn3.reused_pages, turn3.written_pages), (1, 2));
            let (branched, report) = restore(&store, "branch");
            assert_eq!(report.tail_kv_tokens, 0);
            branched.assert_same_state(&fresh(&branch));
            restore(&store, "turn2")
                .0
                .assert_same_state(&fresh(&history));
        }
    }

    #[test]
    fn prompt_boundary_reads_rings_from_the_copies_and_globals_from_the_engine() {
        let layers = || {
            vec![
                KvLayout::for_test(1000, 2000, 100, false, false),
                KvLayout::for_test(3000, 4000, 256, true, false),
            ]
        };
        let draft = || {
            Some(DraftLayout {
                rings: vec![(5000, 6000)],
                rows: 40,
                row_bytes: 16,
            })
        };
        let copies = [10, 20, 0, 0, 50, 60];
        let (saved, rings) = with_copies(layers(), draft(), &copies).unwrap();
        assert_eq!([saved[0].keys, saved[0].values], [10, 20]);
        assert_eq!([saved[1].keys, saved[1].values], [3000, 4000]);
        assert_eq!(rings.as_ref().unwrap().rings, [(50, 60)]);
        // Only the addresses differ, so the state has the size and order of a live one.
        let sizes = |planes: Vec<Vec<(u64, usize)>>| -> Vec<Vec<usize>> {
            planes
                .iter()
                .map(|p| p.iter().map(|piece| piece.1).collect())
                .collect()
        };
        let live = state_planes(&layers(), draft().as_ref(), 70, 64);
        let boundary = state_planes(&saved, rings.as_ref(), 70, 64);
        assert_eq!(boundary[4..], live[4..], "tail rows of the global layer");
        assert_eq!(sizes(boundary), sizes(live));
        assert!(with_copies(layers(), None, &copies).is_err());
        assert!(with_copies(layers(), draft(), &[10, 0, 0, 0, 50, 60]).is_err());
    }

    /// Needs `MUSE_GLIMMER_DIR`; `MUSE_GLIMMER_ASSISTANT` adds the drafter rings.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn muse_hybrid_adapter_gpu_roundtrip() {
        let dir = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
        let assistant = std::env::var_os("MUSE_GLIMMER_ASSISTANT").map(std::path::PathBuf::from);
        let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
        let ctx = bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let mut engine = match &assistant {
            Some(a) => MuseGlimmerEngine::load_with_dflash2(&dir, ctx, &guard, 4096, a, 0),
            None => MuseGlimmerEngine::load(&dir, ctx, &guard, 4096),
        }
        .unwrap();
        // The next tokens and the exact logits behind each.
        let continuation = |engine: &mut MuseGlimmerEngine| {
            let bits = |e: &MuseGlimmerEngine| -> Vec<u32> {
                e.logits().iter().map(|x| x.to_bits()).collect()
            };
            let mut out = vec![bits(engine)];
            let mut token = crate::engine::argmax_f32(engine.logits()) as u32;
            for _ in 0..16 {
                token = engine.decode_step(token).unwrap();
                out.push(bits(engine));
            }
            out
        };
        for nvfp4 in [false, true] {
            engine.set_nvfp4_kv(nvfp4).unwrap();
            // Aligned, unaligned, and past the point where the local rings wrap.
            for len in [128u32, 145, 2500] {
                let prompt: Vec<u32> = (0..len).map(|i| 1000 + i * 7 % 5000).collect();
                engine.reset_caches().unwrap();
                engine.prefill(&prompt).unwrap();
                let store_dir = TempDir::new(&format!("gpu-{nvfp4}-{len}"));
                let mut store = V2Store::open(&store_dir.0).unwrap();
                let id = identity(nvfp4);
                let tier = GuaranteeTier::BitwiseContinuation;
                let mut adapter =
                    MuseHybridAdapter::new(&mut engine, &id, MUSE_V2_PAGE_TOKENS, prompt.clone())
                        .unwrap();
                adapter.set_sampler(Some(sampler()));
                let first = store
                    .save_pinned(&mut adapter, None, Some("a"), tier)
                    .unwrap();
                assert_eq!(first.written_pages, len as usize / 64);
                let meta = adapter.into_page_meta();
                let mut adapter =
                    MuseHybridAdapter::new(&mut engine, &id, MUSE_V2_PAGE_TOKENS, prompt.clone())
                        .unwrap()
                        .with_page_meta(meta)
                        .unwrap();
                adapter.set_sampler(Some(sampler()));
                let again = store
                    .save_pinned(&mut adapter, Some(first.ckpt_id), None, tier)
                    .unwrap();
                assert_eq!(again.written_pages, 0);
                drop(adapter);
                let expected = continuation(&mut engine);

                // Overwrite every slot that the checkpoint covers.
                engine.reset_caches().unwrap();
                engine.prefill(&vec![42; 3000]).unwrap();
                let mut adapter =
                    MuseHybridAdapter::new(&mut engine, &id, MUSE_V2_PAGE_TOKENS, Vec::new())
                        .unwrap();
                store
                    .restore_by_selector(V2Selector::Tag("a"), &mut adapter, tier, false)
                    .unwrap();
                assert_eq!(adapter.committed_tokens(), prompt);
                assert_eq!(adapter.export_sampler(), Some(sampler()));
                drop(adapter);
                assert_eq!(engine.resident(), prompt);
                assert!(
                    continuation(&mut engine) == expected,
                    "continuation differs: nvfp4={nvfp4} len={len}"
                );

                let mut adapter =
                    MuseHybridAdapter::new(&mut engine, &id, MUSE_V2_PAGE_TOKENS, Vec::new())
                        .unwrap();
                adapter.abort_and_invalidate();
                drop(adapter);
                assert_eq!(engine.pos(), 0);
            }
        }
    }
}
