//! Qwen4 side of the `.bssd` v2 cache: full QSA pages move one at a time through a
//! single page-sized staging buffer, and everything else travels as one compact
//! mutable-state payload.
//!
//! The adapter only moves state. After [`HybridPageSource::finish_restore`] the caller
//! still publishes the restored position to its engine and drafter.

use std::cell::RefCell;
use std::mem::ManuallyDrop;

use bare_cuda::ffi::memory::RegisteredStagingBuffer;
use bare_cuda::{copy_device_async, copy_from_device_sync, copy_to_device_sync, CudaStream};
use sha2::{Digest, Sha256};

use crate::prefix_cache::ssd_cache::format::{
    ArchKind, BareCompatSpec, ExecModeWire, KvFormat, LeReader, LeWriter, SamplerWire, PAGE_ALIGN,
};
use crate::prefix_cache::ssd_cache::page_state::{PageMetaTable, ScopedPageId};
use crate::qwen4_batch::{Qwen4LaneState, Qwen4PagedKvPool};
use crate::qwen4_cache::{Qwen4DeviceStateView, Qwen4DrafterStateView};

pub use crate::prefix_cache::ssd_cache::v2_store::HybridPageSource;

/// Bump whenever the mutable-state encoding or the page byte order changes.
pub const MUTABLE_STATE_VERSION: u32 = 1;
const MUTABLE_STATE_MAGIC: &[u8; 4] = b"Q4MS";
/// ```text
/// 0   [u8; 4] magic "Q4MS"       16  u16  tail_kv_tokens
/// 4   u32     version            18  [u8; 6] reserved
/// 8   u64     pos                24  u64  bytes after this header
/// ```
pub const MUTABLE_STATE_HEADER_BYTES: usize = 32;
const LAYOUT_DOMAIN: &[u8] = b"BARE-QWEN4-BSSD-V2-LAYOUT\0";

// State bytes are copied to and from the device unchanged.
const _: () = assert!(cfg!(target_endian = "little"));

fn cuda_error(error: bare_cuda::CudaError) -> String {
    error.to_string()
}

fn product(factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |size, &n| size.checked_mul(n))
        .ok_or_else(|| "Qwen4 v2 state size overflow".into())
}

fn expect_eq<T: PartialEq + std::fmt::Display>(what: &str, got: T, want: T) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("Qwen4 v2 {what}: got {got}, expected {want}"))
    }
}

/// State dimensions, free of device pointers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MutableLayout {
    pub vocab_size: usize,
    pub num_linear: usize,
    pub num_qsa: usize,
    pub num_ple: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub conv_dim: usize,
    pub ssm_heads: usize,
    pub ssm_dim: usize,
    pub page_size: usize,
    /// `(num_layers, ring_len, row_bytes)`.
    pub drafter: Option<(usize, usize, usize)>,
}

impl Qwen4MutableLayout {
    pub fn from_view(view: &Qwen4DeviceStateView, page_size: usize) -> Self {
        Self {
            vocab_size: view.vocab_size,
            num_linear: view.num_linear,
            num_qsa: view.num_qsa,
            num_ple: view.num_ple,
            kv_heads: view.kv_heads,
            head_dim: view.head_dim,
            indexer_head_dim: view.indexer_head_dim,
            indexer_compress_ratio: view.indexer_compress_ratio,
            conv_dim: view.conv_dim,
            ssm_heads: view.ssm_heads,
            ssm_dim: view.ssm_dim,
            page_size,
            drafter: view
                .drafter
                .as_ref()
                .map(|d| (d.k_ptrs.len(), d.ring_len, d.row_bytes)),
        }
    }

    /// Bytes of one token's K row (or V row) in one QSA layer.
    pub fn kv_row_bytes(&self) -> Result<usize, String> {
        product(&[self.kv_heads, self.head_dim, 2])
    }

    fn tail_kv_tokens(&self, pos: usize) -> Result<u16, String> {
        if self.page_size == 0 {
            return Err("Qwen4 v2 page size is zero".into());
        }
        u16::try_from(pos % self.page_size).map_err(|_| "Qwen4 v2 page size is too large".into())
    }

    fn sha256(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(LAYOUT_DOMAIN);
        hash.update(MUTABLE_STATE_VERSION.to_le_bytes());
        for n in [
            self.num_linear,
            self.num_qsa,
            self.num_ple,
            self.vocab_size,
            self.conv_dim,
            self.ssm_heads,
            self.ssm_dim,
            self.indexer_head_dim,
            self.indexer_compress_ratio,
            self.kv_heads,
            self.head_dim,
            self.page_size,
        ] {
            hash.update((n as u64).to_le_bytes());
        }
        hash.update([u8::from(self.drafter.is_some())]);
        if let Some((layers, ring_len, row_bytes)) = self.drafter {
            for n in [layers, ring_len, row_bytes] {
                hash.update((n as u64).to_le_bytes());
            }
        }
        hash.finalize().into()
    }
}

/// Unpadded bytes of one page: K then V for each QSA layer.
pub fn qwen4_raw_page_bytes(
    num_qsa: usize,
    page_size: usize,
    kv_row_bytes: usize,
) -> Result<u32, String> {
    u32::try_from(product(&[num_qsa, 2, page_size, kv_row_bytes])?)
        .map_err(|_| "Qwen4 v2 page does not fit in u32".into())
}

/// Size of the adapter's only staging buffer, which is one stored page.
pub fn qwen4_staging_bytes(
    num_qsa: usize,
    page_size: usize,
    kv_row_bytes: usize,
) -> Result<usize, String> {
    qwen4_raw_page_bytes(num_qsa, page_size, kv_row_bytes)?
        .checked_next_multiple_of(PAGE_ALIGN as u32)
        .map(|bytes| bytes as usize)
        .ok_or_else(|| "Qwen4 v2 stored page does not fit in u32".into())
}

/// Compatibility inputs that the state layout cannot supply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4CompatIdentity {
    pub exec_mode: ExecModeWire,
    /// [`crate::prefix_cache::ssd_cache::format::quant_flags`] bits.
    pub quant_flags: u32,
    pub sm_arch_code: u32,
    pub model_fingerprint: [u8; 16],
    pub adapter_fp: [u8; 16],
    pub drafter_fp: [u8; 16],
    pub runtime_build_sha256: [u8; 32],
}

pub fn qwen4_compat_spec(
    layout: &Qwen4MutableLayout,
    identity: &Qwen4CompatIdentity,
) -> Result<BareCompatSpec, String> {
    let narrow = |name: &str, n: usize| {
        u16::try_from(n).map_err(|_| format!("Qwen4 v2 {name} {n} does not fit in u16"))
    };
    let row_bytes = layout.kv_row_bytes()?;
    let head_dim = narrow("head_dim", layout.head_dim)?;
    let spec = BareCompatSpec {
        arch_kind: ArchKind::Qwen4Moe,
        kv_format: KvFormat::Bf16,
        exec_mode: identity.exec_mode,
        quant_flags: identity.quant_flags,
        num_global_layers: narrow("num_qsa", layout.num_qsa)?,
        num_kv_heads: narrow("kv_heads", layout.kv_heads)?,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        page_tokens: narrow("page_size", layout.page_size)?,
        raw_page_bytes: qwen4_raw_page_bytes(layout.num_qsa, layout.page_size, row_bytes)?,
        stored_page_bytes: qwen4_staging_bytes(layout.num_qsa, layout.page_size, row_bytes)? as u32,
        sm_arch_code: identity.sm_arch_code,
        model_fingerprint: identity.model_fingerprint,
        adapter_fp: identity.adapter_fp,
        drafter_fp: identity.drafter_fp,
        layout_sha256: layout.sha256(),
        runtime_build_sha256: identity.runtime_build_sha256,
    };
    spec.validate().map_err(|e| e.to_string())?;
    Ok(spec)
}

/// Byte size of each kind of region at one position.
struct RegionSizes {
    logits: usize,
    conv: usize,
    ssm: usize,
    block_keys: usize,
    raw_tail: usize,
    ple_tokens: usize,
    ple_conv: usize,
    drafter_layers: usize,
    ring: usize,
    tail_kv: usize,
}

impl RegionSizes {
    fn new(layout: &Qwen4MutableLayout, pos: usize) -> Result<Self, String> {
        let ratio = layout.indexer_compress_ratio;
        if ratio == 0 {
            return Err("Qwen4 v2 indexer compression ratio is zero".into());
        }
        let tail = layout.tail_kv_tokens(pos)? as usize;
        let (drafter_layers, ring_len, row_bytes) = layout.drafter.unwrap_or_default();
        Ok(Self {
            logits: product(&[layout.vocab_size, 4])?,
            conv: product(&[3, layout.conv_dim, 2])?,
            ssm: product(&[layout.ssm_heads, layout.ssm_dim, layout.ssm_dim, 4])?,
            block_keys: product(&[pos.div_ceil(ratio), layout.indexer_head_dim, 2])?,
            raw_tail: product(&[pos % ratio, layout.indexer_head_dim, 2])?,
            ple_tokens: 2 * 4,
            ple_conv: product(&[9, layout.conv_dim, 2])?,
            drafter_layers,
            ring: product(&[ring_len, row_bytes])?,
            tail_kv: product(&[tail, layout.kv_row_bytes()?])?,
        })
    }

    /// Payload bytes, without allocating anything proportional to the layout.
    fn total(&self, layout: &Qwen4MutableLayout) -> Result<usize, String> {
        [
            (1, self.logits),
            (layout.num_linear, self.conv),
            (layout.num_linear, self.ssm),
            (layout.num_qsa, self.block_keys),
            (layout.num_qsa, self.raw_tail),
            (layout.num_ple, self.ple_tokens),
            (layout.num_ple, self.ple_conv),
            (self.drafter_layers, self.ring),
            (self.drafter_layers, self.ring),
            (layout.num_qsa, self.tail_kv),
            (layout.num_qsa, self.tail_kv),
        ]
        .iter()
        .try_fold(0usize, |total, &(count, bytes)| {
            total
                .checked_add(product(&[count, bytes])?)
                .ok_or_else(|| "Qwen4 v2 state size overflow".into())
        })
    }
}

/// Everything in a checkpoint except full QSA pages, as little-endian device bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen4MutableState {
    /// F32 `[vocab_size]`.
    pub logits: Vec<u8>,
    /// BF16 `[3, conv_dim]` per linear layer.
    pub linear_conv: Vec<Vec<u8>>,
    /// F32 `[ssm_heads, ssm_dim, ssm_dim]` per linear layer.
    pub linear_ssm: Vec<Vec<u8>>,
    /// BF16 `[ceil(pos / ratio), indexer_head_dim]` per QSA layer.
    pub indexer_block_keys: Vec<Vec<u8>>,
    /// BF16 `[pos % ratio, indexer_head_dim]` per QSA layer.
    pub indexer_raw_tail: Vec<Vec<u8>>,
    /// U32 `[2]` per PLE layer.
    pub ple_token_hist: Vec<Vec<u8>>,
    /// BF16 `[9, conv_dim]` per PLE layer.
    pub ple_conv_hist: Vec<Vec<u8>>,
    /// `[ring_len * row_bytes]` per drafter layer; empty without a drafter.
    pub drafter_k: Vec<Vec<u8>>,
    pub drafter_v: Vec<Vec<u8>>,
    /// BF16 `[pos % page_size, kv_heads, head_dim]` per QSA layer.
    pub tail_qsa_k: Vec<Vec<u8>>,
    pub tail_qsa_v: Vec<Vec<u8>>,
}

/// Interleaves two per-layer lists as `a0, b0, a1, b1, ...`.
fn interleave<T>(
    a: impl IntoIterator<Item = T>,
    b: impl IntoIterator<Item = T>,
) -> impl Iterator<Item = T> {
    a.into_iter().zip(b).flat_map(|(a, b)| [a, b])
}

impl Qwen4MutableState {
    /// Zeroed state with every region at its size for `pos`.
    pub fn zeroed(layout: &Qwen4MutableLayout, pos: usize) -> Result<Self, String> {
        let sizes = RegionSizes::new(layout, pos)?;
        sizes.total(layout)?;
        let per = |count: usize, bytes: usize| vec![vec![0; bytes]; count];
        Ok(Self {
            logits: vec![0; sizes.logits],
            linear_conv: per(layout.num_linear, sizes.conv),
            linear_ssm: per(layout.num_linear, sizes.ssm),
            indexer_block_keys: per(layout.num_qsa, sizes.block_keys),
            indexer_raw_tail: per(layout.num_qsa, sizes.raw_tail),
            ple_token_hist: per(layout.num_ple, sizes.ple_tokens),
            ple_conv_hist: per(layout.num_ple, sizes.ple_conv),
            drafter_k: per(sizes.drafter_layers, sizes.ring),
            drafter_v: per(sizes.drafter_layers, sizes.ring),
            tail_qsa_k: per(layout.num_qsa, sizes.tail_kv),
            tail_qsa_v: per(layout.num_qsa, sizes.tail_kv),
        })
    }

    fn check(&self, layout: &Qwen4MutableLayout, pos: usize) -> Result<(), String> {
        let sizes = RegionSizes::new(layout, pos)?;
        expect_eq("logits bytes", self.logits.len(), sizes.logits)?;
        for (name, regions, count, bytes) in [
            (
                "linear_conv",
                &self.linear_conv,
                layout.num_linear,
                sizes.conv,
            ),
            ("linear_ssm", &self.linear_ssm, layout.num_linear, sizes.ssm),
            (
                "indexer_block_keys",
                &self.indexer_block_keys,
                layout.num_qsa,
                sizes.block_keys,
            ),
            (
                "indexer_raw_tail",
                &self.indexer_raw_tail,
                layout.num_qsa,
                sizes.raw_tail,
            ),
            (
                "ple_token_hist",
                &self.ple_token_hist,
                layout.num_ple,
                sizes.ple_tokens,
            ),
            (
                "ple_conv_hist",
                &self.ple_conv_hist,
                layout.num_ple,
                sizes.ple_conv,
            ),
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
            (
                "tail_qsa_k",
                &self.tail_qsa_k,
                layout.num_qsa,
                sizes.tail_kv,
            ),
            (
                "tail_qsa_v",
                &self.tail_qsa_v,
                layout.num_qsa,
                sizes.tail_kv,
            ),
        ] {
            expect_eq(&format!("{name} layers"), regions.len(), count)?;
            for region in regions {
                expect_eq(&format!("{name} bytes"), region.len(), bytes)?;
            }
        }
        Ok(())
    }

    /// Every region in wire order. `device_regions` must use the same order.
    fn regions(&self) -> impl Iterator<Item = &Vec<u8>> {
        std::iter::once(&self.logits)
            .chain(interleave(&self.linear_conv, &self.linear_ssm))
            .chain(interleave(&self.indexer_block_keys, &self.indexer_raw_tail))
            .chain(interleave(&self.ple_token_hist, &self.ple_conv_hist))
            .chain(interleave(&self.drafter_k, &self.drafter_v))
            .chain(interleave(&self.tail_qsa_k, &self.tail_qsa_v))
    }

    fn regions_mut(&mut self) -> impl Iterator<Item = &mut Vec<u8>> {
        std::iter::once(&mut self.logits)
            .chain(interleave(&mut self.linear_conv, &mut self.linear_ssm))
            .chain(interleave(
                &mut self.indexer_block_keys,
                &mut self.indexer_raw_tail,
            ))
            .chain(interleave(
                &mut self.ple_token_hist,
                &mut self.ple_conv_hist,
            ))
            .chain(interleave(&mut self.drafter_k, &mut self.drafter_v))
            .chain(interleave(&mut self.tail_qsa_k, &mut self.tail_qsa_v))
    }
}

/// Encoded size, header included.
pub fn qwen4_mutable_state_bytes(layout: &Qwen4MutableLayout, pos: usize) -> Result<usize, String> {
    RegionSizes::new(layout, pos)?
        .total(layout)?
        .checked_add(MUTABLE_STATE_HEADER_BYTES)
        .ok_or_else(|| "Qwen4 v2 state size overflow".into())
}

/// Encodes `state` into `dst`, which must be exactly [`qwen4_mutable_state_bytes`] long.
pub fn pack_qwen4_mutable_state(
    layout: &Qwen4MutableLayout,
    pos: usize,
    state: &Qwen4MutableState,
    dst: &mut [u8],
) -> Result<usize, String> {
    state.check(layout, pos)?;
    let total = qwen4_mutable_state_bytes(layout, pos)?;
    expect_eq("mutable state buffer bytes", dst.len(), total)?;
    let mut w = LeWriter::with_capacity(MUTABLE_STATE_HEADER_BYTES);
    w.bytes(MUTABLE_STATE_MAGIC);
    w.u32(MUTABLE_STATE_VERSION);
    w.u64(pos as u64);
    w.u16(layout.tail_kv_tokens(pos)?);
    w.zero_to(24);
    w.u64((total - MUTABLE_STATE_HEADER_BYTES) as u64);
    let (header, mut rest) = dst.split_at_mut(MUTABLE_STATE_HEADER_BYTES);
    header.copy_from_slice(&w.into_vec());
    for region in state.regions() {
        let (head, tail) = rest.split_at_mut(region.len());
        head.copy_from_slice(region);
        rest = tail;
    }
    Ok(total)
}

/// Decodes a payload saved at `expected_pos`; anything but an exact match is an error.
pub fn unpack_qwen4_mutable_state(
    layout: &Qwen4MutableLayout,
    expected_pos: usize,
    src: &[u8],
) -> Result<Qwen4MutableState, String> {
    let wire = |e: crate::prefix_cache::ssd_cache::format::FormatError| {
        format!("Qwen4 v2 mutable state: {e}")
    };
    let mut r = LeReader::new(src);
    if r.bytes(4).map_err(wire)? != MUTABLE_STATE_MAGIC {
        return Err("Qwen4 v2 mutable state: bad magic".into());
    }
    expect_eq(
        "mutable state version",
        r.u32().map_err(wire)?,
        MUTABLE_STATE_VERSION,
    )?;
    expect_eq(
        "mutable state pos",
        r.u64().map_err(wire)?,
        expected_pos as u64,
    )?;
    let tail = layout.tail_kv_tokens(expected_pos)?;
    expect_eq("mutable state tail_kv_tokens", r.u16().map_err(wire)?, tail)?;
    r.zeros(6).map_err(wire)?;
    let payload = qwen4_mutable_state_bytes(layout, expected_pos)? - MUTABLE_STATE_HEADER_BYTES;
    expect_eq(
        "mutable state payload bytes",
        r.u64().map_err(wire)?,
        payload as u64,
    )?;
    // Checked before allocating, so a short file cannot request a large state.
    expect_eq("mutable state remaining bytes", r.remaining(), payload)?;
    let mut state = Qwen4MutableState::zeroed(layout, expected_pos)?;
    for region in state.regions_mut() {
        let bytes = r.bytes(region.len()).map_err(wire)?;
        region.copy_from_slice(bytes);
    }
    Ok(state)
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
            "Qwen4 v2 tail of {tail} tokens fills a {page_size}-token page"
        ));
    }
    let rows = product(&[full_page_count, page_size])?
        .checked_add(tail)
        .ok_or("Qwen4 v2 token count overflow")?;
    expect_eq("committed token count", tokens, rows)?;
    if rows == 0 {
        return Err("Qwen4 v2 checkpoint is empty".into());
    }
    if rows > max_seq_len {
        return Err(format!(
            "Qwen4 v2 checkpoint of {rows} tokens exceeds context {max_seq_len}"
        ));
    }
    Ok(())
}

struct PendingRestore {
    tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    pages_received: Vec<bool>,
    state_received: bool,
}

pub const QWEN4_V2_PAGE_TOKENS: usize = 64;

/// Only the addressing and allocation policy differ. The wire layout, staging
/// copies, mutable regions and restore state machine are shared.
pub type Qwen4HybridAdapter<'a> = Qwen4Adapter<'a, PagedStorage<'a>>;
pub type Qwen4ContiguousAdapter<'a> = Qwen4Adapter<'a, ContiguousStorage<'a>>;

pub struct PagedStorage<'a> {
    pool: &'a mut Qwen4PagedKvPool,
    state: &'a mut Qwen4LaneState,
    lane: usize,
}

pub struct ContiguousStorage<'a> {
    engine: &'a crate::qwen4_engine::Qwen4Engine,
    view: Qwen4DeviceStateView,
    capacity: usize,
    meta: PageMetaTable,
}

trait Storage {
    fn capacity(&self) -> usize;
    fn meta(&self) -> &PageMetaTable;
    fn meta_mut(&mut self) -> &mut PageMetaTable;
    fn physical(&self, logical: usize) -> Option<u32>;
    fn kv(&self, layer: usize) -> Option<(u64, u64)>;
    fn prepare(&mut self, rows: usize, stream: &CudaStream) -> Result<(), String>;
    fn upload(&self, copy: impl FnOnce() -> Result<(), String>) -> Result<(), String>;
    fn abort(&mut self, stream: &CudaStream);
}

impl Storage for PagedStorage<'_> {
    fn capacity(&self) -> usize {
        self.state.max_seq_len()
    }
    fn meta(&self) -> &PageMetaTable {
        self.pool.page_meta_table()
    }
    fn meta_mut(&mut self) -> &mut PageMetaTable {
        self.pool.page_meta_table_mut()
    }
    fn physical(&self, logical: usize) -> Option<u32> {
        self.pool.lane_pages(self.lane)?.get(logical).map(|&p| p as u32)
    }
    fn kv(&self, layer: usize) -> Option<(u64, u64)> {
        self.pool.layer_kv_ptrs(layer)
    }
    fn prepare(&mut self, rows: usize, stream: &CudaStream) -> Result<(), String> {
        self.state.check_uploads_idle()?;
        self.pool.truncate(self.lane, 0, stream)?;
        self.pool.reserve(self.lane, rows, stream)
    }
    fn upload(&self, copy: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        self.state.upload_checkpoint(copy)
    }
    fn abort(&mut self, stream: &CudaStream) {
        let _ = self.state.reset(stream);
        if self.pool.truncate(self.lane, 0, stream).is_err() {
            for phys in self.pool.lane_pages(self.lane).unwrap_or_default().to_vec() {
                let _ = self.meta_mut().bump_slot(phys as u32);
            }
        }
    }
}

impl Storage for ContiguousStorage<'_> {
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn meta(&self) -> &PageMetaTable {
        &self.meta
    }
    fn meta_mut(&mut self) -> &mut PageMetaTable {
        &mut self.meta
    }
    fn physical(&self, logical: usize) -> Option<u32> {
        (logical < self.meta.len()).then_some(logical as u32)
    }
    fn kv(&self, layer: usize) -> Option<(u64, u64)> {
        Some((
            *self.view.qsa_k_bf16.get(layer)?,
            *self.view.qsa_v_bf16.get(layer)?,
        ))
    }
    fn prepare(&mut self, rows: usize, stream: &CudaStream) -> Result<(), String> {
        stream.synchronize().map_err(cuda_error)?;
        self.meta.reset_all();
        // The scatters write K, V and block keys directly, so back all `rows` now.
        self.engine.prepare_restore(rows)
    }
    fn upload(&self, copy: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        let result = copy();
        let drained = CudaStream::synchronize_default().map_err(cuda_error);
        result.and(drained)
    }
    fn abort(&mut self, _: &CudaStream) {
        self.meta.reset_all();
    }
}

/// One lane's state as a [`HybridPageSource`].
///
/// `stream` must be the stream that last used the lane, with its CUDA context current.
/// While a restore is in progress the geometry methods describe the checkpoint being
/// restored, and `committed_tokens` is empty until `finish_restore` succeeds. On any
/// restore error, call `abort_and_invalidate`.
pub struct Qwen4Adapter<'a, S> {
    storage: S,
    view: Qwen4DeviceStateView,
    stream: &'a CudaStream,
    compat: BareCompatSpec,
    layout: Qwen4MutableLayout,
    committed_tokens: Vec<u32>,
    sampler: Option<SamplerWire>,
    /// `None` once a failed synchronize left copies that may still use the buffer.
    /// The cell also keeps the adapter `!Sync`, as gathers share the buffer.
    staging: RefCell<Option<RegisteredStagingBuffer>>,
    mutable_bytes: usize,
    pending: Option<PendingRestore>,
}

impl<'a> Qwen4HybridAdapter<'a> {
    fn layout_for(view: &Qwen4DeviceStateView, page_size: usize) -> Qwen4MutableLayout {
        Qwen4MutableLayout::from_view(view, page_size)
    }

    /// `committed_tokens` is the history whose state the lane currently holds (empty for
    /// a lane that will only be restored into).
    pub fn new(
        pool: &'a mut Qwen4PagedKvPool,
        lane_state: &'a mut Qwen4LaneState,
        lane: usize,
        stream: &'a CudaStream,
        drafter: Option<Qwen4DrafterStateView>,
        identity: &Qwen4CompatIdentity,
        committed_tokens: Vec<u32>,
    ) -> Result<Self, String> {
        if let Some(d) = &drafter {
            expect_eq("drafter V rings", d.v_ptrs.len(), d.k_ptrs.len())?;
        }
        let pos = committed_tokens.len();
        let layout =
            Self::layout_for(&lane_state.view(pos, drafter.clone()), pool.page_size());
        expect_eq("QSA layers", layout.num_qsa, pool.num_layers())?;
        expect_eq("KV row bytes", layout.kv_row_bytes()?, pool.kv_row_bytes())?;
        let compat = qwen4_compat_spec(&layout, identity)?;
        let pages = pool.lane_pages(lane).ok_or("invalid Qwen4 lane index")?;
        if pos > lane_state.max_seq_len() || pos.div_ceil(layout.page_size) > pages.len() {
            return Err("Qwen4 v2 committed tokens exceed the lane's pages".into());
        }
        let mutable_bytes = qwen4_mutable_state_bytes(&layout, pos)?;
        let staging =
            RegisteredStagingBuffer::new(compat.stored_page_bytes as usize).map_err(cuda_error)?;
        Ok(Self {
            view: lane_state.view(pos, drafter),
            storage: PagedStorage {
                pool,
                state: lane_state,
                lane,
            },
            stream,
            compat,
            layout,
            committed_tokens,
            sampler: None,
            staging: RefCell::new(Some(staging)),
            mutable_bytes,
            pending: None,
        })
    }

}

impl<'a> Qwen4ContiguousAdapter<'a> {
    pub fn layout_for(view: &Qwen4DeviceStateView) -> Qwen4MutableLayout {
        Qwen4MutableLayout::from_view(view, QWEN4_V2_PAGE_TOKENS)
    }

    /// Borrow the engine and drafter for the entire lifetime of their device addresses.
    pub fn with_page_meta(
        engine: &'a mut crate::qwen4_engine::Qwen4Engine,
        drafter: Option<&'a mut crate::DFlash2Engine>,
        identity: &Qwen4CompatIdentity,
        meta: PageMetaTable,
    ) -> Result<Self, String> {
        use crate::BareModelEngine;
        // Held exclusively for `'a`, but the adapter itself only needs to share it.
        let engine: &'a crate::qwen4_engine::Qwen4Engine = engine;
        engine.ctx().set_current().map_err(cuda_error)?;
        let view = engine.state_view(drafter.as_deref())?;
        let capacity = engine.max_seq_len();
        let pos = engine.tokens().len();
        expect_eq("committed position", view.pos, pos)?;
        expect_eq("page slots", meta.len(), capacity.div_ceil(QWEN4_V2_PAGE_TOKENS))?;
        expect_eq("K layers", view.qsa_k_bf16.len(), view.num_qsa)?;
        expect_eq("V layers", view.qsa_v_bf16.len(), view.num_qsa)?;
        let layout = Self::layout_for(&view);
        let compat = qwen4_compat_spec(&layout, identity)?;
        let staging = RegisteredStagingBuffer::new(compat.stored_page_bytes as usize).map_err(cuda_error)?;
        Ok(Self {
            storage: ContiguousStorage {
                engine,
                view: view.clone(),
                capacity,
                meta,
            },
            view,
            stream: engine.stream(),
            committed_tokens: engine.tokens().to_vec(),
            sampler: None,
            mutable_bytes: qwen4_mutable_state_bytes(&layout, pos)?,
            layout,
            compat,
            staging: RefCell::new(Some(staging)),
            pending: None,
        })
    }

    pub fn into_page_meta(self) -> PageMetaTable {
        self.storage.meta
    }

    pub fn invalidate_from_pos(&mut self, pos: usize) {
        invalidate_from_pos(&mut self.storage.meta, pos);
    }

    pub fn invalidate_all(&mut self) {
        self.storage.meta.reset_all();
    }
}

/// Expire the partial page too, since its suffix will be overwritten.
pub fn invalidate_from_pos(meta: &mut PageMetaTable, pos: usize) {
    for slot in pos / QWEN4_V2_PAGE_TOKENS..meta.len() {
        meta.bump_slot(slot as u32).expect("slot in page table");
    }
}

impl<S> Qwen4Adapter<'_, S> {
    /// Sets the sampler that the next checkpoint should record.
    pub fn set_sampler(&mut self, sampler: Option<SamplerWire>) {
        self.sampler = sampler;
    }

    /// Tokens described by the geometry methods.
    fn pos(&self) -> usize {
        self.pending
            .as_ref()
            .map_or(self.committed_tokens.len(), |p| p.tokens.len())
    }

    fn physical_page(&self, logical_page: usize) -> Result<u32, String>
    where
        S: Storage,
    {
        self.storage
            .physical(logical_page)
            .ok_or_else(|| format!("Qwen4 v2 page {logical_page} is not assigned"))
    }

    /// Resolves a full page and checks that `id` still names its contents.
    fn checked_page(&self, logical_page: usize, id: ScopedPageId) -> Result<u32, String>
    where
        S: Storage,
    {
        let current = self.scoped_page_id(logical_page)?;
        if current != id {
            return Err(format!(
                "Qwen4 v2 page {logical_page} is {current:?}, not {id:?}"
            ));
        }
        Ok(current.slot)
    }

    /// Queues copies between `staging` (raw page layout) and one physical page.
    fn queue_page_copies(&self, staging: u64, phys: u32, restore: bool) -> Result<(), String>
    where
        S: Storage,
    {
        let bytes = self.layout.page_size * self.layout.kv_row_bytes()?;
        let mut host = staging;
        for layer in 0..self.layout.num_qsa {
            let (k, v) = self.storage.kv(layer)
                .ok_or("invalid Qwen4 QSA layer")?;
            for base in [k, v] {
                let device = base + phys as u64 * bytes as u64;
                let (dst, src) = if restore {
                    (device, host)
                } else {
                    (host, device)
                };
                copy_device_async(dst, src, bytes, self.stream).map_err(cuda_error)?;
                host += bytes as u64;
            }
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
        let mut slot = self.staging.borrow_mut();
        let staging = slot
            .take()
            .ok_or("Qwen4 v2 staging buffer was lost to a failed synchronize")?;
        let mut staging = ManuallyDrop::new(staging);
        let queued = queue(&mut staging);
        self.stream.synchronize().map_err(cuda_error)?;
        let staging = slot.insert(ManuallyDrop::into_inner(staging));
        queued?;
        finish(staging);
        Ok(())
    }

    /// Device address of every mutable region, in `Qwen4MutableState::regions` order.
    fn device_regions(&self) -> Result<Vec<u64>, String>
    where
        S: Storage,
    {
        let pos = self.pos();
        let view = self.view.clone();
        let mut out = vec![view.logits_ptr];
        out.extend(interleave(view.linear_conv_bf16, view.linear_ssm_f32));
        out.extend(interleave(
            view.qsa_indexer_block_keys_bf16,
            view.qsa_indexer_raw_tail_bf16,
        ));
        out.extend(interleave(view.ple_token_hist_u32, view.ple_conv_hist_bf16));
        if let Some(d) = view.drafter {
            out.extend(interleave(d.k_ptrs, d.v_ptrs));
        }
        let page_size = self.layout.page_size;
        // An aligned position has no tail page; its zero-byte regions are never copied.
        let tail_offset = if pos.is_multiple_of(page_size) {
            0
        } else {
            self.physical_page(pos / page_size)? as u64
                * (page_size * self.layout.kv_row_bytes()?) as u64
        };
        for layer in 0..self.layout.num_qsa {
            let (k, v) = self.storage.kv(layer)
                .ok_or("invalid Qwen4 QSA layer")?;
            out.extend([k + tail_offset, v + tail_offset]);
        }
        Ok(out)
    }
}

impl<S: Storage> HybridPageSource for Qwen4Adapter<'_, S> {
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
        // `qwen4_compat_spec` checked that the page size fits.
        (self.pos() % self.layout.page_size) as u16
    }

    fn scoped_page_id(&self, logical_page: usize) -> Result<ScopedPageId, String> {
        if logical_page >= self.full_page_count() {
            return Err(format!("Qwen4 v2 page {logical_page} is not a full page"));
        }
        self.storage
            .meta()
            .current_id(self.physical_page(logical_page)?)
            .map_err(|e| e.to_string())
    }

    fn page_meta_table(&self) -> &PageMetaTable {
        self.storage.meta()
    }

    fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
        self.storage.meta_mut()
    }

    fn gather_full_page(
        &self,
        logical_page: usize,
        expected_id: ScopedPageId,
        dst_aligned: &mut [u8],
    ) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("Qwen4 v2 gather during a restore".into());
        }
        let phys = self.checked_page(logical_page, expected_id)?;
        let stored = self.compat.stored_page_bytes as usize;
        expect_eq("page buffer bytes", dst_aligned.len(), stored)?;
        let (page, padding) = dst_aligned.split_at_mut(self.compat.raw_page_bytes as usize);
        self.with_staging(
            |staging| self.queue_page_copies(staging.device_ptr(), phys, false),
            |staging| page.copy_from_slice(&staging.as_slice()[..page.len()]),
        )?;
        padding.fill(0);
        Ok(())
    }

    fn mutable_state_bytes(&self) -> usize {
        self.mutable_bytes
    }

    fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("Qwen4 v2 gather during a restore".into());
        }
        if self.committed_tokens.is_empty() {
            return Err("Qwen4 v2 lane has no committed state".into());
        }
        expect_eq("mutable state buffer bytes", dst.len(), self.mutable_bytes)?;
        let pos = self.pos();
        let mut state = Qwen4MutableState::zeroed(&self.layout, pos)?;
        let sources = self.device_regions()?;
        self.stream.synchronize().map_err(cuda_error)?;
        for (region, ptr) in state.regions_mut().zip(sources) {
            copy_from_device_sync(region, ptr).map_err(cuda_error)?;
        }
        pack_qwen4_mutable_state(&self.layout, pos, &state, dst).map(|_| ())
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
            return Err("Qwen4 v2 restore is already in progress".into());
        }
        let rows = committed_tokens.len();
        check_restore_shape(
            rows,
            full_page_count,
            tail_kv_tokens,
            self.layout.page_size,
            self.storage.capacity(),
        )?;
        let mutable_bytes = qwen4_mutable_state_bytes(&self.layout, rows)?;

        // Release the lane's old pages first. Reusing them in place would keep their
        // generations and backing while the restore overwrites their contents.
        let reserved = self.storage.prepare(rows, self.stream);
        if let Err(error) = reserved {
            self.abort_and_invalidate();
            return Err(error);
        }
        self.committed_tokens.clear();
        self.sampler = None;
        self.mutable_bytes = mutable_bytes;
        self.pending = Some(PendingRestore {
            tokens: committed_tokens.to_vec(),
            sampler: sampler.cloned(),
            pages_received: vec![false; full_page_count],
            state_received: false,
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
            return Err("Qwen4 v2 scatter without a restore in progress".into());
        }
        let phys = self.checked_page(logical_page, target_id)?;
        let stored = self.compat.stored_page_bytes as usize;
        expect_eq("page buffer bytes", src_aligned.len(), stored)?;
        self.with_staging(
            |staging| {
                staging.as_mut_slice()[..stored].copy_from_slice(src_aligned);
                self.queue_page_copies(staging.device_ptr(), phys, true)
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
            return Err("Qwen4 v2 scatter without a restore in progress".into());
        }
        let state = unpack_qwen4_mutable_state(&self.layout, self.pos(), src)?;
        let targets = self.device_regions()?;
        self.stream.synchronize().map_err(cuda_error)?;
        self.storage.upload(|| {
            for (region, ptr) in state.regions().zip(targets) {
                copy_to_device_sync(ptr, region).map_err(cuda_error)?;
            }
            Ok(())
        })?;
        if let Some(pending) = &mut self.pending {
            pending.state_received = true;
        }
        Ok(())
    }

    fn finish_restore(&mut self) -> Result<(), String> {
        let pending = self
            .pending
            .as_ref()
            .ok_or("Qwen4 v2 finish without a restore in progress")?;
        if let Some(page) = pending.pages_received.iter().position(|&got| !got) {
            return Err(format!("Qwen4 v2 restore is missing page {page}"));
        }
        if !pending.state_received {
            return Err("Qwen4 v2 restore is missing the mutable state".into());
        }
        self.stream.synchronize().map_err(cuda_error)?;
        if let Some(pending) = self.pending.take() {
            self.committed_tokens = pending.tokens;
            self.sampler = pending.sampler;
        }
        Ok(())
    }

    fn abort_and_invalidate(&mut self) {
        // Each step is best effort: a failure must not keep the others from running.
        self.storage.abort(self.stream);
        if let Some(d) = &self.view.drafter {
            let zeroes = vec![0; d.ring_len * d.row_bytes];
            for &ptr in d.k_ptrs.iter().chain(&d.v_ptrs) {
                let _ = copy_to_device_sync(ptr, &zeroes);
            }
        }
        self.committed_tokens.clear();
        self.sampler = None;
        self.pending = None;
        self.mutable_bytes = qwen4_mutable_state_bytes(&self.layout, 0).unwrap_or(0);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::prefix_cache::ssd_cache::page_state::{PageBackingState, PageStateError};
    use crate::qwen4_batch::PageSlots;

    fn qwen4_like(page_size: usize) -> Qwen4MutableLayout {
        Qwen4MutableLayout {
            vocab_size: 248_320,
            num_linear: 30,
            num_qsa: 10,
            num_ple: 1,
            kv_heads: 2,
            head_dim: 256,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            conv_dim: 8192,
            ssm_heads: 32,
            ssm_dim: 128,
            page_size,
            drafter: None,
        }
    }

    fn small(drafter: Option<(usize, usize, usize)>) -> Qwen4MutableLayout {
        Qwen4MutableLayout {
            vocab_size: 11,
            num_linear: 3,
            num_qsa: 2,
            num_ple: 2,
            kv_heads: 2,
            head_dim: 4,
            indexer_head_dim: 6,
            indexer_compress_ratio: 4,
            conv_dim: 5,
            ssm_heads: 2,
            ssm_dim: 3,
            page_size: 64,
            drafter,
        }
    }

    pub(crate) fn identity() -> Qwen4CompatIdentity {
        Qwen4CompatIdentity {
            exec_mode: ExecModeWire::Exact,
            quant_flags: 0,
            sm_arch_code: 1210,
            model_fingerprint: [1; 16],
            adapter_fp: [0; 16],
            drafter_fp: [0; 16],
            runtime_build_sha256: [2; 32],
        }
    }

    fn patterned(layout: &Qwen4MutableLayout, pos: usize) -> Qwen4MutableState {
        let mut state = Qwen4MutableState::zeroed(layout, pos).unwrap();
        for (i, region) in state.regions_mut().enumerate() {
            for (j, byte) in region.iter_mut().enumerate() {
                *byte = (i * 37 + j * 7 + 1) as u8;
            }
        }
        state
    }

    #[test]
    fn contiguous_and_paged_compatibility_and_invalidation() {
        let mut view = Qwen4DeviceStateView {
            num_qsa: 2,
            kv_heads: 2,
            head_dim: 4,
            vocab_size: 11,
            indexer_head_dim: 6,
            indexer_compress_ratio: 4,
            num_ple: 2,
            num_linear: 3,
            conv_dim: 5,
            ssm_heads: 2,
            ssm_dim: 3,
            drafter: Some(Qwen4DrafterStateView {
                k_ptrs: vec![1, 2],
                v_ptrs: vec![3, 4],
                ring_len: 8,
                row_bytes: 16,
            }),
            ..Default::default()
        };
        let paged = Qwen4HybridAdapter::layout_for(&view, 64);
        view.qsa_k_bf16 = vec![5, 6];
        view.qsa_v_bf16 = vec![7, 8];
        let contiguous = Qwen4ContiguousAdapter::layout_for(&view);
        let id = identity();
        let spec = qwen4_compat_spec(&contiguous, &id).unwrap();
        assert_eq!(spec.page_tokens, 64);
        assert_eq!(spec, qwen4_compat_spec(&paged, &id).unwrap());
        let state = patterned(&contiguous, 131);
        let mut bytes = vec![0; qwen4_mutable_state_bytes(&paged, 131).unwrap()];
        pack_qwen4_mutable_state(&contiguous, 131, &state, &mut bytes).unwrap();
        assert_eq!(unpack_qwen4_mutable_state(&paged, 131, &bytes).unwrap(), state);
        let mut meta = PageMetaTable::new(3);
        let ids = [0, 1, 2].map(|slot| meta.current_id(slot).unwrap());
        invalidate_from_pos(&mut meta, 65);
        assert!(meta.backing(ids[0]).is_ok());
        assert!(meta.backing(ids[1]).is_err());
        assert!(meta.backing(ids[2]).is_err());
    }

    #[test]
    fn compat_spec_determinism_and_field_sensitivity() {
        let mut base_layout = small(Some((2, 8, 16)));
        base_layout.page_size = 64;
        let base = qwen4_compat_spec(&base_layout, &identity()).unwrap();
        assert_eq!(
            base,
            qwen4_compat_spec(&base_layout.clone(), &identity()).unwrap()
        );
        assert_eq!(base.arch_kind, ArchKind::Qwen4Moe);
        assert_eq!(base.kv_format, KvFormat::Bf16);
        assert_eq!(base.raw_page_bytes, 2 * 2 * 64 * 16);
        assert_eq!(base.stored_page_bytes, 4096);
        assert_eq!(
            BareCompatSpec::decode(&base.encode().unwrap()).unwrap(),
            base
        );

        type LayoutEdit = fn(&mut Qwen4MutableLayout);
        let layout_edits: [(&str, LayoutEdit); 16] = [
            ("vocab_size", |l| l.vocab_size += 1),
            ("num_linear", |l| l.num_linear += 1),
            ("num_qsa", |l| l.num_qsa += 1),
            ("num_ple", |l| l.num_ple += 1),
            ("kv_heads", |l| l.kv_heads += 1),
            ("head_dim", |l| l.head_dim += 1),
            ("indexer_head_dim", |l| l.indexer_head_dim += 1),
            ("indexer_compress_ratio", |l| l.indexer_compress_ratio += 1),
            ("conv_dim", |l| l.conv_dim += 1),
            ("ssm_heads", |l| l.ssm_heads += 1),
            ("ssm_dim", |l| l.ssm_dim += 1),
            ("page_size", |l| l.page_size = 256),
            ("no drafter", |l| l.drafter = None),
            ("drafter layers", |l| l.drafter = Some((3, 8, 16))),
            ("drafter ring_len", |l| l.drafter = Some((2, 9, 16))),
            ("drafter row_bytes", |l| l.drafter = Some((2, 8, 17))),
        ];
        let mut hashes = vec![base.layout_sha256];
        for (name, edit) in layout_edits {
            let mut layout = base_layout.clone();
            edit(&mut layout);
            let hash = qwen4_compat_spec(&layout, &identity())
                .unwrap()
                .layout_sha256;
            assert!(!hashes.contains(&hash), "{name}");
            hashes.push(hash);
        }

        type IdentityEdit = fn(&mut Qwen4CompatIdentity);
        let identity_edits: [(&str, IdentityEdit); 7] = [
            ("exec_mode", |i| i.exec_mode = ExecModeWire::Fast),
            ("quant_flags", |i| i.quant_flags = 1),
            ("sm_arch_code", |i| i.sm_arch_code = 0),
            ("model_fingerprint", |i| i.model_fingerprint[15] = 9),
            ("adapter_fp", |i| i.adapter_fp[0] = 9),
            ("drafter_fp", |i| i.drafter_fp[0] = 9),
            ("runtime_build_sha256", |i| i.runtime_build_sha256[31] = 9),
        ];
        for (name, edit) in identity_edits {
            let mut id = identity();
            edit(&mut id);
            let spec = qwen4_compat_spec(&base_layout, &id).unwrap();
            assert_ne!(spec, base, "{name}");
            assert_eq!(spec.layout_sha256, base.layout_sha256, "{name}");
        }

        assert!(qwen4_raw_page_bytes(1 << 20, 256, 1024).is_err());
        assert!(qwen4_raw_page_bytes(usize::MAX, 256, 1024).is_err());
        let mut wide = base_layout;
        wide.head_dim = 70_000;
        assert!(qwen4_compat_spec(&wide, &identity()).is_err());
    }

    #[test]
    fn page_slots_generations_rollback_and_segment_invalidation() {
        let mut slots = PageSlots::new(6, 2, 4);
        let id = |slots: &PageSlots, lane: usize, page: usize| {
            slots
                .meta
                .current_id(slots.lanes[lane][page] as u32)
                .unwrap()
        };
        let stale = |result| matches!(result, Err(PageStateError::StaleGeneration { .. }));
        let unassigned: Vec<_> = (0..6).map(|s| slots.meta.current_id(s).unwrap()).collect();

        assert_eq!(slots.reserve(0, 2).unwrap(), 0);
        let first = id(&slots, 0, 0);
        let second = id(&slots, 0, 1);
        for id in [first, second] {
            assert_eq!(id.gen, unassigned[id.slot as usize].gen + 1);
            assert!(stale(slots.meta.backing(unassigned[id.slot as usize])));
        }

        // Growing or re-reserving leaves pages the lane already owns alone.
        slots.meta.mark_backed(first, 64, 64, 100, 0, 1).unwrap();
        slots.meta.mark_backed(second, 64, 64, 200, 1, 2).unwrap();
        slots.reserve(0, 2).unwrap();

        // A failed reserve changes nothing.
        let before: Vec<_> = (0..6).map(|s| slots.meta.current_id(s).unwrap()).collect();
        assert!(slots.reserve(0, 5).is_err());
        assert!(slots.reserve(9, 1).is_err());
        slots.reserve(1, 3).unwrap();
        assert!(slots.reserve(0, 4).is_err(), "pool has one free page");
        assert_eq!(slots.lanes[0].len(), 2);
        assert_eq!(id(&slots, 0, 0), before[first.slot as usize]);
        slots.truncate(1, 0);

        // Upload failure path: reserve then truncate back to the old length.
        let old = slots.reserve(0, 4).unwrap();
        assert_eq!(old, 2);
        let rolled = [id(&slots, 0, 2), id(&slots, 0, 3)];
        slots.truncate(0, old);
        for id in rolled {
            assert!(stale(slots.meta.backing(id)));
            assert!(matches!(
                slots.meta.mark_backed(id, 64, 64, 300, 0, 0),
                Err(PageStateError::StaleGeneration { .. })
            ));
        }
        assert!(matches!(
            slots.meta.backing(first),
            Ok(PageBackingState::Backed { .. })
        ));

        // Only pages of the named segment lose their backing.
        assert_eq!(slots.meta.invalidate_segment(100), 1);
        assert_eq!(slots.meta.backing(first), Ok(PageBackingState::Unbacked));
        assert_eq!(
            slots.meta.backing(second),
            Ok(PageBackingState::Backed {
                seg_uid: 200,
                slot_idx: 1,
                page_crc32c: 2
            })
        );

        // A cut on a page boundary keeps the page; a cut inside it expires it.
        slots.truncate_rows(0, 128, 64);
        assert!(slots.meta.backing(second).is_ok());
        slots.truncate_rows(0, 100, 64);
        assert_eq!(slots.lanes[0].len(), 2);
        assert!(slots.meta.backing(first).is_ok());
        assert!(stale(slots.meta.backing(second)));

        slots.truncate(0, 0);
        assert!(stale(slots.meta.backing(first)));
    }

    #[test]
    fn memory_budget_at_262k() {
        const POS: usize = 262_144;
        for (page_size, want) in [(64, 1_310_720), (256, 5_242_880)] {
            let layout = qwen4_like(page_size);
            let row = layout.kv_row_bytes().unwrap();
            assert_eq!(row, 1024);
            let staging = qwen4_staging_bytes(layout.num_qsa, page_size, row).unwrap();
            assert_eq!(staging, want);
            assert!(staging <= 8 << 20);
            let spec = qwen4_compat_spec(&layout, &identity()).unwrap();
            assert_eq!(spec.stored_page_bytes as usize, staging);

            let mutable = qwen4_mutable_state_bytes(&layout, POS).unwrap();
            assert!(mutable < 256 << 20, "{mutable}");
            assert!(2 * layout.num_qsa * POS * row >= 5 << 30);
        }
        assert!(qwen4_mutable_state_bytes(&qwen4_like(64), usize::MAX).is_err());
    }

    #[test]
    fn mutable_state_pack_unpack_roundtrip_and_tamper() {
        for drafter in [None, Some((2, 8, 16))] {
            let layout = small(drafter);
            for pos in [128, 128 + 17] {
                let state = patterned(&layout, pos);
                let tail: usize = state
                    .tail_qsa_k
                    .iter()
                    .chain(&state.tail_qsa_v)
                    .map(Vec::len)
                    .sum();
                assert_eq!(tail, 2 * 2 * (pos % 64) * 16);
                assert_eq!(state.drafter_k.len(), drafter.map_or(0, |d| d.0));

                let total = qwen4_mutable_state_bytes(&layout, pos).unwrap();
                let mut wire = vec![0xaa; total];
                assert_eq!(
                    pack_qwen4_mutable_state(&layout, pos, &state, &mut wire),
                    Ok(total)
                );
                let unpack = |bytes: &[u8]| unpack_qwen4_mutable_state(&layout, pos, bytes);
                assert_eq!(unpack(&wire).unwrap(), state);

                // Header fields: magic, version, pos, tail, reserved, payload length.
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
                // Same tail and same sizes, but a different position.
                assert!(unpack_qwen4_mutable_state(&layout, pos + 64, &wire).is_err());
                assert!(unpack_qwen4_mutable_state(&layout, pos + 1, &wire).is_err());

                // Pack rejects wrong buffers and wrong component sizes.
                assert!(pack_qwen4_mutable_state(&layout, pos, &state, &mut long).is_err());
                let mut bad = state.clone();
                bad.linear_ssm[1].pop();
                assert!(pack_qwen4_mutable_state(&layout, pos, &bad, &mut wire).is_err());
                let mut bad = state.clone();
                bad.ple_conv_hist.pop();
                assert!(pack_qwen4_mutable_state(&layout, pos, &bad, &mut wire).is_err());
            }
        }
        // A drafter ring cannot be dropped or invented on restore.
        let (with, without) = (small(Some((2, 8, 16))), small(None));
        let mut wire = vec![0; qwen4_mutable_state_bytes(&with, 145).unwrap()];
        pack_qwen4_mutable_state(&with, 145, &patterned(&with, 145), &mut wire).unwrap();
        assert!(unpack_qwen4_mutable_state(&without, 145, &wire).is_err());
    }

    #[test]
    fn restore_commit_covers_every_scattered_byte() {
        use crate::kv_slab::{KvCommitWatermark, KvSlabLayout, SlabCommitSink};
        const GRANULE: usize = 2 << 20;
        #[derive(Default)]
        struct Sink(Vec<usize>);
        impl SlabCommitSink for Sink {
            fn commit_planes(&mut self, needed: &[usize]) -> Result<usize, String> {
                self.0 = needed.to_vec();
                Ok(needed.iter().sum())
            }
            fn shrink_planes(&mut self, _: &[usize]) -> Result<usize, String> {
                unreachable!()
            }
        }
        let layout = qwen4_like(QWEN4_V2_PAGE_TOKENS);
        let slabs = || {
            let slabs = KvSlabLayout::qwen4_single_lane(10, 2, 256, 128, 4, 262_144, GRANULE);
            KvCommitWatermark::new(slabs.unwrap())
        };
        let row = layout.kv_row_bytes().unwrap();
        for pos in [1, 63, 64, 65, 2047, 2048, 2049, 32_768, 32_769, 262_143, 262_144] {
            let (pages, tail) = (pos / QWEN4_V2_PAGE_TOKENS, pos % QWEN4_V2_PAGE_TOKENS);
            check_restore_shape(pos, pages, tail as u16, QWEN4_V2_PAGE_TOKENS, 262_144).unwrap();
            // Committing by row count equals committing by page geometry.
            let (mut by_rows, mut by_pages) = (Sink::default(), Sink::default());
            slabs().ensure_tokens(pos, &mut by_rows).unwrap();
            slabs().ensure_bssd_restore(pages, tail, &mut by_pages).unwrap();
            assert_eq!(by_rows.0, by_pages.0);

            let sizes = RegionSizes::new(&layout, pos).unwrap();
            let kv_end = pages * QWEN4_V2_PAGE_TOKENS * row + sizes.tail_kv;
            for plane in by_rows.0.as_chunks::<3>().0 {
                assert!(plane[0] >= kv_end && plane[1] >= kv_end && plane[2] >= sizes.block_keys);
                assert!(plane.iter().all(|bytes| bytes.is_multiple_of(GRANULE)));
            }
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

    struct CpuQwen4Lane {
        layout: Qwen4MutableLayout,
        compat: BareCompatSpec,
        slots: PageSlots,
        lane: usize,
        phys_pages: Vec<Vec<u8>>,
        tokens: Vec<u32>,
        state: Qwen4MutableState,
        sampler: Option<SamplerWire>,
        pending: Option<(Vec<u32>, Option<SamplerWire>)>,
    }

    impl CpuQwen4Lane {
        fn new(layout: Qwen4MutableLayout, id: &Qwen4CompatIdentity, num_phys: usize) -> Self {
            let compat = qwen4_compat_spec(&layout, id).unwrap();
            let raw = compat.raw_page_bytes as usize;
            let state = Qwen4MutableState::zeroed(&layout, 0).unwrap();
            Self {
                layout,
                compat,
                slots: PageSlots::new(num_phys as i32, 2, num_phys),
                lane: 0,
                phys_pages: vec![vec![0u8; raw]; num_phys],
                tokens: Vec::new(),
                state,
                sampler: None,
                pending: None,
            }
        }

        fn active_pos(&self) -> usize {
            self.pending.as_ref().map_or(self.tokens.len(), |(t, _)| t.len())
        }

        fn fill_page(&mut self, logical: usize, seed: u8) {
            let phys = self.slots.lanes[self.lane][logical] as usize;
            for (i, b) in self.phys_pages[phys].iter_mut().enumerate() {
                *b = seed.wrapping_add((i * 13 + i / 7) as u8);
            }
        }

        fn page_bytes(&self, logical: usize) -> &[u8] {
            let phys = self.slots.lanes[self.lane][logical] as usize;
            &self.phys_pages[phys]
        }
    }

    impl HybridPageSource for CpuQwen4Lane {
        fn compat_spec(&self) -> BareCompatSpec {
            self.compat.clone()
        }
        fn committed_tokens(&self) -> &[u32] {
            &self.tokens
        }
        fn full_page_count(&self) -> usize {
            self.active_pos() / self.layout.page_size
        }
        fn tail_kv_tokens(&self) -> u16 {
            (self.active_pos() % self.layout.page_size) as u16
        }
        fn scoped_page_id(&self, logical_page: usize) -> Result<ScopedPageId, String> {
            let phys = *self.slots.lanes[self.lane]
                .get(logical_page)
                .ok_or("missing logical page")?;
            self.slots.meta.current_id(phys as u32).map_err(|e| e.to_string())
        }
        fn page_meta_table(&self) -> &PageMetaTable {
            &self.slots.meta
        }
        fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
            &mut self.slots.meta
        }
        fn gather_full_page(
            &self,
            logical_page: usize,
            expected_id: ScopedPageId,
            dst_aligned: &mut [u8],
        ) -> Result<(), String> {
            let current = self.scoped_page_id(logical_page)?;
            if current != expected_id {
                return Err(format!(
                    "gather page id: got {current:?}, expected {expected_id:?}"
                ));
            }
            let raw = self.compat.raw_page_bytes as usize;
            dst_aligned[..raw].copy_from_slice(&self.phys_pages[current.slot as usize]);
            dst_aligned[raw..].fill(0);
            Ok(())
        }
        fn mutable_state_bytes(&self) -> usize {
            qwen4_mutable_state_bytes(&self.layout, self.active_pos()).unwrap()
        }
        fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
            pack_qwen4_mutable_state(&self.layout, self.active_pos(), &self.state, dst).map(|_| ())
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
                self.layout.page_size,
                self.slots.lanes.len() * 1024,
            )?;
            self.slots.truncate(self.lane, 0);
            self.slots
                .reserve(self.lane, committed_tokens.len().div_ceil(self.layout.page_size))?;
            self.tokens.clear();
            self.sampler = None;
            self.pending = Some((committed_tokens.to_vec(), sampler.cloned()));
            (0..full_page_count).map(|p| self.scoped_page_id(p)).collect()
        }
        fn scatter_full_page(
            &mut self,
            logical_page: usize,
            target_id: ScopedPageId,
            src_aligned: &[u8],
        ) -> Result<(), String> {
            let current = self.scoped_page_id(logical_page)?;
            if current != target_id {
                return Err(format!(
                    "scatter page id: got {current:?}, expected {target_id:?}"
                ));
            }
            let raw = self.compat.raw_page_bytes as usize;
            self.phys_pages[current.slot as usize].copy_from_slice(&src_aligned[..raw]);
            Ok(())
        }
        fn scatter_mutable_state(&mut self, src: &[u8]) -> Result<(), String> {
            self.state = unpack_qwen4_mutable_state(&self.layout, self.active_pos(), src)?;
            Ok(())
        }
        fn finish_restore(&mut self) -> Result<(), String> {
            let (tokens, sampler) = self.pending.take().ok_or("no restore in progress")?;
            self.tokens = tokens;
            self.sampler = sampler;
            Ok(())
        }
        fn abort_and_invalidate(&mut self) {
            self.slots.truncate(self.lane, 0);
            self.tokens.clear();
            self.sampler = None;
            self.pending = None;
        }
    }

    pub(crate) fn cpu_adapter(session: &crate::qwen4_batch::LaneCheckpoint) -> impl HybridPageSource {
        let layout = small(None);
        let mut lane = CpuQwen4Lane::new(layout.clone(), &session.identity, 32);
        lane.slots.reserve(0, session.tokens.len().div_ceil(64)).unwrap();
        lane.state = patterned(&layout, session.tokens.len());
        lane.tokens = session.tokens.clone();
        lane.sampler = session.sampler.clone();
        lane
    }

    #[test]
    fn qwen4_v2_cpu_store_inspect_and_incremental_lifecycle() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use crate::prefix_cache::ssd_cache::format::{GuaranteeTier, RngAlgo};
        use crate::prefix_cache::ssd_cache::inspect_v2::inspect_v2_store;
        use crate::prefix_cache::ssd_cache::v2_store::{V2Selector, V2Store, V2StoreConfig};

        struct TempDir(std::path::PathBuf);
        impl TempDir {
            fn new() -> Self {
                static NEXT: AtomicU64 = AtomicU64::new(0);
                let path = std::env::temp_dir().join(format!(
                    "bare-qwen4-v2-e2e-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                std::fs::create_dir_all(&path).unwrap();
                Self(path)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let dir = TempDir::new();
        let layout = small(Some((2, 8, 16)));
        let id = identity();
        let sampler = SamplerWire {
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
        };

        let mut store = V2Store::open_with_config(V2StoreConfig {
            dir: dir.0.clone(),
            ..Default::default()
        })
        .unwrap();

        // Turn 1: 145 tokens = 2 full pages + 17-token tail.
        let mut lane = CpuQwen4Lane::new(layout.clone(), &id, 6);
        lane.slots.reserve(0, 145usize.div_ceil(64)).unwrap();
        lane.fill_page(0, 0x11);
        lane.fill_page(1, 0x22);
        lane.tokens = (1..=145).collect();
        lane.state = patterned(&layout, 145);
        lane.sampler = Some(sampler.clone());
        let turn1 = store
            .save_pinned(&mut lane, None, Some("turn1"), GuaranteeTier::BitwiseContinuation)
            .unwrap();
        assert_eq!((turn1.reused_pages, turn1.written_pages), (0, 2));

        // Turn 2: 197 tokens = 3 full pages + 5-token tail, reusing pages 0 and 1.
        lane.slots.reserve(0, 197usize.div_ceil(64)).unwrap();
        lane.fill_page(2, 0x33);
        lane.tokens = (1..=197).collect();
        lane.state = patterned(&layout, 197);
        let turn2 = store
            .save_pinned(
                &mut lane,
                Some(turn1.ckpt_id),
                Some("latest"),
                GuaranteeTier::BitwiseContinuation,
            )
            .unwrap();
        assert_eq!((turn2.reused_pages, turn2.written_pages), (2, 1));
        let expected_pages = [
            lane.page_bytes(0).to_vec(),
            lane.page_bytes(1).to_vec(),
            lane.page_bytes(2).to_vec(),
        ];
        let expected_state = lane.state.clone();
        let expected_tokens = lane.tokens.clone();

        // Read-only inspection succeeds while V2Store holds StoreLock.
        let status = inspect_v2_store(&dir.0).unwrap();
        assert!(status.pins_log_valid);
        assert_eq!(status.checkpoints.len(), 2);
        assert_eq!(status.checkpoints[0].tags, vec!["turn1".to_string()]);
        assert_eq!(status.checkpoints[1].tags, vec!["latest".to_string()]);
        assert!(status.checkpoints[0].manifest_valid);
        assert!(status.checkpoints[1].manifest_valid);
        assert_eq!(status.checkpoints[0].missing_segments, 0);
        assert_eq!(status.checkpoints[1].missing_segments, 0);

        // Reopen, verify, and restore into a fresh lane.
        drop(store);
        let mut store = V2Store::open_with_config(V2StoreConfig {
            dir: dir.0.clone(),
            ..Default::default()
        })
        .unwrap();
        let verified = store.verify(V2Selector::Tag("latest")).unwrap();
        assert_eq!(verified.verified_pages, 3);
        assert!(verified.mutable_state_ok);

        let mut restored = CpuQwen4Lane::new(layout.clone(), &id, 6);
        let report = store
            .restore_by_selector(
                V2Selector::Tag("latest"),
                &mut restored,
                GuaranteeTier::BitwiseContinuation,
                false,
            )
            .unwrap();
        assert_eq!(report.achieved_tier, GuaranteeTier::BitwiseContinuation);
        assert_eq!(report.restored_tokens, 197);
        assert_eq!(report.restored_pages, 3);
        assert_eq!(report.tail_kv_tokens, 5);
        assert_eq!(restored.tokens, expected_tokens);
        assert_eq!(restored.state, expected_state);
        assert_eq!(restored.sampler.as_ref(), Some(&sampler));
        for (i, want) in expected_pages.iter().enumerate() {
            assert_eq!(restored.page_bytes(i), want.as_slice());
        }

        // Async LRU spill, strict prefix match, mid-page truncate, unpin, and GC.
        assert!(store.enqueue_lru_spill(&restored).unwrap());
        assert_eq!(store.finish_lru_spills(&mut restored).unwrap(), 1);
        let longer_prompt: Vec<u32> = (1..=229).collect();
        let hit = store
            .best_prefix_match(
                &longer_prompt,
                &restored.compat_spec(),
                GuaranteeTier::BitwiseContinuation,
                false,
            )
            .unwrap();
        assert_eq!(hit.ckpt_id, Some(turn2.ckpt_id));
        assert_eq!(hit.matched_tokens, 197);
        assert_eq!(hit.source_tier, GuaranteeTier::BitwiseContinuation);

        let p0 = restored.scoped_page_id(0).unwrap();
        let p1 = restored.scoped_page_id(1).unwrap();
        let p2_old = restored.scoped_page_id(2).unwrap();
        restored.slots.truncate_rows(0, 150, 64);
        assert!(matches!(
            restored.page_meta_table().backing(p0),
            Ok(PageBackingState::Backed { .. })
        ));
        assert!(matches!(
            restored.page_meta_table().backing(p1),
            Ok(PageBackingState::Backed { .. })
        ));
        assert!(matches!(
            restored.page_meta_table().backing(p2_old),
            Err(PageStateError::StaleGeneration { .. })
        ));

        store.unpin_checkpoint(turn1.ckpt_id).unwrap();
        store.unpin_checkpoint(turn2.ckpt_id).unwrap();
        // The LRU entry still holds read guards on the borrowed pinned segments.
        let (deleted, _) = store.gc_unreachable_segments(&mut restored.slots.meta).unwrap();
        assert_eq!(deleted, 0);
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn qwen4_hybrid_adapter_gpu_roundtrip() {
        use crate::Qwen4Config;
        const LANE_ROWS: usize = 192;
        let device = bare_cuda::CudaDevice::get(0).unwrap();
        let _ctx = bare_cuda::CudaContext::primary(&device).unwrap();
        let stream = CudaStream::new_non_blocking().unwrap();
        let config = Qwen4Config::from_dir("/tmp/qwen4-synth").unwrap();
        let layers = config.full_attention_layers().len();
        let mut pool = Qwen4PagedKvPool::new(layers, 6, 64, 2, LANE_ROWS).unwrap();
        // Back all six pages: the pattern below writes them before any lane owns one.
        for lane in 0..2 {
            pool.reserve(lane, LANE_ROWS, &stream).unwrap();
        }
        for lane in [1, 0] {
            pool.truncate(lane, 0, &stream).unwrap();
        }
        for layer in 0..layers {
            let (k, v) = pool.layer_kv_ptrs(layer).unwrap();
            for (salt, ptr) in [(1, k), (2, v)] {
                let bytes: Vec<u8> = (0..6 * 64 * pool.kv_row_bytes())
                    .map(|i| (i / 13 + layer * 5 + salt) as u8)
                    .collect();
                copy_to_device_sync(ptr, &bytes).unwrap();
            }
        }
        let mut source = Qwen4LaneState::new(&config, LANE_ROWS).unwrap();
        let mut target = Qwen4LaneState::new(&config, LANE_ROWS).unwrap();
        for pos in [128usize, 145] {
            source.reset(&stream).unwrap();
            target.reset(&stream).unwrap();
            pool.reserve(0, pos, &stream).unwrap();
            let tokens: Vec<u32> = (0..pos as u32).collect();
            let gather = |adapter: &Qwen4HybridAdapter| {
                let stored = adapter.compat_spec().stored_page_bytes as usize;
                let pages: Vec<_> = (0..adapter.full_page_count())
                    .map(|page| {
                        let mut bytes = vec![0xff; stored];
                        let id = adapter.scoped_page_id(page).unwrap();
                        adapter.gather_full_page(page, id, &mut bytes).unwrap();
                        let stale = ScopedPageId {
                            gen: id.gen + 1,
                            ..id
                        };
                        assert!(adapter
                            .gather_full_page(page, stale, &mut bytes.clone())
                            .is_err());
                        bytes
                    })
                    .collect();
                let mut state = vec![0; adapter.mutable_state_bytes()];
                adapter.gather_mutable_state(&mut state).unwrap();
                (pages, state)
            };
            let (pages, state) = {
                let adapter = Qwen4HybridAdapter::new(
                    &mut pool,
                    &mut source,
                    0,
                    &stream,
                    None,
                    &identity(),
                    tokens.clone(),
                )
                .unwrap();
                // Distinct bytes in every fixed region; KV rows are already patterned.
                let fixed = patterned(&adapter.layout, pos);
                let count = 1 + 2 * (adapter.layout.num_linear + layers + adapter.layout.num_ple);
                for (region, ptr) in fixed
                    .regions()
                    .zip(adapter.device_regions().unwrap())
                    .take(count)
                {
                    copy_to_device_sync(ptr, region).unwrap();
                }
                CudaStream::synchronize_default().unwrap();
                gather(&adapter)
            };
            let mut adapter = Qwen4HybridAdapter::new(
                &mut pool,
                &mut target,
                1,
                &stream,
                None,
                &identity(),
                Vec::new(),
            )
            .unwrap();
            let ids = adapter
                .begin_restore(&tokens, pos / 64, (pos % 64) as u16, None)
                .unwrap();
            assert!(adapter.finish_restore().is_err());
            for (page, (&id, bytes)) in ids.iter().zip(&pages).enumerate() {
                adapter.scatter_full_page(page, id, bytes).unwrap();
            }
            assert!(adapter.finish_restore().is_err());
            adapter.scatter_mutable_state(&state).unwrap();
            adapter.finish_restore().unwrap();
            assert_eq!(adapter.committed_tokens(), tokens);
            assert!(
                gather(&adapter) == (pages, state),
                "restored state differs at {pos}"
            );

            adapter.abort_and_invalidate();
            assert!(adapter.committed_tokens().is_empty());
            for id in ids {
                assert!(adapter.page_meta_table().backing(id).is_err());
            }
            drop(adapter);
            pool.truncate(0, 0, &stream).unwrap();
            assert_eq!(pool.free_pages(), 6);
        }
    }
}
