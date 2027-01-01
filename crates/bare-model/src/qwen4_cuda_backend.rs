//! Zero-host-round-trip CUDA backend for the Qwen4 target, on the handwritten `sm_121a`
//! [`Qwen4Kernels`] and the streamed [`Qwen4Weights`].
//!
//! * Every layer runs on the GPU; activations, drafter taps, logits and greedy argmax stay on
//!   the device. The host only uploads token ids and downloads `M` argmax ids (plus the
//!   accepted length) per step; f32 logits are copied lazily by the engine.
//! * Decode (`M = 1`), verify (`M = 1..=8`), commit (`accepted_len` read from the device) and
//!   verify + greedy accept + commit are each **one** CUDA graph; positions and accepted
//!   lengths are device scalars (`Pos::Device` / `Rows::Device`), so a graph replays at any
//!   position with zero mid-layer host syncs.
//! * Verify never mutates committed state. Commit replays only the stateful pieces: PLE
//!   history + conv, 30x DeltaNet conv + recurrent state, 10x QSA indexer tail, the committed
//!   logits row and the device position.
//! * Decode / verify linears run the row-independent GEMV (BF16 or rowwise FP8), so `M = 1`
//!   is bit-identical to row 0 of `M = 8`; prefill (M > 8) runs them on tensor cores.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use bare_cuda::fp8_kernels::{Fp8DenseKernels, Fp8GemmMode};
use bare_cuda::kernels::InklingKernels;
use bare_cuda::lora_kernels::{LoraOut, MoeOut};
use bare_cuda::qwen4_kernels::{
    verify_survivor_bytes, DeltaNetIn, Dense, MoeMode, MoeRouting, MoeScratch, NvFp4Experts,
    PleTable, Pos, QsaCache, QsaIndexer, QsaSelection, Qwen4Kernels, Rows, SharedExpert,
    SurvivorCut, VERIFY_SURVIVOR_CAP, VERIFY_SURVIVOR_ROWS, DN_CONV_DIM, DN_HEAD_DIM,
    DN_QK_HEADS, DN_V_HEADS, HC, HC_LOWRANK, HIDDEN, IDX_HEADS, IDX_HEAD_DIM, IDX_RATIO,
    PLE_CONV_STATE, QSA_ATTN_SUBROWS, QSA_HEADS, QSA_HEAD_DIM, QSA_KV_HEADS, QSA_ROT_DIM, RESID,
};
use bare_cuda::vmm::{
    current_device_ordinal, vmm_disabled_by_env, vmm_shrink_enabled_by_env, VmmBackingMode,
    VmmSlabStats,
};
use bare_cuda::{
    CudaContext, CudaDevice, CudaError, CudaEvent, CudaGraphExec, CudaStream, DeviceBuffer,
};
use bare_runtime::mem_guard::MemoryGuard;
use bare_runtime::vmm_budget::{plan_vmm_startup, VmmBudgetPolicy, VmmBudgetTracker};

use crate::engine::{QWEN4_MAX_PREFILL_B, MAX_VERIFY_B};
use crate::lora::{
    AdapterFingerprint, LoraAdapterInfo, LoraAdapterSpec, LoraBank, LoraBankBytes, LoraHookDesc, LoraHookRegistry,
    LoraMergeTarget, LoraMoeHookDesc,
};
use crate::kv_slab::{KvCommitWatermark, KvPlaneKind, KvSlabLayout, SlabCommitSink};
use crate::qwen4_batch::BudgetedKvSlabs;
use crate::qwen4_cache::Qwen4DeviceStateView;
use crate::qwen4_config::Qwen4Config;
use crate::qwen4_engine::{
    ExpertMode, Qwen4Backend, Qwen4Batch, Qwen4DeviceStep, Qwen4PrefillPassStats, Qwen4StepKind,
    Qwen4TapMode,
};
use crate::qwen4_spec::SurvivorRows;
use crate::qwen4_weights::{
    DenseMatrix, Qwen4HcWeights, Qwen4MoeWeights, Qwen4PleWeights, Qwen4StageWeights, Qwen4Weights,
};

/// Upper bound before applying the context and startup memory limits.
pub const PREFILL_ROWS: usize = QWEN4_MAX_PREFILL_B;
/// Minimum full prefill tile width used for tight-memory fallback and `< 512` tail preservation.
pub const MIN_PREFILL_ROWS: usize = 512;
/// QSA rows per sub-launch inside a prefill (bounds the score / split-K scratch).
pub const QSA_ROWS: usize = 64;

/// Validates an outer prefill chunk capacity (`512`, `1024`, `2048`, `4096`, `8192`).
pub fn validate_prefill_rows(rows: usize) -> Result<usize, String> {
    if (MIN_PREFILL_ROWS..=QWEN4_MAX_PREFILL_B).contains(&rows)
        && rows.is_power_of_two()
        && rows.is_multiple_of(MIN_PREFILL_ROWS)
    {
        Ok(rows)
    } else {
        Err(format!(
            "invalid Qwen4 prefill capacity {rows}: expected 512, 1024, 2048, 4096, or 8192"
        ))
    }
}

/// Reads the optional `BARE_QWEN4_EXP_PREFILL_ROWS` capacity ceiling.
pub fn configured_prefill_rows_from_env() -> Result<usize, String> {
    match std::env::var("BARE_QWEN4_EXP_PREFILL_ROWS") {
        Ok(raw) if !raw.trim().is_empty() => {
            let parsed = raw.trim().parse::<usize>().map_err(|_| {
                format!(
                    "invalid BARE_QWEN4_EXP_PREFILL_ROWS={raw:?}: expected 512, 1024, 2048, 4096, or 8192"
                )
            })?;
            validate_prefill_rows(parsed)
        }
        _ => Ok(PREFILL_ROWS),
    }
}

const ATTN_OUT: usize = QSA_HEADS * QSA_HEAD_DIM;
const QG_W: usize = 2 * ATTN_OUT;
const KV_W: usize = QSA_KV_HEADS * QSA_HEAD_DIM;
const IQK_W: usize = (IDX_HEADS + 1) * IDX_HEAD_DIM;
const DN_O: usize = DN_V_HEADS * DN_HEAD_DIM;

fn cadd(a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| "Qwen4 scratch byte calculation overflow".to_string())
}

fn cmul(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| "Qwen4 scratch byte calculation overflow".to_string())
}

fn output_download_bytes(n: usize) -> Result<usize, String> {
    n.checked_mul(4)
        .ok_or_else(|| "Qwen4 output download byte count overflow".to_string())
}

/// Exact checked per-row activation + MoE routing/expert scratch byte footprint.
fn prefill_row_scratch_bytes(d: &Dims, ple_embed_dim: usize) -> Result<usize, String> {
    let mut per_row = 0usize;
    for term in [
        // MoeRouting row-proportional buffers
        cmul(d.topk, 4)?,
        cmul(d.topk, 2)?,
        cmul(d.topk, 4)?,
        cmul(d.experts, 2)?,
        // MoeScratch row-proportional buffers
        cmul(cmul(d.topk.max(2), d.inter.max(d.sh_inter))?, 2)?,
        cmul(cmul(d.topk, HIDDEN)?, 2)?,
        // Dedicated shared-expert gate/up scratch: prefill runs the shared expert on a
        // second stream, so it cannot borrow the routed experts' `h` buffer.
        cmul(d.sh_inter, 4)?,
        cmul(d.sh_inter, 2)?,
        cmul(HIDDEN, 2)?,
        2,
        // Scratch row-proportional buffers
        cmul(RESID, 2)?,
        cmul(RESID, 2)?,
        cmul(HIDDEN, 2)?,
        cmul(HC_LOWRANK, 2)?,
        cmul(HIDDEN, 2)?,
        cmul(DN_CONV_DIM, 2)?,
        cmul(DN_CONV_DIM, 2)?,
        cmul(DN_O, 2)?,
        cmul(DN_V_HEADS, 2)?,
        cmul(DN_V_HEADS, 2)?,
        cmul(DN_O, 2)?,
        cmul(DN_O, 2)?,
        cmul(QG_W, 2)?,
        cmul(KV_W, 2)?,
        cmul(KV_W, 2)?,
        cmul(IQK_W, 2)?,
        cmul(ATTN_OUT, 2)?,
        cmul(ple_embed_dim, 2)?,
        cmul(RESID, 2)?,
        cmul(RESID, 2)?,
        cmul(RESID, 2)?,
        cmul(HIDDEN, 2)?,
        cmul(RESID, 2)?,
        cmul(HC, 4)?,
        cmul(HIDDEN, 2)?,
    ] {
        per_row = cadd(per_row, term)?;
    }
    Ok(per_row)
}

fn fp8_gemm_mode(exec: crate::ExecMode, fp8_dense: bool, scratch: u64, rows: usize) -> Fp8GemmMode {
    if exec == crate::ExecMode::Fast && fp8_dense {
        Fp8GemmMode::FastW8A8 { scratch, scratch_bytes: rows * RESID * 2 }
    } else {
        Fp8GemmMode::Exact
    }
}

/// Decodes the survivor block of `m` verify rows: pairs by ascending token id, `None` for a
/// row that overflowed the cap or held NaN / +Inf.
fn parse_survivors(raw: &[u8], m: usize) -> Result<SurvivorRows, String> {
    if m > VERIFY_SURVIVOR_ROWS || raw.len() < verify_survivor_bytes(m) {
        return Err("Qwen4 survivor block is too small".into());
    }
    let word = |i: usize| u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
    Ok((0..m)
        .map(|row| {
            let count = word(row) as usize;
            let base = VERIFY_SURVIVOR_ROWS + row * VERIFY_SURVIVOR_CAP * 2;
            (count <= VERIFY_SURVIVOR_CAP).then(|| {
                let mut pairs: Vec<(u32, f32)> = (0..count)
                    .map(|i| (word(base + 2 * i), f32::from_bits(word(base + 2 * i + 1))))
                    .collect();
                pairs.sort_unstable_by_key(|pair| pair.0);
                pairs
            })
        })
        .collect())
}

fn tree_depth_span(parents: &[i32]) -> usize {
    let mut depths = [0usize; MAX_VERIFY_B];
    let mut max_d = 0usize;
    for (i, &p) in parents.iter().enumerate() {
        let d = if p >= 0 && (p as usize) < i {
            depths[p as usize] + 1
        } else {
            0
        };
        depths[i] = d;
        max_d = max_d.max(d);
    }
    max_d + 1
}

fn prefill_pass_rows(remaining: usize, capacity: usize) -> usize {
    if remaining < MIN_PREFILL_ROWS {
        remaining
    } else {
        1 << remaining.min(capacity).ilog2()
    }
}

#[derive(Default)]
struct Allocation {
    fixed: usize,
    per_row: usize,
}

impl Allocation {
    fn bytes(&self, rows: usize) -> Result<usize, String> {
        cadd(self.fixed, cmul(rows, self.per_row)?)
    }
}

struct PrefillBudget {
    available: u64,
    lanes: usize,
    resident_per_lane: Allocation,
    merge_peak: Allocation,
}

impl PrefillBudget {
    fn select(&self, requested: usize, max_seq_len: usize) -> Result<usize, String> {
        let mut rows = prefill_pass_rows(max_seq_len.max(MIN_PREFILL_ROWS), requested);
        loop {
            let resident = cmul(self.lanes, self.resident_per_lane.bytes(rows)?)?;
            let needed = resident.max(self.merge_peak.bytes(rows)?) as u64;
            if needed <= self.available {
                return Ok(rows);
            }
            if rows == MIN_PREFILL_ROWS {
                return Err(format!(
                    "Qwen4 CUDA state budget: minimum {rows}-row prefill for {} lane(s) needs \
                     {needed} bytes, only {} available after OS reserve",
                    self.lanes, self.available
                ));
            }
            rows /= 2;
        }
    }
}

const DN_STATE_BYTES: usize = 3 * DN_CONV_DIM * 2 + DN_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * 4;
const PLE_HISTORY_BYTES: usize = PLE_CONV_STATE * RESID * 2;
const INDEX_PAD: usize = 16;
const EXTRA_BLOCKS: usize = 4;

impl Qwen4Config {
    /// Standalone state estimate at index-block boundaries. The allocation
    /// planner additionally rounds partial blocks and paged serving pools.
    pub fn state_layout(&self) -> bare_runtime::mem_guard::Qwen4StateLayout {
        let qsa = self.full_attention_layers().len();
        let fixed = (self.num_hidden_layers - qsa) * DN_STATE_BYTES
            + self.ple_layer_ids.len() * (16 + PLE_HISTORY_BYTES)
            + qsa * (INDEX_PAD + EXTRA_BLOCKS) * IDX_HEAD_DIM * 2
            + (self.vocab_size * 4).max(16);
        bare_runtime::mem_guard::Qwen4StateLayout {
            fixed: fixed as u64,
            per_token: (qsa * (KV_W * 4 + IDX_HEAD_DIM * 2 / IDX_RATIO)) as u64,
            context_limit: self.max_position_embeddings,
        }
    }
}

/// Per-lane scratch, total state, and the part of state allocated up front
/// in the shared paged KV pool (including block tables).
fn fixed_state_and_scratch_bytes(
    d: &Dims,
    total_layers: usize,
    qsa_layers: usize,
    ple_layers: usize,
    max_seq_len: usize,
    splits: usize,
    page_size: Option<usize>,
) -> Result<(usize, usize, usize), String> {
    let alloc_pad = |n: usize| n.max(16);
    let linear_layers = total_layers.saturating_sub(qsa_layers);

    let mut total = 0;
    for fixed in [
        alloc_pad(cmul(cadd(d.experts, 1)?, 4)?),
        alloc_pad(cmul(d.experts, 4)?),
        alloc_pad(4),
        alloc_pad(cmul(QSA_ROWS, cmul(ATTN_OUT, 2)?)?),
        alloc_pad(cmul(QSA_ROWS, cmul(IDX_HEADS, cmul(IDX_HEAD_DIM, 2)?)?)?),
        alloc_pad(cmul(QSA_ROWS, cmul(d.max_blocks, 4)?)?),
        alloc_pad(cmul(QSA_ROWS, cmul(d.max_sel, 4)?)?),
        alloc_pad(cmul(QSA_ROWS, 4)?),
        alloc_pad(cmul(
            QSA_ROWS.min(QSA_ATTN_SUBROWS),
            cmul(QSA_HEADS, cmul(splits, cmul(QSA_HEAD_DIM, 4)?)?)?,
        )?),
        alloc_pad(cmul(
            QSA_ROWS.min(QSA_ATTN_SUBROWS),
            cmul(QSA_HEADS, cmul(splits, 8)?)?,
        )?),
        alloc_pad(cmul(cadd(QSA_ROWS, IDX_RATIO)?, cmul(IDX_HEAD_DIM, 2)?)?),
        cmul(
            linear_layers,
            cadd(
                cmul(2, alloc_pad(cmul(MAX_VERIFY_B, cmul(DN_CONV_DIM, 2)?)?))?,
                cmul(2, alloc_pad(cmul(MAX_VERIFY_B, cmul(DN_V_HEADS, 2)?)?))?,
            )?,
        )?,
        cmul(ple_layers, alloc_pad(cmul(MAX_VERIFY_B, cmul(RESID, 2)?)?))?,
        alloc_pad(cmul(QWEN4_MAX_PREFILL_B, 4)?),
        alloc_pad(4),
        alloc_pad(4),
        alloc_pad(4),
        alloc_pad(cmul(cadd(MAX_VERIFY_B, 1)?, 4)?),
        alloc_pad(cmul(d.n_eos, 4)?),
        alloc_pad(cmul(MAX_VERIFY_B, cmul(d.vocab, 4)?)?),
    ] {
        total = cadd(total, fixed)?;
    }

    let (kv_rows, blocks, table, history) = if let Some(page) = page_size {
        let pages = max_seq_len.div_ceil(page);
        (cmul(pages, page)?, max_seq_len.div_ceil(IDX_RATIO), cmul(pages, 4)?, 8)
    } else {
        (max_seq_len, d.max_blocks, 0, alloc_pad(8))
    };
    let kv = cadd(table, cmul(qsa_layers, cmul(kv_rows, KV_W * 4)?)?)?;
    let indexer = cmul(cadd(blocks, INDEX_PAD)?, IDX_HEAD_DIM * 2)?;
    let ple_per_layer = history + PLE_HISTORY_BYTES;
    let mut state = kv;
    for term in [
        cmul(qsa_layers, indexer)?,
        cmul(linear_layers, DN_STATE_BYTES)?,
        cmul(ple_layers, ple_per_layer)?,
        alloc_pad(cmul(d.vocab, 4)?),
    ] {
        state = cadd(state, term)?;
    }
    Ok((total, state, if page_size.is_some() { kv } else { 0 }))
}

fn e(err: CudaError) -> String {
    err.to_string()
}

fn checked_token(token: i32, vocab: usize) -> Result<u32, String> {
    let token = u32::try_from(token)
        .map_err(|_| format!("Qwen4 device returned negative token {token}"))?;
    if token as usize >= vocab {
        return Err(format!("Qwen4 device returned out-of-range token {token}"));
    }
    Ok(token)
}

/// Device address of an owned buffer or of externally bound state.
trait DevPtr {
    fn dev(&self) -> u64;
}

impl DevPtr for DeviceBuffer {
    fn dev(&self) -> u64 {
        self.as_device_ptr()
    }
}

/// Sequence state owned by the backend, or bound to a serving lane's external allocation
/// ([`CudaQwen4Backend::bind_serving_state`]; `Ext { 0, 0 }` = not yet bound).
enum Mem {
    Own(DeviceBuffer),
    Ext { ptr: u64, bytes: usize },
}

impl DevPtr for Mem {
    fn dev(&self) -> u64 {
        match self {
            Mem::Own(b) => b.as_device_ptr(),
            Mem::Ext { ptr, .. } => *ptr,
        }
    }
}

impl Mem {
    fn unbound() -> Self {
        Mem::Ext { ptr: 0, bytes: 0 }
    }

    fn memset_zero(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        match self {
            Mem::Own(b) => b.memset_zero(stream),
            Mem::Ext { bytes: 0, .. } => Ok(()),
            Mem::Ext { ptr, bytes } => {
                // SAFETY: `ptr` is a live allocation of at least `bytes` bytes owned by the
                // bound serving lane, which outlives this backend's use of it.
                let code =
                    unsafe { bare_cuda::ffi::cuMemsetD8Async(*ptr, 0, *bytes, stream.raw()) };
                if code == bare_cuda::ffi::CUDA_SUCCESS {
                    Ok(())
                } else {
                    Err(CudaError {
                        code,
                        name: format!("CUresult({code})"),
                        message: "memset of bound Qwen4 lane state failed".into(),
                        op: "cuMemsetD8Async",
                    })
                }
            }
        }
    }

    fn copy_from_host(&mut self, src: &[u8], stream: &CudaStream) -> Result<(), CudaError> {
        match self {
            Mem::Own(b) => b.copy_from_host(src, stream),
            Mem::Ext { bytes: 0, .. } => Ok(()),
            Mem::Ext { ptr, .. } => {
                stream.synchronize()?;
                bare_cuda::copy_to_device_sync(*ptr, src)
            }
        }
    }
}

fn p(b: &impl DevPtr) -> u64 {
    b.dev()
}

fn dense(m: &DenseMatrix) -> Dense {
    Dense {
        w: m.weight_ptr(),
        scale: m.scale_ptr().unwrap_or(0),
    }
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain scalars (i32 / u32) without padding; read-only view.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Whether slabs created on the current device are demand paged.
fn vmm_active() -> Result<bool, String> {
    if vmm_disabled_by_env() {
        return Ok(false);
    }
    current_device_ordinal()
        .and_then(CudaDevice::get)
        .and_then(|device| device.supports_vmm())
        .map_err(e)
}

/// Slabs of each QSA layer in a single-lane group: K, V, block keys.
const SLABS_PER_QSA: usize = 3;

/// Bytes of one QSA layer's slabs. Block keys keep the spare rows of `Dims::max_blocks`,
/// which no sequence reaches.
fn qsa_slab_bytes(max_seq_len: usize, max_blocks: usize) -> Result<[usize; SLABS_PER_QSA], String> {
    let kv = cmul(max_seq_len, KV_W * 2)?;
    Ok([kv, kv, cmul(max_blocks, IDX_HEAD_DIM * 2)?])
}

/// The layout rounds up to whole granules, which may pass the exact end of a slab.
fn clamp_to_slabs(needed: &[usize], max_bytes: &[usize]) -> Vec<usize> {
    needed.iter().zip(max_bytes).map(|(&n, &max)| n.min(max)).collect()
}

/// `(slab, bytes)` to clear so that every backed block key is zero. Bytes past the
/// committed size have no memory behind them, and touching them faults the GPU.
fn block_key_clears(layout: &KvSlabLayout, committed: impl Fn(usize) -> usize) -> Vec<(usize, usize)> {
    let planes = layout.planes.iter().enumerate();
    planes
        .filter(|(_, plane)| plane.kind == KvPlaneKind::IndexerBlockKeys)
        .map(|(i, _)| (i, committed(i)))
        .filter(|&(_, bytes)| bytes > 0)
        .collect()
}

/// Releases every token-addressed plane. A failed shrink may already have unmapped some
/// slabs, so the watermark then claims nothing and the next commit backs them again.
fn release_all_tokens(
    watermark: &mut KvCommitWatermark,
    sink: &mut dyn SlabCommitSink,
) -> Result<usize, String> {
    let result = watermark.shrink_tokens(0, sink);
    if result.is_err() {
        *watermark = KvCommitWatermark::new(watermark.layout().clone());
    }
    result
}

/// The QSA K, V and block-key arrays of a backend that owns its sequence state.
struct SingleLaneKv {
    slabs: BudgetedKvSlabs,
    budget: Arc<VmmBudgetTracker>,
    watermark: KvCommitWatermark,
}

struct SlabSink<'a> {
    slabs: &'a mut BudgetedKvSlabs,
    stream: &'a CudaStream,
}

impl SlabCommitSink for SlabSink<'_> {
    fn commit_planes(&mut self, needed: &[usize]) -> Result<usize, String> {
        let needed = clamp_to_slabs(needed, self.slabs.max_bytes());
        self.slabs.ensure_each(&needed, self.stream)
    }
    fn shrink_planes(&mut self, keep: &[usize]) -> Result<usize, String> {
        self.slabs.shrink_each(keep, self.stream)
    }
}

impl SingleLaneKv {
    fn new(
        qsa_layers: usize,
        max_seq_len: usize,
        max_blocks: usize,
        budget: VmmBudgetTracker,
    ) -> Result<Self, String> {
        let sizes = qsa_slab_bytes(max_seq_len, max_blocks)?.repeat(qsa_layers);
        let budget = Arc::new(budget);
        let slabs = BudgetedKvSlabs::new(sizes, Arc::clone(&budget))?;
        let layout = KvSlabLayout::qwen4_single_lane(
            qsa_layers,
            QSA_KV_HEADS,
            QSA_HEAD_DIM,
            IDX_HEAD_DIM,
            IDX_RATIO,
            max_seq_len,
            slabs.granularity().ok_or("Qwen4 has no QSA slabs")?,
        )?;
        Ok(Self {
            slabs,
            budget,
            watermark: KvCommitWatermark::new(layout),
        })
    }

    /// Backs the first `tokens` rows and their block keys; returns the bytes added.
    fn ensure_tokens(&mut self, tokens: usize, stream: &CudaStream) -> Result<usize, String> {
        let mut sink = SlabSink { slabs: &mut self.slabs, stream };
        self.watermark.ensure_tokens(tokens, &mut sink)
    }

    /// Returns all backing memory to the budget after `stream` has finished; the addresses
    /// stay reserved. Eager slabs keep theirs. Returns the bytes released.
    fn shrink_on_reset(&mut self, stream: &CudaStream) -> Result<usize, String> {
        let mut sink = SlabSink { slabs: &mut self.slabs, stream };
        release_all_tokens(&mut self.watermark, &mut sink)
    }

    fn clear_block_keys(&self, stream: &CudaStream) -> Result<(), String> {
        for (i, bytes) in block_key_clears(self.watermark.layout(), |i| self.slabs.committed(i)) {
            let ptr = self.slabs.ptr(i).ok_or("missing Qwen4 block-key slab")?;
            Mem::Ext { ptr, bytes }.memset_zero(stream).map_err(e)?;
        }
        Ok(())
    }
}

/// Zero-initialised device allocations with running byte accounting.
struct Alloc<'a> {
    stream: &'a CudaStream,
    bytes: usize,
}

impl Alloc<'_> {
    fn buf(&mut self, bytes: usize) -> Result<DeviceBuffer, String> {
        let mut b = DeviceBuffer::alloc(bytes.max(16)).map_err(e)?;
        b.memset_zero(self.stream).map_err(e)?;
        self.bytes += b.len_bytes();
        Ok(b)
    }
}

struct DnRt {
    conv: Mem,
    ssm: Mem,
    /// Verify rows kept for the commit: pre-conv `[8, 8192]`, post-conv `[8, 8192]`, a / b `[8, 32]`.
    pre: DeviceBuffer,
    post: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
}

struct QsaRt {
    k: Mem,
    v: Mem,
    block_keys: Mem,
    tail: Mem,
    /// Paged KV (bound serving lane): `[pages] i32` block table and rows per page (0 = contiguous).
    block_table: u64,
    page_size: i32,
}

struct PleRt {
    hist: Mem,
    conv: Mem,
    /// Normed verify rows `[8, 8192]` kept for the commit.
    nrows: DeviceBuffer,
}

#[derive(Default)]
struct LayerRt {
    dn: Option<DnRt>,
    qsa: Option<QsaRt>,
    ple: Option<PleRt>,
}

/// Activation scratch for up to `PREFILL_ROWS` rows (QSA pieces up to `QSA_ROWS`).
struct Scratch {
    /// Activation rows every per-row buffer holds.
    rows: usize,
    x: u64,
    normed: u64,
    mixed: u64,
    hc_t: u64,
    block_out: u64,
    dn_pre: u64,
    dn_post: u64,
    dn_z: u64,
    dn_a: u64,
    dn_b: u64,
    dn_o: u64,
    dn_y: u64,
    qg: u64,
    kp: u64,
    vp: u64,
    iqk: u64,
    attn: u64,
    q_out: u64,
    iq: u64,
    scores: u64,
    sel_idx: u64,
    sel_cnt: u64,
    o_part: u64,
    ml: u64,
    tail_s: u64,
    ple_emb: u64,
    // `[rows, RESID]` BF16 each, live only inside `Net::ple`. Everywhere else `ple_kp` takes
    // the sampled-verify survivors, and `ple_qn` / `ple_kn` the FAST W8A8 activations of the
    // main / shared-expert stream. `ple_qn` is also free during the PLE projections.
    ple_kp: u64,
    ple_kn: u64,
    ple_qn: u64,
    ple_v: u64,
    ple_nrows: u64,
    ple_gate: u64,
    routing: MoeRouting,
    moe: MoeScratch,
    /// Gate/up scratch owned solely by the shared expert on its second stream (`m > 8`).
    /// `MoeScratch.h` is borrowed by the routed experts, so it cannot be shared here.
    moe_shared_h: u64,
    moe_out: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
    Verify,
    VerifyTree,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Seq {
    Decode,
    Verify,
    VerifyTree,
    Commit,
    Accept,
    AcceptTree,
}

#[derive(Clone, Copy)]
struct Step {
    m: usize,
    pos: Pos,
    phase: Phase,
    /// First row of this launch in the token / tap buffers.
    row0: usize,
    /// f32 logits destination for rows `logit_from..m` (0 = no projection).
    logits: u64,
    logit_from: usize,
    /// Argmax of every projected row (verify) or only the last one.
    argmax_all: bool,
}

/// Static per-model numbers.
#[derive(Clone, Copy)]
struct Dims {
    vocab: usize,
    topk: usize,
    experts: usize,
    inter: usize,
    sh_inter: usize,
    eps: f32,
    theta: f32,
    budget_blocks: usize,
    max_blocks: usize,
    max_sel: usize,
    ple_eos: u32,
    n_eos: usize,
    mode: MoeMode,
}

/// One startup decision for every lane sharing these weights.
pub(crate) struct PrefillPlan {
    d: Dims,
    max_seq_len: usize,
    external_state: bool,
    requested: usize,
    rows: usize,
    /// Allocated up front by each backend. Excludes demand-paged QSA state.
    backend_bytes: usize,
    /// Owned QSA state that is only reserved at startup (0 = allocated eagerly).
    demand_paged_bytes: usize,
    /// Everything resident besides KV slabs: weights and all lanes' fixed memory.
    fixed_resident_bytes: u64,
}

impl PrefillPlan {
    pub(crate) fn fixed_resident_bytes(&self) -> u64 {
        self.fixed_resident_bytes
    }
}

#[derive(Default)]
pub(crate) struct LaneReservations<'a> {
    pub page_size: Option<usize>,
    pub tap_bytes: usize,
    pub draft_bytes: usize,
    pub shared_draft_bytes: usize,
    pub lora: &'a [LoraAdapterSpec],
    pub merge: bool,
}

/// Device scalars and logits shared by every sequence.
struct Io {
    /// `[QWEN4_MAX_PREFILL_B]` i32 token ids.
    tokens: DeviceBuffer,
    /// `[1]` i32 position of the first uncommitted token.
    pos: DeviceBuffer,
    /// `[1]` i32 accepted length, `[1]` i32 accept budget.
    acc: DeviceBuffer,
    budget: DeviceBuffer,
    /// `[MAX_VERIFY_B + 1]` i32: argmax rows, then the accepted length (accept graph).
    out: DeviceBuffer,
    eos: DeviceBuffer,
    /// `[MAX_VERIFY_B, vocab]` f32 verify logits, `[vocab]` f32 committed row.
    work: DeviceBuffer,
    committed: Mem,
}

#[derive(Clone, PartialEq)]
struct TapCfg {
    ptr: u64,
    layers: Vec<usize>,
    mode: Qwen4TapMode,
}

/// Everything a captured sequence reads. Immutable while graphs exist.
struct Net {
    exec_mode: crate::ExecMode,
    k: Qwen4Kernels,
    stream: CudaStream,
    /// Dedicated stream for the prefill shared expert. Prefill is eager, so no CUDA graph
    /// captures this stream; decode / verify keep using the fused single-stream path.
    shared_stream: CudaStream,
    /// Recorded on `stream` once the shared-expert input is ready; `shared_stream` waits.
    shared_input_ready: CudaEvent,
    /// Recorded on `shared_stream` after the shared expert; `stream` waits before combine.
    shared_done: CudaEvent,
    w: Arc<Qwen4Weights>,
    d: Dims,
    layers: Vec<LayerRt>,
    s: Scratch,
    io: Io,
    taps: TapCfg,
    /// LoRA adapters (dynamic side branches through `d_active_lora`, or merged weights).
    lora: Option<LoraBank>,
    /// Hook ids per layer (index `layers.len()`: global hooks such as `lm_head`).
    hooks: Vec<HashMap<&'static str, usize>>,
    /// `[8, 2 * sh_inter]` BF16 shared-expert gate | up LoRA deltas (decode / verify).
    delta_gu: Option<DeviceBuffer>,
    /// Routed-expert LoRA hook ids `[gate, up, down]` per layer.
    moe_ids: Vec<[usize; 3]>,
    /// Routed-expert LoRA buffers: `[PREFILL_ROWS * topk, 2 I]` pre-SiLU deltas and (W4A4)
    /// `[PREFILL_ROWS * topk, I]` BF16 activations for the LoRA down.
    moe_delta_gu: Option<DeviceBuffer>,
    moe_h_out: Option<DeviceBuffer>,
    /// Skip the last layer's work after its attention when no row of the pass is read:
    /// no logits and no tap of the last layer. Exact: the skipped outputs are never used.
    skip_unused_tail: bool,
    /// Per layer: all routed experts share one gate and one up input scale, bit for bit.
    moe_shared_input_scale: Vec<bool>,
    _scratch: Vec<DeviceBuffer>,
}

pub struct CudaQwen4Backend {
    // Destroy executable graphs before releasing their modules and buffers.
    graphs: HashMap<(Seq, usize), CudaGraphExec>,
    full: Option<DeviceBuffer>,
    host_taps: Option<DeviceBuffer>,
    /// Reusable host storage for the bounded output download. The stream wait above each
    /// parse makes the byte/word lifetimes explicit; neither buffer is pinned.
    out_raw: Vec<u8>,
    out_words: Vec<i32>,
    fk: Option<Fp8DenseKernels>,
    ik: InklingKernels,
    net: Net,
    graphs_on: bool,
    prefill_rows: usize,
    pass_stats: Qwen4PrefillPassStats,
    log_passes: bool,
    pos: usize,
    max_seq_len: usize,
    last_verify: usize,
    captures: usize,
    /// Owned QSA state; `None` once a serving lane's state is bound. The cell lets a
    /// checkpoint restore, which only borrows the engine, back its rows.
    kv: Option<RefCell<SingleLaneKv>>,
    ctx: CudaContext,
}

impl Drop for CudaQwen4Backend {
    fn drop(&mut self) {
        let _ = self.ctx.set_current();
        let _ = self.net.stream.synchronize();
        let _ = self.net.shared_stream.synchronize();
        self.graphs.clear();
    }
}

impl CudaQwen4Backend {
    /// Streams the checkpoint (`fp8_dense`: rowwise-E4M3 dense matrices) and allocates the
    /// sequence state for `max_seq_len` tokens.
    pub fn load(
        dir: &Path,
        ctx: CudaContext,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        let rows = configured_prefill_rows_from_env()?;
        Self::load_with_prefill_rows(dir, ctx, max_seq_len, fp8_dense, experts, guard, rows)
    }

    /// Internal test-only loader with an explicit outer prefill capacity (`512..=8192`).
    pub fn load_with_prefill_rows(
        dir: &Path,
        ctx: CudaContext,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        guard: &MemoryGuard,
        prefill_rows: usize,
    ) -> Result<Self, String> {
        let rows = validate_prefill_rows(prefill_rows)?;
        let w = Self::load_weights(dir, &ctx, fp8_dense, guard)?;
        Self::from_shared_weights_with_prefill_rows(w, ctx, max_seq_len, experts, guard, false, rows)
    }

    /// Validates the checkpoint and loads its weights once, for [`Self::from_shared_weights`].
    pub fn load_weights(
        dir: &Path,
        ctx: &CudaContext,
        fp8_dense: bool,
        guard: &MemoryGuard,
    ) -> Result<Arc<Qwen4Weights>, String> {
        ctx.set_current().map_err(e)?;
        let c = Qwen4Config::from_dir(dir)?;
        check_config(&c, dir)?;
        Ok(Arc::new(Qwen4Weights::from_dir(
            dir, ctx, guard, fp8_dense,
        )?))
    }

    /// A backend over resident weights shared with other backends (multi-lane serving).
    /// `external_state`: allocate no sequence state (DeltaNet / QSA / PLE / committed
    /// logits); [`Self::bind_serving_state`] must bind a serving lane's state before use.
    pub fn from_shared_weights(
        w: Arc<Qwen4Weights>,
        ctx: CudaContext,
        max_seq_len: usize,
        experts: ExpertMode,
        guard: &MemoryGuard,
        external_state: bool,
    ) -> Result<Self, String> {
        let rows = configured_prefill_rows_from_env()?;
        Self::from_shared_weights_with_prefill_rows(
            w,
            ctx,
            max_seq_len,
            experts,
            guard,
            external_state,
            rows,
        )
    }

    /// Shared-weights constructor with an explicit outer prefill ceiling.
    pub fn from_shared_weights_with_prefill_rows(
        w: Arc<Qwen4Weights>,
        ctx: CudaContext,
        max_seq_len: usize,
        experts: ExpertMode,
        guard: &MemoryGuard,
        external_state: bool,
        requested_prefill_rows: usize,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(e)?;
        let plan = Self::plan_prefill(
            &w, max_seq_len, experts, guard, external_state, requested_prefill_rows,
            1, LaneReservations::default(),
        )?;
        Self::from_plan(w, ctx, guard, &plan)
    }

    /// Call with the target device's context current.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_prefill(
        w: &Qwen4Weights,
        max_seq_len: usize,
        experts: ExpertMode,
        guard: &MemoryGuard,
        external_state: bool,
        requested_prefill_rows: usize,
        lanes: usize,
        reserve: LaneReservations<'_>,
    ) -> Result<PrefillPlan, String> {
        let requested_prefill_rows = validate_prefill_rows(requested_prefill_rows)?;
        let c = &w.config;
        if max_seq_len == 0 || max_seq_len > c.max_position_embeddings {
            return Err(format!("Qwen4 max_seq_len {max_seq_len} out of range"));
        }
        let budget_blocks = c.indexer_budget / c.indexer_compress_ratio;
        let max_sel = cadd(cmul(4, budget_blocks)?, 3)?;
        let max_blocks = cadd(max_seq_len.div_ceil(IDX_RATIO), EXTRA_BLOCKS)?;
        let d = Dims {
            vocab: c.vocab_size,
            topk: c.num_experts_per_tok,
            experts: c.num_experts,
            inter: c.moe_intermediate_size,
            sh_inter: c.shared_expert_intermediate_size,
            eps: c.rms_norm_eps,
            theta: c.rope_theta as f32,
            budget_blocks,
            max_blocks,
            max_sel,
            ple_eos: c.ple_eos_token_id,
            n_eos: c.eos_token_ids.len(),
            mode: match experts {
                ExpertMode::W4A16 => MoeMode::W4A16,
                ExpertMode::W4A4 => MoeMode::W4A4,
            },
        };
        let splits = Qwen4Kernels::qsa_splits(max_sel);
        let qsa_layers = w
            .layers
            .iter()
            .filter(|l| matches!(l.stage, Qwen4StageWeights::FullQsa { .. }))
            .count();
        let ple_layer_count = w.layers.iter().filter(|l| l.ple.is_some()).count();
        let (scratch, state, pool_per_lane) = fixed_state_and_scratch_bytes(
            &d, w.layers.len(), qsa_layers, ple_layer_count, max_seq_len, splits, reserve.page_size,
        )?;
        let demand_paged_bytes = if !external_state && qsa_layers > 0 && vmm_active()? {
            let [k, v, block_keys] = qsa_slab_bytes(max_seq_len, max_blocks)?;
            cmul(qsa_layers, cadd(cadd(k, v)?, block_keys)?)?
        } else {
            0
        };
        let backend_fixed = if external_state {
            scratch
        } else {
            cadd(scratch, state - demand_paged_bytes)?
        };
        let backend_row = prefill_row_scratch_bytes(&d, c.ple_embed_dim)?;
        let lora = w.lora_bytes(reserve.lora, reserve.merge, experts)?;
        let mut fixed_per_lane = backend_fixed;
        if reserve.page_size.is_some() {
            fixed_per_lane = cadd(fixed_per_lane, state)?;
        }
        let private_draft = reserve.draft_bytes.checked_sub(reserve.shared_draft_bytes)
            .ok_or("invalid shared Qwen4 draft reservation")?;
        for bytes in [reserve.tap_bytes, private_draft, lora.fixed] {
            fixed_per_lane = cadd(fixed_per_lane, bytes)?;
        }
        // Only lane zero merges, before the bank and drafter are allocated.
        // Paged serving already owns the entire KV pool; standalone owns taps.
        let merge_peak = if lora.merge_staging > 0 {
            let live = if reserve.page_size.is_some() {
                cmul(lanes, pool_per_lane)?
            } else {
                reserve.tap_bytes
            };
            Allocation {
                fixed: cadd(cadd(backend_fixed, live)?, lora.merge_staging)?,
                per_row: backend_row,
            }
        } else {
            Allocation::default()
        };
        // The live ceiling already reflects resident weights; only subtract them from the cap.
        let mem = guard.compute_budget(0).map_err(|err| err.to_string())?;
        let budget = PrefillBudget {
            available: mem.hard_ceiling_bytes.min(
                mem.effective_total_bytes
                    .saturating_sub(mem.os_reserve_bytes)
                    .saturating_sub(w.total_gpu_bytes()),
            ).saturating_sub(reserve.shared_draft_bytes as u64)
                .saturating_sub(if lanes >= 8 { bare_runtime::mem_guard::qwen4::SAFETY_BYTES } else { 0 }),
            lanes,
            resident_per_lane: Allocation {
                fixed: fixed_per_lane,
                per_row: cadd(backend_row, lora.per_row)?,
            },
            merge_peak,
        };
        let rows = budget.select(requested_prefill_rows, max_seq_len)?;
        // The paged pool is charged as it commits, so it is not fixed.
        let lane_bytes = budget.resident_per_lane.bytes(rows)?;
        let fixed_lanes = cmul(lanes, lane_bytes.saturating_sub(pool_per_lane))?;
        let fixed_resident_bytes = w
            .total_gpu_bytes()
            .checked_add(cadd(fixed_lanes, reserve.shared_draft_bytes)? as u64)
            .ok_or("Qwen4 resident byte count overflow")?;
        Ok(PrefillPlan {
            d, max_seq_len, external_state, requested: requested_prefill_rows, rows,
            backend_bytes: cadd(backend_fixed, cmul(rows, backend_row)?)?,
            demand_paged_bytes, fixed_resident_bytes,
        })
    }

    pub(crate) fn from_plan(
        w: Arc<Qwen4Weights>,
        ctx: CudaContext,
        guard: &MemoryGuard,
        plan: &PrefillPlan,
    ) -> Result<Self, String> {
        let PrefillPlan {
            d, max_seq_len, external_state, requested: requested_prefill_rows,
            rows: r, backend_bytes: budgeted_bytes, demand_paged_bytes, fixed_resident_bytes,
        } = *plan;
        ctx.set_current().map_err(e)?;
        let c = w.config.clone();
        let k = Qwen4Kernels::load().map_err(e)?;
        let stream = if external_state {
            CudaStream::new_non_blocking()
        } else {
            CudaStream::new()
        }
        .map_err(e)?;
        // The prefill shared expert runs here, forked/joined with `stream` by events.
        let shared_stream = CudaStream::new_non_blocking().map_err(e)?;
        let shared_input_ready = CudaEvent::new().map_err(e)?;
        let shared_done = CudaEvent::new().map_err(e)?;
        let ik = InklingKernels::load().map_err(e)?;
        // Native FP8 projections use Qwen4Kernels with each matrix's own scale.
        // The extra kernels are for the optional FP8 LM head and drafter.
        let fk = if w.fp8_dense {
            Some(Fp8DenseKernels::load().map_err(e)?)
        } else {
            None
        };
        let (max_sel, max_blocks) = (d.max_sel, d.max_blocks);
        let splits = Qwen4Kernels::qsa_splits(max_sel);
        // If another process consumed memory since planning, fail rather than
        // silently assigning a narrower width to a later lane.
        let host = guard.check_headroom(budgeted_bytes as u64)
            .map_err(|err| format!("Qwen4 CUDA state budget: {err}"))?;
        if demand_paged_bytes > 0 {
            // `host` already reflects the resident weights, so only new bytes are fixed here.
            let startup = plan_vmm_startup(
                guard, &host, budgeted_bytes as u64, 0, demand_paged_bytes as u64,
            )
            .map_err(|err| format!("Qwen4 CUDA state budget: {err}"))?;
            if startup.oversubscribed_virtual {
                if let Some(warning) = startup.warnings.last() {
                    eprintln!("Qwen4: {warning}");
                }
            }
        }
        let fallback_to_512 = r == MIN_PREFILL_ROWS && requested_prefill_rows > r;
        let mut keep = Vec::new();
        let mut a = Alloc {
            stream: &stream,
            bytes: 0,
        };
        let mut sbuf = |a: &mut Alloc<'_>, bytes: usize| -> Result<u64, String> {
            let b = a.buf(bytes)?;
            let ptr = p(&b);
            keep.push(b);
            Ok(ptr)
        };
        let (e_n, topk, it) = (d.experts, d.topk, d.inter);
        let routing = MoeRouting {
            topk_ids: sbuf(&mut a, r * topk * 4)?,
            topk_w: sbuf(&mut a, r * topk * 2)?,
            expert_start: sbuf(&mut a, (e_n + 1) * 4)?,
            pair_list: sbuf(&mut a, r * topk * 4)?,
            active: sbuf(&mut a, e_n * 4)?,
            n_active: sbuf(&mut a, 4)?,
            logits: sbuf(&mut a, r * e_n * 2)?,
        };
        let moe = MoeScratch {
            h: sbuf(&mut a, r * topk.max(2) * it.max(d.sh_inter) * 2)?,
            y: sbuf(&mut a, r * topk * HIDDEN * 2)?,
            sh_h: sbuf(&mut a, r * d.sh_inter * 2)?,
            sh_y: sbuf(&mut a, r * HIDDEN * 2)?,
            sh_gate: sbuf(&mut a, r * 2)?,
        };
        let s = Scratch {
            rows: r,
            x: sbuf(&mut a, r * RESID * 2)?,
            normed: sbuf(&mut a, r * RESID * 2)?,
            mixed: sbuf(&mut a, r * HIDDEN * 2)?,
            hc_t: sbuf(&mut a, r * HC_LOWRANK * 2)?,
            block_out: sbuf(&mut a, r * HIDDEN * 2)?,
            dn_pre: sbuf(&mut a, r * DN_CONV_DIM * 2)?,
            dn_post: sbuf(&mut a, r * DN_CONV_DIM * 2)?,
            dn_z: sbuf(&mut a, r * DN_O * 2)?,
            dn_a: sbuf(&mut a, r * DN_V_HEADS * 2)?,
            dn_b: sbuf(&mut a, r * DN_V_HEADS * 2)?,
            dn_o: sbuf(&mut a, r * DN_O * 2)?,
            dn_y: sbuf(&mut a, r * DN_O * 2)?,
            qg: sbuf(&mut a, r * QG_W * 2)?,
            kp: sbuf(&mut a, r * KV_W * 2)?,
            vp: sbuf(&mut a, r * KV_W * 2)?,
            iqk: sbuf(&mut a, r * IQK_W * 2)?,
            attn: sbuf(&mut a, r * ATTN_OUT * 2)?,
            q_out: sbuf(&mut a, QSA_ROWS * ATTN_OUT * 2)?,
            iq: sbuf(&mut a, QSA_ROWS * IDX_HEADS * IDX_HEAD_DIM * 2)?,
            scores: sbuf(&mut a, QSA_ROWS * max_blocks * 4)?,
            sel_idx: sbuf(&mut a, QSA_ROWS * max_sel * 4)?,
            sel_cnt: sbuf(&mut a, QSA_ROWS * 4)?,
            o_part: sbuf(
                &mut a,
                QSA_ROWS.min(QSA_ATTN_SUBROWS) * QSA_HEADS * splits * QSA_HEAD_DIM * 4,
            )?,
            ml: sbuf(
                &mut a,
                QSA_ROWS.min(QSA_ATTN_SUBROWS) * QSA_HEADS * splits * 2 * 4,
            )?,
            tail_s: sbuf(&mut a, (QSA_ROWS + IDX_RATIO) * IDX_HEAD_DIM * 2)?,
            ple_emb: sbuf(&mut a, r * c.ple_embed_dim * 2)?,
            ple_kp: sbuf(&mut a, r * RESID * 2)?,
            ple_kn: sbuf(&mut a, r * RESID * 2)?,
            ple_qn: sbuf(&mut a, r * RESID * 2)?,
            ple_v: sbuf(&mut a, r * HIDDEN * 2)?,
            ple_nrows: sbuf(&mut a, r * RESID * 2)?,
            ple_gate: sbuf(&mut a, r * HC * 4)?,
            routing,
            moe,
            moe_shared_h: sbuf(&mut a, r * d.sh_inter * 4)?,
            moe_out: sbuf(&mut a, r * HIDDEN * 2)?,
        };
        // sequence state: owned, or left unbound for an external serving lane
        let own = |a: &mut Alloc<'_>, bytes: usize| -> Result<Mem, String> {
            if external_state {
                Ok(Mem::unbound())
            } else {
                a.buf(bytes).map(Mem::Own)
            }
        };
        let qsa_layers = w
            .layers
            .iter()
            .filter(|lw| matches!(lw.stage, Qwen4StageWeights::FullQsa { .. }))
            .count();
        let kv = if external_state || qsa_layers == 0 {
            None
        } else {
            let policy = VmmBudgetPolicy::from_guard_config(guard.config(), fixed_resident_bytes);
            let budget = VmmBudgetTracker::new(policy).map_err(|err| err.to_string())?;
            let kv = SingleLaneKv::new(qsa_layers, max_seq_len, max_blocks, budget)?;
            if (kv.slabs.mode() == VmmBackingMode::Vmm) != (demand_paged_bytes > 0) {
                return Err("Qwen4 VMM availability changed since planning".into());
            }
            if demand_paged_bytes == 0 {
                a.bytes += kv.slabs.stats().reserved_bytes;
            }
            Some(kv)
        };
        // `bytes: 0`: these are cleared through `SingleLaneKv`, which knows what is backed.
        let slab_mem = |slab: usize| match &kv {
            Some(kv) => kv.slabs.ptr(slab).map_or_else(Mem::unbound, |ptr| Mem::Ext { ptr, bytes: 0 }),
            None => Mem::unbound(),
        };
        let mut next_slab = 0;
        let ple_layers = c.ple_layers_zero_based();
        let mut layers = Vec::with_capacity(w.layers.len());
        for (i, lw) in w.layers.iter().enumerate() {
            let mut rt = LayerRt::default();
            match lw.stage {
                Qwen4StageWeights::Linear { .. } => {
                    rt.dn = Some(DnRt {
                        conv: own(&mut a, 3 * DN_CONV_DIM * 2)?,
                        ssm: own(&mut a, DN_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * 4)?,
                        pre: a.buf(MAX_VERIFY_B * DN_CONV_DIM * 2)?,
                        post: a.buf(MAX_VERIFY_B * DN_CONV_DIM * 2)?,
                        a: a.buf(MAX_VERIFY_B * DN_V_HEADS * 2)?,
                        b: a.buf(MAX_VERIFY_B * DN_V_HEADS * 2)?,
                    })
                }
                Qwen4StageWeights::FullQsa { .. } => {
                    rt.qsa = Some(QsaRt {
                        k: slab_mem(next_slab),
                        v: slab_mem(next_slab + 1),
                        block_keys: slab_mem(next_slab + 2),
                        tail: own(&mut a, 16 * IDX_HEAD_DIM * 2)?,
                        block_table: 0,
                        page_size: 0,
                    });
                    next_slab += SLABS_PER_QSA;
                }
            }
            if lw.ple.is_some() != ple_layers.contains(&i) {
                return Err(format!("Qwen4 PLE weights / config disagree on layer {i}"));
            }
            if lw.ple.is_some() {
                rt.ple = Some(PleRt {
                    hist: own(&mut a, 8)?,
                    conv: own(&mut a, PLE_CONV_STATE * RESID * 2)?,
                    nrows: a.buf(MAX_VERIFY_B * RESID * 2)?,
                });
            }
            layers.push(rt);
        }
        let eos: Vec<i32> = c.eos_token_ids.iter().map(|&t| t as i32).collect();
        let mut io = Io {
            tokens: a.buf(QWEN4_MAX_PREFILL_B * 4)?,
            pos: a.buf(4)?,
            acc: a.buf(4)?,
            budget: a.buf(4)?,
            out: a.buf((MAX_VERIFY_B + 1) * 4)?,
            eos: a.buf(eos.len() * 4)?,
            work: a.buf(MAX_VERIFY_B * c.vocab_size * 4)?,
            committed: own(&mut a, c.vocab_size * 4)?,
        };
        if a.bytes != budgeted_bytes {
            return Err(format!(
                "Qwen4 CUDA state budget mismatch: accounted {budgeted_bytes} bytes, allocated {} bytes",
                a.bytes
            ));
        }
        io.eos.copy_from_host(bytes_of(&eos), &stream).map_err(e)?;
        stream.synchronize().map_err(e)?;
        let moe_shared_input_scale = w
            .layers
            .iter()
            .map(|lw| shared_input_scale(&lw.moe.w13_input_scale, d.experts))
            .collect::<Result<Vec<_>, _>>()?;
        let mut backend = Self {
            net: Net {
                exec_mode: crate::ExecMode::Exact,
                skip_unused_tail: true,
                moe_shared_input_scale,
                k,
                stream,
                shared_stream,
                shared_input_ready,
                shared_done,
                w,
                d,
                layers,
                s,
                io,
                taps: TapCfg {
                    ptr: 0,
                    layers: Vec::new(),
                    mode: Qwen4TapMode::default(),
                },
                lora: None,
                hooks: Vec::new(),
                delta_gu: None,
                moe_ids: Vec::new(),
                moe_delta_gu: None,
                moe_h_out: None,
                _scratch: keep,
            },
            ik,
            fk,
            graphs: HashMap::new(),
            graphs_on: std::env::var("BARE_QWEN4_GRAPHS").map_or(true, |v| v != "0"),
            prefill_rows: r,
            pass_stats: Qwen4PrefillPassStats {
                requested_prefill_rows,
                active_prefill_rows: r,
                fallback_to_512,
                ..Default::default()
            },
            log_passes: std::env::var("BARE_QWEN4_EXP_LOG_PASSES")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            pos: 0,
            max_seq_len,
            last_verify: 0,
            captures: 0,
            full: None,
            host_taps: None,
            out_raw: vec![0; output_download_bytes(MAX_VERIFY_B + 1)?],
            out_words: Vec::with_capacity(MAX_VERIFY_B + 1),
            kv: kv.map(RefCell::new),
            ctx,
        };
        backend.reset()?;
        Ok(backend)
    }

    pub fn weights(&self) -> &Qwen4Weights {
        &self.net.w
    }

    /// Denied VMM commits for owned QSA slabs, or `0` when this backend has no KV budget.
    pub fn vmm_denied_total(&self) -> u64 {
        match &self.kv {
            Some(kv) => crate::kv_slab::vmm_denied_count(Some(kv.borrow().budget.as_ref())),
            None => 0,
        }
    }

    /// Backs owned QSA state for a sequence of `tokens` tokens, before anything writes it.
    /// Returns the bytes added. New memory is zeroed in order on the backend's stream.
    fn ensure_kv_committed(&self, tokens: usize) -> Result<usize, String> {
        match &self.kv {
            Some(kv) => kv.borrow_mut().ensure_tokens(tokens, &self.net.stream),
            None => Ok(0),
        }
    }

    /// Registers `specs[0]` as statically merged into the shared weights by another backend
    /// (its `load_lora(specs, true)`), without merging it again.
    pub fn load_lora_premerged(
        &mut self,
        specs: &[LoraAdapterSpec],
    ) -> Result<Vec<LoraAdapterInfo>, String> {
        if self.net.lora.is_some() {
            return Err("LoRA adapters are already loaded on this Qwen4 engine".into());
        }
        self.ctx.set_current().map_err(e)?;
        let (reg, hooks, moe_ids) = self.net.w.lora_registry();
        let bank = LoraBank::load_premerged(&reg, specs, &self.net.stream)?;
        let infos = bank.infos().to_vec();
        self.net.hooks = hooks;
        self.net.moe_ids = moe_ids;
        self.net.lora = Some(bank);
        Ok(infos)
    }

    /// Rebinds the sequence state to a serving lane's allocations: DeltaNet conv / SSM, QSA
    /// indexer keys / tail, PLE history, committed logits (`state`) and paged QSA K/V (`qsa`,
    /// one per QSA layer, with block tables). Drops owned copies and every captured graph;
    /// the position becomes `state.pos`.
    pub fn bind_serving_state(
        &mut self,
        state: Qwen4DeviceStateView,
        qsa: Vec<QsaCache>,
    ) -> Result<(), String> {
        self.ctx.set_current().map_err(e)?;
        self.net.stream.synchronize().map_err(e)?;
        let count = |f: fn(&LayerRt) -> bool| self.net.layers.iter().filter(|rt| f(rt)).count();
        let (nl, nq, np) = (
            count(|r| r.dn.is_some()),
            count(|r| r.qsa.is_some()),
            count(|r| r.ple.is_some()),
        );
        let v = &state;
        let ok = v.num_linear == nl
            && v.linear_conv_bf16.len() == nl
            && v.linear_ssm_f32.len() == nl
            && v.num_qsa == nq
            && qsa.len() == nq
            && v.qsa_indexer_block_keys_bf16.len() == nq
            && v.qsa_indexer_raw_tail_bf16.len() == nq
            && v.num_ple == np
            && v.ple_token_hist_u32.len() == np
            && v.ple_conv_hist_bf16.len() == np
            && v.vocab_size == self.net.d.vocab
            && v.conv_dim == DN_CONV_DIM
            && v.kv_heads * v.head_dim == KV_W
            && v.ssm_heads == DN_V_HEADS
            && v.ssm_dim == DN_HEAD_DIM
            && v.indexer_head_dim == IDX_HEAD_DIM
            && v.indexer_compress_ratio == IDX_RATIO
            && v.logits_ptr != 0
            && v.pos <= self.max_seq_len
            && qsa
                .iter()
                .all(|c| c.k != 0 && c.v != 0 && c.block_table != 0 && c.page_size > 0);
        if !ok {
            return Err("Qwen4 serving-lane state does not match this backend".into());
        }
        let blocks = self.max_seq_len.div_ceil(IDX_RATIO) * IDX_HEAD_DIM * 2;
        let ext = |ptr: u64, bytes: usize| Mem::Ext { ptr, bytes };
        let (mut li, mut qi, mut pi) = (0, 0, 0);
        for rt in &mut self.net.layers {
            if let Some(dn) = &mut rt.dn {
                dn.conv = ext(v.linear_conv_bf16[li], 3 * DN_CONV_DIM * 2);
                dn.ssm = ext(
                    v.linear_ssm_f32[li],
                    DN_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * 4,
                );
                li += 1;
            }
            if let Some(q) = &mut rt.qsa {
                let c = qsa[qi];
                // paged K / V: never cleared (rows are written before they are attended)
                q.k = ext(c.k, 0);
                q.v = ext(c.v, 0);
                q.block_table = c.block_table;
                q.page_size = c.page_size;
                q.block_keys = ext(v.qsa_indexer_block_keys_bf16[qi], blocks);
                q.tail = ext(v.qsa_indexer_raw_tail_bf16[qi], 16 * IDX_HEAD_DIM * 2);
                qi += 1;
            }
            if let Some(pr) = &mut rt.ple {
                pr.hist = ext(v.ple_token_hist_u32[pi], 8);
                pr.conv = ext(v.ple_conv_hist_bf16[pi], PLE_CONV_STATE * RESID * 2);
                pi += 1;
            }
        }
        self.net.io.committed = ext(v.logits_ptr, self.net.d.vocab * 4);
        // captured graphs hold the previous state addresses
        self.graphs.clear();
        self.kv = None;
        self.pos = v.pos;
        self.last_verify = 0;
        self.upload_i32(|io| &mut io.pos, v.pos as i32)?;
        self.net.stream.synchronize().map_err(e)
    }

    fn set_taps(&mut self, ptr: u64, layers: &[usize], mode: Qwen4TapMode) {
        let cfg = TapCfg {
            ptr,
            layers: layers.to_vec(),
            mode,
        };
        if cfg != self.net.taps {
            self.graphs.clear();
            self.net.taps = cfg;
        }
    }

    fn launch(&mut self, seq: Seq, m: usize) -> Result<(), String> {
        if !self.graphs_on {
            return self.net.seq(seq, m).map_err(e);
        }
        if !self.graphs.contains_key(&(seq, m)) {
            let net = &self.net;
            let graph = CudaGraphExec::capture(&net.stream, || net.seq(seq, m)).map_err(e)?;
            self.captures += 1;
            self.graphs.insert((seq, m), graph);
        }
        self.graphs[&(seq, m)].launch(&self.net.stream).map_err(e)
    }

    fn upload_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.net
            .io
            .tokens
            .copy_from_host(bytes_of(&ids), &self.net.stream)
            .map_err(e)
    }

    fn upload_tree(&mut self, tokens: &[u32], parents: &[i32; MAX_VERIFY_B]) -> Result<(), String> {
        let mut packed = [0i32; MAX_VERIFY_B * 2];
        for (i, &t) in tokens.iter().enumerate() {
            packed[i] = t as i32;
        }
        packed[MAX_VERIFY_B..].copy_from_slice(parents);
        self.net
            .io
            .tokens
            .copy_from_host(bytes_of(&packed), &self.net.stream)
            .map_err(e)
    }

    fn download_tree_accept(&self) -> Result<([i32; MAX_VERIFY_B], [i32; MAX_VERIFY_B], usize), String> {
        let mut raw = [0u8; (MAX_VERIFY_B * 2 + 1) * 4];
        bare_cuda::copy_from_device_on_stream(
            &mut raw,
            self.net.d_tree_path(),
            &self.net.stream,
        )
        .map_err(e)?;
        let words: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let mut path = [0i32; MAX_VERIFY_B];
        let mut emitted = [0i32; MAX_VERIFY_B];
        path.copy_from_slice(&words[..MAX_VERIFY_B]);
        emitted.copy_from_slice(&words[MAX_VERIFY_B..MAX_VERIFY_B * 2]);
        let acc = words[MAX_VERIFY_B * 2] as usize;
        Ok((path, emitted, acc))
    }

    fn upload_i32(
        &mut self,
        which: fn(&mut Io) -> &mut DeviceBuffer,
        v: i32,
    ) -> Result<(), String> {
        let stream = &self.net.stream;
        which(&mut self.net.io)
            .copy_from_host(&v.to_le_bytes(), stream)
            .map_err(e)
    }

    fn download_out(&mut self, n: usize) -> Result<&[i32], String> {
        let bytes = output_download_bytes(n)?;
        if bytes > self.out_raw.len() {
            return Err("Qwen4 output download exceeds the staging buffer".into());
        }
        if bytes == 0 {
            self.out_words.clear();
            return Ok(&self.out_words);
        }
        {
            let raw = &mut self.out_raw[..bytes];
            self.net
                .io
                .out
                .copy_to_host(raw, &self.net.stream)
                .map_err(e)?;
        }
        // Keep the wait: the reusable host allocation is not pinned, so it must remain alive
        // and unchanged until the asynchronous copy has completed.
        self.net.stream.synchronize().map_err(e)?;
        self.out_words.clear();
        self.out_words.extend(
            self.out_raw[..bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b)),
        );
        Ok(&self.out_words)
    }

    /// Largest QSA attention span of positions `base..base + m` (host-side bookkeeping).
    fn attended(&self, base: usize, m: usize) -> usize {
        if m == 0 {
            return 0;
        }
        let p = base + m - 1;
        let complete = (p + 1) / IDX_RATIO;
        complete.min(self.net.d.budget_blocks) * IDX_RATIO + (p + 1) - complete * IDX_RATIO
    }

    fn prefill(&mut self, tokens: &[u32], full_logits: bool) -> Result<Qwen4DeviceStep, String> {
        let n = tokens.len();
        let vocab = self.net.d.vocab;
        self.upload_tokens(tokens)?;
        if full_logits
            && self
                .full
                .as_ref()
                .is_none_or(|b| b.len_bytes() < n * vocab * 4)
        {
            self.full = Some(DeviceBuffer::alloc(n * vocab * 4).map_err(e)?);
        }
        let full = if full_logits {
            self.full.as_ref().map(p)
        } else {
            None
        };
        self.pass_stats.last_passes.clear();
        let mut r0 = 0usize;
        while r0 < n {
            let rem = n - r0;
            // Preserve exact partial-tail width (`rem < 512`) so GEMV (`m <= 8`) vs MMA (`m > 8`)
            // and `w13_stream` vs `w13_w4a4` dispatch identically to `MIN_PREFILL_ROWS = 512`.
            let m = prefill_pass_rows(rem, self.prefill_rows);
            if m > MIN_PREFILL_ROWS {
                self.pass_stats.passes_wide += 1;
            } else if m == MIN_PREFILL_ROWS {
                self.pass_stats.passes_512 += 1;
            } else {
                self.pass_stats.passes_tail += 1;
            }
            self.pass_stats.last_passes.push(m);
            let last = r0 + m == n;
            let (logits, logit_from) = match full {
                Some(f) => (f + (r0 * vocab * 4) as u64, 0),
                None if last => (p(&self.net.io.committed), m - 1),
                None => (0, m),
            };
            let st = Step {
                m,
                pos: Pos::Host((self.pos + r0) as i32),
                phase: Phase::Prefill,
                row0: r0,
                logits,
                logit_from,
                argmax_all: false,
            };
            self.net.forward(&st).map_err(e)?;
            r0 += m;
        }
        if self.log_passes {
            eprintln!(
                "[qwen4-exp-prefill] n={n} requested_rows={} active_rows={} fallback={} passes={:?}",
                self.pass_stats.requested_prefill_rows,
                self.pass_stats.active_prefill_rows,
                self.pass_stats.active_prefill_rows < self.pass_stats.requested_prefill_rows,
                self.pass_stats.last_passes
            );
        }
        let net = &self.net;
        if let Some(f) = full {
            net.k
                .commit_finalize(
                    &net.stream,
                    f,
                    vocab,
                    p(&net.io.committed),
                    vocab,
                    Rows::Host(n as i32),
                    0,
                )
                .map_err(e)?;
        }
        let attended = self.attended(self.pos, n);
        self.pos += n;
        self.upload_i32(|io| &mut io.pos, self.pos as i32)?;
        let argmax = self.download_out(1)?;
        let token = argmax
            .first()
            .ok_or_else(|| "Qwen4 device returned no argmax token".to_string())?;
        let token = checked_token(*token, self.net.d.vocab)?;
        Ok(Qwen4DeviceStep {
            argmax: vec![token],
            path: Vec::new(),
            logits: full.unwrap_or(p(&self.net.io.committed)),
            logit_rows: if full.is_some() { n } else { 1 },
            accepted: None,
            qsa_max_attended: attended,
        })
    }
}

/// Whether every expert's gate input scale is one value and every up input scale is
/// one value, bit for bit (`[experts][gate, up]` f32 on the device).
fn shared_input_scale(scales: &DeviceBuffer, experts: usize) -> Result<bool, String> {
    let mut bytes = vec![0u8; experts * 2 * 4];
    if scales.len_bytes() < bytes.len() {
        return Ok(false);
    }
    bare_cuda::copy_from_device_sync(&mut bytes, scales.as_device_ptr()).map_err(e)?;
    let bits: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    Ok(bits.as_chunks::<2>().0.iter().all(|gu| gu[0] == bits[0] && gu[1] == bits[1]))
}

fn check_config(c: &Qwen4Config, dir: &Path) -> Result<(), String> {
    let rot = (c.head_dim as f32 * c.partial_rotary_factor) as usize;
    let ok = c.hidden_size == HIDDEN
        && c.hc_count == HC
        && c.hc_lowrank == HC_LOWRANK
        && c.linear_num_key_heads == DN_QK_HEADS
        && c.linear_num_value_heads == DN_V_HEADS
        && c.linear_key_head_dim == DN_HEAD_DIM
        && c.linear_value_head_dim == DN_HEAD_DIM
        && c.linear_conv_kernel_dim == 4
        && c.num_attention_heads == QSA_HEADS
        && c.num_key_value_heads == QSA_KV_HEADS
        && c.head_dim == QSA_HEAD_DIM
        && rot == QSA_ROT_DIM
        && c.indexer_n_heads == IDX_HEADS
        && c.indexer_head_dim == IDX_HEAD_DIM
        && c.indexer_compress_ratio == IDX_RATIO
        && c.indexer_budget.is_multiple_of(IDX_RATIO)
        && c.ple_embed_dim == HIDDEN
        && c.ngram_size == 3
        && c.ple_conv_kernel_size == 4
        && (1..=8).contains(&c.num_experts_per_tok)
        && c.num_experts <= 512
        && c.shared_expert_intermediate_size.is_multiple_of(8);
    if !ok {
        return Err("Qwen4 config does not match the sm_121a kernel geometry".into());
    }
    let text = std::fs::read(dir.join("config.json")).map_err(|err| err.to_string())?;
    let json: serde_json::Value = serde_json::from_slice(&text).map_err(|err| err.to_string())?;
    if !json["text_config"]["norm_topk_prob"]
        .as_bool()
        .unwrap_or(true)
    {
        return Err("Qwen4 CUDA router requires norm_topk_prob = true".into());
    }
    Ok(())
}

fn dense_target(m: &DenseMatrix) -> Option<LoraMergeTarget> {
    Some(LoraMergeTarget {
        weight: m.weight_ptr(),
        fp8_scale: m.scale_ptr().unwrap_or(0),
        rows_total: m.shape().0,
        row_offset: 0,
    })
}

fn bf16_target(b: &DeviceBuffer, rows: usize) -> Option<LoraMergeTarget> {
    Some(LoraMergeTarget {
        weight: p(b),
        fp8_scale: 0,
        rows_total: rows,
        row_offset: 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn hook(
    key: String,
    k: usize,
    out: usize,
    off: usize,
    ld: usize,
    dynamic: bool,
    merge: Option<LoraMergeTarget>,
) -> LoraHookDesc {
    LoraHookDesc {
        key,
        in_features: k,
        out_rows: out,
        row_offset: off,
        ld_out: ld,
        dynamic,
        merge,
    }
}

impl Qwen4Weights {
    fn lora_bytes(
        &self,
        specs: &[LoraAdapterSpec],
        merge: bool,
        mode: ExpertMode,
    ) -> Result<LoraBankBytes, String> {
        if specs.is_empty() {
            return Ok(LoraBankBytes::default());
        }
        let (reg, _, _) = self.lora_registry();
        let mut bank = reg.bank_bytes(specs, merge)?;
        if bank.linear {
            let delta = cmul(MAX_VERIFY_B * 4, self.config.shared_expert_intermediate_size)?;
            bank.fixed = cadd(bank.fixed, delta)?;
        }
        if bank.moe {
            // BF16 gate/up deltas, plus the W4A4 down-projection input.
            let bytes = if matches!(mode, ExpertMode::W4A4) { 6 } else { 4 };
            let elems = cmul(self.config.num_experts_per_tok, self.config.moe_intermediate_size)?;
            bank.per_row = cadd(bank.per_row, cmul(elems, bytes)?)?;
        }
        Ok(bank)
    }

    /// Every adaptable linear of the checkpoint (canonical PEFT keys) and its hook ids.
    #[allow(clippy::type_complexity)]
    fn lora_registry(
        &self,
    ) -> (
        LoraHookRegistry,
        Vec<HashMap<&'static str, usize>>,
        Vec<[usize; 3]>,
    ) {
        let mut reg = LoraHookRegistry::new();
        let mut ids = Vec::with_capacity(self.layers.len() + 1);
        let mut moe_ids = Vec::with_capacity(self.layers.len());
        let hc = |reg: &mut LoraHookRegistry, pre: &str, w: &Qwen4HcWeights| {
            let low = w.mix_down_bf16.len_bytes() / 2 / RESID;
            reg.add(hook(
                format!("{pre}.input_mix_weight_down"),
                RESID,
                low,
                0,
                low,
                false,
                bf16_target(&w.mix_down_bf16, low),
            ));
            reg.add(hook(
                format!("{pre}.input_mix_weight_up"),
                low,
                RESID,
                0,
                RESID,
                false,
                bf16_target(&w.mix_up_bf16, RESID),
            ));
        };
        let (e_n, si) = (self.config.num_experts, self.config.shared_expert_intermediate_size);
        for (l, lw) in self.layers.iter().enumerate() {
            let mut m: HashMap<&'static str, usize> = HashMap::new();
            let pre = format!("layers.{l}");
            hc(
                &mut reg,
                &format!("{pre}.attn_hyper_connection"),
                &lw.attn_hc,
            );
            hc(&mut reg, &format!("{pre}.mlp_hyper_connection"), &lw.mlp_hc);
            match &lw.stage {
                Qwen4StageWeights::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    out_proj,
                    ..
                } => {
                    let a = format!("{pre}.linear_attn");
                    let qk = DN_QK_HEADS * DN_HEAD_DIM;
                    let t = dense_target(in_proj_qkv);
                    for (name, key, off, out) in [
                        ("qkv", "in_proj_qkv", 0, DN_CONV_DIM),
                        ("q", "q_proj", 0, qk),
                        ("k", "k_proj", qk, qk),
                        ("v", "v_proj", 2 * qk, DN_O),
                    ] {
                        let t = t.map(|t| LoraMergeTarget {
                            row_offset: off,
                            ..t
                        });
                        let id = reg.add(hook(
                            format!("{a}.{key}"),
                            HIDDEN,
                            out,
                            off,
                            DN_CONV_DIM,
                            true,
                            t,
                        ));
                        m.insert(name, id);
                    }
                    let z = reg.add(hook(
                        format!("{a}.in_proj_z"),
                        HIDDEN,
                        DN_O,
                        0,
                        DN_O,
                        true,
                        dense_target(in_proj_z),
                    ));
                    m.insert("z", z);
                    for (name, key, buf) in [
                        ("a", "in_proj_a", in_proj_a),
                        ("b", "in_proj_b", in_proj_b),
                    ] {
                        let id = reg.add(hook(
                            format!("{a}.{key}"),
                            HIDDEN,
                            DN_V_HEADS,
                            0,
                            DN_V_HEADS,
                            true,
                            dense_target(buf),
                        ));
                        m.insert(name, id);
                    }
                    let o = reg.add(hook(
                        format!("{a}.out_proj"),
                        DN_O,
                        HIDDEN,
                        0,
                        HIDDEN,
                        true,
                        dense_target(out_proj),
                    ));
                    m.insert("dn_out", o);
                }
                Qwen4StageWeights::FullQsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    index_qk_proj,
                    ..
                } => {
                    let a = format!("{pre}.self_attn");
                    for (name, key, out, t) in [
                        ("qg", "q_proj", QG_W, dense_target(q_proj)),
                        ("kp", "k_proj", KV_W, dense_target(k_proj)),
                        ("vp", "v_proj", KV_W, dense_target(v_proj)),
                    ] {
                        let id = reg.add(hook(format!("{a}.{key}"), HIDDEN, out, 0, out, true, t));
                        m.insert(name, id);
                    }
                    let o = reg.add(hook(
                        format!("{a}.o_proj"),
                        ATTN_OUT,
                        HIDDEN,
                        0,
                        HIDDEN,
                        true,
                        dense_target(o_proj),
                    ));
                    m.insert("qsa_out", o);
                    let ix = reg.add(hook(
                        format!("{a}.indexer.index_qk_proj"),
                        HIDDEN,
                        IQK_W,
                        0,
                        IQK_W,
                        true,
                        dense_target(index_qk_proj),
                    ));
                    m.insert("iqk", ix);
                }
            }
            if let Some(pw) = &lw.ple {
                let kp = reg.add(hook(
                    format!("{pre}.ple.key_proj"),
                    HIDDEN,
                    RESID,
                    0,
                    RESID,
                    true,
                    dense_target(&pw.key_proj),
                ));
                m.insert("ple_k", kp);
                let vp = reg.add(hook(
                    format!("{pre}.ple.value_proj"),
                    HIDDEN,
                    HIDDEN,
                    0,
                    HIDDEN,
                    true,
                    dense_target(&pw.value_proj),
                ));
                m.insert("ple_v", vp);
            }
            let mw = &lw.moe;
            let mlp = format!("{pre}.mlp");
            let r = reg.add(hook(
                format!("{mlp}.gate"),
                HIDDEN,
                e_n,
                0,
                e_n,
                true,
                bf16_target(&mw.router_gate_bf16, e_n),
            ));
            m.insert("router", r);
            // gate / up: primary = decode delta scratch [8, 2 I]; twin = prefill [M, I] buffer
            for (name, pre_name, key, off, t) in [
                (
                    "sh_g",
                    "sh_g_pre",
                    "gate_proj",
                    0,
                    dense_target(&mw.shared_gate),
                ),
                (
                    "sh_u",
                    "sh_u_pre",
                    "up_proj",
                    si,
                    dense_target(&mw.shared_up),
                ),
            ] {
                let id = reg.add(hook(
                    format!("{mlp}.shared_expert.{key}"),
                    HIDDEN,
                    si,
                    off,
                    2 * si,
                    true,
                    t,
                ));
                let twin = reg.add_twin(
                    id,
                    hook(
                        format!("{mlp}.shared_expert.{key}#prefill"),
                        HIDDEN,
                        si,
                        0,
                        si,
                        true,
                        None,
                    ),
                );
                m.insert(name, id);
                m.insert(pre_name, twin);
            }
            let dn = reg.add(hook(
                format!("{mlp}.shared_expert.down_proj"),
                si,
                HIDDEN,
                0,
                HIDDEN,
                true,
                dense_target(&mw.shared_down),
            ));
            m.insert("sh_down", dn);
            let sg = reg.add(hook(
                format!("{mlp}.shared_expert_gate"),
                HIDDEN,
                1,
                0,
                1,
                true,
                bf16_target(&mw.shared_expert_gate_bf16, 1),
            ));
            m.insert("sh_sg", sg);
            // routed experts: gate | up into delta_gu [pairs, 2 I], down into y [pairs, H]
            let it = self.config.moe_intermediate_size;
            let mut ex = [0usize; 3];
            for (i, (key, kin, out, off, ld)) in [
                ("gate_proj", HIDDEN, it, 0, 2 * it),
                ("up_proj", HIDDEN, it, it, 2 * it),
                ("down_proj", it, HIDDEN, 0, HIDDEN),
            ]
            .into_iter()
            .enumerate()
            {
                ex[i] = reg.add_moe(LoraMoeHookDesc {
                    key: format!("{mlp}.experts.{key}"),
                    n_experts: e_n,
                    topk: self.config.num_experts_per_tok,
                    in_features: kin,
                    out_rows: out,
                    row_offset: off,
                    ld_out: ld,
                });
            }
            moe_ids.push(ex);
            ids.push(m);
        }
        let mut g: HashMap<&'static str, usize> = HashMap::new();
        hc(&mut reg, "hyper_connection_mixer", &self.final_hc);
        let v = self.config.vocab_size;
        let lm = reg.add(hook(
            "lm_head".into(),
            HIDDEN,
            v,
            0,
            v,
            true,
            dense_target(&self.lm_head),
        ));
        g.insert("lm_head", lm);
        ids.push(g);
        (reg, ids, moe_ids)
    }
}

impl Net {
    /// Arithmetic of the rowwise-FP8 prefill projections, with W8A8 activations staged in
    /// `scratch` (`[rows, RESID]` BF16 of dead scratch). The kernels keep `M <= 8`, BF16
    /// weights and `K % 64 != 0` on their EXACT path. `lm_head` always stays EXACT: serving
    /// projects a single prefill row, so full-logits scoring must match that.
    fn fp8_mode(&self, scratch: u64) -> Fp8GemmMode {
        fp8_gemm_mode(self.exec_mode, self.w.fp8_dense, scratch, self.s.rows)
    }

    /// No row of this pass's last-layer output is read: no logits, and no tap taken at
    /// or after the last layer's attention.
    fn tail_unused(&self, st: &Step) -> bool {
        let last = self.w.layers.len() - 1;
        let tapped = self.taps.ptr != 0
            && self.taps.mode != Qwen4TapMode::AttnHcMixInput
            && self.taps.layers.contains(&last);
        self.skip_unused_tail && st.logits == 0 && !tapped
    }

    /// Whether routed-expert hook `which` (0 gate, 1 up, 2 down) of layer `l` is adapted.
    fn moe_lora_hooked(&self, l: usize, which: usize) -> bool {
        match (&self.lora, self.moe_ids.get(l)) {
            (Some(bank), Some(ids)) => bank.moe_hooked(ids[which]),
            _ => false,
        }
    }

    /// LoRA side branch of hook `name` of layer `l` (`self.w.layers.len()` = global).
    #[allow(clippy::too_many_arguments)]
    fn lora(
        &self,
        l: usize,
        name: &str,
        x: u64,
        ldx: usize,
        y: u64,
        m: usize,
        out: LoraOut,
    ) -> Result<(), CudaError> {
        let Some(bank) = &self.lora else {
            return Ok(());
        };
        match self.hooks.get(l).and_then(|h| h.get(name)) {
            Some(&id) => bank.apply(&self.stream, id, x, ldx, y, m, out),
            None => Ok(()),
        }
    }

    fn mixed_lora(
        &self,
        l: usize,
        x: u64,
        m: usize,
        hooks: &[(&str, u64, LoraOut)],
    ) -> Result<(), CudaError> {
        let Some(bank) = &self.lora else {
            return Ok(());
        };
        bank.apply_grouped(
            &self.stream,
            x,
            HIDDEN,
            m,
            hooks
                .iter()
                .filter_map(|&(name, y, out)| self.hooks[l].get(name).map(|&id| (id, y, out))),
        )
    }

    fn lora_hooked(&self, l: usize, name: &str) -> bool {
        match (&self.lora, self.hooks.get(l).and_then(|h| h.get(name))) {
            (Some(bank), Some(&id)) => bank.is_hooked(id),
            _ => false,
        }
    }

    fn ntaps(&self) -> usize {
        self.taps.layers.len()
    }

    fn tap(
        &self,
        st: &Step,
        layer: usize,
        src: u64,
        lds: usize,
        mean4: bool,
    ) -> Result<(), CudaError> {
        if self.taps.ptr == 0 {
            return Ok(());
        }
        let ld = self.ntaps() * HIDDEN;
        for (slot, _) in self
            .taps
            .layers
            .iter()
            .enumerate()
            .filter(|&(_, &id)| id == layer)
        {
            let dst = self.taps.ptr + ((st.row0 * ld + slot * HIDDEN) * 2) as u64;
            self.k
                .tap_rows(&self.stream, src, lds, dst, ld, st.m, HIDDEN, mean4)?;
        }
        Ok(())
    }

    fn mix(&self, hc: &Qwen4HcWeights, st: &Step) -> Result<(), CudaError> {
        let m = st.m;
        let (k, s, sc) = (&self.k, &self.stream, &self.s);
        let wl = hc.hc_norm_bf16.len_bytes() / 2;
        k.rmsnorm_1pw_grouped(
            s,
            sc.x,
            RESID,
            p(&hc.hc_norm_bf16),
            wl,
            sc.normed,
            RESID,
            m,
            RESID,
            HIDDEN,
            self.d.eps,
        )?;
        self.mix_normed(hc, st)
    }

    fn mix_normed(&self, hc: &Qwen4HcWeights, st: &Step) -> Result<(), CudaError> {
        let sc = &self.s;
        let m = st.m;
        if self.exec_mode == crate::ExecMode::Fast && st.phase == Phase::Prefill && m >= 64 {
            // dn_pre is dead at each HC boundary and holds exactly M x RESID BF16.
            const _: () = assert!(DN_CONV_DIM == RESID);
            return self.k.hc_mix_fast(
                &self.stream, sc.normed, p(&hc.mix_down_bf16), p(&hc.mix_up_bf16),
                sc.hc_t, sc.dn_pre, sc.mixed, m,
            );
        }
        self.k.hc_mix(
            &self.stream,
            sc.normed,
            p(&hc.mix_down_bf16),
            p(&hc.mix_up_bf16),
            sc.hc_t,
            sc.mixed,
            m,
        )
    }

    fn combine(&self, hc: &Qwen4HcWeights, out: u64, m: usize) -> Result<(), CudaError> {
        let inject = hc.block_inject_bf16.as_ref().map_or(0, p);
        self.k
            .hc_combine(&self.stream, self.s.x, self.s.normed, out, inject, m)
    }

    fn combine_and_norm(
        &self,
        hc: &Qwen4HcWeights,
        out: u64,
        next_hc: &Qwen4HcWeights,
        m: usize,
    ) -> Result<(), CudaError> {
        let inject = hc.block_inject_bf16.as_ref().map_or(0, p);
        let wl = next_hc.hc_norm_bf16.len_bytes() / 2;
        self.k.hc_combine_rmsnorm(
            &self.stream,
            self.s.x,
            self.s.normed,
            out,
            inject,
            p(&next_hc.hc_norm_bf16),
            wl,
            self.s.normed,
            m,
            self.d.eps,
        )
    }

    /// One forward launch of `st.m` rows.
    fn forward(&self, st: &Step) -> Result<(), CudaError> {
        let (k, s, sc) = (&self.k, &self.stream, &self.s);
        let ids = p(&self.io.tokens) + (st.row0 * 4) as u64;
        k.embed_repeat4(s, ids, p(&self.w.embed_tokens_bf16), sc.x, st.m, HIDDEN)?;
        let n_layers = self.w.layers.len();
        let mut normed_ready = false;
        for l in 0..n_layers {
            let lw = &self.w.layers[l];
            let rt = &self.layers[l];
            if let (Some(pw), Some(pr)) = (&lw.ple, &rt.ple) {
                debug_assert!(!normed_ready);
                self.ple(l, pw, pr, st, ids)?;
                normed_ready = false;
            }
            if normed_ready {
                self.mix_normed(&lw.attn_hc, st)?;
            } else {
                self.mix(&lw.attn_hc, st)?;
            }
            match self.taps.mode {
                Qwen4TapMode::AttnHcMixInput => self.tap(st, l, sc.mixed, HIDDEN, false)?,
                Qwen4TapMode::AttnHcMixNext if l > 0 => {
                    self.tap(st, l - 1, sc.mixed, HIDDEN, false)?
                }
                _ => {}
            }
            match &lw.stage {
                Qwen4StageWeights::Linear { .. } => {
                    self.deltanet(l, &lw.stage, rt.dn.as_ref().expect("DeltaNet state"), st)?
                }
                Qwen4StageWeights::FullQsa { .. } => {
                    self.qsa(l, &lw.stage, rt.qsa.as_ref().expect("QSA state"), st)?
                }
            }
            if l + 1 == n_layers && self.tail_unused(st) {
                // The attention above committed this pass's KV / recurrent state; nothing
                // reads the MoE, combine, final norm or head output of a non-final chunk.
                return Ok(());
            }
            self.combine_and_norm(&lw.attn_hc, sc.block_out, &lw.mlp_hc, st.m)?;
            self.mix_normed(&lw.mlp_hc, st)?;
            self.moe(l, &lw.moe, st.m)?;
            let next_norm_hc = if l + 1 < n_layers {
                self.w.layers[l + 1]
                    .ple
                    .is_none()
                    .then_some(&self.w.layers[l + 1].attn_hc)
            } else {
                Some(&self.w.final_hc)
            };
            if let Some(nhc) = next_norm_hc {
                self.combine_and_norm(&lw.mlp_hc, sc.moe_out, nhc, st.m)?;
                normed_ready = true;
            } else {
                self.combine(&lw.mlp_hc, sc.moe_out, st.m)?;
                normed_ready = false;
            }
            match self.taps.mode {
                Qwen4TapMode::Stream0 => self.tap(st, l, sc.x, RESID, false)?,
                Qwen4TapMode::StreamMean => self.tap(st, l, sc.x, RESID, true)?,
                _ => {}
            }
        }
        if normed_ready {
            self.mix_normed(&self.w.final_hc, st)?;
        } else {
            self.mix(&self.w.final_hc, st)?;
        }
        if self.taps.mode == Qwen4TapMode::AttnHcMixNext {
            self.tap(st, n_layers - 1, sc.mixed, HIDDEN, false)?;
        }
        let rows = st.m - st.logit_from;
        if rows > 0 && st.logits != 0 {
            let v = self.d.vocab;
            let x = sc.mixed + (st.logit_from * HIDDEN * 2) as u64;
            k.dense_linear_grouped(
                s,
                x,
                HIDDEN,
                rows,
                HIDDEN,
                &[(dense(&self.w.lm_head), st.logits, v, v)],
                true,
            )?;
            self.lora(
                n_layers,
                "lm_head",
                x,
                HIDDEN,
                st.logits,
                rows,
                LoraOut::F32Add,
            )?;
            let out = p(&self.io.out);
            if st.argmax_all {
                k.argmax_rows(s, st.logits, v, v, rows, out)?;
            } else {
                k.argmax_rows(s, st.logits + ((rows - 1) * v * 4) as u64, v, v, 1, out)?;
            }
        }
        Ok(())
    }

    fn ple(
        &self,
        l: usize,
        pw: &Qwen4PleWeights,
        pr: &PleRt,
        st: &Step,
        ids: u64,
    ) -> Result<(), CudaError> {
        let (k, s, sc, m, eps) = (&self.k, &self.stream, &self.s, st.m, self.d.eps);
        let table = PleTable {
            shard_ptrs: p(&pw.d_shard_ptrs),
            shard_rows: pw.shard_rows as i64,
            weight_scale: pw.weight_scale,
            multipliers: p(&pw.layer_multipliers_i64),
            vocab_sizes: p(&pw.heads_vocab_sizes_i64),
            offsets: p(&pw.heads_offsets_i64),
            eos: self.d.ple_eos as i32,
        };
        let verify = matches!(st.phase, Phase::Verify | Phase::VerifyTree);
        if st.phase == Phase::VerifyTree {
            k.ple_hash_gather_tree(s, &table, p(&pr.hist), ids, self.d_tree_parents(), m, sc.ple_emb)?;
        } else {
            k.ple_hash_gather(s, &table, p(&pr.hist), ids, m, 0, sc.ple_emb, !verify)?;
        }
        k.dense_linear_grouped_mode(
            s,
            self.fp8_mode(sc.ple_qn),
            sc.ple_emb,
            HIDDEN,
            m,
            HIDDEN,
            &[(dense(&pw.key_proj), sc.ple_kp, RESID, RESID)],
            false,
        )?;
        self.lora(
            l,
            "ple_k",
            sc.ple_emb,
            HIDDEN,
            sc.ple_kp,
            m,
            LoraOut::Bf16Add,
        )?;
        let wl = |b: &DeviceBuffer| b.len_bytes() / 2;
        k.rmsnorm_1pw_grouped(
            s,
            sc.ple_kp,
            RESID,
            p(&pw.norm_key_bf16),
            wl(&pw.norm_key_bf16),
            sc.ple_kn,
            RESID,
            m,
            RESID,
            HIDDEN,
            eps,
        )?;
        k.dense_linear_grouped_mode(
            s,
            self.fp8_mode(sc.ple_qn),
            sc.ple_emb,
            HIDDEN,
            m,
            HIDDEN,
            &[(dense(&pw.value_proj), sc.ple_v, HIDDEN, HIDDEN)],
            false,
        )?;
        self.lora(
            l,
            "ple_v",
            sc.ple_emb,
            HIDDEN,
            sc.ple_v,
            m,
            LoraOut::Bf16Add,
        )?;
        k.rmsnorm_1pw_grouped(
            s,
            sc.x,
            RESID,
            p(&pw.norm_query_bf16),
            wl(&pw.norm_query_bf16),
            sc.ple_qn,
            RESID,
            m,
            RESID,
            HIDDEN,
            eps,
        )?;
        if st.phase == Phase::VerifyTree {
            return k.ple_gate_conv_add_tree(
                s,
                sc.ple_qn,
                sc.ple_kn,
                sc.ple_v,
                p(&pw.norm_conv_bf16),
                p(&pw.conv1d_bf16),
                p(&pr.conv),
                p(&pr.nrows),
                sc.ple_gate,
                sc.x,
                self.d_tree_parents(),
                m,
                eps,
            );
        }
        let (nrows, commit) = if verify {
            (p(&pr.nrows), None)
        } else {
            (sc.ple_nrows, Some(Rows::Host(m as i32)))
        };
        k.ple_gate_conv_add(
            s,
            sc.ple_qn,
            sc.ple_kn,
            sc.ple_v,
            p(&pw.norm_conv_bf16),
            p(&pw.conv1d_bf16),
            p(&pr.conv),
            nrows,
            sc.ple_gate,
            sc.x,
            0,
            m,
            eps,
            commit,
        )
    }

    fn dn_in(&self, stage: &Qwen4StageWeights, post: u64, a: u64, b: u64) -> DeltaNetIn {
        let Qwen4StageWeights::Linear {
            a_log_bf16,
            dt_bias_bf16,
            ..
        } = stage
        else {
            unreachable!("DeltaNet stage")
        };
        DeltaNetIn {
            qkv: post,
            ld_qkv: DN_CONV_DIM as i32,
            a,
            b,
            ld_ab: DN_V_HEADS as i32,
            a_log: p(a_log_bf16),
            dt_bias: p(dt_bias_bf16),
        }
    }

    fn deltanet(
        &self,
        l: usize,
        stage: &Qwen4StageWeights,
        dn: &DnRt,
        st: &Step,
    ) -> Result<(), CudaError> {
        let Qwen4StageWeights::Linear {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            conv1d_bf16,
            norm_bf16,
            out_proj,
            ..
        } = stage
        else {
            unreachable!("DeltaNet stage")
        };
        let (k, s, sc, m) = (&self.k, &self.stream, &self.s, st.m);
        let verify = matches!(st.phase, Phase::Verify | Phase::VerifyTree);
        let (pre, post, a, b) = if verify {
            (p(&dn.pre), p(&dn.post), p(&dn.a), p(&dn.b))
        } else {
            (sc.dn_pre, sc.dn_post, sc.dn_a, sc.dn_b)
        };
        k.dense_linear_grouped_mode(
            s,
            self.fp8_mode(sc.ple_qn),
            sc.mixed,
            HIDDEN,
            m,
            HIDDEN,
            &[
                (dense(in_proj_qkv), pre, DN_CONV_DIM, DN_CONV_DIM),
                (dense(in_proj_z), sc.dn_z, DN_O, DN_O),
                (dense(in_proj_a), a, DN_V_HEADS, DN_V_HEADS),
                (dense(in_proj_b), b, DN_V_HEADS, DN_V_HEADS),
            ],
            false,
        )?;
        self.mixed_lora(
            l,
            sc.mixed,
            m,
            &[
                ("qkv", pre, LoraOut::Bf16Add),
                ("q", pre, LoraOut::Bf16Add),
                ("k", pre, LoraOut::Bf16Add),
                ("v", pre, LoraOut::Bf16Add),
                ("z", sc.dn_z, LoraOut::Bf16Add),
                ("a", a, LoraOut::Bf16Add),
                ("b", b, LoraOut::Bf16Add),
            ],
        )?;
        if st.phase == Phase::VerifyTree {
            k.deltanet_conv_silu_tree(s, pre, post, p(&dn.conv), p(conv1d_bf16), self.d_tree_parents(), m)?;
        } else {
            let commit = (!verify).then_some(Rows::Host(m as i32));
            k.deltanet_conv_silu(s, pre, post, p(&dn.conv), p(conv1d_bf16), m, commit)?;
        }
        let inp = self.dn_in(stage, post, a, b);
        match st.phase {
            Phase::Prefill if self.exec_mode == crate::ExecMode::Fast && m >= 64 => {
                k.deltanet_prefill_chunk64_fast(s, &inp, p(&dn.ssm), sc.dn_o, m)?
            }
            Phase::Prefill => k.deltanet_prefill_chunk64(s, &inp, p(&dn.ssm), sc.dn_o, m)?,
            Phase::Decode => k.deltanet_step_in_place(s, &inp, p(&dn.ssm), sc.dn_o)?,
            Phase::Verify => k.deltanet_verify_m8(s, &inp, p(&dn.ssm), sc.dn_o, m)?,
            Phase::VerifyTree => k.deltanet_verify_tree_m8(
                s,
                &inp,
                p(&dn.ssm),
                sc.dn_pre,
                sc.dn_post,
                sc.dn_o,
                self.d_tree_parents(),
                m,
            )?,
        }
        k.rmsnorm_gated_sigmoid(s, sc.dn_o, sc.dn_z, p(norm_bf16), sc.dn_y, m, self.d.eps)?;
        k.dense_linear_grouped_mode(
            s,
            self.fp8_mode(sc.ple_qn),
            sc.dn_y,
            DN_O,
            m,
            DN_O,
            &[(dense(out_proj), sc.block_out, HIDDEN, HIDDEN)],
            false,
        )?;
        self.lora(
            l,
            "dn_out",
            sc.dn_y,
            DN_O,
            sc.block_out,
            m,
            LoraOut::Bf16Add,
        )
    }

    fn qsa(
        &self,
        l: usize,
        stage: &Qwen4StageWeights,
        q: &QsaRt,
        st: &Step,
    ) -> Result<(), CudaError> {
        let Qwen4StageWeights::FullQsa {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm_bf16,
            k_norm_bf16,
            index_qk_proj,
            index_q_norm_bf16,
            index_k_norm_bf16,
        } = stage
        else {
            unreachable!("QSA stage")
        };
        let (k, s, sc, m, d) = (&self.k, &self.stream, &self.s, st.m, &self.d);
        k.dense_linear_grouped_mode(
            s,
            self.fp8_mode(sc.ple_qn),
            sc.mixed,
            HIDDEN,
            m,
            HIDDEN,
            &[
                (dense(q_proj), sc.qg, QG_W, QG_W),
                (dense(k_proj), sc.kp, KV_W, KV_W),
                (dense(v_proj), sc.vp, KV_W, KV_W),
                (dense(index_qk_proj), sc.iqk, IQK_W, IQK_W),
            ],
            false,
        )?;
        self.mixed_lora(
            l,
            sc.mixed,
            m,
            &[
                ("qg", sc.qg, LoraOut::Bf16Add),
                ("kp", sc.kp, LoraOut::Bf16Add),
                ("vp", sc.vp, LoraOut::Bf16Add),
                ("iqk", sc.iqk, LoraOut::Bf16Add),
            ],
        )?;
        let cache = QsaCache {
            k: p(&q.k),
            v: p(&q.v),
            block_table: q.block_table,
            page_size: q.page_size,
        };
        let sel = QsaSelection {
            idx: sc.sel_idx,
            count: sc.sel_cnt,
            max_sel: d.max_sel as i32,
        };
        if matches!(st.pos, Pos::Device(_)) && m > QSA_ROWS {
            return Err(CudaError {
                code: -1,
                name: String::from("InvalidArgument"),
                message: format!("QSA Pos::Device requires m ({m}) <= QSA_ROWS ({QSA_ROWS})"),
                op: "qsa_layer",
            });
        }
        let off = |ptr: u64, r: usize, width: usize| ptr + (r * width * 2) as u64;
        if st.phase == Phase::VerifyTree {
            k.qsa_qkv_prep_tree(
                s,
                sc.qg,
                sc.kp,
                sc.vp,
                p(q_norm_bf16),
                p(k_norm_bf16),
                sc.q_out,
                &cache,
                self.d_tree_parents(),
                m,
                st.pos,
                d.theta,
                d.eps,
            )?;
            let idx = QsaIndexer {
                q_ln: p(index_q_norm_bf16),
                k_ln: p(index_k_norm_bf16),
                block_keys: p(&q.block_keys),
                raw_tail: p(&q.tail),
                scores: sc.scores,
                max_blocks: d.max_blocks as i32,
                budget_blocks: d.budget_blocks as i32,
            };
            k.qsa_indexer_and_select_tree(
                s,
                sc.iqk,
                sc.iq,
                &idx,
                &sel,
                self.d_tree_parents(),
                m,
                st.pos,
                d.theta,
                d.eps,
            )?;
            k.qsa_sparse_attn_gated_at(
                s,
                sc.q_out,
                sc.qg,
                &cache,
                &sel,
                sc.o_part,
                sc.ml,
                sc.attn,
                m,
                Some(st.pos),
            )?;
        } else {
            for q0 in (0..m).step_by(QSA_ROWS) {
                let mm = (m - q0).min(QSA_ROWS);
                let pos = match st.pos {
                    Pos::Host(base) => Pos::Host(base + q0 as i32),
                    device => device,
                };
                k.qsa_qkv_prep(
                    s,
                    off(sc.qg, q0, QG_W),
                    off(sc.kp, q0, KV_W),
                    off(sc.vp, q0, KV_W),
                    p(q_norm_bf16),
                    p(k_norm_bf16),
                    sc.q_out,
                    &cache,
                    mm,
                    pos,
                    d.theta,
                    d.eps,
                )?;
                let raw_tail = if st.phase == Phase::Prefill {
                    k.qsa_tail_commit(s, p(&q.tail), sc.tail_s, pos, Rows::Host(0))?;
                    sc.tail_s
                } else {
                    p(&q.tail)
                };
                let idx = QsaIndexer {
                    q_ln: p(index_q_norm_bf16),
                    k_ln: p(index_k_norm_bf16),
                    block_keys: p(&q.block_keys),
                    raw_tail,
                    scores: sc.scores,
                    max_blocks: d.max_blocks as i32,
                    budget_blocks: d.budget_blocks as i32,
                };
                k.qsa_indexer_and_select(
                    s,
                    off(sc.iqk, q0, IQK_W),
                    sc.iq,
                    &idx,
                    &sel,
                    mm,
                    pos,
                    d.theta,
                    d.eps,
                )?;
                k.qsa_sparse_attn_gated_at(
                    s,
                    sc.q_out,
                    off(sc.qg, q0, QG_W),
                    &cache,
                    &sel,
                    sc.o_part,
                    sc.ml,
                    off(sc.attn, q0, ATTN_OUT),
                    mm,
                    Some(pos),
                )?;
                match st.phase {
                    Phase::Prefill => {
                        k.qsa_tail_commit(s, sc.tail_s, p(&q.tail), pos, Rows::Host(mm as i32))?
                    }
                    Phase::Decode => {
                        k.qsa_tail_commit(s, p(&q.tail), p(&q.tail), pos, Rows::Host(mm as i32))?
                    }
                    Phase::Verify | Phase::VerifyTree => {}
                }
            }
        }
        k.dense_linear_grouped_mode(
            s,
            self.fp8_mode(sc.ple_qn),
            sc.attn,
            ATTN_OUT,
            m,
            ATTN_OUT,
            &[(dense(o_proj), sc.block_out, HIDDEN, HIDDEN)],
            false,
        )?;
        self.lora(
            l,
            "qsa_out",
            sc.attn,
            ATTN_OUT,
            sc.block_out,
            m,
            LoraOut::Bf16Add,
        )
    }

    fn moe(&self, l: usize, mw: &Qwen4MoeWeights, m: usize) -> Result<(), CudaError> {
        let d = &self.d;
        let experts = NvFp4Experts {
            w13_packed: p(&mw.w13_packed),
            w13_scale: p(&mw.w13_scale),
            w13_scale2: p(&mw.w13_scale2),
            w13_input_scale: p(&mw.w13_input_scale),
            w2_packed: p(&mw.w2_packed),
            w2_scale: p(&mw.w2_scale),
            w2_scale2: p(&mw.w2_scale2),
            w2_input_scale: p(&mw.w2_input_scale),
            n_experts: d.experts as i32,
            hidden: HIDDEN as i32,
            inter: d.inter as i32,
            w13_shared_input_scale: self.moe_shared_input_scale[l],
        };
        let shared = SharedExpert {
            gate: mw.shared_gate.weight_ptr(),
            up: mw.shared_up.weight_ptr(),
            down: mw.shared_down.weight_ptr(),
            gate_logit: p(&mw.shared_expert_gate_bf16),
            inter: d.sh_inter as i32,
            gate_scale: mw.shared_gate.scale_ptr().unwrap_or(0),
            up_scale: mw.shared_up.scale_ptr().unwrap_or(0),
            down_scale: mw.shared_down.scale_ptr().unwrap_or(0),
        };
        let sc = &self.s;
        if !self
            .lora
            .as_ref()
            .is_some_and(|b| b.any_hooked() || b.any_moe_hooked())
        {
            if m <= MAX_VERIFY_B {
                // Decode / verify are captured into CUDA graphs: keep the fused single-stream
                // path so no cross-stream event node enters the graph.
                return self.k.moe_forward(
                    &self.stream,
                    d.mode,
                    sc.mixed,
                    p(&mw.router_gate_bf16),
                    &experts,
                    &shared,
                    &sc.routing,
                    &sc.moe,
                    sc.moe_out,
                    m,
                    d.topk,
                );
            }
            // Prefill: routed experts stay on the main stream while the shared expert runs on
            // a dedicated stream. Fork / join with device-side events (no host sync), so the
            // arithmetic and every buffer's value are unchanged. `sc.moe.h` belongs to the
            // routed experts, so the shared gate / up projection uses its own scratch.
            let (k, s, s2) = (&self.k, &self.stream, &self.shared_stream);
            let (fork, join) = (&self.shared_input_ready, &self.shared_done);
            k.moe_router(
                s,
                sc.mixed,
                p(&mw.router_gate_bf16),
                m,
                d.experts,
                d.topk,
                &sc.routing,
                0,
            )?;
            // Fork: the second stream may start once the shared-expert input is ready.
            fork.record(s)?;
            fork.wait_on_stream(s2)?;
            // Main-stream routed experts overlap with the shared expert on `s2`.
            k.moe_align(s, &sc.routing, m, d.topk, d.experts)?;
            k.moe_experts(s, d.mode, sc.mixed, &experts, &sc.routing, &sc.moe, m, d.topk)?;
            let shared_scratch = MoeScratch {
                h: sc.moe_shared_h,
                y: sc.moe.y,
                sh_h: sc.moe.sh_h,
                sh_y: sc.moe.sh_y,
                sh_gate: sc.moe.sh_gate,
            };
            k.shared_expert_with(
                s2,
                self.fp8_mode(sc.ple_kn),
                sc.mixed,
                &shared,
                &shared_scratch,
                m,
                0,
                &|_, _| Ok(()),
            )?;
            // Join: the combine must see the finished shared-expert output.
            join.record(s2)?;
            join.wait_on_stream(s)?;
            return k.moe_combine(s, &sc.routing, &sc.moe, true, sc.moe_out, m, d.topk);
        }
        // moe_forward with the LoRA router / shared-expert side branches
        let (k, s) = (&self.k, &self.stream);
        let x = sc.mixed;
        let mut shared = shared;
        let gu = self.lora_hooked(l, "sh_g") || self.lora_hooked(l, "sh_u");
        let delta = match (&self.delta_gu, gu && m <= MAX_VERIFY_B) {
            (Some(buf), true) => p(buf),
            _ => 0,
        };
        // The fused decode kernel normally computes the gate logit last. When
        // adapted, run that same BF16 dot first and omit its CTA below.
        if m <= MAX_VERIFY_B && self.lora_hooked(l, "sh_sg") {
            k.dense_gemv(
                s,
                x,
                HIDDEN,
                Dense::bf16(shared.gate_logit),
                sc.moe.sh_gate,
                1,
                m,
                1,
                HIDDEN,
                false,
            )?;
            shared.gate_logit = 0;
        }
        k.moe_router_with(
            s,
            x,
            p(&mw.router_gate_bf16),
            m,
            d.experts,
            d.topk,
            &sc.routing,
            0,
            &|logits| {
                let hooks = [
                    ("router", logits, LoraOut::Bf16Add),
                    ("sh_sg", sc.moe.sh_gate, LoraOut::Bf16Add),
                    ("sh_g", delta, LoraOut::Bf16Write),
                    ("sh_u", delta, LoraOut::Bf16Write),
                ];
                let count = if delta != 0 {
                    4
                } else if m <= MAX_VERIFY_B {
                    2
                } else {
                    1
                };
                self.mixed_lora(l, x, m, &hooks[..count])
            },
        )?;
        k.moe_align(s, &sc.routing, m, d.topk, d.experts)?;
        // routed-expert LoRA: pre-SiLU gate | up deltas per (token, k) pair, and the down
        // delta added into y [pairs, H] before the combine
        let bank = self.lora.as_ref().expect("hooked");
        let ex = self.moe_ids.get(l).copied();
        let ex_gu = self.moe_lora_hooked(l, 0) || self.moe_lora_hooked(l, 1);
        let ex_dn = self.moe_lora_hooked(l, 2);
        let lerr = |m: String| CudaError {
            code: 1,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            message: m,
            op: "lora",
        };
        let dgu = match (&self.moe_delta_gu, ex, ex_gu) {
            (Some(buf), Some(ids), true) => {
                for h in [ids[0], ids[1]] {
                    bank.apply_moe(
                        s,
                        h,
                        0,
                        x,
                        HIDDEN,
                        false,
                        sc.routing.topk_ids,
                        m,
                        p(buf),
                        MoeOut::PairWrite,
                    )
                    .map_err(lerr)?;
                }
                p(buf)
            }
            _ => 0,
        };
        let w4a4 = matches!(d.mode, MoeMode::W4A4);
        let h_out = match (&self.moe_h_out, ex_dn && w4a4) {
            (Some(buf), true) => p(buf),
            _ => 0,
        };
        k.moe_stage_lora(
            s,
            d.mode,
            x,
            &experts,
            &sc.routing,
            &sc.moe,
            m,
            d.topk,
            1,
            dgu,
            h_out,
        )?;
        k.moe_stage(s, d.mode, x, &experts, &sc.routing, &sc.moe, m, d.topk, 2)?;
        if let (Some(ids), true) = (ex, ex_dn) {
            let h = if w4a4 { h_out } else { sc.moe.h };
            bank.apply_moe(
                s,
                ids[2],
                0,
                h,
                d.inter,
                true,
                sc.routing.topk_ids,
                m,
                sc.moe.y,
                MoeOut::PairAdd,
            )
            .map_err(lerr)?;
        }
        k.shared_expert_with(s, self.fp8_mode(sc.ple_kn), x, &shared, &sc.moe, m, delta, &|g, u| {
            self.mixed_lora(
                l,
                x,
                m,
                &[
                    ("sh_g_pre", g, LoraOut::Bf16Add),
                    ("sh_u_pre", u, LoraOut::Bf16Add),
                    ("sh_sg", sc.moe.sh_gate, LoraOut::Bf16Add),
                ],
            )
        })?;
        self.lora(
            l,
            "sh_down",
            sc.moe.sh_h,
            d.sh_inter,
            sc.moe.sh_y,
            m,
            LoraOut::Bf16Add,
        )?;

        k.moe_combine(s, &sc.routing, &sc.moe, true, sc.moe_out, m, d.topk)
    }

    /// Device sub-regions inside `io.tokens` (`QWEN4_MAX_PREFILL_B = 8192` i32 slots) used only
    /// during `m <= 8` tree verify / accept / commit:
    /// - `[0..8)`: `tokens`
    /// - `[8..16)`: `parents`
    /// - `[16..24)`: `d_path`
    /// - `[24..32)`: `d_emitted`
    /// - `[32]`: `d_tree_acc`
    fn d_tree_parents(&self) -> u64 {
        p(&self.io.tokens) + (MAX_VERIFY_B * 4) as u64
    }
    fn d_tree_path(&self) -> u64 {
        p(&self.io.tokens) + (MAX_VERIFY_B * 2 * 4) as u64
    }
    fn d_tree_emitted(&self) -> u64 {
        p(&self.io.tokens) + (MAX_VERIFY_B * 3 * 4) as u64
    }
    fn d_tree_acc(&self) -> u64 {
        p(&self.io.tokens) + (MAX_VERIFY_B * 4 * 4) as u64
    }

    /// Replays the stateful part of the last `m`-row verify for `acc` accepted rows, copies
    /// the committed logits row and advances the device position.
    fn commit(&self, m: usize, acc: Rows) -> Result<(), CudaError> {
        let (k, s) = (&self.k, &self.stream);
        let pos = Pos::Device(p(&self.io.pos));
        for (lw, rt) in self.w.layers.iter().zip(&self.layers) {
            if let Some(pr) = &rt.ple {
                k.ple_commit_state(
                    s,
                    p(&pr.hist),
                    p(&pr.conv),
                    p(&self.io.tokens),
                    p(&pr.nrows),
                    acc,
                )?;
            }
            if let Some(dn) = &rt.dn {
                k.deltanet_conv_commit(s, p(&dn.conv), p(&dn.pre), acc)?;
                let inp = self.dn_in(&lw.stage, p(&dn.post), p(&dn.a), p(&dn.b));
                k.deltanet_commit_m8(s, &inp, p(&dn.ssm), m, acc)?;
            }
            if let Some(q) = &rt.qsa {
                k.qsa_tail_commit(s, p(&q.tail), p(&q.tail), pos, acc)?;
            }
        }
        let v = self.d.vocab;
        k.commit_finalize(
            s,
            p(&self.io.work),
            v,
            p(&self.io.committed),
            v,
            acc,
            p(&self.io.pos),
        )
    }

    /// Commits the accepted node path `d_path[0..acc)` of the last `m`-node `VerifyTree`.
    fn commit_tree(&self, m: usize, d_path: u64, acc: Rows) -> Result<(), CudaError> {
        let (k, s) = (&self.k, &self.stream);
        let pos = Pos::Device(p(&self.io.pos));
        for (lw, rt) in self.w.layers.iter().zip(&self.layers) {
            if let Some(pr) = &rt.ple {
                k.ple_commit_tree_state(
                    s,
                    p(&pr.hist),
                    p(&pr.conv),
                    p(&self.io.tokens),
                    p(&pr.nrows),
                    d_path,
                    acc,
                )?;
            }
            if let Some(dn) = &rt.dn {
                k.deltanet_conv_commit_tree(s, p(&dn.conv), p(&dn.pre), d_path, acc)?;
                let inp = self.dn_in(&lw.stage, p(&dn.post), p(&dn.a), p(&dn.b));
                k.deltanet_commit_tree_m8(s, &inp, p(&dn.ssm), d_path, m, acc)?;
            }
            if let (Some(q), Qwen4StageWeights::FullQsa { index_k_norm_bf16, .. }) =
                (&rt.qsa, &lw.stage)
            {
                let cache = QsaCache {
                    k: p(&q.k),
                    v: p(&q.v),
                    block_table: q.block_table,
                    page_size: q.page_size,
                };
                k.qsa_commit_tree(
                    s,
                    &cache,
                    p(&q.tail),
                    p(index_k_norm_bf16),
                    p(&q.block_keys),
                    d_path,
                    pos,
                    acc,
                    self.d.theta,
                    self.d.eps,
                )?;
            }
        }
        let tap_row_elems = self.taps.layers.len() * HIDDEN;
        k.compact_tree_taps(s, self.taps.ptr, tap_row_elems, d_path, acc)?;
        let v = self.d.vocab;
        k.commit_tree_finalize(
            s,
            p(&self.io.work),
            v,
            p(&self.io.committed),
            v,
            d_path,
            acc,
            p(&self.io.pos),
        )
    }

    /// The launch sequence of one graph.
    fn seq(&self, seq: Seq, m: usize) -> Result<(), CudaError> {
        let pos = Pos::Device(p(&self.io.pos));
        let verify = Step {
            m,
            pos,
            phase: Phase::Verify,
            row0: 0,
            logits: p(&self.io.work),
            logit_from: 0,
            argmax_all: true,
        };
        let verify_tree = Step {
            phase: Phase::VerifyTree,
            ..verify
        };
        match seq {
            Seq::Decode => {
                let st = Step {
                    m: 1,
                    pos,
                    phase: Phase::Decode,
                    row0: 0,
                    logits: p(&self.io.committed),
                    logit_from: 0,
                    argmax_all: true,
                };
                self.forward(&st)?;
                self.k
                    .commit_finalize(&self.stream, 0, 0, 0, 0, Rows::Host(1), p(&self.io.pos))
            }
            Seq::Verify => self.forward(&verify),
            Seq::VerifyTree => self.forward(&verify_tree),
            Seq::Commit => self.commit(m, Rows::Device(p(&self.io.acc))),
            Seq::Accept => {
                self.forward(&verify)?;
                let acc = p(&self.io.out) + (MAX_VERIFY_B * 4) as u64;
                self.k.accept_greedy(
                    &self.stream,
                    p(&self.io.out),
                    p(&self.io.tokens),
                    m,
                    p(&self.io.eos),
                    self.d.n_eos,
                    p(&self.io.budget),
                    acc,
                )?;
                self.commit(m, Rows::Device(acc))
            }
            Seq::AcceptTree => {
                self.forward(&verify_tree)?;
                let d_path = self.d_tree_path();
                let d_emitted = self.d_tree_emitted();
                let d_acc = self.d_tree_acc();
                self.k.accept_tree_greedy(
                    &self.stream,
                    p(&self.io.out),
                    p(&self.io.tokens),
                    self.d_tree_parents(),
                    m,
                    p(&self.io.eos),
                    self.d.n_eos,
                    p(&self.io.budget),
                    d_emitted,
                    d_path,
                    d_acc,
                )?;
                self.commit_tree(m, d_path, Rows::Device(d_acc))
            }
        }
    }
}

impl Qwen4Backend for CudaQwen4Backend {
    fn ctx(&self) -> &CudaContext {
        &self.ctx
    }
    fn stream(&self) -> &CudaStream {
        &self.net.stream
    }
    fn common_kernels(&self) -> &InklingKernels {
        &self.ik
    }
    fn fp8_kernels(&self) -> Option<&Fp8DenseKernels> {
        self.fk.as_ref()
    }
    fn embed_ptr(&self) -> u64 {
        p(&self.net.w.embed_tokens_bf16)
    }
    /// BF16 `lm_head`; under `--fp8-dense` this is the E4M3 matrix and callers must use
    /// [`Self::fp8_unembed`] (the drafter does whenever FP8 kernels are present).
    fn unembed_ptr(&self) -> u64 {
        self.net.w.lm_head.weight_ptr()
    }
    fn fp8_unembed(&self) -> Option<(u64, u64)> {
        let head = &self.net.w.lm_head;
        head.scale_ptr().map(|s| (head.weight_ptr(), s))
    }

    fn reset(&mut self) -> Result<(), String> {
        let stream = &self.net.stream;
        let eos = self.net.d.ple_eos;
        for rt in &mut self.net.layers {
            if let Some(dn) = &mut rt.dn {
                dn.conv.memset_zero(stream).map_err(e)?;
                dn.ssm.memset_zero(stream).map_err(e)?;
            }
            if let Some(q) = &mut rt.qsa {
                q.tail.memset_zero(stream).map_err(e)?;
                q.block_keys.memset_zero(stream).map_err(e)?; // no-op for owned slabs
            }
            if let Some(pr) = &mut rt.ple {
                pr.hist
                    .copy_from_host(bytes_of(&[eos, eos]), stream)
                    .map_err(e)?;
                pr.conv.memset_zero(stream).map_err(e)?;
            }
        }
        if let Some(kv) = &self.kv {
            if vmm_shrink_enabled_by_env() {
                kv.borrow_mut().shrink_on_reset(stream)?;
            }
            // Skips released slabs, which have no memory to clear.
            kv.borrow().clear_block_keys(stream)?;
        }
        self.net.io.committed.memset_zero(stream).map_err(e)?;
        self.pos = 0;
        self.last_verify = 0;
        self.upload_i32(|io| &mut io.pos, 0)?;
        self.net.stream.synchronize().map_err(e)
    }

    fn configure_taps(&mut self, ptr: u64, layers: &[usize], mode: Qwen4TapMode) {
        self.set_taps(ptr, layers, mode);
    }

    fn prewarm_verify(&mut self, widths: &[usize]) -> Result<(), String> {
        if !self.graphs_on {
            return Ok(());
        }
        for &m in widths {
            if m == 1 && !self.graphs.contains_key(&(Seq::Decode, 1)) {
                let net = &self.net;
                let graph =
                    CudaGraphExec::capture(&net.stream, || net.seq(Seq::Decode, 1)).map_err(e)?;
                self.captures += 1;
                self.graphs.insert((Seq::Decode, 1), graph);
            }
            for seq in [Seq::Verify, Seq::Commit] {
                if !self.graphs.contains_key(&(seq, m)) {
                    let net = &self.net;
                    let graph =
                        CudaGraphExec::capture(&net.stream, || net.seq(seq, m)).map_err(e)?;
                    self.captures += 1;
                    self.graphs.insert((seq, m), graph);
                }
            }
        }
        Ok(())
    }

    fn prewarm_accept(&mut self, widths: &[(usize, bool)]) -> Result<(), String> {
        if !self.graphs_on {
            return Ok(());
        }
        for &(m, tree) in widths {
            let seq = if tree { Seq::AcceptTree } else { Seq::Accept };
            if !self.graphs.contains_key(&(seq, m)) {
                let net = &self.net;
                let graph =
                    CudaGraphExec::capture(&net.stream, || net.seq(seq, m)).map_err(e)?;
                self.captures += 1;
                self.graphs.insert((seq, m), graph);
            }
        }
        Ok(())
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        tap_layers: &[usize],
        tap_mode: Qwen4TapMode,
        verify: bool,
    ) -> Result<Qwen4Batch, String> {
        let row = tap_layers.len() * HIDDEN * 2;
        if self
            .host_taps
            .as_ref()
            .is_none_or(|b| b.len_bytes() < tokens.len() * row)
        {
            self.host_taps = Some(DeviceBuffer::alloc((tokens.len() * row).max(16)).map_err(e)?);
        }
        let taps = self.host_taps.as_ref().map_or(0, p);
        let kind = if verify {
            Qwen4StepKind::Verify
        } else {
            Qwen4StepKind::Prefill { full_logits: true }
        };
        let step = self.forward_device(tokens, tap_layers, tap_mode, kind, taps)?;
        let mut logits = vec![0u8; step.logit_rows * self.net.d.vocab * 4];
        bare_cuda::copy_from_device_sync(&mut logits, step.logits).map_err(e)?;
        let mut tap_bytes = vec![0u8; tokens.len() * row];
        bare_cuda::copy_from_device_sync(&mut tap_bytes, taps).map_err(e)?;
        Ok(Qwen4Batch {
            logits: logits
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            taps: tap_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect(),
            qsa_max_attended: step.qsa_max_attended,
        })
    }

    fn commit(&mut self, count: usize) -> Result<(), String> {
        if count > self.last_verify {
            return Err("Qwen4 commit exceeds the verified block".into());
        }
        if count > 0 {
            self.upload_i32(|io| &mut io.acc, count as i32)?;
            self.launch(Seq::Commit, self.last_verify)?;
            self.pos += count;
        }
        self.last_verify = 0;
        Ok(())
    }

    fn verify_survivors(&mut self, cut: SurvivorCut) -> Result<Option<SurvivorRows>, String> {
        let m = self.last_verify;
        if m == 0 {
            return Err("Qwen4 survivors need a verified block".into());
        }
        self.ctx.set_current().map_err(e)?;
        let (net, v, out) = (&self.net, self.net.d.vocab, self.net.s.ple_kp);
        net.k
            .verify_survivors(&net.stream, p(&net.io.work), v, v, m, cut, out)
            .map_err(e)?;
        let mut raw = vec![0u8; verify_survivor_bytes(m)];
        bare_cuda::copy_from_device_on_stream(&mut raw, out, &net.stream).map_err(e)?;
        parse_survivors(&raw, m).map(Some)
    }

    fn device_resident(&self) -> bool {
        true
    }

    fn forward_device(
        &mut self,
        tokens: &[u32],
        tap_layers: &[usize],
        tap_mode: Qwen4TapMode,
        kind: Qwen4StepKind,
        taps: u64,
    ) -> Result<Qwen4DeviceStep, String> {
        let m = tokens.len();
        if m == 0 || m > QWEN4_MAX_PREFILL_B || self.pos + m > self.max_seq_len {
            return Err("empty or over-capacity Qwen4 CUDA forward".into());
        }
        self.ctx.set_current().map_err(e)?;
        // Every step kind writes all `m` rows, tentative or not, straight into the KV.
        self.ensure_kv_committed(self.pos + m)?;
        self.set_taps(taps, tap_layers, tap_mode);
        self.last_verify = 0;
        let committed = p(&self.net.io.committed);
        match kind {
            Qwen4StepKind::Prefill { full_logits } => self.prefill(tokens, full_logits),
            Qwen4StepKind::Decode => {
                if m != 1 {
                    return Err("Qwen4 decode takes one token".into());
                }
                self.upload_tokens(tokens)?;
                self.launch(Seq::Decode, 1)?;
                let attended = self.attended(self.pos, 1);
                self.pos += 1;
                let out = self.download_out(1)?;
                let token = out
                    .first()
                    .ok_or_else(|| "Qwen4 device returned no argmax token".to_string())?;
                let token = checked_token(*token, self.net.d.vocab)?;
                Ok(Qwen4DeviceStep {
                    argmax: vec![token],
                    path: Vec::new(),
                    logits: committed,
                    logit_rows: 1,
                    accepted: None,
                    qsa_max_attended: attended,
                })
            }
            Qwen4StepKind::Verify => {
                if m > MAX_VERIFY_B {
                    return Err("Qwen4 verify batch must be in 1..=8".into());
                }
                self.upload_tokens(tokens)?;
                self.launch(Seq::Verify, m)?;
                self.last_verify = m;
                let vocab = self.net.d.vocab;
                let out = self.download_out(m)?;
                Ok(Qwen4DeviceStep {
                    argmax: out
                        .iter()
                        .map(|&t| checked_token(t, vocab))
                        .collect::<Result<Vec<_>, _>>()?,
                    path: Vec::new(),
                    logits: p(&self.net.io.work),
                    logit_rows: m,
                    accepted: None,
                    qsa_max_attended: self.attended(self.pos, m),
                })
            }
            Qwen4StepKind::VerifyTree { parents } => {
                if m > MAX_VERIFY_B {
                    return Err("Qwen4 verify batch must be in 1..=8".into());
                }
                let span = tree_depth_span(&parents[..m]);
                self.upload_tree(tokens, &parents)?;
                self.launch(Seq::VerifyTree, m)?;
                self.last_verify = m;
                let vocab = self.net.d.vocab;
                let out = self.download_out(m)?;
                Ok(Qwen4DeviceStep {
                    argmax: out
                        .iter()
                        .map(|&t| checked_token(t, vocab))
                        .collect::<Result<Vec<_>, _>>()?,
                    path: Vec::new(),
                    logits: p(&self.net.io.work),
                    logit_rows: m,
                    accepted: None,
                    qsa_max_attended: self.attended(self.pos, span),
                })
            }
            Qwen4StepKind::VerifyAccept { budget } => {
                if m > MAX_VERIFY_B || budget == 0 {
                    return Err("Qwen4 verify batch must be in 1..=8 with a budget".into());
                }
                self.upload_tokens(tokens)?;
                self.upload_i32(|io| &mut io.budget, budget.min(i32::MAX as usize) as i32)?;
                self.launch(Seq::Accept, m)?;
                let (argmax, acc) = {
                    let vocab = self.net.d.vocab;
                    let out = self.download_out(MAX_VERIFY_B + 1)?;
                    let acc = out
                        .get(MAX_VERIFY_B)
                        .ok_or_else(|| "Qwen4 device returned no acceptance count".to_string())
                        .and_then(|&acc| {
                            usize::try_from(acc)
                                .map_err(|_| format!("Qwen4 device returned negative acceptance count {acc}"))
                        })?;
                    if !(1..=m).contains(&acc) {
                        return Err(format!("Qwen4 device acceptance returned {acc} of {m}"));
                    }
                    let argmax = out[..acc]
                        .iter()
                        .map(|&t| checked_token(t, vocab))
                        .collect::<Result<Vec<_>, _>>()?;
                    (argmax, acc)
                };
                let attended = self.attended(self.pos, m);
                self.pos += acc;
                Ok(Qwen4DeviceStep {
                    argmax,
                    path: Vec::new(),
                    logits: committed,
                    logit_rows: 1,
                    accepted: Some(acc),
                    qsa_max_attended: attended,
                })
            }
            Qwen4StepKind::VerifyAcceptTree { parents, budget } => {
                if m > MAX_VERIFY_B || budget == 0 {
                    return Err("Qwen4 verify batch must be in 1..=8 with a budget".into());
                }
                let span = tree_depth_span(&parents[..m]);
                self.upload_tree(tokens, &parents)?;
                self.upload_i32(|io| &mut io.budget, budget.min(i32::MAX as usize) as i32)?;
                self.launch(Seq::AcceptTree, m)?;
                let vocab = self.net.d.vocab;
                let (path, emitted, acc) = self.download_tree_accept()?;
                if !(1..=m).contains(&acc) {
                    return Err(format!("Qwen4 device tree acceptance returned {acc} of {m}"));
                }
                let attended = self.attended(self.pos, span);
                self.pos += acc;
                Ok(Qwen4DeviceStep {
                    argmax: emitted[..acc]
                        .iter()
                        .map(|&t| checked_token(t, vocab))
                        .collect::<Result<Vec<_>, _>>()?,
                    path: path[..acc].iter().map(|&i| i as usize).collect(),
                    logits: committed,
                    logit_rows: 1,
                    accepted: Some(acc),
                    qsa_max_attended: attended,
                })
            }
        }
    }

    fn committed_logits(&self) -> Option<u64> {
        Some(p(&self.net.io.committed))
    }

    fn state_view(&self) -> Option<Qwen4DeviceStateView> {
        let n = &self.net;
        // paged / lane-bound state is snapshotted by its serving lane
        if n.layers
            .iter()
            .any(|rt| rt.qsa.as_ref().is_some_and(|q| q.page_size > 0))
            || p(&n.io.committed) == 0
        {
            return None;
        }
        let mut v = Qwen4DeviceStateView {
            pos: self.pos,
            vocab_size: n.d.vocab,
            kv_heads: QSA_KV_HEADS,
            head_dim: QSA_HEAD_DIM,
            indexer_head_dim: IDX_HEAD_DIM,
            indexer_compress_ratio: IDX_RATIO,
            conv_dim: DN_CONV_DIM,
            ssm_heads: DN_V_HEADS,
            ssm_dim: DN_HEAD_DIM,
            logits_ptr: p(&n.io.committed),
            ..Default::default()
        };
        for rt in &n.layers {
            if let Some(dn) = &rt.dn {
                v.linear_conv_bf16.push(p(&dn.conv));
                v.linear_ssm_f32.push(p(&dn.ssm));
            }
            if let Some(q) = &rt.qsa {
                v.qsa_k_bf16.push(p(&q.k));
                v.qsa_v_bf16.push(p(&q.v));
                v.qsa_indexer_block_keys_bf16.push(p(&q.block_keys));
                v.qsa_indexer_raw_tail_bf16.push(p(&q.tail));
            }
            if let Some(pr) = &rt.ple {
                v.ple_token_hist_u32.push(p(&pr.hist));
                v.ple_conv_hist_bf16.push(p(&pr.conv));
            }
        }
        v.num_linear = v.linear_conv_bf16.len();
        v.num_qsa = v.qsa_k_bf16.len();
        v.num_ple = v.ple_token_hist_u32.len();
        Some(v)
    }

    fn prepare_restore(&self, tokens: usize) -> Result<(), String> {
        self.ctx.set_current().map_err(e)?;
        if self.ensure_kv_committed(tokens)? > 0 {
            // Restores may write from another stream; finish the zeroing first.
            self.net.stream.synchronize().map_err(e)?;
        }
        Ok(())
    }

    fn vmm_stats(&self) -> Option<VmmSlabStats> {
        self.kv.as_ref().map(|kv| kv.borrow().slabs.stats())
    }

    fn vmm_denied_total(&self) -> u64 {
        CudaQwen4Backend::vmm_denied_total(self)
    }

    fn restored(&mut self, pos: usize) -> Result<(), String> {
        if pos > self.max_seq_len {
            return Err("restored Qwen4 position exceeds max_seq_len".into());
        }
        self.ctx.set_current().map_err(e)?;
        if self.ensure_kv_committed(pos)? > 0 {
            // Rows that had no memory until now cannot hold the restored state.
            return Err("Qwen4 state was restored without prepare_restore".into());
        }
        self.pos = pos;
        self.last_verify = 0;
        self.upload_i32(|io| &mut io.pos, pos as i32)?;
        self.net.stream.synchronize().map_err(e)
    }

    fn set_exec_mode(&mut self, mode: crate::ExecMode) -> Result<(), String> {
        self.net.exec_mode = mode;
        Ok(())
    }

    fn set_cuda_graphs(&mut self, on: bool) {
        self.graphs_on = on;
        if !on {
            self.graphs.clear();
        }
    }

    fn set_skip_unused_tail(&mut self, on: bool) {
        self.net.skip_unused_tail = on;
    }

    fn bind_serving_state(
        &mut self,
        state: Qwen4DeviceStateView,
        qsa: Vec<QsaCache>,
    ) -> Result<(), String> {
        CudaQwen4Backend::bind_serving_state(self, state, qsa)
    }

    fn load_lora(
        &mut self,
        specs: &[LoraAdapterSpec],
        merge_static: bool,
    ) -> Result<Vec<LoraAdapterInfo>, String> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        if self.net.lora.is_some() {
            return Err("LoRA adapters are already loaded on this Qwen4 engine".into());
        }
        self.ctx.set_current().map_err(e)?;
        self.net.stream.synchronize().map_err(e)?;
        let (reg, hooks, moe_ids) = self.net.w.lora_registry();
        let bank = LoraBank::load(&reg, specs, merge_static, &self.net.stream, self.prefill_rows)?;
        if bank.any_moe_hooked() {
            let pairs = self
                .prefill_rows
                .checked_mul(self.net.d.topk)
                .ok_or("Qwen4 LoRA MoE pair count overflow")?;
            let it = self.net.d.inter;
            let dgu_bytes = pairs
                .checked_mul(2)
                .and_then(|v| v.checked_mul(it))
                .and_then(|v| v.checked_mul(2))
                .ok_or("Qwen4 LoRA MoE delta_gu byte size overflow")?;
            let mut dgu = DeviceBuffer::alloc(dgu_bytes).map_err(e)?;
            dgu.memset_zero(&self.net.stream).map_err(e)?;
            self.net.moe_delta_gu = Some(dgu);
            if matches!(self.net.d.mode, MoeMode::W4A4) {
                let h_bytes = pairs
                    .checked_mul(it)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or("Qwen4 LoRA MoE h_out byte size overflow")?;
                let mut h = DeviceBuffer::alloc(h_bytes).map_err(e)?;
                h.memset_zero(&self.net.stream).map_err(e)?;
                self.net.moe_h_out = Some(h);
            }
        }
        self.net.moe_ids = moe_ids;
        if bank.any_hooked() {
            let mut buf =
                DeviceBuffer::alloc(MAX_VERIFY_B * 2 * self.net.d.sh_inter * 2).map_err(e)?;
            buf.memset_zero(&self.net.stream).map_err(e)?;
            self.net.delta_gu = Some(buf);
        }
        // Graphs captured before now have no LoRA nodes (or read pre-merge weights through
        // the same pointers): recapture once. Adapter switches never recapture.
        self.graphs.clear();
        let infos = bank.infos().to_vec();
        self.net.hooks = hooks;
        self.net.lora = Some(bank);
        self.net.stream.synchronize().map_err(e)?;
        Ok(infos)
    }

    fn select_lora(&mut self, name: Option<&str>) -> Result<AdapterFingerprint, String> {
        self.ctx.set_current().map_err(e)?;
        match self.net.lora.as_mut() {
            Some(bank) => bank.select(name, &self.net.stream),
            None => match name {
                None => Ok(crate::lora::BASE_ADAPTER_FP),
                Some(n) => Err(format!("model_not_found: LoRA adapter {n:?} is not loaded")),
            },
        }
    }

    fn lora_bank(&self) -> Option<&LoraBank> {
        self.net.lora.as_ref()
    }

    fn graph_captures(&self) -> usize {
        self.captures
    }

    fn prefill_pass_stats(&self) -> Option<Qwen4PrefillPassStats> {
        Some(self.pass_stats.clone())
    }

    fn sync(&self) -> Result<(), String> {
        self.net.stream.synchronize().map_err(e)
    }
}

#[cfg(test)]
mod prefill_budget_tests {
    use super::*;

    #[test]
    fn qwen4_output_boundaries_are_checked() {
        assert!(output_download_bytes(usize::MAX).is_err());
        assert!(checked_token(-1, 100).is_err());
        assert!(checked_token(100, 100).is_err());
        assert_eq!(checked_token(7, 100).unwrap(), 7);
    }

    #[test]
    fn fast_w8a8_needs_fast_mode_and_fp8_weights() {
        use crate::ExecMode::{Exact, Fast};
        for (exec, fp8) in [(Exact, false), (Exact, true), (Fast, false)] {
            assert_eq!(fp8_gemm_mode(exec, fp8, 64, MIN_PREFILL_ROWS), Fp8GemmMode::Exact);
        }
        assert_eq!(crate::ExecMode::default(), Exact);
        let rows = MIN_PREFILL_ROWS;
        let Fp8GemmMode::FastW8A8 { scratch: 64, scratch_bytes } = fp8_gemm_mode(Fast, true, 64, rows) else {
            panic!("FAST FP8 must select W8A8");
        };
        // The borrowed PLE scratch holds the widest activations and the survivor block.
        for k in [HIDDEN, DN_O, ATTN_OUT] {
            assert!(bare_cuda::fp8_kernels::w8a8_scratch_bytes(rows, k) <= scratch_bytes);
        }
        assert!(verify_survivor_bytes(MAX_VERIFY_B) <= scratch_bytes);
        assert_eq!(VERIFY_SURVIVOR_ROWS, MAX_VERIFY_B);
    }

    #[test]
    fn survivor_blocks_decode_sorted_rows_and_overflow() {
        let mut words = vec![0u32; verify_survivor_bytes(4) / 4];
        words[..4].copy_from_slice(&[2, VERIFY_SURVIVOR_CAP as u32 + 1, u32::MAX, 0]);
        let row0 = VERIFY_SURVIVOR_ROWS;
        words[row0..row0 + 4].copy_from_slice(&[9, 1.5f32.to_bits(), 4, (-2.0f32).to_bits()]);
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            parse_survivors(&raw, 4).unwrap(),
            vec![Some(vec![(4, -2.0), (9, 1.5)]), None, None, Some(vec![])]
        );
        assert!(parse_survivors(&raw, 5).is_err());
    }

    const GRANULE: usize = 2 << 20;

    fn slab_layout(qsa_layers: usize, max_seq_len: usize) -> KvSlabLayout {
        KvSlabLayout::qwen4_single_lane(
            qsa_layers, QSA_KV_HEADS, QSA_HEAD_DIM, IDX_HEAD_DIM, IDX_RATIO, max_seq_len, GRANULE,
        )
        .unwrap()
    }

    /// Accepts what `VmmSlabGroup` would and tracks committed bytes per slab.
    struct FakeSlabs {
        max_bytes: Vec<usize>,
        committed: Vec<usize>,
        deny: bool,
    }

    impl SlabCommitSink for FakeSlabs {
        fn commit_planes(&mut self, needed: &[usize]) -> Result<usize, String> {
            let needed = clamp_to_slabs(needed, &self.max_bytes);
            assert_eq!(needed.len(), self.committed.len());
            assert!(needed.iter().zip(&self.max_bytes).all(|(n, max)| n <= max));
            if self.deny {
                return Err("denied".into());
            }
            let before: usize = self.committed.iter().sum();
            for (have, n) in self.committed.iter_mut().zip(needed) {
                *have = (*have).max(n.next_multiple_of(GRANULE));
            }
            Ok(self.committed.iter().sum::<usize>() - before)
        }
        /// `deny` fails after releasing the first slab, as a driver error can.
        fn shrink_planes(&mut self, keep: &[usize]) -> Result<usize, String> {
            assert_eq!(keep.len(), self.committed.len());
            let before: usize = self.committed.iter().sum();
            for (have, keep) in self.committed.iter_mut().zip(keep) {
                *have = (*have).min(keep.next_multiple_of(GRANULE));
                if self.deny {
                    return Err("denied".into());
                }
            }
            Ok(before - self.committed.iter().sum::<usize>())
        }
    }

    fn fake_slabs(qsa_layers: usize, max_seq_len: usize) -> FakeSlabs {
        let max_blocks = max_seq_len.div_ceil(IDX_RATIO) + EXTRA_BLOCKS;
        let max_bytes = qsa_slab_bytes(max_seq_len, max_blocks).unwrap().repeat(qsa_layers);
        FakeSlabs { committed: vec![0; max_bytes.len()], max_bytes, deny: false }
    }

    #[test]
    fn qwen4_single_lane_commits_cover_every_written_row() {
        // 4097 rows end just past a granule, so the rounded need exceeds the slab.
        let max_seq_len = 4097;
        let mut slabs = fake_slabs(2, max_seq_len);
        let mut mark = KvCommitWatermark::new(slab_layout(2, max_seq_len));
        for tokens in [1, 8, 2047, 2048, 2049, 4096, max_seq_len] {
            mark.ensure_tokens(tokens, &mut slabs).unwrap();
            for layer in slabs.committed.as_chunks::<SLABS_PER_QSA>().0 {
                assert!(layer[0] >= tokens * KV_W * 2 && layer[1] >= tokens * KV_W * 2);
                assert!(layer[2] >= tokens.div_ceil(IDX_RATIO) * IDX_HEAD_DIM * 2);
            }
        }
        assert_eq!(mark.ensure_tokens(100, &mut slabs).unwrap(), 0);
        assert!(mark.ensure_tokens(max_seq_len + 1, &mut slabs).is_err());

        let mut slabs = fake_slabs(2, max_seq_len);
        let mut mark = KvCommitWatermark::new(slab_layout(2, max_seq_len));
        slabs.deny = true;
        assert!(mark.ensure_tokens(8, &mut slabs).is_err());
        assert_eq!(mark.committed_tokens(), 0);
        slabs.deny = false;
        assert_eq!(mark.ensure_tokens(8, &mut slabs).unwrap(), 6 * GRANULE);
    }

    #[test]
    fn qwen4_single_lane_reset_clears_only_committed_block_keys() {
        let max_seq_len = 262_144;
        let layout = slab_layout(2, max_seq_len);
        let mut slabs = fake_slabs(2, max_seq_len);
        assert!(slabs.max_bytes[2] > 8 * GRANULE);
        let clears = |s: &FakeSlabs| block_key_clears(&layout, |i| s.committed[i]);
        // Nothing is backed before the first token.
        assert!(clears(&slabs).is_empty());
        let mut mark = KvCommitWatermark::new(layout.clone());
        mark.ensure_tokens(5, &mut slabs).unwrap();
        assert_eq!(clears(&slabs), [(2, GRANULE), (5, GRANULE)]);
        // 32,768 tokens fill one granule of 256-byte block keys exactly.
        mark.ensure_tokens(32_769, &mut slabs).unwrap();
        assert_eq!(clears(&slabs), [(2, 2 * GRANULE), (5, 2 * GRANULE)]);
    }

    #[test]
    fn qwen4_single_lane_shrink_releases_and_recommits() {
        let max_seq_len = 262_144;
        let layout = slab_layout(2, max_seq_len);
        let mut slabs = fake_slabs(2, max_seq_len);
        let mut mark = KvCommitWatermark::new(layout.clone());
        // Nothing to release before the first token.
        assert_eq!(release_all_tokens(&mut mark, &mut slabs).unwrap(), 0);

        let grown = mark.ensure_tokens(32_769, &mut slabs).unwrap();
        let committed = slabs.committed.clone();
        assert_eq!(grown, committed.iter().sum::<usize>());
        assert_eq!(release_all_tokens(&mut mark, &mut slabs).unwrap(), grown);
        assert_eq!(mark.committed_tokens(), 0);
        assert!(slabs.committed.iter().all(|&bytes| bytes == 0));
        // Released block keys have no memory behind them and must not be cleared.
        assert!(block_key_clears(&layout, |i| slabs.committed[i]).is_empty());

        assert_eq!(mark.ensure_tokens(5, &mut slabs).unwrap(), 6 * GRANULE);
        assert_eq!(mark.committed_tokens(), 5);
        mark.ensure_tokens(32_769, &mut slabs).unwrap();
        assert_eq!(slabs.committed, committed);

        // After a partial failure every slab must be ensured again.
        slabs.deny = true;
        assert!(release_all_tokens(&mut mark, &mut slabs).is_err());
        assert_eq!((slabs.committed[0], mark.committed_tokens()), (0, 0));
        slabs.deny = false;
        assert_eq!(mark.ensure_tokens(32_769, &mut slabs).unwrap(), committed[0]);
        assert_eq!(slabs.committed, committed);
    }

    #[test]
    fn qwen4_demand_paged_bytes_are_part_of_the_eager_state() {
        let n = 4097usize;
        let d = Dims {
            vocab: 8192, topk: 8, experts: 16, inter: 512, sh_inter: 512,
            eps: 1e-6, theta: 1e7, budget_blocks: 512, max_blocks: n.div_ceil(IDX_RATIO) + EXTRA_BLOCKS,
            max_sel: 2051, ple_eos: 0, n_eos: 2, mode: MoeMode::W4A4,
        };
        let (_, state, _) = fixed_state_and_scratch_bytes(
            &d, 6, 2, 1, n, Qwen4Kernels::qsa_splits(d.max_sel), None,
        ).unwrap();
        let paged = 2 * qsa_slab_bytes(n, d.max_blocks).unwrap().iter().sum::<usize>();
        // What stays: index tails, four DeltaNet layers, one PLE layer, committed logits.
        let fixed = 2 * 16 * IDX_HEAD_DIM * 2 + 4 * DN_STATE_BYTES + 16 + PLE_HISTORY_BYTES + d.vocab * 4;
        assert_eq!(state - paged, fixed);
    }

    #[test]
    fn qwen4_profile_35b_budget() {
        use bare_runtime::mem_guard::{qwen4, GIB, MIB};
        // Qwen4-35B-A3B, W4A4, FP8 dense, BF16 KV, DFlash2 and 65,536 shortlist.
        // Account for both original and quantized DFlash2 projections.
        let weights = qwen4::ACTIVE_TEXT_WEIGHTS_FP8_DENSE_BYTES;
        let shared = 790_326_352 + 81 * 256 + 2048 * 5 * 2048 + 2048 * 4
            + 5 * (2048 * (2*2048 + 2*256 + 3*6144) + 4 * (4*2048 + 2*256 + 2*6144))
            + 72 * 256;
        let draft = 10 * MIB + 8 * 248320 * 4 + 48 * MIB + 48 * 256 + 33 * 4 + 65536 * (2048 + 8);
        let taps = 4096 * 5 * 2048 * 2;
        for (gb, reserve) in [(128, 12), (64, 8)] {
            for (lanes, n) in [(1, 262_144usize), (1, 524_288), (1, 1_048_576), (8, 262_144), (9, 262_144), (10, 262_144)] {
                let d = Dims {
                    vocab: 248320, topk: 8, experts: 256, inter: 512, sh_inter: 512,
                    eps: 1e-6, theta: 1e7, budget_blocks: 512, max_blocks: n / IDX_RATIO + 4,
                    max_sel: 2051, ple_eos: 0, n_eos: 2, mode: MoeMode::W4A4,
                };
                let page = (lanes > 1).then_some(256);
                let (fixed, state, _) = fixed_state_and_scratch_bytes(
                    &d, 40, 10, 1, n, Qwen4Kernels::qsa_splits(d.max_sel), page,
                ).unwrap();
                let row = prefill_row_scratch_bytes(&d, 2048).unwrap();
                let per_lane = Allocation { fixed: fixed + state + taps + draft as usize, per_row: row };
                let cap = (gb - reserve) * GIB;
                let base = weights + shared + qwen4::SAFETY_BYTES;
                let old = base + (lanes - 1) as u64 * shared + lanes as u64 * per_lane.bytes(4096).unwrap() as u64;
                let budget = PrefillBudget {
                    lanes, resident_per_lane: per_lane, merge_peak: Allocation::default(),
                    available: cap.saturating_sub(base),
                };
                let result = budget.select(4096, n);
                let rows = result.as_ref().copied().unwrap_or(512);
                let new = base + lanes as u64 * budget.resident_per_lane.bytes(rows).unwrap() as u64;
                eprintln!("profile={gb} lanes={lanes} tokens={n} state={} before={old} after={new} rows={rows} fits={}", state*lanes, result.is_ok());
                let fits = gb == 128 || (lanes == 1 && n <= 524_288);
                assert_eq!(result.is_ok(), fits);
                assert_eq!(new <= cap, fits);
            }
        }
    }

    #[test]
    fn four_lanes_fit_exactly_or_step_down() {
        let mut budget = PrefillBudget {
            available: 0,
            lanes: 4,
            resident_per_lane: Allocation { fixed: 100, per_row: 2 },
            merge_peak: Allocation::default(),
        };
        for (limit, width, lower) in [
            (65936, 8192, 4096),
            (33168, 4096, 2048),
            (16784, 2048, 1024),
            (8592, 1024, 512),
            (4496, 512, 0),
        ] {
            budget.available = limit;
            assert_eq!(budget.select(8192, 8192).unwrap(), width);
            budget.available -= 1;
            if lower == 0 {
                assert!(budget.select(8192, 8192).unwrap_err().contains("512"));
            } else {
                assert_eq!(budget.select(8192, 8192).unwrap(), lower);
            }
        }
        budget.available = u64::MAX;
        assert_eq!(budget.select(1024, 8192).unwrap(), 1024);
        assert_eq!(budget.select(4096, 4095).unwrap(), 2048);
        assert_eq!(budget.select(4096, 511).unwrap(), 512);
        assert_eq!(budget.select(8192, 9000).unwrap(), 8192);
        budget.resident_per_lane.per_row = usize::MAX;
        assert!(budget.select(8192, 8192).is_err());
    }

    #[test]
    fn output_download_checks_byte_count_overflow() {
        assert_eq!(output_download_bytes(2).unwrap(), 8);
        assert!(output_download_bytes(usize::MAX).is_err());
    }

    #[test]
    fn dispatch_uses_intermediate_widths_and_preserves_partial_tiles() {
        for (remaining, capacity, expected) in [
            (9000, 8192, 8192), (8192, 8192, 8192), (8191, 8192, 4096),
            (4096, 4096, 4096), (4091, 4096, 2048), (4091, 1024, 1024),
            (1557, 4096, 1024), (1019, 2048, 512), (512, 512, 512),
            (507, 4096, 507), (9, 4096, 9), (8, 4096, 8),
        ] {
            assert_eq!(prefill_pass_rows(remaining, capacity), expected);
        }
    }
}

#[cfg(test)]
mod vmm_shrink_tests {
    use super::*;
    use bare_cuda::vmm::BARE_VMM_SHRINK_ENV;
    use crate::model_engine::BareModelEngine;
    use crate::qwen4_engine::{ExpertMode, Qwen4Engine, Qwen4TapMode};

    /// Sets `BARE_VMM_SHRINK` and restores the old value on drop.
    struct ShrinkEnv(Option<std::ffi::OsString>);

    impl ShrinkEnv {
        fn set(value: &str) -> Self {
            let old = std::env::var_os(BARE_VMM_SHRINK_ENV);
            std::env::set_var(BARE_VMM_SHRINK_ENV, value);
            Self(old)
        }
    }

    impl Drop for ShrinkEnv {
        fn drop(&mut self) {
            match self.0.take() {
                Some(old) => std::env::set_var(BARE_VMM_SHRINK_ENV, old),
                None => std::env::remove_var(BARE_VMM_SHRINK_ENV),
            }
        }
    }

    /// Prefill and four greedy decode steps: the tokens, and the bits of every step's logits.
    fn generate(e: &mut Qwen4Engine) -> (Vec<u32>, Vec<u32>) {
        let prompt: Vec<u32> = (0..77u32).map(|i| (i * 977 + 31) % 8000).collect();
        let mut tokens = vec![e.prefill(&prompt).unwrap()];
        let mut logits: Vec<u32> = e.logits().iter().map(|x| x.to_bits()).collect();
        for _ in 0..4 {
            tokens.push(e.decode_step(tokens[tokens.len() - 1]).unwrap());
            logits.extend(e.logits().iter().map(|x| x.to_bits()));
        }
        (tokens, logits)
    }

    /// Changes `BARE_VMM_SHRINK`, so run it alone:
    /// `cargo test --release -p bare-model --lib qwen4_vmm_shrink_releases_and_regrows -- --ignored`
    #[test]
    #[ignore = "requires GB10 GPU and QWEN4_SYNTH_DIR"]
    fn qwen4_vmm_shrink_releases_and_regrows() {
        let dir = std::env::var_os("QWEN4_SYNTH_DIR").unwrap_or_else(|| "/tmp/qwen4-synth".into());
        let mut e = Qwen4Engine::load_cuda_on_device(
            Path::new(&dir),
            0,
            512,
            false,
            ExpertMode::W4A16,
            Vec::new(),
            Qwen4TapMode::AttnHcMixInput,
            &MemoryGuard::new(Default::default()),
        )
        .unwrap();
        let demand_paged = vmm_active().unwrap();
        let first = generate(&mut e);
        let captures = e.cuda_graph_captures();
        assert!(captures > 0, "the test needs CUDA graphs");
        let used = e.vmm_stats().unwrap();
        assert!(used.committed_bytes > 0);

        {
            let _env = ShrinkEnv::set("0");
            e.reset_caches().unwrap();
            let kept = e.vmm_stats().unwrap();
            assert_eq!(kept.committed_bytes, used.committed_bytes);
            assert_eq!(kept.shrink_calls, used.shrink_calls);
        }
        assert_eq!(generate(&mut e), first);

        let _env = ShrinkEnv::set("1");
        e.reset_caches().unwrap();
        let shrunk = e.vmm_stats().unwrap();
        assert!(shrunk.peak_committed_bytes > 0);
        if demand_paged {
            assert_eq!(shrunk.committed_bytes, 0);
            assert!(shrunk.shrink_calls > 0);
        } else {
            assert_eq!(shrunk.committed_bytes, used.committed_bytes);
            assert_eq!(shrunk.shrink_calls, 0);
        }

        assert_eq!(generate(&mut e), first);
        assert_eq!(e.vmm_stats().unwrap().committed_bytes, used.committed_bytes);
        // The captured decode graph still addresses the regrown slabs.
        assert_eq!(e.cuda_graph_captures(), captures);
    }
}

#[cfg(test)]
mod lora_tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Mutex;

    use bare_runtime::mem_guard::MemoryGuard;

    use crate::lora::test_util::{values, write_adapter};
    use crate::lora::{LoraAdapterSpec, BASE_ADAPTER_FP};
    use crate::model_engine::{BareModelEngine, SpecTargetEngine};
    use crate::qwen4_engine::{ExpertMode, Qwen4Engine, Qwen4TapMode};
    use crate::qwen4_spec::{generate_dflash2_greedy, SpecOptions};
    use crate::{load_or_skip_for_headroom, DFlash2Config, DFlash2Engine};

    static GPU: Mutex<()> = Mutex::new(());

    fn synthetic() -> Option<PathBuf> {
        if bare_cuda::CudaDevice::count().unwrap_or(0) == 0 {
            return None;
        }
        let path = PathBuf::from("/tmp/qwen4-synth");
        if !path.join("model.safetensors.index.json").is_file()
            || !path.join("Dflash2/model.safetensors").is_file()
        {
            let script =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scripts/gen_qwen4_synth.py");
            let ok = std::process::Command::new("python3")
                .arg("-P")
                .arg(script)
                .arg("--out")
                .arg(&path)
                .status()
                .is_ok_and(|s| s.success());
            if !ok {
                eprintln!("SKIP: cannot generate /tmp/qwen4-synth");
                return None;
            }
        }
        Some(path)
    }

    /// `(name, [rows, cols])` LoRA A / B (and optional bias) tensors for one module.
    fn module(
        out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
        seed: &mut u64,
        name: &str,
        k: usize,
        n: usize,
        r: usize,
        bias: bool,
    ) {
        let pre = format!("base_model.model.{name}");
        *seed += 1;
        out.push((
            format!("{pre}.lora_A.weight"),
            vec![r, k],
            values(*seed, r * k, 0.02),
        ));
        *seed += 1;
        out.push((
            format!("{pre}.lora_B.weight"),
            vec![n, r],
            values(*seed, n * r, 0.02),
        ));
        if bias {
            *seed += 1;
            out.push((
                format!("{pre}.lora_B.bias"),
                vec![n],
                values(*seed, n, 0.05),
            ));
        }
    }

    /// Adapter "a" (r 8, lm_head r 16 via rank_pattern, split DeltaNet q/k/v, shared expert,
    /// QSA, PLE) and adapter "b" (rsLoRA r 32: fused in_proj_qkv, fused shared gate_up,
    /// router, lm_head with lora_B.bias).
    fn adapters(cfg: &Qwen4Config) -> (LoraAdapterSpec, LoraAdapterSpec) {
        let root = std::env::temp_dir().join(format!("bare-lora-qwen4-{}", std::process::id()));
        let n_layers = cfg.num_hidden_layers;
        let dn = cfg.linear_attention_layers();
        let qsa = cfg.full_attention_layers();
        let ple = cfg.ple_layers_zero_based();
        let (h, si, v) = (HIDDEN, cfg.shared_expert_intermediate_size, cfg.vocab_size);
        let lp = |l: usize| format!("model.language_model.layers.{l}");
        let mut seed = 1u64;
        let mut ta = Vec::new();
        let l0 = lp(dn[0]);
        let qk = DN_QK_HEADS * DN_HEAD_DIM;
        module(
            &mut ta,
            &mut seed,
            &format!("{l0}.linear_attn.q_proj"),
            h,
            qk,
            8,
            false,
        );
        module(
            &mut ta,
            &mut seed,
            &format!("{l0}.linear_attn.k_proj"),
            h,
            qk,
            8,
            false,
        );
        module(
            &mut ta,
            &mut seed,
            &format!("{l0}.linear_attn.v_proj"),
            h,
            DN_O,
            8,
            false,
        );
        module(
            &mut ta,
            &mut seed,
            &format!("{l0}.linear_attn.in_proj_a"),
            h,
            DN_V_HEADS,
            8,
            false,
        );
        let q0 = lp(qsa[0]);
        module(
            &mut ta,
            &mut seed,
            &format!("{q0}.self_attn.q_proj"),
            h,
            QG_W,
            8,
            false,
        );
        module(
            &mut ta,
            &mut seed,
            &format!("{q0}.self_attn.o_proj"),
            ATTN_OUT,
            h,
            8,
            false,
        );
        module(
            &mut ta,
            &mut seed,
            &format!("{q0}.self_attn.indexer.index_qk_proj"),
            h,
            IQK_W,
            8,
            false,
        );
        for l in 0..n_layers {
            let m = format!("{}.mlp.shared_expert", lp(l));
            module(
                &mut ta,
                &mut seed,
                &format!("{m}.gate_proj"),
                h,
                si,
                8,
                false,
            );
            module(&mut ta, &mut seed, &format!("{m}.up_proj"), h, si, 8, false);
            module(
                &mut ta,
                &mut seed,
                &format!("{m}.down_proj"),
                si,
                h,
                8,
                false,
            );
        }
        if let Some(&p) = ple.first() {
            module(
                &mut ta,
                &mut seed,
                &format!("{}.ple.key_proj", lp(p)),
                h,
                RESID,
                8,
                false,
            );
        }
        module(&mut ta, &mut seed, "lm_head", h, v, 16, false);
        let dir_a = root.join("a");
        write_adapter(
            &dir_a,
            r#"{"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":false,
                "rank_pattern":{"lm_head":16},"alpha_pattern":{"lm_head":8},
                "base_model_name_or_path":"qwen4-synth"}"#,
            &ta,
        );
        let mut tb = Vec::new();
        let l1 = lp(dn[1 % dn.len()]);
        module(
            &mut tb,
            &mut seed,
            &format!("{l1}.linear_attn.in_proj_qkv"),
            h,
            DN_CONV_DIM,
            32,
            false,
        );
        module(
            &mut tb,
            &mut seed,
            &format!("{l1}.linear_attn.in_proj_z"),
            h,
            DN_O,
            32,
            false,
        );
        module(
            &mut tb,
            &mut seed,
            &format!("{l1}.linear_attn.out_proj"),
            DN_O,
            h,
            32,
            false,
        );
        let q1 = lp(*qsa.last().unwrap());
        module(
            &mut tb,
            &mut seed,
            &format!("{q1}.self_attn.k_proj"),
            h,
            KV_W,
            32,
            false,
        );
        module(
            &mut tb,
            &mut seed,
            &format!("{q1}.self_attn.v_proj"),
            h,
            KV_W,
            32,
            false,
        );
        for l in 0..n_layers {
            let m = format!("{}.mlp", lp(l));
            module(
                &mut tb,
                &mut seed,
                &format!("{m}.shared_expert.gate_up_proj"),
                h,
                2 * si,
                32,
                false,
            );
            module(
                &mut tb,
                &mut seed,
                &format!("{m}.gate"),
                h,
                cfg.num_experts,
                32,
                false,
            );
            module(
                &mut tb,
                &mut seed,
                &format!("{m}.shared_expert_gate"),
                h,
                1,
                32,
                false,
            );
        }
        if let Some(&p) = ple.first() {
            module(
                &mut tb,
                &mut seed,
                &format!("{}.ple.value_proj", lp(p)),
                h,
                h,
                32,
                false,
            );
        }
        module(&mut tb, &mut seed, "lm_head", h, v, 32, true);
        let dir_b = root.join("b");
        write_adapter(
            &dir_b,
            r#"{"peft_type":"LORA","r":32,"lora_alpha":16,"use_rslora":true,"bias":"lora_only","lora_bias":true}"#,
            &tb,
        );
        (
            LoraAdapterSpec {
                name: "a".into(),
                dir: dir_a,
                scale: 1.0,
            },
            LoraAdapterSpec {
                name: "b".into(),
                dir: dir_b,
                scale: 0.75,
            },
        )
    }

    fn engine(dir: &std::path::Path, fp8: bool) -> Option<Qwen4Engine> {
        let taps = DFlash2Config::from_dir(&dir.join("Dflash2"))
            .unwrap()
            .target_layer_ids;
        let mut e = load_or_skip_for_headroom(Qwen4Engine::load_cuda_on_device(
            dir,
            0,
            512,
            fp8,
            ExpertMode::W4A16,
            taps,
            Qwen4TapMode::AttnHcMixInput,
            &MemoryGuard::new(Default::default()),
        ))?;
        e.set_full_prefill_logits(true);
        Some(e)
    }

    fn prompt() -> Vec<u32> {
        let mut p: Vec<u32> = (0..77u32).map(|i| (i * 977 + 31) % 8000).collect();
        p[0] = 8188;
        p
    }

    const FEED: [u32; 6] = [17, 4242, 999, 7, 3141, 2718];

    /// Prefill logits (all rows), then decode logits for a fixed token feed.
    fn run(e: &mut Qwen4Engine) -> (Vec<f32>, Vec<f32>) {
        e.reset_caches().unwrap();
        e.prefill(&prompt()).unwrap();
        let pre = e.logits_rows().to_vec();
        let mut dec = Vec::new();
        for &t in &FEED {
            e.decode_step(t).unwrap();
            dec.extend_from_slice(e.logits());
        }
        (pre, dec)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            d += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// FAST (W8A8 projections plus the reordered kernels) against EXACT on the FP8 engine: the
    /// scratch borrowed from the PLE block must not corrupt anything, and EXACT must be
    /// restored bit for bit afterwards.
    #[test]
    #[ignore = "GB10: run with --ignored --nocapture under the GPU lock"]
    fn gb10_qwen4_fast_w8a8_engine_parity() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = synthetic().expect("needs a GPU and the synthetic checkpoint");
        let mut e = engine(&dir, true).expect("needs GPU memory headroom");
        let exact = run(&mut e);
        e.reset_caches().unwrap();
        e.set_exec_mode(crate::ExecMode::Fast).unwrap();
        let fast = run(&mut e);
        let again = run(&mut e);
        assert_eq!((bits(&fast.0), bits(&fast.1)), (bits(&again.0), bits(&again.1)), "FAST is not repeatable");
        assert_ne!(bits(&exact.0), bits(&fast.0), "FAST was not exercised");
        let (pre, dec) = (cosine(&exact.0, &fast.0), cosine(&exact.1, &fast.1));
        println!("qwen4 FAST W8A8 vs EXACT logits: cosine prefill {pre:.7} decode {dec:.7}");
        assert!(pre >= 0.998 && dec >= 0.998, "cosine {pre} / {dec}");
        e.reset_caches().unwrap();
        e.set_exec_mode(crate::ExecMode::Exact).unwrap();
        let back = run(&mut e);
        assert_eq!((bits(&exact.0), bits(&exact.1)), (bits(&back.0), bits(&back.1)), "EXACT changed");
    }

    /// Survivors extracted on the GPU give the target distribution of the full logits, and
    /// leave the verified block committable.
    #[test]
    #[ignore = "GB10: run with --ignored under the GPU lock"]
    fn gb10_qwen4_verify_survivors_match_full_logits() {
        use crate::qwen4_spec::Qwen4SpecTarget;
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = synthetic().expect("needs a GPU and the synthetic checkpoint");
        let mut e = engine(&dir, true).expect("needs GPU memory headroom");
        let v = e.vocab_size();
        e.reset_caches().unwrap();
        e.prefill(&prompt()).unwrap();
        assert!(e.verify_survivors(SurvivorCut::TopK(20)).is_err(), "nothing is verified yet");
        for m in [2usize, 6, MAX_VERIFY_B] {
            let block: Vec<u32> = FEED.iter().cycle().take(m).copied().collect();
            e.verify_block_argmax(&block).unwrap();
            let rows = e.verify_survivors(SurvivorCut::TopK(20)).unwrap().expect("device backend");
            assert_eq!(rows.len(), m);
            let logits = e.logits().to_vec();
            for (row, got) in rows.iter().enumerate() {
                let l = &logits[row * v..(row + 1) * v];
                let mut sorted = l.to_vec();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let want: Vec<(u32, f32)> = (0u32..).zip(l.iter().copied()).filter(|t| t.1 >= sorted[19]).collect();
                match got {
                    Some(got) => assert_eq!(got, &want, "m={m} row={row}"),
                    None => assert!(want.len() > VERIFY_SURVIVOR_CAP, "m={m} row={row}"),
                }
            }
            e.commit_verified(1).unwrap();
            assert_eq!(bits(e.logits()), bits(&logits[..v]), "commit after survivors, m={m}");
        }
    }

    #[test]
    fn qwen4_lora_dynamic_matches_merge() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dir) = synthetic() else { return };
        let cfg = Qwen4Config::from_dir(&dir).unwrap();
        let (a, b) = adapters(&cfg);
        for fp8 in [false, true] {
            let Some(mut base) = engine(&dir, fp8) else { return };
            let (base_pre, base_dec) = run(&mut base);
            drop(base);
            let Some(mut dynamic) = engine(&dir, fp8) else { return };
            let infos = dynamic
                .load_lora_adapters(&[a.clone(), b.clone()], false)
                .unwrap();
            assert_eq!(infos.len(), 2);
            assert_eq!(dynamic.active_lora_fingerprint(), BASE_ADAPTER_FP);
            dynamic.select_lora(Some("a")).unwrap();
            let (dyn_pre, dyn_dec) = run(&mut dynamic);
            drop(dynamic);
            let Some(mut merged) = engine(&dir, fp8) else { return };
            let info = merged
                .load_lora_adapters(std::slice::from_ref(&a), true)
                .unwrap();
            assert_eq!(merged.active_lora_fingerprint(), info[0].fingerprint);
            assert!(merged
                .select_lora(None)
                .unwrap_err()
                .contains("cannot deselect"));
            assert_eq!(merged.select_lora(Some("a")).unwrap(), info[0].fingerprint);
            let (m_pre, m_dec) = run(&mut merged);
            let (cp, cd) = (cosine(&dyn_pre, &m_pre), cosine(&dyn_dec, &m_dec));
            let (bp, bd) = (cosine(&base_pre, &dyn_pre), cosine(&base_dec, &dyn_dec));
            println!(
                "qwen4 LoRA fp8={fp8}: dynamic vs merged logits cos prefill {cp:.7} decode {cd:.7} \
                 (base vs adapter cos {bp:.5} / {bd:.5})"
            );
            assert!(bp < 0.9995 || bd < 0.9995, "adapter had no visible effect");
            let tol = if fp8 { 0.998 } else { 0.9999 };
            assert!(cp >= tol && cd >= tol, "dynamic vs merged cos {cp} / {cd}");
        }
    }

    #[test]
    fn qwen4_lora_switch_graphs_bitexact() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dir) = synthetic() else { return };
        let cfg = Qwen4Config::from_dir(&dir).unwrap();
        let (a, b) = adapters(&cfg);
        let Some(mut plain) = engine(&dir, false) else { return };
        let base_ref = run(&mut plain);
        drop(plain);
        // "c": routed-expert LoRA (shared-A 3D gate_up + per-expert w2) on layer 2
        let (c, ..) = expert_adapter(&cfg, 2, "c");
        let Some(mut e) = engine(&dir, false) else { return };
        e.load_lora_adapters(&[a.clone(), b.clone(), c.clone()], false)
            .unwrap();
        assert!(e
            .select_lora(Some("nope"))
            .unwrap_err()
            .starts_with("model_not_found: LoRA adapter \"nope\" is not loaded"));
        let base1 = run(&mut e);
        assert_eq!(
            bits(&base1.0),
            bits(&base_ref.0),
            "base (rank 0 slots) prefill != no-LoRA engine"
        );
        assert_eq!(
            bits(&base1.1),
            bits(&base_ref.1),
            "base (rank 0 slots) decode != no-LoRA engine"
        );
        let captures = e.cuda_graph_captures();
        assert!(captures > 0, "decode graph was not captured");
        let fa = e.select_lora(Some("a")).unwrap();
        let a1 = run(&mut e);
        // prefix reuse is refused across adapters
        let mut longer = prompt();
        longer.extend_from_slice(&FEED);
        longer.push(5);
        assert!(e.prefix_reuse_len(&longer) > 0);
        e.select_lora(None).unwrap();
        assert_eq!(
            e.prefix_reuse_len(&longer),
            0,
            "stale adapter state would be reused"
        );
        let base2 = run(&mut e);
        e.select_lora(Some("b")).unwrap();
        let b1 = run(&mut e);
        e.select_lora(Some("c")).unwrap();
        let c1 = run(&mut e);
        e.select_lora(None).unwrap();
        let base3 = run(&mut e);
        assert_eq!(
            bits(&base3.1),
            bits(&base_ref.1),
            "base decode after routed-expert adapter"
        );
        e.select_lora(Some("c")).unwrap();
        let c2 = run(&mut e);
        assert_eq!(
            bits(&c1.0),
            bits(&c2.0),
            "routed-expert adapter prefill not reproduced"
        );
        assert_eq!(
            bits(&c1.1),
            bits(&c2.1),
            "routed-expert adapter decode not reproduced"
        );
        assert_ne!(
            bits(&c1.1),
            bits(&base_ref.1),
            "routed-expert adapter had no effect"
        );
        assert_eq!(e.select_lora(Some("a")).unwrap(), fa);
        let a2 = run(&mut e);
        assert_eq!(bits(&a1.0), bits(&a2.0), "adapter a prefill not reproduced");
        assert_eq!(bits(&a1.1), bits(&a2.1), "adapter a decode not reproduced");
        assert_eq!(
            bits(&base2.1),
            bits(&base_ref.1),
            "base decode not reproduced"
        );
        assert_ne!(bits(&a1.1), bits(&b1.1));
        assert_ne!(bits(&a1.1), bits(&base_ref.1));
        assert_eq!(
            e.cuda_graph_captures(),
            captures,
            "adapter switches recaptured graphs"
        );
        println!(
            "qwen4 LoRA a -> base -> b -> c (routed experts) -> base -> c -> a with graphs: 0 ULP, \
             {captures} captures, 0 recaptures"
        );

        // DFlash2 speculative greedy == plain greedy under an adapter, across switches
        let Some(mut draft) = load_or_skip_for_headroom(DFlash2Engine::load(
            &dir.join("Dflash2"),
            &e,
            &MemoryGuard::new(Default::default()),
            512,
        )) else {
            return;
        };
        let options = SpecOptions {
            max_new_tokens: 12,
            draft_steps: 4,
        };
        let greedy = |e: &mut Qwen4Engine| {
            e.reset_caches().unwrap();
            let mut next = e.prefill(&prompt()).unwrap();
            let mut out = vec![next];
            while out.len() < options.max_new_tokens && !e.eos_token_ids().contains(&next) {
                next = e.decode_step(next).unwrap();
                out.push(next);
            }
            out
        };
        let mut results = Vec::new();
        for name in [Some("a"), Some("b"), None, Some("a"), Some("c")] {
            e.select_lora(name).unwrap();
            let plain = greedy(&mut e);
            let spec = generate_dflash2_greedy(&mut e, &mut draft, &prompt(), options, None)
                .unwrap()
                .generation
                .token_ids;
            assert_eq!(
                spec, plain,
                "{name:?}: DFlash2 greedy drifted from plain greedy"
            );
            results.push(plain);
        }
        assert_eq!(results[0], results[3]);
        let after_spec = e.cuda_graph_captures();
        e.select_lora(Some("b")).unwrap();
        let again = generate_dflash2_greedy(&mut e, &mut draft, &prompt(), options, None).unwrap();
        assert_eq!(again.generation.token_ids, results[1]);
        assert_eq!(
            e.cuda_graph_captures(),
            after_spec,
            "switching recaptured verify graphs"
        );
        println!("qwen4 LoRA DFlash2 == plain greedy under a / b / base / c (routed experts) (0 token drift)");
    }
    fn bfr(v: f32) -> f64 {
        let b = v.to_bits();
        f32::from_bits(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16) as f64
    }

    fn dl(ptr: u64, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        bare_cuda::copy_from_device_sync(&mut v, ptr).unwrap();
        v
    }

    fn bf16s(v: &[u8]) -> Vec<f64> {
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16) as f64)
            .collect()
    }

    fn e4m3(b: u8) -> f64 {
        let (e, m) = (((b >> 3) & 0xF) as i32, (b & 7) as f64);
        let v = if e == 0 {
            m / 8.0 * 2f64.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f64.powi(e - 7)
        };
        if b & 0x80 != 0 {
            -v
        } else {
            v
        }
    }

    /// Dequantized NVFP4 rows `[rows, k]` (`packed [rows, k / 2]` low nibble = even column,
    /// ue4m3 `[rows, k / 16]`, global `s2`).
    fn dequant(packed: &[u8], scales: &[u8], s2: f64, rows: usize, k: usize) -> Vec<f64> {
        const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut w = vec![0f64; rows * k];
        for r in 0..rows {
            for c in 0..k {
                let byte = packed[r * k / 2 + c / 2];
                let code = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
                let v = E2M1[(code & 7) as usize] * if code & 8 != 0 { -1.0 } else { 1.0 };
                w[r * k + c] = v * e4m3(scales[r * k / 16 + c / 16]) * s2;
            }
        }
        w
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn cos64(a: &[f64], b: &[f64]) -> f64 {
        dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt()).max(1e-30)
    }

    /// Routed-expert adapter on layer `l`: fused 3D `gate_up_proj` with one shared `A`
    /// (`[1, r, H]`, expert stride 0) and per-expert `B [E, 2 I, r]`; per-expert 2D `w2`
    /// (down) for every expert except expert 3 (zero slice). Returns the spec and
    /// `(A_gu [r, H], B_gu [E][2 I, r], A_d [E][r, I], B_d [E][H, r], scale)` in BF16-exact f64.
    #[allow(clippy::type_complexity)]
    fn expert_adapter(
        cfg: &Qwen4Config,
        l: usize,
        name: &str,
    ) -> (
        LoraAdapterSpec,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
        f64,
    ) {
        let (e_n, h, it, r) = (cfg.num_experts, HIDDEN, cfg.moe_intermediate_size, 8usize);
        let pre = format!("base_model.model.model.language_model.layers.{l}.mlp.experts");
        let agu = values(901, r * h, 0.1);
        let bgu: Vec<Vec<f32>> = (0..e_n)
            .map(|e| values(910 + e as u64, 2 * it * r, 0.1))
            .collect();
        let ad: Vec<Vec<f32>> = (0..e_n)
            .map(|e| values(950 + e as u64, r * it, 0.1))
            .collect();
        let bd: Vec<Vec<f32>> = (0..e_n)
            .map(|e| values(990 + e as u64, h * r, 0.1))
            .collect();
        let mut t = vec![
            (
                format!("{pre}.gate_up_proj.lora_A.weight"),
                vec![1, r, h],
                agu.clone(),
            ),
            (
                format!("{pre}.gate_up_proj.lora_B.weight"),
                vec![e_n, 2 * it, r],
                bgu.concat(),
            ),
        ];
        for e in (0..e_n).filter(|&e| e != 3) {
            t.push((
                format!("{pre}.{e}.w2.lora_A.weight"),
                vec![r, it],
                ad[e].clone(),
            ));
            t.push((
                format!("{pre}.{e}.w2.lora_B.weight"),
                vec![h, r],
                bd[e].clone(),
            ));
        }
        let dir =
            std::env::temp_dir().join(format!("bare-lora-qwen4-moe-{}-{name}", std::process::id()));
        write_adapter(&dir, r#"{"peft_type":"LORA","r":8,"lora_alpha":16}"#, &t);
        let f = |v: &[f32]| v.iter().map(|&x| bfr(x)).collect::<Vec<f64>>();
        let mut adf: Vec<Vec<f64>> = ad.iter().map(|v| f(v)).collect();
        adf[3] = vec![0.0; r * it];
        let spec = LoraAdapterSpec {
            name: name.into(),
            dir,
            scale: 1.0,
        };
        (
            spec,
            f(&agu),
            bgu.iter().map(|v| f(v)).collect(),
            adf,
            bd.iter().map(|v| f(v)).collect(),
            2.0,
        )
    }

    #[test]
    fn qwen4_moe_expert_lora_matches_fp32_reference() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dir) = synthetic() else { return };
        let cfg = Qwen4Config::from_dir(&dir).unwrap();
        let (e_n, h, it, r, topk) = (
            cfg.num_experts,
            HIDDEN,
            cfg.moe_intermediate_size,
            8usize,
            cfg.num_experts_per_tok,
        );
        let l = 1usize;
        let (spec, agu, bgu, ad, bd, scale) = expert_adapter(&cfg, l, "ex");
        let guard = MemoryGuard::new(Default::default());
        for mode in [ExpertMode::W4A16, ExpertMode::W4A4] {
            let device = bare_cuda::CudaDevice::get(0).unwrap();
            let ctx = CudaContext::primary(&device).unwrap();
            let Some(mut be) = load_or_skip_for_headroom(CudaQwen4Backend::load(
                &dir, ctx, 512, false, mode, &guard,
            )) else {
                return;
            };
            let infos = be.load_lora(std::slice::from_ref(&spec), false).unwrap();
            assert_eq!(infos[0].num_modules, 3);
            let bank = be.net.w.lora_bytes(std::slice::from_ref(&spec), false, mode).unwrap();
            let resident = be.net.lora.as_ref().unwrap().resident_bytes()
                + be.net.moe_delta_gu.as_ref().unwrap().len_bytes()
                + be.net.moe_h_out.as_ref().map_or(0, DeviceBuffer::len_bytes);
            assert_eq!(bank.fixed + 512 * bank.per_row, resident);
            let activation_bytes = if matches!(mode, ExpertMode::W4A4) { 6 } else { 4 };
            assert_eq!(bank.per_row, topk * (128 * 4 + it * activation_bytes));
            assert!(be.load_lora(std::slice::from_ref(&spec), true).is_err());
            let mw = &be.net.w.layers[l].moe;
            let w13p = dl(p(&mw.w13_packed), mw.w13_packed.len_bytes());
            let w13s = dl(p(&mw.w13_scale), mw.w13_scale.len_bytes());
            let w13s2 = dl(p(&mw.w13_scale2), mw.w13_scale2.len_bytes());
            let w2p = dl(p(&mw.w2_packed), mw.w2_packed.len_bytes());
            let w2s = dl(p(&mw.w2_scale), mw.w2_scale.len_bytes());
            let w2s2 = dl(p(&mw.w2_scale2), mw.w2_scale2.len_bytes());
            let f32s = |v: &[u8]| {
                v.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c) as f64)
                    .collect::<Vec<f64>>()
            };
            let (s13, s2d) = (f32s(&w13s2), f32s(&w2s2));
            let (w13_row, w13_srow) = (h / 2, h / 16);
            let (w2_row, w2_srow) = (it / 2, it / 16);
            let mut w13 = Vec::new();
            let mut w2 = Vec::new();
            for e in 0..e_n {
                let g = dequant(
                    &w13p[e * 2 * it * w13_row..(e * 2 * it + it) * w13_row],
                    &w13s[e * 2 * it * w13_srow..(e * 2 * it + it) * w13_srow],
                    s13[2 * e],
                    it,
                    h,
                );
                let u = dequant(
                    &w13p[(e * 2 * it + it) * w13_row..(e + 1) * 2 * it * w13_row],
                    &w13s[(e * 2 * it + it) * w13_srow..(e + 1) * 2 * it * w13_srow],
                    s13[2 * e + 1],
                    it,
                    h,
                );
                w13.push((g, u));
                w2.push(dequant(
                    &w2p[e * h * w2_row..(e + 1) * h * w2_row],
                    &w2s[e * h * w2_srow..(e + 1) * h * w2_srow],
                    s2d[e],
                    h,
                    it,
                ));
            }
            let lora = |a: &[f64], b: &[f64], x: &[f64], k: usize, n: usize| -> Vec<f64> {
                let t: Vec<f64> = (0..r).map(|j| dot(&a[j * k..(j + 1) * k], x)).collect();
                (0..n)
                    .map(|nn| scale * dot(&b[nn * r..(nn + 1) * r], &t))
                    .collect()
            };
            for (rng, m) in (77u64..).zip([1usize, 8, 37]) {
                // W4A4 quantizes x to e2m1 with the static (synthetic) input scale
                let amp = if matches!(mode, ExpertMode::W4A16) {
                    2.0
                } else {
                    0.5
                };
                let xs: Vec<u16> = values(rng, m * h, amp)
                    .iter()
                    .map(|&v| {
                        let b = v.to_bits();
                        ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
                    })
                    .collect();
                let xb: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
                let xf = bf16s(&xb);
                let mut ys = Vec::new();
                for name in [Some("ex"), None] {
                    be.select_lora(name).unwrap();
                    bare_cuda::copy_to_device_sync(be.net.s.mixed, &xb).unwrap();
                    be.net.moe(l, &be.net.w.layers[l].moe, m).unwrap();
                    be.net.stream.synchronize().unwrap();
                    let ids: Vec<i32> = dl(be.net.s.routing.topk_ids, m * topk * 4)
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| i32::from_le_bytes(c))
                        .collect();
                    ys.push((ids, bf16s(&dl(be.net.s.moe.y, m * topk * h * 2))));
                }
                let ((ids, y_a), (ids_b, y_b)) = (&ys[0], &ys[1]);
                assert_eq!(ids, ids_b, "routing must not depend on routed-expert LoRA");
                let (mut ref_a, mut ref_b) = (Vec::new(), Vec::new());
                for (pr, &id) in ids.iter().enumerate() {
                    let (t, e) = (pr / topk, id as usize);
                    let x = &xf[t * h..(t + 1) * h];
                    let (wg, wu) = &w13[e];
                    let gb: Vec<f64> = (0..it).map(|j| dot(&wg[j * h..(j + 1) * h], x)).collect();
                    let ub: Vec<f64> = (0..it).map(|j| dot(&wu[j * h..(j + 1) * h], x)).collect();
                    let dgu = lora(&agu, &bgu[e], x, h, 2 * it);
                    for with in [true, false] {
                        let hv: Vec<f64> = (0..it)
                            .map(|j| {
                                let (g, u) = if with {
                                    (gb[j] + dgu[j], ub[j] + dgu[it + j])
                                } else {
                                    (gb[j], ub[j])
                                };
                                g / (1.0 + (-g).exp()) * u
                            })
                            .collect();
                        let mut y: Vec<f64> = (0..h)
                            .map(|n| dot(&w2[e][n * it..(n + 1) * it], &hv))
                            .collect();
                        if with {
                            for (yy, d) in y.iter_mut().zip(lora(&ad[e], &bd[e], &hv, it, h)) {
                                *yy += d;
                            }
                            ref_a.extend(y);
                        } else {
                            ref_b.extend(y);
                        }
                    }
                }
                let ca = cos64(y_a, &ref_a);
                let cb = cos64(y_b, &ref_b);
                let dg: Vec<f64> = y_a.iter().zip(y_b).map(|(a, b)| a - b).collect();
                let dr: Vec<f64> = ref_a.iter().zip(&ref_b).map(|(a, b)| a - b).collect();
                let cd = cos64(&dg, &dr);
                let rel = (dot(&dr, &dr) / dot(&ref_b, &ref_b)).sqrt();
                println!(
                    "qwen4 routed-expert LoRA {mode:?} M={m}: y cos vs fp32 ref {ca:.7} (base {cb:.7}), \
                     LoRA delta cos {cd:.7} (|delta| / |y| {rel:.3})"
                );
                // W4A4: FP4 activations alone put the base expert output at cos ~0.986
                let tol = if matches!(mode, ExpertMode::W4A16) {
                    0.9999
                } else {
                    0.98
                };
                assert!(
                    ca >= tol && cd >= tol,
                    "{mode:?} M={m}: cos {ca} / delta {cd}"
                );
            }
        }
    }
    /// Greedy tokens and per-step logits bits.
    type Trace = (Vec<u32>, Vec<Vec<u32>>);

    const LANE_STEPS: usize = 10;

    fn solo_trace(dir: &std::path::Path, specs: &[LoraAdapterSpec], name: Option<&str>) -> Option<Trace> {
        let mut e = engine(dir, false)?;
        e.set_full_prefill_logits(false);
        e.load_lora_adapters(specs, false).unwrap();
        e.select_lora(name).unwrap();
        e.reset_caches().unwrap();
        let mut t = e.prefill(&prompt()).unwrap();
        let (mut toks, mut logits) = (vec![t], vec![bits(e.logits())]);
        for _ in 0..LANE_STEPS {
            t = e.decode_step(t).unwrap();
            toks.push(t);
            logits.push(bits(e.logits()));
        }
        Some((toks, logits))
    }

    #[test]
    fn prefill_budget_standalone_merge_peak() {
        check_startup_thresholds(false);
    }

    #[test]
    fn prefill_budget_paged_fp8_adapter_peaks() {
        check_startup_thresholds(true);
    }

    fn check_startup_thresholds(paged: bool) {
        use crate::qwen4_engine::Qwen4Startup;
        use bare_runtime::mem_guard::MemoryGuardConfig;

        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dir) = synthetic() else { return };
        let dev = bare_cuda::CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let open = MemoryGuard::new(Default::default());
        let w = CudaQwen4Backend::load_weights(&dir, &ctx, true, &open).unwrap();
        let (adapter, _) = adapters(&w.config);
        let specs = std::slice::from_ref(&adapter);
        let draft_dir = dir.join("Dflash2");
        let cfg = DFlash2Config::from_dir(&draft_dir).unwrap();
        let context = 4097;
        let lanes = if paged { 4 } else { 1 };
        let mode = ExpertMode::W4A4;
        let tap_layers = if paged { cfg.target_layer_ids.clone() } else { vec![] };
        let page = paged.then_some(256);
        // Independent fixture geometry: 17 pages, two QSA and four DeltaNet
        // layers, one PLE layer and a committed FP32 vocabulary row.
        let pool = 17 * 256 * 2 * 2048 + 17 * 4;
        let state = 2 * (1025 + 16) * 256 + 4 * (3 * 8192 * 2 + 32 * 128 * 128 * 4)
            + 8 + 9 * 8192 * 2 + 8192 * 4;
        let taps = if paged { 4097 * 5 * 2048 * 2 } else { 16 };
        // Adapter "a": the rank-16 lm_head has the largest BF16 A/B pair.
        let stage = (2048 + 8192) * 16 * 2;
        for merge in [false, true] {
            let startup = Qwen4Startup {
                drafter: paged.then_some((draft_dir.as_path(), &cfg)),
                shortlist: None, lora: specs, merge,
            };
            for width in [512, 1024, 2048, 4096] {
                // from_plan checks backend_bytes against the actual CUDA allocations.
                let plan = CudaQwen4Backend::plan_prefill(
                    &w, context, mode, &open, paged, width, 1, LaneReservations::default(),
                ).unwrap();
                let mut be = CudaQwen4Backend::from_plan(
                    Arc::clone(&w), CudaContext::primary(&dev).unwrap(), &open, &plan,
                ).unwrap();
                be.load_lora(specs, merge).unwrap();
                let bank = be.net.lora.as_ref().unwrap().resident_bytes()
                    + be.net.delta_gu.as_ref().map_or(0, DeviceBuffer::len_bytes);
                let peak = if paged {
                    let engine = Qwen4Engine::from_backend(
                        w.config.clone(), Box::new(be), context, tap_layers.clone(), Qwen4TapMode::default(),
                    ).unwrap();
                    let draft = DFlash2Engine::load(&draft_dir, &engine, &open, context).unwrap();
                    lanes * (pool + state + plan.backend_bytes + bank + taps
                        + draft.resident_bytes_without_head())
                        - (lanes - 1) * draft.shared_weight_bytes()
                } else {
                    plan.backend_bytes + taps + if merge { stage.max(bank) } else { bank }
                };
                let exact = w.total_gpu_bytes() + peak as u64;
                for (cap, want) in [(exact, Some(width)), (exact - 1, (width > 512).then_some(width / 2))] {
                    let guard = MemoryGuard::new(MemoryGuardConfig {
                        max_mem_bytes: Some(cap), os_reserve_bytes: Some(0),
                    });
                    let reserve = startup.reservations(&w.config, context, true, tap_layers.len(), page).unwrap();
                    let result = CudaQwen4Backend::plan_prefill(
                        &w, context, mode, &guard, paged, 4096, lanes, reserve,
                    ).map(|p| p.rows);
                    assert_eq!(result.as_ref().ok().copied(), want,
                        "paged={paged} merge={merge} cap={cap} width={width}: {result:?}");
                    if want.is_none() {
                        assert!(result.unwrap_err().contains("minimum 512"));
                    }
                }
            }
        }
    }

    #[test]
    fn qwen4_prefill_budget_retains_both_drafter_arenas() {
        let Some(dir) = synthetic() else { return };
        let dir = dir.join("Dflash2");
        let cfg = DFlash2Config::from_dir(&dir).unwrap();
        let bytes = |fp8, shortlist| cfg.qwen4_device_bytes(&dir, 4096, 8192, fp8, shortlist).unwrap();
        let bf16 = bytes(false, 0);
        assert!(bf16 > std::fs::metadata(dir.join("model.safetensors")).unwrap().len() as usize);
        assert!(bytes(true, 0) > bf16 + 40 * 1024 * 1024);
        assert_eq!(bytes(true, 256) - bytes(true, 0), 256 * (2048 + 8));
        assert_eq!(bytes(false, 256) - bf16, 256 * (4096 + 4));
    }

    #[test]
    fn qwen4_paged_lanes_match_solo() {
        let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dir) = synthetic() else { return };
        let cfg = Qwen4Config::from_dir(&dir).unwrap();
        let (a, b) = adapters(&cfg);
        let (c, ..) = expert_adapter(&cfg, 2, "c");
        let specs = [a, b, c];
        let names = [Some("a"), Some("b"), Some("c"), None];
        let Some(solo): Option<Vec<Trace>> =
            names.iter().map(|n| solo_trace(&dir, &specs, *n)).collect()
        else {
            return;
        };
        let guard = MemoryGuard::new(Default::default());
        let t0 = std::time::Instant::now();
        let Some(mut lanes) = load_or_skip_for_headroom(Qwen4Engine::load_paged_cuda_lanes(
            &dir,
            0,
            2,
            512,
            false,
            ExpertMode::W4A16,
            Some(&dir.join("Dflash2")),
            None,
            &specs,
            false,
            &guard,
        )) else {
            return;
        };
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(lanes.len(), 2);
        assert!(lanes[0]
            .select_lora(Some("zzz"))
            .unwrap_err()
            .starts_with("model_not_found"));
        // rounds of (lane 0 adapter, lane 1 adapter), both lanes stepping interleaved
        for (r, pair) in [[0usize, 1], [2, 3], [1, 0], [3, 2]].iter().enumerate() {
            let mut traces: Vec<Trace> = Vec::new();
            let mut next = Vec::new();
            for (lane, &ad) in lanes.iter_mut().zip(pair) {
                lane.select_lora(names[ad]).unwrap();
                lane.reset_caches().unwrap();
                let prompt = prompt();
                let mut prefilled = 0;
                let t = lane
                    .prefill_observed(&prompt, &mut |count| {
                        prefilled += count;
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(prefilled, prompt.len(), "paged CUDA lane prefill progress");
                traces.push((vec![t], vec![bits(lane.logits())]));
                next.push(t);
            }
            for _ in 0..LANE_STEPS {
                for (i, lane) in lanes.iter_mut().enumerate() {
                    next[i] = lane.decode_step(next[i]).unwrap();
                    traces[i].0.push(next[i]);
                    traces[i].1.push(bits(lane.logits()));
                }
            }
            for (i, &ad) in pair.iter().enumerate() {
                assert_eq!(
                    traces[i].0, solo[ad].0,
                    "round {r} lane {i} ({:?}): greedy tokens != solo",
                    names[ad]
                );
                assert!(
                    traces[i].1 == solo[ad].1,
                    "round {r} lane {i} ({:?}): logits != solo (bitwise)",
                    names[ad]
                );
            }
            for lane in lanes.iter_mut() {
                lane.release().unwrap();
            }
        }
        assert_ne!(solo[0].1, solo[1].1);
        assert_ne!(solo[2].1, solo[3].1);
        // the last lane releases the context, the shared weights and the page pool
        while let Some(lane) = lanes.pop() {
            drop(lane);
        }
        println!(
            "qwen4 paged lanes: 2 shared-weight lanes (loaded in {load_ms:.0} ms) x adapters a / b / c (routed experts) / base, \
             interleaved, == solo engines bit-for-bit ({} greedy tokens each)",
            LANE_STEPS + 1
        );
    }
}
