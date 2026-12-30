use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Shared paged global-KV pool + multi-lane batched decode (lives here because the
/// crate root is owned elsewhere). Reachable as `bare_model::engine::paged_batch` when
/// `engine` is public, else via crate paths.
#[path = "paged_batch.rs"]
pub mod paged_batch;
use std::time::Instant;

use bare_cuda::fp8_kernels::{Fp8DenseKernels, GemmSegsFp8Desc};
use bare_cuda::kernels::{
    AttnResNormTargets, AttnResSources, ClipDesc, ConvCommitEntry, GemmSegsDesc, InklingKernels, KvPtrs, SconvDesc,
    AttnLaneDesc, ClipLaneDesc, KvWriteLaneDesc, ACC_EMITTED, ACC_HIT_STOP, ACC_INTS, ACC_N_COMMIT, ACC_N_EMIT,
    ACC_PATH, TREE_META_INTS,
};
use bare_cuda::lora_kernels::{LoraOut, MoeOut};
use bare_cuda::{CudaContext, CudaGraphExec, CudaStream, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::comm::Communicator;
use bare_runtime::mem_guard::{MemoryGuard, MemoryProfile, GIB};

use crate::kv_slab::align_up_granule;
use crate::qwen4_batch::BudgetedKvSlabs;
use bare_cuda::vmm::{
    current_device_ordinal, vmm_disabled_by_env, vmm_shrink_enabled_by_env, VmmBackingMode,
    VmmSlabStats,
};
use bare_runtime::mem_guard::HostMemInfo;
use bare_runtime::vmm_budget::{plan_vmm_startup, VmmBudgetPolicy, VmmBudgetTracker};

use crate::config::InklingModelConfig;
use crate::gpu_weights::{
    GpuAttnNorm, GpuExperts, GpuFp8DenseStore, GpuSconv, GpuWeightStore,
};
use crate::lora::{
    AdapterFingerprint, LoraAdapterInfo, LoraAdapterSpec, LoraBank, LoraHookDesc, LoraHookRegistry,
    LoraMergeTarget, LoraMoeHookDesc, BASE_ADAPTER_FP,
};
use crate::safetensors::SafetensorsArchive;
use crate::weights::InklingTextWeights;

// LoRA hook slots of one Inkling layer (`InklingEngine::lora_ids`).
const LORA_Q: usize = 0;
const LORA_K: usize = 1;
const LORA_V: usize = 2;
const LORA_R: usize = 3;
const LORA_GATE: usize = 4;
const LORA_SINK: usize = 5;
const LORA_K_DYN: usize = 6;
const LORA_V_DYN: usize = 7;
const LORA_O: usize = 8;
const LORA_ROUTER: usize = 9;
const LORA_HOOKS: usize = 10;
const LORA_NONE: usize = usize::MAX;
/// Fingerprint of a resident prefix computed under more than one adapter.
const LORA_MIXED_FP: AdapterFingerprint = [0xFF; 16];

/// Largest speculative verify batch (K + 1 for K <= 7). Verify CUDA graphs, logits rows
/// and argmax ids are sized for this.
pub const MAX_VERIFY_B: usize = 8;
/// Hidden-state taps exported per token for the speculative drafters
/// (`taps_bf16` is `[row][NUM_TAP_LAYERS][hidden]`).
pub const NUM_TAP_LAYERS: usize = 4;
/// Largest batched-prefill chunk. The engine sizes its per-token scratch, taps and local
/// sliding-window KV rings for this many rows when the memory budget allows it (see
/// `InklingEngine::new`), else for DEFAULT_PREFILL_B.
pub const MAX_PREFILL_B: usize = 4096;
/// Largest outer prefill chunk for the Qwen4 target. Qwen4 sizes its CUDA scratch, token
/// upload and drafter taps separately from the Inkling engines, so growing this to 8192
/// leaves the other models' `MAX_PREFILL_B`-based `MemoryGuard` budgets unchanged.
pub const QWEN4_MAX_PREFILL_B: usize = 8192;
/// Batched-prefill chunk on tight memory budgets (the 64 GB profile, or too little headroom).
pub const DEFAULT_PREFILL_B: usize = 2048;
/// Unified memory the 4096-row prefill arena must leave free (FP8 dense weights, drafter,
/// vision tower and CUDA graphs are allocated after the engine arena).
const LARGE_PREFILL_RESERVE: u64 = 16 * GIB;
/// Largest chunk of the CUDA-core batched-prefill path (`--exact-prefill`, or attention
/// shapes the tensor-core kernels do not cover). Scratch only that path uses (the
/// [m][heads][rel_extent] relative-bias tensor and split-K attention partials) is sized
/// for this, and prefill chunks are capped to it whenever that path runs.
pub const MAX_EXACT_PREFILL_B: usize = 1024;

/// Which rows of a forward batch run through the LM head.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LmHead {
    /// Every row (speculative verify): logits rows 0..M, argmax ids 0..M.
    AllRows,
    /// Only the last row (final prefill chunk): logits row 0, argmax id 0.
    LastRow,
    /// None (non-final prefill chunks): only hidden states, KV and taps are produced.
    Skip,
}

/// A stored conversation for the prefix cache: KV caches, sliding-window rings and short
/// conv states laid out exactly like the live engine state, plus its token history.
/// Switched with the live state by `InklingEngine::swap_state` (contents are exchanged,
/// so CUDA graphs that captured the live buffers stay valid).
pub struct EngineSnapshot {
    _arena: UnifiedArena,
    k_caches: Vec<u64>,
    v_caches: Vec<u64>,
    k_conv_caches: Vec<u64>,
    v_conv_caches: Vec<u64>,
    attn_conv_caches: Vec<u64>,
    mlp_conv_caches: Vec<u64>,
    pos: usize,
    resident_tokens: Vec<u32>,
    resident_multimodal: bool,
    /// LoRA adapter the stored KV was computed under.
    lora_fp: AdapterFingerprint,
}

impl EngineSnapshot {
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Prompt tokens this stored conversation could skip (same rule as the live engine).
    pub fn prefix_reuse_len(&self, prompt_ids: &[u32], has_visual: bool) -> usize {
        compute_prefix_reuse_len(&self.resident_tokens, self.resident_multimodal, self.pos, prompt_ids, has_visual)
    }
}

/// One sequence of a batched multi-sequence forward (see `paged_batch`): its rows in the
/// block and its own position, KV (sliding-window rings; global layers paged when
/// `paged[i]`, with `k_caches[i]` / `v_caches[i]` the pool bases) and conv state.
#[derive(Clone, Debug)]
pub(crate) struct LaneView {
    pub(crate) row0: usize,
    pub(crate) rows: usize,
    pub(crate) base_pos_ptr: u64,
    pub(crate) k_caches: Vec<u64>,
    pub(crate) v_caches: Vec<u64>,
    pub(crate) kv_caps: Vec<usize>,
    pub(crate) paged: Vec<bool>,
    pub(crate) page_table: u64,
    /// k, v, attention-output and MLP-output conv states per effective layer.
    pub(crate) conv: [Vec<u64>; 4],
    /// Their per-row save slots (MAX_VERIFY_B each).
    pub(crate) saved: [Vec<u64>; 4],
}

/// A lane's pointers for one effective layer.
#[derive(Clone, Copy)]
struct LaneLayer {
    row0: usize,
    rows: usize,
    base_pos: u64,
    k_cache: u64,
    v_cache: u64,
    cap: usize,
    page_table: u64,
    kc: u64,
    vc: u64,
    ac: u64,
    mc: u64,
    skc: u64,
    svc: u64,
    sac: u64,
    smc: u64,
    tree: u64,
}

/// Result of `InklingEngine::verify_accept_commit`.
#[derive(Debug, Clone, PartialEq)]
pub struct AcceptOutcome {
    /// Accepted node indices (root path, starting at 0); its length is the commit.
    pub path: Vec<usize>,
    /// Tokens the step emits (the target's argmax along the path).
    pub emitted: Vec<u32>,
    /// Stopped at eos or the budget.
    pub hit_stop: bool,
    /// taps_bf16 [row][4][hidden]; rows 0..path.len() are the committed tokens'.
    pub taps: u64,
}

pub struct GenOutput {
    pub token_ids: Vec<u32>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
}

pub struct InklingEngine {
    prefill_counter: Option<Arc<AtomicU64>>,
    stream: CudaStream,
    kernels: InklingKernels,
    cfg: InklingModelConfig,
    weights: GpuWeightStore,
    fp8_kernels: Option<Fp8DenseKernels>,
    fp8_dense: Option<GpuFp8DenseStore>,
    comm: Arc<dyn Communicator>,

    _arena: UnifiedArena,
    step_args: DeviceBuffer, // [tok_id: i32, pos: i32]
    batch_tok_ids: DeviceBuffer, // [8] i32
    batch_base_pos: DeviceBuffer, // [1] i32
    batch_argmax_ids: DeviceBuffer, // [8] i32
    unique_experts_counter: DeviceBuffer,
    decode_graph: Option<CudaGraphExec>,
    verify_graphs: [Option<CudaGraphExec>; 9],
    /// Token-tree verify graphs (read `tree_meta`), by node count.
    tree_graphs: [Option<CudaGraphExec>; 9],
    tree_meta: DeviceBuffer,  // [TREE_META_INTS] i32
    tree_moves: DeviceBuffer, // [8][2] i32 (src row, dst row)
    kv_ptrs: DeviceBuffer,    // KvPtrs
    /// Device-resident acceptance: params [eos, budget, m] and the ACC_* state.
    accept_params: DeviceBuffer,
    accept_state: DeviceBuffer,
    /// ConvCommitEntry per (layer, conv state) for `conv_commit_dev`.
    conv_commit_table: DeviceBuffer,
    /// Verify + accept + commit graphs: [0] chain, [1] tree, by node count.
    fused_graphs: [Vec<Option<CudaGraphExec>>; 2],
    /// Lanes of the batched multi-sequence forward being enqueued (None: own state).
    lanes: Option<Vec<LaneView>>,
    /// Descriptor tables of a multi-lane forward being captured: (host base, device base,
    /// capacity, used) of a host-visible buffer owned by the captured graph.
    lane_desc: std::cell::Cell<(u64, u64, usize, usize)>,
    /// Device `[rows] u32` per-row adapter-slot table (`0` = base, `1..=K` = adapter `idx + 1`)
    /// bound during multi-lane `InklingBatchEngine` forward/graph capture (`0` = single-slot mode).
    pub(crate) batch_lora_rows_ptr: std::cell::Cell<u64>,
    /// Parents of the last verified tree (empty after a chain commit).
    last_tree_parents: Vec<i32>,
    pub graph_capture_ms: f64,

    k_caches: Vec<u64>,
    v_caches: Vec<u64>,
    k_conv_caches: Vec<u64>,
    v_conv_caches: Vec<u64>,
    attn_conv_caches: Vec<u64>,
    mlp_conv_caches: Vec<u64>,

    // Saved conv states per layer for [8] verify tokens (for O(1) rollback)
    saved_k_conv: Vec<u64>,
    saved_v_conv: Vec<u64>,
    saved_attn_conv: Vec<u64>,
    saved_mlp_conv: Vec<u64>,

    taps_bf16: u64, // [rows, NUM_TAP_LAYERS, hidden] BF16

    block_slots: Vec<u64>,
    partial_buf: u64,
    prelude_partial_buf: u64,
    bank_slots: [u64; 2],

    attn_res_out_f32: u64,
    msg_out_f32: u64,
    ctrl_out_f32: u64,
    q_src_bf16: u64,
    k_src_bf16: u64,
    v_src_bf16: u64,
    q_bf16: u64,
    k_bf16: u64,
    v_bf16: u64,
    r_bf16: u64,
    gate_bf16: u64,
    sinks_bf16: u64,
    k_dyn_bf16: u64,
    v_dyn_bf16: u64,
    k_conv_bf16: u64,
    v_conv_bf16: u64,
    rel_bias_bf16: u64,
    attn_out_f32: u64,
    lse_f32: u64,
    attn_part_out_f32: u64,
    attn_part_m_f32: u64,
    attn_part_l_f32: u64,
    gated_bf16: u64,
    attn_proj_bf16: u64,
    attn_sconv_bf16: u64,
    mlp_in_bf16: u64,
    router_logits_f32: u64,
    topk_ids_i32: u64,
    topk_weights_f32: u64,
    moe_act_bf16: u64,
    moe_w2_part_f32: u64,
    moe_tok_perm_i32: u64,
    moe_unique_e: u64,
    moe_group_counts: u64,
    moe_group_slots: u64,
    moe_num_unique: u64,
    moe_sorted_slots: u64,
    moe_work: u64,
    // Native block-scaled MoE prefill: quantized activations (NVFP4 sizes cover MXFP8's
    // e4m3 payload: [rows][k] bytes; scales [rows][k/16]; per-row f32 unit).
    moe_xq: u64,
    moe_xs: u64,
    moe_xunit: u64,
    moe_aq: u64,
    moe_as: u64,
    moe_aunit: u64,
    ctrl_concat_bf16: u64,
    ctrl_latent_bf16: u64,
    mlp_proj_bf16: u64,
    mlp_sconv_bf16: u64,
    final_hidden_bf16: u64,
    logits_host: DeviceBuffer,
    logits_f32: u64,

    pos: usize,
    max_seq_len: usize,
    kv_caps: Vec<usize>,
    resident_tokens: Vec<u32>,
    resident_multimodal: bool,
    prefill_chunk: usize,
    /// Rows the per-batch scratch was sized for (MAX_PREFILL_B or DEFAULT_PREFILL_B).
    max_prefill_b: usize,
    /// Bytes of the engine's device arena (conv state and per-batch scratch).
    arena_bytes: usize,
    prefill_logits_row: usize,
    /// Logits row of the last `BareModelEngine` call (None = prefill logits).
    trait_logits_row: Option<usize>,
    /// CUDA graphs captured by this engine (decode, verify, tree, fused).
    graph_captures: usize,
    /// LoRA adapters (dropped after every graph above, before the context).
    lora: Option<LoraBank>,
    /// Registry hook id per layer and `LORA_*` slot (`LORA_NONE`: not adaptable).
    lora_ids: Vec<[usize; LORA_HOOKS]>,
    lora_unembed: usize,
    /// Routed-expert LoRA hook ids `[gate, up, down]` per layer.
    lora_moe_ids: Vec<[usize; 3]>,
    /// `[rows * 8, 2 inter]` BF16 routed-expert pre-activation deltas (gate | up).
    lora_moe_dgu: Option<DeviceBuffer>,
    /// Adapter the resident KV prefix was computed under (`LORA_MIXED_FP`: several).
    resident_lora_fp: AdapterFingerprint,
    kv: ContiguousKv,
    ctx: CudaContext,
}

/// Capture headroom before uploading weights so they are counted exactly once.
pub(crate) struct KvStartup {
    host: HostMemInfo,
    active: bool,
}

impl KvStartup {
    pub(crate) fn probe(guard: &MemoryGuard) -> Result<Self, String> {
        let active = if vmm_disabled_by_env() {
            false
        } else {
            current_device_ordinal()
                .and_then(bare_cuda::CudaDevice::get)
                .and_then(|d| d.supports_vmm())
                .map_err(|e| e.to_string())?
        };
        Ok(Self {
            host: guard.check_headroom(0).map_err(|e| e.to_string())?,
            active,
        })
    }

    fn validate(&self, guard: &MemoryGuard, fixed: usize, total: usize) -> Result<(), String> {
        if self.active {
            let plan = plan_vmm_startup(guard, &self.host, fixed as u64, 0, total as u64)
                .map_err(|e| e.to_string())?;
            if let (true, Some(warning)) = (plan.oversubscribed_virtual, plan.warnings.last()) {
                eprintln!("{warning}");
            }
        } else {
            let eager = fixed.checked_add(total).ok_or("eager KV size overflow")?;
            guard
                .compute_budget_from_info(&self.host, eager as u64)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn qwen3_moe_and_inkling2_v2_startup_limits() {
    let guard = MemoryGuard::new(bare_runtime::mem_guard::MemoryGuardConfig {
        max_mem_bytes: Some(1024),
        os_reserve_bytes: Some(0),
    });
    let mut startup = KvStartup {
        host: HostMemInfo {
            mem_total_bytes: 4096,
            mem_available_bytes: 2048,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        },
        active: true,
    };
    assert!(startup.validate(&guard, 512, 2048).is_ok());
    assert!(startup.validate(&guard, 1025, 1).is_err());
    startup.active = false;
    assert!(startup.validate(&guard, 512, 512).is_ok());
    assert!(startup.validate(&guard, 512, 513).is_err());
}

#[cfg(test)]
#[test]
fn inkling2_v2_kv_watermark_resets_after_shrink_and_recommits() {
    // A global layer, and a ring that is fully backed before it.
    let (row, capacity, granule) = (8, 48, 64);
    let maxima = [384, 384, 128, 128];
    let rows = |committed: &[usize]| backed_rows(&maxima, row, capacity, |i| committed[i]);
    let grown = kv_targets(&maxima, row, 17, granule).unwrap();
    assert_eq!(grown, [192, 192, 128, 128]);
    assert_eq!(rows(&grown), 24);
    assert_eq!(rows(&maxima), capacity);

    // Released planes back no rows, not even full rings, so the next token commits again.
    assert_eq!(rows(&[0; 4]), 0);
    assert_eq!(kv_targets(&maxima, row, 1, granule).unwrap(), [64; 4]);
    assert_eq!(rows(&[64; 4]), 8);
    // A shrink that failed after the first plane leaves nothing usable either.
    assert_eq!(rows(&[0, 192, 128, 128]), 0);
}

/// K and V are adjacent entries for each effective layer. The pool and live
/// prefix share one physical ceiling, even when both hold a copy of the prompt.
pub(crate) struct ContiguousKv {
    slabs: BudgetedKvSlabs,
    budget: Arc<VmmBudgetTracker>,
    row: usize,
    capacity: usize,
    backed_rows: usize,
}

pub(crate) fn kv_targets(
    maxima: &[usize],
    row: usize,
    tokens: usize,
    granule: usize,
) -> Result<Vec<usize>, String> {
    let bytes = tokens.checked_mul(row).ok_or("KV prefix overflow")?;
    let rounded = align_up_granule(bytes, granule)?;
    Ok(maxima.iter().map(|&max| rounded.min(max)).collect())
}

/// Rows that every plane can hold in its `committed(plane)` bytes. Fully backed rings
/// impose no further constraint.
pub(crate) fn backed_rows(
    maxima: &[usize],
    row: usize,
    capacity: usize,
    committed: impl Fn(usize) -> usize,
) -> usize {
    maxima
        .iter()
        .enumerate()
        .filter_map(|(i, &max)| {
            let bytes = committed(i);
            (bytes < max).then_some(bytes / row)
        })
        .min()
        .unwrap_or(capacity)
}

pub(crate) fn reset_bytes(committed: usize, max: usize) -> usize {
    committed.min(max)
}

impl ContiguousKv {
    pub(crate) fn new(
        startup: KvStartup,
        guard: &MemoryGuard,
        fixed: usize,
        caps: &[usize],
        row: usize,
        capacity: usize,
    ) -> Result<Self, String> {
        if row == 0 || capacity == 0 || caps.is_empty() || caps.iter().any(|&cap| cap == 0 || cap > capacity)
        {
            return Err("invalid KV dimensions".into());
        }
        let mut maxima = Vec::with_capacity(2 * caps.len());
        let mut total = 0usize;
        for &cap in caps {
            let bytes = cap.checked_mul(row).ok_or("KV plane overflow")?;
            total = total
                .checked_add(bytes)
                .and_then(|n| n.checked_add(bytes))
                .ok_or("KV size overflow")?;
            maxima.extend([bytes, bytes]);
        }
        startup.validate(guard, fixed, total)?;
        let policy = VmmBudgetPolicy::from_guard_config(guard.config(), fixed as u64);
        let budget = Arc::new(VmmBudgetTracker::new(policy).map_err(|e| e.to_string())?);
        let slabs = BudgetedKvSlabs::new(maxima, Arc::clone(&budget))?;
        if (slabs.mode() == VmmBackingMode::Vmm) != startup.active {
            return Err("KV backing mode changed during startup".into());
        }
        Ok(Self {
            slabs,
            budget,
            row,
            capacity,
            backed_rows: 0,
        })
    }

    pub(crate) fn pointers(&self) -> (Vec<u64>, Vec<u64>) {
        (0..self.slabs.len())
            .step_by(2)
            .map(|i| (self.slabs.ptr(i).unwrap(), self.slabs.ptr(i + 1).unwrap()))
            .unzip()
    }

    pub(crate) fn stats(&self) -> VmmSlabStats {
        self.slabs.stats()
    }

    /// Denied VMM commits charged to this KV budget.
    pub(crate) fn vmm_denied_total(&self) -> u64 {
        crate::kv_slab::vmm_denied_count(Some(self.budget.as_ref()))
    }

    pub(crate) fn ensure(&mut self, tokens: usize, stream: &CudaStream) -> Result<(), String> {
        if tokens > self.capacity {
            return Err("KV prefix exceeds context capacity".into());
        }
        if tokens <= self.backed_rows {
            return Ok(());
        }
        let targets = kv_targets(
            self.slabs.max_bytes(),
            self.row,
            tokens,
            self.slabs.granularity().unwrap(),
        )?;
        self.slabs.ensure_each(&targets, stream)?;
        self.update_backed_rows();
        Ok(())
    }

    fn update_backed_rows(&mut self) {
        self.backed_rows = backed_rows(self.slabs.max_bytes(), self.row, self.capacity, |i| {
            self.slabs.committed(i)
        });
    }

    pub(crate) fn mode(&self) -> VmmBackingMode {
        self.slabs.mode()
    }

    /// Releases all backing memory once `stream`, the only one with work on the planes, has
    /// finished. The addresses stay reserved, and eager planes keep their memory. Returns the
    /// bytes released.
    pub(crate) fn shrink_all(&mut self, stream: &CudaStream) -> Result<usize, String> {
        if self.mode() != VmmBackingMode::Vmm {
            return Ok(0);
        }
        let result = self.slabs.shrink_each(&vec![0; self.slabs.len()], stream);
        // Also after an error, which can leave some planes without memory.
        self.update_backed_rows();
        result
    }

    pub(crate) fn clear(&self, stream: &CudaStream) -> Result<(), String> {
        for (i, &max) in self.slabs.max_bytes().iter().enumerate() {
            let n = reset_bytes(self.slabs.committed(i), max);
            if n != 0 {
                let ptr = self.slabs.ptr(i).unwrap();
                bare_cuda::check(
                    unsafe { bare_cuda::ffi::cuMemsetD8Async(ptr, 0, n, stream.raw()) },
                    "cuMemsetD8Async",
                )
                .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }
}

impl InklingEngine {
    /// Device arena layout for batched-prefill chunks of up to `max_b` rows: the KV
    /// capacity of every effective layer and the arena size (conv state and scratch).
    fn arena_plan(tc: &crate::config::TextConfig, max_seq_len: usize, max_b: usize) -> (Vec<usize>, usize) {
        let eff_layers = tc.effective_num_layers();
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let mut kv_caps = Vec::with_capacity(eff_layers);
        for eff in 0..eff_layers {
            let (phys, _) = tc.effective_to_physical(eff);
            // Local ring buffers hold the window plus max_b - 1 slots: a batch
            // writes all M <= max_b rows' KV before attention, and with
            // cap == window the newest rows would evict the oldest in-window KV that
            // earlier rows of the same batch still read (a lookahead leak that also made
            // outputs depend on M).
            let cap = if tc.is_local_layer(phys) {
                (tc.sliding_window_size + max_b - 1).min(max_seq_len).max(1)
            } else {
                max_seq_len
            };
            kv_caps.push(cap);
        }
        let conv_kv_per_layer = 3 * kv_dim * 2;
        let conv_h_per_layer = 3 * h * 2;
        // Per-token conv save slots serve speculative rollback only (M <= MAX_VERIFY_B);
        // batched prefill writes its final conv state in place.
        let total_conv = eff_layers * (1 + MAX_VERIFY_B) * (2 * conv_kv_per_layer + 2 * conv_h_per_layer);
        // Per-batch scratch, mirroring the allocations below (plus alignment slack).
        let (heads, kv_heads) = (tc.num_attention_heads, tc.num_key_value_heads);
        let topk = tc.num_experts_per_tok;
        let per_row_bytes = (16 + 3 + 3 + 4 + 2) * h * 2          // block/bank/partial/q,k,v src/proj bufs
            + 9 * h * 4                                              // attn_res/msg/ctrl f32 (3 each)
            + (2 * q_dim + r_dim) * 2 + q_dim * 2 + q_dim * 4        // q, gate, r, gated, attn_out
            + 4 * kv_dim * 2                                         // k, v, k_conv, v_conv
            + heads * 2 + 2 * kv_heads * tc.sconv_kernel_size * 2   // sinks, dyn weights
            + heads * 4                                              // lse
            + tc.n_routed_experts * 4 + 2 * topk * 4                 // router logits, top-k
            + topk * (tc.intermediate_size * 2 + 4)                  // moe act, perm
            + 2 * h * 2 + tc.loop_config.gate_rank * 2               // controller concat/latent
            + NUM_TAP_LAYERS * h * 2                                 // taps
            + h + h / 16 + 4                                         // native MoE: quantized input
            + topk * (tc.intermediate_size + tc.intermediate_size / 16 + 4); // and activation
        let moe_groups = Self::moe_max_groups_for(tc.n_routed_experts, max_b);
        // CUDA-core-only scratch (relative-bias tensor, split-K m / l) is sized for
        // MAX_EXACT_PREFILL_B rows; the split-K output partials share one buffer with the
        // MoE W2 partials (never live at the same time).
        const EXACT_B: usize = MAX_EXACT_PREFILL_B;
        let split_out_bytes = EXACT_B * heads * 12 * tc.head_dim * 4;
        let w2_part_bytes = max_b * topk * h * 4;
        let scratch_est = max_b * per_row_bytes
            + EXACT_B * (heads * tc.rel_extent * 2 + 2 * heads * 12 * 4)
            + split_out_bytes.max(w2_part_bytes)
            + moe_groups * 10 * 4
            + max_b * topk * 4
            + InklingKernels::moe_mma_max_work(tc.n_routed_experts, max_b) * 16
            + MAX_VERIFY_B * tc.vocab_size * 4
            + 256 * DEFAULT_ARENA_ALIGN
            + 16 * 1024 * 1024;
        let arena_bytes = total_conv + scratch_est + 4 * 1024 * 1024;
        (kv_caps, arena_bytes)
    }

    pub fn new(
        ctx: CudaContext,
        archive: &SafetensorsArchive,
        text_weights: &InklingTextWeights<'_>,
        cfg: InklingModelConfig,
        guard: &MemoryGuard,
        comm: Arc<dyn Communicator>,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(|e| e.to_string())?;
        let stream = CudaStream::new().map_err(|e| e.to_string())?;
        let kernels = InklingKernels::load().map_err(|e| e.to_string())?;
        let startup = KvStartup::probe(guard)?;

        let tc = &cfg.text_config;
        let eff_layers = tc.effective_num_layers();
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;

        // Per-token scratch is sized for the largest batched-prefill chunk: MAX_PREFILL_B
        // rows when the memory budget (after --max-mem-gb) is the 128 GB profile and keeps
        // LARGE_PREFILL_RESERVE free beyond the larger arena, else DEFAULT_PREFILL_B. Larger
        // chunks stream the MoE / dense weights fewer times per prompt; per-row results do
        // not depend on the chunk size.
        let (large_caps, large_bytes) = Self::arena_plan(tc, max_seq_len, MAX_PREFILL_B);
        let large_kv = if startup.active { 0 } else {
            large_caps.iter().try_fold(0u64, |sum, &cap| {
                sum.checked_add((cap as u64).checked_mul(4 * kv_dim as u64)?)
            }).ok_or("KV size overflow")?
        };
        let large_ok = guard.compute_budget_from_info(&startup.host, text_weights.total_bytes as u64).is_ok_and(|b| {
            b.profile == MemoryProfile::Spark128GB && large_bytes as u64 + LARGE_PREFILL_RESERVE <= b.kv_arena_bytes.saturating_sub(large_kv)
        });
        let (max_b, kv_caps, arena_bytes) = if large_ok {
            (MAX_PREFILL_B, large_caps, large_bytes)
        } else {
            let (caps, bytes) = Self::arena_plan(tc, max_seq_len, DEFAULT_PREFILL_B);
            (DEFAULT_PREFILL_B, caps, bytes)
        };
        let conv_kv_per_layer = 3 * kv_dim * 2;
        let conv_h_per_layer = 3 * h * 2;
        const EXACT_B: usize = MAX_EXACT_PREFILL_B;
        let heads = tc.num_attention_heads;
        let topk = tc.num_experts_per_tok;
        let split_out_bytes = EXACT_B * heads * 12 * tc.head_dim * 4;
        let w2_part_bytes = max_b * topk * h * 4;

        // Managed logits, graph inputs and commit tables live outside the arena.
        let managed = 4 * (MAX_VERIFY_B * tc.vocab_size + max_b + 3 * MAX_VERIFY_B
            + TREE_META_INTS + ACC_INTS + 8)
            + std::mem::size_of::<KvPtrs>() + 4 * eff_layers * std::mem::size_of::<ConvCommitEntry>();
        let fixed = text_weights.total_bytes.checked_add(arena_bytes)
            .and_then(|n| n.checked_add(managed)).ok_or("fixed size overflow")?;
        let weights = GpuWeightStore::load(archive, text_weights, &cfg, guard, &stream)?;
        let kv = ContiguousKv::new(startup, guard, fixed, &kv_caps, kv_dim * 2, max_seq_len)?;
        let (k_caches, v_caches) = kv.pointers();
        let mut arena =
            UnifiedArena::allocate_device(arena_bytes, guard).map_err(|e| e.to_string())?;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            let s = arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            Ok(s.device_ptr)
        };

        let mut k_conv_caches = Vec::with_capacity(eff_layers);
        let mut v_conv_caches = Vec::with_capacity(eff_layers);
        let mut attn_conv_caches = Vec::with_capacity(eff_layers);
        let mut mlp_conv_caches = Vec::with_capacity(eff_layers);
        let mut saved_k_conv = Vec::with_capacity(eff_layers);
        let mut saved_v_conv = Vec::with_capacity(eff_layers);
        let mut saved_attn_conv = Vec::with_capacity(eff_layers);
        let mut saved_mlp_conv = Vec::with_capacity(eff_layers);

        for _ in &kv_caps {
            k_conv_caches.push(alloc(conv_kv_per_layer)?);
            v_conv_caches.push(alloc(conv_kv_per_layer)?);
            attn_conv_caches.push(alloc(conv_h_per_layer)?);
            mlp_conv_caches.push(alloc(conv_h_per_layer)?);
            saved_k_conv.push(alloc(MAX_VERIFY_B * conv_kv_per_layer)?);
            saved_v_conv.push(alloc(MAX_VERIFY_B * conv_kv_per_layer)?);
            saved_attn_conv.push(alloc(MAX_VERIFY_B * conv_h_per_layer)?);
            saved_mlp_conv.push(alloc(MAX_VERIFY_B * conv_h_per_layer)?);
        }

        let mut block_slots = Vec::with_capacity(16);
        for _ in 0..16 {
            block_slots.push(alloc(max_b * h * 2)?);
        }
        let partial_buf = alloc(max_b * h * 2)?;
        let prelude_partial_buf = alloc(max_b * h * 2)?;
        let bank_slots = [alloc(max_b * h * 2)?, alloc(max_b * h * 2)?];

        let attn_res_out_f32 = alloc(3 * max_b * h * 4)?;
        let msg_out_f32 = alloc(3 * max_b * h * 4)?;
        let ctrl_out_f32 = alloc(3 * max_b * h * 4)?;
        let q_src_bf16 = alloc(max_b * h * 2)?;
        let k_src_bf16 = alloc(max_b * h * 2)?;
        let v_src_bf16 = alloc(max_b * h * 2)?;
        let q_bf16 = alloc(max_b * q_dim * 2)?;
        let k_bf16 = alloc(max_b * kv_dim * 2)?;
        let v_bf16 = alloc(max_b * kv_dim * 2)?;
        let r_bf16 = alloc(max_b * r_dim * 2)?;
        let gate_bf16 = alloc(max_b * q_dim * 2)?;
        let sinks_bf16 = alloc(max_b * tc.num_attention_heads * 2)?;
        let k_dyn_bf16 = alloc(max_b * tc.num_key_value_heads * tc.sconv_kernel_size * 2)?;
        let v_dyn_bf16 = alloc(max_b * tc.num_key_value_heads * tc.sconv_kernel_size * 2)?;
        let k_conv_bf16 = alloc(max_b * kv_dim * 2)?;
        let v_conv_bf16 = alloc(max_b * kv_dim * 2)?;
        let rel_bias_bf16 = alloc(EXACT_B * tc.num_attention_heads * tc.rel_extent * 2)?;
        let attn_out_f32 = alloc(max_b * q_dim * 4)?;
        let lse_f32 = alloc(max_b * tc.num_attention_heads * 4)?;
        // Split-K attention output partials and MoE W2 partials share one buffer: within
        // a layer the attention (split-K + reduce) finishes before the MoE starts, on the
        // same stream, and nothing reads either across that boundary.
        let attn_part_out_f32 = alloc(split_out_bytes.max(w2_part_bytes))?;
        let attn_part_m_f32 = alloc(EXACT_B * tc.num_attention_heads * 12 * 4)?;
        let attn_part_l_f32 = alloc(EXACT_B * tc.num_attention_heads * 12 * 4)?;
        let gated_bf16 = alloc(max_b * q_dim * 2)?;
        let attn_proj_bf16 = alloc(max_b * h * 2)?;
        let attn_sconv_bf16 = alloc(max_b * h * 2)?;
        let mlp_in_bf16 = alloc(max_b * h * 2)?;
        let router_logits_f32 = alloc(max_b * tc.n_routed_experts * 4)?;
        let topk_ids_i32 = alloc(max_b * tc.num_experts_per_tok * 4)?;
        let topk_weights_f32 = alloc(max_b * tc.num_experts_per_tok * 4)?;
        let moe_act_bf16 = alloc(max_b * tc.num_experts_per_tok * tc.intermediate_size * 2)?;
        let moe_slots = max_b * tc.num_experts_per_tok;
        let moe_max_groups = Self::moe_max_groups_for(tc.n_routed_experts, max_b);
        let moe_w2_part_f32 = attn_part_out_f32;
        debug_assert!(moe_slots * h * 4 <= split_out_bytes.max(w2_part_bytes));
        let moe_tok_perm_i32 = alloc(moe_slots * 4)?;
        let moe_unique_e = alloc(moe_max_groups * 4)?;
        let moe_group_counts = alloc(moe_max_groups * 4)?;
        let moe_group_slots = alloc(moe_max_groups * 8 * 4)?;
        let moe_num_unique = alloc(4)?;
        let moe_sorted_slots = alloc(moe_slots * 4)?;
        let moe_work = alloc(InklingKernels::moe_mma_max_work(tc.n_routed_experts, max_b) * 16)?;
        debug_assert!(
            InklingKernels::moe_native_max_work(tc.n_routed_experts, max_b)
                <= InklingKernels::moe_mma_max_work(tc.n_routed_experts, max_b)
        );
        let moe_xq = alloc(max_b * h)?;
        let moe_xs = alloc(max_b * h / 16)?;
        let moe_xunit = alloc(max_b * 4)?;
        let moe_aq = alloc(moe_slots * tc.intermediate_size)?;
        let moe_as = alloc(moe_slots * tc.intermediate_size / 16)?;
        let moe_aunit = alloc(moe_slots * 4)?;
        let ctrl_concat_bf16 = alloc(max_b * 2 * h * 2)?;
        let ctrl_latent_bf16 = alloc(max_b * tc.loop_config.gate_rank * 2)?;
        let mlp_proj_bf16 = alloc(max_b * h * 2)?;
        let mlp_sconv_bf16 = alloc(max_b * h * 2)?;
        let final_hidden_bf16 = alloc(max_b * h * 2)?;
        // Logits stay in host-visible managed memory: the non-speculative decode
        // path reads the argmax row straight from the host.
        let logits_host =
            DeviceBuffer::alloc_managed(MAX_VERIFY_B * tc.vocab_size * 4).map_err(|e| e.to_string())?;
        let logits_f32 = logits_host.as_device_ptr();
        let taps_bf16 = alloc(max_b * NUM_TAP_LAYERS * h * 2)?;
        let step_args = DeviceBuffer::alloc_managed(8).map_err(|e| e.to_string())?;
        let batch_tok_ids = DeviceBuffer::alloc_managed(max_b * 4).map_err(|e| e.to_string())?;
        let batch_base_pos = DeviceBuffer::alloc_managed(4).map_err(|e| e.to_string())?;
        let batch_argmax_ids =
            DeviceBuffer::alloc_managed(MAX_VERIFY_B * 4).map_err(|e| e.to_string())?;
        let unique_experts_counter = DeviceBuffer::alloc_managed(4).map_err(|e| e.to_string())?;
        let tree_meta = DeviceBuffer::alloc_managed(TREE_META_INTS * 4).map_err(|e| e.to_string())?;
        let tree_moves = DeviceBuffer::alloc_managed(MAX_VERIFY_B * 2 * 4).map_err(|e| e.to_string())?;
        let kv_ptrs =
            DeviceBuffer::alloc_managed(std::mem::size_of::<KvPtrs>()).map_err(|e| e.to_string())?;
        let accept_params = DeviceBuffer::alloc_managed(16).map_err(|e| e.to_string())?;
        let accept_state = DeviceBuffer::alloc_managed(ACC_INTS * 4).map_err(|e| e.to_string())?;
        let n_eff = k_caches.len();
        let mut conv_commit_table =
            DeviceBuffer::alloc_managed(4 * n_eff * std::mem::size_of::<ConvCommitEntry>()).map_err(|e| e.to_string())?;
        unsafe {
            let t = std::slice::from_raw_parts_mut(
                conv_commit_table.as_host_slice_mut::<u8>().as_mut_ptr() as *mut ConvCommitEntry,
                4 * n_eff,
            );
            let (kv_vecs, h_vecs) = ((3 * kv_dim * 2 / 16) as i32, (3 * h * 2 / 16) as i32);
            for i in 0..n_eff {
                t[4 * i] = ConvCommitEntry { saved: saved_k_conv[i], cache: k_conv_caches[i], vecs: kv_vecs, pad: 0 };
                t[4 * i + 1] = ConvCommitEntry { saved: saved_v_conv[i], cache: v_conv_caches[i], vecs: kv_vecs, pad: 0 };
                t[4 * i + 2] = ConvCommitEntry { saved: saved_attn_conv[i], cache: attn_conv_caches[i], vecs: h_vecs, pad: 0 };
                t[4 * i + 3] = ConvCommitEntry { saved: saved_mlp_conv[i], cache: mlp_conv_caches[i], vecs: h_vecs, pad: 0 };
            }
        }

        let mut engine = Self {
            prefill_counter: None,
            ctx,
            stream,
            kernels,
            cfg,
            weights,
            fp8_kernels: None,
            fp8_dense: None,
            comm,
            _arena: arena,
            step_args,
            batch_tok_ids,
            batch_base_pos,
            batch_argmax_ids,
            unique_experts_counter,
            decode_graph: None,
            verify_graphs: [None, None, None, None, None, None, None, None, None],
            tree_graphs: [None, None, None, None, None, None, None, None, None],
            tree_meta,
            tree_moves,
            kv_ptrs,
            accept_params,
            accept_state,
            conv_commit_table,
            fused_graphs: [(0..9).map(|_| None).collect(), (0..9).map(|_| None).collect()],
            lanes: None,
            lane_desc: std::cell::Cell::new((0, 0, 0, 0)),
            batch_lora_rows_ptr: std::cell::Cell::new(0),
            last_tree_parents: Vec::new(),
            graph_capture_ms: 0.0,
            kv,
            k_caches,
            v_caches,
            k_conv_caches,
            v_conv_caches,
            attn_conv_caches,
            mlp_conv_caches,
            saved_k_conv,
            saved_v_conv,
            saved_attn_conv,
            saved_mlp_conv,
            taps_bf16,
            block_slots,
            partial_buf,
            prelude_partial_buf,
            bank_slots,
            attn_res_out_f32,
            msg_out_f32,
            ctrl_out_f32,
            q_src_bf16,
            k_src_bf16,
            v_src_bf16,
            q_bf16,
            k_bf16,
            v_bf16,
            r_bf16,
            gate_bf16,
            sinks_bf16,
            k_dyn_bf16,
            v_dyn_bf16,
            k_conv_bf16,
            v_conv_bf16,
            rel_bias_bf16,
            attn_out_f32,
            lse_f32,
            attn_part_out_f32,
            attn_part_m_f32,
            attn_part_l_f32,
            gated_bf16,
            attn_proj_bf16,
            attn_sconv_bf16,
            mlp_in_bf16,
            router_logits_f32,
            topk_ids_i32,
            topk_weights_f32,
            moe_act_bf16,
            moe_w2_part_f32,
            moe_tok_perm_i32,
            moe_unique_e,
            moe_group_counts,
            moe_group_slots,
            moe_num_unique,
            moe_sorted_slots,
            moe_work,
            moe_xq,
            moe_xs,
            moe_xunit,
            moe_aq,
            moe_as,
            moe_aunit,
            ctrl_concat_bf16,
            ctrl_latent_bf16,
            mlp_proj_bf16,
            mlp_sconv_bf16,
            final_hidden_bf16,
            logits_host,
            logits_f32,
            pos: 0,
            max_seq_len,
            kv_caps,
            resident_tokens: Vec::new(),
            resident_multimodal: false,
            prefill_chunk: MAX_PREFILL_B,
            max_prefill_b: max_b,
            arena_bytes,
            prefill_logits_row: 0,
            trait_logits_row: None,
            graph_captures: 0,
            lora: None,
            lora_ids: Vec::new(),
            lora_unembed: LORA_NONE,
            lora_moe_ids: Vec::new(),
            lora_moe_dgu: None,
            resident_lora_fp: BASE_ADAPTER_FP,
        };
        engine.reset_caches()?;
        engine.fill_kv_ptrs()?;
        Ok(engine)
    }

    pub fn load_mode(&self) -> &'static str {
        self.weights.load_mode
    }

    pub fn config(&self) -> &InklingModelConfig {
        &self.cfg
    }

    /// Number of successfully committed input tokens.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Maximum context length fixed when this engine was constructed.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    pub fn ctx(&self) -> &CudaContext {
        &self.ctx
    }

    pub fn unembed_ptr(&self) -> u64 {
        self.weights.unembed
    }

    pub fn enable_fp8_dense(&mut self, guard: &MemoryGuard) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let fp8k = Fp8DenseKernels::load().map_err(|e| e.to_string())?;
        let store = GpuFp8DenseStore::quantize_from(
            &self.weights,
            &self.cfg,
            &fp8k,
            guard,
            &self.stream,
        )?;
        self.fp8_kernels = Some(fp8k);
        self.fp8_dense = Some(store);
        // FP8 and dense weights use different fused kernels. Invalidate every graph
        // family, including fused verify/accept graphs, after replacing the store.
        self.clear_graphs();
        Ok(())
    }

    pub fn fp8_unembed(&self) -> Option<(u64, u64)> {
        self.fp8_dense
            .as_ref()
            .map(|s| (s.unembed.weight, s.unembed.scale))
    }

    pub fn fp8_kernels(&self) -> Option<&Fp8DenseKernels> {
        self.fp8_kernels.as_ref()
    }

    /// Adaptable linears of this checkpoint: every dense attention projection, the dynamic
    /// sconv weight projections, the router and the unembed (dynamic + mergeable), and the
    /// loop controllers (merge-only: they run inside the fused `controller_mix`).
    #[allow(clippy::type_complexity)]
    fn lora_registry(
        &self,
    ) -> (
        LoraHookRegistry,
        Vec<[usize; LORA_HOOKS]>,
        usize,
        Vec<[usize; 3]>,
    ) {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let dyn_rows = tc.num_key_value_heads * tc.sconv_kernel_size;
        let rank = tc.loop_config.gate_rank;
        let desc = |key: String, k: usize, n: usize, w: u64, dynamic: bool| LoraHookDesc {
            key,
            in_features: k,
            out_rows: n,
            row_offset: 0,
            ld_out: n,
            dynamic,
            merge: Some(LoraMergeTarget {
                weight: w,
                fp8_scale: 0,
                rows_total: n,
                row_offset: 0,
            }),
        };
        let mut reg = LoraHookRegistry::new();
        let mut ids = Vec::with_capacity(self.weights.layers.len());
        let mut moe_ids = Vec::with_capacity(self.weights.layers.len());
        let it = tc.intermediate_size;
        for (l, lw) in self.weights.layers.iter().enumerate() {
            let pre = format!("layers.{l}");
            let mut slots = [LORA_NONE; LORA_HOOKS];
            let mut dense = vec![
                (LORA_Q, "attn.wq_du", h, q_dim, lw.wq_du),
                (LORA_K, "attn.wk_dv", h, kv_dim, lw.wk_dv),
                (LORA_V, "attn.wv_dv", h, kv_dim, lw.wv_dv),
                (LORA_R, "attn.wr_du", h, r_dim, lw.wr_du),
                (LORA_GATE, "attn.gate_attn", h, q_dim, lw.gate_attn),
                (LORA_SINK, "attn.attn_sink_proj", h, tc.num_attention_heads, lw.attn_sink_proj),
                (LORA_O, "attn.wo_ud", q_dim, h, lw.wo_ud),
                (LORA_ROUTER, "mlp.gate", h, tc.n_routed_experts, lw.gate_weight),
            ];
            if let GpuSconv::Dynamic { weight_proj, .. } = lw.k_sconv {
                dense.push((LORA_K_DYN, "attn.k_sconv.weight_proj", h, dyn_rows, weight_proj));
            }
            if let GpuSconv::Dynamic { weight_proj, .. } = lw.v_sconv {
                dense.push((LORA_V_DYN, "attn.v_sconv.weight_proj", h, dyn_rows, weight_proj));
            }
            for (slot, name, k, n, w) in dense {
                slots[slot] = reg.add(desc(format!("{pre}.{name}"), k, n, w, true));
            }
            for (alias, name) in [
                ("self_attn.q_proj", "attn.wq_du"),
                ("self_attn.q_proj.linear", "attn.wq_du"),
                ("self_attn.k_proj", "attn.wk_dv"),
                ("self_attn.k_proj.linear", "attn.wk_dv"),
                ("self_attn.v_proj", "attn.wv_dv"),
                ("self_attn.v_proj.linear", "attn.wv_dv"),
                ("self_attn.o_proj", "attn.wo_ud"),
                ("self_attn.o_proj.linear", "attn.wo_ud"),
                ("self_attn.o_proj.gate_proj", "attn.gate_attn"),
                ("self_attn.gate_proj", "attn.gate_attn"),
                ("self_attn.relative_position_bias", "attn.wr_du"),
                ("self_attn.relative_position_bias.linear", "attn.wr_du"),
                ("self_attn.r_proj", "attn.wr_du"),
                ("self_attn.r_proj.linear", "attn.wr_du"),
                ("self_attn.sink_proj", "attn.attn_sink_proj"),
                ("self_attn.k_proj.sconv.weight_proj", "attn.k_sconv.weight_proj"),
                ("self_attn.v_proj.sconv.weight_proj", "attn.v_sconv.weight_proj"),
                ("mlp.router", "mlp.gate"),
            ] {
                reg.alias(&format!("{pre}.{alias}"), &format!("{pre}.{name}"));
            }
            if let Some(c) = &lw.controllers {
                for (cn, ctl) in [("attn", &c.attn), ("mlp", &c.mlp), ("k", &c.k), ("v", &c.v)] {
                    for (wn, k, n, w) in [
                        ("down", 2 * h, rank, ctl.down),
                        ("gain", rank, h, ctl.gain),
                        ("forget", rank, h, ctl.forget),
                    ] {
                        let key = format!("{pre}.controllers.{cn}.{wn}_weight");
                        reg.add(desc(key.clone(), k, n, w, false));
                        reg.alias(&format!("{pre}.controllers.{cn}.{wn}"), &key);
                    }
                }
            }
            ids.push(slots);
            // routed experts (NVFP4 / MXFP8 base, dynamic BF16 side branch only): gate | up
            // into delta_gu [slots, 2 I], down summed over the top-k into mlp_proj [m, H]
            let mut ex = [0usize; 3];
            for (i, (p, k, n, off, ld)) in [
                ("gate_proj", h, it, 0, 2 * it),
                ("up_proj", h, it, it, 2 * it),
                ("down_proj", it, h, 0, h),
            ]
            .into_iter()
            .enumerate()
            {
                ex[i] = reg.add_moe(LoraMoeHookDesc {
                    key: format!("{pre}.mlp.experts.{p}"),
                    n_experts: tc.n_routed_experts,
                    topk: 8,
                    in_features: k,
                    out_rows: n,
                    row_offset: off,
                    ld_out: ld,
                });
            }
            moe_ids.push(ex);
        }
        let unembed = reg.add(desc("unembed".into(), h, tc.vocab_size, self.weights.unembed, true));
        reg.alias("lm_head", "unembed");
        (reg, ids, unembed, moe_ids)
    }

    /// LoRA side branch of `layers.{layer}` slot `which`: `y[m, n] (+)= scale B A x[m, k]`
    /// (no launch without an adapter on this hook).
    #[allow(clippy::too_many_arguments)]
    fn lora_hook(
        &self,
        layer: usize,
        which: usize,
        x: u64,
        ldx: i32,
        y: u64,
        m: usize,
        out: LoraOut,
    ) -> Result<(), String> {
        let Some(bank) = &self.lora else {
            return Ok(());
        };
        let id = self.lora_ids.get(layer).map_or(LORA_NONE, |s| s[which]);
        if id == LORA_NONE {
            return Ok(());
        }
        // multi-lane batches: per-row adapters through the all-slots table
        bank.apply_rows(
            &self.stream,
            id,
            self.batch_lora_rows_ptr.get(),
            x,
            ldx as usize,
            y,
            m,
            out,
        )
    }

    /// Whether routed-expert hook `which` (0 gate, 1 up, 2 down) of `layer` is adapted.
    fn lora_moe_hooked(&self, layer: usize, which: usize) -> bool {
        match (&self.lora, self.lora_moe_ids.get(layer)) {
            (Some(bank), Some(ids)) => bank.moe_hooked(ids[which]),
            _ => false,
        }
    }

    fn lora_moe_any(&self, layer: usize) -> bool {
        (0..3).any(|w| self.lora_moe_hooked(layer, w))
    }

    /// Routed-expert LoRA gate | up deltas of the `m_tokens * 8` routed slots of
    /// `topk_ids_i32` (input `mlp_in_bf16`) into `delta_gu`; returns its address (0 = none).
    fn lora_moe_gu(&self, layer: usize, m_tokens: usize) -> Result<u64, String> {
        if !(self.lora_moe_hooked(layer, 0) || self.lora_moe_hooked(layer, 1)) {
            return Ok(0);
        }
        let (Some(bank), Some(buf)) = (&self.lora, &self.lora_moe_dgu) else {
            return Ok(0);
        };
        let ids = self.lora_moe_ids[layer];
        let rows = self.batch_lora_rows_ptr.get();
        let h = self.cfg.text_config.hidden_size;
        for hook in [ids[0], ids[1]] {
            bank.apply_moe(
                &self.stream,
                hook,
                rows,
                self.mlp_in_bf16,
                h,
                false,
                self.topk_ids_i32,
                m_tokens,
                buf.as_device_ptr(),
                MoeOut::PairWrite,
            )?;
        }
        Ok(buf.as_device_ptr())
    }

    /// Routed-expert LoRA down: `mlp_proj[t] += sum_k (ascending) scale B_e A_e act[t, k]`
    /// over the gamma-weighted activations `moe_act_bf16 [m_tokens * 8, I]`.
    fn lora_moe_down(&self, layer: usize, m_tokens: usize) -> Result<(), String> {
        if !self.lora_moe_hooked(layer, 2) {
            return Ok(());
        }
        let Some(bank) = &self.lora else {
            return Ok(());
        };
        bank.apply_moe(
            &self.stream,
            self.lora_moe_ids[layer][2],
            self.batch_lora_rows_ptr.get(),
            self.moe_act_bf16,
            self.cfg.text_config.intermediate_size,
            true,
            self.topk_ids_i32,
            m_tokens,
            self.mlp_proj_bf16,
            MoeOut::TopkSumAdd,
        )
    }

    /// LoRA branches of the k = hidden attention input projections (`with_dyn`: also the
    /// dynamic sconv weight projections).
    fn lora_attn_in(&self, layer: usize, m: usize, k_src: u64, v_src: u64, with_dyn: bool) -> Result<(), String> {
        if self.lora.is_none() {
            return Ok(());
        }
        let h = self.cfg.text_config.hidden_size as i32;
        let q = self.q_src_bf16;
        let mut hooks = vec![
            (LORA_Q, q, self.q_bf16),
            (LORA_K, k_src, self.k_bf16),
            (LORA_V, v_src, self.v_bf16),
            (LORA_R, q, self.r_bf16),
            (LORA_GATE, q, self.gate_bf16),
            (LORA_SINK, q, self.sinks_bf16),
        ];
        if with_dyn {
            hooks.push((LORA_K_DYN, k_src, self.k_dyn_bf16));
            hooks.push((LORA_V_DYN, v_src, self.v_dyn_bf16));
        }
        for (which, x, y) in hooks {
            self.lora_hook(layer, which, x, h, y, m, LoraOut::Bf16Add)?;
        }
        Ok(())
    }

    /// LoRA branch of the unembed into f32 logits rows.
    /// (`row0`: first batch row of `x`, for the per-row adapter table.)
    fn lora_unembed(&self, x: u64, logits: u64, rows: usize, row0: usize) -> Result<(), String> {
        let sel = match self.batch_lora_rows_ptr.get() {
            0 => 0,
            r => r + (row0 * 4) as u64,
        };
        match &self.lora {
            Some(bank) if self.lora_unembed != LORA_NONE => bank.apply_rows(
                &self.stream,
                self.lora_unembed,
                sel,
                x,
                self.cfg.text_config.hidden_size,
                logits,
                rows,
                LoraOut::F32Add,
            ),
            _ => Ok(()),
        }
    }

    fn clear_graphs(&mut self) {
        self.decode_graph = None;
        for g in self.verify_graphs.iter_mut().chain(self.tree_graphs.iter_mut()) {
            *g = None;
        }
        for g in self.fused_graphs.iter_mut().flatten() {
            *g = None;
        }
    }

    /// Records that the next committed tokens are computed under the active adapter.
    fn track_lora_commit(&mut self) {
        let active = self.active_lora_fingerprint();
        if self.resident_tokens.is_empty() {
            self.resident_lora_fp = active;
        } else if self.resident_lora_fp != active {
            self.resident_lora_fp = LORA_MIXED_FP;
        }
    }

    /// Loads one or more PEFT LoRA adapters onto the engine (or merges a single dense adapter at load).
    ///
    /// Dynamic mode uploads every adapter (active adapter afterwards: the base model) and
    /// recaptures CUDA graphs once; `select_lora` then switches without recapture.
    /// `merge_static` folds exactly one adapter into the BF16 weights (and re-quantizes the
    /// FP8 dense copies) and keeps no side branch.
    pub fn load_lora_adapters(
        &mut self,
        specs: &[LoraAdapterSpec],
        merge_static: bool,
    ) -> Result<Vec<LoraAdapterInfo>, String> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        if self.lora.is_some() {
            return Err("LoRA adapters are already loaded on this Inkling engine".into());
        }
        if self.comm.world_size() > 1 {
            return Err(format!(
                "LoRA adapters are not supported with tensor parallelism (world size {})",
                self.comm.world_size()
            ));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let (reg, ids, unembed, moe_ids) = self.lora_registry();
        let rows = self.max_prefill_b.max(MAX_PREFILL_B);
        let bank = LoraBank::load(&reg, specs, merge_static, &self.stream, rows)?;
        if bank.any_moe_hooked() {
            let it = self.cfg.text_config.intermediate_size;
            let mut buf = DeviceBuffer::alloc(rows * 8 * 2 * it * 2).map_err(|e| e.to_string())?;
            buf.memset_zero(&self.stream).map_err(|e| e.to_string())?;
            self.lora_moe_dgu = Some(buf);
        }
        self.lora_moe_ids = moe_ids;
        if merge_static {
            if let (Some(fp8k), Some(store)) = (self.fp8_kernels.as_ref(), self.fp8_dense.as_ref()) {
                store.requantize_from(&self.weights, &self.cfg, fp8k, &self.stream)?;
            }
        }
        // Graphs captured before now have no LoRA nodes (or read the merged weights through
        // the same pointers anyway): recapture once. Adapter switches never recapture.
        self.clear_graphs();
        let infos = bank.infos().to_vec();
        self.lora_ids = ids;
        self.lora_unembed = unembed;
        self.lora = Some(bank);
        if merge_static {
            // the resident KV was computed with the unmerged weights
            self.reset_caches()?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(infos)
    }

    /// Activates a loaded LoRA adapter by name, or `None` for the unadapted base model (`< 3 µs`).
    pub fn select_lora(&mut self, name: Option<&str>) -> Result<AdapterFingerprint, String> {
        match self.lora.as_mut() {
            Some(bank) => bank.select(name, &self.stream),
            None => match name {
                None => Ok(BASE_ADAPTER_FP),
                Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
            },
        }
    }

    pub fn active_lora_fingerprint(&self) -> AdapterFingerprint {
        self.lora.as_ref().map_or(BASE_ADAPTER_FP, |b| b.active_fingerprint())
    }

    pub fn loaded_loras(&self) -> &[LoraAdapterInfo] {
        self.lora.as_ref().map_or(&[], |b| b.infos())
    }

    pub fn batch_lora_rows_device_ptr(&self) -> u64 {
        self.batch_lora_rows_ptr.get()
    }

    /// Resolves an adapter name (`None` = unadapted base) to `(slot_row_index, fingerprint)`
    /// where `0` = unadapted base and `1..=K` = loaded adapter `idx + 1` (`0` under `--lora-merge`
    /// since the merged weights live in the base store).
    pub fn lora_adapter_slot(&self, name: Option<&str>) -> Result<(u32, AdapterFingerprint), String> {
        match self.lora.as_ref() {
            None => match name {
                None => Ok((0, BASE_ADAPTER_FP)),
                Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
            },
            Some(bank) if bank.is_merged() => {
                let info = &bank.infos()[0];
                match name {
                    Some(req) if req == info.name => Ok((0, info.fingerprint)),
                    None => Err("model_not_found: unadapted base model is unavailable after --lora-merge".into()),
                    Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
                }
            }
            Some(bank) => match name {
                None => Ok((0, BASE_ADAPTER_FP)),
                Some(req) => bank
                    .infos()
                    .iter()
                    .position(|i| i.name == req)
                    .map(|idx| ((idx + 1) as u32, bank.infos()[idx].fingerprint))
                    .ok_or_else(|| format!("model_not_found: LoRA adapter {req:?} is not loaded")),
            },
        }
    }

    /// CUDA graphs this engine captured so far (adapter switches add none).
    pub fn cuda_graph_captures(&self) -> usize {
        self.graph_captures
    }

    pub fn embed_ptr(&self) -> u64 {
        self.weights.embed
    }

    pub fn embed_norm_ptr(&self) -> u64 {
        self.weights.embed_norm
    }

    pub fn inkling_kernels(&self) -> &InklingKernels {
        &self.kernels
    }

    pub fn vmm_stats(&self) -> VmmSlabStats {
        self.kv.stats()
    }

    /// Denied VMM commits for this engine's KV budget.
    pub fn vmm_denied_total(&self) -> u64 {
        self.kv.vmm_denied_total()
    }

    pub(crate) fn ensure_kv(&mut self, tokens: usize) -> Result<(), String> {
        self.kv.ensure(tokens, &self.stream)
    }

    pub fn reset_caches(&mut self) -> Result<(), String> {
        // Forget the prefix first: a failed shrink may already have released part of it.
        self.pos = 0;
        self.resident_tokens.clear();
        self.resident_multimodal = false;
        if vmm_shrink_enabled_by_env() && self.kv.mode() == VmmBackingMode::Vmm {
            self.kv.shrink_all(&self.stream)?;
        } else {
            self.kv.clear(&self.stream)?;
        }
        self.resident_lora_fp = self.active_lora_fingerprint();
        let tc = &self.cfg.text_config;
        let kv_bytes = tc.num_key_value_heads * tc.head_dim * 2;
        let h_bytes = tc.hidden_size * 2;
        for i in 0..tc.effective_num_layers() {
            let caches = [
                (self.k_conv_caches[i], 3 * kv_bytes),
                (self.v_conv_caches[i], 3 * kv_bytes),
                (self.attn_conv_caches[i], 3 * h_bytes),
                (self.mlp_conv_caches[i], 3 * h_bytes),
            ];
            for (cache, bytes) in caches {
                bare_cuda::check(
                    unsafe { bare_cuda::ffi::cuMemsetD8Async(cache, 0, bytes, self.stream.raw()) },
                    "cuMemsetD8Async",
                )
                .map_err(|e| e.to_string())?;
            }
        }
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    fn effective_layer_id(&self, phys_layer: usize, pass_idx: usize) -> usize {
        let cs = self.cfg.text_config.loop_config.core_start;
        let ce = self.cfg.text_config.loop_config.core_end;
        let core_len = ce - cs;
        if phys_layer < cs {
            phys_layer
        } else if phys_layer < ce {
            cs + pass_idx * core_len + (phys_layer - cs)
        } else {
            cs + self.cfg.text_config.loop_config.num_passes * core_len + (phys_layer - ce)
        }
    }

    fn enqueue_layer(
        &self,
        layer_idx: usize,
        pass_idx: usize,
        pos_dev_ptr: u64,
        num_blocks: &mut usize,
        has_messages: bool,
    ) -> Result<(), String> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size as i32;
        let q_dim = (tc.num_attention_heads * tc.head_dim) as i32;
        let kv_dim = (tc.num_key_value_heads * tc.head_dim) as i32;
        let r_dim = (tc.num_attention_heads * tc.d_rel) as i32;
        let eps = tc.rms_norm_eps;
        let is_local = tc.is_local_layer(layer_idx);
        let eff_id = self.effective_layer_id(layer_idx, pass_idx);
        let lw = &self.weights.layers[layer_idx];
        let normalize_vals = if tc.attn_res_normalize_values { 1 } else { 0 };

        let n_q_attn = if is_local { 1 } else { 3 };
        let use_attn_res = *num_blocks > 0;
        if use_attn_res {
            let mut srcs = AttnResSources { ptrs: [0; 16] };
            for i in 0..*num_blocks {
                srcs.ptrs[i] = self.block_slots[i];
            }
            srcs.ptrs[*num_blocks] = self.partial_buf;
            self.kernels
                .attn_res(
                    &self.stream,
                    srcs,
                    (*num_blocks + 1) as i32,
                    0,
                    self.weights.attn_queries_scaled[layer_idx - 1],
                    n_q_attn,
                    h,
                    normalize_vals,
                    eps,
                    self.attn_res_out_f32,
                )
                .map_err(|e| e.to_string())?;
        }

        if has_messages {
            let core_offset = layer_idx - tc.loop_config.core_start;
            let ctrls = lw
                .controllers
                .as_ref()
                .ok_or_else(|| format!("missing controllers on layer {layer_idx}"))?;
            let lq = self.weights.loop_queries_scaled[core_offset];
            let mut bank_srcs = AttnResSources { ptrs: [0; 16] };
            bank_srcs.ptrs[0] = self.bank_slots[0];
            bank_srcs.ptrs[1] = self.bank_slots[1];

            for (slot, q_ptr) in [(0usize, lq[0]), (1usize, lq[1]), (2usize, lq[2])] {
                self.kernels
                    .attn_res(
                        &self.stream,
                        bank_srcs,
                        2,
                        0,
                        q_ptr,
                        1,
                        h,
                        1,
                        eps,
                        self.msg_out_f32 + (slot * tc.hidden_size * 4) as u64,
                    )
                    .map_err(|e| e.to_string())?;
            }

            let ctrl_list = [&ctrls.attn, &ctrls.k, &ctrls.v];
            for (slot, c) in ctrl_list.into_iter().enumerate() {
                let dest_bf16 = if use_attn_res { 0 } else { self.partial_buf };
                let dest_f32 = if use_attn_res {
                    let q_slot = if is_local { 0 } else { slot };
                    self.attn_res_out_f32 + (q_slot * tc.hidden_size * 4) as u64
                } else {
                    0
                };
                self.kernels
                    .controller_mix(
                        &self.stream,
                        dest_bf16,
                        dest_f32,
                        self.msg_out_f32 + (slot * tc.hidden_size * 4) as u64,
                        c.down,
                        c.gain,
                        c.forget,
                        h,
                        tc.loop_config.gate_rank as i32,
                        eps,
                        self.ctrl_out_f32 + (slot * tc.hidden_size * 4) as u64,
                    )
                    .map_err(|e| e.to_string())?;
            }

            let (nq, nk, nv) = match lw.attn_norm {
                GpuAttnNorm::Shared(w) => (w, w, w),
                GpuAttnNorm::Split { q, k, v } => (q, k, v),
            };
            self.kernels
                .rms_norm_f32_to_bf16(&self.stream, 1, self.ctrl_out_f32, nq, h, eps, self.q_src_bf16)
                .map_err(|e| e.to_string())?;
            self.kernels
                .rms_norm_f32_to_bf16(
                    &self.stream,
                    1,
                    self.ctrl_out_f32 + (tc.hidden_size * 4) as u64,
                    nk,
                    h,
                    eps,
                    self.k_src_bf16,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .rms_norm_f32_to_bf16(
                    &self.stream,
                    1,
                    self.ctrl_out_f32 + (2 * tc.hidden_size * 4) as u64,
                    nv,
                    h,
                    eps,
                    self.v_src_bf16,
                )
                .map_err(|e| e.to_string())?;
        } else {
            match lw.attn_norm {
                GpuAttnNorm::Shared(w) => {
                    if use_attn_res {
                        self.kernels
                            .rms_norm_f32_to_bf16(
                                &self.stream,
                                1,
                                self.attn_res_out_f32,
                                w,
                                h,
                                eps,
                                self.q_src_bf16,
                            )
                            .map_err(|e| e.to_string())?;
                    } else {
                        self.kernels
                            .rms_norm_bf16(&self.stream, 1, self.partial_buf, w, h, eps, self.q_src_bf16)
                            .map_err(|e| e.to_string())?;
                    }
                }
                GpuAttnNorm::Split { q, k, v } => {
                    if use_attn_res {
                        self.kernels
                            .rms_norm_f32_to_bf16(
                                &self.stream,
                                1,
                                self.attn_res_out_f32,
                                q,
                                h,
                                eps,
                                self.q_src_bf16,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .rms_norm_f32_to_bf16(
                                &self.stream,
                                1,
                                self.attn_res_out_f32 + (tc.hidden_size * 4) as u64,
                                k,
                                h,
                                eps,
                                self.k_src_bf16,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .rms_norm_f32_to_bf16(
                                &self.stream,
                                1,
                                self.attn_res_out_f32 + (2 * tc.hidden_size * 4) as u64,
                                v,
                                h,
                                eps,
                                self.v_src_bf16,
                            )
                            .map_err(|e| e.to_string())?;
                    } else {
                        self.kernels
                            .rms_norm_bf16(&self.stream, 1, self.partial_buf, q, h, eps, self.q_src_bf16)
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .rms_norm_bf16(&self.stream, 1, self.partial_buf, k, h, eps, self.k_src_bf16)
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .rms_norm_bf16(&self.stream, 1, self.partial_buf, v, h, eps, self.v_src_bf16)
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
        }

        let k_src = if !has_messages && is_local {
            self.q_src_bf16
        } else {
            self.k_src_bf16
        };
        let v_src = if !has_messages && is_local {
            self.q_src_bf16
        } else {
            self.v_src_bf16
        };

        self.kernels
            .linear_bf16(&self.stream, self.q_src_bf16, lw.wq_du, h, q_dim, self.q_bf16)
            .map_err(|e| e.to_string())?;
        self.kernels
            .linear_bf16(&self.stream, k_src, lw.wk_dv, h, kv_dim, self.k_bf16)
            .map_err(|e| e.to_string())?;
        self.kernels
            .linear_bf16(&self.stream, v_src, lw.wv_dv, h, kv_dim, self.v_bf16)
            .map_err(|e| e.to_string())?;
        self.kernels
            .linear_bf16(&self.stream, self.q_src_bf16, lw.wr_du, h, r_dim, self.r_bf16)
            .map_err(|e| e.to_string())?;
        self.kernels
            .linear_bf16(&self.stream, self.q_src_bf16, lw.gate_attn, h, q_dim, self.gate_bf16)
            .map_err(|e| e.to_string())?;
        self.kernels
            .linear_bf16(
                &self.stream,
                self.q_src_bf16,
                lw.attn_sink_proj,
                h,
                tc.num_attention_heads as i32,
                self.sinks_bf16,
            )
            .map_err(|e| e.to_string())?;
        self.lora_attn_in(layer_idx, 1, k_src, v_src, false)?;

        match lw.k_sconv {
            GpuSconv::Static { weight } => {
                let scale = (tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                self.kernels
                    .sconv_static(
                        &self.stream,
                        self.k_bf16,
                        weight,
                        self.k_conv_caches[eff_id],
                        kv_dim,
                        scale,
                        self.k_conv_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
            GpuSconv::Dynamic {
                static_w,
                weight_proj,
            } => {
                let dyn_rows = (tc.num_key_value_heads * tc.sconv_kernel_size) as i32;
                let scale = (2.0 * tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                self.kernels
                    .linear_bf16(&self.stream, k_src, weight_proj, h, dyn_rows, self.k_dyn_bf16)
                    .map_err(|e| e.to_string())?;
                self.lora_hook(layer_idx, LORA_K_DYN, k_src, h, self.k_dyn_bf16, 1, LoraOut::Bf16Add)?;
                self.kernels
                    .sconv_dynamic(
                        &self.stream,
                        self.k_bf16,
                        static_w,
                        self.k_dyn_bf16,
                        self.k_conv_caches[eff_id],
                        kv_dim,
                        tc.head_dim as i32,
                        scale,
                        self.k_conv_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        match lw.v_sconv {
            GpuSconv::Static { weight } => {
                let scale = (tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                self.kernels
                    .sconv_static(
                        &self.stream,
                        self.v_bf16,
                        weight,
                        self.v_conv_caches[eff_id],
                        kv_dim,
                        scale,
                        self.v_conv_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
            GpuSconv::Dynamic {
                static_w,
                weight_proj,
            } => {
                let dyn_rows = (tc.num_key_value_heads * tc.sconv_kernel_size) as i32;
                let scale = (2.0 * tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                self.kernels
                    .linear_bf16(&self.stream, v_src, weight_proj, h, dyn_rows, self.v_dyn_bf16)
                    .map_err(|e| e.to_string())?;
                self.lora_hook(layer_idx, LORA_V_DYN, v_src, h, self.v_dyn_bf16, 1, LoraOut::Bf16Add)?;
                self.kernels
                    .sconv_dynamic(
                        &self.stream,
                        self.v_bf16,
                        static_w,
                        self.v_dyn_bf16,
                        self.v_conv_caches[eff_id],
                        kv_dim,
                        tc.head_dim as i32,
                        scale,
                        self.v_conv_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
        }

        let is_global = if is_local { 0 } else { 1 };
        self.kernels
            .qk_l2_clip(
                &self.stream,
                self.q_bf16,
                lw.q_l2_clip,
                tc.num_attention_heads as i32,
                tc.head_dim as i32,
                tc.qk_l2_clip_threshold,
                1e-6,
                pos_dev_ptr,
                is_global,
                tc.log_scaling_n_floor as i32,
                tc.log_scaling_alpha,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .qk_l2_clip(
                &self.stream,
                self.k_conv_bf16,
                0,
                tc.num_key_value_heads as i32,
                tc.head_dim as i32,
                tc.qk_l2_clip_threshold,
                1e-6,
                pos_dev_ptr,
                0,
                tc.log_scaling_n_floor as i32,
                tc.log_scaling_alpha,
            )
            .map_err(|e| e.to_string())?;
        if tc.use_value_norm_no_gamma {
            self.kernels
                .rms_norm_bf16(
                    &self.stream,
                    tc.num_key_value_heads as u32,
                    self.v_conv_bf16,
                    0,
                    tc.head_dim as i32,
                    eps,
                    self.v_conv_bf16,
                )
                .map_err(|e| e.to_string())?;
        }
        self.kernels
            .qk_l2_clip(
                &self.stream,
                self.r_bf16,
                lw.rel_l2_clip,
                tc.num_attention_heads as i32,
                tc.d_rel as i32,
                tc.rel_l2_clip_threshold,
                1e-6,
                pos_dev_ptr,
                is_global,
                tc.log_scaling_n_floor as i32,
                tc.log_scaling_alpha,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .rel_logits_proj(
                &self.stream,
                self.r_bf16,
                lw.rel_logits_proj,
                tc.num_attention_heads as i32,
                tc.d_rel as i32,
                tc.rel_extent as i32,
                self.rel_bias_bf16,
            )
            .map_err(|e| e.to_string())?;

        self.kernels
            .kv_cache_write(
                &self.stream,
                self.k_conv_bf16,
                self.v_conv_bf16,
                self.k_caches[eff_id],
                self.v_caches[eff_id],
                pos_dev_ptr,
                kv_dim,
                self.kv_caps[eff_id] as i32,
            )
            .map_err(|e| e.to_string())?;

        let window = if is_local {
            tc.sliding_window_size as i32
        } else {
            -1
        };
        let attn_scale = (tc.head_dim as f32).powf(-0.5);
        self.kernels
            .attention_gqa(
                &self.stream,
                self.q_bf16,
                self.k_caches[eff_id],
                self.v_caches[eff_id],
                self.rel_bias_bf16,
                pos_dev_ptr,
                tc.num_attention_heads as i32,
                tc.num_key_value_heads as i32,
                tc.head_dim as i32,
                tc.rel_extent as i32,
                window,
                self.kv_caps[eff_id] as i32,
                attn_scale,
                self.attn_out_f32,
                self.lse_f32,
            )
            .map_err(|e| e.to_string())?;

        self.kernels
            .gate_sink(
                &self.stream,
                self.attn_out_f32,
                self.gate_bf16,
                self.lse_f32,
                self.sinks_bf16,
                tc.num_attention_heads as i32,
                tc.head_dim as i32,
                self.gated_bf16,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .linear_bf16(&self.stream, self.gated_bf16, lw.wo_ud, q_dim, h, self.attn_proj_bf16)
            .map_err(|e| e.to_string())?;
        self.lora_hook(layer_idx, LORA_O, self.gated_bf16, q_dim, self.attn_proj_bf16, 1, LoraOut::Bf16Add)?;
        self.comm
            .all_reduce_bf16(self.attn_proj_bf16, tc.hidden_size, &self.stream)?;
        let h_sconv_scale = (tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
        self.kernels
            .sconv_static(
                &self.stream,
                self.attn_proj_bf16,
                lw.attn_sconv,
                self.attn_conv_caches[eff_id],
                h,
                h_sconv_scale,
                self.attn_sconv_bf16,
            )
            .map_err(|e| e.to_string())?;

        let is_boundary = layer_idx.is_multiple_of(tc.n_layers_per_attn_res_block);
        let mut mlp_srcs = AttnResSources { ptrs: [0; 16] };
        for i in 0..*num_blocks {
            mlp_srcs.ptrs[i] = self.block_slots[i];
        }
        mlp_srcs.ptrs[*num_blocks] = self.partial_buf;
        let (n_mlp_srcs, addend) = if is_boundary {
            mlp_srcs.ptrs[*num_blocks + 1] = self.attn_sconv_bf16;
            ((*num_blocks + 2) as i32, 0u64)
        } else {
            ((*num_blocks + 1) as i32, self.attn_sconv_bf16)
        };
        self.kernels
            .attn_res(
                &self.stream,
                mlp_srcs,
                n_mlp_srcs,
                addend,
                self.weights.mlp_queries_scaled[layer_idx],
                1,
                h,
                normalize_vals,
                eps,
                self.attn_res_out_f32,
            )
            .map_err(|e| e.to_string())?;

        let mlp_src_f32 = if has_messages {
            let core_offset = layer_idx - tc.loop_config.core_start;
            let ctrls = lw.controllers.as_ref().unwrap();
            let lq = self.weights.loop_queries_scaled[core_offset];
            let mut bank_srcs = AttnResSources { ptrs: [0; 16] };
            bank_srcs.ptrs[0] = self.bank_slots[0];
            bank_srcs.ptrs[1] = self.bank_slots[1];
            self.kernels
                .attn_res(&self.stream, bank_srcs, 2, 0, lq[3], 1, h, 1, eps, self.msg_out_f32)
                .map_err(|e| e.to_string())?;
            self.kernels
                .controller_mix(
                    &self.stream,
                    0,
                    self.attn_res_out_f32,
                    self.msg_out_f32,
                    ctrls.mlp.down,
                    ctrls.mlp.gain,
                    ctrls.mlp.forget,
                    h,
                    tc.loop_config.gate_rank as i32,
                    eps,
                    self.ctrl_out_f32,
                )
                .map_err(|e| e.to_string())?;
            self.ctrl_out_f32
        } else {
            self.attn_res_out_f32
        };

        self.kernels
            .rms_norm_f32_to_bf16(&self.stream, 1, mlp_src_f32, lw.mlp_norm, h, eps, self.mlp_in_bf16)
            .map_err(|e| e.to_string())?;

        self.kernels
            .linear_f32(
                &self.stream,
                self.mlp_in_bf16,
                lw.gate_weight,
                h,
                tc.n_routed_experts as i32,
                self.router_logits_f32,
            )
            .map_err(|e| e.to_string())?;
        self.lora_hook(layer_idx, LORA_ROUTER, self.mlp_in_bf16, h, self.router_logits_f32, 1, LoraOut::F32Add)?;
        self.kernels
            .moe_route_topk8(
                &self.stream,
                self.router_logits_f32,
                lw.gate_bias,
                tc.n_routed_experts as i32,
                tc.route_scale,
                self.topk_ids_i32,
                self.topk_weights_f32,
            )
            .map_err(|e| e.to_string())?;

        match lw.experts {
            GpuExperts::Nvfp4 {
                w13_weight,
                w13_scale,
                w13_amax,
                w13_outer_denom,
                w2_weight,
                w2_scale,
                w2_amax,
                w2_outer_denom,
            } => {
                let dgu = self.lora_moe_gu(layer_idx, 1)?;
                self.kernels
                    .moe_nvfp4_w13_swiglu_lora(
                        &self.stream,
                        self.mlp_in_bf16,
                        w13_weight,
                        w13_scale,
                        w13_amax,
                        w13_outer_denom,
                        self.topk_ids_i32,
                        self.topk_weights_f32,
                        h,
                        tc.intermediate_size as i32,
                        tc.mlp_gate_softcap,
                        tc.mlp_up_softcap,
                        self.moe_act_bf16,
                        dgu,
                    )
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .moe_nvfp4_w2(
                        &self.stream,
                        self.moe_act_bf16,
                        w2_weight,
                        w2_scale,
                        w2_amax,
                        w2_outer_denom,
                        self.topk_ids_i32,
                        h,
                        tc.intermediate_size as i32,
                        self.mlp_proj_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
            GpuExperts::Mxfp8 {
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
            } => {
                let dgu = self.lora_moe_gu(layer_idx, 1)?;
                self.kernels
                    .moe_mxfp8_w13_swiglu_lora(
                        &self.stream,
                        self.mlp_in_bf16,
                        w13_weight,
                        w13_scale,
                        self.topk_ids_i32,
                        self.topk_weights_f32,
                        h,
                        tc.intermediate_size as i32,
                        tc.mlp_gate_softcap,
                        tc.mlp_up_softcap,
                        self.moe_act_bf16,
                        dgu,
                    )
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .moe_mxfp8_w2(
                        &self.stream,
                        self.moe_act_bf16,
                        w2_weight,
                        w2_scale,
                        self.topk_ids_i32,
                        h,
                        tc.intermediate_size as i32,
                        self.mlp_proj_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        self.lora_moe_down(layer_idx, 1)?;

        self.comm
            .all_reduce_bf16(self.mlp_proj_bf16, tc.hidden_size, &self.stream)?;
        self.kernels
            .sconv_static(
                &self.stream,
                self.mlp_proj_bf16,
                lw.mlp_sconv,
                self.mlp_conv_caches[eff_id],
                h,
                h_sconv_scale,
                self.mlp_sconv_bf16,
            )
            .map_err(|e| e.to_string())?;

        if is_boundary {
            self.kernels
                .copy_bf16(&self.stream, self.partial_buf, self.block_slots[*num_blocks], h)
                .map_err(|e| e.to_string())?;
            *num_blocks += 1;
            self.kernels
                .residual_add2(
                    &self.stream,
                    self.attn_sconv_bf16,
                    self.mlp_sconv_bf16,
                    h,
                    self.partial_buf,
                )
                .map_err(|e| e.to_string())?;
        } else {
            self.kernels
                .residual_add3(
                    &self.stream,
                    self.partial_buf,
                    self.attn_sconv_bf16,
                    self.mlp_sconv_bf16,
                    h,
                    self.partial_buf,
                )
                .map_err(|e| e.to_string())?;
        }

        Ok(())
    }

    fn enqueue_forward_one_token(&self) -> Result<(), String> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size as i32;
        let tok_id_dev_ptr = self.step_args.as_device_ptr();
        let pos_dev_ptr = tok_id_dev_ptr + 4;

        self.kernels
            .embed_lookup(
                &self.stream,
                self.weights.embed,
                self.weights.embed_norm,
                tok_id_dev_ptr,
                h,
                tc.rms_norm_eps,
                self.partial_buf,
            )
            .map_err(|e| e.to_string())?;

        let mut num_blocks = 0usize;
        let cs = tc.loop_config.core_start;
        let ce = tc.loop_config.core_end;

        for l in 0..cs {
            self.enqueue_layer(l, 0, pos_dev_ptr, &mut num_blocks, false)?;
        }

        let prelude_num_blocks = num_blocks;
        self.kernels
            .copy_bf16(&self.stream, self.partial_buf, self.prelude_partial_buf, h)
            .map_err(|e| e.to_string())?;

        for pass_idx in 0..tc.loop_config.num_passes {
            if pass_idx > 0 {
                debug_assert_eq!(num_blocks - (prelude_num_blocks + 1), 1);
                self.kernels
                    .copy_bf16(
                        &self.stream,
                        self.block_slots[prelude_num_blocks + 1],
                        self.bank_slots[0],
                        h,
                    )
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .copy_bf16(&self.stream, self.partial_buf, self.bank_slots[1], h)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .copy_bf16(&self.stream, self.prelude_partial_buf, self.partial_buf, h)
                    .map_err(|e| e.to_string())?;
                num_blocks = prelude_num_blocks;
            }
            for l in cs..ce {
                self.enqueue_layer(l, pass_idx, pos_dev_ptr, &mut num_blocks, pass_idx > 0)?;
            }
        }

        for l in ce..tc.num_hidden_layers {
            self.enqueue_layer(l, 0, pos_dev_ptr, &mut num_blocks, false)?;
        }

        let mut out_srcs = AttnResSources { ptrs: [0; 16] };
        for i in 0..num_blocks {
            out_srcs.ptrs[i] = self.block_slots[i];
        }
        out_srcs.ptrs[num_blocks] = self.partial_buf;
        self.kernels
            .attn_res(
                &self.stream,
                out_srcs,
                (num_blocks + 1) as i32,
                0,
                self.weights.output_query_scaled,
                1,
                h,
                if tc.attn_res_normalize_values { 1 } else { 0 },
                tc.rms_norm_eps,
                self.attn_res_out_f32,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .rms_norm_f32_to_bf16(
                &self.stream,
                1,
                self.attn_res_out_f32,
                self.weights.norm,
                h,
                tc.rms_norm_eps,
                self.final_hidden_bf16,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .linear_f32(
                &self.stream,
                self.final_hidden_bf16,
                self.weights.unembed,
                h,
                tc.vocab_size as i32,
                self.logits_f32,
            )
            .map_err(|e| e.to_string())?;
        self.lora_unembed(self.final_hidden_bf16, self.logits_f32, 1, 0)?;
        self.kernels
            .softcap_mask_f32(
                &self.stream,
                self.logits_f32,
                tc.vocab_size as i32,
                tc.unpadded_vocab_size as i32,
                tc.final_logit_softcapping,
            )
            .map_err(|e| e.to_string())?;

        Ok(())
    }

    pub fn forward_one_token(&mut self, token_id: u32) -> Result<Vec<f32>, String> {
        self.step_one_token(token_id)?;
        Ok(self.logits_row_slice(0).to_vec())
    }

    pub(crate) fn set_trait_logits_row(&mut self, row: Option<usize>) {
        self.trait_logits_row = row;
    }

    pub(crate) fn trait_logits(&self) -> &[f32] {
        match self.trait_logits_row {
            Some(r) => self.logits_row_slice(r),
            None => self.prefill_logits(),
        }
    }

    /// Single-token decode (CUDA-graphed); logits land in logits row 0.
    pub fn step_one_token(&mut self, token_id: u32) -> Result<(), String> {
        if self.pos >= self.max_seq_len {
            return Err(format!(
                "sequence length {} exceeded max_seq_len {}",
                self.pos, self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(self.pos + 1)?;

        unsafe {
            let args = self.step_args.as_host_slice_mut::<i32>();
            args[0] = token_id as i32;
            args[1] = self.pos as i32;
        }

        if self.decode_graph.is_none() {
            let t_cap = Instant::now();
            let mut capture_err: Option<String> = None;
            let graph = CudaGraphExec::capture(&self.stream, || {
                if let Err(e) = self.enqueue_forward_one_token() {
                    capture_err = Some(e);
                    return Err(bare_cuda::CudaError {
                        code: -1,
                        name: String::from("CAPTURE_ABORT"),
                        message: String::from("enqueue_forward_one_token failed"),
                        op: "enqueue_forward_one_token",
                    });
                }
                Ok(())
            })
            .map_err(|e| capture_err.unwrap_or_else(|| e.to_string()))?;
            self.graph_capture_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
            self.graph_captures += 1;
            self.decode_graph = Some(graph);
        }

        self.decode_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.pos += 1;
        self.record_committed_tokens(&[token_id], false);
        Ok(())
    }

    pub fn forward_tokens(&mut self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let mut last = Vec::new();
        for &tok in token_ids {
            last = self.forward_one_token(tok)?;
        }
        Ok(last)
    }

    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<GenOutput, String> {
        self.generate_greedy_multimodal(prompt_ids, &[], max_new_tokens)
    }

    pub fn generate_greedy_multimodal(
        &mut self,
        prompt_ids: &[u32],
        visual_spans: &[(usize, u64, usize)],
        max_new_tokens: usize,
    ) -> Result<GenOutput, String> {
        if prompt_ids.is_empty() {
            return Err(String::from("prompt_ids cannot be empty"));
        }
        let t_pre = Instant::now();
        let first_tok = if visual_spans.is_empty() && prompt_ids.len() <= 8 {
            let logits = self.forward_tokens(prompt_ids)?;
            argmax_f32(&logits) as u32
        } else {
            self.prefill_chunked(prompt_ids, visual_spans, |_, _, _, _| Ok(()))?
        };
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let t_dec = Instant::now();
        let eos = self.cfg.eos_token_id;
        let mut next_tok = first_tok;

        for step in 0..max_new_tokens {
            generated.push(next_tok);
            if next_tok == eos || step + 1 == max_new_tokens {
                break;
            }
            let logits = self.forward_one_token(next_tok)?;
            next_tok = argmax_f32(&logits) as u32;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if generated.len() > 1 && decode_ms > 0.0 {
            (generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else if !generated.is_empty() && decode_ms > 0.0 {
            generated.len() as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenOutput {
            token_ids: generated,
            prefill_ms,
            decode_ms,
            decode_tok_s,
        })
    }

    /// Host-visible logits slice for row `row` (`0..8`) populated by `verify_block_argmax` or `forward_one_token`.
    pub fn logits_row_slice(&self, row: usize) -> &[f32] {
        let vocab = self.cfg.text_config.vocab_size;
        unsafe {
            let base = self.logits_host.as_device_ptr() as *const f32;
            std::slice::from_raw_parts(base.add(row * vocab), vocab)
        }
    }

    /// `context` is the full prompt (including any reused prefix) for penalties.
    pub fn generate_sampled_multimodal_stream(
        &mut self,
        prompt_ids: &[u32],
        context: &[u32],
        visual_spans: &[(usize, u64, usize)],
        max_new_tokens: usize,
        sampling: &crate::sampling::SamplingParams,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<GenOutput, String> {
        if prompt_ids.is_empty() {
            return Err(String::from("prompt_ids cannot be empty"));
        }
        let t_pre = Instant::now();
        let unpadded = self.cfg.text_config.unpadded_vocab_size;
        let mut rng = crate::sampling::Rng::from_seed(sampling.seed);
        let mut history = sampling.history(context);

        let first_tok = if sampling.is_greedy() {
            if visual_spans.is_empty() && prompt_ids.len() <= 8 {
                let logits = self.forward_tokens(prompt_ids)?;
                self.record_prefill(prompt_ids.len());
                argmax_f32(&logits) as u32
            } else {
                self.prefill_chunked(prompt_ids, visual_spans, |_, _, _, _| Ok(()))?
            }
        } else {
            let _ = self.prefill_chunked(prompt_ids, visual_spans, |_, _, _, _| Ok(()))?;
            sampling.sample(self.prefill_logits(), unpadded, &history, &mut rng)
        };
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let t_dec = Instant::now();
        let eos = self.cfg.eos_token_id;
        let mut next_tok = first_tok;

        for step in 0..max_new_tokens {
            generated.push(next_tok);
            history.push(next_tok);
            if !on_tokens(&[next_tok]) || next_tok == eos || step + 1 == max_new_tokens {
                break;
            }
            let logits = self.forward_one_token(next_tok)?;
            next_tok = if sampling.is_greedy() {
                argmax_f32(&logits) as u32
            } else {
                sampling.sample(&logits, unpadded, &history, &mut rng)
            };
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if generated.len() > 1 && decode_ms > 0.0 {
            (generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else if !generated.is_empty() && decode_ms > 0.0 {
            generated.len() as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenOutput {
            token_ids: generated,
            prefill_ms,
            decode_ms,
            decode_tok_s,
        })
    }

    /// Upper bound on expert groups for an `m_tokens` batch: at most 8 slots per token at
    /// M <= 8 (first-appearance grouping), else each expert's slots split into <= 8-slot
    /// subgroups, adding at most one partial subgroup per expert.
    fn moe_max_groups_for(n_experts: usize, m_tokens: usize) -> usize {
        if m_tokens <= MAX_VERIFY_B {
            64
        } else {
            (n_experts + m_tokens).min(m_tokens * 8)
        }
    }

    /// Groups the batch's (token, k) slots by expert and returns the grid bound for the
    /// grouped expert kernels. Verify/decode batches (M <= 8) keep the original kernel and
    /// launch shape; batched prefill uses the subgroup kernel.
    fn enqueue_moe_grouping(&self, m_tokens: usize) -> Result<u32, String> {
        let tc = &self.cfg.text_config;
        if m_tokens <= MAX_VERIFY_B {
            self.kernels
                .moe_group_experts(
                    &self.stream,
                    self.topk_ids_i32,
                    m_tokens as i32,
                    self.moe_unique_e,
                    self.moe_group_counts,
                    self.moe_group_slots,
                    self.moe_num_unique,
                    self.moe_tok_perm_i32,
                    self.unique_experts_counter.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;
        } else {
            if tc.n_routed_experts > 256 {
                return Err(format!("batched prefill supports <= 256 experts, got {}", tc.n_routed_experts));
            }
            self.kernels
                .moe_group_experts_prefill(
                    &self.stream,
                    self.topk_ids_i32,
                    m_tokens as i32,
                    tc.n_routed_experts as i32,
                    self.moe_unique_e,
                    self.moe_group_counts,
                    self.moe_group_slots,
                    self.moe_num_unique,
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(Self::moe_max_groups_for(tc.n_routed_experts, m_tokens) as u32)
    }

    fn capture_tap(&self, src_buf: u64, tap_idx: usize, m_tokens: usize) -> Result<(), String> {
        let h = self.cfg.text_config.hidden_size;
        self.kernels
            .copy_rows_strided_bf16(
                &self.stream,
                src_buf,
                self.taps_bf16 + (tap_idx * h * 2) as u64,
                m_tokens as i32,
                h as i32,
                (NUM_TAP_LAYERS * h) as i32,
            )
            .map_err(|e| e.to_string())
    }

    /// Static k = 4 short conv over hidden-width rows (attention / MLP output convs).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_hidden_sconv(
        &self,
        m: i32,
        x: u64,
        weight: u64,
        cache: u64,
        scale: f32,
        out: u64,
        saved: u64,
        tree: u64,
    ) -> Result<(), String> {
        let h = self.cfg.text_config.hidden_size as i32;
        if m as usize <= MAX_VERIFY_B {
            let d = SconvDesc { x, w: weight, dyn_w: 0, cache, out, saved, scale, pad: 0 };
            self.kernels.sconv_tree(&self.stream, &[d], m, h, h, tree)
        } else {
            self.kernels.sconv_static_batch(&self.stream, x, weight, cache, m, h, scale, out, saved)
        }
        .map_err(|e| e.to_string())
    }

    /// Copies `items` into the multi-lane descriptor buffer; returns their device address.
    fn lane_desc_push<T: Copy>(&self, items: &[T]) -> Result<u64, String> {
        let (host, dev, cap, used) = self.lane_desc.get();
        let off = used.next_multiple_of(16);
        let bytes = std::mem::size_of_val(items);
        if host == 0 || off + bytes > cap {
            return Err(format!("multi-lane descriptor buffer too small ({cap} bytes)"));
        }
        // SAFETY: [host + off, + bytes) lies inside the caller-provided host-visible buffer.
        unsafe { std::ptr::copy_nonoverlapping(items.as_ptr() as *const u8, (host as usize + off) as *mut u8, bytes) };
        self.lane_desc.set((host, dev, cap, off + bytes));
        Ok(dev + off as u64)
    }

    /// Per-sequence pointers of effective layer `eff` for a batch: the engine's own
    /// conversation (one lane of `m` rows), or the lanes of a multi-sequence forward.
    fn lane_layers(&self, eff: usize, m: usize, base_pos_ptr: u64, tree: u64) -> Vec<LaneLayer> {
        match &self.lanes {
            None => vec![LaneLayer {
                row0: 0,
                rows: m,
                base_pos: base_pos_ptr,
                k_cache: self.k_caches[eff],
                v_cache: self.v_caches[eff],
                cap: self.kv_caps[eff],
                page_table: 0,
                kc: self.k_conv_caches[eff],
                vc: self.v_conv_caches[eff],
                ac: self.attn_conv_caches[eff],
                mc: self.mlp_conv_caches[eff],
                skc: self.saved_k_conv[eff],
                svc: self.saved_v_conv[eff],
                sac: self.saved_attn_conv[eff],
                smc: self.saved_mlp_conv[eff],
                tree,
            }],
            Some(lanes) => lanes
                .iter()
                .map(|l| LaneLayer {
                    row0: l.row0,
                    rows: l.rows,
                    base_pos: l.base_pos_ptr,
                    k_cache: l.k_caches[eff],
                    v_cache: l.v_caches[eff],
                    cap: l.kv_caps[eff],
                    page_table: if l.paged[eff] { l.page_table } else { 0 },
                    kc: l.conv[0][eff],
                    vc: l.conv[1][eff],
                    ac: l.conv[2][eff],
                    mc: l.conv[3][eff],
                    skc: l.saved[0][eff],
                    svc: l.saved[1][eff],
                    sac: l.saved[2][eff],
                    smc: l.saved[3][eff],
                    tree: 0,
                })
                .collect(),
        }
    }

    #[allow(clippy::too_many_arguments)] // one argument per per-layer buffer / mode of the graphed batch forward
    fn enqueue_layer_batch(
        &self,
        layer_idx: usize,
        pass_idx: usize,
        m_tokens: usize,
        base_pos_ptr: u64,
        num_blocks: &mut usize,
        has_messages: bool,
        tree: u64,
    ) -> Result<(), String> {
        let tc = &self.cfg.text_config;
        let m = m_tokens as i32;
        // Verify/decode batches run the fused tree-aware kernels (tree == 0: linear chain).
        let small = m_tokens <= MAX_VERIFY_B;
        debug_assert!(small || tree == 0);
        let m_u32 = m_tokens as u32;
        let h = tc.hidden_size as i32;
        let q_dim = (tc.num_attention_heads * tc.head_dim) as i32;
        let kv_dim = (tc.num_key_value_heads * tc.head_dim) as i32;
        let r_dim = (tc.num_attention_heads * tc.d_rel) as i32;
        let eps = tc.rms_norm_eps;
        let is_local = tc.is_local_layer(layer_idx);
        let eff_id = self.effective_layer_id(layer_idx, pass_idx);
        let lw = &self.weights.layers[layer_idx];
        // Per-sequence state of this layer: the engine's own conversation, or the lanes of
        // a batched multi-sequence forward (verify-sized blocks only).
        let lanes = self.lane_layers(eff_id, m_tokens, base_pos_ptr, tree);
        debug_assert!(small || self.lanes.is_none());
        // Multi-lane forward: one launch per per-sequence op over all lanes (equal rows).
        let multi = self.lanes.is_some();
        let lane_rows = lanes[0].rows;
        debug_assert!(lanes.iter().all(|l| l.rows == lane_rows) || !multi);
        let normalize_vals = if tc.attn_res_normalize_values { 1 } else { 0 };

        let n_q_attn = if is_local { 1 } else { 3 };
        let use_attn_res = *num_blocks > 0;
        // Without loop messages the attention-input RMSNorms read attn_res_out directly:
        // fuse them into the attn_res launch (bit-identical; slots >= n_q_attn, if any,
        // keep their separate launches below).
        let fused_attn_norm = use_attn_res && !has_messages;
        let attn_norm_slots: &[(u64, u64)] = &match lw.attn_norm {
            GpuAttnNorm::Shared(w) => [(w, self.q_src_bf16), (0, 0), (0, 0)],
            GpuAttnNorm::Split { q, k, v } => [(q, self.q_src_bf16), (k, self.k_src_bf16), (v, self.v_src_bf16)],
        };
        let attn_norm_fused = |slot: usize| fused_attn_norm && (slot as i32) < n_q_attn;
        if use_attn_res {
            let mut srcs = AttnResSources { ptrs: [0; 16] };
            for i in 0..*num_blocks {
                srcs.ptrs[i] = self.block_slots[i];
            }
            srcs.ptrs[*num_blocks] = self.partial_buf;
            let mut norms = AttnResNormTargets::default();
            for (slot, &(w, out)) in attn_norm_slots.iter().enumerate() {
                if out != 0 && attn_norm_fused(slot) {
                    norms.w[slot] = w;
                    norms.out[slot] = out;
                }
            }
            self.kernels
                .attn_res_norm_batch(
                    &self.stream,
                    srcs,
                    (*num_blocks + 1) as i32,
                    0,
                    self.weights.attn_queries_scaled[layer_idx - 1],
                    n_q_attn,
                    m,
                    h,
                    normalize_vals,
                    eps,
                    self.attn_res_out_f32,
                    norms,
                    eps,
                    // The loop controllers read attn_res_out; otherwise only the fused norms do.
                    has_messages,
                )
                .map_err(|e| e.to_string())?;
        }

        if has_messages {
            let core_offset = layer_idx - tc.loop_config.core_start;
            let ctrls = lw
                .controllers
                .as_ref()
                .ok_or_else(|| format!("missing controllers on layer {layer_idx}"))?;
            let lq = self.weights.loop_queries_scaled[core_offset];
            let mut bank_srcs = AttnResSources { ptrs: [0; 16] };
            bank_srcs.ptrs[0] = self.bank_slots[0];
            bank_srcs.ptrs[1] = self.bank_slots[1];
            let slot_bytes = m_tokens * tc.hidden_size * 4;

            let ctrl_list = [&ctrls.attn, &ctrls.k, &ctrls.v];
            for (slot, c) in ctrl_list.into_iter().enumerate() {
                let dest_bf16 = if use_attn_res { 0 } else { self.partial_buf };
                let dest_f32 = if use_attn_res {
                    let q_slot = if is_local { 0 } else { slot };
                    self.attn_res_out_f32 + (q_slot * slot_bytes) as u64
                } else {
                    0
                };
                let msg_ptr = self.msg_out_f32 + (slot * slot_bytes) as u64;
                let out_ptr = self.ctrl_out_f32 + (slot * slot_bytes) as u64;
                let rank = tc.loop_config.gate_rank as i32;
                // This slot's message (bank attn_res, query lq[slot]) and its controller norm.
                self.kernels
                    .attn_res_controller_norm_batch(
                        &self.stream,
                        bank_srcs,
                        2,
                        lq[slot],
                        m,
                        h,
                        1,
                        eps,
                        msg_ptr,
                        dest_bf16,
                        dest_f32,
                        self.ctrl_concat_bf16,
                    )
                    .map_err(|e| e.to_string())?;
                if let (Some(fp8), Some(fp8k), Some(c_fp8)) = (
                    self.fp8_dense.as_ref(),
                    self.fp8_kernels.as_ref(),
                    self.fp8_dense
                        .as_ref()
                        .and_then(|f| f.layers[layer_idx].controllers.as_ref()),
                ) {
                    if m_tokens <= 8 {
                        let _ = fp8;
                        let mat = match slot {
                            0 => c_fp8.attn_down,
                            1 => c_fp8.k_down,
                            _ => c_fp8.v_down,
                        };
                        fp8k.linear_fp8_batched_bf16(
                            &self.stream,
                            self.ctrl_concat_bf16,
                            mat.weight,
                            mat.scale,
                            m,
                            2 * h,
                            rank,
                            self.ctrl_latent_bf16,
                        )
                        .map_err(|e| e.to_string())?;
                    } else {
                        self.kernels
                            .linear_bf16_batched(
                                &self.stream,
                                self.ctrl_concat_bf16,
                                c.down,
                                m,
                                2 * h,
                                rank,
                                self.ctrl_latent_bf16,
                            )
                            .map_err(|e| e.to_string())?;
                    }
                } else {
                    self.kernels
                        .linear_bf16_batched(
                            &self.stream,
                            self.ctrl_concat_bf16,
                            c.down,
                            m,
                            2 * h,
                            rank,
                            self.ctrl_latent_bf16,
                        )
                        .map_err(|e| e.to_string())?;
                }
                self.kernels
                    .controller_mix_apply_batch(
                        &self.stream,
                        dest_bf16,
                        dest_f32,
                        msg_ptr,
                        self.ctrl_latent_bf16,
                        c.gain,
                        c.forget,
                        m,
                        h,
                        rank,
                        out_ptr,
                    )
                    .map_err(|e| e.to_string())?;
            }

            let (nq, nk, nv) = match lw.attn_norm {
                GpuAttnNorm::Shared(w) => (w, w, w),
                GpuAttnNorm::Split { q, k, v } => (q, k, v),
            };
            self.kernels
                .rms_norm_f32_to_bf16(&self.stream, m_u32, self.ctrl_out_f32, nq, h, eps, self.q_src_bf16)
                .map_err(|e| e.to_string())?;
            self.kernels
                .rms_norm_f32_to_bf16(
                    &self.stream,
                    m_u32,
                    self.ctrl_out_f32 + slot_bytes as u64,
                    nk,
                    h,
                    eps,
                    self.k_src_bf16,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .rms_norm_f32_to_bf16(
                    &self.stream,
                    m_u32,
                    self.ctrl_out_f32 + (2 * slot_bytes) as u64,
                    nv,
                    h,
                    eps,
                    self.v_src_bf16,
                )
                .map_err(|e| e.to_string())?;
        } else {
            let slot_bytes = m_tokens * tc.hidden_size * 4;
            match lw.attn_norm {
                GpuAttnNorm::Shared(w) => {
                    if use_attn_res {
                        if !attn_norm_fused(0) {
                            self.kernels
                                .rms_norm_f32_to_bf16(
                                    &self.stream,
                                    m_u32,
                                    self.attn_res_out_f32,
                                    w,
                                    h,
                                    eps,
                                    self.q_src_bf16,
                                )
                                .map_err(|e| e.to_string())?;
                        }
                    } else {
                        self.kernels
                            .rms_norm_bf16(&self.stream, m_u32, self.partial_buf, w, h, eps, self.q_src_bf16)
                            .map_err(|e| e.to_string())?;
                    }
                }
                GpuAttnNorm::Split { q, k, v } => {
                    if use_attn_res {
                        for (slot, (w, out)) in [(q, self.q_src_bf16), (k, self.k_src_bf16), (v, self.v_src_bf16)]
                            .into_iter()
                            .enumerate()
                        {
                            if attn_norm_fused(slot) {
                                continue;
                            }
                            self.kernels
                                .rms_norm_f32_to_bf16(
                                    &self.stream,
                                    m_u32,
                                    self.attn_res_out_f32 + (slot * slot_bytes) as u64,
                                    w,
                                    h,
                                    eps,
                                    out,
                                )
                                .map_err(|e| e.to_string())?;
                        }
                    } else {
                        self.kernels
                            .rms_norm_bf16(&self.stream, m_u32, self.partial_buf, q, h, eps, self.q_src_bf16)
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .rms_norm_bf16(&self.stream, m_u32, self.partial_buf, k, h, eps, self.k_src_bf16)
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .rms_norm_bf16(&self.stream, m_u32, self.partial_buf, v, h, eps, self.v_src_bf16)
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
        }

        let k_src = if !has_messages && is_local {
            self.q_src_bf16
        } else {
            self.k_src_bf16
        };
        let v_src = if !has_messages && is_local {
            self.q_src_bf16
        } else {
            self.v_src_bf16
        };

        // All eight k=2304 projections of this layer read one of three activation
        // rows and stream ~40 MiB of weights. One launch keeps every SM busy (the
        // tiny-N ones used to straggle) and removes 7 graph nodes per layer.
        {
            let k_dyn_w = match &lw.k_sconv {
                GpuSconv::Dynamic { weight_proj, .. } => Some(*weight_proj),
                GpuSconv::Static { .. } => None,
            };
            let v_dyn_w = match &lw.v_sconv {
                GpuSconv::Dynamic { weight_proj, .. } => Some(*weight_proj),
                GpuSconv::Static { .. } => None,
            };
            let dyn_rows = (tc.num_key_value_heads * tc.sconv_kernel_size) as i32;
            if m_tokens <= 8 {
                if let (Some(fp8k), Some(fp8)) = (self.fp8_kernels.as_ref(), self.fp8_dense.as_ref()) {
                    let fl = &fp8.layers[layer_idx];
                    let mut segs = GemmSegsFp8Desc::default();
                    segs.add(fl.wq_du.weight, fl.wq_du.scale, self.q_bf16, q_dim, 0);
                    segs.add(fl.wr_du.weight, fl.wr_du.scale, self.r_bf16, r_dim, 0);
                    segs.add(fl.gate_attn.weight, fl.gate_attn.scale, self.gate_bf16, q_dim, 0);
                    segs.add(
                        fl.attn_sink_proj.weight,
                        fl.attn_sink_proj.scale,
                        self.sinks_bf16,
                        tc.num_attention_heads as i32,
                        0,
                    );
                    segs.add(fl.wk_dv.weight, fl.wk_dv.scale, self.k_bf16, kv_dim, 1);
                    segs.add(fl.wv_dv.weight, fl.wv_dv.scale, self.v_bf16, kv_dim, 2);
                    if let Some(km) = fl.k_sconv_dyn {
                        segs.add(km.weight, km.scale, self.k_dyn_bf16, dyn_rows, 1);
                    }
                    if let Some(vm) = fl.v_sconv_dyn {
                        segs.add(vm.weight, vm.scale, self.v_dyn_bf16, dyn_rows, 2);
                    }
                    fp8k.linear_seg_fp8_for_m(
                        &self.stream,
                        m_tokens,
                        self.q_src_bf16,
                        k_src,
                        v_src,
                        h,
                        segs,
                    )
                    .map_err(|e| e.to_string())?;
                } else if m_tokens >= 4 {
                    let mut segs = GemmSegsDesc::default();
                    segs.add(lw.wq_du, self.q_bf16, q_dim, 0);
                    segs.add(lw.wr_du, self.r_bf16, r_dim, 0);
                    segs.add(lw.gate_attn, self.gate_bf16, q_dim, 0);
                    segs.add(
                        lw.attn_sink_proj,
                        self.sinks_bf16,
                        tc.num_attention_heads as i32,
                        0,
                    );
                    segs.add(lw.wk_dv, self.k_bf16, kv_dim, 1);
                    segs.add(lw.wv_dv, self.v_bf16, kv_dim, 2);
                    if let Some(kw) = k_dyn_w {
                        segs.add(kw, self.k_dyn_bf16, dyn_rows, 1);
                    }
                    if let Some(vw) = v_dyn_w {
                        segs.add(vw, self.v_dyn_bf16, dyn_rows, 2);
                    }
                    self.kernels
                        .linear_seg_bf16_for_m(
                            &self.stream,
                            m_tokens,
                            self.q_src_bf16,
                            k_src,
                            v_src,
                            h,
                            segs,
                        )
                        .map_err(|e| e.to_string())?;
                } else {
                    self.kernels
                        .linear_bf16_batched(&self.stream, self.q_src_bf16, lw.wq_du, m, h, q_dim, self.q_bf16)
                        .map_err(|e| e.to_string())?;
                    self.kernels
                        .linear_bf16_batched(&self.stream, self.q_src_bf16, lw.wr_du, m, h, r_dim, self.r_bf16)
                        .map_err(|e| e.to_string())?;
                    self.kernels
                        .linear_bf16_batched(&self.stream, self.q_src_bf16, lw.gate_attn, m, h, q_dim, self.gate_bf16)
                        .map_err(|e| e.to_string())?;
                    self.kernels
                        .linear_bf16_batched(
                            &self.stream,
                            self.q_src_bf16,
                            lw.attn_sink_proj,
                            m,
                            h,
                            tc.num_attention_heads as i32,
                            self.sinks_bf16,
                        )
                        .map_err(|e| e.to_string())?;
                    self.kernels
                        .linear_bf16_batched(&self.stream, k_src, lw.wk_dv, m, h, kv_dim, self.k_bf16)
                        .map_err(|e| e.to_string())?;
                    self.kernels
                        .linear_bf16_batched(&self.stream, v_src, lw.wv_dv, m, h, kv_dim, self.v_bf16)
                        .map_err(|e| e.to_string())?;
                    if let Some(kw) = k_dyn_w {
                        self.kernels
                            .linear_bf16_batched(&self.stream, k_src, kw, m, h, dyn_rows, self.k_dyn_bf16)
                            .map_err(|e| e.to_string())?;
                    }
                    if let Some(vw) = v_dyn_w {
                        self.kernels
                            .linear_bf16_batched(&self.stream, v_src, vw, m, h, dyn_rows, self.v_dyn_bf16)
                            .map_err(|e| e.to_string())?;
                    }
                }
            } else {
                self.kernels
                    .linear_bf16_batched(&self.stream, self.q_src_bf16, lw.wq_du, m, h, q_dim, self.q_bf16)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .linear_bf16_batched(&self.stream, self.q_src_bf16, lw.wr_du, m, h, r_dim, self.r_bf16)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .linear_bf16_batched(&self.stream, self.q_src_bf16, lw.gate_attn, m, h, q_dim, self.gate_bf16)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .linear_bf16_batched(
                        &self.stream,
                        self.q_src_bf16,
                        lw.attn_sink_proj,
                        m,
                        h,
                        tc.num_attention_heads as i32,
                        self.sinks_bf16,
                    )
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .linear_bf16_batched(&self.stream, k_src, lw.wk_dv, m, h, kv_dim, self.k_bf16)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .linear_bf16_batched(&self.stream, v_src, lw.wv_dv, m, h, kv_dim, self.v_bf16)
                    .map_err(|e| e.to_string())?;
                if let Some(kw) = k_dyn_w {
                    self.kernels
                        .linear_bf16_batched(&self.stream, k_src, kw, m, h, dyn_rows, self.k_dyn_bf16)
                        .map_err(|e| e.to_string())?;
                }
                if let Some(vw) = v_dyn_w {
                    self.kernels
                        .linear_bf16_batched(&self.stream, v_src, vw, m, h, dyn_rows, self.v_dyn_bf16)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        self.lora_attn_in(layer_idx, m_tokens, k_src, v_src, true)?;

        let sconv_desc = |sc: &GpuSconv, x: u64, dyn_x: u64, cache: u64, out: u64, saved: u64| match *sc {
            GpuSconv::Static { weight } => SconvDesc {
                x,
                w: weight,
                dyn_w: 0,
                cache,
                out,
                saved,
                scale: (tc.sconv_kernel_size as f32 + 1.0).powf(-0.5),
                pad: 0,
            },
            GpuSconv::Dynamic { static_w, .. } => SconvDesc {
                x,
                w: static_w,
                dyn_w: dyn_x,
                cache,
                out,
                saved,
                scale: (2.0 * tc.sconv_kernel_size as f32 + 1.0).powf(-0.5),
                pad: 0,
            },
        };
        let dyn_row = (tc.num_key_value_heads * tc.sconv_kernel_size * 2) as u64;
        if small {
            let mut descs = Vec::with_capacity(2 * lanes.len());
            for ln in &lanes {
                let (kv_off, dyn_off) = (ln.row0 as u64 * kv_dim as u64 * 2, ln.row0 as u64 * dyn_row);
                let kd = sconv_desc(
                    &lw.k_sconv,
                    self.k_bf16 + kv_off,
                    self.k_dyn_bf16 + dyn_off,
                    ln.kc,
                    self.k_conv_bf16 + kv_off,
                    ln.skc,
                );
                let vd = sconv_desc(
                    &lw.v_sconv,
                    self.v_bf16 + kv_off,
                    self.v_dyn_bf16 + dyn_off,
                    ln.vc,
                    self.v_conv_bf16 + kv_off,
                    ln.svc,
                );
                if multi {
                    descs.push(kd);
                    descs.push(vd);
                } else {
                    self.kernels
                        .sconv_tree(&self.stream, &[kd, vd], ln.rows as i32, kv_dim, tc.head_dim as i32, ln.tree)
                        .map_err(|e| e.to_string())?;
                }
            }
            if multi {
                let ptr = self.lane_desc_push(&descs)?;
                self.kernels
                    .sconv_lanes(&self.stream, ptr, descs.len() as u32, lane_rows as i32, kv_dim, tc.head_dim as i32)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            match lw.k_sconv {
                GpuSconv::Static { weight } => {
                    let scale = (tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                    self.kernels
                        .sconv_static_batch(
                            &self.stream,
                            self.k_bf16,
                            weight,
                            self.k_conv_caches[eff_id],
                            m,
                            kv_dim,
                            scale,
                            self.k_conv_bf16,
                            self.saved_k_conv[eff_id],
                        )
                        .map_err(|e| e.to_string())?;
                }
                GpuSconv::Dynamic { static_w, .. } => {
                    let scale = (2.0 * tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                    self.kernels
                        .sconv_dynamic_batch(
                            &self.stream,
                            self.k_bf16,
                            static_w,
                            self.k_dyn_bf16,
                            self.k_conv_caches[eff_id],
                            m,
                            kv_dim,
                            tc.head_dim as i32,
                            scale,
                            self.k_conv_bf16,
                            self.saved_k_conv[eff_id],
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
            match lw.v_sconv {
                GpuSconv::Static { weight } => {
                    let scale = (tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                    self.kernels
                        .sconv_static_batch(
                            &self.stream,
                            self.v_bf16,
                            weight,
                            self.v_conv_caches[eff_id],
                            m,
                            kv_dim,
                            scale,
                            self.v_conv_bf16,
                            self.saved_v_conv[eff_id],
                        )
                        .map_err(|e| e.to_string())?;
                }
                GpuSconv::Dynamic { static_w, .. } => {
                    let scale = (2.0 * tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
                    self.kernels
                        .sconv_dynamic_batch(
                            &self.stream,
                            self.v_bf16,
                            static_w,
                            self.v_dyn_bf16,
                            self.v_conv_caches[eff_id],
                            m,
                            kv_dim,
                            tc.head_dim as i32,
                            scale,
                            self.v_conv_bf16,
                            self.saved_v_conv[eff_id],
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
        }

        let is_global = if is_local { 0 } else { 1 };
        if small {
          let mut clip_descs = Vec::with_capacity(3 * lanes.len());
          for ln in &lanes {
            let r0 = ln.row0 as u64;
            let clips = [
                ClipDesc {
                    x: self.q_bf16 + r0 * q_dim as u64 * 2,
                    scale: lw.q_l2_clip,
                    n_heads: tc.num_attention_heads as i32,
                    head_dim: tc.head_dim as i32,
                    threshold: tc.qk_l2_clip_threshold,
                    is_global,
                },
                ClipDesc {
                    x: self.k_conv_bf16 + r0 * kv_dim as u64 * 2,
                    scale: 0,
                    n_heads: tc.num_key_value_heads as i32,
                    head_dim: tc.head_dim as i32,
                    threshold: tc.qk_l2_clip_threshold,
                    is_global: 0,
                },
                ClipDesc {
                    x: self.r_bf16 + r0 * r_dim as u64 * 2,
                    scale: lw.rel_l2_clip,
                    n_heads: tc.num_attention_heads as i32,
                    head_dim: tc.d_rel as i32,
                    threshold: tc.rel_l2_clip_threshold,
                    is_global,
                },
            ];
            if multi {
                clip_descs.extend(clips.iter().map(|&c| ClipLaneDesc { c, base_pos: ln.base_pos }));
                continue;
            }
            self.kernels
                .qk_l2_clip_tree(
                    &self.stream,
                    ln.rows as u32,
                    &clips,
                    1e-6,
                    ln.base_pos,
                    tc.log_scaling_n_floor as i32,
                    tc.log_scaling_alpha,
                    ln.tree,
                )
                .map_err(|e| e.to_string())?;
          }
          if multi {
            let ptr = self.lane_desc_push(&clip_descs)?;
            self.kernels
                .qk_l2_clip_lanes(
                    &self.stream,
                    ptr,
                    clip_descs.len() as u32,
                    tc.num_attention_heads.max(tc.num_key_value_heads) as u32,
                    lane_rows as u32,
                    1e-6,
                    tc.log_scaling_n_floor as i32,
                    tc.log_scaling_alpha,
                )
                .map_err(|e| e.to_string())?;
          }
            if tc.use_value_norm_no_gamma {
                self.kernels
                    .rms_norm_bf16(
                        &self.stream,
                        m_u32 * tc.num_key_value_heads as u32,
                        self.v_conv_bf16,
                        0,
                        tc.head_dim as i32,
                        eps,
                        self.v_conv_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
        } else {
            self.kernels
                .qk_l2_clip_batch(
                    &self.stream,
                    m_u32,
                    self.q_bf16,
                    lw.q_l2_clip,
                    tc.num_attention_heads as i32,
                    tc.head_dim as i32,
                    tc.qk_l2_clip_threshold,
                    1e-6,
                    base_pos_ptr,
                    is_global,
                    tc.log_scaling_n_floor as i32,
                    tc.log_scaling_alpha,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .qk_l2_clip_batch(
                    &self.stream,
                    m_u32,
                    self.k_conv_bf16,
                    0,
                    tc.num_key_value_heads as i32,
                    tc.head_dim as i32,
                    tc.qk_l2_clip_threshold,
                    1e-6,
                    base_pos_ptr,
                    0,
                    tc.log_scaling_n_floor as i32,
                    tc.log_scaling_alpha,
                )
                .map_err(|e| e.to_string())?;
            if tc.use_value_norm_no_gamma {
                self.kernels
                    .rms_norm_bf16(
                        &self.stream,
                        m_u32 * tc.num_key_value_heads as u32,
                        self.v_conv_bf16,
                        0,
                        tc.head_dim as i32,
                        eps,
                        self.v_conv_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
            self.kernels
                .qk_l2_clip_batch(
                    &self.stream,
                    m_u32,
                    self.r_bf16,
                    lw.rel_l2_clip,
                    tc.num_attention_heads as i32,
                    tc.d_rel as i32,
                    tc.rel_l2_clip_threshold,
                    1e-6,
                    base_pos_ptr,
                    is_global,
                    tc.log_scaling_n_floor as i32,
                    tc.log_scaling_alpha,
                )
                .map_err(|e| e.to_string())?;
        }
        // Tensor-core batched prefill computes the relative-position bias inside the
        // attention kernel from r and the projection, so the [m][heads][rel_extent] bias
        // tensor is only materialized for the CUDA-core paths.
        let mma_attn = tc.head_dim == 128
            && tc.num_attention_heads.is_multiple_of(tc.num_key_value_heads)
            && m_tokens > MAX_VERIFY_B
            && self.kernels.mma_prefill();
        let fused_rel = mma_attn && tc.d_rel == 16 && tc.rel_extent.is_multiple_of(8);
        if !fused_rel {
            self.kernels
                .rel_logits_proj_batch(
                    &self.stream,
                    self.r_bf16,
                    lw.rel_logits_proj,
                    m,
                    tc.num_attention_heads as i32,
                    tc.d_rel as i32,
                    tc.rel_extent as i32,
                    self.rel_bias_bf16,
                )
                .map_err(|e| e.to_string())?;
        }

        if multi {
            let descs: Vec<KvWriteLaneDesc> = lanes
                .iter()
                .map(|ln| {
                    let off = ln.row0 as u64 * kv_dim as u64 * 2;
                    KvWriteLaneDesc {
                        k: self.k_conv_bf16 + off,
                        v: self.v_conv_bf16 + off,
                        k_cache: ln.k_cache,
                        v_cache: ln.v_cache,
                        base_pos: ln.base_pos,
                        page_table: ln.page_table,
                        kv_cap: ln.cap as i32,
                        pad: 0,
                    }
                })
                .collect();
            let ptr = self.lane_desc_push(&descs)?;
            self.kernels
                .kv_cache_write_lanes(&self.stream, ptr, descs.len() as u32, lane_rows as u32, kv_dim)
                .map_err(|e| e.to_string())?;
        }
        for ln in lanes.iter().filter(|_| !multi) {
            let off = ln.row0 as u64 * kv_dim as u64 * 2;
            if ln.page_table != 0 {
                self.kernels.kv_cache_write_paged(
                    &self.stream,
                    self.k_conv_bf16 + off,
                    self.v_conv_bf16 + off,
                    ln.k_cache,
                    ln.v_cache,
                    ln.base_pos,
                    ln.rows as i32,
                    kv_dim,
                    ln.page_table,
                )
            } else {
                self.kernels.kv_cache_write_batch(
                    &self.stream,
                    self.k_conv_bf16 + off,
                    self.v_conv_bf16 + off,
                    ln.k_cache,
                    ln.v_cache,
                    ln.base_pos,
                    ln.rows as i32,
                    kv_dim,
                    ln.cap as i32,
                )
            }
            .map_err(|e| e.to_string())?;
        }

        let window = if is_local {
            tc.sliding_window_size as i32
        } else {
            -1
        };
        let attn_scale = (tc.head_dim as f32).powf(-0.5);
        if tree != 0 && !(tc.head_dim == 128 && tc.num_attention_heads.is_multiple_of(tc.num_key_value_heads)) {
            return Err(String::from("tree verification needs head_dim 128 GQA attention"));
        }
        let mut gated_fused = false;
        // Flash Split-K tiles tokens 8 per block over grid.z, so it covers both verify
        // batches and batched prefill with identical per-row arithmetic.
        if fused_rel {
            self.kernels
                .attention_prefill_mma_relproj_gate(
                    &self.stream,
                    m,
                    self.q_bf16,
                    self.k_caches[eff_id],
                    self.v_caches[eff_id],
                    self.r_bf16,
                    lw.rel_logits_proj,
                    base_pos_ptr,
                    tc.num_attention_heads as i32,
                    tc.num_key_value_heads as i32,
                    tc.rel_extent as i32,
                    window,
                    self.kv_caps[eff_id] as i32,
                    attn_scale,
                    self.gate_bf16,
                    self.sinks_bf16,
                    self.gated_bf16,
                )
                .map_err(|e| e.to_string())?;
            gated_fused = true;
        } else if mma_attn {
            self.kernels
                .attention_prefill_mma(
                    &self.stream,
                    m,
                    self.q_bf16,
                    self.k_caches[eff_id],
                    self.v_caches[eff_id],
                    self.rel_bias_bf16,
                    base_pos_ptr,
                    tc.num_attention_heads as i32,
                    tc.num_key_value_heads as i32,
                    tc.rel_extent as i32,
                    window,
                    self.kv_caps[eff_id] as i32,
                    attn_scale,
                    self.attn_out_f32,
                    self.lse_f32,
                )
                .map_err(|e| e.to_string())?;
        } else if small && tc.head_dim == 128 && tc.num_attention_heads.is_multiple_of(tc.num_key_value_heads) {
            const NUM_SPLITS: i32 = 12;
            let heads = tc.num_attention_heads as u64;
            if multi {
                let descs: Vec<AttnLaneDesc> = lanes
                    .iter()
                    .map(|ln| {
                        let r0 = ln.row0 as u64;
                        let part = r0 * heads * NUM_SPLITS as u64;
                        AttnLaneDesc {
                            q: self.q_bf16 + r0 * q_dim as u64 * 2,
                            k_cache: ln.k_cache,
                            v_cache: ln.v_cache,
                            rel_bias: self.rel_bias_bf16 + r0 * heads * tc.rel_extent as u64 * 2,
                            base_pos: ln.base_pos,
                            page_table: ln.page_table,
                            part_out: self.attn_part_out_f32 + part * 128 * 4,
                            part_m: self.attn_part_m_f32 + part * 4,
                            part_l: self.attn_part_l_f32 + part * 4,
                            kv_cap: ln.cap as i32,
                            pad: 0,
                        }
                    })
                    .collect();
                let ptr = self.lane_desc_push(&descs)?;
                self.kernels
                    .attention_splitk_lanes(
                        &self.stream,
                        ptr,
                        descs.len() as u32,
                        lane_rows as i32,
                        tc.num_attention_heads as i32,
                        tc.num_key_value_heads as i32,
                        tc.rel_extent as i32,
                        window,
                        NUM_SPLITS,
                        attn_scale,
                    )
                    .map_err(|e| e.to_string())?;
            }
            for ln in lanes.iter().filter(|_| !multi) {
                let r0 = ln.row0 as u64;
                let q = self.q_bf16 + r0 * q_dim as u64 * 2;
                let rel = self.rel_bias_bf16 + r0 * heads * tc.rel_extent as u64 * 2;
                let part = r0 * heads * NUM_SPLITS as u64;
                let (po, pm, pl) = (self.attn_part_out_f32 + part * 128 * 4, self.attn_part_m_f32 + part * 4, self.attn_part_l_f32 + part * 4);
                if ln.page_table != 0 {
                    self.kernels.attention_gqa_flash_splitk_paged(
                        &self.stream,
                        ln.rows as i32,
                        q,
                        ln.k_cache,
                        ln.v_cache,
                        rel,
                        ln.base_pos,
                        tc.num_attention_heads as i32,
                        tc.num_key_value_heads as i32,
                        tc.rel_extent as i32,
                        window,
                        1,
                        NUM_SPLITS,
                        attn_scale,
                        po,
                        pm,
                        pl,
                        ln.tree,
                        ln.page_table,
                    )
                } else {
                    self.kernels.attention_gqa_flash_splitk_tree(
                        &self.stream,
                        ln.rows as i32,
                        q,
                        ln.k_cache,
                        ln.v_cache,
                        rel,
                        ln.base_pos,
                        tc.num_attention_heads as i32,
                        tc.num_key_value_heads as i32,
                        tc.rel_extent as i32,
                        window,
                        ln.cap as i32,
                        NUM_SPLITS,
                        attn_scale,
                        po,
                        pm,
                        pl,
                        ln.tree,
                    )
                }
                .map_err(|e| e.to_string())?;
            }
            self.kernels
                .attention_splitk_reduce_gate(
                    &self.stream,
                    m_u32,
                    self.attn_part_out_f32,
                    self.attn_part_m_f32,
                    self.attn_part_l_f32,
                    self.gate_bf16,
                    self.sinks_bf16,
                    tc.num_attention_heads as i32,
                    NUM_SPLITS,
                    self.gated_bf16,
                )
                .map_err(|e| e.to_string())?;
            gated_fused = true;
        } else if tc.head_dim == 128
            && tc.num_attention_heads.is_multiple_of(tc.num_key_value_heads)
            && m_tokens <= MAX_EXACT_PREFILL_B
        {
            const NUM_SPLITS: i32 = 12;
            self.kernels
                .attention_gqa_flash_splitk(
                    &self.stream,
                    m,
                    self.q_bf16,
                    self.k_caches[eff_id],
                    self.v_caches[eff_id],
                    self.rel_bias_bf16,
                    base_pos_ptr,
                    tc.num_attention_heads as i32,
                    tc.num_key_value_heads as i32,
                    tc.rel_extent as i32,
                    window,
                    self.kv_caps[eff_id] as i32,
                    NUM_SPLITS,
                    attn_scale,
                    self.attn_part_out_f32,
                    self.attn_part_m_f32,
                    self.attn_part_l_f32,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .attention_gqa_splitk_reduce(
                    &self.stream,
                    m_u32,
                    self.attn_part_out_f32,
                    self.attn_part_m_f32,
                    self.attn_part_l_f32,
                    tc.num_attention_heads as i32,
                    NUM_SPLITS,
                    self.attn_out_f32,
                    self.lse_f32,
                )
                .map_err(|e| e.to_string())?;
        } else {
            self.kernels
                .attention_gqa_batch(
                    &self.stream,
                    m_u32,
                    self.q_bf16,
                    self.k_caches[eff_id],
                    self.v_caches[eff_id],
                    self.rel_bias_bf16,
                    base_pos_ptr,
                    tc.num_attention_heads as i32,
                    tc.num_key_value_heads as i32,
                    tc.head_dim as i32,
                    tc.rel_extent as i32,
                    window,
                    self.kv_caps[eff_id] as i32,
                    attn_scale,
                    self.attn_out_f32,
                    self.lse_f32,
                )
                .map_err(|e| e.to_string())?;
        }

        if !gated_fused {
            self.kernels
                .gate_sink_batch(
                    &self.stream,
                    self.attn_out_f32,
                    self.gate_bf16,
                    self.lse_f32,
                    self.sinks_bf16,
                    m,
                    tc.num_attention_heads as i32,
                    tc.head_dim as i32,
                    self.gated_bf16,
                )
                .map_err(|e| e.to_string())?;
        }
        if m_tokens <= 8 {
            if let (Some(fp8k), Some(fp8)) = (self.fp8_kernels.as_ref(), self.fp8_dense.as_ref()) {
                let wo = fp8.layers[layer_idx].wo_ud;
                fp8k.linear_fp8_batched_bf16(
                    &self.stream,
                    self.gated_bf16,
                    wo.weight,
                    wo.scale,
                    m,
                    q_dim,
                    h,
                    self.attn_proj_bf16,
                )
                .map_err(|e| e.to_string())?;
            } else {
                self.kernels
                    .linear_bf16_batched(&self.stream, self.gated_bf16, lw.wo_ud, m, q_dim, h, self.attn_proj_bf16)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            self.kernels
                .linear_bf16_batched(&self.stream, self.gated_bf16, lw.wo_ud, m, q_dim, h, self.attn_proj_bf16)
                .map_err(|e| e.to_string())?;
        }
        self.lora_hook(layer_idx, LORA_O, self.gated_bf16, q_dim, self.attn_proj_bf16, m_tokens, LoraOut::Bf16Add)?;
        self.comm
            .all_reduce_bf16(self.attn_proj_bf16, m_tokens * tc.hidden_size, &self.stream)?;
        let h_sconv_scale = (tc.sconv_kernel_size as f32 + 1.0).powf(-0.5);
        if multi {
            let descs: Vec<SconvDesc> = lanes
                .iter()
                .map(|ln| {
                    let off = ln.row0 as u64 * h as u64 * 2;
                    SconvDesc {
                        x: self.attn_proj_bf16 + off,
                        w: lw.attn_sconv,
                        dyn_w: 0,
                        cache: ln.ac,
                        out: self.attn_sconv_bf16 + off,
                        saved: ln.sac,
                        scale: h_sconv_scale,
                        pad: 0,
                    }
                })
                .collect();
            let ptr = self.lane_desc_push(&descs)?;
            self.kernels.sconv_lanes(&self.stream, ptr, descs.len() as u32, lane_rows as i32, h, h).map_err(|e| e.to_string())?;
        }
        for ln in lanes.iter().filter(|_| !multi) {
            let off = ln.row0 as u64 * h as u64 * 2;
            self.enqueue_hidden_sconv(
                ln.rows as i32,
                self.attn_proj_bf16 + off,
                lw.attn_sconv,
                ln.ac,
                h_sconv_scale,
                self.attn_sconv_bf16 + off,
                ln.sac,
                ln.tree,
            )?;
        }

        let is_boundary = layer_idx.is_multiple_of(tc.n_layers_per_attn_res_block);
        let mut mlp_srcs = AttnResSources { ptrs: [0; 16] };
        for i in 0..*num_blocks {
            mlp_srcs.ptrs[i] = self.block_slots[i];
        }
        mlp_srcs.ptrs[*num_blocks] = self.partial_buf;
        let (n_mlp_srcs, addend) = if is_boundary {
            mlp_srcs.ptrs[*num_blocks + 1] = self.attn_sconv_bf16;
            ((*num_blocks + 2) as i32, 0u64)
        } else {
            ((*num_blocks + 1) as i32, self.attn_sconv_bf16)
        };
        // Without loop messages mlp_norm reads attn_res_out directly: fuse it.
        let mut mlp_norm = AttnResNormTargets::default();
        if !has_messages {
            mlp_norm.w[0] = lw.mlp_norm;
            mlp_norm.out[0] = self.mlp_in_bf16;
        }
        self.kernels
            .attn_res_norm_batch(
                &self.stream,
                mlp_srcs,
                n_mlp_srcs,
                addend,
                self.weights.mlp_queries_scaled[layer_idx],
                1,
                m,
                h,
                normalize_vals,
                eps,
                self.attn_res_out_f32,
                mlp_norm,
                eps,
                has_messages,
            )
            .map_err(|e| e.to_string())?;

        let mlp_src_f32 = if has_messages {
            let core_offset = layer_idx - tc.loop_config.core_start;
            let ctrls = lw.controllers.as_ref().unwrap();
            let lq = self.weights.loop_queries_scaled[core_offset];
            let mut bank_srcs = AttnResSources { ptrs: [0; 16] };
            bank_srcs.ptrs[0] = self.bank_slots[0];
            bank_srcs.ptrs[1] = self.bank_slots[1];
            let rank = tc.loop_config.gate_rank as i32;
            self.kernels
                .attn_res_controller_norm_batch(
                    &self.stream,
                    bank_srcs,
                    2,
                    lq[3],
                    m,
                    h,
                    1,
                    eps,
                    self.msg_out_f32,
                    0,
                    self.attn_res_out_f32,
                    self.ctrl_concat_bf16,
                )
                .map_err(|e| e.to_string())?;
            if let (Some(fp8), Some(fp8k), Some(c_fp8)) = (
                self.fp8_dense.as_ref(),
                self.fp8_kernels.as_ref(),
                self.fp8_dense
                    .as_ref()
                    .and_then(|f| f.layers[layer_idx].controllers.as_ref()),
            ) {
                if m_tokens <= 8 {
                    let _ = fp8;
                    let mat = c_fp8.mlp_down;
                    fp8k.linear_fp8_batched_bf16(
                        &self.stream,
                        self.ctrl_concat_bf16,
                        mat.weight,
                        mat.scale,
                        m,
                        2 * h,
                        rank,
                        self.ctrl_latent_bf16,
                    )
                    .map_err(|e| e.to_string())?;
                } else {
                    self.kernels
                        .linear_bf16_batched(
                            &self.stream,
                            self.ctrl_concat_bf16,
                            ctrls.mlp.down,
                            m,
                            2 * h,
                            rank,
                            self.ctrl_latent_bf16,
                        )
                        .map_err(|e| e.to_string())?;
                }
            } else {
                self.kernels
                    .linear_bf16_batched(
                        &self.stream,
                        self.ctrl_concat_bf16,
                        ctrls.mlp.down,
                        m,
                        2 * h,
                        rank,
                        self.ctrl_latent_bf16,
                    )
                    .map_err(|e| e.to_string())?;
            }
            self.kernels
                .controller_mix_apply_batch(
                    &self.stream,
                    0,
                    self.attn_res_out_f32,
                    self.msg_out_f32,
                    self.ctrl_latent_bf16,
                    ctrls.mlp.gain,
                    ctrls.mlp.forget,
                    m,
                    h,
                    rank,
                    self.ctrl_out_f32,
                )
                .map_err(|e| e.to_string())?;
            self.ctrl_out_f32
        } else {
            self.attn_res_out_f32
        };

        if has_messages {
            self.kernels
                .rms_norm_f32_to_bf16(&self.stream, m_u32, mlp_src_f32, lw.mlp_norm, h, eps, self.mlp_in_bf16)
                .map_err(|e| e.to_string())?;
        }

        self.kernels
            .linear_f32_batched(
                &self.stream,
                self.mlp_in_bf16,
                lw.gate_weight,
                m,
                h,
                tc.n_routed_experts as i32,
                self.router_logits_f32,
            )
            .map_err(|e| e.to_string())?;
        self.lora_hook(layer_idx, LORA_ROUTER, self.mlp_in_bf16, h, self.router_logits_f32, m_tokens, LoraOut::F32Add)?;
        self.kernels
            .moe_route_topk8_batch(
                &self.stream,
                m_u32,
                self.router_logits_f32,
                lw.gate_bias,
                tc.n_routed_experts as i32,
                tc.route_scale,
                self.topk_ids_i32,
                self.topk_weights_f32,
            )
            .map_err(|e| e.to_string())?;

        // routed-expert LoRA rides the grouped kernels' pre-activation epilogue: no MMA /
        // native expert prefill for adapted layers
        let moe_lora = self.lora_moe_any(layer_idx);
        let dgu = self.lora_moe_gu(layer_idx, m_tokens)?;
        if m_tokens > MAX_VERIFY_B
            && self.kernels.mma_prefill()
            && self.kernels.native_moe_prefill()
            && !moe_lora
        {
            // Batched prefill on native block-scaled tensor cores with the checkpoint's
            // required activation quantization (BARE_BF16_MOE_PREFILL=1 opts out).
            self.enqueue_moe_native(m_tokens, lw.experts)?;
        } else {
            match lw.experts {
                GpuExperts::Nvfp4 {
                    w13_weight,
                    w13_scale,
                    w13_amax,
                    w13_outer_denom,
                    w2_weight,
                    w2_scale,
                    w2_amax,
                    w2_outer_denom,
                } => {
                    if m_tokens > MAX_VERIFY_B && self.kernels.mma_prefill() && !moe_lora {
                        let max_work =
                            InklingKernels::moe_mma_max_work(tc.n_routed_experts, m_tokens) as u32;
                        self.kernels
                            .moe_group_experts_mma(
                                &self.stream,
                                self.topk_ids_i32,
                                m,
                                tc.n_routed_experts as i32,
                                self.moe_sorted_slots,
                                self.moe_work,
                                self.moe_num_unique,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .moe_w13_mma(
                                &self.stream,
                                false,
                                max_work,
                                self.mlp_in_bf16,
                                w13_weight,
                                w13_scale,
                                w13_amax,
                                w13_outer_denom,
                                self.moe_sorted_slots,
                                self.moe_work,
                                self.moe_num_unique,
                                self.topk_weights_f32,
                                h,
                                tc.intermediate_size as i32,
                                tc.mlp_gate_softcap,
                                tc.mlp_up_softcap,
                                self.moe_act_bf16,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .moe_w2_mma(
                                &self.stream,
                                false,
                                max_work,
                                self.moe_act_bf16,
                                w2_weight,
                                w2_scale,
                                w2_amax,
                                w2_outer_denom,
                                self.moe_sorted_slots,
                                self.moe_work,
                                self.moe_num_unique,
                                h,
                                tc.intermediate_size as i32,
                                self.moe_w2_part_f32,
                            )
                            .map_err(|e| e.to_string())?;
                    } else {
                        let max_groups = self.enqueue_moe_grouping(m_tokens)?;
                        // Batched prefill shares each group's input rows through shared memory.
                        let stage_moe = m_tokens > MAX_VERIFY_B
                            && InklingKernels::moe_stage_fits(h)
                            && InklingKernels::moe_stage_fits(tc.intermediate_size as i32);
                        self.kernels
                            .moe_nvfp4_w13_grouped_lora(
                                &self.stream,
                                max_groups,
                                stage_moe,
                                self.mlp_in_bf16,
                                w13_weight,
                                w13_scale,
                                w13_amax,
                                w13_outer_denom,
                                self.moe_unique_e,
                                self.moe_group_counts,
                                self.moe_group_slots,
                                self.moe_num_unique,
                                self.topk_weights_f32,
                                h,
                                tc.intermediate_size as i32,
                                tc.mlp_gate_softcap,
                                tc.mlp_up_softcap,
                                self.moe_act_bf16,
                                dgu,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .moe_nvfp4_w2_grouped(
                                &self.stream,
                                max_groups,
                                stage_moe,
                                self.moe_act_bf16,
                                w2_weight,
                                w2_scale,
                                w2_amax,
                                w2_outer_denom,
                                self.moe_unique_e,
                                self.moe_group_counts,
                                self.moe_group_slots,
                                self.moe_num_unique,
                                h,
                                tc.intermediate_size as i32,
                                self.moe_w2_part_f32,
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    self.kernels
                        .moe_w2_reduce(
                            &self.stream,
                            self.moe_w2_part_f32,
                            self.moe_tok_perm_i32,
                            m,
                            h,
                            self.mlp_proj_bf16,
                        )
                        .map_err(|e| e.to_string())?;
                }
                GpuExperts::Mxfp8 {
                    w13_weight,
                    w13_scale,
                    w2_weight,
                    w2_scale,
                } => {
                    if m_tokens > MAX_VERIFY_B && self.kernels.mma_prefill() && !moe_lora {
                        let max_work =
                            InklingKernels::moe_mma_max_work(tc.n_routed_experts, m_tokens) as u32;
                        self.kernels
                            .moe_group_experts_mma(
                                &self.stream,
                                self.topk_ids_i32,
                                m,
                                tc.n_routed_experts as i32,
                                self.moe_sorted_slots,
                                self.moe_work,
                                self.moe_num_unique,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .moe_w13_mma(
                                &self.stream,
                                true,
                                max_work,
                                self.mlp_in_bf16,
                                w13_weight,
                                w13_scale,
                                0,
                                0,
                                self.moe_sorted_slots,
                                self.moe_work,
                                self.moe_num_unique,
                                self.topk_weights_f32,
                                h,
                                tc.intermediate_size as i32,
                                tc.mlp_gate_softcap,
                                tc.mlp_up_softcap,
                                self.moe_act_bf16,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .moe_w2_mma(
                                &self.stream,
                                true,
                                max_work,
                                self.moe_act_bf16,
                                w2_weight,
                                w2_scale,
                                0,
                                0,
                                self.moe_sorted_slots,
                                self.moe_work,
                                self.moe_num_unique,
                                h,
                                tc.intermediate_size as i32,
                                self.moe_w2_part_f32,
                            )
                            .map_err(|e| e.to_string())?;
                    } else {
                        let max_groups = self.enqueue_moe_grouping(m_tokens)?;
                        self.kernels
                            .moe_mxfp8_w13_grouped_lora(
                                &self.stream,
                                max_groups,
                                self.mlp_in_bf16,
                                w13_weight,
                                w13_scale,
                                self.moe_unique_e,
                                self.moe_group_counts,
                                self.moe_group_slots,
                                self.moe_num_unique,
                                self.topk_weights_f32,
                                h,
                                tc.intermediate_size as i32,
                                tc.mlp_gate_softcap,
                                tc.mlp_up_softcap,
                                self.moe_act_bf16,
                                dgu,
                            )
                            .map_err(|e| e.to_string())?;
                        self.kernels
                            .moe_mxfp8_w2_grouped(
                                &self.stream,
                                max_groups,
                                self.moe_act_bf16,
                                w2_weight,
                                w2_scale,
                                self.moe_unique_e,
                                self.moe_group_counts,
                                self.moe_group_slots,
                                self.moe_num_unique,
                                h,
                                tc.intermediate_size as i32,
                                self.moe_w2_part_f32,
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    self.kernels
                        .moe_w2_reduce(
                            &self.stream,
                            self.moe_w2_part_f32,
                            self.moe_tok_perm_i32,
                            m,
                            h,
                            self.mlp_proj_bf16,
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
        }

        self.lora_moe_down(layer_idx, m_tokens)?;
        self.comm
            .all_reduce_bf16(self.mlp_proj_bf16, m_tokens * tc.hidden_size, &self.stream)?;
        if multi {
            let descs: Vec<SconvDesc> = lanes
                .iter()
                .map(|ln| {
                    let off = ln.row0 as u64 * h as u64 * 2;
                    SconvDesc {
                        x: self.mlp_proj_bf16 + off,
                        w: lw.mlp_sconv,
                        dyn_w: 0,
                        cache: ln.mc,
                        out: self.mlp_sconv_bf16 + off,
                        saved: ln.smc,
                        scale: h_sconv_scale,
                        pad: 0,
                    }
                })
                .collect();
            let ptr = self.lane_desc_push(&descs)?;
            self.kernels.sconv_lanes(&self.stream, ptr, descs.len() as u32, lane_rows as i32, h, h).map_err(|e| e.to_string())?;
        }
        for ln in lanes.iter().filter(|_| !multi) {
            let off = ln.row0 as u64 * h as u64 * 2;
            self.enqueue_hidden_sconv(
                ln.rows as i32,
                self.mlp_proj_bf16 + off,
                lw.mlp_sconv,
                ln.mc,
                h_sconv_scale,
                self.mlp_sconv_bf16 + off,
                ln.smc,
                ln.tree,
            )?;
        }

        let mh = m * h;
        if is_boundary {
            self.kernels
                .copy_bf16(&self.stream, self.partial_buf, self.block_slots[*num_blocks], mh)
                .map_err(|e| e.to_string())?;
            *num_blocks += 1;
            self.kernels
                .residual_add2(
                    &self.stream,
                    self.attn_sconv_bf16,
                    self.mlp_sconv_bf16,
                    mh,
                    self.partial_buf,
                )
                .map_err(|e| e.to_string())?;
        } else {
            self.kernels
                .residual_add3(
                    &self.stream,
                    self.partial_buf,
                    self.attn_sconv_bf16,
                    self.mlp_sconv_bf16,
                    mh,
                    self.partial_buf,
                )
                .map_err(|e| e.to_string())?;
        }

        Ok(())
    }

    fn enqueue_verify_block(&self, m_tokens: usize, tree: u64) -> Result<(), String> {
        let tc = &self.cfg.text_config;
        let m_u32 = m_tokens as u32;
        let h = tc.hidden_size as i32;

        self.kernels
            .embed_lookup_batch(
                &self.stream,
                m_u32,
                self.weights.embed,
                self.weights.embed_norm,
                self.batch_tok_ids.as_device_ptr(),
                h,
                tc.rms_norm_eps,
                self.partial_buf,
            )
            .map_err(|e| e.to_string())?;

        self.enqueue_forward_from_partial(m_tokens, LmHead::AllRows, tree)
    }

    fn enqueue_forward_from_partial(&self, m_tokens: usize, lm: LmHead, tree: u64) -> Result<(), String> {
        let tc = &self.cfg.text_config;
        let m = m_tokens as i32;
        let h = tc.hidden_size as i32;
        let mh = m * h;
        let base_pos_ptr = self.batch_base_pos.as_device_ptr();

        let mut num_blocks = 0usize;
        let cs = tc.loop_config.core_start;
        let ce = tc.loop_config.core_end;
        let mut visit = 0usize;

        for l in 0..cs {
            if visit == 5 {
                self.capture_tap(self.partial_buf, 0, m_tokens)?;
            }
            self.enqueue_layer_batch(l, 0, m_tokens, base_pos_ptr, &mut num_blocks, false, tree)?;
            visit += 1;
        }

        let prelude_num_blocks = num_blocks;
        self.kernels
            .copy_bf16(&self.stream, self.partial_buf, self.prelude_partial_buf, mh)
            .map_err(|e| e.to_string())?;

        for pass_idx in 0..tc.loop_config.num_passes {
            if pass_idx > 0 {
                self.kernels
                    .copy_bf16(
                        &self.stream,
                        self.block_slots[prelude_num_blocks + 1],
                        self.bank_slots[0],
                        mh,
                    )
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .copy_bf16(&self.stream, self.partial_buf, self.bank_slots[1], mh)
                    .map_err(|e| e.to_string())?;
                self.kernels
                    .copy_bf16(&self.stream, self.prelude_partial_buf, self.partial_buf, mh)
                    .map_err(|e| e.to_string())?;
                num_blocks = prelude_num_blocks;
            }
            for l in cs..ce {
                if visit == 23 {
                    self.capture_tap(self.partial_buf, 1, m_tokens)?;
                } else if visit == 41 {
                    self.capture_tap(self.partial_buf, 2, m_tokens)?;
                }
                self.enqueue_layer_batch(l, pass_idx, m_tokens, base_pos_ptr, &mut num_blocks, pass_idx > 0, tree)?;
                visit += 1;
            }
        }

        for l in ce..tc.num_hidden_layers {
            self.enqueue_layer_batch(l, 0, m_tokens, base_pos_ptr, &mut num_blocks, false, tree)?;
        }

        let mut out_srcs = AttnResSources { ptrs: [0; 16] };
        for i in 0..num_blocks {
            out_srcs.ptrs[i] = self.block_slots[i];
        }
        out_srcs.ptrs[num_blocks] = self.partial_buf;
        let final_norm = AttnResNormTargets { w: [self.weights.norm, 0, 0], out: [self.final_hidden_bf16, 0, 0] };
        self.kernels
            .attn_res_norm_batch(
                &self.stream,
                out_srcs,
                (num_blocks + 1) as i32,
                0,
                self.weights.output_query_scaled,
                1,
                m,
                h,
                if tc.attn_res_normalize_values { 1 } else { 0 },
                tc.rms_norm_eps,
                self.attn_res_out_f32,
                final_norm,
                tc.rms_norm_eps,
                false,
            )
            .map_err(|e| e.to_string())?;

        self.capture_tap(self.final_hidden_bf16, 3, m_tokens)?;

        // Per-row LM-head arithmetic does not depend on how many rows run, so the
        // last-row-only head of a prefill chunk matches the all-rows verify head.
        let (lm_src, lm_rows) = match lm {
            LmHead::AllRows => (self.final_hidden_bf16, m),
            LmHead::LastRow => (self.final_hidden_bf16 + ((m_tokens - 1) * tc.hidden_size * 2) as u64, 1),
            LmHead::Skip => return Ok(()),
        };
        let lm_row0 = if matches!(lm, LmHead::LastRow) {
            m_tokens - 1
        } else {
            0
        };
        if lm_rows <= 8 {
            if let (Some(fp8k), Some(fp8)) = (self.fp8_kernels.as_ref(), self.fp8_dense.as_ref()) {
                fp8k.linear_fp8_batched_f32(
                    &self.stream,
                    lm_src,
                    fp8.unembed.weight,
                    fp8.unembed.scale,
                    lm_rows,
                    h,
                    tc.vocab_size as i32,
                    self.logits_f32,
                )
                .map_err(|e| e.to_string())?;
            } else {
                self.kernels
                    .linear_f32_batched(
                        &self.stream,
                        lm_src,
                        self.weights.unembed,
                        lm_rows,
                        h,
                        tc.vocab_size as i32,
                        self.logits_f32,
                    )
                    .map_err(|e| e.to_string())?;
            }
        } else {
            self.kernels
                .linear_f32_batched(
                    &self.stream,
                    lm_src,
                    self.weights.unembed,
                    lm_rows,
                    h,
                    tc.vocab_size as i32,
                    self.logits_f32,
                )
                .map_err(|e| e.to_string())?;
        }
        self.lora_unembed(lm_src, self.logits_f32, lm_rows as usize, lm_row0)?;
        self.kernels
            .softcap_mask_batch(
                &self.stream,
                self.logits_f32,
                lm_rows,
                tc.vocab_size as i32,
                tc.unpadded_vocab_size as i32,
                tc.final_logit_softcapping,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .argmax_rows_f32(
                &self.stream,
                lm_rows as u32,
                self.logits_f32,
                tc.vocab_size as i32,
                self.batch_argmax_ids.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;

        Ok(())
    }

    fn ensure_verify_graph(&mut self, m_tokens: usize) -> Result<(), String> {
        if self.verify_graphs[m_tokens].is_some() {
            return Ok(());
        }
        let mut capture_err: Option<String> = None;
        let graph = CudaGraphExec::capture(&self.stream, || {
            if let Err(e) = self.enqueue_verify_block(m_tokens, 0) {
                capture_err = Some(e);
                return Err(bare_cuda::CudaError {
                    code: -1,
                    name: String::from("CAPTURE_ABORT"),
                    message: String::from("enqueue_verify_block failed"),
                    op: "enqueue_verify_block",
                });
            }
            Ok(())
        })
        .map_err(|e| capture_err.unwrap_or_else(|| e.to_string()))?;
        self.graph_captures += 1;
        self.verify_graphs[m_tokens] = Some(graph);
        Ok(())
    }

    /// Captures (without executing) the verify CUDA graphs for each batch size in `ms`.
    /// Verify graphs read token ids and base position from device buffers, so they are
    /// position-agnostic and safe to capture ahead of the decode loop.
    pub fn prewarm_verify_graphs(&mut self, ms: impl IntoIterator<Item = usize>) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        for m in ms {
            if !(1..=8).contains(&m) {
                return Err(format!("prewarm_verify_graphs expects 1..=8 tokens, got {m}"));
            }
            self.ensure_verify_graph(m)?;
        }
        Ok(())
    }

    /// Runs a batched M=1..8 verification pass at `self.pos` without advancing `self.pos`.
    /// Uses CUDA Graph capture for M=8 and returns `(argmax_ids [m], taps_bf16_dev_ptr)`.
    pub fn verify_block_argmax(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, u64), String> {
        let m_tokens = tokens.len();
        if m_tokens == 0 || m_tokens > 8 {
            return Err(format!("verify_block_argmax expects 1..=8 tokens, got {m_tokens}"));
        }
        if self.pos + m_tokens > self.max_seq_len {
            return Err(format!(
                "sequence length {} exceeded max_seq_len {}",
                self.pos + m_tokens,
                self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(self.pos + m_tokens)?;
        unsafe {
            let ids = self.batch_tok_ids.as_host_slice_mut::<i32>();
            for (i, &tok) in tokens.iter().enumerate() {
                ids[i] = tok as i32;
            }
            self.batch_base_pos.as_host_slice_mut::<i32>()[0] = self.pos as i32;
        }

        self.ensure_verify_graph(m_tokens)?;
        self.verify_graphs[m_tokens]
            .as_ref()
            .unwrap()
            .launch(&self.stream)
            .map_err(|e| e.to_string())?;

        self.stream.synchronize().map_err(|e| e.to_string())?;
        let argmax_ids = unsafe {
            let s = self.batch_argmax_ids.as_host_slice::<i32>();
            s[..m_tokens].iter().map(|&v| v as u32).collect()
        };
        Ok((argmax_ids, self.taps_bf16))
    }

    /// Multimodal batched chunk forward: replaces `embed_overrides` `(slot_in_chunk, gpu_bf16_ptr)`
    /// in `partial_buf` before running all 48 effective passes.
    pub fn verify_block_argmax_with_embeds(
        &mut self,
        tokens: &[u32],
        embed_overrides: &[(usize, u64)],
    ) -> Result<(Vec<u32>, u64), String> {
        let m_tokens = tokens.len();
        if m_tokens == 0 || m_tokens > 8 {
            return Err(format!("verify_block_argmax_with_embeds expects 1..=8 tokens, got {m_tokens}"));
        }
        if self.pos + m_tokens > self.max_seq_len {
            return Err(format!(
                "sequence length {} exceeded max_seq_len {}",
                self.pos + m_tokens,
                self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(self.pos + m_tokens)?;
        unsafe {
            let ids = self.batch_tok_ids.as_host_slice_mut::<i32>();
            for (i, &tok) in tokens.iter().enumerate() {
                ids[i] = tok as i32;
            }
            self.batch_base_pos.as_host_slice_mut::<i32>()[0] = self.pos as i32;
        }
        let h = self.cfg.text_config.hidden_size as i32;
        self.kernels
            .embed_lookup_batch(
                &self.stream,
                m_tokens as u32,
                self.weights.embed,
                self.weights.embed_norm,
                self.batch_tok_ids.as_device_ptr(),
                h,
                self.cfg.text_config.rms_norm_eps,
                self.partial_buf,
            )
            .map_err(|e| e.to_string())?;
        for &(slot, src_ptr) in embed_overrides {
            self.kernels
                .copy_bf16(
                    &self.stream,
                    src_ptr,
                    self.partial_buf + (slot * h as usize * 2) as u64,
                    h,
                )
                .map_err(|e| e.to_string())?;
        }
        self.enqueue_forward_from_partial(m_tokens, LmHead::AllRows, 0)?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let argmax_ids = unsafe {
            let s = self.batch_argmax_ids.as_host_slice::<i32>();
            s[..m_tokens].iter().map(|&v| v as u32).collect()
        };
        Ok((argmax_ids, self.taps_bf16))
    }

    /// Sets the prefill chunk size (clamped to `1..=MAX_PREFILL_B`; prefill further caps it
    /// at `prefill_capacity()`, or MAX_EXACT_PREFILL_B on the exact path). Chunks <= 8 use the
    /// speculative verify path (CUDA graphs, all-row LM head); larger chunks use batched
    /// prefill. Both produce bit-identical KV, taps and final logits.
    pub fn set_prefill_chunk(&mut self, n: usize) {
        self.prefill_chunk = n.clamp(1, MAX_PREFILL_B);
    }

    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Rows the batched-prefill scratch was sized for at load (MAX_PREFILL_B when the
    /// memory budget allowed it, else DEFAULT_PREFILL_B).
    pub fn prefill_capacity(&self) -> usize {
        self.max_prefill_b
    }

    /// Bytes of the engine's device arena (conv state and per-batch scratch).
    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    /// `true` runs batched prefill on the bit-exact CUDA-core kernels (KV, logits and greedy
    /// output identical to 8-token chunks); `false` (default) uses tensor-core MMA kernels.
    /// Speculative verify / decode (M <= 8) is unaffected either way.
    /// Largest batched-prefill chunk the current path supports: the rows the scratch was
    /// sized for (MAX_PREFILL_B or DEFAULT_PREFILL_B) on the tensor-core path (in-kernel
    /// relative bias, no split-K scratch), else MAX_EXACT_PREFILL_B.
    fn max_prefill_rows(&self) -> usize {
        let tc = &self.cfg.text_config;
        let tensor_core = self.kernels.mma_prefill()
            && tc.head_dim == 128
            && tc.num_attention_heads.is_multiple_of(tc.num_key_value_heads)
            && tc.d_rel == 16
            && tc.rel_extent.is_multiple_of(8);
        if tensor_core { self.max_prefill_b } else { MAX_EXACT_PREFILL_B }
    }

    /// Batched-prefill MoE (M > 8) on native block-scaled tensor cores: quantize the MoE
    /// input per hf_quant_config.json (NVFP4 fouroversix_mae / MXFP8), group slots into
    /// 256-slot expert work items, W13 + gated activation, quantize the activation, W2 to
    /// BF16 per-slot partials, deterministic top-k sum into `mlp_proj_bf16`.
    fn enqueue_moe_native(&self, m_tokens: usize, experts: GpuExperts) -> Result<(), String> {
        let tc = &self.cfg.text_config;
        let (m, h, inter) = (m_tokens as i32, tc.hidden_size as i32, tc.intermediate_size as i32);
        let slots = (m_tokens * tc.num_experts_per_tok) as u32;
        let max_work = InklingKernels::moe_native_max_work(tc.n_routed_experts, m_tokens) as u32;
        let e = |r: Result<(), bare_cuda::CudaError>| r.map_err(|e| e.to_string());
        let k = &self.kernels;
        let st = &self.stream;
        e(k.moe_group_experts_native(st, self.topk_ids_i32, m, tc.n_routed_experts as i32, self.moe_sorted_slots, self.moe_work, self.moe_num_unique))?;
        match experts {
            GpuExperts::Nvfp4 { w13_weight, w13_scale, w13_amax, w13_outer_denom, w2_weight, w2_scale, w2_amax, w2_outer_denom } => {
                e(k.quantize_nvfp4_fouroversix(st, m_tokens as u32, self.mlp_in_bf16, h, self.moe_xq, self.moe_xs, self.moe_xunit))?;
                e(k.moe_w13_native(
                    st, false, max_work, self.moe_xq, self.moe_xs, self.moe_xunit, w13_weight, w13_scale, w13_amax,
                    w13_outer_denom, self.moe_sorted_slots, self.moe_work, self.moe_num_unique, self.topk_weights_f32,
                    h, inter, tc.mlp_gate_softcap, tc.mlp_up_softcap, self.moe_act_bf16,
                ))?;
                e(k.quantize_nvfp4_fouroversix(st, slots, self.moe_act_bf16, inter, self.moe_aq, self.moe_as, self.moe_aunit))?;
                e(k.moe_w2_native(
                    st, false, max_work, self.moe_aq, self.moe_as, self.moe_aunit, w2_weight, w2_scale, w2_amax,
                    w2_outer_denom, self.moe_sorted_slots, self.moe_work, self.moe_num_unique, h, inter, self.moe_w2_part_f32,
                ))?;
            }
            GpuExperts::Mxfp8 { w13_weight, w13_scale, w2_weight, w2_scale } => {
                e(k.quantize_mxfp8(st, m_tokens as u32, self.mlp_in_bf16, h, self.moe_xq, self.moe_xs))?;
                e(k.moe_w13_native(
                    st, true, max_work, self.moe_xq, self.moe_xs, 0, w13_weight, w13_scale, 0, 0, self.moe_sorted_slots,
                    self.moe_work, self.moe_num_unique, self.topk_weights_f32, h, inter, tc.mlp_gate_softcap,
                    tc.mlp_up_softcap, self.moe_act_bf16,
                ))?;
                e(k.quantize_mxfp8(st, slots, self.moe_act_bf16, inter, self.moe_aq, self.moe_as))?;
                e(k.moe_w2_native(
                    st, true, max_work, self.moe_aq, self.moe_as, 0, w2_weight, w2_scale, 0, 0, self.moe_sorted_slots,
                    self.moe_work, self.moe_num_unique, h, inter, self.moe_w2_part_f32,
                ))?;
            }
        }
        e(k.moe_w2_reduce_bf16parts(st, self.moe_w2_part_f32, m_tokens as u32, h, self.mlp_proj_bf16))
    }

    /// Native block-scaled MoE for batched prefill on/off (on by default unless
    /// `BARE_BF16_MOE_PREFILL=1`); off runs the BF16-activation tensor-core MoE.
    pub fn set_native_moe_prefill(&mut self, on: bool) {
        self.kernels.set_native_moe_prefill(on);
    }

    pub fn set_exact_prefill(&mut self, exact: bool) {
        self.kernels.set_mma_prefill(!exact);
    }

    pub fn exact_prefill(&self) -> bool {
        !self.kernels.mma_prefill()
    }

    /// Logits of the last prompt token after `prefill_chunked`.
    pub fn prefill_logits(&self) -> &[f32] {
        self.logits_row_slice(self.prefill_logits_row)
    }

    /// One batched-prefill chunk of `1..=MAX_PREFILL_B` tokens at `self.pos`, run eagerly
    /// (the GPU work per chunk dwarfs launch cost, and launches overlap with execution).
    /// Returns the argmax of the last row when `last` is set (else 0) and the taps pointer.
    fn prefill_batch(
        &mut self,
        tokens: &[u32],
        embed_overrides: &[(usize, u64)],
        last: bool,
    ) -> Result<(u32, u64), String> {
        let m_tokens = tokens.len();
        let max_rows = self.max_prefill_rows();
        if m_tokens == 0 || m_tokens > max_rows {
            return Err(format!("prefill_batch expects 1..={max_rows} tokens, got {m_tokens}"));
        }
        if self.pos + m_tokens > self.max_seq_len {
            return Err(format!(
                "sequence length {} exceeded max_seq_len {}",
                self.pos + m_tokens,
                self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(self.pos + m_tokens)?;
        unsafe {
            let ids = self.batch_tok_ids.as_host_slice_mut::<i32>();
            for (i, &tok) in tokens.iter().enumerate() {
                ids[i] = tok as i32;
            }
            self.batch_base_pos.as_host_slice_mut::<i32>()[0] = self.pos as i32;
        }
        let h = self.cfg.text_config.hidden_size as i32;
        self.kernels
            .embed_lookup_batch(
                &self.stream,
                m_tokens as u32,
                self.weights.embed,
                self.weights.embed_norm,
                self.batch_tok_ids.as_device_ptr(),
                h,
                self.cfg.text_config.rms_norm_eps,
                self.partial_buf,
            )
            .map_err(|e| e.to_string())?;
        for &(slot, src_ptr) in embed_overrides {
            self.kernels
                .copy_bf16(&self.stream, src_ptr, self.partial_buf + (slot * h as usize * 2) as u64, h)
                .map_err(|e| e.to_string())?;
        }
        let lm = if last { LmHead::LastRow } else { LmHead::Skip };
        self.enqueue_forward_from_partial(m_tokens, lm, 0)?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let tok = if last {
            unsafe { self.batch_argmax_ids.as_host_slice::<i32>()[0] as u32 }
        } else {
            0
        };
        Ok((tok, self.taps_bf16))
    }

    /// Chunked prefill supporting optional visual embedding spans
    /// `(start_tok_idx, gpu_ptr, count)`. Returns the greedy next token; its logits are
    /// available from `prefill_logits()`.
    pub fn prefill_chunked(
        &mut self,
        tokens: &[u32],
        visual_spans: &[(usize, u64, usize)],
        mut on_chunk: impl FnMut(&InklingEngine, usize, u64, usize) -> Result<(), String>,
    ) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err(String::from("prefill_chunked: empty tokens"));
        }
        let h_bytes = self.cfg.text_config.hidden_size * 2;
        let chunk_len = self.prefill_chunk.min(self.max_prefill_rows());
        let n_chunks = tokens.len().div_ceil(chunk_len);
        let mut last_tok = 0u32;
        let mut offset = 0usize;
        for (ci, chunk) in tokens.chunks(chunk_len).enumerate() {
            let is_last = ci + 1 == n_chunks;
            let base_pos = self.pos;
            let mut overrides = Vec::new();
            for (slot, _) in chunk.iter().enumerate() {
                let tok_idx = offset + slot;
                for &(vis_start, vis_ptr, vis_len) in visual_spans {
                    if tok_idx >= vis_start && tok_idx < vis_start + vis_len {
                        let row_off = (tok_idx - vis_start) * h_bytes;
                        overrides.push((slot, vis_ptr + row_off as u64));
                    }
                }
            }
            let taps = if chunk_len <= MAX_VERIFY_B {
                let (argmax_ids, taps) = if overrides.is_empty() {
                    self.verify_block_argmax(chunk)?
                } else {
                    self.verify_block_argmax_with_embeds(chunk, &overrides)?
                };
                last_tok = *argmax_ids.last().unwrap();
                self.prefill_logits_row = chunk.len() - 1;
                taps
            } else {
                let (tok, taps) = self.prefill_batch(chunk, &overrides, is_last)?;
                if is_last {
                    last_tok = tok;
                    self.prefill_logits_row = 0;
                }
                taps
            };
            // Convolution kernels dispatch on the actual row count. A short final
            // chunk uses verify save slots even when submitted through prefill_batch.
            if chunk.len() <= MAX_VERIFY_B {
                self.commit_prefill_chunk(chunk.len())?;
            } else {
                // Batched prefill updated the conv states in place.
                self.pos += chunk.len();
            }
            self.record_committed_tokens(chunk, !visual_spans.is_empty());
            self.record_prefill(chunk.len());
            on_chunk(self, base_pos, taps, chunk.len())?;
            offset += chunk.len();
        }
        Ok(last_tok)
    }

    pub fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.prefill_counter = Some(counter);
    }

    fn record_prefill(&self, tokens: usize) {
        if let Some(counter) = &self.prefill_counter {
            counter.fetch_add(tokens as u64, Ordering::Relaxed);
        }
    }

    /// The live KV caches in the `KvPtrs` table the tree compaction kernels read.
    fn fill_kv_ptrs(&mut self) -> Result<(), String> {
        let n_layers = self.k_caches.len();
        if n_layers > 64 {
            return Err(format!("tree commit supports <= 64 KV layers, got {n_layers}"));
        }
        unsafe {
            let kp = &mut *(self.kv_ptrs.as_host_slice_mut::<u8>().as_mut_ptr() as *mut KvPtrs);
            for i in 0..n_layers {
                kp.k[i] = self.k_caches[i];
                kp.v[i] = self.v_caches[i];
                kp.cap[i] = self.kv_caps[i] as i32;
            }
        }
        Ok(())
    }

    /// Verify block + device greedy acceptance + commit (conv states, and for a tree the
    /// KV / taps compaction), all on the stream with no host step in between.
    fn enqueue_verify_accept(&self, m_tokens: usize, tree: u64) -> Result<(), String> {
        self.enqueue_verify_block(m_tokens, tree)?;
        let tc = &self.cfg.text_config;
        let state = self.accept_state.as_device_ptr();
        self.kernels
            .accept_greedy(
                &self.stream,
                self.batch_tok_ids.as_device_ptr(),
                tree,
                self.batch_argmax_ids.as_device_ptr(),
                self.accept_params.as_device_ptr(),
                state,
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .conv_commit_dev(&self.stream, self.conv_commit_table.as_device_ptr(), 4 * self.k_caches.len() as u32, state)
            .map_err(|e| e.to_string())?;
        if tree != 0 {
            self.kernels
                .tree_commit_compact_dev(
                    &self.stream,
                    self.kv_ptrs.as_device_ptr(),
                    self.k_caches.len() as i32,
                    self.batch_base_pos.as_device_ptr(),
                    (tc.num_key_value_heads * tc.head_dim) as i32,
                    state,
                    self.taps_bf16,
                    (4 * tc.hidden_size) as i32,
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn ensure_fused_graph(&mut self, m_tokens: usize, is_tree: bool) -> Result<(), String> {
        let k = is_tree as usize;
        if self.fused_graphs[k][m_tokens].is_some() {
            return Ok(());
        }
        let tree = if is_tree { self.tree_meta.as_device_ptr() } else { 0 };
        let mut capture_err: Option<String> = None;
        let graph = CudaGraphExec::capture(&self.stream, || {
            if let Err(e) = self.enqueue_verify_accept(m_tokens, tree) {
                capture_err = Some(e);
                return Err(bare_cuda::CudaError {
                    code: -1,
                    name: String::from("CAPTURE_ABORT"),
                    message: String::from("enqueue_verify_accept failed"),
                    op: "enqueue_verify_accept",
                });
            }
            Ok(())
        })
        .map_err(|e| capture_err.unwrap_or_else(|| e.to_string()))?;
        self.graph_captures += 1;
        self.fused_graphs[k][m_tokens] = Some(graph);
        Ok(())
    }

    /// Captures the fused verify + accept + commit graphs for the given (node count,
    /// is_tree) pairs ahead of decoding.
    pub fn prewarm_accept_graphs(&mut self, ms: impl IntoIterator<Item = (usize, bool)>) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        for (m, t) in ms {
            if !(1..=MAX_VERIFY_B).contains(&m) {
                return Err(format!("prewarm_accept_graphs expects 1..=8 nodes, got {m}"));
            }
            self.ensure_fused_graph(m, t)?;
        }
        Ok(())
    }

    /// Verifies `tokens` (a chain, or a token tree when `parents` is given) at `self.pos`,
    /// accepts greedily on the device (stop at a mismatch, a leaf, `eos`, or after
    /// `budget` emitted tokens) and commits the accepted path, in one graph launch with a
    /// single host synchronization. Bit-identical to `verify_*_argmax` + the host walk +
    /// `commit_verified*`. Advances `self.pos` and the resident history.
    pub fn verify_accept_commit(
        &mut self,
        tokens: &[u32],
        parents: Option<&[i32]>,
        eos: u32,
        budget: usize,
    ) -> Result<AcceptOutcome, String> {
        let m_tokens = tokens.len();
        if m_tokens == 0 || m_tokens > MAX_VERIFY_B || budget == 0 {
            return Err(format!("verify_accept_commit expects 1..=8 tokens and a budget, got {m_tokens} / {budget}"));
        }
        if self.pos + m_tokens > self.max_seq_len {
            return Err(format!("sequence length {} exceeded max_seq_len {}", self.pos + m_tokens, self.max_seq_len));
        }
        let is_tree = match parents {
            Some(p) => {
                if p.len() != m_tokens {
                    return Err(String::from("verify_accept_commit: one parent per node"));
                }
                p.iter().enumerate().any(|(j, &q)| q != j as i32 - 1)
            }
            None => false,
        };
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(self.pos + m_tokens)?;
        if is_tree {
            self.write_tree_meta(parents.unwrap())?;
        }
        unsafe {
            let ids = self.batch_tok_ids.as_host_slice_mut::<i32>();
            for (i, &tok) in tokens.iter().enumerate() {
                ids[i] = tok as i32;
            }
            self.batch_base_pos.as_host_slice_mut::<i32>()[0] = self.pos as i32;
            let p = self.accept_params.as_host_slice_mut::<i32>();
            p[0] = eos as i32;
            p[1] = budget.min(i32::MAX as usize) as i32;
            p[2] = m_tokens as i32;
        }
        self.ensure_fused_graph(m_tokens, is_tree)?;
        self.fused_graphs[is_tree as usize][m_tokens]
            .as_ref()
            .unwrap()
            .launch(&self.stream)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let st = unsafe { self.accept_state.as_host_slice::<i32>()[..ACC_INTS].to_vec() };
        let n = st[ACC_N_COMMIT] as usize;
        let path: Vec<usize> = st[ACC_PATH..ACC_PATH + n].iter().map(|&v| v as usize).collect();
        let emitted: Vec<u32> = st[ACC_EMITTED..ACC_EMITTED + st[ACC_N_EMIT] as usize].iter().map(|&v| v as u32).collect();
        let committed: Vec<u32> = path.iter().map(|&j| tokens[j]).collect();
        self.last_tree_parents.clear();
        self.pos += n;
        self.track_lora_commit();
        self.resident_tokens.extend_from_slice(&committed);
        Ok(AcceptOutcome { path, emitted, hit_stop: st[ACC_HIT_STOP] != 0, taps: self.taps_bf16 })
    }

    /// All prefill rows are committed: the slot is known without running acceptance.
    fn commit_prefill_chunk(&mut self, rows: usize) -> Result<(), String> {
        debug_assert!((1..=MAX_VERIFY_B).contains(&rows));
        let tc = &self.cfg.text_config;
        // The commit table counts whole 16-byte vectors of bf16. Use the original
        // element-counted copies if either history has a partial vector.
        if !tc.hidden_size.is_multiple_of(8) || !(tc.num_key_value_heads * tc.head_dim).is_multiple_of(8) {
            return self.commit_verified(rows);
        }
        self.last_tree_parents.clear();
        self.kernels
            .conv_commit_slot(&self.stream, self.conv_commit_table.as_device_ptr(), 4 * self.k_caches.len() as u32, (rows - 1) as i32)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.pos += rows;
        Ok(())
    }

    pub fn commit_verified(&mut self, accepted_len: usize) -> Result<(), String> {
        if accepted_len == 0 || accepted_len > MAX_VERIFY_B {
            return Err(format!("invalid accepted_len {accepted_len}"));
        }
        self.last_tree_parents.clear();
        self.enqueue_conv_commit(accepted_len - 1)?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.pos += accepted_len;
        Ok(())
    }

    /// Restores every layer's four conv states from the save slot of verify row `slot`.
    fn enqueue_conv_commit(&self, slot: usize) -> Result<(), String> {
        let tc = &self.cfg.text_config;
        let kv_elems = 3 * tc.num_key_value_heads * tc.head_dim;
        let h_elems = 3 * tc.hidden_size;
        for i in 0..tc.effective_num_layers() {
            self.kernels
                .copy_bf16(
                    &self.stream,
                    self.saved_k_conv[i] + (slot * kv_elems * 2) as u64,
                    self.k_conv_caches[i],
                    kv_elems as i32,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .copy_bf16(
                    &self.stream,
                    self.saved_v_conv[i] + (slot * kv_elems * 2) as u64,
                    self.v_conv_caches[i],
                    kv_elems as i32,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .copy_bf16(
                    &self.stream,
                    self.saved_attn_conv[i] + (slot * h_elems * 2) as u64,
                    self.attn_conv_caches[i],
                    h_elems as i32,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .copy_bf16(
                    &self.stream,
                    self.saved_mlp_conv[i] + (slot * h_elems * 2) as u64,
                    self.mlp_conv_caches[i],
                    h_elems as i32,
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Fills the device token-tree metadata for `parents` (see `bare_cuda::kernels::tree_meta`).
    fn write_tree_meta(&mut self, parents: &[i32]) -> Result<(), String> {
        let meta = bare_cuda::kernels::tree_meta(parents)?;
        unsafe { self.tree_meta.as_host_slice_mut::<i32>()[..TREE_META_INTS].copy_from_slice(&meta) };
        Ok(())
    }

    fn ensure_tree_graph(&mut self, m_tokens: usize) -> Result<(), String> {
        if self.tree_graphs[m_tokens].is_some() {
            return Ok(());
        }
        let tree = self.tree_meta.as_device_ptr();
        let mut capture_err: Option<String> = None;
        let graph = CudaGraphExec::capture(&self.stream, || {
            if let Err(e) = self.enqueue_verify_block(m_tokens, tree) {
                capture_err = Some(e);
                return Err(bare_cuda::CudaError {
                    code: -1,
                    name: String::from("CAPTURE_ABORT"),
                    message: String::from("enqueue_verify_block (tree) failed"),
                    op: "enqueue_verify_block",
                });
            }
            Ok(())
        })
        .map_err(|e| capture_err.unwrap_or_else(|| e.to_string()))?;
        self.graph_captures += 1;
        self.tree_graphs[m_tokens] = Some(graph);
        Ok(())
    }

    /// Captures (without executing) the token-tree verify graphs for each node count in `ms`.
    pub fn prewarm_tree_graphs(&mut self, ms: impl IntoIterator<Item = usize>) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        for m in ms {
            if !(1..=MAX_VERIFY_B).contains(&m) {
                return Err(format!("prewarm_tree_graphs expects 1..=8 nodes, got {m}"));
            }
            self.ensure_tree_graph(m)?;
        }
        Ok(())
    }

    /// Verifies a token tree of 1..=8 nodes at `self.pos` without advancing it. Node 0 is
    /// the anchor (logical position `pos`); node `j > 0` extends `parents[j] < j` and sits
    /// at `pos + depth(j)`. Each node attends to the context and its own ancestors only,
    /// and its short convs read its ancestors' rows, so node `j`'s argmax, logits row and
    /// taps row are bit-identical to an M = 1 forward along its root-to-node path.
    /// Returns `(argmax per node, taps_bf16 [node][4][hidden])`.
    pub fn verify_tree_argmax(&mut self, tokens: &[u32], parents: &[i32]) -> Result<(Vec<u32>, u64), String> {
        let m_tokens = tokens.len();
        if m_tokens == 0 || m_tokens > MAX_VERIFY_B || parents.len() != m_tokens {
            return Err(format!(
                "verify_tree_argmax expects 1..=8 nodes with one parent each, got {m_tokens} / {}",
                parents.len()
            ));
        }
        if self.pos + m_tokens > self.max_seq_len {
            return Err(format!(
                "sequence length {} exceeded max_seq_len {}",
                self.pos + m_tokens,
                self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(self.pos + m_tokens)?;
        self.write_tree_meta(parents)?;
        unsafe {
            let ids = self.batch_tok_ids.as_host_slice_mut::<i32>();
            for (i, &tok) in tokens.iter().enumerate() {
                ids[i] = tok as i32;
            }
            self.batch_base_pos.as_host_slice_mut::<i32>()[0] = self.pos as i32;
        }
        self.ensure_tree_graph(m_tokens)?;
        self.tree_graphs[m_tokens]
            .as_ref()
            .unwrap()
            .launch(&self.stream)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.last_tree_parents = parents.to_vec();
        let argmax_ids = unsafe {
            let s = self.batch_argmax_ids.as_host_slice::<i32>();
            s[..m_tokens].iter().map(|&v| v as u32).collect()
        };
        Ok((argmax_ids, self.taps_bf16))
    }

    /// Commits a root path `accepted` (node indices of the last `verify_tree_argmax`,
    /// starting at 0, each the child of the previous) as `accepted.len()` consecutive
    /// positions: KV rows of every layer and the taps rows are compacted in path order
    /// (so `taps_bf16` rows `0..len` are the accepted tokens' taps) and the conv states
    /// become those after the last accepted node. Afterwards the engine state is
    /// bit-identical to committing the path with sequential M = 1 steps.
    pub fn commit_verified_tree(&mut self, accepted: &[usize]) -> Result<(), String> {
        let n = accepted.len();
        if n == 0 || n > MAX_VERIFY_B || accepted[0] != 0 {
            return Err(format!("invalid accepted tree path {accepted:?}"));
        }
        for d in 1..n {
            let (a, prev) = (accepted[d], accepted[d - 1]);
            if a >= self.last_tree_parents.len() || self.last_tree_parents[a] != prev as i32 {
                return Err(format!("accepted tree path {accepted:?} is not a root path of the verified tree"));
            }
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.enqueue_conv_commit(accepted[n - 1])?;
        let moves: Vec<(usize, usize)> = (0..n).filter(|&d| accepted[d] != d).map(|d| (accepted[d], d)).collect();
        if !moves.is_empty() {
            let tc = &self.cfg.text_config;
            let n_layers = tc.effective_num_layers();
            if n_layers > 64 {
                return Err(format!("tree commit supports <= 64 KV layers, got {n_layers}"));
            }
            unsafe {
                let kp = &mut *(self.kv_ptrs.as_host_slice_mut::<u8>().as_mut_ptr() as *mut KvPtrs);
                for i in 0..n_layers {
                    kp.k[i] = self.k_caches[i];
                    kp.v[i] = self.v_caches[i];
                    kp.cap[i] = self.kv_caps[i] as i32;
                }
                let mv = self.tree_moves.as_host_slice_mut::<i32>();
                for (i, &(src, dst)) in moves.iter().enumerate() {
                    mv[2 * i] = src as i32;
                    mv[2 * i + 1] = dst as i32;
                }
            }
            let kv_dim = (tc.num_key_value_heads * tc.head_dim) as i32;
            self.kernels
                .tree_kv_compact(
                    &self.stream,
                    self.kv_ptrs.as_device_ptr(),
                    n_layers as u32,
                    self.pos as i32,
                    kv_dim,
                    self.tree_moves.as_device_ptr(),
                    moves.len() as i32,
                )
                .map_err(|e| e.to_string())?;
            let row = 4 * tc.hidden_size;
            for &(src, dst) in &moves {
                self.kernels
                    .copy_bf16(
                        &self.stream,
                        self.taps_bf16 + (src * row * 2) as u64,
                        self.taps_bf16 + (dst * row * 2) as u64,
                        row as i32,
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.last_tree_parents.clear();
        self.pos += n;
        Ok(())
    }

    pub fn reset_unique_experts_counter(&mut self) {
        unsafe {
            self.unique_experts_counter.as_host_slice_mut::<i32>()[0] = 0;
        }
    }

    pub fn unique_experts_total(&self) -> u64 {
        unsafe { self.unique_experts_counter.as_host_slice::<i32>()[0].max(0) as u64 }
    }

    pub fn record_committed_tokens(&mut self, toks: &[u32], has_visual: bool) {
        self.track_lora_commit();
        self.resident_tokens.extend_from_slice(toks);
        if has_visual {
            self.resident_multimodal = true;
        }
    }

    pub(crate) fn v2_tokens(&self) -> Result<&[u32], String> {
        if self.resident_multimodal || self.pos != self.resident_tokens.len()
            || (self.pos > 0 && self.resident_lora_fp != self.active_lora_fingerprint())
        {
            return Err("uncommitted, visual or stale adapter state".into());
        }
        Ok(&self.resident_tokens)
    }

    pub(crate) fn v2_logits_ptr(&self) -> u64 {
        let row = self.trait_logits_row.unwrap_or(self.prefill_logits_row);
        self.logits_host.as_device_ptr() + (row * self.cfg.text_config.vocab_size * 4) as u64
    }

    pub(crate) fn v2_kv_caps(&self) -> &[usize] {
        &self.kv_caps
    }

    pub(crate) fn adopt_v2(&mut self, tokens: Vec<u32>) {
        self.pos = tokens.len();
        self.resident_tokens = tokens;
        self.resident_multimodal = false;
        self.resident_lora_fp = self.active_lora_fingerprint();
        // The adapter restores the logits row it captured.
        self.prefill_logits_row = self.trait_logits_row.unwrap_or(self.prefill_logits_row);
        self.trait_logits_row = None;
    }

    fn kv_row_bytes(&self) -> usize {
        let tc = &self.cfg.text_config;
        tc.num_key_value_heads * tc.head_dim * 2
    }

    /// Device bytes one prefix-cache snapshot needs.
    pub fn snapshot_bytes(&self) -> usize {
        let tc = &self.cfg.text_config;
        let kv_row = self.kv_row_bytes();
        let conv = 2 * 3 * kv_row + 2 * 3 * tc.hidden_size * 2;
        self.kv_caps.iter().map(|&cap| 2 * cap * kv_row + conv).sum::<usize>()
            + 6 * self.kv_caps.len() * DEFAULT_ARENA_ALIGN
    }

    /// Allocates an empty snapshot with the live state's layout.
    pub fn alloc_snapshot(&self, guard: &MemoryGuard) -> Result<EngineSnapshot, String> {
        let tc = &self.cfg.text_config;
        let kv_row = self.kv_row_bytes();
        let mut arena =
            UnifiedArena::allocate_device(self.snapshot_bytes(), guard).map_err(|e| e.to_string())?;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };
        let n = self.kv_caps.len();
        let (mut k, mut v) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut kc, mut vc, mut ac, mut mc) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for &cap in &self.kv_caps {
            k.push(alloc(cap * kv_row)?);
            v.push(alloc(cap * kv_row)?);
            kc.push(alloc(3 * kv_row)?);
            vc.push(alloc(3 * kv_row)?);
            ac.push(alloc(3 * tc.hidden_size * 2)?);
            mc.push(alloc(3 * tc.hidden_size * 2)?);
        }
        Ok(EngineSnapshot {
            _arena: arena,
            k_caches: k,
            v_caches: v,
            k_conv_caches: kc,
            v_conv_caches: vc,
            attn_conv_caches: ac,
            mlp_conv_caches: mc,
            pos: 0,
            resident_tokens: Vec::new(),
            resident_multimodal: false,
            lora_fp: BASE_ADAPTER_FP,
        })
    }

    /// Exchanges the live conversation state with `snap` (KV rows either side uses, full
    /// local rings, conv states, token history and position).
    pub fn swap_state(&mut self, snap: &mut EngineSnapshot) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(self.pos.max(snap.pos))?;
        let tc = &self.cfg.text_config;
        let kv_row = self.kv_row_bytes();
        let rows = self.pos.max(snap.pos);
        let conv_kv = 3 * kv_row;
        let conv_h = 3 * tc.hidden_size * 2;
        for i in 0..self.kv_caps.len() {
            let kv_bytes = rows.min(self.kv_caps[i]) * kv_row;
            let pairs = [
                (self.k_caches[i], snap.k_caches[i], kv_bytes),
                (self.v_caches[i], snap.v_caches[i], kv_bytes),
                (self.k_conv_caches[i], snap.k_conv_caches[i], conv_kv),
                (self.v_conv_caches[i], snap.v_conv_caches[i], conv_kv),
                (self.attn_conv_caches[i], snap.attn_conv_caches[i], conv_h),
                (self.mlp_conv_caches[i], snap.mlp_conv_caches[i], conv_h),
            ];
            for (a, b, bytes) in pairs {
                self.kernels.swap_bytes(&self.stream, a, b, bytes).map_err(|e| e.to_string())?;
            }
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        std::mem::swap(&mut self.pos, &mut snap.pos);
        std::mem::swap(&mut self.resident_tokens, &mut snap.resident_tokens);
        std::mem::swap(&mut self.resident_multimodal, &mut snap.resident_multimodal);
        std::mem::swap(&mut self.resident_lora_fp, &mut snap.lora_fp);
        Ok(())
    }

    /// Returns the number of prefix tokens already resident in the KV arena that can be skipped
    /// without re-prefilling (0 if reset is required).
    pub fn prefix_reuse_len(&self, prompt_ids: &[u32], has_visual: bool) -> usize {
        // KV computed under another adapter (or several) is not this model's prefix.
        if self.resident_lora_fp != self.active_lora_fingerprint() {
            return 0;
        }
        compute_prefix_reuse_len(
            &self.resident_tokens,
            self.resident_multimodal,
            self.pos,
            prompt_ids,
            has_visual,
        )
    }
}

/// The live conversation as an SSD prefix-tier payload: for every effective layer the K
/// and V rows in use (`min(pos, cap)` rows; full rings for sliding-window layers), then its
/// four conv states. Exactly the state `swap_state` exchanges.
impl crate::prefix_cache::ssd_cache::SsdStateSource for InklingEngine {
    fn ssd_fingerprint(&self) -> crate::prefix_cache::ssd_cache::SsdFingerprint {
        use crate::prefix_cache::ssd_cache::checksum;
        let tc = &self.cfg.text_config;
        let mut geom = format!("inkling kv_row={} h={} caps={:?} max_seq={}", self.kv_row_bytes(), tc.hidden_size, self.kv_caps, self.max_seq_len);
        geom.push_str(" order=k,v,kconv,vconv,aconv,mconv");
        let quant = format!(
            "fp8_dense={} mma_prefill={} native_moe={}",
            self.fp8_dense.is_some(),
            self.kernels.mma_prefill(),
            self.kernels.native_moe_prefill()
        );
        crate::prefix_cache::ssd_cache::SsdFingerprint {
            model: checksum(format!("{:?}", self.cfg).as_bytes()),
            geometry: checksum(geom.as_bytes()),
            quant: checksum(quant.as_bytes()),
        }
    }

    fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
        (self.pos > 0 && !self.resident_multimodal && self.resident_tokens.len() == self.pos)
            .then(|| (self.pos, self.resident_tokens.clone()))
    }

    fn ssd_payload_bytes(&self, pos: usize) -> usize {
        self.ssd_regions(pos).iter().map(|r| r.2).sum()
    }

    fn ssd_gather(&self, dst: u64) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let mut off = 0u64;
        for (src, _, bytes) in self.ssd_regions(self.pos) {
            bare_cuda::copy_device_async(dst + off, src, bytes, &self.stream).map_err(|e| e.to_string())?;
            off += bytes as u64;
        }
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String> {
        if tokens.len() != pos || pos > self.max_seq_len {
            return Err(format!("ssd_scatter: {} tokens for pos {pos} (max {})", tokens.len(), self.max_seq_len));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(pos)?;
        let mut off = 0u64;
        for (dst, _, bytes) in self.ssd_regions(pos) {
            bare_cuda::copy_device_async(dst, src + off, bytes, &self.stream).map_err(|e| e.to_string())?;
            off += bytes as u64;
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.pos = pos;
        self.resident_tokens = tokens.to_vec();
        self.resident_multimodal = false;
        self.resident_lora_fp = self.active_lora_fingerprint();
        Ok(())
    }
}

impl InklingEngine {
    /// (live device address, layer, bytes) of every SSD payload region for `pos`
    /// committed positions, in payload order.
    pub(crate) fn ssd_regions(&self, pos: usize) -> Vec<(u64, usize, usize)> {
        let tc = &self.cfg.text_config;
        let kv_row = self.kv_row_bytes();
        let (conv_kv, conv_h) = (3 * kv_row, 3 * tc.hidden_size * 2);
        let mut r = Vec::with_capacity(6 * self.kv_caps.len());
        for i in 0..self.kv_caps.len() {
            let kv = pos.min(self.kv_caps[i]) * kv_row;
            r.push((self.k_caches[i], i, kv));
            r.push((self.v_caches[i], i, kv));
            r.push((self.k_conv_caches[i], i, conv_kv));
            r.push((self.v_conv_caches[i], i, conv_kv));
            r.push((self.attn_conv_caches[i], i, conv_h));
            r.push((self.mlp_conv_caches[i], i, conv_h));
        }
        r
    }
}

pub fn compute_prefix_reuse_len(
    resident: &[u32],
    resident_mm: bool,
    engine_pos: usize,
    prompt_ids: &[u32],
    has_visual: bool,
) -> usize {
    if has_visual || resident_mm || resident.is_empty() || engine_pos != resident.len() {
        return 0;
    }
    if prompt_ids.len() > resident.len() && prompt_ids[..resident.len()] == resident[..] {
        resident.len()
    } else {
        0
    }
}

pub fn argmax_f32(xs: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::{compute_prefix_reuse_len, InklingEngine};

    #[test]
    fn inkling_engine_position_and_capacity_getters_are_available() {
        let _: fn(&InklingEngine) -> usize = InklingEngine::pos;
        let _: fn(&InklingEngine) -> usize = InklingEngine::max_seq_len;
    }

    #[test]
    fn cuda_check_reports_memset_errors() {
        let error = bare_cuda::check(1, "cuMemsetD8Async").unwrap_err();
        assert_eq!(error.code, 1);
        assert_eq!(error.op, "cuMemsetD8Async");
    }

    #[test]
    fn prefix_reuse_len_checks() {
        let resident = vec![10, 20, 30, 40];
        assert_eq!(compute_prefix_reuse_len(&resident, false, 4, &[10, 20, 30, 40, 50], false), 4);
        assert_eq!(compute_prefix_reuse_len(&resident, false, 4, &[10, 20, 99, 40, 50], false), 0);
        assert_eq!(compute_prefix_reuse_len(&resident, false, 4, &[10, 20, 30, 40], false), 0);
        assert_eq!(compute_prefix_reuse_len(&resident, true, 4, &[10, 20, 30, 40, 50], false), 0);
        assert_eq!(compute_prefix_reuse_len(&resident, false, 4, &[10, 20, 30, 40, 50], true), 0);
        assert_eq!(compute_prefix_reuse_len(&resident, false, 3, &[10, 20, 30, 40, 50], false), 0);
    }
}

/// Token-tree verification on the real model (needs a GB10 GPU and Inkling-2-Mini weights;
/// `$BARE_MODEL_DIR` or the Hugging Face cache snapshot):
/// `cargo test --release -p bare-model --lib tree_tests -- --ignored --nocapture`
#[cfg(test)]
mod tree_tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::InklingEngine;
    use crate::{BareTokenizer, InklingModelConfig, InklingTextWeights, QuantConfig, SafetensorsArchive, ShardConfig};

    fn model_dir() -> Option<PathBuf> {
        if let Ok(d) = std::env::var("BARE_MODEL_DIR") {
            return Some(PathBuf::from(d));
        }
        let home = std::env::var("HOME").ok()?;
        let snaps = PathBuf::from(home).join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
        std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| {
            p.join("config.json").exists() && p.join("model-00001-of-00001.safetensors").exists()
        })
    }

    fn dev_bytes(ptr: u64, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        bare_cuda::copy_from_device_sync(&mut v, ptr).unwrap();
        v
    }

    fn path_of(parents: &[i32], j: usize) -> Vec<usize> {
        let mut p = vec![j];
        while parents[*p.last().unwrap()] >= 0 {
            p.push(parents[*p.last().unwrap()] as usize);
        }
        p.reverse();
        p
    }

    /// KV rows `pos0..pos0 + n` of every layer, all four conv states, taps rows `0..n`.
    fn committed_state(e: &InklingEngine, pos0: usize, n: usize) -> Vec<u8> {
        let tc = &e.cfg.text_config;
        let kv_row = e.kv_row_bytes();
        let kv_conv = 3 * tc.num_key_value_heads * tc.head_dim * 2;
        let h_conv = 3 * tc.hidden_size * 2;
        let mut out = Vec::new();
        for i in 0..tc.effective_num_layers() {
            for p in pos0..pos0 + n {
                let slot = (p % e.kv_caps[i]) * kv_row;
                out.extend(dev_bytes(e.k_caches[i] + slot as u64, kv_row));
                out.extend(dev_bytes(e.v_caches[i] + slot as u64, kv_row));
            }
            out.extend(dev_bytes(e.k_conv_caches[i], kv_conv));
            out.extend(dev_bytes(e.v_conv_caches[i], kv_conv));
            out.extend(dev_bytes(e.attn_conv_caches[i], h_conv));
            out.extend(dev_bytes(e.mlp_conv_caches[i], h_conv));
        }
        out.extend(dev_bytes(e.taps_bf16, n * 4 * tc.hidden_size * 2));
        out
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini weights"]
    fn tree_verify_matches_sequential() {
        let Some(dir) = model_dir() else {
            eprintln!("skipping: no model directory");
            return;
        };
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), 4096).unwrap();
        if std::env::var("BARE_TREE_TEST_FP8").is_ok() {
            eng.enable_fp8_dense(&guard).unwrap();
        }
        let h = cfg.text_config.hidden_size;
        let vocab = cfg.text_config.vocab_size;

        let unit = "fn verify(draft: &[u32], target: &[u32]) -> usize {\n    draft.iter().zip(target)\
                    .take_while(|(a, b)| a == b).count()\n}\n// Sliding-window layers keep a ring of KV rows. ";
        let mut text = String::new();
        while tok.encode(&text, false).unwrap().len() < 1100 {
            text.push_str(unit);
        }
        let mut ids = tok.encode(&text, false).unwrap();
        // Crosses the 1024-token window; the tree tokens are a continuation of the text.
        let nodes: Vec<u32> = ids[1030..1046].to_vec();
        ids.truncate(1027);
        let base = ids.len();
        let prefill = |e: &mut InklingEngine| {
            e.reset_caches().unwrap();
            e.prefill_chunked(&ids, &[], |_, _, _, _| Ok(())).unwrap();
            assert_eq!(e.pos, base);
        };

        let trees: Vec<Vec<i32>> = vec![
            vec![-1, 0, 1, 2, 3, 4, 5, 6],
            vec![-1, 0, 1, 2, 3, 4, 1, 6],
            vec![-1, 0, 1, 2, 3, 2, 5, 6],
            vec![-1, 0, 1, 2, 3, 4, 5, 4],
            vec![-1, 0, 0, 2, 3, 4, 5, 6],
            vec![-1, 0, 1, 1, 3, 4, 5],
            vec![-1, 0, 0],
        ];
        let mut checked = 0usize;
        for (ti, parents) in trees.iter().enumerate() {
            let m = parents.len();
            // Siblings get different tokens (branch nodes draw from the second half).
            let toks: Vec<u32> = (0..m)
                .map(|j| {
                    let d = path_of(parents, j).len() - 1;
                    let on_main = path_of(parents, j).iter().enumerate().all(|(i, &n)| n == i);
                    if on_main { nodes[d] } else { nodes[8 + d] }
                })
                .collect();
            prefill(&mut eng);
            let (tree_argmax, taps) = eng.verify_tree_argmax(&toks, parents).unwrap();
            let tree_rows: Vec<Vec<u32>> = (0..m).map(|j| bits(&eng.logits_row_slice(j)[..vocab])).collect();
            let tree_taps = dev_bytes(taps, m * 4 * h * 2);

            for j in 0..m {
                let path = path_of(parents, j);
                prefill(&mut eng);
                let mut last = (0u32, Vec::new(), Vec::new());
                for &n in &path {
                    let (am, t) = eng.verify_block_argmax(&[toks[n]]).unwrap();
                    last = (am[0], bits(&eng.logits_row_slice(0)[..vocab]), dev_bytes(t, 4 * h * 2));
                    eng.commit_verified(1).unwrap();
                }
                assert_eq!(tree_argmax[j], last.0, "tree {ti} {parents:?}: node {j} argmax");
                assert!(tree_rows[j] == last.1, "tree {ti} {parents:?}: node {j} logits not bit-identical");
                assert!(
                    tree_taps[j * 4 * h * 2..(j + 1) * 4 * h * 2] == last.2[..],
                    "tree {ti} {parents:?}: node {j} taps not bit-identical"
                );
                checked += 1;
            }

            // Commit the deepest path and the deepest side-branch path (if any).
            let mut commit_paths = vec![path_of(parents, m - 1)];
            if let Some(j) = (0..m).rev().find(|&j| path_of(parents, j).iter().enumerate().any(|(i, &n)| n != i)) {
                if path_of(parents, j) != commit_paths[0] {
                    commit_paths.push(path_of(parents, j));
                }
            }
            for path in commit_paths {
                prefill(&mut eng);
                eng.verify_tree_argmax(&toks, parents).unwrap();
                eng.commit_verified_tree(&path).unwrap();
                let tree_state = committed_state(&eng, base, path.len());
                let tree_pos = eng.pos;
                // A follow-up verify reads everything the commit left behind.
                eng.verify_block_argmax(&nodes[..8]).unwrap();
                let tree_next: Vec<Vec<u32>> = (0..8).map(|r| bits(&eng.logits_row_slice(r)[..vocab])).collect();

                prefill(&mut eng);
                for &n in &path {
                    eng.verify_block_argmax(&[toks[n]]).unwrap();
                    eng.commit_verified(1).unwrap();
                }
                let mut seq_state = committed_state(&eng, base, path.len());
                // Taps: sequential steps overwrite row 0, so compare KV/conv only here and
                // the taps rows separately above (per node).
                let taps_len = path.len() * 4 * h * 2;
                let cut = seq_state.len() - taps_len;
                seq_state.truncate(cut);
                assert_eq!(eng.pos, tree_pos);
                assert!(tree_state[..cut] == seq_state[..], "tree {ti} {parents:?}: commit {path:?} KV / conv state differs");
                // Compacted taps rows 0..len are the accepted nodes' taps.
                for (d, &n) in path.iter().enumerate() {
                    assert!(
                        tree_state[cut + d * 4 * h * 2..cut + (d + 1) * 4 * h * 2]
                            == tree_taps[n * 4 * h * 2..(n + 1) * 4 * h * 2],
                        "tree {ti} {parents:?}: commit {path:?} taps row {d}"
                    );
                }
                eng.verify_block_argmax(&nodes[..8]).unwrap();
                for (r, expected) in tree_next.iter().enumerate().take(8) {
                    assert!(
                        bits(&eng.logits_row_slice(r)[..vocab]) == *expected,
                        "tree {ti} {parents:?}: commit {path:?} follow-up row {r} differs"
                    );
                }
                eprintln!("tree {ti} {parents:?}: commit {path:?} bit-identical to sequential commits");
            }
            eprintln!("tree {ti} {parents:?}: {m} nodes bit-identical to sequential M=1 forwards");
        }
        eprintln!("tree_verify_matches_sequential: {checked} nodes checked, all bit-identical");
    }
}

#[cfg(test)]
mod native_moe_tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::InklingEngine;
    use crate::{BareTokenizer, InklingModelConfig, InklingTextWeights, QuantConfig, SafetensorsArchive, ShardConfig};

    fn model_dir() -> Option<PathBuf> {
        if let Ok(d) = std::env::var("BARE_MODEL_DIR") {
            return Some(PathBuf::from(d));
        }
        let home = std::env::var("HOME").ok()?;
        let snaps = PathBuf::from(home).join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
        std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| {
            p.join("config.json").exists() && p.join("model-00001-of-00001.safetensors").exists()
        })
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
        // Masked vocabulary entries are -inf in every mode; compare the finite logits.
        for (&x, &y) in a.iter().zip(b).filter(|(x, y)| x.is_finite() && y.is_finite()) {
            d += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn argmax(v: &[f32]) -> usize {
        let mut best = 0;
        for (i, &x) in v.iter().enumerate() {
            if x > v[best] {
                best = i;
            }
        }
        best
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Mode {
        Exact,
        Bf16Mma,
        Native,
    }

    fn set_mode(e: &mut InklingEngine, m: Mode) {
        e.set_exact_prefill(m == Mode::Exact);
        e.set_native_moe_prefill(m == Mode::Native);
    }

    /// Model-level parity of the native block-scaled MoE prefill against the BF16-MMA and
    /// exact prefills: last-token logits (cosine, top-1) at several prompt lengths per
    /// prompt, then a 64-token greedy continuation on the (identical) M = 1 decode path.
    /// Prompts: files in BARE_PARITY_PROMPTS (comma separated), else a built-in text.
    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini weights"]
    fn native_moe_prefill_parity() {
        let Some(dir) = model_dir() else {
            eprintln!("skipping: no model directory");
            return;
        };
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), 4096).unwrap();
        let prompts: Vec<(String, String)> = match std::env::var("BARE_PARITY_PROMPTS") {
            Ok(list) => list.split(',').map(|p| (p.to_string(), std::fs::read_to_string(p).unwrap())).collect(),
            Err(_) => vec![(String::from("builtin"), "The quick brown fox jumps over the lazy dog. ".repeat(200))],
        };
        let gen = 64usize;
        let (mut worst_cos, mut top1_ok, mut top1_n) = ([1f64; 2], [0usize; 2], 0usize);
        let (mut nll, mut nll_n) = ([0f64; 3], 0usize);
        let mut nll_pos: Vec<[f64; 3]> = Vec::new();
        let mut cos_all: Vec<[f64; 3]> = Vec::new();
        for (name, text) in &prompts {
            let ids_full = tok.encode(text, false).unwrap();
            // Evenly spaced prefix lengths (each scored on the true next token), plus the
            // full prompt (greedy continuation).
            let points = std::env::var("BARE_PARITY_POINTS").ok().and_then(|v| v.parse().ok()).unwrap_or(24usize);
            let mut lens: Vec<usize> = (0..points).map(|i| 48 + i * (ids_full.len() - 49) / points).collect();
            lens.push(ids_full.len());
            for &len in &lens {
                let ids = &ids_full[..len];
                let mut logits = Vec::new();
                let mut conts = Vec::new();
                for mode in [Mode::Exact, Mode::Bf16Mma, Mode::Native] {
                    set_mode(&mut eng, mode);
                    eng.reset_caches().unwrap();
                    let mut t = eng.prefill_chunked(ids, &[], |_, _, _, _| Ok(())).unwrap();
                    logits.push(eng.prefill_logits().to_vec());
                    let mut cont = vec![t];
                    if len == *lens.last().unwrap() {
                        for _ in 1..gen {
                            let (out, _) = eng.verify_block_argmax(&[t]).unwrap();
                            eng.commit_verified(1).unwrap();
                            t = out[0];
                            cont.push(t);
                        }
                    }
                    conts.push(cont);
                }
                if len < ids_full.len() {
                    let target = ids_full[len] as usize;
                    let mut row = [0f64; 3];
                    for (mi, lg) in logits.iter().enumerate() {
                        let mx = lg.iter().filter(|v| v.is_finite()).fold(f32::MIN, |a, &b| a.max(b)) as f64;
                        let lse = lg.iter().filter(|v| v.is_finite()).map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln() + mx;
                        row[mi] = lse - lg[target] as f64;
                        nll[mi] += row[mi];
                    }
                    nll_pos.push(row);
                    nll_n += 1;
                }
                let c_nb = cosine(&logits[2], &logits[1]);
                let c_ne = cosine(&logits[2], &logits[0]);
                let c_be = cosine(&logits[1], &logits[0]);
                let (a_e, a_b, a_n) = (argmax(&logits[0]), argmax(&logits[1]), argmax(&logits[2]));
                cos_all.push([c_nb, c_ne, c_be]);
                worst_cos[0] = worst_cos[0].min(c_nb);
                worst_cos[1] = worst_cos[1].min(c_ne);
                top1_ok[0] += (a_n == a_b) as usize;
                top1_ok[1] += (a_n == a_e) as usize;
                top1_n += 1;
                let same = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
                println!(
                    "{name} len={len}: cos native/bf16mma={c_nb:.6} native/exact={c_ne:.6} (bf16mma/exact={c_be:.6}) top1 e/b/n={a_e}/{a_b}/{a_n}{}",
                    if conts[0].len() > 1 {
                        format!(
                            " | greedy-{gen} prefix match native/bf16mma={} native/exact={} bf16mma/exact={}",
                            same(&conts[2], &conts[1]),
                            same(&conts[2], &conts[0]),
                            same(&conts[1], &conts[0])
                        )
                    } else {
                        String::new()
                    }
                );
            }
        }
        let med = |k: usize| {
            let mut v: Vec<f64> = cos_all.iter().map(|c| c[k]).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        println!(
            "SUMMARY: mean next-token NLL over {nll_n} positions: exact={:.4} bf16mma={:.4} native={:.4}; median logit cosine native/bf16mma={:.6} native/exact={:.6} bf16mma/exact={:.6}",
            nll[0] / nll_n as f64, nll[1] / nll_n as f64, nll[2] / nll_n as f64, med(0), med(1), med(2)
        );
        let med_nll = |k: usize| {
            let mut v: Vec<f64> = nll_pos.iter().map(|r| r[k]).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let closer = |a: usize, b: usize| nll_pos.iter().filter(|r| (r[a] - r[0]).abs() < (r[b] - r[0]).abs()).count();
        let mean_abs = |k: usize| nll_pos.iter().map(|r| (r[k] - r[0]).abs()).sum::<f64>() / nll_pos.len() as f64;
        println!(
            "SUMMARY: median NLL exact={:.4} bf16mma={:.4} native={:.4}; mean |NLL - exact| bf16mma={:.4} native={:.4}; native closer to exact than bf16mma at {}/{} positions",
            med_nll(0), med_nll(1), med_nll(2), mean_abs(1), mean_abs(2), closer(2, 1), nll_pos.len()
        );
        println!(
            "SUMMARY: worst logit cosine native/bf16mma={:.6} native/exact={:.6}; top-1 agreement native/bf16mma={}/{top1_n} native/exact={}/{top1_n}",
            worst_cos[0], worst_cos[1], top1_ok[0], top1_ok[1]
        );
    }

    /// `--fp8-dense` end to end on Inkling-2-Mini (+ DFlash2), `max_seq_len` 8192: fast
    /// (BF16-MMA) prefill vs `--exact-prefill` last-token logits at several prefix lengths,
    /// timed 2K-token prefill, 128-token M = 1 greedy decode on the FP8-dense GEMV path, and
    /// DFlash2 speculative greedy that must reproduce the plain greedy token ids exactly.
    /// `cargo test --release -p bare-model --lib fp8_dense_e2e -- --ignored --nocapture`
    /// Prompt: `BARE_FP8_E2E_PROMPT` (file), else this source file.
    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini + DFlash2 weights"]
    fn fp8_dense_e2e() {
        let Some(dir) = model_dir() else {
            eprintln!("skipping: no model directory");
            return;
        };
        let home = std::env::var("HOME").unwrap();
        let d2_snaps = PathBuf::from(home)
            .join(".cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots");
        let d2_dir = std::fs::read_dir(d2_snaps).ok().and_then(|r| {
            r.flatten()
                .map(|e| e.path())
                .find(|p| p.join("model.safetensors").exists())
        });
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let max_seq = 8192;
        let mut eng = InklingEngine::new(
            ctx,
            &st,
            &tw,
            cfg.clone(),
            &guard,
            Arc::new(NoopCommunicator),
            max_seq,
        )
        .unwrap();
        eng.enable_fp8_dense(&guard).unwrap();

        let text = match std::env::var("BARE_FP8_E2E_PROMPT") {
            Ok(p) => std::fs::read_to_string(p).unwrap(),
            Err(_) => include_str!("engine.rs").to_string(),
        };
        let ids_full = tok.encode(&text, false).unwrap();
        let n_prompt = 2048.min(ids_full.len());
        let ids = &ids_full[..n_prompt];

        let prefill = |e: &mut InklingEngine, ids: &[u32]| {
            e.reset_caches().unwrap();
            let t0 = std::time::Instant::now();
            let t = e.prefill_chunked(ids, &[], |_, _, _, _| Ok(())).unwrap();
            (
                t,
                t0.elapsed().as_secs_f64() * 1e3,
                e.prefill_logits().to_vec(),
            )
        };
        let (mut worst, mut ref_worst) = (1f64, 1f64);
        let mut lens: Vec<usize> = [17usize, 64, 333, 1024]
            .into_iter()
            .filter(|&l| l < n_prompt)
            .collect();
        lens.push(n_prompt);
        for len in lens {
            eng.set_exact_prefill(true);
            let (_, _, exact) = prefill(&mut eng, &ids[..len]);
            eng.set_exact_prefill(false);
            let (_, _, fast) = prefill(&mut eng, &ids[..len]);
            let c = cosine(&fast, &exact);
            worst = worst.min(c);
            // Cross-build comparison of the fast prefill logits:
            // `BARE_FP8_E2E_DUMP=<dir>` writes, `BARE_FP8_E2E_REF=<dir>` compares.
            if let Ok(d) = std::env::var("BARE_FP8_E2E_DUMP") {
                let bytes: Vec<u8> = fast.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(PathBuf::from(d).join(format!("logits_{len}.f32")), bytes).unwrap();
            }
            if let Ok(d) = std::env::var("BARE_FP8_E2E_REF") {
                let raw =
                    std::fs::read(PathBuf::from(d).join(format!("logits_{len}.f32"))).unwrap();
                let reference: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let c_ref = cosine(&fast, &reference);
                println!(
                    "E2E prefill len={len}: logits cosine vs reference build={c_ref:.6} top1 {}/{}",
                    argmax(&fast),
                    argmax(&reference)
                );
                ref_worst = ref_worst.min(c_ref);
            }
            println!(
                "E2E prefill len={len}: logits cosine fast/exact={c:.6} top1 {}/{}",
                argmax(&fast),
                argmax(&exact)
            );
        }

        // Timed 2K prefill (default fast path), best of 3 after a warm-up.
        eng.set_exact_prefill(false);
        prefill(&mut eng, ids);
        let best = (0..3)
            .map(|_| prefill(&mut eng, ids).1)
            .fold(f64::MAX, f64::min);
        println!(
            "E2E prefill {n_prompt} tokens: {best:.1} ms ({:.0} tok/s)",
            n_prompt as f64 / best * 1e3
        );

        // 128-token greedy decode (M = 1 verify forwards, the FP8-dense decode path).
        let n_gen = 128usize;
        let eos = eng.config().eos_token_id;
        let (first, _, _) = prefill(&mut eng, ids);
        let mut greedy = vec![first];
        let t0 = std::time::Instant::now();
        while greedy.len() < n_gen && *greedy.last().unwrap() != eos {
            let (am, _) = eng.verify_block_argmax(&[*greedy.last().unwrap()]).unwrap();
            eng.commit_verified(1).unwrap();
            greedy.push(am[0]);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "E2E decode {} tokens: {:.2} tok/s",
            greedy.len() - 1,
            (greedy.len() - 1) as f64 / dt
        );
        if let Ok(d) = std::env::var("BARE_FP8_E2E_DUMP") {
            let bytes: Vec<u8> = greedy.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(PathBuf::from(d).join("greedy.u32"), bytes).unwrap();
        }
        if let Ok(d) = std::env::var("BARE_FP8_E2E_REF") {
            let raw = std::fs::read(PathBuf::from(d).join("greedy.u32")).unwrap();
            let reference: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let same = greedy
                .iter()
                .zip(&reference)
                .take_while(|(a, b)| a == b)
                .count();
            println!(
                "E2E greedy matches reference build for {same}/{} tokens",
                greedy.len()
            );
            println!(
                "E2E greedy text: {:?}",
                tok.decode(&greedy, false).unwrap_or_default()
            );
            println!(
                "E2E reference text: {:?}",
                tok.decode(&reference, false).unwrap_or_default()
            );
        }

        if let Some(d2_dir) = d2_dir {
            let d2 = crate::DFlash2Engine::load(&d2_dir, &eng, &guard, max_seq).unwrap();
            let mut drafter = crate::SpecDrafter::Dflash2(Box::new(d2));
            for _ in 0..2 {
                eng.reset_caches().unwrap();
                let out = crate::generate_speculative_multimodal_stream(
                    &mut eng,
                    &mut drafter,
                    ids,
                    &[],
                    n_gen,
                    crate::DRAFT_STEPS_AUTO,
                    &mut |_| true,
                )
                .unwrap();
                println!(
                    "E2E DFlash2 speculative: {:.2} tok/s, tokens/step {:.2}, identical to greedy: {}",
                    out.decode_tok_s,
                    out.mean_accept_len,
                    out.token_ids == greedy
                );
                assert_eq!(
                    out.token_ids, greedy,
                    "speculative greedy diverged from plain greedy"
                );
            }
        } else {
            eprintln!("DFlash2 checkpoint not found: speculative parity skipped");
        }
        // Reported, not asserted: how far the fast prefill (MMA attention / MoE / dense) sits
        // from --exact-prefill is prompt dependent (0.93 .. 0.999 on GB10).
        println!("E2E worst prefill logits cosine fast/exact = {worst:.6}");
        // Against a reference build's dump the prefill must be unchanged up to f32 rounding.
        assert!(
            ref_worst >= 0.9999,
            "prefill logits moved vs reference build: {ref_worst}"
        );
    }
}

/// Inkling LoRA: dynamic side branches vs a statically merged adapter, adapter switching
/// under CUDA graphs. Needs a GPU and Inkling-2-Mini weights (`$BARE_MODEL_DIR` or the
/// Hugging Face cache):
/// `cargo test --release -p bare-model --lib inkling_lora -- --ignored --nocapture`
#[cfg(test)]
mod inkling_lora_tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::InklingEngine;
    use crate::gpu_weights::GpuSconv;
    use crate::lora::test_util::{values, write_adapter};
    use crate::lora::{parse_lora_adapter, LoraAdapterSpec, BASE_ADAPTER_FP};
    use crate::{InklingModelConfig, InklingTextWeights, QuantConfig, SafetensorsArchive, ShardConfig};

    fn model_dir() -> Option<PathBuf> {
        if let Ok(d) = std::env::var("BARE_MODEL_DIR") {
            return Some(PathBuf::from(d));
        }
        let home = std::env::var("HOME").ok()?;
        let snaps = PathBuf::from(home).join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
        let weights = |p: &PathBuf| std::fs::metadata(p.join("model-00001-of-00001.safetensors")).map_or(0, |m| m.len());
        std::fs::read_dir(snaps)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("config.json").exists() && weights(p) > 0)
            .max_by_key(weights)
    }

    type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

    fn module(out: &mut Tensors, seed: &mut u64, name: &str, k: usize, n: usize, r: usize) {
        let pre = format!("base_model.model.{name}");
        *seed += 1;
        out.push((format!("{pre}.lora_A.weight"), vec![r, k], values(*seed, r * k, 0.02)));
        *seed += 1;
        out.push((format!("{pre}.lora_B.weight"), vec![n, r], values(*seed, n * r, 0.02)));
    }

    struct Fixture {
        cfg: InklingModelConfig,
        st: SafetensorsArchive,
        quant: QuantConfig,
        guard: MemoryGuard,
    }

    impl Fixture {
        fn engine(&self) -> InklingEngine {
            let tw = InklingTextWeights::bind(&self.st, &self.cfg, &self.quant, ShardConfig::default()).unwrap();
            let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
            let mut e =
                InklingEngine::new(ctx, &self.st, &tw, self.cfg.clone(), &self.guard, Arc::new(NoopCommunicator), 2048)
                    .unwrap();
            if std::env::var("BARE_LORA_TEST_FP8").is_ok() {
                e.enable_fp8_dense(&self.guard).unwrap();
            }
            e
        }
    }

    /// "a": r 8 (lm_head r 16 via rank_pattern) on attention / router of early, middle and
    /// last layers plus HF-style aliases; "b": rsLoRA r 32 incl. dynamic sconv projections
    /// and the unembed; "c": loop-controller weights (merge-only); "last": like "a" on the
    /// last layer and lm_head only.
    fn adapters(e: &InklingEngine, root: &Path) -> [LoraAdapterSpec; 4] {
        let tc = &e.cfg.text_config;
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let dyn_rows = tc.num_key_value_heads * tc.sconv_kernel_size;
        let n = e.weights.layers.len();
        let lp = |l: usize| format!("model.llm.layers.{l}");
        let mut seed = 7u64;
        let attn = |t: &mut Tensors, seed: &mut u64, layers: &[usize]| {
            for &l in layers {
                let p = lp(l);
                module(t, seed, &format!("{p}.attn.wq_du"), h, q_dim, 8);
                module(t, seed, &format!("{p}.attn.wk_dv"), h, kv_dim, 8);
                module(t, seed, &format!("{p}.attn.gate_attn"), h, q_dim, 8);
                module(t, seed, &format!("{p}.mlp.gate"), h, tc.n_routed_experts, 8);
            }
        };
        let cfg_a = r#"{"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"lm_head":16},"alpha_pattern":{"lm_head":8}}"#;
        let mut ta = Tensors::new();
        attn(&mut ta, &mut seed, &[0, n / 2, n - 1]);
        module(&mut ta, &mut seed, "model.layers.1.self_attn.o_proj", q_dim, h, 8);
        module(&mut ta, &mut seed, "model.layers.1.self_attn.v_proj", h, kv_dim, 8);
        module(&mut ta, &mut seed, "lm_head", h, tc.vocab_size, 16);
        write_adapter(&root.join("a"), cfg_a, &ta);
        let mut tl = Tensors::new();
        attn(&mut tl, &mut seed, &[n - 1]);
        module(&mut tl, &mut seed, "lm_head", h, tc.vocab_size, 16);
        write_adapter(&root.join("last"), cfg_a, &tl);
        let mut tb = Tensors::new();
        let mut dyn_done = false;
        for (l, lw) in e.weights.layers.iter().enumerate() {
            if !dyn_done && matches!(lw.k_sconv, GpuSconv::Dynamic { .. }) {
                module(&mut tb, &mut seed, &format!("{}.attn.k_sconv.weight_proj", lp(l)), h, dyn_rows, 32);
                if matches!(lw.v_sconv, GpuSconv::Dynamic { .. }) {
                    module(&mut tb, &mut seed, &format!("{}.attn.v_sconv.weight_proj", lp(l)), h, dyn_rows, 32);
                }
                dyn_done = true;
            }
            if l % 3 == 1 {
                module(&mut tb, &mut seed, &format!("{}.attn.wr_du", lp(l)), h, r_dim, 32);
                module(&mut tb, &mut seed, &format!("{}.attn.attn_sink_proj", lp(l)), h, tc.num_attention_heads, 32);
                module(&mut tb, &mut seed, &format!("{}.attn.wv_dv", lp(l)), h, kv_dim, 32);
            }
        }
        module(&mut tb, &mut seed, "model.llm.unembed", h, tc.vocab_size, 32);
        write_adapter(&root.join("b"), r#"{"peft_type":"LORA","r":32,"lora_alpha":16,"use_rslora":true}"#, &tb);
        let mut tcn = Tensors::new();
        if let Some(l) = (0..n).find(|&l| e.weights.layers[l].controllers.is_some()) {
            let rank = tc.loop_config.gate_rank;
            module(&mut tcn, &mut seed, &format!("{}.controllers.attn.down_weight", lp(l)), 2 * h, rank, 8);
            module(&mut tcn, &mut seed, &format!("{}.controllers.mlp.gain_weight", lp(l)), rank, h, 8);
        }
        module(&mut tcn, &mut seed, &format!("{}.attn.wq_du", lp(0)), h, q_dim, 8);
        write_adapter(&root.join("c"), r#"{"peft_type":"LORA","r":8,"lora_alpha":8}"#, &tcn);
        let spec = |name: &str| LoraAdapterSpec {
            name: name.into(),
            dir: root.join(name),
            scale: 1.0,
        };
        [spec("a"), spec("b"), spec("c"), spec("last")]
    }

    fn prompt() -> Vec<u32> {
        (0..300u32).map(|i| (i * 7919 + 13) % 50000 + 100).collect()
    }

    const FEED: [u32; 4] = [1017, 4242, 999, 3141];
    const VERIFY: [u32; 4] = [271, 1828, 4590, 452];

    type Logits = (Vec<f32>, Vec<f32>, Vec<f32>);

    /// Prefill logits (batched M > 8), graph decode logits (M = 1) and verify-graph logits
    /// and argmax (M = 4).
    fn run(e: &mut InklingEngine) -> Logits {
        e.reset_caches().unwrap();
        e.prefill_chunked(&prompt(), &[], |_, _, _, _| Ok(())).unwrap();
        let pre = e.prefill_logits().to_vec();
        let mut dec = Vec::new();
        for &t in &FEED {
            dec.extend(e.forward_one_token(t).unwrap());
        }
        let (argmax, _) = e.verify_block_argmax(&VERIFY).unwrap();
        let mut ver: Vec<f32> = argmax.iter().map(|&t| t as f32).collect();
        for i in 0..VERIFY.len() {
            ver.extend_from_slice(e.logits_row_slice(i));
        }
        (pre, dec, ver)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
        // masked (padded-vocab) logits are -inf in both
        for (&x, &y) in a.iter().zip(b).filter(|(x, y)| x.is_finite() && y.is_finite()) {
            d += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn cosines(a: &Logits, b: &Logits) -> [f64; 3] {
        [cosine(&a.0, &b.0), cosine(&a.1, &b.1), cosine(&a.2, &b.2)]
    }

    fn bits(r: &Logits) -> Vec<u32> {
        r.0.iter().chain(&r.1).chain(&r.2).map(|x| x.to_bits()).collect()
    }

    fn bf(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    /// Merges `spec` statically and checks the first 64 rows of every merged BF16 weight
    /// against `W + scale B A` computed on the host (within 1 BF16 ulp).
    fn merge_checked(e: &mut InklingEngine, spec: &LoraAdapterSpec) {
        let (reg, ..) = e.lora_registry();
        let parsed = parse_lora_adapter(spec, &reg, true).unwrap();
        let read = |w: u64, n: usize| {
            let mut v = vec![0u8; n * 2];
            bare_cuda::copy_from_device_sync(&mut v, w).unwrap();
            v.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect::<Vec<u16>>()
        };
        let targets: Vec<(u64, usize, usize)> = parsed
            .modules
            .iter()
            .map(|m| {
                let hd = &reg.hooks[m.hook];
                (hd.merge.unwrap().weight, hd.in_features, m.out_rows.min(64))
            })
            .collect();
        let before: Vec<Vec<u16>> = targets.iter().map(|&(w, k, rows)| read(w, rows * k)).collect();
        e.load_lora_adapters(std::slice::from_ref(spec), true).unwrap();
        for (mi, m) in parsed.modules.iter().enumerate() {
            let (w, k, rows) = targets[mi];
            let after = read(w, rows * k);
            let rp = m.b.len() / m.out_rows;
            let mut bad = 0;
            for r in 0..rows {
                for c in 0..k {
                    let d: f32 = (0..m.rank).map(|j| bf(m.b[r * rp + j]) * bf(m.a[j * k + c])).sum();
                    let want = bf(before[mi][r * k + c]) + m.scale * d;
                    if (bf(after[r * k + c]) - want).abs() > want.abs().max(1e-20) / 128.0 {
                        bad += 1;
                    }
                }
            }
            assert_eq!(bad, 0, "{}: {bad} merged weights off by more than 1 BF16 ulp", m.key);
        }
    }

    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini weights"]
    fn inkling_lora_dynamic_switch_and_merge() {
        let Some(dir) = model_dir() else {
            eprintln!("skipping: no model directory");
            return;
        };
        eprintln!("inkling LoRA test on {}", dir.display());
        let fx = Fixture {
            cfg: InklingModelConfig::from_file(dir.join("config.json")).unwrap(),
            quant: QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap(),
            st: SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap(),
            guard: MemoryGuard::new(MemoryGuardConfig::default()),
        };
        let root = std::env::temp_dir().join(format!("bare-lora-inkling-{}", std::process::id()));
        let mut e = fx.engine();
        let fp8 = e.fp8_dense.is_some();
        let specs = adapters(&e, &root);
        let base = run(&mut e);

        // controllers are fused into controller_mix: merge-only
        let err = e.load_lora_adapters(std::slice::from_ref(&specs[2]), false).unwrap_err();
        assert!(err.contains("--lora-merge"), "{err}");
        assert!(e.loaded_loras().is_empty());

        let dynamic = [specs[0].clone(), specs[1].clone(), specs[3].clone()];
        assert_eq!(e.load_lora_adapters(&dynamic, false).unwrap().len(), 3);
        assert_eq!(e.active_lora_fingerprint(), BASE_ADAPTER_FP);
        assert!(e
            .select_lora(Some("nope"))
            .unwrap_err()
            .starts_with("model_not_found: LoRA adapter \"nope\" is not loaded"));
        let base1 = run(&mut e);
        assert_eq!(bits(&base1), bits(&base), "base (rank 0 slots) != engine without LoRA");
        let captures = e.cuda_graph_captures();
        let fa = e.select_lora(Some("a")).unwrap();
        {
            // a prefix computed under one adapter is never reused under another
            e.reset_caches().unwrap();
            let ids = prompt();
            e.prefill_chunked(&ids, &[], |_, _, _, _| Ok(())).unwrap();
            let mut longer = ids.clone();
            longer.push(5);
            assert!(e.prefix_reuse_len(&longer, false) > 0);
            e.select_lora(None).unwrap();
            assert_eq!(e.prefix_reuse_len(&longer, false), 0, "KV of adapter a reused for base");
            e.select_lora(Some("a")).unwrap();
            assert!(e.prefix_reuse_len(&longer, false) > 0);
        }
        let a1 = run(&mut e);
        e.select_lora(None).unwrap();
        let base2 = run(&mut e);
        e.select_lora(Some("b")).unwrap();
        let b1 = run(&mut e);
        assert_eq!(e.select_lora(Some("a")).unwrap(), fa);
        let a2 = run(&mut e);
        assert_eq!(bits(&a1), bits(&a2), "adapter a not reproduced after a -> base -> b -> a");
        assert_eq!(bits(&base2), bits(&base), "base not reproduced");
        assert_ne!(bits(&a1), bits(&b1));
        e.select_lora(Some("last")).unwrap();
        let last = run(&mut e);
        assert_eq!(e.cuda_graph_captures(), captures, "adapter switches recaptured graphs");
        println!(
            "inkling LoRA a -> base -> b -> a with graphs: 0 ULP, {captures} captures, 0 recaptures \
             (base vs a decode cos {:.5}, vs b {:.5})",
            cosine(&base.1, &a1.1),
            cosine(&base.1, &b1.1)
        );
        drop(e);

        // merge: weights exact to 1 BF16 ulp; logits vs the dynamic branch
        let mut m = fx.engine();
        merge_checked(&mut m, &specs[3]);
        assert!(m.select_lora(None).unwrap_err().contains("cannot deselect"));
        let merged_last = run(&mut m);
        let c_last = cosines(&last, &merged_last);
        let c_base = cosines(&base, &merged_last);
        println!(
            "inkling LoRA dynamic vs merged (last layer + lm_head) cos prefill/decode/verify {c_last:.7?} \
             (base vs merged {c_base:.7?})"
        );
        // FP8 dense: the merged rows are re-quantized (new rowwise scales)
        let tol = if fp8 { 0.998 } else { 0.9999 };
        assert!(c_last.iter().all(|&c| c >= tol), "{c_last:?}");
        assert!(c_last.iter().zip(&c_base).all(|(l, b)| l > b), "merge not visible on some path");
        drop(m);
        let mut m = fx.engine();
        merge_checked(&mut m, &specs[0]);
        let c_a = cosines(&a1, &run(&mut m));
        // BF16 rounding of the merged early-layer weights is amplified through the looped
        // stack (the base model's own single-token vs batched logits agree at ~0.9998).
        println!("inkling LoRA dynamic vs merged (adapter a, early layers) cos {c_a:.7?}");
        assert!(c_a.iter().all(|&c| c >= 0.99), "{c_a:?}");
        drop(m);

        let mut c = fx.engine();
        merge_checked(&mut c, &specs[2]);
        let cc = cosine(&base.1, &run(&mut c).1);
        println!("inkling LoRA merged controllers: base vs merged decode cos {cc:.5}");
        assert!(cc < 0.99999, "controller merge had no effect");
        let _ = std::fs::remove_dir_all(&root);
    }
    /// Routed-expert adapter in three HF layouts on layers `[0, n / 2, n - 1]`: packed
    /// ParamWrapper (layer 0), 3D with a shared `A` (middle), per-expert `w2` for experts
    /// `0..16` (last layer).
    fn expert_adapter(e: &InklingEngine, root: &Path) -> LoraAdapterSpec {
        let tc = &e.cfg.text_config;
        let (h, it, en, r) = (
            tc.hidden_size,
            tc.intermediate_size,
            tc.n_routed_experts,
            4usize,
        );
        let n = e.weights.layers.len();
        let ex = |l: usize| format!("base_model.model.model.llm.layers.{l}.mlp.experts");
        let mut t = Tensors::new();
        let (p0, pm, pl) = (ex(0), ex(n / 2), ex(n - 1));
        t.push((
            format!("{p0}.lora_A.weight"),
            vec![en * r, h],
            values(501, en * r * h, 0.05),
        ));
        t.push((
            format!("{p0}.lora_B.weight"),
            vec![2 * it, en * r],
            values(502, 2 * it * en * r, 0.05),
        ));
        t.push((
            format!("{p0}.base_layer.lora_A.weight"),
            vec![en * r, it],
            values(503, en * r * it, 0.05),
        ));
        t.push((
            format!("{p0}.base_layer.lora_B.weight"),
            vec![h, en * r],
            values(504, h * en * r, 0.05),
        ));
        t.push((
            format!("{pm}.gate_up_proj.lora_A.weight"),
            vec![1, r, h],
            values(505, r * h, 0.05),
        ));
        t.push((
            format!("{pm}.gate_up_proj.lora_B.weight"),
            vec![en, 2 * it, r],
            values(506, en * 2 * it * r, 0.05),
        ));
        for x in 0..16.min(en) {
            t.push((
                format!("{pl}.{x}.w2.lora_A.weight"),
                vec![r, it],
                values(600 + x as u64, r * it, 0.05),
            ));
            t.push((
                format!("{pl}.{x}.w2.lora_B.weight"),
                vec![h, r],
                values(700 + x as u64, h * r, 0.05),
            ));
        }
        write_adapter(
            &root.join("ex"),
            r#"{"peft_type":"LORA","r":4,"lora_alpha":8}"#,
            &t,
        );
        LoraAdapterSpec {
            name: "ex".into(),
            dir: root.join("ex"),
            scale: 1.0,
        }
    }

    /// Multi-lane per-row adapter tables on the real checkpoint: an 8-row batch whose
    /// `batch_lora_rows_ptr` rows all name adapter X (linear, routed-expert and unembed hooks)
    /// reproduces `select_lora(X)` bit for bit, for X in {a, base, b, ex}; a mixed batch is
    /// deterministic and differs from every uniform one.
    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini weights"]
    fn inkling_lora_batch_rows_ptr_matches_select() {
        let Some(dir) = model_dir() else {
            eprintln!("SKIP: Inkling-2-Mini weights not found");
            return;
        };
        let fx = Fixture {
            cfg: InklingModelConfig::from_file(dir.join("config.json")).unwrap(),
            quant: QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap(),
            st: SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap(),
            guard: MemoryGuard::new(MemoryGuardConfig::default()),
        };
        let root =
            std::env::temp_dir().join(format!("bare-lora-inkling-rows-{}", std::process::id()));
        let mut e = fx.engine();
        let [a, b, ..] = adapters(&e, &root);
        let ex = expert_adapter(&e, &root);
        assert!(e
            .load_lora_adapters(std::slice::from_ref(&ex), true)
            .unwrap_err()
            .contains("--lora-merge cannot fuse routed"));
        e.load_lora_adapters(&[a, b, ex], false).unwrap();
        let prompt: Vec<u32> = prompt()[..8].to_vec();
        let last = |e: &mut InklingEngine| -> Vec<u32> {
            e.reset_caches().unwrap();
            e.prefill_chunked(&prompt, &[], |_, _, _, _| Ok(()))
                .unwrap();
            e.prefill_logits().iter().map(|x| x.to_bits()).collect()
        };
        let names = [Some("a"), None, Some("b"), Some("ex")];
        let mut solo = Vec::new();
        for n in names {
            e.select_lora(n).unwrap();
            solo.push(last(&mut e));
        }
        e.select_lora(None).unwrap();
        let rows_buf = bare_cuda::DeviceBuffer::alloc(8 * 4).unwrap();
        let set_rows = |e: &mut InklingEngine, rows: &[u32]| {
            let bytes: Vec<u8> = rows.iter().flat_map(|r| r.to_le_bytes()).collect();
            bare_cuda::copy_to_device_sync(rows_buf.as_device_ptr(), &bytes).unwrap();
            e.batch_lora_rows_ptr.set(rows_buf.as_device_ptr());
            e.clear_graphs();
        };
        for (i, n) in names.iter().enumerate() {
            let (slot, _) = e.lora_adapter_slot(*n).unwrap();
            set_rows(&mut e, &[slot; 8]);
            assert_eq!(last(&mut e), solo[i], "{n:?}: per-row table != select_lora");
        }
        let slots: Vec<u32> = names
            .iter()
            .map(|n| e.lora_adapter_slot(*n).unwrap().0)
            .collect();
        let mixed = [
            slots[0], slots[1], slots[2], slots[3], slots[0], slots[1], slots[3], slots[2],
        ];
        set_rows(&mut e, &mixed);
        let m1 = last(&mut e);
        let m2 = last(&mut e);
        assert_eq!(m1, m2, "mixed per-row batch is not deterministic");
        assert!(
            solo.iter().all(|s| *s != m1),
            "mixed batch equals a uniform batch"
        );
        assert!(solo[3] != solo[1], "routed-expert adapter had no effect");
        e.batch_lora_rows_ptr.set(0);
        e.clear_graphs();
        e.select_lora(Some("ex")).unwrap();
        assert_eq!(
            last(&mut e),
            solo[3],
            "single-slot path after per-row batches"
        );
        println!("inkling per-row LoRA tables (linear + routed experts + unembed) == select_lora for a / base / b / ex (0 ULP)");
    }

    /// Bank-level per-row routing with Inkling geometry (no checkpoint): rows `[a, base, b, a]`
    /// through the all-slots tables equal per-row `select` + single-slot launches at 0 ULP,
    /// for a linear hook and the routed-expert gate / up / down hooks.
    #[test]
    fn inkling_lora_rows_table_matches_select() {
        use crate::lora::{LoraBank, LoraHookDesc, LoraHookRegistry, LoraMoeHookDesc};
        use bare_cuda::lora_kernels::{LoraOut, MoeOut};
        if bare_cuda::init().is_err() || CudaDevice::count().unwrap_or(0) == 0 {
            return;
        }
        let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        ctx.set_current().unwrap();
        let stream = bare_cuda::CudaStream::new().unwrap();
        let (h, q, it, en) = (2304usize, 1024usize, 256usize, 32usize);
        let mut reg = LoraHookRegistry::new();
        let lin = reg.add(LoraHookDesc {
            key: "layers.0.attn.wq_du".into(),
            in_features: h,
            out_rows: q,
            row_offset: 0,
            ld_out: q,
            dynamic: true,
            merge: None,
        });
        let mut moe = [0usize; 3];
        for (i, (pn, k, n, off, ld)) in [
            ("gate_proj", h, it, 0, 2 * it),
            ("up_proj", h, it, it, 2 * it),
            ("down_proj", it, h, 0, h),
        ]
        .into_iter()
        .enumerate()
        {
            moe[i] = reg.add_moe(LoraMoeHookDesc {
                key: format!("layers.0.mlp.experts.{pn}"),
                n_experts: en,
                topk: 8,
                in_features: k,
                out_rows: n,
                row_offset: off,
                ld_out: ld,
            });
        }
        let root = std::env::temp_dir().join(format!("bare-lora-rows-unit-{}", std::process::id()));
        let pre = "base_model.model.model.llm.layers.0";
        let mk = |name: &str, seed: u64, r: usize| {
            let t: Tensors = vec![
                (
                    format!("{pre}.attn.wq_du.lora_A.weight"),
                    vec![r, h],
                    values(seed, r * h, 0.05),
                ),
                (
                    format!("{pre}.attn.wq_du.lora_B.weight"),
                    vec![q, r],
                    values(seed + 1, q * r, 0.05),
                ),
                (
                    format!("{pre}.mlp.experts.gate_up_proj.lora_A.weight"),
                    vec![en, r, h],
                    values(seed + 2, en * r * h, 0.05),
                ),
                (
                    format!("{pre}.mlp.experts.gate_up_proj.lora_B.weight"),
                    vec![en, 2 * it, r],
                    values(seed + 3, en * 2 * it * r, 0.05),
                ),
                (
                    format!("{pre}.mlp.experts.down_proj.lora_A.weight"),
                    vec![1, r, it],
                    values(seed + 4, r * it, 0.05),
                ),
                (
                    format!("{pre}.mlp.experts.down_proj.lora_B.weight"),
                    vec![en, h, r],
                    values(seed + 5, en * h * r, 0.05),
                ),
            ];
            write_adapter(
                &root.join(name),
                r#"{"peft_type":"LORA","r":8,"lora_alpha":16}"#,
                &t,
            );
            LoraAdapterSpec {
                name: name.into(),
                dir: root.join(name),
                scale: 1.0,
            }
        };
        let specs = [mk("a", 11, 8), mk("b", 21, 16)];
        let mut bank = LoraBank::load(&reg, &specs, false, &stream, 64).unwrap();
        assert_eq!((bank.num_linear_hooks(), bank.num_moe_hooks()), (1, 3));
        let up = |bytes: &[u8]| {
            let b = bare_cuda::DeviceBuffer::alloc(bytes.len().max(16)).unwrap();
            bare_cuda::copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
            b
        };
        let dl = |ptr: u64, n: usize| {
            let mut v = vec![0u8; n];
            bare_cuda::copy_from_device_sync(&mut v, ptr).unwrap();
            v
        };
        let bf16 = |v: Vec<f32>| -> Vec<u8> {
            v.into_iter()
                .flat_map(|x| {
                    let b = x.to_bits();
                    (((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes()
                })
                .collect()
        };
        let m = 4usize;
        let rows = [1u32, 0, 2, 1];
        let names = [None, Some("a"), Some("b")];
        let d_rows = up(&rows
            .iter()
            .flat_map(|r| r.to_le_bytes())
            .collect::<Vec<u8>>());
        let x = bf16(values(91, m * h, 1.0));
        let act = bf16(values(92, m * 8 * it, 1.0));
        let ids: Vec<u8> = (0..m * 8)
            .flat_map(|i| (((i * 13) % en) as i32).to_le_bytes())
            .collect();
        let (dx, dact, dids) = (up(&x), up(&act), up(&ids));
        let y0 = bf16(values(93, m * q, 1.0));
        let p0 = bf16(values(94, m * h, 1.0));
        // batched, per-row
        let (y, dgu, proj) = (up(&y0), up(&vec![0u8; m * 8 * 2 * it * 2]), up(&p0));
        bank.select(Some("b"), &stream).unwrap(); // the active slot must not matter
        bank.apply_rows(
            &stream,
            lin,
            d_rows.as_device_ptr(),
            dx.as_device_ptr(),
            h,
            y.as_device_ptr(),
            m,
            LoraOut::Bf16Add,
        )
        .unwrap();
        for hk in [moe[0], moe[1]] {
            bank.apply_moe(
                &stream,
                hk,
                d_rows.as_device_ptr(),
                dx.as_device_ptr(),
                h,
                false,
                dids.as_device_ptr(),
                m,
                dgu.as_device_ptr(),
                MoeOut::PairWrite,
            )
            .unwrap();
        }
        bank.apply_moe(
            &stream,
            moe[2],
            d_rows.as_device_ptr(),
            dact.as_device_ptr(),
            it,
            true,
            dids.as_device_ptr(),
            m,
            proj.as_device_ptr(),
            MoeOut::TopkSumAdd,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let (gy, ggu, gp) = (
            dl(y.as_device_ptr(), m * q * 2),
            dl(dgu.as_device_ptr(), m * 8 * 2 * it * 2),
            dl(proj.as_device_ptr(), m * h * 2),
        );
        for (r, &ad) in rows.iter().enumerate() {
            bank.select(names[ad as usize], &stream).unwrap();
            let y1 = up(&y0[r * q * 2..(r + 1) * q * 2]);
            let g1 = up(&vec![0u8; 8 * 2 * it * 2]);
            let p1 = up(&p0[r * h * 2..(r + 1) * h * 2]);
            let x1 = dx.as_device_ptr() + (r * h * 2) as u64;
            let ids1 = dids.as_device_ptr() + (r * 8 * 4) as u64;
            bank.apply_rows(
                &stream,
                lin,
                0,
                x1,
                h,
                y1.as_device_ptr(),
                1,
                LoraOut::Bf16Add,
            )
            .unwrap();
            for hk in [moe[0], moe[1]] {
                bank.apply_moe(
                    &stream,
                    hk,
                    0,
                    x1,
                    h,
                    false,
                    ids1,
                    1,
                    g1.as_device_ptr(),
                    MoeOut::PairWrite,
                )
                .unwrap();
            }
            let a1 = dact.as_device_ptr() + (r * 8 * it * 2) as u64;
            bank.apply_moe(
                &stream,
                moe[2],
                0,
                a1,
                it,
                true,
                ids1,
                1,
                p1.as_device_ptr(),
                MoeOut::TopkSumAdd,
            )
            .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(
                &gy[r * q * 2..(r + 1) * q * 2],
                &dl(y1.as_device_ptr(), q * 2)[..],
                "linear row {r}"
            );
            assert_eq!(
                &ggu[r * 8 * 2 * it * 2..(r + 1) * 8 * 2 * it * 2],
                &dl(g1.as_device_ptr(), 8 * 2 * it * 2)[..],
                "gate/up row {r}"
            );
            assert_eq!(
                &gp[r * h * 2..(r + 1) * h * 2],
                &dl(p1.as_device_ptr(), h * 2)[..],
                "down row {r}"
            );
        }
        assert_eq!(
            &gp[h * 2..2 * h * 2],
            &p0[h * 2..2 * h * 2],
            "base row must be untouched"
        );
        assert!(
            ggu[8 * 2 * it * 2..2 * 8 * 2 * it * 2]
                .iter()
                .all(|&b| b == 0),
            "base row delta_gu must be zero"
        );
        let _ = std::fs::remove_dir_all(&root);
        println!("inkling per-row LoRA tables: rows [a, base, b, a] == select + single-slot launches (0 ULP)");
    }
}
