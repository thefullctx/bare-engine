//! Qwen4-35B-A3B (`qwen4_exp`) kernels: embedding, (1+w) / gated RMSNorm, 4-stream
//! hyper-connections, PLE n-gram embedding, Gated DeltaNet (recurrent verify / commit and
//! chunked prefill), QSA sparse attention with its block indexer, and the NVFP4 MoE
//! (router, W4A16 dequant and native block-scaled W4A4 experts, shared expert, combine).
//!
//! Numerics follow `docs/qwen4-spec.md` §4 (the oracle `scripts/qwen4_oracle.py`). Every
//! kernel is row independent: row 0 of an M = 8 launch is bit-identical to an M = 1 launch.
//!
//! All buffers are raw device pointers (`u64`) in the layouts documented per method.
//! Stateful ops take a [`Rows`] (how many rows to commit: host scalar or device `*const i32`)
//! and a [`Pos`] (first position of the launch: host scalar or device `*const i32`), so the
//! verify / commit pair can be captured in a CUDA graph.

use std::ffi::{c_int, c_void};

use crate::fp8_kernels::{
    w8a8_eligible, w8a8_scale_bytes, w8a8_scratch_bytes, Fp8GemmMode, W8A8_SMEM, W8A8_TILE,
};
use crate::{CudaError, CudaModule, CudaStream};

pub const QWEN4_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4.cubin"));

/// Residual stream width (one stream).
pub const HIDDEN: usize = 2048;
/// Hyper-connection streams.
pub const HC: usize = 4;
/// Residual width (`HC * HIDDEN`).
pub const RESID: usize = HC * HIDDEN;
/// Hyper-connection low rank.
pub const HC_LOWRANK: usize = 256;
/// DeltaNet heads / dims.
pub const DN_QK_HEADS: usize = 16;
pub const DN_V_HEADS: usize = 32;
pub const DN_HEAD_DIM: usize = 128;
/// DeltaNet conv channels (q | k | v).
pub const DN_CONV_DIM: usize = 2 * DN_QK_HEADS * DN_HEAD_DIM + DN_V_HEADS * DN_HEAD_DIM;
/// QSA heads / dims.
pub const QSA_HEADS: usize = 16;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_ROT_DIM: usize = 64;
/// QSA indexer.
pub const IDX_HEADS: usize = 4;
pub const IDX_HEAD_DIM: usize = 128;
pub const IDX_RATIO: usize = 4;
/// Keys per split of the sparse attention.
pub const QSA_SPLIT: usize = 64;
/// L2-resident row sub-slice for sparse attention (`o_part` working set <= 8.25 MiB << 24 MiB L2).
pub const QSA_ATTN_SUBROWS: usize = 16;
/// PLE.
pub const PLE_CONV_STATE: usize = 9;
/// Max rows of the register-resident recurrent DeltaNet step.
pub const DN_MAX_VERIFY_ROWS: usize = 8;
/// Dynamic shared memory of `qwen4_deltanet_prefill_chunk64` (must match qwen4.cu).
const DNP_SMEM: u32 =
    2 * 64 * 136 * 2 + 6 * 64 * 4 + 2 * 64 * 65 * 4 + 2 * 32 * 136 * 2 + 64 * 33 * 4;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

extern "C" {
    fn cuFuncSetAttribute(hfunc: *mut c_void, attrib: c_int, value: c_int) -> c_int;
}

/// Most survivors [`Qwen4Kernels::verify_survivors`] reports per row (`SURV_CAP` in qwen4.cu).
pub const VERIFY_SURVIVOR_CAP: usize = 128;
/// Largest `top_k` the survivor kernel serves; leaves room for ties under the cap.
pub const VERIFY_SURVIVOR_MAX_TOP_K: usize = 64;
/// Rows one survivor output block describes.
pub const VERIFY_SURVIVOR_ROWS: usize = 8;

/// Bytes of a survivor output block for `m` rows: eight u32 counts, then `m` rows of
/// [`VERIFY_SURVIVOR_CAP`] `(u32 id, f32 logit)` pairs.
pub const fn verify_survivor_bytes(m: usize) -> usize {
    VERIFY_SURVIVOR_ROWS * 4 + m * VERIFY_SURVIVOR_CAP * 8
}

/// Which logits of a verify row survive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurvivorCut {
    /// At least the `k`-th largest logit, ties included; `1..=VERIFY_SURVIVOR_MAX_TOP_K`.
    TopK(u32),
    /// `(logit - max) * inv_t >= log_cut` in FP32.
    MinP { inv_t: f32, log_cut: f32 },
}

/// Number of rows to commit: a host scalar, or a device `*const i32` read at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    Host(i32),
    Device(u64),
}

impl Rows {
    fn split(self) -> (i32, u64) {
        match self {
            Rows::Host(n) => (n, 0),
            Rows::Device(p) => (0, p),
        }
    }
}

/// Absolute position of the first row of a launch: host scalar or device `*const i32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pos {
    Host(i32),
    Device(u64),
}

impl Pos {
    fn split(self) -> (i32, u64) {
        match self {
            Pos::Host(n) => (n, 0),
            Pos::Device(p) => (0, p),
        }
    }
}

/// Inputs of a Gated DeltaNet layer step.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetIn {
    /// Post-conv q | k | v rows, `[M, ld_qkv]` BF16.
    pub qkv: u64,
    pub ld_qkv: i32,
    /// `in_proj_a(h)` / `in_proj_b(h)` rows, `[M, ld_ab]` BF16 (32 heads).
    pub a: u64,
    pub b: u64,
    pub ld_ab: i32,
    /// `A_log`, `dt_bias` `[32]` BF16.
    pub a_log: u64,
    pub dt_bias: u64,
}

/// PLE n-gram table and hashing parameters.
#[derive(Clone, Copy, Debug)]
pub struct PleTable {
    /// Device array of `split_ngram_parts` u64 pointers to shards `[shard_rows, 128]`.
    pub shard_ptrs: u64,
    pub shard_rows: i64,
    /// Some(scale) for E4M3, None for unscaled BF16.
    pub weight_scale: Option<f32>,
    /// `layer_multipliers [3]`, `ngram_heads_vocab_sizes [16]`, `ngram_heads_offsets [16]` (i64).
    pub multipliers: u64,
    pub vocab_sizes: u64,
    pub offsets: u64,
    pub eos: i32,
}

/// QSA KV cache: `[rows, 2, 256]` BF16 K and V, contiguous or paged.
#[derive(Clone, Copy, Debug)]
pub struct QsaCache {
    pub k: u64,
    pub v: u64,
    /// `*const i32` page table (0 = contiguous).
    pub block_table: u64,
    /// Rows per page (0 = contiguous).
    pub page_size: i32,
}

/// QSA indexer state and scratch.
#[derive(Clone, Copy, Debug)]
pub struct QsaIndexer {
    /// `q_layernorm` / `k_layernorm` weights `[128]`.
    pub q_ln: u64,
    pub k_ln: u64,
    /// Block keys `[max_blocks, 128]` BF16.
    pub block_keys: u64,
    /// Raw-key tail: entry e = position 4 floor(base / 4) + e, `[base % 4 + M, 128]` BF16
    /// (the persistent `[16, 128]` tail, or a prefill scratch `[M + 4, 128]` seeded with
    /// [`Qwen4Kernels::qsa_tail_commit`] and `Rows::Host(0)`).
    pub raw_tail: u64,
    /// Score scratch `[M, max_blocks]` f32.
    pub scores: u64,
    pub max_blocks: i32,
    /// Budget in blocks (`indexer_budget / 4`).
    pub budget_blocks: i32,
}

/// Selected-key lists produced by the indexer.
#[derive(Clone, Copy, Debug)]
pub struct QsaSelection {
    /// `[M, max_sel]` i32 absolute positions (ascending), `[M]` i32 counts.
    pub idx: u64,
    pub count: u64,
    /// `>= 4 * budget_blocks + 3`.
    pub max_sel: i32,
}

/// One layer's NVFP4 routed experts (see `qwen4.cu` §4.8 for the layout).
#[derive(Clone, Copy, Debug)]
pub struct NvFp4Experts {
    pub w13_packed: u64,
    /// Gate/up group scales. W4A4 loads 16 bytes at a time; the base must be 16-byte aligned.
    pub w13_scale: u64,
    pub w13_scale2: u64,
    pub w13_input_scale: u64,
    pub w2_packed: u64,
    pub w2_scale: u64,
    pub w2_scale2: u64,
    pub w2_input_scale: u64,
    pub n_experts: i32,
    pub hidden: i32,
    pub inter: i32,
    /// Every expert shares one gate and one up input scale, bit for bit (W4A4 prefill
    /// then quantizes each token once instead of once per routed pair; same bytes).
    pub w13_shared_input_scale: bool,
}

/// Router output and expert grouping buffers for `M` rows.
#[derive(Clone, Copy, Debug)]
pub struct MoeRouting {
    /// `[M, topk]` i32 / BF16.
    pub topk_ids: u64,
    pub topk_w: u64,
    /// `[E + 1]` i32, `[M * topk]` i32, `[E]` i32, `[1]` i32.
    pub expert_start: u64,
    pub pair_list: u64,
    pub active: u64,
    pub n_active: u64,
    /// Router logits scratch `[M, E]` BF16 (0 = compute the logits inside the router
    /// kernel; one CTA per row is bandwidth-limited at small M).
    pub logits: u64,
}

/// BF16 shared expert of one layer.
#[derive(Clone, Copy, Debug)]
pub struct SharedExpert {
    /// `gate_proj`, `up_proj [I, H]`, `down_proj [H, I]`, `shared_expert_gate [1, H]`.
    pub gate: u64,
    pub up: u64,
    pub down: u64,
    pub gate_logit: u64,
    pub inter: i32,
    /// `[I]`, `[I]`, `[H]` f32 row scales when `gate` / `up` / `down` are rowwise E4M3
    /// (`--fp8-dense`); 0 = BF16. `gate_logit` is always BF16.
    pub gate_scale: u64,
    pub up_scale: u64,
    pub down_scale: u64,
}

/// Dense `[N, K]` weight: BF16 (`scale == 0`) or rowwise E4M3 with `[N]` f32 scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dense {
    pub w: u64,
    pub scale: u64,
}

impl Dense {
    pub fn bf16(w: u64) -> Self {
        Self { w, scale: 0 }
    }
}

/// Scratch of the MoE block for `M` rows.
#[derive(Clone, Copy, Debug)]
pub struct MoeScratch {
    /// `[M * topk, I]` BF16 (W4A16), or in W4A4 mode the down-projection input already
    /// quantized per pair row (stride `2 I` bytes: e2m1 `[I / 2]` then ue4m3 `[I / 16]`);
    /// `[M * topk, H]` BF16.
    pub h: u64,
    pub y: u64,
    /// Shared expert `[M, I_shared]`, `[M, H]`, `[M]` BF16.
    pub sh_h: u64,
    pub sh_y: u64,
    pub sh_gate: u64,
}

/// MoE expert arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeMode {
    /// BF16 activations against dequantized BF16 weights (HF / oracle `bf16`).
    W4A16,
    /// NVFP4 activations (static input scale, dynamic ue4m3 block scales) on the native
    /// block-scaled MMA (oracle `w4a4`).
    W4A4,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DenseSlice {
    w: u64,
    scale: u64,
    y: u64,
    ldy: i64,
    n: i32,
    end: u32,
}
const _: () = assert!(std::mem::size_of::<DenseSlice>() == 40);

#[derive(Clone, Copy)]
enum Arg {
    Group(*mut c_void),
    P(u64),
    I(i32),
    F(f32),
    L(i64),
    W([u64; 4]),
}

impl Arg {
    fn ptr(&mut self) -> *mut c_void {
        match self {
            Arg::Group(v) => *v,
            Arg::P(v) => v as *mut u64 as *mut c_void,
            Arg::I(v) => v as *mut i32 as *mut c_void,
            Arg::F(v) => v as *mut f32 as *mut c_void,
            Arg::L(v) => v as *mut i64 as *mut c_void,
            Arg::W(v) => v.as_mut_ptr() as *mut c_void,
        }
    }
}

fn invalid(message: String) -> CudaError {
    CudaError {
        code: -1,
        name: String::from("InvalidArgument"),
        message,
        op: "qwen4_kernels",
    }
}

fn ensure(cond: bool, what: impl FnOnce() -> String) -> Result<(), CudaError> {
    if cond {
        Ok(())
    } else {
        Err(invalid(what()))
    }
}

/// Decode HC launch geometry; must match the same-named constants in `kernels/qwen4.cu`.
const HC_DOWN_DEC_WARPS: usize = 2;
const HC_UP_DEC_COLS: usize = 2;
const HC_UP_DEC_WARPS: usize = 8;

/// Which `M > 8` prefill `hc_down` kernel [`Qwen4Kernels::hc_mix`] launches per sub-slice.
#[derive(Clone, Copy)]
enum HcDown {
    /// Chain-tiled kernel from 320 rows, v1 below.
    Auto,
    /// `qwen4_hc_down_silu_prefill_v1_bf16` (previous tiling).
    V1,
    /// `qwen4_hc_down_silu_prefill_bf16` (chain-tiled) at every row count.
    Tiled,
}

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// Kernel descriptor of up to four `(weights, destination, row stride, columns)` projections
/// tiled `cols` wide, and the total number of column tiles.
fn dense_group(
    projections: &[(Dense, u64, usize, usize)],
    cols: usize,
) -> Result<([DenseSlice; 4], u32), CudaError> {
    let mut group = [DenseSlice::default(); 4];
    let mut end = 0;
    for (d, &(w, y, ldy, n)) in group.iter_mut().zip(projections) {
        ensure(ldy >= n, || String::from("invalid grouped dense stride"))?;
        end += cdiv(n, cols);
        *d = DenseSlice {
            w: w.w,
            scale: w.scale,
            y,
            ldy: ldy as i64,
            n: n as i32,
            end,
        };
    }
    Ok((group, end))
}

pub struct Qwen4Kernels {
    quantize_activations: *mut c_void,
    dense_w8a8: *mut c_void,
    dense_w8a8_grouped: *mut c_void,
    verify_survivors: *mut c_void,
    qwen4_dense_gemv_grouped: *mut c_void,
    qwen4_dense_gemm_mma_grouped: *mut c_void,
    _module: CudaModule,
    embed: *mut c_void,
    rms_grouped: *mut c_void,
    rms_gated: *mut c_void,
    gemv: *mut c_void,
    hc_down: *mut c_void,
    hc_down_decode: *mut c_void,
    hc_down_prefill: *mut c_void,
    hc_down_prefill_v1: *mut c_void,
    hc_up_mix: *mut c_void,
    hc_up_mix_decode: *mut c_void,
    hc_down_decode_v0: *mut c_void,
    hc_up_mix_decode_v0: *mut c_void,
    hc_up_mix_prefill: *mut c_void,
    hc_combine: *mut c_void,
    hc_combine_rmsnorm: *mut c_void,
    ple_hash: *mut c_void,
    ple_gate_norm: *mut c_void,
    ple_conv_add: *mut c_void,
    ple_commit: *mut c_void,
    dn_conv: *mut c_void,
    dn_conv_commit: *mut c_void,
    dn_recurrent: *mut c_void,
    dn_prefill: *mut c_void,
    dn_fast: *mut c_void,
    hc_partial: *mut c_void,
    hc_fast_down: *mut c_void,
    hc_fast_up: *mut c_void,
    qsa_prep: *mut c_void,
    idx_prep: *mut c_void,
    idx_block_keys: *mut c_void,
    idx_scores: *mut c_void,
    idx_scores_r8: *mut c_void,
    idx_select: *mut c_void,
    idx_select_ref: *mut c_void,
    idx_tail_commit: *mut c_void,
    attn_partial: *mut c_void,
    attn_partial_fast: *mut c_void,
    attn_combine: *mut c_void,
    attn_combine_fast: *mut c_void,
    router: *mut c_void,
    align: *mut c_void,
    w13_w4a16: *mut c_void,
    w2_w4a16: *mut c_void,
    w13_w4a4: *mut c_void,
    w13_stream: *mut c_void,
    pack_w13: *mut c_void,
    pack_w13_tokens: *mut c_void,
    w13_prepacked: *mut c_void,
    w13_prepacked_tokens: *mut c_void,
    w2_w4a4: *mut c_void,
    w2_stream: *mut c_void,
    shared_gate_up: *mut c_void,
    moe_combine: *mut c_void,
    dense_gemv: *mut c_void,
    dense_mma: *mut c_void,
    shared_gate_up_fp8: *mut c_void,
    silu_mul: *mut c_void,
    tap_rows: *mut c_void,
    argmax: *mut c_void,
    accept: *mut c_void,
    commit_finalize: *mut c_void,
    ple_hash_tree: *mut c_void,
    ple_conv_add_tree: *mut c_void,
    ple_commit_tree: *mut c_void,
    dn_conv_tree: *mut c_void,
    dn_conv_commit_tree: *mut c_void,
    dn_recurrent_tree: *mut c_void,
    qsa_prep_tree: *mut c_void,
    idx_prep_tree: *mut c_void,
    idx_scores_committed_r8: *mut c_void,
    idx_tree_local_scores: *mut c_void,
    idx_select_tree: *mut c_void,
    qsa_commit_tree: *mut c_void,
    accept_tree: *mut c_void,
    compact_tree_taps: *mut c_void,
    commit_tree_finalize: *mut c_void,
}

// SAFETY: `Qwen4Kernels` holds its `CudaModule` (`Send + Sync`) plus `CUfunction` handles
// looked up from it at construction; they are never mutated afterwards and stay valid until
// the module unloads on drop. Launching a function from several threads is thread-safe in
// the driver; launches carry their own parameters and stream.
unsafe impl Send for Qwen4Kernels {}
unsafe impl Sync for Qwen4Kernels {}

impl Qwen4Kernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(QWEN4_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        let k = Self {
            quantize_activations: get("qwen4_quantize_activations_bf16")?,
            dense_w8a8: get("qwen4_dense_gemm_w8a8_mma")?,
            dense_w8a8_grouped: get("qwen4_dense_gemm_w8a8_mma_grouped")?,
            verify_survivors: get("qwen4_verify_survivors")?,
            embed: get("qwen4_embed_repeat4_bf16")?,
            rms_grouped: get("qwen4_rmsnorm_1pw_grouped_bf16")?,
            rms_gated: get("qwen4_rmsnorm_gated_sigmoid_bf16")?,
            gemv: get("qwen4_gemv_bf16")?,
            hc_down: get("qwen4_hc_down_silu_bf16")?,
            hc_down_decode: get("qwen4_hc_down_silu_decode_bf16")?,
            hc_down_prefill: get("qwen4_hc_down_silu_prefill_bf16")?,
            hc_down_prefill_v1: get("qwen4_hc_down_silu_prefill_v1_bf16")?,
            hc_up_mix: get("qwen4_hc_up_mix_bf16")?,
            hc_up_mix_decode: get("qwen4_hc_up_mix_decode_bf16")?,
            hc_down_decode_v0: get("qwen4_hc_down_silu_decode_v0_bf16")?,
            hc_up_mix_decode_v0: get("qwen4_hc_up_mix_decode_v0_bf16")?,
            hc_up_mix_prefill: get("qwen4_hc_up_mix_prefill_bf16")?,
            hc_combine: get("qwen4_hc_combine_bf16")?,
            hc_combine_rmsnorm: get("qwen4_hc_combine_rmsnorm_bf16")?,
            ple_hash: get("qwen4_ple_hash_gather")?,
            ple_gate_norm: get("qwen4_ple_gate_norm_bf16")?,
            ple_conv_add: get("qwen4_ple_conv_add_bf16")?,
            ple_commit: get("qwen4_ple_commit_state")?,
            dn_conv: get("qwen4_deltanet_conv_silu_bf16")?,
            dn_conv_commit: get("qwen4_deltanet_conv_commit_bf16")?,
            dn_recurrent: get("qwen4_deltanet_recurrent_m8")?,
            dn_fast: get("qwen4_deltanet_prefill_chunk64_fast")?,
            hc_partial: get("qwen4_hc_down_partial")?,
            hc_fast_down: get("qwen4_hc_down_silu_fast")?,
            hc_fast_up: get("qwen4_hc_up_mix_fast")?,
            dn_prefill: get("qwen4_deltanet_prefill_chunk64")?,
            qsa_prep: get("qwen4_qsa_qkv_prep_bf16")?,
            idx_prep: get("qwen4_qsa_indexer_prep_bf16")?,
            idx_block_keys: get("qwen4_qsa_block_keys_bf16")?,
            idx_scores: get("qwen4_qsa_block_scores")?,
            idx_scores_r8: get("qwen4_qsa_block_scores_r8")?,
            idx_select: get("qwen4_qsa_select")?,
            idx_select_ref: get("qwen4_qsa_select_ref")?,
            idx_tail_commit: get("qwen4_qsa_tail_commit_bf16")?,
            attn_partial: get("qwen4_qsa_attn_partial_bf16")?,
            attn_partial_fast: get("qwen4_qsa_attn_partial_fast_bf16")?,
            attn_combine: get("qwen4_qsa_attn_combine_gate_bf16")?,
            attn_combine_fast: get("qwen4_qsa_attn_combine_gate_fast_bf16")?,
            router: get("qwen4_moe_router_bf16")?,
            align: get("qwen4_moe_align")?,
            w13_w4a16: get("qwen4_moe_w13_w4a16")?,
            w2_w4a16: get("qwen4_moe_w2_w4a16")?,
            w13_w4a4: get("qwen4_moe_w13_w4a4")?,
            w13_stream: get("qwen4_moe_w13_stream")?,
            pack_w13: get("qwen4_moe_pack_w13")?,
            pack_w13_tokens: get("qwen4_moe_pack_w13_tokens")?,
            w13_prepacked: get("qwen4_moe_w13_prepacked")?,
            w13_prepacked_tokens: get("qwen4_moe_w13_prepacked_tokens")?,
            w2_w4a4: get("qwen4_moe_w2_w4a4")?,
            w2_stream: get("qwen4_moe_w2_stream")?,
            shared_gate_up: get("qwen4_shared_gate_up_bf16")?,
            moe_combine: get("qwen4_moe_combine_bf16")?,
            dense_gemv: get("qwen4_dense_gemv")?,
            dense_mma: get("qwen4_dense_gemm_mma")?,
            shared_gate_up_fp8: get("qwen4_shared_gate_up_fp8")?,
            silu_mul: get("qwen4_silu_mul_bf16")?,
            tap_rows: get("qwen4_tap_rows_bf16")?,
            argmax: get("qwen4_argmax_rows")?,
            accept: get("qwen4_accept_greedy")?,
            commit_finalize: get("qwen4_commit_finalize")?,
            ple_hash_tree: get("qwen4_ple_hash_gather_tree")?,
            ple_conv_add_tree: get("qwen4_ple_conv_add_tree_bf16")?,
            ple_commit_tree: get("qwen4_ple_commit_tree_state")?,
            dn_conv_tree: get("qwen4_deltanet_conv_silu_tree_bf16")?,
            dn_conv_commit_tree: get("qwen4_deltanet_conv_commit_tree_bf16")?,
            dn_recurrent_tree: get("qwen4_deltanet_recurrent_tree_m8")?,
            qsa_prep_tree: get("qwen4_qsa_qkv_prep_tree_bf16")?,
            idx_prep_tree: get("qwen4_qsa_indexer_prep_tree_bf16")?,
            idx_scores_committed_r8: get("qwen4_qsa_block_scores_committed_r8")?,
            idx_tree_local_scores: get("qwen4_qsa_tree_local_scores_bf16")?,
            idx_select_tree: get("qwen4_qsa_select_tree")?,
            qsa_commit_tree: get("qwen4_qsa_commit_tree_bf16")?,
            accept_tree: get("qwen4_accept_tree_greedy")?,
            compact_tree_taps: get("qwen4_compact_tree_taps_bf16")?,
            commit_tree_finalize: get("qwen4_commit_tree_finalize")?,
            qwen4_dense_gemv_grouped: get("qwen4_dense_gemv_grouped")?,
            qwen4_dense_gemm_mma_grouped: get("qwen4_dense_gemm_mma_grouped")?,
            _module: module,
        };
        for (kernel, smem) in [
            (k.dn_prefill, DNP_SMEM),
            (k.dn_fast, DNP_SMEM),
            (k.dense_w8a8, W8A8_SMEM),
            (k.dense_w8a8_grouped, W8A8_SMEM),
        ] {
            // SAFETY: kernel is a live function handle of the module owned by `k`.
            let code = unsafe {
                cuFuncSetAttribute(
                    kernel,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as c_int,
                )
            };
            if code != crate::ffi::CUDA_SUCCESS {
                return Err(CudaError {
                    code,
                    name: format!("CUresult({code})"),
                    message: String::from("qwen4 prefill shared-memory opt-in failed"),
                    op: "cuFuncSetAttribute",
                });
            }
        }
        Ok(k)
    }

    fn launch<const N: usize>(
        &self,
        func: *mut c_void,
        grid: (u32, u32, u32),
        block: u32,
        smem: u32,
        stream: &CudaStream,
        mut args: [Arg; N],
    ) -> Result<(), CudaError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let mut ptrs = [std::ptr::null_mut::<c_void>(); N];
        for (p, a) in ptrs.iter_mut().zip(args.iter_mut()) {
            *p = a.ptr();
        }
        // SAFETY: `func` is a live handle of the owned module; `ptrs` points at `args`, which
        // outlive the call and match the kernel's parameter list (checked per wrapper).
        let code = unsafe {
            crate::ffi::cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block,
                1,
                1,
                smem,
                stream.raw(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if code == crate::ffi::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError {
                code,
                name: format!("CUresult({code})"),
                message: String::from("qwen4 kernel launch failed"),
                op: "cuLaunchKernel",
            })
        }
    }

    // ------------------------------------------------------------------ embedding / norms

    /// `x [M, 4 * hidden] = repeat(embed[ids], 4)`; `ids [M]` i32.
    pub fn embed_repeat4(
        &self,
        stream: &CudaStream,
        ids: u64,
        embed: u64,
        x: u64,
        m: usize,
        hidden: usize,
    ) -> Result<(), CudaError> {
        ensure(hidden.is_multiple_of(8), || format!("hidden {hidden} % 8"))?;
        self.launch(
            self.embed,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(ids),
                Arg::P(embed),
                Arg::P(x),
                Arg::I(m as i32),
                Arg::I(hidden as i32),
                Arg::I(HC as i32),
            ],
        )
    }

    /// Grouped `(1 + w)` RMSNorm over `group` channels (128 / 256 / 2048) of rows `width`
    /// wide; `w` has `w_len` entries indexed by `channel % w_len`. Strides in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_1pw_grouped(
        &self,
        stream: &CudaStream,
        x: u64,
        x_stride: usize,
        w: u64,
        w_len: usize,
        y: u64,
        y_stride: usize,
        m: usize,
        width: usize,
        group: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure(
            group > 0 && width.is_multiple_of(group) && group.is_multiple_of(32),
            || format!("rmsnorm width {width} group {group}"),
        )?;
        self.launch(
            self.rms_grouped,
            ((width / group) as u32, m as u32, 1),
            group.min(256) as u32,
            0,
            stream,
            [
                Arg::P(x),
                Arg::L(x_stride as i64),
                Arg::P(w),
                Arg::I(w_len as i32),
                Arg::P(y),
                Arg::L(y_stride as i64),
                Arg::I(m as i32),
                Arg::I(group as i32),
                Arg::F(eps),
            ],
        )
    }

    /// DeltaNet output norm: `x, z, y [M, 32, 128]`, `w [128]`.
    pub fn rmsnorm_gated_sigmoid(
        &self,
        stream: &CudaStream,
        x: u64,
        z: u64,
        w: u64,
        y: u64,
        m: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let rows = m * DN_V_HEADS;
        self.launch(
            self.rms_gated,
            (rows as u32, 1, 1),
            DN_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(x),
                Arg::P(z),
                Arg::P(w),
                Arg::P(y),
                Arg::I(rows as i32),
                Arg::I(DN_HEAD_DIM as i32),
                Arg::F(eps),
            ],
        )
    }

    /// Row-independent BF16 linear `y [M, N] = x [M, K] W [N, K]^T` (fp32 accumulation).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16(
        &self,
        stream: &CudaStream,
        x: u64,
        ldx: usize,
        w: u64,
        y: u64,
        ldy: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(8) && ldx.is_multiple_of(8), || {
            format!("gemv K {k} / ldx {ldx} must be multiples of 8")
        })?;
        self.launch(
            self.gemv,
            (cdiv(n, 8), cdiv(m, 8), 1),
            256,
            0,
            stream,
            [
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::P(w),
                Arg::P(y),
                Arg::L(ldy as i64),
                Arg::I(m as i32),
                Arg::I(n as i32),
                Arg::I(k as i32),
            ],
        )
    }

    // ------------------------------------------------------------------ hyper-connections

    /// `mixed [M, 2048] = mean_s(sigmoid(up(silu(down(normed) / 4))) * normed)`.
    /// `normed [M, 8192]` (from [`Self::rmsnorm_1pw_grouped`], group 2048), `down [256, 8192]`,
    /// `up [8192, 256]`, `scratch [M, 256]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix(
        &self,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        up: u64,
        scratch: u64,
        mixed: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.hc_mix_impl(stream, normed, down, up, scratch, mixed, m, HcDown::Auto)
    }

    /// [`Self::hc_mix`] with the v1 `M > 8` `hc_down` tiling (`qwen4_hc_down_silu_prefill_v1_bf16`)
    /// at every row count (the dispatcher uses it below 320 rows), kept as the byte-equality
    /// oracle and timing baseline for the chain-tiled kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_prefill_v1(
        &self,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        up: u64,
        scratch: u64,
        mixed: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.hc_mix_impl(stream, normed, down, up, scratch, mixed, m, HcDown::V1)
    }

    /// [`Self::hc_mix`] with the chain-tiled `M > 8` `hc_down` kernel forced at every row
    /// count (the dispatcher uses it from 320 rows), for byte-equality tests.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_prefill_tiled(
        &self,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        up: u64,
        scratch: u64,
        mixed: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.hc_mix_impl(stream, normed, down, up, scratch, mixed, m, HcDown::Tiled)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mix_impl(
        &self,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        up: u64,
        scratch: u64,
        mixed: u64,
        m: usize,
        down_path: HcDown,
    ) -> Result<(), CudaError> {
        if m == 0 {
            return Ok(());
        }
        if m <= 8 {
            self.hc_down_decode(stream, normed, down, scratch, m)?;
            return self.hc_up_mix_decode(stream, scratch, up, normed, mixed, m);
        }
        // Sub-slice prefill `hc_down -> hc_up_mix` pairs to <= 512 rows so `normed` (8 MiB) +
        // `down` (4 MiB) + `up` (4 MiB) = 16 MiB stays hot inside GB10's 24 MiB L2 cache between
        // `hc_down` and `hc_up_mix` even when outer `PREFILL_ROWS = 1024`.
        const HC_L2_ROWS: usize = 512;
        for r0 in (0..m).step_by(HC_L2_ROWS) {
            let sub_m = (m - r0).min(HC_L2_ROWS);
            let normed_sub = normed + (r0 * RESID * 2) as u64;
            let scratch_sub = scratch + (r0 * HC_LOWRANK * 2) as u64;
            let mixed_sub = mixed + (r0 * HIDDEN * 2) as u64;
            if sub_m <= 8 {
                self.hc_down_decode(stream, normed_sub, down, scratch_sub, sub_m)?;
                self.hc_up_mix_decode(stream, scratch_sub, up, normed_sub, mixed_sub, sub_m)?;
            } else {
                // The 32 x 32 chain-tiled kernel launches only 8 CTAs per 32 rows, so below
                // ~320 rows it underfills GB10's 48 SMs; the v1 tiling is faster there.
                const HC_DOWN_TILED_MIN_ROWS: usize = 320;
                let v1 = match down_path {
                    HcDown::Auto => sub_m < HC_DOWN_TILED_MIN_ROWS,
                    HcDown::V1 => true,
                    HcDown::Tiled => false,
                };
                let (down_fn, grid) = if v1 {
                    (
                        self.hc_down_prefill_v1,
                        (cdiv(HC_LOWRANK, 16), cdiv(sub_m, 8), 1),
                    )
                } else {
                    (
                        self.hc_down_prefill,
                        (cdiv(HC_LOWRANK, 32), cdiv(sub_m, 32), 1),
                    )
                };
                self.launch(
                    down_fn,
                    grid,
                    128,
                    0,
                    stream,
                    [
                        Arg::P(normed_sub),
                        Arg::P(down),
                        Arg::P(scratch_sub),
                        Arg::I(sub_m as i32),
                        Arg::F(1.0 / HC as f32),
                    ],
                )?;
                self.launch(
                    self.hc_up_mix_prefill,
                    (cdiv(HIDDEN, 8), cdiv(sub_m, 32), 1),
                    256,
                    0,
                    stream,
                    [
                        Arg::P(scratch_sub),
                        Arg::P(up),
                        Arg::P(normed_sub),
                        Arg::P(mixed_sub),
                        Arg::I(sub_m as i32),
                    ],
                )?;
            }
        }
        Ok(())
    }

    /// Decode HC part 1 (`m` in 1..=8): `scratch [m, 256] = silu(bf16(bf16(normed . down^T) / 4))`.
    /// One warp per (column, row).
    pub fn hc_down_decode(
        &self,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        scratch: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        let grid = cdiv(HC_LOWRANK * m, HC_DOWN_DEC_WARPS);
        self.hc_down_decode_with(
            self.hc_down_decode,
            grid,
            HC_DOWN_DEC_WARPS,
            stream,
            normed,
            down,
            scratch,
            m,
        )
    }

    /// Decode HC part 2 (`m` in 1..=8):
    /// `mixed [m, 2048] = mean_s(bf16(sigmoid(scratch . up^T)) * normed)`.
    ///
    /// `m == 1` launches the frozen 128-thread kernel ([`Self::hc_up_mix_decode_v0`]),
    /// which is already near peak bandwidth. The 256-thread CTA adds launch overhead
    /// at one row, so the wider kernel is only used for `m` in 2..=8.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_mix_decode(
        &self,
        stream: &CudaStream,
        scratch: u64,
        up: u64,
        normed: u64,
        mixed: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        if m == 1 {
            return self.hc_up_mix_decode_v0(stream, scratch, up, normed, mixed, m);
        }
        let grid = cdiv(HIDDEN, HC_UP_DEC_COLS * HC_UP_DEC_WARPS);
        self.hc_up_mix_decode_with(
            self.hc_up_mix_decode,
            grid,
            HC_UP_DEC_WARPS,
            stream,
            scratch,
            up,
            normed,
            mixed,
            m,
        )
    }

    /// Frozen pre-Phase-4 [`Self::hc_down_decode`]; byte-equality oracle for tests only.
    pub fn hc_down_decode_v0(
        &self,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        scratch: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.hc_down_decode_with(
            self.hc_down_decode_v0,
            cdiv(HC_LOWRANK, 2),
            2,
            stream,
            normed,
            down,
            scratch,
            m,
        )
    }

    /// Frozen pre-Phase-4 up-mix kernel. [`Self::hc_up_mix_decode`] launches it at
    /// `m == 1`; for `m` in 2..=8 it is the byte-equality oracle only.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_mix_decode_v0(
        &self,
        stream: &CudaStream,
        scratch: u64,
        up: u64,
        normed: u64,
        mixed: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.hc_up_mix_decode_with(
            self.hc_up_mix_decode_v0,
            cdiv(HIDDEN, 4),
            4,
            stream,
            scratch,
            up,
            normed,
            mixed,
            m,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_down_decode_with(
        &self,
        func: *mut c_void,
        grid: u32,
        warps_per_cta: usize,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        scratch: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        assert!((1..=8).contains(&m), "hc_down_decode: m = {m}");
        self.launch(
            func,
            (grid, 1, 1),
            32 * warps_per_cta as u32,
            0,
            stream,
            [
                Arg::P(normed),
                Arg::P(down),
                Arg::P(scratch),
                Arg::I(m as i32),
                Arg::I(HC_LOWRANK as i32),
                Arg::I(RESID as i32),
                Arg::F(1.0 / HC as f32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_up_mix_decode_with(
        &self,
        func: *mut c_void,
        grid: u32,
        warps_per_cta: usize,
        stream: &CudaStream,
        scratch: u64,
        up: u64,
        normed: u64,
        mixed: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        assert!((1..=8).contains(&m), "hc_up_mix_decode: m = {m}");
        self.launch(
            func,
            (grid, 1, 1),
            32 * warps_per_cta as u32,
            0,
            stream,
            [
                Arg::P(scratch),
                Arg::P(up),
                Arg::P(normed),
                Arg::P(mixed),
                Arg::I(m as i32),
            ],
        )
    }

    /// Opt-in prefill only. dots is a dead M x RESID BF16 scratch region.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_fast(
        &self, stream: &CudaStream, normed: u64, down: u64, up: u64,
        t: u64, dots: u64, mixed: u64, m: usize,
    ) -> Result<(), CudaError> {
        self.launch(self.hc_partial, (2, cdiv(m, 64), 8), 256, 0, stream,
            [Arg::P(normed), Arg::P(down), Arg::P(dots), Arg::I(m as i32)])?;
        self.launch(self.hc_fast_down, (m as u32, 1, 1), 256, 0, stream,
            [Arg::P(dots), Arg::P(t), Arg::I(m as i32)])?;
        self.dense_gemm_mma(stream, t, HC_LOWRANK, Dense::bf16(up), dots,
            RESID, m, RESID, HC_LOWRANK, false)?;
        self.launch(self.hc_fast_up, (cdiv(HIDDEN, 256), m as u32, 1), 256, 0, stream,
            [Arg::P(dots), Arg::P(normed), Arg::P(mixed), Arg::I(m as i32)])
    }

    /// Reference generic 8x8 warp-dot HC mix (`qwen4_hc_down_silu_bf16` + `qwen4_hc_up_mix_bf16`),
    /// retained as an exactness oracle for parity tests.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_reference(
        &self,
        stream: &CudaStream,
        normed: u64,
        down: u64,
        up: u64,
        scratch: u64,
        mixed: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            self.hc_down,
            (cdiv(HC_LOWRANK, 8), cdiv(m, 8), 1),
            256,
            0,
            stream,
            [
                Arg::P(normed),
                Arg::P(down),
                Arg::P(scratch),
                Arg::I(m as i32),
                Arg::I(HC_LOWRANK as i32),
                Arg::I(RESID as i32),
                Arg::F(1.0 / HC as f32),
            ],
        )?;
        self.launch(
            self.hc_up_mix,
            (cdiv(HIDDEN, 8), cdiv(m, 8), 1),
            256,
            0,
            stream,
            [
                Arg::P(scratch),
                Arg::P(up),
                Arg::P(normed),
                Arg::P(mixed),
                Arg::I(m as i32),
                Arg::I(HIDDEN as i32),
                Arg::I(HC_LOWRANK as i32),
                Arg::I(HC as i32),
            ],
        )
    }

    /// In place `x += flatten(block_out[:, None] * 2 sigmoid(normed inject^T / 4)[:, :, None])`.
    /// `x, normed [M, 8192]`, `block_out [M, 2048]`, `inject [4, 8192]`.
    pub fn hc_combine(
        &self,
        stream: &CudaStream,
        x: u64,
        normed: u64,
        block_out: u64,
        inject: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.launch(
            self.hc_combine,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(x),
                Arg::P(normed),
                Arg::P(block_out),
                Arg::P(inject),
                Arg::I(m as i32),
                Arg::I(HIDDEN as i32),
                Arg::F(1.0 / HC as f32),
            ],
        )
    }

    /// Fused `hc_combine` + next sub-layer grouped `(1 + w)` RMSNorm (`group = 2048`, `width = 8192`).
    /// Safe when `normed_out == normed_in`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_rmsnorm(
        &self,
        stream: &CudaStream,
        x: u64,
        normed_in: u64,
        block_out: u64,
        inject: u64,
        norm_w: u64,
        w_len: usize,
        normed_out: u64,
        m: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        if m == 0 {
            return Ok(());
        }
        ensure(w_len > 0 && RESID.is_multiple_of(w_len), || {
            format!("hc_combine_rmsnorm w_len {w_len} must divide {RESID}")
        })?;
        self.launch(
            self.hc_combine_rmsnorm,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(x),
                Arg::P(normed_in),
                Arg::P(block_out),
                Arg::P(inject),
                Arg::P(norm_w),
                Arg::I(w_len as i32),
                Arg::P(normed_out),
                Arg::I(m as i32),
                Arg::F(1.0 / HC as f32),
                Arg::F(eps),
            ],
        )
    }

    // ------------------------------------------------------------------ PLE

    /// N-gram row ids and FP8 gather: `emb [M, 2048]` BF16, optional `row_ids [M, 16]` i64
    /// (0 = skip). `hist [2]` u32 (initialised to eos) advances by all `M` ids only when
    /// `commit`; otherwise it is left untouched for [`Self::ple_commit_state`].
    #[allow(clippy::too_many_arguments)]
    pub fn ple_hash_gather(
        &self,
        stream: &CudaStream,
        table: &PleTable,
        hist: u64,
        ids: u64,
        m: usize,
        row_ids: u64,
        emb: u64,
        commit: bool,
    ) -> Result<(), CudaError> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            self.ple_hash,
            (m.saturating_sub(1).max(1) as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(hist),
                Arg::P(ids),
                Arg::I(m as i32),
                Arg::I(table.eos),
                Arg::P(table.multipliers),
                Arg::P(table.vocab_sizes),
                Arg::P(table.offsets),
                Arg::P(table.shard_ptrs),
                Arg::L(table.shard_rows),
                Arg::F(table.weight_scale.unwrap_or(1.0)),
                Arg::I(table.weight_scale.is_none() as i32),
                Arg::P(row_ids),
                Arg::P(emb),
                Arg::I(commit as i32),
            ],
        )
    }

    /// PLE gate, norm, dilated conv and residual add:
    /// `x [M, 8192] += gated + silu(conv(norm_conv(gated)))` with
    /// `gated = sigmoid(signed_sqrt(k . q / sqrt(2048))) * v`.
    /// `q_normed`, `k_normed [M, 8192]` ((1+w) group-2048 norms of `x` / `key_proj(emb)`),
    /// `v [M, 2048]` (`value_proj(emb)`), `norm_conv_w [8192]`, `conv_w [8192, 4]`,
    /// `conv_state [9, 8192]`. Scratch kept for the commit: `n_rows [M, 8192]` BF16 and
    /// `gate [M, 4]` f32 (the signed-sqrt gate, as BF16 values). `ple_out [M, 8192]` (0 =
    /// skip) receives `gated + c`. `commit = Some(rows)` advances `conv_state` in the same
    /// launch; `None` leaves it for [`Self::ple_commit_state`].
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_conv_add(
        &self,
        stream: &CudaStream,
        q_normed: u64,
        k_normed: u64,
        v: u64,
        norm_conv_w: u64,
        conv_w: u64,
        conv_state: u64,
        n_rows: u64,
        gate: u64,
        x: u64,
        ple_out: u64,
        m: usize,
        eps: f32,
        commit: Option<Rows>,
    ) -> Result<(), CudaError> {
        self.launch(
            self.ple_gate_norm,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(q_normed),
                Arg::P(k_normed),
                Arg::P(v),
                Arg::P(norm_conv_w),
                Arg::P(gate),
                Arg::P(n_rows),
                Arg::I(m as i32),
                Arg::F(eps),
            ],
        )?;
        let (n_host, d_n) = commit.map_or((0, 0), Rows::split);
        self.launch(
            self.ple_conv_add,
            (cdiv(RESID, 256), cdiv(m, 16), 1),
            256,
            0,
            stream,
            [
                Arg::P(x),
                Arg::P(v),
                Arg::P(gate),
                Arg::P(n_rows),
                Arg::P(conv_state),
                Arg::P(conv_w),
                Arg::P(ple_out),
                Arg::I(m as i32),
                Arg::I(commit.is_some() as i32),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    /// Commit `accepted` rows of a non-committing PLE launch: advances `hist` by
    /// `ids[0..accepted]` and `conv_state` by `n_rows[0..accepted]`.
    pub fn ple_commit_state(
        &self,
        stream: &CudaStream,
        hist: u64,
        conv_state: u64,
        ids: u64,
        n_rows: u64,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.ple_commit,
            (cdiv(RESID, 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(hist),
                Arg::P(conv_state),
                Arg::P(ids),
                Arg::P(n_rows),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    // ------------------------------------------------------------------ Gated DeltaNet

    /// Causal depthwise conv (k = 4) + SiLU: `input`, `out [M, 8192]`, `state [3, 8192]`
    /// (pre-conv rows), `w [8192, 4]`. `commit = Some(rows)` advances the state in-launch.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_conv_silu(
        &self,
        stream: &CudaStream,
        input: u64,
        out: u64,
        state: u64,
        w: u64,
        m: usize,
        commit: Option<Rows>,
    ) -> Result<(), CudaError> {
        let (n_host, d_n) = commit.map_or((0, 0), Rows::split);
        self.launch(
            self.dn_conv,
            (cdiv(DN_CONV_DIM, 256), cdiv(m, 16), 1),
            256,
            0,
            stream,
            [
                Arg::P(input),
                Arg::P(out),
                Arg::P(state),
                Arg::P(w),
                Arg::I(m as i32),
                Arg::I(DN_CONV_DIM as i32),
                Arg::I(commit.is_some() as i32),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    /// Advance the conv state by `accepted` pre-conv rows of `input` (after a verify).
    pub fn deltanet_conv_commit(
        &self,
        stream: &CudaStream,
        state: u64,
        input: u64,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.dn_conv_commit,
            (cdiv(DN_CONV_DIM, 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(state),
                Arg::P(input),
                Arg::I(DN_CONV_DIM as i32),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn deltanet_recurrent(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        o: u64,
        m: usize,
        write_state: bool,
        rows: Rows,
    ) -> Result<(), CudaError> {
        ensure((1..=DN_MAX_VERIFY_ROWS).contains(&m), || {
            format!("deltanet recurrent M {m} not in 1..=8")
        })?;
        let (n_host, d_n) = rows.split();
        self.launch(
            self.dn_recurrent,
            (DN_V_HEADS as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(inp.qkv),
                Arg::I(inp.ld_qkv),
                Arg::P(inp.a),
                Arg::P(inp.b),
                Arg::I(inp.ld_ab),
                Arg::P(inp.a_log),
                Arg::P(inp.dt_bias),
                Arg::P(state),
                Arg::P(o),
                Arg::I(m as i32),
                Arg::I(write_state as i32),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    /// Recurrent verify of M (1..=8) tokens from the committed `state [32, 128, 128]` f32,
    /// which is not modified. `o [M, 32, 128]` BF16.
    pub fn deltanet_verify_m8(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        o: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.deltanet_recurrent(stream, inp, state, o, m, false, Rows::Host(m as i32))
    }

    /// Replay the first `accepted` of the `m` verified tokens into `state`.
    pub fn deltanet_commit_m8(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        m: usize,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        self.deltanet_recurrent(stream, inp, state, 0, m, true, accepted)
    }

    /// Single-token decode: output and in-place state update in one launch.
    pub fn deltanet_step_in_place(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        o: u64,
    ) -> Result<(), CudaError> {
        self.deltanet_recurrent(stream, inp, state, o, 1, true, Rows::Host(1))
    }

    /// Chunked (64) prefill of M tokens seeded from `state` (updated in place).
    pub fn deltanet_prefill_chunk64(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        o: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.launch_wy(self.dn_prefill, stream, inp, state, o, m)
    }

    pub fn deltanet_prefill_chunk64_fast(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        o: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.launch_wy(self.dn_fast, stream, inp, state, o, m)
    }

    fn launch_wy(
        &self,
        kernel: *mut c_void,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        o: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.launch(
            kernel,
            (
                DN_V_HEADS as u32,
                (DN_HEAD_DIM / 32) as u32,
                if m == 0 { 0 } else { 1 },
            ),
            256,
            DNP_SMEM,
            stream,
            [
                Arg::P(inp.qkv),
                Arg::I(inp.ld_qkv),
                Arg::P(inp.a),
                Arg::P(inp.b),
                Arg::I(inp.ld_ab),
                Arg::P(inp.a_log),
                Arg::P(inp.dt_bias),
                Arg::P(state),
                Arg::P(o),
                Arg::I(m as i32),
            ],
        )
    }

    // ------------------------------------------------------------------ QSA

    /// q / k (1+w) head norms and partial NeoX RoPE; k / v written to the cache at
    /// positions `pos + row`. `qg [M, 16 * 512]` (`q_proj` output, q | gate per head),
    /// `kp`, `vp [M, 512]`, `q_out [M, 16, 256]`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_qkv_prep(
        &self,
        stream: &CudaStream,
        qg: u64,
        kp: u64,
        vp: u64,
        q_norm: u64,
        k_norm: u64,
        q_out: u64,
        cache: &QsaCache,
        m: usize,
        pos: Pos,
        theta: f32,
        eps: f32,
    ) -> Result<(), CudaError> {
        let (base, d_pos) = pos.split();
        self.launch(
            self.qsa_prep,
            ((QSA_HEADS + QSA_KV_HEADS) as u32, m as u32, 1),
            QSA_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(qg),
                Arg::P(kp),
                Arg::P(vp),
                Arg::P(q_norm),
                Arg::P(k_norm),
                Arg::P(q_out),
                Arg::P(cache.k),
                Arg::P(cache.v),
                Arg::P(cache.block_table),
                Arg::I(cache.page_size),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )
    }

    /// Indexer: iq norm + RoPE (`iq_out [M, 4, 128]` scratch), raw keys into the tail,
    /// block keys of every block completed by this launch, then per-row top-k block
    /// selection expanded to token positions (plus the unfinished tail).
    /// `iqk [M, 640]` = `index_qk_proj(h)`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_and_select(
        &self,
        stream: &CudaStream,
        iqk: u64,
        iq_out: u64,
        idx: &QsaIndexer,
        sel: &QsaSelection,
        m: usize,
        pos: Pos,
        theta: f32,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure(sel.max_sel >= 4 * idx.budget_blocks + 3, || {
            format!("max_sel {} < 4 * budget + 3", sel.max_sel)
        })?;
        let (base, d_pos) = pos.split();
        self.launch(
            self.idx_prep,
            ((IDX_HEADS + 1) as u32, m as u32, 1),
            IDX_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(iqk),
                Arg::P(idx.q_ln),
                Arg::P(iq_out),
                Arg::P(idx.raw_tail),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        self.launch(
            self.idx_block_keys,
            (cdiv(m + IDX_RATIO - 1, IDX_RATIO), 1, 1),
            IDX_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(idx.raw_tail),
                Arg::P(idx.k_ln),
                Arg::P(idx.block_keys),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        // When host position is known and every row in this launch satisfies C <= budget_blocks,
        // qwen4_qsa_select takes all completed blocks directly without reading `idx.scores`.
        let (run_scores, max_c_bound) = match pos {
            Pos::Host(b) if b >= 0 => {
                let max_c = ((b as usize) + m) / IDX_RATIO;
                let capped = max_c.min(idx.max_blocks as usize);
                (max_c > (idx.budget_blocks as usize), capped)
            }
            _ => (true, idx.max_blocks as usize),
        };
        if run_scores && m > 0 && max_c_bound > 0 {
            if m == 1 {
                self.launch(
                    self.idx_scores,
                    (cdiv(max_c_bound, 128), 1, 1),
                    128,
                    0,
                    stream,
                    [
                        Arg::P(iq_out),
                        Arg::P(idx.block_keys),
                        Arg::I(m as i32),
                        Arg::I(base),
                        Arg::P(d_pos),
                        Arg::P(idx.scores),
                        Arg::I(idx.max_blocks),
                    ],
                )?;
            } else {
                self.launch(
                    self.idx_scores_r8,
                    (cdiv(max_c_bound, 32), cdiv(m, 8), 1),
                    128,
                    0,
                    stream,
                    [
                        Arg::P(iq_out),
                        Arg::P(idx.block_keys),
                        Arg::I(m as i32),
                        Arg::I(base),
                        Arg::P(d_pos),
                        Arg::P(idx.scores),
                        Arg::I(idx.max_blocks),
                    ],
                )?;
            }
        }
        self.launch(
            self.idx_select,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::I(idx.budget_blocks),
                Arg::P(idx.scores),
                Arg::I(idx.max_blocks),
                Arg::P(sel.idx),
                Arg::P(sel.count),
                Arg::I(sel.max_sel),
            ],
        )
    }

    /// Reference un-tiled indexer + selection pipeline (preserved for bit-exact parity verification).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_and_select_ref(
        &self,
        stream: &CudaStream,
        iqk: u64,
        iq_out: u64,
        idx: &QsaIndexer,
        sel: &QsaSelection,
        m: usize,
        pos: Pos,
        theta: f32,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure(sel.max_sel >= 4 * idx.budget_blocks + 3, || {
            format!("max_sel {} < 4 * budget + 3", sel.max_sel)
        })?;
        let (base, d_pos) = pos.split();
        self.launch(
            self.idx_prep,
            ((IDX_HEADS + 1) as u32, m as u32, 1),
            IDX_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(iqk),
                Arg::P(idx.q_ln),
                Arg::P(iq_out),
                Arg::P(idx.raw_tail),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        self.launch(
            self.idx_block_keys,
            (cdiv(m + IDX_RATIO - 1, IDX_RATIO), 1, 1),
            IDX_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(idx.raw_tail),
                Arg::P(idx.k_ln),
                Arg::P(idx.block_keys),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        self.launch(
            self.idx_scores,
            (cdiv(idx.max_blocks as usize, 128), m as u32, 1),
            128,
            0,
            stream,
            [
                Arg::P(iq_out),
                Arg::P(idx.block_keys),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::P(idx.scores),
                Arg::I(idx.max_blocks),
            ],
        )?;
        self.launch(
            self.idx_select_ref,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::I(idx.budget_blocks),
                Arg::P(idx.scores),
                Arg::I(idx.max_blocks),
                Arg::P(sel.idx),
                Arg::P(sel.count),
                Arg::I(sel.max_sel),
            ],
        )
    }

    /// Shift the raw-key tail after accepting `accepted` rows of a launch that started at
    /// `pos` (`src == dst` in place; `src` = prefill scratch, `dst` = persistent tail).
    /// With `Rows::Host(0)` and `src != dst` it seeds a scratch with the committed tail.
    pub fn qsa_tail_commit(
        &self,
        stream: &CudaStream,
        src: u64,
        dst: u64,
        pos: Pos,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        let (base, d_pos) = pos.split();
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.idx_tail_commit,
            (1, 1, 1),
            IDX_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(src),
                Arg::P(dst),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    /// Number of key splits for a selection of at most `max_sel` keys.
    pub fn qsa_splits(max_sel: usize) -> usize {
        max_sel.div_ceil(QSA_SPLIT)
    }

    /// Sparse GQA attention over the selected keys with the fused output gate:
    /// `out [M, 4096] = bf16(attn * bf16(sigmoid(gate)))`, gate read from `qg`.
    /// Scratch: `o_part [min(M, QSA_ATTN_SUBROWS), 16, splits, 256]` f32,
    /// `ml_part [min(M, QSA_ATTN_SUBROWS), 16, splits, 2]` f32 with `splits = qsa_splits(sel.max_sel)`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_attn_gated(
        &self,
        stream: &CudaStream,
        q: u64,
        qg: u64,
        cache: &QsaCache,
        sel: &QsaSelection,
        o_part: u64,
        ml_part: u64,
        out: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        self.qsa_sparse_attn_gated_subrows(
            stream,
            q,
            qg,
            cache,
            sel,
            o_part,
            ml_part,
            out,
            m,
            None,
            QSA_ATTN_SUBROWS,
        )
    }

    /// Position-aware sparse GQA attention with adaptive L2-resident row sub-slicing
    /// (`sub_rows` bounded so `sub_m * splits <= QSA_ATTN_SUBROWS * max_splits`) and
    /// host-known active split bounding (`Pos::Host`), preserving position-invariant grids
    /// for `Pos::Device` CUDA graph capture/replay.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_attn_gated_at(
        &self,
        stream: &CudaStream,
        q: u64,
        qg: u64,
        cache: &QsaCache,
        sel: &QsaSelection,
        o_part: u64,
        ml_part: u64,
        out: u64,
        m: usize,
        pos: Option<Pos>,
    ) -> Result<(), CudaError> {
        let max_splits = Self::qsa_splits(sel.max_sel as usize).max(1);
        let sub_rows = match pos {
            Some(Pos::Host(base)) if base >= 0 && m > QSA_ATTN_SUBROWS => {
                let end_pos = (base as usize) + m;
                let max_keys = end_pos.min(sel.max_sel as usize);
                let piece_splits = Self::qsa_splits(max_keys).max(1).min(max_splits);
                let cap_rows = ((QSA_ATTN_SUBROWS * max_splits) / piece_splits).max(1);
                let target = if end_pos <= 512 {
                    64
                } else if end_pos <= 1024 {
                    32
                } else if end_pos <= 16384 {
                    16
                } else {
                    8
                };
                target.min(cap_rows)
            }
            _ => QSA_ATTN_SUBROWS,
        };
        self.qsa_sparse_attn_gated_subrows(
            stream, q, qg, cache, sel, o_part, ml_part, out, m, pos, sub_rows,
        )
    }

    /// Sparse GQA attention with an explicit L2 row sub-slice size (`sub_rows >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_attn_gated_subrows(
        &self,
        stream: &CudaStream,
        q: u64,
        qg: u64,
        cache: &QsaCache,
        sel: &QsaSelection,
        o_part: u64,
        ml_part: u64,
        out: u64,
        m: usize,
        pos: Option<Pos>,
        sub_rows: usize,
    ) -> Result<(), CudaError> {
        if m == 0 {
            return Ok(());
        }
        let step = sub_rows.max(1);
        let max_splits = Self::qsa_splits(sel.max_sel as usize).max(1);
        let max_sel_u = sel.max_sel as usize;
        for r0 in (0..m).step_by(step) {
            let sub_m = (m - r0).min(step);
            let splits = match pos {
                Some(Pos::Host(base)) if base >= 0 => {
                    let max_keys = ((base as usize) + r0 + sub_m).min(max_sel_u);
                    Self::qsa_splits(max_keys).max(1).min(max_splits)
                }
                _ => max_splits,
            };
            let q_sub = q + (r0 * QSA_HEADS * QSA_HEAD_DIM * 2) as u64;
            let qg_sub = qg + (r0 * QSA_HEADS * 2 * QSA_HEAD_DIM * 2) as u64;
            let sel_idx_sub = sel.idx + (r0 * max_sel_u * 4) as u64;
            let sel_cnt_sub = sel.count + (r0 * 4) as u64;
            let out_sub = out + (r0 * QSA_HEADS * QSA_HEAD_DIM * 2) as u64;
            self.launch(
                self.attn_partial_fast,
                (splits as u32, QSA_KV_HEADS as u32, sub_m as u32),
                256,
                0,
                stream,
                [
                    Arg::P(q_sub),
                    Arg::P(cache.k),
                    Arg::P(cache.v),
                    Arg::P(cache.block_table),
                    Arg::I(cache.page_size),
                    Arg::P(sel_idx_sub),
                    Arg::P(sel_cnt_sub),
                    Arg::I(sel.max_sel),
                    Arg::P(o_part),
                    Arg::P(ml_part),
                    Arg::I(splits as i32),
                ],
            )?;
            self.launch(
                self.attn_combine_fast,
                (QSA_HEADS as u32, sub_m as u32, 1),
                QSA_HEAD_DIM as u32,
                0,
                stream,
                [
                    Arg::P(o_part),
                    Arg::P(ml_part),
                    Arg::P(qg_sub),
                    Arg::P(out_sub),
                    Arg::I(sub_m as i32),
                    Arg::I(splits as i32),
                ],
            )?;
        }
        Ok(())
    }

    /// Reference single-batch sparse GQA attention (preserved for bit-exact parity verification).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_attn_gated_ref(
        &self,
        stream: &CudaStream,
        q: u64,
        qg: u64,
        cache: &QsaCache,
        sel: &QsaSelection,
        o_part: u64,
        ml_part: u64,
        out: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        let splits = Self::qsa_splits(sel.max_sel as usize);
        self.launch(
            self.attn_partial,
            (splits as u32, QSA_KV_HEADS as u32, m as u32),
            256,
            0,
            stream,
            [
                Arg::P(q),
                Arg::P(cache.k),
                Arg::P(cache.v),
                Arg::P(cache.block_table),
                Arg::I(cache.page_size),
                Arg::P(sel.idx),
                Arg::P(sel.count),
                Arg::I(sel.max_sel),
                Arg::P(o_part),
                Arg::P(ml_part),
                Arg::I(splits as i32),
            ],
        )?;
        self.launch(
            self.attn_combine,
            (QSA_HEADS as u32, m as u32, 1),
            QSA_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(o_part),
                Arg::P(ml_part),
                Arg::P(qg),
                Arg::P(out),
                Arg::I(m as i32),
                Arg::I(splits as i32),
            ],
        )
    }

    // ------------------------------------------------------------------ MoE

    /// Router: softmax_fp32 over `E` logits, top-k (k <= 8), renormalized BF16 weights.
    /// `probs [M, E]` f32 optional (0 = skip).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router(
        &self,
        stream: &CudaStream,
        x: u64,
        router_w: u64,
        m: usize,
        n_experts: usize,
        topk: usize,
        routing: &MoeRouting,
        probs: u64,
    ) -> Result<(), CudaError> {
        self.moe_router_with(
            stream,
            x,
            router_w,
            m,
            n_experts,
            topk,
            routing,
            probs,
            &|_| Ok(()),
        )
    }

    /// [`Self::moe_router`] with a hook run on the precomputed BF16 router logits
    /// (`routing.logits [M, E]`, required non-zero when the hook does anything) before top-k:
    /// the LoRA router delta.
    pub fn moe_router_with(
        &self,
        stream: &CudaStream,
        x: u64,
        router_w: u64,
        m: usize,
        n_experts: usize,
        topk: usize,
        routing: &MoeRouting,
        probs: u64,
        logits_hook: &dyn Fn(u64) -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        ensure(
            n_experts <= 512 && (1..=8).contains(&topk) && topk <= n_experts,
            || format!("router E {n_experts} topk {topk}"),
        )?;
        if routing.logits != 0 {
            self.gemv_bf16(
                stream,
                x,
                HIDDEN,
                router_w,
                routing.logits,
                n_experts,
                m,
                n_experts,
                HIDDEN,
            )?;
            logits_hook(routing.logits)?;
        }
        self.launch(
            self.router,
            (m as u32, 1, 1),
            1024,
            0,
            stream,
            [
                Arg::P(x),
                Arg::P(router_w),
                Arg::P(routing.logits),
                Arg::I(m as i32),
                Arg::I(n_experts as i32),
                Arg::I(HIDDEN as i32),
                Arg::I(topk as i32),
                Arg::P(routing.topk_ids),
                Arg::P(routing.topk_w),
                Arg::P(probs),
            ],
        )
    }

    /// Group the `M * topk` (row, slot) pairs by expert.
    pub fn moe_align(
        &self,
        stream: &CudaStream,
        routing: &MoeRouting,
        m: usize,
        topk: usize,
        n_experts: usize,
    ) -> Result<(), CudaError> {
        ensure(n_experts <= 1024, || format!("align E {n_experts}"))?;
        self.launch(
            self.align,
            (1, 1, 1),
            1024,
            0,
            stream,
            [
                Arg::P(routing.topk_ids),
                Arg::I((m * topk) as i32),
                Arg::I(n_experts as i32),
                Arg::P(routing.expert_start),
                Arg::P(routing.pair_list),
                Arg::P(routing.active),
                Arg::P(routing.n_active),
            ],
        )
    }

    /// Routed experts of the aligned pairs: `h [M * topk, I]` then `y [M * topk, H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts(
        &self,
        stream: &CudaStream,
        mode: MoeMode,
        x: u64,
        experts: &NvFp4Experts,
        routing: &MoeRouting,
        scratch: &MoeScratch,
        m: usize,
        topk: usize,
    ) -> Result<(), CudaError> {
        self.moe_stage(stream, mode, x, experts, routing, scratch, m, topk, 1)?;
        self.moe_stage(stream, mode, x, experts, routing, scratch, m, topk, 2)
    }

    /// One routed-expert stage: 1 = gate / up + silu-mul (`h`), 2 = down (`y`).
    /// At 512 rows, W4A4 stage 1 reads `routing.topk_ids` and uses `scratch.y` as
    /// temporary storage. Both buffers must remain live until stage 1 finishes on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_stage(
        &self,
        stream: &CudaStream,
        mode: MoeMode,
        x: u64,
        experts: &NvFp4Experts,
        routing: &MoeRouting,
        scratch: &MoeScratch,
        m: usize,
        topk: usize,
        stage: u8,
    ) -> Result<(), CudaError> {
        self.moe_stage_lora(
            stream, mode, x, experts, routing, scratch, m, topk, stage, 0, 0,
        )
    }

    /// [`Self::moe_stage`] with routed-expert LoRA operands (stage 1 only, `0` = none):
    /// `delta_gu` `[M * topk, 2 I]` BF16 pre-SiLU deltas (gate | up) indexed by pair, and
    /// (W4A4) `h_out` `[M * topk, I]` BF16 copy of the activation for the LoRA down
    /// (W4A16 already leaves BF16 `h` in `scratch.h`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_stage_lora(
        &self,
        stream: &CudaStream,
        mode: MoeMode,
        x: u64,
        experts: &NvFp4Experts,
        routing: &MoeRouting,
        scratch: &MoeScratch,
        m: usize,
        topk: usize,
        stage: u8,
        delta_gu: u64,
        h_out: u64,
    ) -> Result<(), CudaError> {
        let (hd, it) = (experts.hidden as usize, experts.inter as usize);
        let max_active = (m * topk).min(experts.n_experts as usize) as u32;
        let w13 = Arg::W([
            experts.w13_packed,
            experts.w13_scale,
            experts.w13_scale2,
            experts.w13_input_scale,
        ]);
        let w2 = Arg::W([
            experts.w2_packed,
            experts.w2_scale,
            experts.w2_scale2,
            experts.w2_input_scale,
        ]);
        let route = [
            Arg::P(routing.expert_start),
            Arg::P(routing.pair_list),
            Arg::P(routing.active),
            Arg::P(routing.n_active),
        ];
        match mode {
            MoeMode::W4A16 => {
                ensure(hd.is_multiple_of(64) && it == 512 && hd <= 3072, || {
                    format!("w4a16 kernels need I 512 and H % 64 == 0 (<= 3072), got H {hd} I {it}")
                })?;
                if stage == 1 {
                    return self.launch(
                        self.w13_w4a16,
                        (cdiv(it, 32), max_active, 1),
                        256,
                        (8 * hd * 2) as u32,
                        stream,
                        [
                            Arg::P(x),
                            Arg::I(topk as i32),
                            route[0],
                            route[1],
                            route[2],
                            route[3],
                            w13,
                            Arg::P(scratch.h),
                            Arg::I(hd as i32),
                            Arg::I(it as i32),
                            Arg::P(delta_gu),
                        ],
                    );
                }
                self.launch(
                    self.w2_w4a16,
                    (cdiv(hd, 64), max_active, 1),
                    256,
                    (8 * it * 2) as u32,
                    stream,
                    [
                        Arg::P(scratch.h),
                        route[0],
                        route[1],
                        route[2],
                        route[3],
                        w2,
                        Arg::P(scratch.y),
                        Arg::I(hd as i32),
                        Arg::I(it as i32),
                    ],
                )
            }
            MoeMode::W4A4 => {
                ensure(hd == 2048 && it == 512, || {
                    format!("w4a4 kernels are built for H 2048 / I 512, got {hd} / {it}")
                })?;
                if stage == 1 {
                    let (kernel, input) = if m >= 512 && experts.w13_shared_input_scale {
                        // One quantized copy per token; the W2 output is dead until stage 2.
                        self.launch(
                            self.pack_w13_tokens,
                            (m as u32, 1, 1),
                            128,
                            0,
                            stream,
                            [
                                Arg::P(x),
                                Arg::P(experts.w13_input_scale),
                                Arg::P(scratch.y),
                            ],
                        )?;
                        (self.w13_prepacked_tokens, scratch.y)
                    } else if m >= 512 {
                        // The W2 output is dead until stage 2 on this stream.
                        self.launch(
                            self.pack_w13,
                            ((m * topk) as u32, 1, 1),
                            128,
                            0,
                            stream,
                            [
                                Arg::P(x),
                                Arg::I(topk as i32),
                                Arg::P(routing.topk_ids),
                                Arg::P(experts.w13_input_scale),
                                Arg::P(scratch.y),
                            ],
                        )?;
                        (self.w13_prepacked, scratch.y)
                    } else if m <= 8 {
                        (self.w13_stream, x)
                    } else {
                        (self.w13_w4a4, x)
                    };
                    return self.launch(
                        kernel,
                        (cdiv(it, 32), max_active, 1),
                        128,
                        0,
                        stream,
                        [
                            Arg::P(input),
                            Arg::I(topk as i32),
                            route[0],
                            route[1],
                            route[2],
                            route[3],
                            w13,
                            Arg::P(experts.w2_input_scale),
                            Arg::P(scratch.h),
                            Arg::I(hd as i32),
                            Arg::I(it as i32),
                            Arg::P(delta_gu),
                            Arg::P(h_out),
                        ],
                    );
                }
                self.launch(
                    if m <= 8 { self.w2_stream } else { self.w2_w4a4 },
                    (cdiv(hd, 64), max_active, 1),
                    128,
                    0,
                    stream,
                    [
                        Arg::P(scratch.h),
                        route[0],
                        route[1],
                        route[2],
                        route[3],
                        w2,
                        Arg::P(scratch.y),
                        Arg::I(hd as i32),
                        Arg::I(it as i32),
                    ],
                )
            }
        }
    }

    /// Shared expert: `sh_y [M, H] = down(silu(gate(x)) * up(x))`, `sh_gate [M]` logit (BF16 or
    /// rowwise-FP8 weights). M <= 8 runs the row-independent fused gate/up kernel; larger M
    /// (prefill) runs gate / up on tensor cores into `scratch.h` (needs `M * topk >= 2 M`).
    pub fn shared_expert(
        &self,
        stream: &CudaStream,
        x: u64,
        sh: &SharedExpert,
        scratch: &MoeScratch,
        m: usize,
    ) -> Result<(), CudaError> {
        self.shared_expert_with(stream, Fp8GemmMode::Exact, x, sh, scratch, m, 0, &|_, _| Ok(()))
    }

    /// [`Self::shared_expert`] with LoRA pre-activation deltas: for `M <= 8`, `delta_gu`
    /// (`[M, 2 I]` BF16, gate | up; 0 = none) is added to the gate / up projections inside
    /// the fused kernel before `silu(gate) * up`; for prefill, `gu_hook(gate, up)` runs on the
    /// `[M, I]` BF16 gate / up projections before the silu-mul.
    /// Decode may pass a null gate_logit when scratch.sh_gate is already populated.
    /// `mode` applies to the prefill (`M > 8`) gate / up / down projections only.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_expert_with(
        &self,
        stream: &CudaStream,
        mode: Fp8GemmMode,
        x: u64,
        sh: &SharedExpert,
        scratch: &MoeScratch,
        m: usize,
        delta_gu: u64,
        gu_hook: &dyn Fn(u64, u64) -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        let it = sh.inter as usize;
        let down = Dense {
            w: sh.down,
            scale: sh.down_scale,
        };
        if m > 8 {
            let (g, u) = (scratch.h, scratch.h + (m * it * 2) as u64);
            self.dense_linear_grouped_mode(
                stream,
                mode,
                x,
                HIDDEN,
                m,
                HIDDEN,
                &[
                    (
                        Dense {
                            w: sh.gate,
                            scale: sh.gate_scale,
                        },
                        g,
                        it,
                        it,
                    ),
                    (
                        Dense {
                            w: sh.up,
                            scale: sh.up_scale,
                        },
                        u,
                        it,
                        it,
                    ),
                ],
                false,
            )?;
            self.dense_gemv(
                stream,
                x,
                HIDDEN,
                Dense::bf16(sh.gate_logit),
                scratch.sh_gate,
                1,
                m,
                1,
                HIDDEN,
                false,
            )?;
            gu_hook(g, u)?;
            let n = m * it;
            self.launch(
                self.silu_mul,
                (cdiv(n, 256).min(4096), 1, 1),
                256,
                0,
                stream,
                [Arg::P(g), Arg::P(u), Arg::P(scratch.sh_h), Arg::L(n as i64)],
            )?;
            return self.dense_linear_mode(
                stream,
                mode,
                scratch.sh_h,
                it,
                down,
                scratch.sh_y,
                HIDDEN,
                m,
                HIDDEN,
                it,
                false,
            );
        }
        // A null gate_logit means the caller already computed and adapted sh_gate.
        let grid = (
            (it / 8 + usize::from(sh.gate_logit != 0)) as u32,
            cdiv(m, 8),
            1,
        );
        if sh.gate_scale != 0 {
            ensure(sh.up_scale != 0, || {
                String::from("shared expert gate / up must share a format")
            })?;
            self.launch(
                self.shared_gate_up_fp8,
                grid,
                256,
                0,
                stream,
                [
                    Arg::P(x),
                    Arg::P(sh.gate),
                    Arg::P(sh.gate_scale),
                    Arg::P(sh.up),
                    Arg::P(sh.up_scale),
                    Arg::P(sh.gate_logit),
                    Arg::P(scratch.sh_h),
                    Arg::P(scratch.sh_gate),
                    Arg::I(m as i32),
                    Arg::I(HIDDEN as i32),
                    Arg::I(it as i32),
                    Arg::P(delta_gu),
                ],
            )?;
        } else {
            self.launch(
                self.shared_gate_up,
                grid,
                256,
                0,
                stream,
                [
                    Arg::P(x),
                    Arg::P(sh.gate),
                    Arg::P(sh.up),
                    Arg::P(sh.gate_logit),
                    Arg::P(scratch.sh_h),
                    Arg::P(scratch.sh_gate),
                    Arg::I(m as i32),
                    Arg::I(HIDDEN as i32),
                    Arg::I(it as i32),
                    Arg::P(delta_gu),
                ],
            )?;
        }
        self.dense_linear_grouped(
            stream,
            scratch.sh_h,
            it,
            m,
            it,
            &[(down, scratch.sh_y, HIDDEN, HIDDEN)],
            false,
        )
    }

    /// HF-order combine: experts summed in ascending id, shared expert added last.
    /// `shared = false` skips the shared term.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(
        &self,
        stream: &CudaStream,
        routing: &MoeRouting,
        scratch: &MoeScratch,
        shared: bool,
        out: u64,
        m: usize,
        topk: usize,
    ) -> Result<(), CudaError> {
        self.launch(
            self.moe_combine,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(scratch.y),
                Arg::P(routing.topk_ids),
                Arg::P(routing.topk_w),
                Arg::P(if shared { scratch.sh_y } else { 0 }),
                Arg::P(scratch.sh_gate),
                Arg::P(out),
                Arg::I(m as i32),
                Arg::I(topk as i32),
                Arg::I(HIDDEN as i32),
            ],
        )
    }

    /// Full MoE block: router, align, routed experts, shared expert, combine.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_forward(
        &self,
        stream: &CudaStream,
        mode: MoeMode,
        x: u64,
        router_w: u64,
        experts: &NvFp4Experts,
        shared: &SharedExpert,
        routing: &MoeRouting,
        scratch: &MoeScratch,
        out: u64,
        m: usize,
        topk: usize,
    ) -> Result<(), CudaError> {
        let e = experts.n_experts as usize;
        self.moe_router(stream, x, router_w, m, e, topk, routing, 0)?;
        self.moe_align(stream, routing, m, topk, e)?;
        self.moe_experts(stream, mode, x, experts, routing, scratch, m, topk)?;
        self.shared_expert(stream, x, shared, scratch, m)?;
        self.moe_combine(stream, routing, scratch, true, out, m, topk)
    }

    // ------------------------------------------------------------------ dense / engine glue

    /// Row-independent skinny linear `y [M, N] = x [M, K] W^T` (BF16 or rowwise FP8, any M
    /// in passes of 8). `out_f32` writes the BF16-rounded value as f32.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_gemv(
        &self,
        stream: &CudaStream,
        x: u64,
        ldx: usize,
        w: Dense,
        y: u64,
        ldy: usize,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> Result<(), CudaError> {
        let align = if w.scale != 0 { 16 } else { 8 };
        ensure(k.is_multiple_of(align) && ldx.is_multiple_of(8), || {
            format!("dense gemv K {k} / ldx {ldx}")
        })?;
        self.launch(
            self.dense_gemv,
            (cdiv(n, 8), cdiv(m, 8), 1),
            256,
            0,
            stream,
            [
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::P(w.w),
                Arg::P(w.scale),
                Arg::P(y),
                Arg::L(ldy as i64),
                Arg::I(m as i32),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(out_f32 as i32),
            ],
        )
    }

    /// Tensor-core prefill linear (BF16 MMA, FP8 weights widened exactly), any M.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_gemm_mma(
        &self,
        stream: &CudaStream,
        x: u64,
        ldx: usize,
        w: Dense,
        y: u64,
        ldy: usize,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(32) && ldx.is_multiple_of(8), || {
            format!("dense mma K {k} / ldx {ldx}")
        })?;
        self.launch(
            self.dense_mma,
            (cdiv(n, 128), cdiv(m, 64), 1),
            256,
            0,
            stream,
            [
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::P(w.w),
                Arg::P(w.scale),
                Arg::P(y),
                Arg::L(ldy as i64),
                Arg::I(m as i32),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(out_f32 as i32),
            ],
        )
    }

    /// Up to four independent (weights, destination, row stride, columns) projections.
    /// Each CTA belongs to one slice, including partial final tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_linear_grouped(
        &self,
        stream: &CudaStream,
        x: u64,
        ldx: usize,
        m: usize,
        k: usize,
        projections: &[(Dense, u64, usize, usize)],
        out_f32: bool,
    ) -> Result<(), CudaError> {
        ensure(
            (1..=4).contains(&projections.len()) && ldx >= k && k > 0,
            || String::from("invalid grouped dense geometry"),
        )?;
        let mma = m > 8 && k.is_multiple_of(32) && ldx.is_multiple_of(8);
        let (func, cols, rows, threads) = if mma {
            (self.qwen4_dense_gemm_mma_grouped, 128, 64, 256)
        } else {
            (self.qwen4_dense_gemv_grouped, 16, 8, 128)
        };
        let (mut group, end) = dense_group(projections, cols)?;
        self.launch(
            func,
            (end, cdiv(m, rows), 1),
            threads,
            0,
            stream,
            [
                Arg::Group(group.as_mut_ptr().cast()),
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::I(m as i32),
                Arg::I(k as i32),
                Arg::I(out_f32 as i32),
            ],
        )
    }

    /// Dense linear: the row-independent GEMV for M <= 8 (decode / verify) and tensor cores
    /// for larger M (prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn dense_linear(
        &self,
        stream: &CudaStream,
        x: u64,
        ldx: usize,
        w: Dense,
        y: u64,
        ldy: usize,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> Result<(), CudaError> {
        if m <= 8 || !k.is_multiple_of(32) {
            self.dense_gemv(stream, x, ldx, w, y, ldy, m, n, k, out_f32)
        } else {
            self.dense_gemm_mma(stream, x, ldx, w, y, ldy, m, n, k, out_f32)
        }
    }

    /// Quantizes `x [m, k]` into the W8A8 scratch of `mode` when that mode applies to every
    /// weight of the launch. Returns the device `(codes, row scales)`, or `None` for EXACT.
    #[allow(clippy::too_many_arguments)]
    fn quantize_for_w8a8(
        &self,
        stream: &CudaStream,
        mode: Fp8GemmMode,
        x: u64,
        ldx: usize,
        m: usize,
        k: usize,
        mut weights: impl Iterator<Item = Dense>,
    ) -> Result<Option<(u64, u64)>, CudaError> {
        let Fp8GemmMode::FastW8A8 { scratch, scratch_bytes } = mode else {
            return Ok(None);
        };
        if !weights.all(|w| w8a8_eligible(m, k, x, ldx, w.w, w.scale)) {
            return Ok(None);
        }
        ensure(
            ldx >= k && scratch.is_multiple_of(16) && scratch_bytes >= w8a8_scratch_bytes(m, k),
            || format!("W8A8 scratch of {scratch_bytes} bytes for M {m} K {k} ldx {ldx}"),
        )?;
        let (scales, codes) = (scratch, scratch + w8a8_scale_bytes(m) as u64);
        self.launch(
            self.quantize_activations,
            (m as u32, 1, 1),
            128,
            0,
            stream,
            [
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::I(k as i32),
                Arg::P(codes),
                Arg::P(scales),
            ],
        )?;
        Ok(Some((codes, scales)))
    }

    /// [`Self::dense_linear_grouped`] in the given mode. FAST W8A8 needs `M > 8`, `K % 64 == 0`
    /// and rowwise FP8 weights in every projection; anything else runs the EXACT launch.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_linear_grouped_mode(
        &self,
        stream: &CudaStream,
        mode: Fp8GemmMode,
        x: u64,
        ldx: usize,
        m: usize,
        k: usize,
        projections: &[(Dense, u64, usize, usize)],
        out_f32: bool,
    ) -> Result<(), CudaError> {
        ensure((1..=4).contains(&projections.len()), || {
            String::from("invalid grouped dense geometry")
        })?;
        let weights = projections.iter().map(|p| p.0);
        let Some((codes, scales)) = self.quantize_for_w8a8(stream, mode, x, ldx, m, k, weights)?
        else {
            return self.dense_linear_grouped(stream, x, ldx, m, k, projections, out_f32);
        };
        let (mut group, end) = dense_group(projections, W8A8_TILE as usize)?;
        self.launch(
            self.dense_w8a8_grouped,
            (end, cdiv(m, W8A8_TILE as usize), 1),
            256,
            W8A8_SMEM,
            stream,
            [
                Arg::Group(group.as_mut_ptr().cast()),
                Arg::P(codes),
                Arg::P(scales),
                Arg::I(m as i32),
                Arg::I(k as i32),
                Arg::I(out_f32 as i32),
            ],
        )
    }

    /// [`Self::dense_linear`] in the given mode, with the FAST conditions of
    /// [`Self::dense_linear_grouped_mode`].
    #[allow(clippy::too_many_arguments)]
    pub fn dense_linear_mode(
        &self,
        stream: &CudaStream,
        mode: Fp8GemmMode,
        x: u64,
        ldx: usize,
        w: Dense,
        y: u64,
        ldy: usize,
        m: usize,
        n: usize,
        k: usize,
        out_f32: bool,
    ) -> Result<(), CudaError> {
        let Some((codes, scales)) =
            self.quantize_for_w8a8(stream, mode, x, ldx, m, k, std::iter::once(w))?
        else {
            return self.dense_linear(stream, x, ldx, w, y, ldy, m, n, k, out_f32);
        };
        self.launch(
            self.dense_w8a8,
            (cdiv(n, W8A8_TILE as usize), cdiv(m, W8A8_TILE as usize), 1),
            256,
            W8A8_SMEM,
            stream,
            [
                Arg::P(codes),
                Arg::P(scales),
                Arg::P(w.w),
                Arg::P(w.scale),
                Arg::P(y),
                Arg::L(ldy as i64),
                Arg::I(m as i32),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(out_f32 as i32),
            ],
        )
    }

    /// Sparse view of `m <= 8` sampled verify rows: every finite logit that passes `cut`, into
    /// `out` ([`verify_survivor_bytes`]). A count above [`VERIFY_SURVIVOR_CAP`] means the row
    /// overflowed (`u32::MAX`: it holds NaN or +Inf) and needs its full logits.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_survivors(
        &self,
        stream: &CudaStream,
        logits: u64,
        ld: usize,
        v: usize,
        m: usize,
        cut: SurvivorCut,
        out: u64,
    ) -> Result<(), CudaError> {
        ensure((1..=VERIFY_SURVIVOR_ROWS).contains(&m), || format!("survivor rows {m}"))?;
        let (top_k, inv_t, log_cut) = match cut {
            SurvivorCut::TopK(k) => {
                ensure((1..=VERIFY_SURVIVOR_MAX_TOP_K).contains(&(k as usize)), || {
                    format!("survivor top_k {k}")
                })?;
                (k as i32, 0.0, 0.0)
            }
            SurvivorCut::MinP { inv_t, log_cut } => (0, inv_t, log_cut),
        };
        self.launch(
            self.verify_survivors,
            (m as u32, 1, 1),
            1024,
            0,
            stream,
            [
                Arg::P(logits),
                Arg::L(ld as i64),
                Arg::I(v as i32),
                Arg::I(top_k),
                Arg::F(inv_t),
                Arg::F(log_cut),
                Arg::P(out),
                Arg::P(out + (VERIFY_SURVIVOR_ROWS * 4) as u64),
            ],
        )
    }

    /// Copy `M` rows of `H` BF16 (`mean4`: the mean of 4 residual streams) into a strided
    /// destination (drafter taps).
    #[allow(clippy::too_many_arguments)]
    pub fn tap_rows(
        &self,
        stream: &CudaStream,
        src: u64,
        lds: usize,
        dst: u64,
        ldd: usize,
        m: usize,
        h: usize,
        mean4: bool,
    ) -> Result<(), CudaError> {
        self.launch(
            self.tap_rows,
            (cdiv(h, 256), m as u32, 1),
            256,
            0,
            stream,
            [
                Arg::P(src),
                Arg::L(lds as i64),
                Arg::P(dst),
                Arg::L(ldd as i64),
                Arg::I(m as i32),
                Arg::I(h as i32),
                Arg::I(mean4 as i32),
            ],
        )
    }

    /// `out [M]` i32 = first index of the maximum of each f32 logits row.
    pub fn argmax_rows(
        &self,
        stream: &CudaStream,
        logits: u64,
        ld: usize,
        v: usize,
        m: usize,
        out: u64,
    ) -> Result<(), CudaError> {
        self.launch(
            self.argmax,
            (m as u32, 1, 1),
            1024,
            0,
            stream,
            [
                Arg::P(logits),
                Arg::L(ld as i64),
                Arg::I(v as i32),
                Arg::P(out),
            ],
        )
    }

    /// Greedy acceptance of a verified block (device-side): `acc = ` emitted rows.
    #[allow(clippy::too_many_arguments)]
    pub fn accept_greedy(
        &self,
        stream: &CudaStream,
        argmax: u64,
        tokens: u64,
        m: usize,
        eos: u64,
        n_eos: usize,
        budget: u64,
        acc: u64,
    ) -> Result<(), CudaError> {
        self.launch(
            self.accept,
            (1, 1, 1),
            32,
            0,
            stream,
            [
                Arg::P(argmax),
                Arg::P(tokens),
                Arg::I(m as i32),
                Arg::P(eos),
                Arg::I(n_eos as i32),
                Arg::P(budget),
                Arg::P(acc),
            ],
        )
    }

    /// Commit epilogue: logits row `n - 1` of `src` (0 = skip) to `dst [V]`, `*d_pos += n`
    /// (`d_pos` 0 = skip).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_finalize(
        &self,
        stream: &CudaStream,
        src: u64,
        ld: usize,
        dst: u64,
        v: usize,
        n: Rows,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let (n_host, d_n) = n.split();
        self.launch(
            self.commit_finalize,
            (cdiv(v.max(1), 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(src),
                Arg::L(ld as i64),
                Arg::P(dst),
                Arg::I(v as i32),
                Arg::I(n_host),
                Arg::P(d_n),
                Arg::P(d_pos),
            ],
        )
    }

    // --------------------------------------------------------- single-pass tree verify / commit

    #[allow(clippy::too_many_arguments)]
    pub fn ple_hash_gather_tree(
        &self,
        stream: &CudaStream,
        table: &PleTable,
        hist: u64,
        ids: u64,
        parents: u64,
        m: usize,
        emb: u64,
    ) -> Result<(), CudaError> {
        if m == 0 {
            return Ok(());
        }
        self.launch(
            self.ple_hash_tree,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(hist),
                Arg::P(ids),
                Arg::P(parents),
                Arg::I(m as i32),
                Arg::I(table.eos),
                Arg::P(table.multipliers),
                Arg::P(table.vocab_sizes),
                Arg::P(table.offsets),
                Arg::P(table.shard_ptrs),
                Arg::L(table.shard_rows),
                Arg::F(table.weight_scale.unwrap_or(1.0)),
                Arg::I(table.weight_scale.is_none() as i32),
                Arg::P(emb),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_conv_add_tree(
        &self,
        stream: &CudaStream,
        q_normed: u64,
        k_normed: u64,
        v: u64,
        norm_conv_w: u64,
        conv_w: u64,
        conv_state: u64,
        n_rows: u64,
        gate: u64,
        x: u64,
        parents: u64,
        m: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure((1..=DN_MAX_VERIFY_ROWS).contains(&m), || {
            format!("ple_gate_conv_add_tree M {m} not in 1..=8")
        })?;
        self.launch(
            self.ple_gate_norm,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(q_normed),
                Arg::P(k_normed),
                Arg::P(v),
                Arg::P(norm_conv_w),
                Arg::P(gate),
                Arg::P(n_rows),
                Arg::I(m as i32),
                Arg::F(eps),
            ],
        )?;
        self.launch(
            self.ple_conv_add_tree,
            (cdiv(RESID, 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(x),
                Arg::P(v),
                Arg::P(gate),
                Arg::P(n_rows),
                Arg::P(conv_state),
                Arg::P(conv_w),
                Arg::P(parents),
                Arg::I(m as i32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_commit_tree_state(
        &self,
        stream: &CudaStream,
        hist: u64,
        conv_state: u64,
        ids: u64,
        n_rows: u64,
        d_path: u64,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.ple_commit_tree,
            (cdiv(RESID, 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(hist),
                Arg::P(conv_state),
                Arg::P(ids),
                Arg::P(n_rows),
                Arg::P(d_path),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_conv_silu_tree(
        &self,
        stream: &CudaStream,
        input: u64,
        out: u64,
        state: u64,
        w: u64,
        parents: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        ensure((1..=DN_MAX_VERIFY_ROWS).contains(&m), || {
            format!("deltanet_conv_silu_tree M {m} not in 1..=8")
        })?;
        self.launch(
            self.dn_conv_tree,
            (cdiv(DN_CONV_DIM, 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(input),
                Arg::P(out),
                Arg::P(state),
                Arg::P(w),
                Arg::P(parents),
                Arg::I(m as i32),
                Arg::I(DN_CONV_DIM as i32),
            ],
        )
    }

    pub fn deltanet_conv_commit_tree(
        &self,
        stream: &CudaStream,
        state: u64,
        input: u64,
        d_path: u64,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.dn_conv_commit_tree,
            (cdiv(DN_CONV_DIM, 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(state),
                Arg::P(input),
                Arg::I(DN_CONV_DIM as i32),
                Arg::P(d_path),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_verify_tree_m8(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        fork_lo: u64,
        fork_hi: u64,
        o: u64,
        parents: u64,
        m: usize,
    ) -> Result<(), CudaError> {
        ensure((1..=DN_MAX_VERIFY_ROWS).contains(&m), || {
            format!("deltanet_verify_tree_m8 M {m} not in 1..=8")
        })?;
        self.launch(
            self.dn_recurrent_tree,
            (DN_V_HEADS as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(inp.qkv),
                Arg::I(inp.ld_qkv),
                Arg::P(inp.a),
                Arg::P(inp.b),
                Arg::I(inp.ld_ab),
                Arg::P(inp.a_log),
                Arg::P(inp.dt_bias),
                Arg::P(state),
                Arg::P(fork_lo),
                Arg::P(fork_hi),
                Arg::P(o),
                Arg::P(parents),
                Arg::P(0),
                Arg::I(m as i32),
                Arg::I(0),
                Arg::I(m as i32),
                Arg::P(0),
            ],
        )
    }

    pub fn deltanet_commit_tree_m8(
        &self,
        stream: &CudaStream,
        inp: &DeltaNetIn,
        state: u64,
        d_path: u64,
        m: usize,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        ensure((1..=DN_MAX_VERIFY_ROWS).contains(&m), || {
            format!("deltanet_commit_tree_m8 M {m} not in 1..=8")
        })?;
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.dn_recurrent_tree,
            (DN_V_HEADS as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(inp.qkv),
                Arg::I(inp.ld_qkv),
                Arg::P(inp.a),
                Arg::P(inp.b),
                Arg::I(inp.ld_ab),
                Arg::P(inp.a_log),
                Arg::P(inp.dt_bias),
                Arg::P(state),
                Arg::P(0),
                Arg::P(0),
                Arg::P(0),
                Arg::P(0),
                Arg::P(d_path),
                Arg::I(m as i32),
                Arg::I(1),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_qkv_prep_tree(
        &self,
        stream: &CudaStream,
        qg: u64,
        kp: u64,
        vp: u64,
        q_norm: u64,
        k_norm: u64,
        q_out: u64,
        cache: &QsaCache,
        parents: u64,
        m: usize,
        pos: Pos,
        theta: f32,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure((1..=DN_MAX_VERIFY_ROWS).contains(&m), || {
            format!("qsa_qkv_prep_tree M {m} not in 1..=8")
        })?;
        let (base, d_pos) = pos.split();
        self.launch(
            self.qsa_prep_tree,
            ((QSA_HEADS + QSA_KV_HEADS) as u32, m as u32, 1),
            QSA_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(qg),
                Arg::P(kp),
                Arg::P(vp),
                Arg::P(q_norm),
                Arg::P(k_norm),
                Arg::P(q_out),
                Arg::P(cache.k),
                Arg::P(cache.v),
                Arg::P(cache.block_table),
                Arg::I(cache.page_size),
                Arg::P(parents),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_and_select_tree(
        &self,
        stream: &CudaStream,
        iqk: u64,
        iq_out: u64,
        idx: &QsaIndexer,
        sel: &QsaSelection,
        parents: u64,
        m: usize,
        pos: Pos,
        theta: f32,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure((1..=DN_MAX_VERIFY_ROWS).contains(&m), || {
            format!("qsa_indexer_and_select_tree M {m} not in 1..=8")
        })?;
        ensure(sel.max_sel >= 4 * idx.budget_blocks + 3, || {
            format!("max_sel {} < 4 * budget + 3", sel.max_sel)
        })?;
        let (base, d_pos) = pos.split();
        self.launch(
            self.idx_prep_tree,
            ((IDX_HEADS + 1) as u32, m as u32, 1),
            IDX_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(iqk),
                Arg::P(idx.q_ln),
                Arg::P(iq_out),
                Arg::P(idx.raw_tail),
                Arg::P(parents),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        let (run_scores, max_c_bound) = match pos {
            Pos::Host(b) if b >= 0 => {
                let max_c = ((b as usize) + m) / IDX_RATIO;
                let capped = max_c.min(idx.max_blocks as usize);
                (max_c > (idx.budget_blocks as usize), capped)
            }
            _ => (true, idx.max_blocks as usize),
        };
        if run_scores && max_c_bound > 0 {
            self.launch(
                self.idx_scores_committed_r8,
                (cdiv(max_c_bound, 32), cdiv(m, 8), 1),
                128,
                0,
                stream,
                [
                    Arg::P(iq_out),
                    Arg::P(idx.block_keys),
                    Arg::I(m as i32),
                    Arg::I(base),
                    Arg::P(d_pos),
                    Arg::P(idx.scores),
                    Arg::I(idx.max_blocks),
                ],
            )?;
            self.launch(
                self.idx_tree_local_scores,
                (m as u32, 1, 1),
                IDX_HEAD_DIM as u32,
                0,
                stream,
                [
                    Arg::P(iq_out),
                    Arg::P(idx.raw_tail),
                    Arg::P(idx.k_ln),
                    Arg::P(parents),
                    Arg::I(m as i32),
                    Arg::I(base),
                    Arg::P(d_pos),
                    Arg::F(theta),
                    Arg::F(eps),
                    Arg::P(idx.scores),
                    Arg::I(idx.max_blocks),
                ],
            )?;
        }
        self.launch(
            self.idx_select_tree,
            (m as u32, 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(parents),
                Arg::I(m as i32),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::I(idx.budget_blocks),
                Arg::P(idx.scores),
                Arg::I(idx.max_blocks),
                Arg::P(sel.idx),
                Arg::P(sel.count),
                Arg::I(sel.max_sel),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_commit_tree(
        &self,
        stream: &CudaStream,
        cache: &QsaCache,
        raw_tail: u64,
        k_ln: u64,
        block_keys: u64,
        d_path: u64,
        pos: Pos,
        accepted: Rows,
        theta: f32,
        eps: f32,
    ) -> Result<(), CudaError> {
        let (base, d_pos) = pos.split();
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.qsa_commit_tree,
            (1, 1, 1),
            IDX_HEAD_DIM as u32,
            0,
            stream,
            [
                Arg::P(cache.k),
                Arg::P(cache.v),
                Arg::P(cache.block_table),
                Arg::I(cache.page_size),
                Arg::P(raw_tail),
                Arg::P(k_ln),
                Arg::P(block_keys),
                Arg::P(d_path),
                Arg::I(base),
                Arg::P(d_pos),
                Arg::I(n_host),
                Arg::P(d_n),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn accept_tree_greedy(
        &self,
        stream: &CudaStream,
        argmax: u64,
        tokens: u64,
        parents: u64,
        m: usize,
        eos: u64,
        n_eos: usize,
        budget: u64,
        emitted: u64,
        d_path: u64,
        acc: u64,
    ) -> Result<(), CudaError> {
        self.launch(
            self.accept_tree,
            (1, 1, 1),
            32,
            0,
            stream,
            [
                Arg::P(argmax),
                Arg::P(tokens),
                Arg::P(parents),
                Arg::I(m as i32),
                Arg::P(eos),
                Arg::I(n_eos as i32),
                Arg::P(budget),
                Arg::P(emitted),
                Arg::P(d_path),
                Arg::P(acc),
            ],
        )
    }

    pub fn compact_tree_taps(
        &self,
        stream: &CudaStream,
        taps: u64,
        row_elems: usize,
        d_path: u64,
        accepted: Rows,
    ) -> Result<(), CudaError> {
        if taps == 0 || row_elems == 0 {
            return Ok(());
        }
        let (n_host, d_n) = accepted.split();
        self.launch(
            self.compact_tree_taps,
            (cdiv(row_elems, 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(taps),
                Arg::L(row_elems as i64),
                Arg::P(d_path),
                Arg::I(n_host),
                Arg::P(d_n),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_tree_finalize(
        &self,
        stream: &CudaStream,
        src: u64,
        ld: usize,
        dst: u64,
        v: usize,
        d_path: u64,
        n: Rows,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let (n_host, d_n) = n.split();
        self.launch(
            self.commit_tree_finalize,
            (cdiv(v.max(1), 256), 1, 1),
            256,
            0,
            stream,
            [
                Arg::P(src),
                Arg::L(ld as i64),
                Arg::P(dst),
                Arg::I(v as i32),
                Arg::P(d_path),
                Arg::I(n_host),
                Arg::P(d_n),
                Arg::P(d_pos),
            ],
        )
    }
}

#[cfg(test)]
mod fast_tests {
    use super::*;
    use crate::{CudaContext, CudaEvent, DeviceBuffer};

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut st = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
        }
    }

    fn managed<T: Copy + 'static>(values: &[T]) -> DeviceBuffer {
        let mut b = DeviceBuffer::alloc_managed(std::mem::size_of_val(values)).unwrap();
        // SAFETY: fresh managed buffer of exactly this size, not yet visible to the GPU.
        unsafe { b.as_host_slice_mut::<T>()[..values.len()].copy_from_slice(values) };
        b
    }

    /// Heavy-tailed BF16 activations `[m, k]` and random finite E4M3 weights with row scales.
    fn inputs(m: usize, n: usize, k: usize) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer) {
        let mut r = rng((m * 31 + n * 7 + k) as u64);
        let x: Vec<u16> = (0..m * k).map(|_| ((r().powi(3) * 4.0).to_bits() >> 16) as u16).collect();
        // Clearing mantissa bit 3 (0xf7) excludes the NaN codes 0x7f / 0xff.
        let w: Vec<u8> = (0..n * k).map(|_| ((r() + 1.0) * 127.5) as u8 & 0xf7).collect();
        let s: Vec<f32> = (0..n).map(|i| 1e-4 * (1 + i % 7) as f32).collect();
        (managed(&x), managed(&w), managed(&s))
    }

    /// FAST W8A8 grouped and single launches against EXACT.
    #[test]
    #[ignore = "GB10: run with --ignored under the GPU lock"]
    fn gb10_qwen4_dense_w8a8_parity() {
        let dev = crate::test_device().expect("needs a GPU");
        let _ctx = CudaContext::primary(&dev).unwrap();
        let (kn, stream) = (Qwen4Kernels::load().unwrap(), CudaStream::new().unwrap());
        let widen = |u: u16| f32::from_bits((u as u32) << 16) as f64;
        for &(m, k) in &[(9usize, 64usize), (65, 2048), (129, 4096), (512, 2048), (2049, 2048)] {
            // Partial, odd and multi-tile slices, like DeltaNet's qkv | z | a | b group.
            let ns = [300usize, 128, 32, 1];
            let total: usize = ns.iter().sum();
            let (x, w, s) = inputs(m, total, k);
            let (xp, wp, sp) = (x.as_device_ptr(), w.as_device_ptr(), s.as_device_ptr());
            let scratch = DeviceBuffer::alloc_managed(w8a8_scratch_bytes(m, k)).unwrap();
            let fast = Fp8GemmMode::FastW8A8 {
                scratch: scratch.as_device_ptr(),
                scratch_bytes: scratch.len_bytes(),
            };
            let guard = vec![0xabcdu16; m * total + 64];
            let run = |mode: Fp8GemmMode, grouped: bool| -> Vec<u16> {
                let y = managed(&guard);
                let (mut row, mut slices) = (0usize, Vec::new());
                for &n in &ns {
                    let d = Dense { w: wp + (row * k) as u64, scale: sp + (row * 4) as u64 };
                    slices.push((d, y.as_device_ptr() + (row * 2) as u64, total, n));
                    row += n;
                }
                if grouped {
                    kn.dense_linear_grouped_mode(&stream, mode, xp, k, m, k, &slices, false).unwrap();
                } else {
                    for &(d, out, ldy, n) in &slices {
                        kn.dense_linear_mode(&stream, mode, xp, k, d, out, ldy, m, n, k, false).unwrap();
                    }
                }
                stream.synchronize().unwrap();
                // SAFETY: managed, and the stream is idle.
                unsafe { y.as_host_slice::<u16>().to_vec() }
            };
            let (exact, fast_g, fast_s) =
                (run(Fp8GemmMode::Exact, true), run(fast, true), run(fast, false));
            assert_eq!(fast_g, fast_s, "grouped vs single m={m} k={k}");
            assert_eq!(&fast_g[m * total..], &guard[m * total..], "OOB store m={m} k={k}");
            let (mut dot, mut ne, mut nf, mut max_err) = (0f64, 0f64, 0f64, 0f64);
            for (&a, &b) in exact[..m * total].iter().zip(&fast_g) {
                let (a, b) = (widen(a), widen(b));
                dot += a * b;
                ne += a * a;
                nf += b * b;
                max_err = max_err.max((a - b).abs());
            }
            let cos = dot / (ne.sqrt() * nf.sqrt());
            let rel = max_err / (ne / (m * total) as f64).sqrt();
            println!("W8A8 qwen4 M={m} K={k}: cosine {cos:.7}, max |err| / rms {rel:.5}");
            assert!(cos >= 0.998, "cosine {cos} m={m} k={k}");
            assert_ne!(exact, fast_g, "FAST W8A8 was not launched m={m} k={k}");
        }
        // EXACT fallbacks: M <= 8, K % 64 != 0, and a BF16 slice in the group.
        for (m, k, bf16) in [(8usize, 2048usize, false), (33, 96, false), (33, 2048, true)] {
            let (x, w, s) = inputs(m, 64, k * 2);
            let scratch = DeviceBuffer::alloc_managed(w8a8_scratch_bytes(m, k)).unwrap();
            let fast = Fp8GemmMode::FastW8A8 {
                scratch: scratch.as_device_ptr(),
                scratch_bytes: scratch.len_bytes(),
            };
            let out = [Fp8GemmMode::Exact, fast].map(|mode| {
                let y = managed(&vec![0u16; m * 64]);
                let (wp, sp) = (w.as_device_ptr(), s.as_device_ptr());
                let second = if bf16 { Dense::bf16(x.as_device_ptr()) } else { Dense { w: wp, scale: sp } };
                let slices = [
                    (Dense { w: wp, scale: sp }, y.as_device_ptr(), 64, 32),
                    (second, y.as_device_ptr() + 64, 64, 32),
                ];
                kn.dense_linear_grouped_mode(&stream, mode, x.as_device_ptr(), k, m, k, &slices, false)
                    .unwrap();
                stream.synchronize().unwrap();
                // SAFETY: managed, and the stream is idle.
                unsafe { y.as_host_slice::<u16>().to_vec() }
            });
            assert_eq!(out[0], out[1], "fallback m={m} k={k} bf16={bf16}");
        }
    }

    /// Warmed A B B A timing of EXACT (A) and FAST W8A8 (B, quantizer included) on the
    /// DeltaNet input group and its output projection.
    #[test]
    #[ignore = "GB10: run with --ignored --nocapture under the GPU lock"]
    fn gb10_qwen4_dense_w8a8_abba_bench() {
        let dev = crate::test_device().expect("needs a GPU");
        let _ctx = CudaContext::primary(&dev).unwrap();
        let (kn, stream) = (Qwen4Kernels::load().unwrap(), CudaStream::new().unwrap());
        let (e0, e1) = (CudaEvent::new().unwrap(), CudaEvent::new().unwrap());
        for &(label, k, ns) in
            &[("dn_in", 2048usize, &[8192usize, 4096, 32, 32][..]), ("dn_out", 4096, &[2048][..])]
        {
            for m in [64usize, 512, 1024, 2048] {
                let total: usize = ns.iter().sum();
                let (x, w, s) = inputs(m, total, k);
                let y = DeviceBuffer::alloc(m * total * 2).unwrap();
                let scratch = DeviceBuffer::alloc(w8a8_scratch_bytes(m, k)).unwrap();
                let fast = Fp8GemmMode::FastW8A8 {
                    scratch: scratch.as_device_ptr(),
                    scratch_bytes: scratch.len_bytes(),
                };
                let (mut row, mut slices) = (0usize, Vec::new());
                for &n in ns {
                    let d = Dense {
                        w: w.as_device_ptr() + (row * k) as u64,
                        scale: s.as_device_ptr() + (row * 4) as u64,
                    };
                    slices.push((d, y.as_device_ptr() + (m * row * 2) as u64, n, n));
                    row += n;
                }
                let time = |mode: Fp8GemmMode| {
                    e0.record(&stream).unwrap();
                    for _ in 0..50 {
                        kn.dense_linear_grouped_mode(
                            &stream, mode, x.as_device_ptr(), k, m, k, &slices, false,
                        )
                        .unwrap();
                    }
                    e1.record(&stream).unwrap();
                    stream.synchronize().unwrap();
                    e1.elapsed_ms(&e0).unwrap() * 1e3 / 50.0
                };
                time(Fp8GemmMode::Exact);
                time(fast);
                let t = [Fp8GemmMode::Exact, fast, fast, Fp8GemmMode::Exact].map(time);
                let (a, b) = ((t[0] + t[3]) / 2.0, (t[1] + t[2]) / 2.0);
                println!(
                    "ABBA qwen4 {label} M={m}: {t:.1?} us, EXACT {a:.1} FAST {b:.1} speedup {:.3}x",
                    a / b
                );
            }
        }
    }

    /// The survivor kernel against a host reference: ties, signed zeros, overflow, NaN / Inf,
    /// and rows with fewer finite logits than `top_k`.
    #[test]
    #[ignore = "GB10: run with --ignored under the GPU lock"]
    fn gb10_qwen4_verify_survivors_match_host() {
        let dev = crate::test_device().expect("needs a GPU");
        let _ctx = CudaContext::primary(&dev).unwrap();
        let (kn, stream) = (Qwen4Kernels::load().unwrap(), CudaStream::new().unwrap());
        for v in [5usize, 1000, 248_320] {
            let m = 8usize;
            let mut r = rng(v as u64);
            let mut logits: Vec<f32> = (0..m * v).map(|_| r() * 12.0).collect();
            logits[v..2 * v].iter_mut().for_each(|x| *x = x.round()); // ties
            logits[2 * v..3 * v].fill(f32::NEG_INFINITY);
            logits[2 * v + 3] = -4.0;
            logits[3 * v + 1] = f32::NAN;
            logits[4 * v + 2] = f32::INFINITY;
            logits[5 * v..6 * v].iter_mut().enumerate().for_each(|(i, x)| *x = [0.0, -0.0][i % 2]);
            logits[6 * v..7 * v].iter_mut().for_each(|x| *x -= 100.0); // all negative
            logits[7 * v..].fill(f32::NEG_INFINITY);
            let dl = managed(&logits);
            let out = DeviceBuffer::alloc_managed(verify_survivor_bytes(m)).unwrap();
            let min_p = |t: f32, p: f32| SurvivorCut::MinP { inv_t: 1.0 / t, log_cut: p.ln() };
            for cut in [
                SurvivorCut::TopK(1), SurvivorCut::TopK(20), SurvivorCut::TopK(64),
                min_p(0.6, 0.05), min_p(1.0, 1.0), min_p(2.0, 0.5),
            ] {
                kn.verify_survivors(&stream, dl.as_device_ptr(), v, v, m, cut, out.as_device_ptr()).unwrap();
                stream.synchronize().unwrap();
                // SAFETY: managed, and the stream is idle.
                let words = unsafe { out.as_host_slice::<u32>() };
                for row in 0..m {
                    let l = &logits[row * v..(row + 1) * v];
                    let count = words[row];
                    if l.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
                        assert_eq!(count, u32::MAX, "v={v} row={row} {cut:?}");
                        continue;
                    }
                    let mut sorted = l.to_vec();
                    sorted.sort_by(|a, b| b.total_cmp(a));
                    let want: Vec<(u32, u32)> = l
                        .iter()
                        .enumerate()
                        .filter(|(_, &x)| {
                            x.is_finite() && match cut {
                                SurvivorCut::TopK(k) => x >= sorted[(k as usize).min(v) - 1],
                                SurvivorCut::MinP { inv_t, log_cut } => (x - sorted[0]) * inv_t >= log_cut,
                            }
                        })
                        .map(|(i, x)| (i as u32, x.to_bits()))
                        .collect();
                    assert_eq!(count as usize, want.len(), "v={v} row={row} {cut:?}");
                    if want.len() <= VERIFY_SURVIVOR_CAP {
                        let base = VERIFY_SURVIVOR_ROWS + row * VERIFY_SURVIVOR_CAP * 2;
                        let mut got: Vec<(u32, u32)> =
                            (0..want.len()).map(|i| (words[base + 2 * i], words[base + 2 * i + 1])).collect();
                        got.sort_unstable();
                        assert_eq!(got, want, "v={v} row={row} {cut:?}");
                    }
                }
            }
        }
    }
}
