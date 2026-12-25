use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{CudaError, CudaModule, CudaStream};

pub const INKLING2_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inkling2.cubin"));
/// Tensor-core batched-prefill kernels, a separate module so they cannot perturb the
/// compilation of the decode / verify kernels in `inkling2.cubin`.
pub const PREFILL_MMA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_mma.cubin"));

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnResSources {
    pub ptrs: [u64; 16],
}

/// RMSNorm epilogue of [`InklingKernels::attn_res_norm_batch`]: for query slot `q`,
/// `out[q]` (BF16 `[m_tokens, hidden]`) receives `rms_norm(attn_res_out[q]) * w[q]`
/// exactly as `rms_norm_f32_to_bf16` would. `out[q] == 0` skips the slot; `w[q] == 0`
/// means no gamma.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AttnResNormTargets {
    pub w: [u64; 3],
    pub out: [u64; 3],
}

/// Controller-norm operands of `attn_res_cmn_prefill_f32` (layout of prefill_mma.cu's
/// ArCmnArgs).
#[repr(C)]
#[derive(Clone, Copy)]
struct ArCmnArgs {
    dest_bf16: u64,
    dest_f32: u64,
    concat: u64,
    eps: f32,
}

pub const GEMM_MAX_SEGS: usize = 8;

/// Int32s in a token-tree metadata buffer (layout documented in inkling2.cu above
/// `sconv_tree_bf16`): depth [8], ancestor mask [8], short-conv taps [8][3], parent [8].
pub const TREE_META_INTS: usize = 48;

/// Device acceptance state written by `accept_greedy_*` (i32): n_commit, n_emit,
/// hit_stop, anchor, path [8], emitted [8].
pub const ACC_INTS: usize = 20;

/// `qk_l2_clip_lanes_bf16` descriptor: a clip and its lane's position.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ClipLaneDesc {
    pub c: ClipDesc,
    pub base_pos: u64,
}

/// `kv_cache_write_lanes_bf16` descriptor (`page_table == 0`: ring of `kv_cap` rows).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvWriteLaneDesc {
    pub k: u64,
    pub v: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub base_pos: u64,
    pub page_table: u64,
    pub kv_cap: i32,
    pub pad: i32,
}

/// `attention_splitk_lanes_f32` descriptor (`page_table == 0`: ring of `kv_cap` rows).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AttnLaneDesc {
    pub q: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub rel_bias: u64,
    pub base_pos: u64,
    pub page_table: u64,
    pub part_out: u64,
    pub part_m: u64,
    pub part_l: u64,
    pub kv_cap: i32,
    pub pad: i32,
}

/// Tokens per page of the paged global KV pool (`*_paged_*` kernels).
pub const KV_PAGE_TOKENS: usize = 64;
pub const ACC_N_COMMIT: usize = 0;
pub const ACC_N_EMIT: usize = 1;
pub const ACC_HIT_STOP: usize = 2;
pub const ACC_PATH: usize = 4;
pub const ACC_EMITTED: usize = 12;

/// One conv state for `conv_commit_dev`: save slot 0 at `saved` (slot s at
/// `saved + s * vecs * 16`), live state at `cache`, `vecs` 16-byte vectors.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ConvCommitEntry {
    pub saved: u64,
    pub cache: u64,
    pub vecs: i32,
    pub pad: i32,
}

/// Host-side token-tree metadata for `parents` (`parents[0] == -1`, `0 <= parents[j] < j`,
/// at most 8 nodes) in the TREE_META_INTS layout the tree-aware kernels read.
pub fn tree_meta(parents: &[i32]) -> Result<[i32; TREE_META_INTS], String> {
    let m = parents.len();
    if m == 0 || m > 8 || parents[0] != -1 {
        return Err(format!("invalid token tree parents {parents:?}"));
    }
    let mut depth = [0i32; 8];
    let mut anc = [0i32; 8];
    anc[0] = 1;
    for j in 1..m {
        let p = parents[j];
        if p < 0 || p as usize >= j {
            return Err(format!("invalid token tree parents {parents:?}"));
        }
        depth[j] = depth[p as usize] + 1;
        anc[j] = anc[p as usize] | (1 << j);
    }
    let mut meta = [0i32; TREE_META_INTS];
    for j in 0..m {
        meta[j] = depth[j];
        meta[8 + j] = anc[j];
        meta[40 + j] = parents[j];
        // Node at each depth of j's root path.
        let mut path = [0i32; 8];
        let mut n = j as i32;
        while n >= 0 {
            path[depth[n as usize] as usize] = n;
            n = parents[n as usize];
        }
        for k in 0..3 {
            let v = depth[j] - 3 + k as i32;
            meta[16 + j * 3 + k] = if v >= 0 { path[v as usize] } else { v };
        }
    }
    Ok(meta)
}

/// One short conv of [`InklingKernels::sconv_tree`] (layout of inkling2.cu's SconvDesc).
/// `dyn_w == 0` selects the static conv (`w` = [dim][4]); otherwise `w` is the dynamic
/// conv's static weight [4][dim] and `dyn_w` its per-row [m][heads][4] delta.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SconvDesc {
    pub x: u64,
    pub w: u64,
    pub dyn_w: u64,
    pub cache: u64,
    pub out: u64,
    pub saved: u64,
    pub scale: f32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SconvDescs {
    d: [SconvDesc; 2],
}

/// One in-place L2 clip of [`InklingKernels::qk_l2_clip_tree`] (layout of ClipDesc).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ClipDesc {
    pub x: u64,
    pub scale: u64,
    pub n_heads: i32,
    pub head_dim: i32,
    pub threshold: f32,
    pub is_global: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ClipDescs {
    d: [ClipDesc; 3],
}

/// Per-layer KV ring pointers for [`InklingKernels::tree_kv_compact`] (layout of KvPtrs).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvPtrs {
    pub k: [u64; 64],
    pub v: [u64; 64],
    pub cap: [i32; 64],
}

/// Up to [`GEMM_MAX_SEGS`] independent projections concatenated into a single
/// launch. All segments must share the same reduction length `k`; each one
/// picks its activation rows from one of three `x` buffers.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmSegsDesc {
    pub w: [u64; GEMM_MAX_SEGS],
    pub o: [u64; GEMM_MAX_SEGS],
    pub n: [i32; GEMM_MAX_SEGS],
    pub xsel: [i32; GEMM_MAX_SEGS],
    pub start: [i32; GEMM_MAX_SEGS],
    pub count: i32,
}

impl Default for GemmSegsDesc {
    fn default() -> Self {
        Self {
            w: [0; GEMM_MAX_SEGS],
            o: [0; GEMM_MAX_SEGS],
            n: [0; GEMM_MAX_SEGS],
            xsel: [0; GEMM_MAX_SEGS],
            start: [0; GEMM_MAX_SEGS],
            count: 0,
        }
    }
}

impl GemmSegsDesc {
    pub fn add(&mut self, w: u64, out: u64, n: i32, xsel: i32) -> &mut Self {
        let idx = self.count as usize;
        assert!(idx < GEMM_MAX_SEGS, "too many GEMM segments");
        let start = if idx == 0 { 0 } else { self.start[idx - 1] + self.n[idx - 1] };
        self.w[idx] = w;
        self.o[idx] = out;
        self.n[idx] = n;
        self.xsel[idx] = xsel;
        self.start[idx] = start;
        self.count += 1;
        self
    }

    pub fn total_rows(&self) -> i32 {
        if self.count == 0 {
            0
        } else {
            self.start[self.count as usize - 1] + self.n[self.count as usize - 1]
        }
    }
}

/// Rows per warp / k-unroll used by the multi-segment GEMM.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SegVariant {
    R2U2 = 0,
    R4U2 = 1,
    R1U4 = 2,
}

pub struct InklingKernels {
    _module: CudaModule,
    _prefill_module: CudaModule,
    copy_bf16_vec: *mut c_void,
    embed_lookup: *mut c_void,
    rms_norm_bf16: *mut c_void,
    rms_norm_f32_to_bf16: *mut c_void,
    attn_res_f32: *mut c_void,
    controller_mix_f32: *mut c_void,
    sconv_static_bf16: *mut c_void,
    sconv_dynamic_bf16: *mut c_void,
    linear_bf16_to_bf16: *mut c_void,
    linear_bf16_to_f32: *mut c_void,
    rel_logits_proj_bf16: *mut c_void,
    qk_l2_clip_bf16: *mut c_void,
    kv_cache_write_bf16: *mut c_void,
    attention_gqa_f32: *mut c_void,
    gate_sink_bf16: *mut c_void,
    moe_route_topk8_f32: *mut c_void,
    moe_nvfp4_w13_swiglu_bf16: *mut c_void,
    moe_nvfp4_w2_bf16: *mut c_void,
    moe_mxfp8_w13_swiglu_bf16: *mut c_void,
    moe_mxfp8_w2_bf16: *mut c_void,
    residual_add2_bf16: *mut c_void,
    residual_add3_bf16: *mut c_void,
    softcap_mask_f32: *mut c_void,

    // Batched M=1..8 verification kernels
    embed_lookup_batch: *mut c_void,
    attn_res_batch: *mut c_void,
    controller_mix_batch: *mut c_void,
    controller_mix_norm_batch: *mut c_void,
    controller_mix_apply_batch: *mut c_void,
    sconv_static_batch: *mut c_void,
    sconv_dynamic_batch: *mut c_void,
    linear_bf16_batched: *mut c_void,
    linear_f32_batched: *mut c_void,
    linear_bf16_batched_tiled: *mut c_void,
    linear_f32_batched_tiled: *mut c_void,
    attention_gqa_flash_splitk_tiled: *mut c_void,
    linear_bf16_batched_mma: *mut c_void,
    linear_f32_batched_mma: *mut c_void,
    rel_logits_proj_batch: *mut c_void,
    qk_l2_clip_batch: *mut c_void,
    kv_cache_write_batch: *mut c_void,
    attention_gqa_batch: *mut c_void,
    attention_gqa_flash_splitk: *mut c_void,
    attention_gqa_splitk_reduce: *mut c_void,
    gate_sink_batch: *mut c_void,
    sconv_tree: *mut c_void,
    qk_l2_clip_tree: *mut c_void,
    attention_gqa_flash_splitk_tree: *mut c_void,
    attention_gqa_flash_splitk_v2: *mut c_void,
    /// Verify attention (M <= 8) on the ILP-restructured shared-KV kernel, bit-identical to
    /// `attention_gqa_flash_splitk_tree_f32` (default; `BARE_ATTN_V1=1` selects v1).
    attn_v2: AtomicBool,
    attention_splitk_reduce_gate: *mut c_void,
    tree_kv_compact: *mut c_void,
    accept_greedy_tree: *mut c_void,
    kv_cache_write_paged: *mut c_void,
    sconv_lanes: *mut c_void,
    qk_l2_clip_lanes: *mut c_void,
    kv_cache_write_lanes: *mut c_void,
    attention_splitk_lanes: *mut c_void,
    attention_gqa_flash_splitk_paged: *mut c_void,
    kv_rows_copy: *mut c_void,
    conv_commit_lanes: *mut c_void,
    accept_greedy_chain: *mut c_void,
    conv_commit_dev: *mut c_void,
    conv_commit_slot: *mut c_void,
    tree_commit_compact_dev: *mut c_void,
    moe_route_topk8_batch: *mut c_void,
    moe_nvfp4_w13_swiglu_batch: *mut c_void,
    moe_nvfp4_w2_batch: *mut c_void,
    moe_mxfp8_w13_swiglu_batch: *mut c_void,
    moe_mxfp8_w2_batch: *mut c_void,
    softcap_mask_batch: *mut c_void,
    argmax_rows_f32: *mut c_void,
    argmax_rows_stage1_f32: *mut c_void,
    argmax_rows_stage2_f32: *mut c_void,
    argmax_part_vals: crate::DeviceBuffer,
    argmax_part_idxs: crate::DeviceBuffer,
    f32_to_bf16_vec: *mut c_void,
    moe_group_experts_batch: *mut c_void,
    moe_group_experts_prefill: *mut c_void,
    moe_nvfp4_w13_grouped_prefill: *mut c_void,
    moe_nvfp4_w2_grouped_prefill: *mut c_void,
    copy_rows_strided_bf16: *mut c_void,
    swap_u4: *mut c_void,
    sconv_static_prefill: *mut c_void,
    sconv_dynamic_prefill: *mut c_void,
    linear_bf16_mma_prefill: *mut c_void,
    linear_bf16_mma_eight: *mut c_void,
    draft_linear: *mut c_void,
    linear_f32_mma_prefill: *mut c_void,
    moe_group_experts_mma: *mut c_void,
    moe_nvfp4_w13_mma: *mut c_void,
    moe_nvfp4_w2_mma: *mut c_void,
    moe_mxfp8_w13_mma: *mut c_void,
    moe_mxfp8_w2_mma: *mut c_void,
    attention_prefill_mma: *mut c_void,
    attention_prefill_mma_relproj: *mut c_void,
    attention_prefill_mma_relproj_gate: *mut c_void,
    attention_prefill_mma_bf16: *mut c_void,
    attn_res_prefill: *mut c_void,
    controller_mix_apply_prefill: *mut c_void,
    moe_w2_reduce_prefill: *mut c_void,
    linear_nvfp4_mma_prefill: *mut c_void,
    // Vectorized prefill glue (prefill_mma.cu), bit-identical to the scalar kernels they replace.
    attn_res_norm_prefill: *mut c_void,
    attn_res_cmn_prefill: *mut c_void,
    attn_res_cmn_two_source_prefill: *mut c_void,
    rms_norm_f32_to_bf16_prefill: *mut c_void,
    rms_norm_bf16_rows128_prefill: *mut c_void,
    controller_mix_norm_prefill: *mut c_void,
    /// Batched prefill (M > 8) runs dense GEMMs on tensor cores (default). Off selects the
    /// bit-exact CUDA-core kernels (`--exact-prefill`). Never affects M <= 8 launches.
    mma_prefill: AtomicBool,
    // Native block-scaled MoE prefill (activation quantization per hf_quant_config.json).
    quantize_nvfp4_fos: *mut c_void,
    quantize_mxfp8: *mut c_void,
    moe_group_experts_native: *mut c_void,
    moe_nvfp4_w13_native: *mut c_void,
    moe_nvfp4_w2_native: *mut c_void,
    moe_mxfp8_w13_native: *mut c_void,
    moe_mxfp8_w2_native: *mut c_void,
    moe_w2_reduce_bf16parts: *mut c_void,
    /// Batched-prefill MoE on native block-scaled tensor cores (default; off with
    /// `BARE_BF16_MOE_PREFILL=1`). Only consulted when `mma_prefill` is on.
    native_moe_prefill: AtomicBool,
    moe_w2_reduce: *mut c_void,
    moe_nvfp4_w13_grouped: *mut c_void,
    moe_nvfp4_w2_grouped: *mut c_void,
    moe_mxfp8_w13_grouped: *mut c_void,
    moe_mxfp8_w2_grouped: *mut c_void,
    // Verify-batch (M <= 8) v2 kernels: persistent, bit-identical to the v1 kernels above.
    moe_nvfp4_w13_grouped_v2: *mut c_void,
    moe_nvfp4_w2_grouped_v2: *mut c_void,
    moe_mxfp8_w13_grouped_v2: *mut c_void,
    moe_mxfp8_w2_grouped_v2: *mut c_void,
    attn_res_norm_batch: *mut c_void,
    sm_count: u32,
    /// Verify-batch v2 kernels on (default). Off runs the v1 kernels they reproduce bit for
    /// bit (A/B tests and benchmarks).
    verify_v2: AtomicBool,
    linear_seg_bf16: [*mut c_void; 3],
    linear_seg_bf16_m: [*mut c_void; 5],
    linear_seg_f32: [*mut c_void; 3],
    bw_read_u4: *mut c_void,
    bw_read_u4_unroll: *mut c_void,
}

// SAFETY: `InklingKernels` holds its `CudaModule`(s) (`Send + Sync`) plus `CUfunction`
// handles looked up from it at construction; they are never mutated afterwards (the
// runtime mode flags `attn_v2`, `mma_prefill`, `native_moe_prefill` and `verify_v2` are
// `AtomicBool`s) and remain valid until the owned module(s) unload on drop. Launching a
// function handle from several threads is thread-safe in the driver; launches carry
// their own parameters and stream.
unsafe impl Send for InklingKernels {}
unsafe impl Sync for InklingKernels {}

fn launch_raw(
    func: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    stream: &CudaStream,
    params: &mut [*mut c_void],
) -> Result<(), CudaError> {
    launch_raw_smem(func, grid, block, 0, stream, params)
}

/// Largest dynamic shared memory a kernel may request without an opt-in attribute.
pub const DEFAULT_DYN_SMEM_LIMIT: usize = 48 * 1024;

extern "C" {
    fn cuFuncSetAttribute(hfunc: *mut c_void, attrib: std::ffi::c_int, value: std::ffi::c_int) -> crate::ffi::CUresult;
    fn cuCtxGetDevice(device: *mut crate::ffi::CUdevice) -> crate::ffi::CUresult;
}
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: std::ffi::c_int = 8;
const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: std::ffi::c_int = 9;

/// Asks for the smallest shared-memory carveout `func` can run with, leaving the rest of
/// the SM's unified L1 / shared storage to L1. (attn_res_norm_batch_f32 re-reads its
/// sources three times; with the default occupancy-driven carveout its ~13 KiB of static
/// shared memory shrank L1 enough to double its run time.)
fn prefer_l1(func: *mut c_void, op: &'static str) -> Result<(), CudaError> {
    let code = unsafe { cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 0) };
    if code == crate::ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError { code, name: format!("CUresult({code})"), message: String::from("cuFuncSetAttribute failed"), op })
    }
}

/// Multiprocessor count of the current context's device (persistent-kernel grid size).
fn current_sm_count() -> Result<u32, CudaError> {
    let mut dev: crate::ffi::CUdevice = 0;
    let mut n: std::ffi::c_int = 0;
    let code = unsafe { cuCtxGetDevice(&mut dev) };
    if code != crate::ffi::CUDA_SUCCESS {
        return Err(CudaError { code, name: format!("CUresult({code})"), message: String::from("cuCtxGetDevice failed"), op: "cuCtxGetDevice" });
    }
    let code = unsafe { crate::ffi::cuDeviceGetAttribute(&mut n, crate::ffi::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) };
    if code != crate::ffi::CUDA_SUCCESS || n <= 0 {
        return Err(CudaError { code, name: format!("CUresult({code})"), message: String::from("cuDeviceGetAttribute failed"), op: "cuDeviceGetAttribute" });
    }
    Ok(n as u32)
}

/// Opts `func` in to `bytes` of dynamic shared memory (needed above 48 KiB).
pub(crate) fn set_max_dyn_smem(func: *mut c_void, bytes: usize, op: &'static str) -> Result<(), CudaError> {
    let code = unsafe { cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as std::ffi::c_int) };
    if code == crate::ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError { code, name: format!("CUresult({code})"), message: String::from("cuFuncSetAttribute failed"), op })
    }
}

// Launch geometry of the pipelined prefill GEMMs in prefill_mma.cu (must match it).
const PM_LIN_TILE: u32 = 128;
const PM_LIN_SMEM: usize = 4 * (128 + 128) * 32 * 2;
const PM_MOE_ROWS: u32 = 128;
/// Batches up to this size are speculative verify / decode; larger ones are prefill.
const MAX_VERIFY_ROWS: i32 = 8;
// Persistent verify-batch MoE kernels (inkling2.cu, *_grouped_*_v2): CTAs per SM and the
// largest reduction lengths their per-row register tiles cover.
const DV_W13_CTAS_PER_SM: u32 = 1;
const DV_W2NV_CTAS_PER_SM: u32 = 4;
const DV_W2MX_CTAS_PER_SM: u32 = 2;
const DV_MAX_W13_K: i32 = 3072;
const DV_MAX_W2_K: i32 = 1280;
/// Largest hidden size of attn_res_norm_batch_f32 (its static row buffer).
const ARN_MAX_HIDDEN: i32 = 3072;
/// Longest row the prefill glue kernels' shared-memory row buffers hold (PM_ROW_MAX).
const PM_ROW_MAX: i32 = 4096;
const PM_ATTN_SMEM: usize = (2 * 64 * 128 + 16 * 152 + 4 * 16 * 88) * 2;
const PM_MOE_NVFP4_SMEM: usize = 3 * (64 * 64 * 2 + 128 * 32 + 128 * 4);
/// Largest reduction length the MXFP8 MoE kernels accept (their block scales live in shared memory).
const PM_MOE_MXFP8_MAX_K: usize = 4096;

// Native block-scaled MoE prefill geometry (NQ_* / NqCfg in prefill_mma.cu).
const NQ_BM: usize = 256;
const NQ_BN: usize = 128;
const NQ_ROWB: usize = 64;
/// Largest reduction length of the native MXFP8 kernels (all block scales in shared memory).
const NQ_MXFP8_MAX_K: usize = 3072;

/// Dynamic shared memory of the native block-scaled MoE kernels for reduction length `k`.
fn nq_smem(mxfp8: bool, k: usize) -> usize {
    let stages = if mxfp8 { 2 } else { 3 };
    stages * (NQ_BM + NQ_BN) * NQ_ROWB + if mxfp8 { (NQ_BM + NQ_BN) * (k / 32) } else { stages * (NQ_BM + NQ_BN) * 8 }
}

/// Dynamic shared memory of the MXFP8 MoE MMA kernels for reduction length `k`.
fn pm_moe_mxfp8_smem(k: usize) -> usize {
    3 * (64 * 64 * 2 + 128 * 64) + 128 * (k / 32)
}

/// Block size of the row-per-CTA prefill glue kernels (one thread per 8 elements, at least
/// `min_threads` for the replayed reduction), or None when `n` or a pointer does not fit them.
fn pm_row_threads(n: i32, min_threads: u32, ptrs: &[u64]) -> Option<u32> {
    if n <= 0 || n % 8 != 0 || n > PM_ROW_MAX || !ptrs.iter().all(|&p| p % 16 == 0) {
        return None;
    }
    Some(((n / 8) as u32).max(min_threads).next_multiple_of(32))
}

fn shape_err(op: &'static str, message: String) -> CudaError {
    CudaError { code: -1, name: String::from("SHAPE"), message, op }
}

fn launch_raw_smem(
    func: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem_bytes: u32,
    stream: &CudaStream,
    params: &mut [*mut c_void],
) -> Result<(), CudaError> {
    let code = unsafe {
        crate::ffi::cuLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            smem_bytes,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if code == crate::ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError {
            code,
            name: format!("CUresult({code})"),
            message: String::from("kernel launch failed"),
            op: "cuLaunchKernel",
        })
    }
}

impl InklingKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(INKLING2_CUBIN)?;
        let prefill_module = CudaModule::from_cubin(PREFILL_MMA_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        let get_mma = |name: &str| prefill_module.function(name).map(|f| f.raw());
        for name in ["linear_bf16_mma_prefill_bf16", "linear_bf16_mma_prefill_f32"] {
            set_max_dyn_smem(get_mma(name)?, PM_LIN_SMEM, "linear_bf16_mma_prefill")?;
        }
        for name in ["attention_prefill_mma_f32", "attention_prefill_mma_relproj_f32", "attention_prefill_mma_bf16",
            "attention_prefill_mma_relproj_gate_bf16"] {
            set_max_dyn_smem(get_mma(name)?, PM_ATTN_SMEM, "attention_prefill_mma")?;
        }
        for name in ["moe_mxfp8_w13_mma", "moe_mxfp8_w2_mma"] {
            set_max_dyn_smem(get_mma(name)?, pm_moe_mxfp8_smem(PM_MOE_MXFP8_MAX_K), "moe_mxfp8_mma")?;
        }
        for name in ["moe_nvfp4_w13_native", "moe_nvfp4_w2_native"] {
            set_max_dyn_smem(get_mma(name)?, nq_smem(false, PM_MOE_MXFP8_MAX_K), "moe_nvfp4_native")?;
        }
        for name in ["moe_mxfp8_w13_native", "moe_mxfp8_w2_native"] {
            set_max_dyn_smem(get_mma(name)?, nq_smem(true, NQ_MXFP8_MAX_K), "moe_mxfp8_native")?;
        }
        prefer_l1(get("attn_res_norm_batch_f32")?, "attn_res_norm_batch_f32")?;
        // Minimum shared-memory carveout (more L1) where it measured faster: the prefill glue
        // kernels. The MMA GEMM / MoE / attention kernels need their shared memory for
        // occupancy and run slower with it.
        for name in [
            "attn_res_prefill_f32",
            "attn_res_norm_prefill_f32",
            "attn_res_cmn_prefill_f32",
            "attn_res_cmn_two_source_prefill_f32",
            "controller_mix_apply_prefill_f32",
            "rms_norm_f32_to_bf16_prefill",
            "controller_mix_norm_prefill_bf16",
        ] {
            prefer_l1(get_mma(name)?, "prefill glue")?;
        }
        Ok(Self {
            copy_bf16_vec: get("copy_bf16_vec")?,
            embed_lookup: get("embed_lookup_bf16")?,
            rms_norm_bf16: get("rms_norm_bf16")?,
            rms_norm_f32_to_bf16: get("rms_norm_f32_to_bf16")?,
            attn_res_f32: get("attn_res_f32")?,
            controller_mix_f32: get("controller_mix_f32")?,
            sconv_static_bf16: get("sconv_static_bf16")?,
            sconv_dynamic_bf16: get("sconv_dynamic_bf16")?,
            linear_bf16_to_bf16: get("linear_bf16_to_bf16")?,
            linear_bf16_to_f32: get("linear_bf16_to_f32")?,
            rel_logits_proj_bf16: get("rel_logits_proj_bf16")?,
            qk_l2_clip_bf16: get("qk_l2_clip_bf16")?,
            kv_cache_write_bf16: get("kv_cache_write_bf16")?,
            attention_gqa_f32: get("attention_gqa_f32")?,
            gate_sink_bf16: get("gate_sink_bf16")?,
            moe_route_topk8_f32: get("moe_route_topk8_f32")?,
            moe_nvfp4_w13_swiglu_bf16: get("moe_nvfp4_w13_swiglu_bf16")?,
            moe_nvfp4_w2_bf16: get("moe_nvfp4_w2_bf16")?,
            moe_mxfp8_w13_swiglu_bf16: get("moe_mxfp8_w13_swiglu_bf16")?,
            moe_mxfp8_w2_bf16: get("moe_mxfp8_w2_bf16")?,
            residual_add2_bf16: get("residual_add2_bf16")?,
            residual_add3_bf16: get("residual_add3_bf16")?,
            softcap_mask_f32: get("softcap_mask_f32")?,
            embed_lookup_batch: get("embed_lookup_batch_bf16")?,
            attn_res_batch: get("attn_res_batch_f32")?,
            controller_mix_batch: get("controller_mix_batch_f32")?,
            controller_mix_norm_batch: get("controller_mix_norm_batch_bf16")?,
            controller_mix_apply_batch: get("controller_mix_apply_batch_f32")?,
            sconv_static_batch: get("sconv_static_batch_bf16")?,
            sconv_dynamic_batch: get("sconv_dynamic_batch_bf16")?,
            linear_bf16_batched: get("linear_bf16_batched_bf16")?,
            linear_f32_batched: get("linear_bf16_batched_f32")?,
            linear_bf16_batched_tiled: get("linear_bf16_batched_tiled_bf16")?,
            linear_f32_batched_tiled: get("linear_bf16_batched_tiled_f32")?,
            attention_gqa_flash_splitk_tiled: get("attention_gqa_flash_splitk_tiled_f32")?,
            linear_bf16_batched_mma: get("linear_bf16_batched_mma_bf16")?,
            linear_f32_batched_mma: get("linear_bf16_batched_mma_f32")?,
            rel_logits_proj_batch: get("rel_logits_proj_batch_bf16")?,
            qk_l2_clip_batch: get("qk_l2_clip_batch_bf16")?,
            kv_cache_write_batch: get("kv_cache_write_batch_bf16")?,
            attention_gqa_batch: get("attention_gqa_batch_f32")?,
            attention_gqa_flash_splitk: get("attention_gqa_flash_splitk_f32")?,
            attention_gqa_splitk_reduce: get("attention_gqa_splitk_reduce_f32")?,
            gate_sink_batch: get("gate_sink_batch_bf16")?,
            sconv_tree: get("sconv_tree_bf16")?,
            qk_l2_clip_tree: get("qk_l2_clip_tree_bf16")?,
            attention_gqa_flash_splitk_tree: get("attention_gqa_flash_splitk_tree_f32")?,
            attention_gqa_flash_splitk_v2: get("attention_gqa_flash_splitk_v2_f32")?,
            attn_v2: AtomicBool::new(std::env::var("BARE_ATTN_V1").map_or(true, |v| v != "1")),
            attention_splitk_reduce_gate: get("attention_splitk_reduce_gate_bf16")?,
            tree_kv_compact: get("tree_kv_compact_bf16")?,
            accept_greedy_tree: get("accept_greedy_tree_i32")?,
            kv_cache_write_paged: get("kv_cache_write_paged_bf16")?,
            sconv_lanes: get("sconv_lanes_bf16")?,
            qk_l2_clip_lanes: get("qk_l2_clip_lanes_bf16")?,
            kv_cache_write_lanes: get("kv_cache_write_lanes_bf16")?,
            attention_splitk_lanes: get("attention_splitk_lanes_f32")?,
            attention_gqa_flash_splitk_paged: get("attention_gqa_flash_splitk_paged_f32")?,
            kv_rows_copy: get("kv_rows_copy_bf16")?,
            conv_commit_lanes: get("conv_commit_lanes")?,
            accept_greedy_chain: get("accept_greedy_chain_i32")?,
            conv_commit_dev: get("conv_commit_dev")?,
            conv_commit_slot: get("conv_commit_slot")?,
            tree_commit_compact_dev: get("tree_commit_compact_dev")?,
            moe_route_topk8_batch: get("moe_route_topk8_batch_f32")?,
            moe_nvfp4_w13_swiglu_batch: get("moe_nvfp4_w13_swiglu_batch_bf16")?,
            moe_nvfp4_w2_batch: get("moe_nvfp4_w2_batch_bf16")?,
            moe_mxfp8_w13_swiglu_batch: get("moe_mxfp8_w13_swiglu_batch_bf16")?,
            moe_mxfp8_w2_batch: get("moe_mxfp8_w2_batch_bf16")?,
            softcap_mask_batch: get("softcap_mask_batch_f32")?,
            argmax_rows_f32: get("argmax_rows_f32")?,
            argmax_rows_stage1_f32: get("argmax_rows_stage1_f32")?,
            argmax_rows_stage2_f32: get("argmax_rows_stage2_f32")?,
            argmax_part_vals: crate::DeviceBuffer::alloc_managed(8 * 64 * 4)?,
            argmax_part_idxs: crate::DeviceBuffer::alloc_managed(8 * 64 * 4)?,
            f32_to_bf16_vec: get("f32_to_bf16_vec")?,
            moe_group_experts_batch: get("moe_group_experts_batch")?,
            moe_group_experts_prefill: get("moe_group_experts_prefill")?,
            moe_nvfp4_w13_grouped_prefill: get("moe_nvfp4_w13_grouped_prefill_bf16")?,
            moe_nvfp4_w2_grouped_prefill: get("moe_nvfp4_w2_grouped_prefill_f32")?,
            copy_rows_strided_bf16: get("copy_rows_strided_bf16")?,
            swap_u4: get("swap_u4")?,
            sconv_static_prefill: get("sconv_static_prefill_bf16")?,
            sconv_dynamic_prefill: get("sconv_dynamic_prefill_bf16")?,
            linear_bf16_mma_prefill: get_mma("linear_bf16_mma_prefill_bf16")?,
            linear_bf16_mma_eight: get_mma("linear_bf16_mma_eight")?,
            draft_linear: get_mma("draft_linear")?,
            linear_f32_mma_prefill: get_mma("linear_bf16_mma_prefill_f32")?,
            moe_group_experts_mma: get_mma("moe_group_experts_mma")?,
            moe_nvfp4_w13_mma: get_mma("moe_nvfp4_w13_mma")?,
            moe_nvfp4_w2_mma: get_mma("moe_nvfp4_w2_mma")?,
            moe_mxfp8_w13_mma: get_mma("moe_mxfp8_w13_mma")?,
            moe_mxfp8_w2_mma: get_mma("moe_mxfp8_w2_mma")?,
            attention_prefill_mma: get_mma("attention_prefill_mma_f32")?,
            attention_prefill_mma_relproj: get_mma("attention_prefill_mma_relproj_f32")?,
            attention_prefill_mma_relproj_gate: get_mma("attention_prefill_mma_relproj_gate_bf16")?,
            attention_prefill_mma_bf16: get_mma("attention_prefill_mma_bf16")?,
            attn_res_prefill: get_mma("attn_res_prefill_f32")?,
            controller_mix_apply_prefill: get_mma("controller_mix_apply_prefill_f32")?,
            moe_w2_reduce_prefill: get_mma("moe_w2_reduce_prefill_bf16")?,
            linear_nvfp4_mma_prefill: get_mma("linear_nvfp4_mma_prefill_bf16")?,
            attn_res_norm_prefill: get_mma("attn_res_norm_prefill_f32")?,
            attn_res_cmn_prefill: get_mma("attn_res_cmn_prefill_f32")?,
            attn_res_cmn_two_source_prefill: get_mma("attn_res_cmn_two_source_prefill_f32")?,
            rms_norm_f32_to_bf16_prefill: get_mma("rms_norm_f32_to_bf16_prefill")?,
            rms_norm_bf16_rows128_prefill: get_mma("rms_norm_bf16_rows128_prefill")?,
            controller_mix_norm_prefill: get_mma("controller_mix_norm_prefill_bf16")?,
            mma_prefill: AtomicBool::new(true),
            quantize_nvfp4_fos: get_mma("quantize_nvfp4_fouroversix_bf16")?,
            quantize_mxfp8: get_mma("quantize_mxfp8_bf16")?,
            moe_group_experts_native: get_mma("moe_group_experts_native")?,
            moe_nvfp4_w13_native: get_mma("moe_nvfp4_w13_native")?,
            moe_nvfp4_w2_native: get_mma("moe_nvfp4_w2_native")?,
            moe_mxfp8_w13_native: get_mma("moe_mxfp8_w13_native")?,
            moe_mxfp8_w2_native: get_mma("moe_mxfp8_w2_native")?,
            moe_w2_reduce_bf16parts: get_mma("moe_w2_reduce_bf16parts_prefill")?,
            native_moe_prefill: AtomicBool::new(std::env::var("BARE_BF16_MOE_PREFILL").map_or(true, |v| v != "1")),
            moe_w2_reduce: get("moe_w2_reduce_bf16")?,
            moe_nvfp4_w13_grouped: get("moe_nvfp4_w13_grouped_bf16")?,
            moe_nvfp4_w2_grouped: get("moe_nvfp4_w2_grouped_f32")?,
            moe_mxfp8_w13_grouped: get("moe_mxfp8_w13_grouped_bf16")?,
            moe_mxfp8_w2_grouped: get("moe_mxfp8_w2_grouped_f32")?,
            moe_nvfp4_w13_grouped_v2: get("moe_nvfp4_w13_grouped_bf16_v2")?,
            moe_nvfp4_w2_grouped_v2: get("moe_nvfp4_w2_grouped_f32_v2")?,
            moe_mxfp8_w13_grouped_v2: get("moe_mxfp8_w13_grouped_bf16_v2")?,
            moe_mxfp8_w2_grouped_v2: get("moe_mxfp8_w2_grouped_f32_v2")?,
            attn_res_norm_batch: get("attn_res_norm_batch_f32")?,
            sm_count: current_sm_count()?,
            verify_v2: AtomicBool::new(true),
            linear_seg_bf16: [
                get("linear_seg_bf16_m8")?,
                get("linear_seg_bf16_m8_r4")?,
                get("linear_seg_bf16_m8_r1u4")?,
            ],
            linear_seg_bf16_m: [
                get("linear_seg_bf16_m4")?,
                get("linear_seg_bf16_m5")?,
                get("linear_seg_bf16_m6")?,
                get("linear_seg_bf16_m7")?,
                get("linear_seg_bf16_m8")?,
            ],
            linear_seg_f32: [
                get("linear_seg_f32_m8")?,
                get("linear_seg_f32_m8_r4")?,
                get("linear_seg_f32_m8_r1u4")?,
            ],
            bw_read_u4: get("bw_read_u4")?,
            bw_read_u4_unroll: get("bw_read_u4_unroll")?,
            _module: module,
            _prefill_module: prefill_module,
        })
    }

    pub fn copy_bf16(
        &self,
        stream: &CudaStream,
        mut src: u64,
        mut dst: u64,
        mut n: i32,
    ) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(256);
        let mut p = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        launch_raw(self.copy_bf16_vec, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn embed_lookup(
        &self,
        stream: &CudaStream,
        mut embed_table: u64,
        mut norm_w: u64,
        mut tok_id_ptr: u64,
        mut hidden: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut embed_table as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut tok_id_ptr as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.embed_lookup, (1, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn rms_norm_bf16(
        &self,
        stream: &CudaStream,
        rows: u32,
        mut x: u64,
        mut w: u64,
        mut n: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        // Per-head norms (n = 128) of batched prefill: one warp per row, same reduction tree.
        // (Full-width BF16 rows stay on the scalar kernel: a vectorized one measured slower.)
        if rows as i32 > MAX_VERIFY_ROWS && self.mma_prefill()
            && n == 128 && [x, w, out].iter().all(|&ptr| ptr % 2 == 0) {
                let mut r = rows as i32;
                let mut q = [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                ];
                return launch_raw(self.rms_norm_bf16_rows128_prefill, (rows.div_ceil(8), 1, 1), (256, 1, 1), stream, &mut q);
            }
        launch_raw(self.rms_norm_bf16, (rows, 1, 1), (128, 1, 1), stream, &mut p)
    }

    pub fn rms_norm_f32_to_bf16(
        &self,
        stream: &CudaStream,
        rows: u32,
        mut x: u64,
        mut w: u64,
        mut n: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        if rows as i32 > MAX_VERIFY_ROWS && self.mma_prefill() {
            if let Some(threads) = pm_row_threads(n, 128, &[x, w, out]) {
                return launch_raw(self.rms_norm_f32_to_bf16_prefill, (rows, 1, 1), (threads, 1, 1), stream, &mut p);
            }
        }
        launch_raw(self.rms_norm_f32_to_bf16, (rows, 1, 1), (128, 1, 1), stream, &mut p)
    }

    pub fn attn_res(
        &self,
        stream: &CudaStream,
        mut sources: AttnResSources,
        mut n_sources: i32,
        mut partial_addend: u64,
        mut queries_scaled: u64,
        mut n_queries: i32,
        mut hidden: i32,
        mut normalize_values: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut sources as *mut _ as *mut c_void,
            &mut n_sources as *mut _ as *mut c_void,
            &mut partial_addend as *mut _ as *mut c_void,
            &mut queries_scaled as *mut _ as *mut c_void,
            &mut n_queries as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut normalize_values as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.attn_res_f32, (1, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn controller_mix(
        &self,
        stream: &CudaStream,
        mut dest_bf16: u64,
        mut dest_f32: u64,
        mut msg_f32: u64,
        mut down_w: u64,
        mut gain_w: u64,
        mut forget_w: u64,
        mut hidden: i32,
        mut rank: i32,
        mut eps: f32,
        mut out_f32: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut dest_bf16 as *mut _ as *mut c_void,
            &mut dest_f32 as *mut _ as *mut c_void,
            &mut msg_f32 as *mut _ as *mut c_void,
            &mut down_w as *mut _ as *mut c_void,
            &mut gain_w as *mut _ as *mut c_void,
            &mut forget_w as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
        ];
        launch_raw(self.controller_mix_f32, (1, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn sconv_static(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut weight: u64,
        mut cache: u64,
        mut dim: i32,
        mut scale: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid = (dim as u32).div_ceil(256);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut cache as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.sconv_static_bf16, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn sconv_dynamic(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut static_w: u64,
        mut dyn_w: u64,
        mut cache: u64,
        mut dim: i32,
        mut head_dim: i32,
        mut scale: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid = (dim as u32).div_ceil(256);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut static_w as *mut _ as *mut c_void,
            &mut dyn_w as *mut _ as *mut c_void,
            &mut cache as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.sconv_dynamic_bf16, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn linear_bf16(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let warps_per_block = 8u32;
        let grid = (n as u32).div_ceil(warps_per_block);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.linear_bf16_to_bf16, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn linear_f32(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let warps_per_block = 8u32;
        let grid = (n as u32).div_ceil(warps_per_block);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.linear_bf16_to_f32, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn rel_logits_proj(
        &self,
        stream: &CudaStream,
        mut r: u64,
        mut proj: u64,
        mut n_heads: i32,
        mut d_rel: i32,
        mut rel_extent: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let total = (n_heads * rel_extent) as u32;
        let mut p = [
            &mut r as *mut _ as *mut c_void,
            &mut proj as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut d_rel as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.rel_logits_proj_bf16,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn qk_l2_clip(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut scale: u64,
        mut n_heads: i32,
        mut head_dim: i32,
        mut threshold: f32,
        mut eps: f32,
        mut pos_ptr: u64,
        mut is_global: i32,
        mut n_floor: i32,
        mut alpha: f32,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut threshold as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut is_global as *mut _ as *mut c_void,
            &mut n_floor as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.qk_l2_clip_bf16,
            (n_heads as u32, 1, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn kv_cache_write(
        &self,
        stream: &CudaStream,
        mut k: u64,
        mut v: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut pos_ptr: u64,
        mut kv_dim: i32,
        mut kv_cap: i32,
    ) -> Result<(), CudaError> {
        let grid = (kv_dim as u32).div_ceil(256);
        let mut p = [
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.kv_cache_write_bf16,
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn attention_gqa(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_bias: u64,
        mut pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut head_dim: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut attn_scale: f32,
        mut out_f32: u64,
        mut lse_f32: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_bias as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut lse_f32 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.attention_gqa_f32,
            (num_q_heads as u32, 1, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn gate_sink(
        &self,
        stream: &CudaStream,
        mut attn_out: u64,
        mut gate: u64,
        mut lse: u64,
        mut sinks: u64,
        mut num_heads: i32,
        mut head_dim: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let total = (num_heads * head_dim) as u32;
        let mut p = [
            &mut attn_out as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut lse as *mut _ as *mut c_void,
            &mut sinks as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.gate_sink_bf16,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn moe_route_topk8(
        &self,
        stream: &CudaStream,
        mut logits: u64,
        mut bias: u64,
        mut num_experts: i32,
        mut route_scale: f32,
        mut topk_ids: u64,
        mut topk_weights: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut logits as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut num_experts as *mut _ as *mut c_void,
            &mut route_scale as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_route_topk8_f32, (1, 1, 1), (1, 1, 1), stream, &mut p)
    }

    /// NVFP4 MoE w13 SwiGLU with optional routed-expert LoRA pre-activation deltas
    /// `delta_gu [slots, 2 inter]` BF16 (gate | up; `0` = none), added before the softcap / sigmoid.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_w13_swiglu_lora(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut w13_amax: u64,
        mut w13_outer_denom: u64,
        mut topk_ids: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
        mut delta_gu: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (inter as u32).div_ceil(8);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_amax as *mut _ as *mut c_void,
            &mut w13_outer_denom as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
            &mut delta_gu as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_nvfp4_w13_swiglu_bf16,
            (grid_x, 8, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn moe_nvfp4_w2(
        &self,
        stream: &CudaStream,
        mut act: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut w2_amax: u64,
        mut w2_outer_denom: u64,
        mut topk_ids: u64,
        mut hidden: i32,
        mut inter: i32,
        mut out_bf16: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (hidden as u32).div_ceil(8);
        let mut p = [
            &mut act as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_amax as *mut _ as *mut c_void,
            &mut w2_outer_denom as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_nvfp4_w2_bf16,
            (grid_x, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    /// MXFP8 MoE w13 SwiGLU with optional routed-expert LoRA pre-activation deltas
    /// `delta_gu [slots, 2 inter]` BF16 (gate | up; `0` = none), added before the softcap / sigmoid.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp8_w13_swiglu_lora(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut topk_ids: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
        mut delta_gu: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (inter as u32).div_ceil(8);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
            &mut delta_gu as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_mxfp8_w13_swiglu_bf16,
            (grid_x, 8, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn moe_mxfp8_w2(
        &self,
        stream: &CudaStream,
        mut act: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut topk_ids: u64,
        mut hidden: i32,
        mut inter: i32,
        mut out_bf16: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (hidden as u32).div_ceil(8);
        let mut p = [
            &mut act as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_mxfp8_w2_bf16,
            (grid_x, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn residual_add2(
        &self,
        stream: &CudaStream,
        mut a: u64,
        mut b: u64,
        mut n: i32,
        mut dst: u64,
    ) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(256);
        let mut p = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
        ];
        launch_raw(self.residual_add2_bf16, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn residual_add3(
        &self,
        stream: &CudaStream,
        mut a: u64,
        mut b: u64,
        mut c: u64,
        mut n: i32,
        mut dst: u64,
    ) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(256);
        let mut p = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
        ];
        launch_raw(self.residual_add3_bf16, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn softcap_mask_f32(
        &self,
        stream: &CudaStream,
        mut logits: u64,
        mut vocab_size: i32,
        mut unpadded_vocab_size: i32,
        mut softcap: f32,
    ) -> Result<(), CudaError> {
        let grid = (vocab_size as u32).div_ceil(256);
        let mut p = [
            &mut logits as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
            &mut unpadded_vocab_size as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
        ];
        launch_raw(self.softcap_mask_f32, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn embed_lookup_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut embed_table: u64,
        mut norm_w: u64,
        mut tok_ids: u64,
        mut hidden: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut embed_table as *mut _ as *mut c_void,
            &mut norm_w as *mut _ as *mut c_void,
            &mut tok_ids as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.embed_lookup_batch, (m_tokens, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn attn_res_batch(
        &self,
        stream: &CudaStream,
        mut sources: AttnResSources,
        mut n_sources: i32,
        mut partial_addend: u64,
        mut queries_scaled: u64,
        mut n_queries: i32,
        mut m_tokens: i32,
        mut hidden: i32,
        mut normalize_values: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut sources as *mut _ as *mut c_void,
            &mut n_sources as *mut _ as *mut c_void,
            &mut partial_addend as *mut _ as *mut c_void,
            &mut queries_scaled as *mut _ as *mut c_void,
            &mut n_queries as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut normalize_values as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        // Batched prefill on the tensor-core path: vectorized single-pass kernel (one
        // thread per 8 hidden elements).
        if self.attn_res_prefill_fits(&sources, n_sources, partial_addend, queries_scaled, n_queries, m_tokens, hidden, out) {
            return launch_raw(self.attn_res_prefill, (m_tokens as u32, 1, 1), ((hidden / 8) as u32, 1, 1), stream, &mut p);
        }
        if self.arn_fits(m_tokens, n_sources, n_queries, hidden) {
            return self.attn_res_norm_batch(
                stream,
                sources,
                n_sources,
                partial_addend,
                queries_scaled,
                n_queries,
                m_tokens,
                hidden,
                normalize_values,
                eps,
                out,
                AttnResNormTargets::default(),
                eps,
                true,
            );
        }
        launch_raw(self.attn_res_batch, (m_tokens as u32, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// Shapes the vectorized batched-prefill attn_res kernels cover.
    #[allow(clippy::too_many_arguments)]
    fn attn_res_prefill_fits(
        &self,
        sources: &AttnResSources,
        n_sources: i32,
        partial_addend: u64,
        queries_scaled: u64,
        n_queries: i32,
        m_tokens: i32,
        hidden: i32,
        out: u64,
    ) -> bool {
        let aligned = sources.ptrs[..n_sources.clamp(0, 16) as usize].iter().all(|&s| s % 16 == 0)
            && partial_addend.is_multiple_of(16)
            && queries_scaled.is_multiple_of(16)
            && out.is_multiple_of(16);
        m_tokens > MAX_VERIFY_ROWS
            && self.mma_prefill()
            && hidden % 256 == 0
            && hidden / 8 <= 1024
            && (1..=16).contains(&n_sources)
            && (1..=3).contains(&n_queries)
            && aligned
    }

    /// Shapes `attn_res_norm_batch_f32` covers (verify batches of Inkling-sized models).
    fn arn_fits(&self, m_tokens: i32, n_sources: i32, n_queries: i32, hidden: i32) -> bool {
        self.verify_v2()
            && (1..=MAX_VERIFY_ROWS).contains(&m_tokens)
            && (1..=16).contains(&n_sources)
            && (1..=3).contains(&n_queries)
            && hidden > 0
            && hidden <= ARN_MAX_HIDDEN
    }

    /// `attn_res_batch` followed by `rms_norm_f32_to_bf16` on the query slots named in
    /// `norms`, bit-identical to issuing those launches separately. Verify batches
    /// (M <= 8) run one fused kernel with a CTA per (token, query slot); batched prefill
    /// on the tensor-core path runs `attn_res_norm_prefill_f32` (a CTA per token), which
    /// skips the F32 output when `keep_f32` is false and every slot is normalized; other
    /// shapes fall back to the separate kernels. `keep_f32` never changes the M <= 8 launch.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_res_norm_batch(
        &self,
        stream: &CudaStream,
        mut sources: AttnResSources,
        mut n_sources: i32,
        mut partial_addend: u64,
        mut queries_scaled: u64,
        n_queries: i32,
        mut m_tokens: i32,
        mut hidden: i32,
        mut normalize_values: i32,
        mut eps: f32,
        mut out: u64,
        mut norms: AttnResNormTargets,
        mut norm_eps: f32,
        keep_f32: bool,
    ) -> Result<(), CudaError> {
        let nq_slots = n_queries.clamp(0, 3) as usize;
        let any_norm = norms.out[..nq_slots].iter().any(|&o| o != 0);
        if any_norm
            && hidden / 8 >= 128
            && hidden <= PM_ROW_MAX
            && norms.out[..nq_slots].iter().zip(&norms.w[..nq_slots]).all(|(&o, &w)| o % 16 == 0 && w % 16 == 0)
            && self.attn_res_prefill_fits(&sources, n_sources, partial_addend, queries_scaled, n_queries, m_tokens, hidden, out)
        {
            let mut nq = n_queries;
            let mut write_f32: i32 = (keep_f32 || norms.out[..nq_slots].contains(&0)) as i32;
            let mut p = [
                &mut sources as *mut _ as *mut c_void,
                &mut n_sources as *mut _ as *mut c_void,
                &mut partial_addend as *mut _ as *mut c_void,
                &mut queries_scaled as *mut _ as *mut c_void,
                &mut nq as *mut _ as *mut c_void,
                &mut m_tokens as *mut _ as *mut c_void,
                &mut hidden as *mut _ as *mut c_void,
                &mut normalize_values as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut norms as *mut _ as *mut c_void,
                &mut norm_eps as *mut _ as *mut c_void,
                &mut write_f32 as *mut _ as *mut c_void,
            ];
            return launch_raw(self.attn_res_norm_prefill, (m_tokens as u32, 1, 1), ((hidden / 8) as u32, 1, 1), stream, &mut p);
        }
        if !self.arn_fits(m_tokens, n_sources, n_queries, hidden) {
            self.attn_res_batch(
                stream,
                sources,
                n_sources,
                partial_addend,
                queries_scaled,
                n_queries,
                m_tokens,
                hidden,
                normalize_values,
                eps,
                out,
            )?;
            let slot_bytes = m_tokens.max(0) as u64 * hidden.max(0) as u64 * 4;
            for q in 0..(n_queries.clamp(0, 3) as usize) {
                if norms.out[q] != 0 {
                    self.rms_norm_f32_to_bf16(
                        stream,
                        m_tokens as u32,
                        out + q as u64 * slot_bytes,
                        norms.w[q],
                        hidden,
                        norm_eps,
                        norms.out[q],
                    )?;
                }
            }
            return Ok(());
        }
        let mut nq = n_queries;
        let mut p = [
            &mut sources as *mut _ as *mut c_void,
            &mut n_sources as *mut _ as *mut c_void,
            &mut partial_addend as *mut _ as *mut c_void,
            &mut queries_scaled as *mut _ as *mut c_void,
            &mut nq as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut normalize_values as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut norms as *mut _ as *mut c_void,
            &mut norm_eps as *mut _ as *mut c_void,
        ];
        launch_raw(self.attn_res_norm_batch, (m_tokens as u32, n_queries as u32, 1), (256, 1, 1), stream, &mut p)
    }

    /// A loop controller's message attn_res (one query, no addend) into `msg_out` followed by
    /// `controller_mix_norm_batch(dest, msg_out)` into `concat`, bit-identical to issuing the
    /// two launches. Batched prefill on the tensor-core path runs one fused kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_res_controller_norm_batch(
        &self,
        stream: &CudaStream,
        mut sources: AttnResSources,
        mut n_sources: i32,
        mut queries_scaled: u64,
        mut m_tokens: i32,
        mut hidden: i32,
        mut normalize_values: i32,
        mut eps: f32,
        mut msg_out: u64,
        dest_bf16: u64,
        dest_f32: u64,
        concat: u64,
    ) -> Result<(), CudaError> {
        if hidden / 8 >= 256
            && hidden <= PM_ROW_MAX
            && [dest_bf16, dest_f32, concat].iter().all(|&p| p % 16 == 0)
            && self.attn_res_prefill_fits(&sources, n_sources, 0, queries_scaled, 1, m_tokens, hidden, msg_out)
        {
            let mut zero = 0u64;
            let mut args = ArCmnArgs { dest_bf16, dest_f32, concat, eps };
            let mut p = [
                &mut sources as *mut _ as *mut c_void,
                &mut n_sources as *mut _ as *mut c_void,
                &mut zero as *mut _ as *mut c_void,
                &mut queries_scaled as *mut _ as *mut c_void,
                &mut m_tokens as *mut _ as *mut c_void,
                &mut hidden as *mut _ as *mut c_void,
                &mut normalize_values as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut msg_out as *mut _ as *mut c_void,
                &mut args as *mut _ as *mut c_void,
            ];
            let func = if n_sources == 2 { self.attn_res_cmn_two_source_prefill } else { self.attn_res_cmn_prefill };
            return launch_raw(func, (m_tokens as u32, 1, 1), ((hidden / 8) as u32, 1, 1), stream, &mut p);
        }
        self.attn_res_batch(stream, sources, n_sources, 0, queries_scaled, 1, m_tokens, hidden, normalize_values, eps, msg_out)?;
        self.controller_mix_norm_batch(stream, m_tokens as u32, dest_bf16, dest_f32, msg_out, hidden, eps, concat)
    }

    pub fn controller_mix_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut dest_bf16: u64,
        mut dest_f32: u64,
        mut msg_f32: u64,
        mut down_w: u64,
        mut gain_w: u64,
        mut forget_w: u64,
        mut hidden: i32,
        mut rank: i32,
        mut eps: f32,
        mut out_f32: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut dest_bf16 as *mut _ as *mut c_void,
            &mut dest_f32 as *mut _ as *mut c_void,
            &mut msg_f32 as *mut _ as *mut c_void,
            &mut down_w as *mut _ as *mut c_void,
            &mut gain_w as *mut _ as *mut c_void,
            &mut forget_w as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
        ];
        launch_raw(self.controller_mix_batch, (m_tokens, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn controller_mix_norm_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut dest_bf16: u64,
        mut dest_f32: u64,
        mut msg_f32: u64,
        mut hidden: i32,
        mut eps: f32,
        mut concat_norm_bf16: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut dest_bf16 as *mut _ as *mut c_void,
            &mut dest_f32 as *mut _ as *mut c_void,
            &mut msg_f32 as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut concat_norm_bf16 as *mut _ as *mut c_void,
        ];
        if m_tokens as i32 > MAX_VERIFY_ROWS && self.mma_prefill() {
            if let Some(threads) = pm_row_threads(hidden, 256, &[dest_bf16, dest_f32, msg_f32, concat_norm_bf16]) {
                return launch_raw(self.controller_mix_norm_prefill, (m_tokens, 1, 1), (threads, 1, 1), stream, &mut p);
            }
        }
        launch_raw(
            self.controller_mix_norm_batch,
            (m_tokens, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn controller_mix_apply_batch(
        &self,
        stream: &CudaStream,
        mut dest_bf16: u64,
        mut dest_f32: u64,
        mut msg_f32: u64,
        mut latent_bf16: u64,
        mut gain_w: u64,
        mut forget_w: u64,
        mut m_tokens: i32,
        mut hidden: i32,
        mut rank: i32,
        mut out_f32: u64,
    ) -> Result<(), CudaError> {
        // Batched prefill on the tensor-core path: rank-64 gain / forget products on MMA.
        if m_tokens > MAX_VERIFY_ROWS
            && self.mma_prefill()
            && rank == 64
            && hidden % 64 == 0
            && [dest_bf16, dest_f32, msg_f32, out_f32].iter().all(|&ptr| ptr % 8 == 0)
            && [latent_bf16, gain_w, forget_w].iter().all(|&ptr| ptr % 16 == 0)
        {
            let mut q = [
                &mut dest_bf16 as *mut _ as *mut c_void,
                &mut dest_f32 as *mut _ as *mut c_void,
                &mut msg_f32 as *mut _ as *mut c_void,
                &mut latent_bf16 as *mut _ as *mut c_void,
                &mut gain_w as *mut _ as *mut c_void,
                &mut forget_w as *mut _ as *mut c_void,
                &mut m_tokens as *mut _ as *mut c_void,
                &mut hidden as *mut _ as *mut c_void,
                &mut out_f32 as *mut _ as *mut c_void,
            ];
            let grid = ((hidden / 64) as u32, (m_tokens as u32).div_ceil(64), 1);
            return launch_raw(self.controller_mix_apply_prefill, grid, (128, 1, 1), stream, &mut q);
        }
        let grid = (hidden as u32).div_ceil(32);
        let tiles = (m_tokens.max(1) as u32).div_ceil(8);
        let mut p = [
            &mut dest_bf16 as *mut _ as *mut c_void,
            &mut dest_f32 as *mut _ as *mut c_void,
            &mut msg_f32 as *mut _ as *mut c_void,
            &mut latent_bf16 as *mut _ as *mut c_void,
            &mut gain_w as *mut _ as *mut c_void,
            &mut forget_w as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.controller_mix_apply_batch,
            (grid, tiles, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn sconv_static_batch(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut weight: u64,
        mut cache: u64,
        mut m_tokens: i32,
        mut dim: i32,
        mut scale: f32,
        mut out: u64,
        mut saved_caches: u64,
    ) -> Result<(), CudaError> {
        let grid = (dim as u32).div_ceil(256);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut cache as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut saved_caches as *mut _ as *mut c_void,
        ];
        // M > 8 (batched prefill): final state written in place into `cache`, no save slots.
        let func = if m_tokens > 8 { self.sconv_static_prefill } else { self.sconv_static_batch };
        launch_raw(func, (grid, Self::sconv_time_tiles(m_tokens), 1), (256, 1, 1), stream, &mut p)
    }

    fn sconv_time_tiles(rows: i32) -> u32 {
        // SCONV_TILE in inkling2.cu; for verify (<= 8) keep a single block in y.
        (rows.max(1) as u32).div_ceil(8).min(65_535)
    }

    pub fn sconv_dynamic_batch(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut static_w: u64,
        mut dyn_w: u64,
        mut cache: u64,
        mut m_tokens: i32,
        mut dim: i32,
        mut head_dim: i32,
        mut scale: f32,
        mut out: u64,
        mut saved_caches: u64,
    ) -> Result<(), CudaError> {
        let grid = (dim as u32).div_ceil(256);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut static_w as *mut _ as *mut c_void,
            &mut dyn_w as *mut _ as *mut c_void,
            &mut cache as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut saved_caches as *mut _ as *mut c_void,
        ];
        let func = if m_tokens > 8 { self.sconv_dynamic_prefill } else { self.sconv_dynamic_batch };
        launch_raw(func, (grid, Self::sconv_time_tiles(m_tokens), 1), (256, 1, 1), stream, &mut p)
    }

    pub fn linear_bf16_batched(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        // M > 8: token tiles of 8 on grid.x (fastest-varying, for L2 weight reuse).
        let tiles = (m_tokens.max(1) as u32).div_ceil(8);
        let grid = (n as u32).div_ceil(16);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        if m_tokens <= 8 {
            launch_raw(self.linear_bf16_batched, (grid, 1, 1), (256, 1, 1), stream, &mut p)
        } else if self.mma_prefill() && k % 32 == 0 {
            // 128 x 128 tiles on a 1-D grid (the kernel rasterizes them in L2-friendly groups).
            let tiles = (m_tokens as u32).div_ceil(PM_LIN_TILE) * (n as u32).div_ceil(PM_LIN_TILE);
            launch_raw_smem(self.linear_bf16_mma_prefill, (tiles, 1, 1), (256, 1, 1), PM_LIN_SMEM as u32, stream, &mut p)
        } else {
            launch_raw(self.linear_bf16_batched_tiled, (tiles, grid, 1), (256, 1, 1), stream, &mut p)
        }
    }

    /// Narrow DFlash2 projections with the same accumulation order as full BF16 MMA.
    pub fn draft_linear(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        assert!(matches!(m_tokens, 15 | 16) && k > 0 && k % 64 == 0 && n > 0 && n % 8 == 0);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.draft_linear,
            (n as u32 / 8, 1, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Full eight-token DFlash2 block, with complete 16-channel and 512-K tiles.
    pub fn linear_bf16_mma_eight(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        debug_assert!(k > 0 && k % 512 == 0 && n > 0 && n % 16 == 0);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.linear_bf16_mma_eight, (n as u32 / 16, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn linear_f32_batched(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        // M > 8: token tiles of 8 on grid.x (fastest-varying, for L2 weight reuse).
        let tiles = (m_tokens.max(1) as u32).div_ceil(8);
        let grid = (n as u32).div_ceil(16);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        if m_tokens <= 8 {
            launch_raw(self.linear_f32_batched, (grid, 1, 1), (256, 1, 1), stream, &mut p)
        } else if self.mma_prefill() && k % 32 == 0 {
            // 128 x 128 tiles on a 1-D grid (the kernel rasterizes them in L2-friendly groups).
            let tiles = (m_tokens as u32).div_ceil(PM_LIN_TILE) * (n as u32).div_ceil(PM_LIN_TILE);
            launch_raw_smem(self.linear_f32_mma_prefill, (tiles, 1, 1), (256, 1, 1), PM_LIN_SMEM as u32, stream, &mut p)
        } else {
            launch_raw(self.linear_f32_batched_tiled, (tiles, grid, 1), (256, 1, 1), stream, &mut p)
        }
    }

    pub fn linear_bf16_batched_mma(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(128);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_bf16_batched_mma,
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn linear_f32_batched_mma(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(128);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_f32_batched_mma,
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn rel_logits_proj_batch(
        &self,
        stream: &CudaStream,
        mut r: u64,
        mut proj: u64,
        mut m_tokens: i32,
        mut n_heads: i32,
        mut d_rel: i32,
        mut rel_extent: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let total = (m_tokens * n_heads * rel_extent) as u32;
        let mut p = [
            &mut r as *mut _ as *mut c_void,
            &mut proj as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut d_rel as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.rel_logits_proj_batch,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn qk_l2_clip_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut x: u64,
        mut scale: u64,
        mut n_heads: i32,
        mut head_dim: i32,
        mut threshold: f32,
        mut eps: f32,
        mut base_pos_ptr: u64,
        mut is_global: i32,
        mut n_floor: i32,
        mut alpha: f32,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut threshold as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut is_global as *mut _ as *mut c_void,
            &mut n_floor as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.qk_l2_clip_batch,
            (n_heads as u32, m_tokens, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn kv_cache_write_batch(
        &self,
        stream: &CudaStream,
        mut k: u64,
        mut v: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut base_pos_ptr: u64,
        mut m_tokens: i32,
        mut kv_dim: i32,
        mut kv_cap: i32,
    ) -> Result<(), CudaError> {
        let grid_x = (kv_dim as u32).div_ceil(256);
        let mut p = [
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.kv_cache_write_batch,
            (grid_x, m_tokens as u32, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn attention_gqa_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_bias: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut head_dim: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut attn_scale: f32,
        mut out_f32: u64,
        mut lse_f32: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_bias as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut lse_f32 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.attention_gqa_batch,
            (num_q_heads as u32, m_tokens, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_gqa_flash_splitk(
        &self,
        stream: &CudaStream,
        mut m_tokens: i32,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_bias: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut num_splits: i32,
        mut attn_scale: f32,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
    ) -> Result<(), CudaError> {
        let g = num_q_heads / num_kv_heads;
        // Up to 8 tokens per block; more tokens tile over grid.z.
        let threads = (32 * g * m_tokens.min(8)) as u32;
        let tiles = (m_tokens.max(1) as u32).div_ceil(8);
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_bias as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
        ];
        let func = if m_tokens <= 8 {
            self.attention_gqa_flash_splitk
        } else {
            self.attention_gqa_flash_splitk_tiled
        };
        launch_raw(
            func,
            (num_kv_heads as u32, num_splits as u32, tiles),
            (threads, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn attention_gqa_splitk_reduce(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
        mut num_q_heads: i32,
        mut num_splits: i32,
        mut out_f32: u64,
        mut lse_f32: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut lse_f32 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.attention_gqa_splitk_reduce,
            (num_q_heads as u32, m_tokens, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Up to two same-width k = 4 short convs (M <= 8) in one launch; `tree` = 0 for a
    /// chain, else a TREE_META_INTS device buffer. Bit-identical to sconv_*_batch per row.
    pub fn sconv_tree(
        &self,
        stream: &CudaStream,
        descs: &[SconvDesc],
        mut m_tokens: i32,
        mut dim: i32,
        mut head_dim: i32,
        mut tree: u64,
    ) -> Result<(), CudaError> {
        assert!((1..=2).contains(&descs.len()) && (1..=8).contains(&m_tokens));
        let mut d = SconvDescs::default();
        d.d[..descs.len()].copy_from_slice(descs);
        let mut p = [
            &mut d as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut tree as *mut _ as *mut c_void,
        ];
        let grid = (dim as u32).div_ceil(256);
        launch_raw(self.sconv_tree, (grid, descs.len() as u32, 1), (256, 1, 1), stream, &mut p)
    }

    /// Up to three per-head L2 clips (M <= 8) in one launch at each row's logical position.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_l2_clip_tree(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        descs: &[ClipDesc],
        mut eps: f32,
        mut base_pos_ptr: u64,
        mut n_floor: i32,
        mut alpha: f32,
        mut tree: u64,
    ) -> Result<(), CudaError> {
        assert!((1..=3).contains(&descs.len()) && (1..=8).contains(&m_tokens));
        let mut d = ClipDescs::default();
        d.d[..descs.len()].copy_from_slice(descs);
        let max_heads = descs.iter().map(|c| c.n_heads).max().unwrap_or(1) as u32;
        let mut p = [
            &mut d as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut n_floor as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void,
            &mut tree as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.qk_l2_clip_tree,
            (max_heads, m_tokens, descs.len() as u32),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Flash split-K attention (M <= 8, head_dim 128) with optional token-tree visibility.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_gqa_flash_splitk_tree(
        &self,
        stream: &CudaStream,
        mut m_tokens: i32,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_bias: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut num_splits: i32,
        mut attn_scale: f32,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
        mut tree: u64,
    ) -> Result<(), CudaError> {
        assert!((1..=8).contains(&m_tokens));
        let g = num_q_heads / num_kv_heads;
        let threads = (32 * g * m_tokens) as u32;
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_bias as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut tree as *mut _ as *mut c_void,
        ];
        let func = if self.attn_v2.load(Ordering::Relaxed) {
            self.attention_gqa_flash_splitk_v2
        } else {
            self.attention_gqa_flash_splitk_tree
        };
        launch_raw(
            func,
            (num_kv_heads as u32, num_splits as u32, 1),
            (threads, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Split-K merge fused with the sigmoid output gate and attention sink (head_dim 128):
    /// writes the gated BF16 rows `gate_sink_batch` would produce.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_splitk_reduce_gate(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
        mut gate: u64,
        mut sinks: u64,
        mut num_q_heads: i32,
        mut num_splits: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut sinks as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.attention_splitk_reduce_gate,
            (num_q_heads as u32, m_tokens, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Moves KV rows `base_pos + src -> base_pos + dst` (pairs in `moves`, a device
    /// `[n][2]` i32 buffer, dst ascending) in each of `n_layers` rings of `ptrs` (a device
    /// [`KvPtrs`]).
    /// Greedy acceptance on device for a verified chain (`tree == 0`) or token tree:
    /// reads token ids, tree metadata, per-node argmax and `params` (eos, budget, m) and
    /// writes the `ACC_*` state.
    pub fn accept_greedy(
        &self,
        stream: &CudaStream,
        mut tok_ids: u64,
        mut tree: u64,
        mut argmax: u64,
        mut params: u64,
        mut state: u64,
    ) -> Result<(), CudaError> {
        if tree == 0 {
            let mut p = [
                &mut tok_ids as *mut _ as *mut c_void,
                &mut argmax as *mut _ as *mut c_void,
                &mut params as *mut _ as *mut c_void,
                &mut state as *mut _ as *mut c_void,
            ];
            return launch_raw(self.accept_greedy_chain, (1, 1, 1), (32, 1, 1), stream, &mut p);
        }
        let mut p = [
            &mut tok_ids as *mut _ as *mut c_void,
            &mut tree as *mut _ as *mut c_void,
            &mut argmax as *mut _ as *mut c_void,
            &mut params as *mut _ as *mut c_void,
            &mut state as *mut _ as *mut c_void,
        ];
        launch_raw(self.accept_greedy_tree, (1, 1, 1), (32, 1, 1), stream, &mut p)
    }

    /// Restores `n_entries` conv states (`ConvCommitEntry` table on device) from the save
    /// slot of the last accepted node in the `ACC_*` state, in one launch.
    pub fn conv_commit_dev(&self, stream: &CudaStream, mut table: u64, n_entries: u32, mut state: u64) -> Result<(), CudaError> {
        if n_entries == 0 {
            return Ok(());
        }
        let mut p = [&mut table as *mut _ as *mut c_void, &mut state as *mut _ as *mut c_void];
        launch_raw(self.conv_commit_dev, (n_entries, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// Restore each entry in the conv commit table from the same host-selected save slot.
    pub fn conv_commit_slot(&self, stream: &CudaStream, mut table: u64, n_entries: u32, mut slot: i32) -> Result<(), CudaError> {
        let mut p = [&mut table as *mut _ as *mut c_void, &mut slot as *mut _ as *mut c_void];
        launch_raw(self.conv_commit_slot, (n_entries, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// Tree-commit compaction (KV rows of `n_layers` layers in a `KvPtrs` table and taps
    /// rows) driven by the accepted path in the `ACC_*` state.
    pub fn tree_commit_compact_dev(
        &self,
        stream: &CudaStream,
        mut ptrs: u64,
        mut n_layers: i32,
        mut base_pos_ptr: u64,
        mut kv_dim: i32,
        mut state: u64,
        mut taps: u64,
        mut tap_row: i32,
    ) -> Result<(), CudaError> {
        let gx = (kv_dim.max(tap_row) as u32).div_ceil(256);
        let gy = n_layers as u32 + 1;
        let mut p = [
            &mut ptrs as *mut _ as *mut c_void,
            &mut n_layers as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut state as *mut _ as *mut c_void,
            &mut taps as *mut _ as *mut c_void,
            &mut tap_row as *mut _ as *mut c_void,
        ];
        launch_raw(self.tree_commit_compact_dev, (gx, gy, 1), (256, 1, 1), stream, &mut p)
    }

    /// `kv_cache_write_batch` into a paged cache: row `t` goes to logical position
    /// `*base_pos + t`, i.e. pool row `page_table[p / 64] * 64 + p % 64`.
    pub fn kv_cache_write_paged(
        &self,
        stream: &CudaStream,
        mut k: u64,
        mut v: u64,
        mut k_pool: u64,
        mut v_pool: u64,
        mut base_pos_ptr: u64,
        mut m_tokens: i32,
        mut kv_dim: i32,
        mut page_table: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut k_pool as *mut _ as *mut c_void,
            &mut v_pool as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut page_table as *mut _ as *mut c_void,
        ];
        launch_raw(self.kv_cache_write_paged, ((kv_dim as u32).div_ceil(256), m_tokens as u32, 1), (256, 1, 1), stream, &mut p)
    }

    /// `attention_gqa_flash_splitk_tree` (v2 kernel) over a paged cache; bit-identical to
    /// the same rows in a contiguous cache. `kv_cap` is unused (pass any positive value).
    pub fn attention_gqa_flash_splitk_paged(
        &self,
        stream: &CudaStream,
        mut m_tokens: i32,
        mut q: u64,
        mut k_pool: u64,
        mut v_pool: u64,
        mut rel_bias: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut num_splits: i32,
        mut attn_scale: f32,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
        mut tree: u64,
        mut page_table: u64,
    ) -> Result<(), CudaError> {
        assert!((1..=8).contains(&m_tokens));
        let g = num_q_heads / num_kv_heads;
        let threads = (32 * g * m_tokens) as u32;
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_pool as *mut _ as *mut c_void,
            &mut v_pool as *mut _ as *mut c_void,
            &mut rel_bias as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut tree as *mut _ as *mut c_void,
            &mut page_table as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.attention_gqa_flash_splitk_paged,
            (num_kv_heads as u32, num_splits as u32, 1),
            (threads, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Copies logical KV rows `p0 .. p0 + n_rows` (K and V) between two caches, each a ring
    /// (`*_pt == 0`: row p at `p % cap`) or paged (`*_pt` = page table). `kv_dim % 8 == 0`.
    pub fn kv_rows_copy(
        &self,
        stream: &CudaStream,
        mut src_k: u64,
        mut src_v: u64,
        mut src_cap: i32,
        mut src_pt: u64,
        mut dst_k: u64,
        mut dst_v: u64,
        mut dst_cap: i32,
        mut dst_pt: u64,
        mut p0: i32,
        n_rows: u32,
        mut kv_dim: i32,
    ) -> Result<(), CudaError> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut p = [
            &mut src_k as *mut _ as *mut c_void,
            &mut src_v as *mut _ as *mut c_void,
            &mut src_cap as *mut _ as *mut c_void,
            &mut src_pt as *mut _ as *mut c_void,
            &mut dst_k as *mut _ as *mut c_void,
            &mut dst_v as *mut _ as *mut c_void,
            &mut dst_cap as *mut _ as *mut c_void,
            &mut dst_pt as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
        ];
        launch_raw(self.kv_rows_copy, (n_rows, 1, 1), (128, 1, 1), stream, &mut p)
    }

    /// `conv_commit_dev` for `lanes` lanes: lane l restores `per_lane` table entries from
    /// save slot `slots[l]` (device i32 array).
    pub fn conv_commit_lanes(
        &self,
        stream: &CudaStream,
        mut table: u64,
        mut per_lane: i32,
        lanes: u32,
        mut slots: u64,
    ) -> Result<(), CudaError> {
        if lanes == 0 || per_lane == 0 {
            return Ok(());
        }
        let mut p = [
            &mut table as *mut _ as *mut c_void,
            &mut per_lane as *mut _ as *mut c_void,
            &mut slots as *mut _ as *mut c_void,
        ];
        launch_raw(self.conv_commit_lanes, (per_lane as u32, lanes, 1), (256, 1, 1), stream, &mut p)
    }

    /// Short convs of several lanes / tensors from a device `SconvDesc` table (chain,
    /// `m_tokens` rows each; same arithmetic as `sconv_tree`).
    pub fn sconv_lanes(&self, stream: &CudaStream, mut descs: u64, n_descs: u32, mut m_tokens: i32, mut dim: i32, mut head_dim: i32) -> Result<(), CudaError> {
        let mut p = [
            &mut descs as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
        ];
        launch_raw(self.sconv_lanes, ((dim as u32).div_ceil(256), n_descs, 1), (256, 1, 1), stream, &mut p)
    }

    /// `qk_l2_clip_tree` (chain) for a device `ClipLaneDesc` table; `max_heads` covers the
    /// widest descriptor.
    pub fn qk_l2_clip_lanes(
        &self,
        stream: &CudaStream,
        mut descs: u64,
        n_descs: u32,
        max_heads: u32,
        m_tokens: u32,
        mut eps: f32,
        mut n_floor: i32,
        mut alpha: f32,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut descs as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut n_floor as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void,
        ];
        launch_raw(self.qk_l2_clip_lanes, (max_heads, m_tokens, n_descs), (32, 1, 1), stream, &mut p)
    }

    /// KV writes of several lanes from a device `KvWriteLaneDesc` table.
    pub fn kv_cache_write_lanes(&self, stream: &CudaStream, mut descs: u64, lanes: u32, m_tokens: u32, mut kv_dim: i32) -> Result<(), CudaError> {
        let mut p = [&mut descs as *mut _ as *mut c_void, &mut kv_dim as *mut _ as *mut c_void];
        launch_raw(self.kv_cache_write_lanes, ((kv_dim as u32).div_ceil(256), m_tokens, lanes), (256, 1, 1), stream, &mut p)
    }

    /// Split-K attention (v2 arithmetic, chain) of several lanes from a device
    /// `AttnLaneDesc` table in one launch.
    pub fn attention_splitk_lanes(
        &self,
        stream: &CudaStream,
        mut descs: u64,
        lanes: u32,
        mut m_tokens: i32,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut num_splits: i32,
        mut attn_scale: f32,
    ) -> Result<(), CudaError> {
        assert!((1..=8).contains(&m_tokens));
        let threads = (32 * (num_q_heads / num_kv_heads) * m_tokens) as u32;
        let mut p = [
            &mut descs as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
        ];
        launch_raw(self.attention_splitk_lanes, (num_kv_heads as u32, num_splits as u32, lanes), (threads, 1, 1), stream, &mut p)
    }

    pub fn tree_kv_compact(
        &self,
        stream: &CudaStream,
        mut ptrs: u64,
        n_layers: u32,
        mut base_pos: i32,
        mut kv_dim: i32,
        mut moves: u64,
        mut n_moves: i32,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut ptrs as *mut _ as *mut c_void,
            &mut base_pos as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut moves as *mut _ as *mut c_void,
            &mut n_moves as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.tree_kv_compact,
            ((kv_dim as u32).div_ceil(256), n_layers, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn gate_sink_batch(
        &self,
        stream: &CudaStream,
        mut attn_out: u64,
        mut gate: u64,
        mut lse: u64,
        mut sinks: u64,
        mut m_tokens: i32,
        mut num_heads: i32,
        mut head_dim: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let total = (m_tokens * num_heads * head_dim) as u32;
        let mut p = [
            &mut attn_out as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut lse as *mut _ as *mut c_void,
            &mut sinks as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.gate_sink_batch,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn moe_route_topk8_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut logits: u64,
        mut bias: u64,
        mut num_experts: i32,
        mut route_scale: f32,
        mut topk_ids: u64,
        mut topk_weights: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut logits as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut num_experts as *mut _ as *mut c_void,
            &mut route_scale as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_route_topk8_batch, (m_tokens, 1, 1), (32, 1, 1), stream, &mut p)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_w13_swiglu_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        x: u64,
        w13_weight: u64,
        w13_scale: u64,
        w13_amax: u64,
        w13_outer_denom: u64,
        topk_ids: u64,
        topk_weights: u64,
        hidden: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
        act_out: u64,
    ) -> Result<(), CudaError> {
        self.moe_nvfp4_w13_swiglu_batch_lora(
            stream,
            m_tokens,
            x,
            w13_weight,
            w13_scale,
            w13_amax,
            w13_outer_denom,
            topk_ids,
            topk_weights,
            hidden,
            inter,
            gate_cap,
            up_cap,
            act_out,
            0,
        )
    }

    /// [`Self::moe_nvfp4_w13_swiglu_batch`] with optional routed-expert LoRA pre-activation deltas
    /// `delta_gu [slots, 2 inter]` BF16 (gate | up; `0` = none), added before the softcap / sigmoid.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_w13_swiglu_batch_lora(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut x: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut w13_amax: u64,
        mut w13_outer_denom: u64,
        mut topk_ids: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
        mut delta_gu: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (inter as u32).div_ceil(8);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_amax as *mut _ as *mut c_void,
            &mut w13_outer_denom as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
            &mut delta_gu as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_nvfp4_w13_swiglu_batch,
            (grid_x, m_tokens * 8, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn moe_nvfp4_w2_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut act: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut w2_amax: u64,
        mut w2_outer_denom: u64,
        mut topk_ids: u64,
        mut hidden: i32,
        mut inter: i32,
        mut out_bf16: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (hidden as u32).div_ceil(8);
        let mut p = [
            &mut act as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_amax as *mut _ as *mut c_void,
            &mut w2_outer_denom as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_nvfp4_w2_batch,
            (grid_x, m_tokens, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp8_w13_swiglu_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        x: u64,
        w13_weight: u64,
        w13_scale: u64,
        topk_ids: u64,
        topk_weights: u64,
        hidden: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
        act_out: u64,
    ) -> Result<(), CudaError> {
        self.moe_mxfp8_w13_swiglu_batch_lora(
            stream,
            m_tokens,
            x,
            w13_weight,
            w13_scale,
            topk_ids,
            topk_weights,
            hidden,
            inter,
            gate_cap,
            up_cap,
            act_out,
            0,
        )
    }

    /// [`Self::moe_mxfp8_w13_swiglu_batch`] with optional routed-expert LoRA pre-activation deltas
    /// `delta_gu [slots, 2 inter]` BF16 (gate | up; `0` = none), added before the softcap / sigmoid.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp8_w13_swiglu_batch_lora(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut x: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut topk_ids: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
        mut delta_gu: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (inter as u32).div_ceil(8);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
            &mut delta_gu as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_mxfp8_w13_swiglu_batch,
            (grid_x, m_tokens * 8, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn moe_mxfp8_w2_batch(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut act: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut topk_ids: u64,
        mut hidden: i32,
        mut inter: i32,
        mut out_bf16: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (hidden as u32).div_ceil(8);
        let mut p = [
            &mut act as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.moe_mxfp8_w2_batch,
            (grid_x, m_tokens, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn softcap_mask_batch(
        &self,
        stream: &CudaStream,
        mut logits: u64,
        mut m_tokens: i32,
        mut vocab_size: i32,
        mut unpadded_vocab_size: i32,
        mut softcap: f32,
    ) -> Result<(), CudaError> {
        let total = (m_tokens * vocab_size) as u32;
        let grid = total.div_ceil(256);
        let mut p = [
            &mut logits as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
            &mut unpadded_vocab_size as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
        ];
        launch_raw(self.softcap_mask_batch, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn argmax_rows_f32(
        &self, stream: &CudaStream, m_tokens: u32, logits: u64, vocab_size: i32, out_ids: u64,
    ) -> Result<(), CudaError> {
        self.argmax_rows_strided(stream, m_tokens, logits, vocab_size, vocab_size, out_ids)
    }

    /// Reduce only the sampleable prefix of each padded vocabulary row.
    pub fn argmax_rows_strided(
        &self,
        stream: &CudaStream,
        m_tokens: u32,
        mut logits: u64,
        mut vocab_size: i32,
        mut row_stride: i32,
        mut out_ids: u64,
    ) -> Result<(), CudaError> {
        if m_tokens <= 8 && vocab_size >= 16384 {
            let mut num_parts = 64i32;
            let mut pvals = self.argmax_part_vals.as_device_ptr();
            let mut pidxs = self.argmax_part_idxs.as_device_ptr();
            let mut p1 = [
                &mut logits as *mut _ as *mut c_void,
                &mut vocab_size as *mut _ as *mut c_void,
                &mut row_stride as *mut _ as *mut c_void,
                &mut pvals as *mut _ as *mut c_void,
                &mut pidxs as *mut _ as *mut c_void,
                &mut num_parts as *mut _ as *mut c_void,
            ];
            launch_raw(
                self.argmax_rows_stage1_f32,
                (num_parts as u32, m_tokens, 1),
                (256, 1, 1),
                stream,
                &mut p1,
            )?;
            let mut p2 = [
                &mut pvals as *mut _ as *mut c_void,
                &mut pidxs as *mut _ as *mut c_void,
                &mut num_parts as *mut _ as *mut c_void,
                &mut out_ids as *mut _ as *mut c_void,
            ];
            return launch_raw(
                self.argmax_rows_stage2_f32,
                (m_tokens, 1, 1),
                (64, 1, 1),
                stream,
                &mut p2,
            );
        }
        let mut p = [
            &mut logits as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
            &mut row_stride as *mut _ as *mut c_void,
            &mut out_ids as *mut _ as *mut c_void,
        ];
        launch_raw(self.argmax_rows_f32, (m_tokens, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn f32_to_bf16(
        &self,
        stream: &CudaStream,
        mut src: u64,
        mut n: i32,
        mut dst: u64,
    ) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(256);
        let mut p = [
            &mut src as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
        ];
        launch_raw(self.f32_to_bf16_vec, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn moe_group_experts(
        &self,
        stream: &CudaStream,
        mut topk_ids: u64,
        mut m_tokens: i32,
        mut unique_e: u64,
        mut group_counts: u64,
        mut group_slots: u64,
        mut num_unique: u64,
        mut tok_perm: u64,
        mut unique_counter: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut topk_ids as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut unique_e as *mut _ as *mut c_void,
            &mut group_counts as *mut _ as *mut c_void,
            &mut group_slots as *mut _ as *mut c_void,
            &mut num_unique as *mut _ as *mut c_void,
            &mut tok_perm as *mut _ as *mut c_void,
            &mut unique_counter as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_group_experts_batch, (1, 1, 1), (128, 1, 1), stream, &mut p)
    }

    /// Whether staged (shared-memory) grouped MoE kernels fit for a row of `row_elems` BF16.
    pub fn moe_stage_fits(row_elems: i32) -> bool {
        // Rows must be whole groups of 8 chunks (64 elements) for the bank swizzle.
        row_elems % 64 == 0 && 8 * row_elems as usize * 2 <= DEFAULT_DYN_SMEM_LIMIT
    }

    fn moe_stage_bytes(row_elems: i32) -> Result<u32, CudaError> {
        if !Self::moe_stage_fits(row_elems) {
            return Err(CudaError {
                code: -1,
                name: String::from("SMEM_LIMIT"),
                message: format!("staged MoE row of {row_elems} elements exceeds shared memory"),
                op: "moe_stage_bytes",
            });
        }
        Ok((8 * row_elems as usize * 2) as u32)
    }

    /// Batched-prefill expert grouping into <= 8-slot subgroups, expert-major. Returns
    /// nothing on the host; the group count lands in `num_groups`. Launch the grouped
    /// kernels with `max_groups >= n_experts + m_tokens` (each expert adds at most one
    /// partial subgroup beyond its `count / 8` full ones).
    pub fn moe_group_experts_prefill(
        &self,
        stream: &CudaStream,
        mut topk_ids: u64,
        mut m_tokens: i32,
        mut n_experts: i32,
        mut unique_e: u64,
        mut group_counts: u64,
        mut group_slots: u64,
        mut num_groups: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut topk_ids as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut n_experts as *mut _ as *mut c_void,
            &mut unique_e as *mut _ as *mut c_void,
            &mut group_counts as *mut _ as *mut c_void,
            &mut group_slots as *mut _ as *mut c_void,
            &mut num_groups as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_group_experts_prefill, (1, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// Whether batched prefill uses tensor-core kernels (see `mma_prefill`).
    /// Selects the verify-batch (M <= 8) v2 kernels (persistent grouped MoE, fused
    /// attn_res + RMSNorm) or the v1 kernels; both produce identical bits.
    pub fn set_verify_v2(&self, on: bool) {
        self.verify_v2.store(on, Ordering::Relaxed);
    }

    pub fn verify_v2(&self) -> bool {
        self.verify_v2.load(Ordering::Relaxed)
    }

    pub fn mma_prefill(&self) -> bool {
        self.mma_prefill.load(Ordering::Relaxed)
    }

    pub fn set_mma_prefill(&self, on: bool) {
        self.mma_prefill.store(on, Ordering::Relaxed);
    }

    /// Max MMA MoE work items for an M-token batch: one partial item per expert plus
    /// one per 64 slots.
    pub fn moe_mma_max_work(n_experts: usize, m_tokens: usize) -> usize {
        n_experts + (m_tokens * 8).div_ceil(64)
    }

    /// Dynamic shared memory of a quantized MoE MMA launch with reduction length `k` and
    /// `rows` weight rows per expert, after checking the kernels' shape requirements
    /// (`k % 128 == 0`, `rows % 128 == 0`; MXFP8 also `k <= 4096`).
    fn moe_mma_smem(mxfp8: bool, k: usize, rows: usize, op: &'static str) -> Result<u32, CudaError> {
        if !k.is_multiple_of(128) || !rows.is_multiple_of(128) || (mxfp8 && k > PM_MOE_MXFP8_MAX_K) {
            return Err(CudaError {
                code: -1,
                name: String::from("SHAPE"),
                message: format!("{op} needs k % 128 == 0, rows % 128 == 0 (and k <= {PM_MOE_MXFP8_MAX_K} for MXFP8); got k={k}, rows={rows}"),
                op,
            });
        }
        Ok((if mxfp8 { pm_moe_mxfp8_smem(k) } else { PM_MOE_NVFP4_SMEM }) as u32)
    }

    /// Sorts the batch's (token, k) slots expert-major into <= 64-slot work items.
    pub fn moe_group_experts_mma(
        &self,
        stream: &CudaStream,
        mut topk_ids: u64,
        mut m_tokens: i32,
        mut n_experts: i32,
        mut sorted_slots: u64,
        mut work: u64,
        mut num_work: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut topk_ids as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut n_experts as *mut _ as *mut c_void,
            &mut sorted_slots as *mut _ as *mut c_void,
            &mut work as *mut _ as *mut c_void,
            &mut num_work as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_group_experts_mma, (1, 1, 1), (1024, 1, 1), stream, &mut p)
    }

    /// Tensor-core expert W13 + gated activation for batched prefill. `mxfp8` selects the
    /// MXFP8 weight format (then `w13_amax` / `w13_outer_denom` are unused, pass 0).
    pub fn moe_w13_mma(
        &self,
        stream: &CudaStream,
        mxfp8: bool,
        max_work: u32,
        mut x: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut w13_amax: u64,
        mut w13_outer_denom: u64,
        mut sorted_slots: u64,
        mut work: u64,
        mut num_work: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
    ) -> Result<(), CudaError> {
        let (k, rows) = (hidden as usize, (2 * inter) as usize);
        let smem = Self::moe_mma_smem(mxfp8, k, rows, "moe_w13_mma")?;
        let grid_x = rows as u32 / PM_MOE_ROWS;
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_amax as *mut _ as *mut c_void,
            &mut w13_outer_denom as *mut _ as *mut c_void,
            &mut sorted_slots as *mut _ as *mut c_void,
            &mut work as *mut _ as *mut c_void,
            &mut num_work as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
        ];
        let func = if mxfp8 { self.moe_mxfp8_w13_mma } else { self.moe_nvfp4_w13_mma };
        launch_raw_smem(func, (grid_x, max_work, 1), (256, 1, 1), smem, stream, &mut p)
    }

    /// Tensor-core expert W2 for batched prefill (per-slot partials); see `moe_w13_mma`.
    pub fn moe_w2_mma(
        &self,
        stream: &CudaStream,
        mxfp8: bool,
        max_work: u32,
        mut act: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut w2_amax: u64,
        mut w2_outer_denom: u64,
        mut sorted_slots: u64,
        mut work: u64,
        mut num_work: u64,
        mut hidden: i32,
        mut inter: i32,
        mut part_f32: u64,
    ) -> Result<(), CudaError> {
        let (k, rows) = (inter as usize, hidden as usize);
        let smem = Self::moe_mma_smem(mxfp8, k, rows, "moe_w2_mma")?;
        let grid_x = rows as u32 / PM_MOE_ROWS;
        let mut p = [
            &mut act as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_amax as *mut _ as *mut c_void,
            &mut w2_outer_denom as *mut _ as *mut c_void,
            &mut sorted_slots as *mut _ as *mut c_void,
            &mut work as *mut _ as *mut c_void,
            &mut num_work as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut part_f32 as *mut _ as *mut c_void,
        ];
        let func = if mxfp8 { self.moe_mxfp8_w2_mma } else { self.moe_nvfp4_w2_mma };
        launch_raw_smem(func, (grid_x, max_work, 1), (256, 1, 1), smem, stream, &mut p)
    }

    /// Selects the v2 (default) or v1 shared-KV verify attention kernel; both produce
    /// bit-identical results.
    pub fn set_attn_v2(&self, on: bool) {
        self.attn_v2.store(on, Ordering::Relaxed);
    }

    pub fn native_moe_prefill(&self) -> bool {
        self.native_moe_prefill.load(Ordering::Relaxed)
    }

    pub fn set_native_moe_prefill(&self, on: bool) {
        self.native_moe_prefill.store(on, Ordering::Relaxed);
    }

    /// Per-row NVFP4 "fouroversix_mae" activation quantization: `[rows][k]` BF16 ->
    /// `[rows][k/2]` packed E2M1 + `[rows][k/16]` E4M3 block scales + `[rows]` f32 unit
    /// (row_amax / 1536). `k % 16 == 0`.
    pub fn quantize_nvfp4_fouroversix(
        &self,
        stream: &CudaStream,
        rows: u32,
        mut src: u64,
        mut k: i32,
        mut q_out: u64,
        mut s_out: u64,
        mut unit_out: u64,
    ) -> Result<(), CudaError> {
        if k % 16 != 0 || !src.is_multiple_of(16) || !q_out.is_multiple_of(8) {
            return Err(shape_err("quantize_nvfp4_fouroversix", format!("k={k} must be a multiple of 16 with aligned buffers")));
        }
        if rows == 0 {
            return Ok(());
        }
        let mut p = [
            &mut src as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut s_out as *mut _ as *mut c_void,
            &mut unit_out as *mut _ as *mut c_void,
        ];
        launch_raw(self.quantize_nvfp4_fos, (rows, 1, 1), (128, 1, 1), stream, &mut p)
    }

    /// Per-32-value MXFP8 activation quantization: `[rows][k]` BF16 -> `[rows][k]` E4M3 +
    /// `[rows][k/32]` UE8M0 (smallest power-of-two scale with max |x| / scale <= 448).
    pub fn quantize_mxfp8(
        &self,
        stream: &CudaStream,
        rows: u32,
        mut src: u64,
        mut k: i32,
        mut q_out: u64,
        mut s_out: u64,
    ) -> Result<(), CudaError> {
        if k % 32 != 0 || !src.is_multiple_of(16) || !q_out.is_multiple_of(16) {
            return Err(shape_err("quantize_mxfp8", format!("k={k} must be a multiple of 32 with aligned buffers")));
        }
        if rows == 0 {
            return Ok(());
        }
        let mut p = [
            &mut src as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut s_out as *mut _ as *mut c_void,
        ];
        launch_raw(self.quantize_mxfp8, (rows, 1, 1), (128, 1, 1), stream, &mut p)
    }

    /// Max work items of the native MoE kernels for an M-token batch.
    pub fn moe_native_max_work(n_experts: usize, m_tokens: usize) -> usize {
        n_experts + (m_tokens * 8).div_ceil(NQ_BM)
    }

    /// Sorts the batch's (token, k) slots expert-major into <= 256-slot work items for the
    /// native MoE kernels (`work` holds `moe_native_max_work` int4 items).
    pub fn moe_group_experts_native(
        &self,
        stream: &CudaStream,
        mut topk_ids: u64,
        mut m_tokens: i32,
        mut n_experts: i32,
        mut sorted_slots: u64,
        mut work: u64,
        mut num_work: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut topk_ids as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut n_experts as *mut _ as *mut c_void,
            &mut sorted_slots as *mut _ as *mut c_void,
            &mut work as *mut _ as *mut c_void,
            &mut num_work as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_group_experts_native, (1, 1, 1), (1024, 1, 1), stream, &mut p)
    }

    fn nq_check(mxfp8: bool, k: usize, rows: usize, op: &'static str) -> Result<u32, CudaError> {
        if !k.is_multiple_of(128) || !rows.is_multiple_of(NQ_BN) || k > PM_MOE_MXFP8_MAX_K || (mxfp8 && k > NQ_MXFP8_MAX_K) {
            return Err(shape_err(op, format!("needs k % 128 == 0, rows % 128 == 0, k <= {PM_MOE_MXFP8_MAX_K} ({NQ_MXFP8_MAX_K} for MXFP8); got k={k}, rows={rows}")));
        }
        Ok(nq_smem(mxfp8, k) as u32)
    }

    /// Native block-scaled expert W13 + gated activation for batched prefill, on activations
    /// quantized by `quantize_nvfp4_fouroversix` (NVFP4; `xunit` = its per-token unit) or
    /// `quantize_mxfp8` (`mxfp8`; `xunit`, `w13_amax`, `w13_outer_denom` unused, pass 0).
    /// Work items come from `moe_group_experts_mma`. Writes BF16 `act_out[slot][inter]`.
    pub fn moe_w13_native(
        &self,
        stream: &CudaStream,
        mxfp8: bool,
        max_work: u32,
        mut xq: u64,
        mut xs: u64,
        mut xunit: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut w13_amax: u64,
        mut w13_outer_denom: u64,
        mut sorted_slots: u64,
        mut work: u64,
        mut num_work: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
    ) -> Result<(), CudaError> {
        let (k, rows) = (hidden as usize, (2 * inter) as usize);
        let smem = Self::nq_check(mxfp8, k, rows, "moe_w13_native")?;
        let mut p = [
            &mut xq as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut xunit as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_amax as *mut _ as *mut c_void,
            &mut w13_outer_denom as *mut _ as *mut c_void,
            &mut sorted_slots as *mut _ as *mut c_void,
            &mut work as *mut _ as *mut c_void,
            &mut num_work as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
        ];
        let func = if mxfp8 { self.moe_mxfp8_w13_native } else { self.moe_nvfp4_w13_native };
        launch_raw_smem(func, ((rows / NQ_BN) as u32, max_work, 1), (256, 1, 1), smem, stream, &mut p)
    }

    /// Native block-scaled expert W2 on quantized activations `[slot][inter]`, writing
    /// per-slot BF16 partials `[slot][hidden]` (summed by `moe_w2_reduce_bf16parts`); see
    /// `moe_w13_native`.
    pub fn moe_w2_native(
        &self,
        stream: &CudaStream,
        mxfp8: bool,
        max_work: u32,
        mut aq: u64,
        mut a_s: u64,
        mut aunit: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut w2_amax: u64,
        mut w2_outer_denom: u64,
        mut sorted_slots: u64,
        mut work: u64,
        mut num_work: u64,
        mut hidden: i32,
        mut inter: i32,
        mut part_bf16: u64,
    ) -> Result<(), CudaError> {
        let (k, rows) = (inter as usize, hidden as usize);
        let smem = Self::nq_check(mxfp8, k, rows, "moe_w2_native")?;
        let mut p = [
            &mut aq as *mut _ as *mut c_void,
            &mut a_s as *mut _ as *mut c_void,
            &mut aunit as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_amax as *mut _ as *mut c_void,
            &mut w2_outer_denom as *mut _ as *mut c_void,
            &mut sorted_slots as *mut _ as *mut c_void,
            &mut work as *mut _ as *mut c_void,
            &mut num_work as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut part_bf16 as *mut _ as *mut c_void,
        ];
        let func = if mxfp8 { self.moe_mxfp8_w2_native } else { self.moe_nvfp4_w2_native };
        launch_raw_smem(func, ((rows / NQ_BN) as u32, max_work, 1), (256, 1, 1), smem, stream, &mut p)
    }

    /// `out[t] = bf16(sum_k part[t * 8 + k])` over the native W2's BF16 partials, f32
    /// accumulation in top-k order (deterministic). `hidden % 8 == 0`.
    pub fn moe_w2_reduce_bf16parts(
        &self,
        stream: &CudaStream,
        mut part_bf16: u64,
        m_tokens: u32,
        mut hidden: i32,
        mut out_bf16: u64,
    ) -> Result<(), CudaError> {
        if hidden % 8 != 0 || !part_bf16.is_multiple_of(16) || !out_bf16.is_multiple_of(16) {
            return Err(shape_err("moe_w2_reduce_bf16parts", format!("hidden={hidden} must be a multiple of 8 with 16 B aligned buffers")));
        }
        if m_tokens == 0 {
            return Ok(());
        }
        let mut p = [
            &mut part_bf16 as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_w2_reduce_bf16parts, ((hidden as u32 / 8).div_ceil(128), m_tokens, 1), (128, 1, 1), stream, &mut p)
    }

    /// Tensor-core causal / sliding-window prefill attention (head_dim 128), writing the
    /// normalized output and log-sum-exp like `attention_gqa_flash_splitk` + reduce.
    pub fn attention_prefill_mma(
        &self,
        stream: &CudaStream,
        mut m_tokens: i32,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_bias: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut attn_scale: f32,
        mut out_f32: u64,
        mut lse_f32: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_bias as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut lse_f32 as *mut _ as *mut c_void,
        ];
        let grid = ((m_tokens.max(1) as u32).div_ceil(64), num_q_heads as u32, 1);
        launch_raw_smem(self.attention_prefill_mma, grid, (128, 1, 1), PM_ATTN_SMEM as u32, stream, &mut p)
    }

    /// `attention_prefill_mma` writing its output as BF16 to `out_bf16` [m][heads][128]:
    /// identical to the F32 launch followed by `f32_to_bf16` (same F32 values, same rounding).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_mma_bf16(
        &self,
        stream: &CudaStream,
        mut m_tokens: i32,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_bias: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut attn_scale: f32,
        mut out_bf16: u64,
        mut lse_f32: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_bias as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut lse_f32 as *mut _ as *mut c_void,
        ];
        let grid = ((m_tokens.max(1) as u32).div_ceil(64), num_q_heads as u32, 1);
        launch_raw_smem(self.attention_prefill_mma_bf16, grid, (128, 1, 1), PM_ATTN_SMEM as u32, stream, &mut p)
    }

    /// `attention_prefill_mma` with the relative-position bias computed in-kernel from
    /// `rel_r` [m][heads][16] and the layer's `rel_proj` [16][rel_extent] (bias =
    /// bf16(r . proj[:, d]), as `rel_logits_proj_batch` + the precomputed-bias kernel).
    pub fn attention_prefill_mma_relproj(
        &self,
        stream: &CudaStream,
        mut m_tokens: i32,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_r: u64,
        mut rel_proj: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut attn_scale: f32,
        mut out_f32: u64,
        mut lse_f32: u64,
    ) -> Result<(), CudaError> {
        if rel_extent % 8 != 0 {
            return Err(CudaError {
                code: -1,
                name: String::from("SHAPE"),
                message: format!("attention_prefill_mma_relproj needs rel_extent % 8 == 0 (got {rel_extent})"),
                op: "attention_prefill_mma_relproj",
            });
        }
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_r as *mut _ as *mut c_void,
            &mut rel_proj as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
            &mut lse_f32 as *mut _ as *mut c_void,
        ];
        let grid = ((m_tokens.max(1) as u32).div_ceil(64), num_q_heads as u32, 1);
        launch_raw_smem(self.attention_prefill_mma_relproj, grid, (128, 1, 1), PM_ATTN_SMEM as u32, stream, &mut p)
    }

    /// `attention_prefill_mma_relproj` followed by `gate_sink_batch`, without the F32 intermediates.
    pub fn attention_prefill_mma_relproj_gate(
        &self,
        stream: &CudaStream,
        mut m_tokens: i32,
        mut q: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut rel_r: u64,
        mut rel_proj: u64,
        mut base_pos_ptr: u64,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut rel_extent: i32,
        mut window_size: i32,
        mut kv_cap: i32,
        mut attn_scale: f32,
        mut gate: u64,
        mut sinks: u64,
        mut out_bf16: u64,
    ) -> Result<(), CudaError> {
        if rel_extent % 8 != 0 {
            return Err(CudaError {
                code: -1,
                name: String::from("SHAPE"),
                message: format!("attention_prefill_mma_relproj_gate needs rel_extent % 8 == 0 (got {rel_extent})"),
                op: "attention_prefill_mma_relproj_gate",
            });
        }
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut rel_r as *mut _ as *mut c_void,
            &mut rel_proj as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut rel_extent as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut sinks as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
        ];
        let grid = ((m_tokens.max(1) as u32).div_ceil(64), num_q_heads as u32, 1);
        launch_raw_smem(self.attention_prefill_mma_relproj_gate, grid, (128, 1, 1), PM_ATTN_SMEM as u32, stream, &mut p)
    }

    /// Tensor-core NVFP4 dense GEMM for batched prefill (BF16 out, per-tensor global scale).
    /// Requires `n % 128 == 0` and `k % 32 == 0`.
    pub fn linear_nvfp4_mma_prefill(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut wscale: u64,
        mut gscale: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        if n % 128 != 0 || k % 32 != 0 {
            return Err(CudaError {
                code: -1,
                name: String::from("SHAPE"),
                message: format!("linear_nvfp4_mma_prefill needs n % 128 == 0 and k % 32 == 0 (n={n}, k={k})"),
                op: "linear_nvfp4_mma_prefill",
            });
        }
        let grid = ((m_tokens.max(1) as u32).div_ceil(64), (n as u32) / 128, 1);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut wscale as *mut _ as *mut c_void,
            &mut gscale as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.linear_nvfp4_mma_prefill, grid, (256, 1, 1), stream, &mut p)
    }

    /// Exchanges the contents of two device buffers of `bytes` (a multiple of 16).
    pub fn swap_bytes(&self, stream: &CudaStream, mut a: u64, mut b: u64, bytes: usize) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        if !bytes.is_multiple_of(16) || !a.is_multiple_of(16) || !b.is_multiple_of(16) {
            return Err(CudaError {
                code: -1,
                name: String::from("SWAP_ALIGN"),
                message: format!("swap of {bytes} bytes needs 16-byte size and alignment"),
                op: "swap_bytes",
            });
        }
        let mut n = (bytes / 16) as i64;
        let grid = (n as u64).div_ceil(256) as u32;
        let mut p = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        launch_raw(self.swap_u4, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// `dst[r * dst_stride + i] = src[r * row_elems + i]` for `r < rows`.
    pub fn copy_rows_strided_bf16(
        &self,
        stream: &CudaStream,
        mut src: u64,
        mut dst: u64,
        mut rows: i32,
        mut row_elems: i32,
        mut dst_stride: i32,
    ) -> Result<(), CudaError> {
        let grid = (row_elems as u32).div_ceil(256);
        let mut p = [
            &mut src as *mut _ as *mut c_void,
            &mut dst as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut row_elems as *mut _ as *mut c_void,
            &mut dst_stride as *mut _ as *mut c_void,
        ];
        launch_raw(self.copy_rows_strided_bf16, (grid, rows as u32, 1), (256, 1, 1), stream, &mut p)
    }

    /// Sums the per-slot W2 partials in per-token top-k order and emits BF16.
    pub fn moe_w2_reduce(
        &self,
        stream: &CudaStream,
        part_f32: u64,
        tok_perm: u64,
        m_tokens: i32,
        hidden: i32,
        out_bf16: u64,
    ) -> Result<(), CudaError> {
        let mut part_f32 = part_f32;
        let mut tok_perm = tok_perm;
        let mut m_tokens = m_tokens;
        let mut hidden = hidden;
        let mut out_bf16 = out_bf16;
        let grid = (hidden as u32).div_ceil(256);
        if m_tokens > 8 {
            // Batched prefill: parallel over tokens, identical per-token sums.
            let mut q = [
                &mut part_f32 as *mut _ as *mut c_void,
                &mut m_tokens as *mut _ as *mut c_void,
                &mut hidden as *mut _ as *mut c_void,
                &mut out_bf16 as *mut _ as *mut c_void,
            ];
            return launch_raw(self.moe_w2_reduce_prefill, (grid, m_tokens as u32, 1), (256, 1, 1), stream, &mut q);
        }
        let mut p = [
            &mut part_f32 as *mut _ as *mut c_void,
            &mut tok_perm as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
        ];
        launch_raw(self.moe_w2_reduce, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_w13_grouped(
        &self,
        stream: &CudaStream,
        max_groups: u32,
        stage: bool,
        x: u64,
        w13_weight: u64,
        w13_scale: u64,
        w13_amax: u64,
        w13_outer_denom: u64,
        unique_e: u64,
        group_counts: u64,
        group_slots: u64,
        num_unique: u64,
        topk_weights: u64,
        hidden: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
        act_out: u64,
    ) -> Result<(), CudaError> {
        self.moe_nvfp4_w13_grouped_lora(
            stream,
            max_groups,
            stage,
            x,
            w13_weight,
            w13_scale,
            w13_amax,
            w13_outer_denom,
            unique_e,
            group_counts,
            group_slots,
            num_unique,
            topk_weights,
            hidden,
            inter,
            gate_cap,
            up_cap,
            act_out,
            0,
        )
    }

    /// [`Self::moe_nvfp4_w13_grouped`] with optional routed-expert LoRA pre-activation deltas
    /// `delta_gu [slots, 2 inter]` BF16 (gate | up; `0` = none), added before the softcap / sigmoid.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_nvfp4_w13_grouped_lora(
        &self,
        stream: &CudaStream,
        max_groups: u32,
        stage: bool,
        mut x: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut w13_amax: u64,
        mut w13_outer_denom: u64,
        mut unique_e: u64,
        mut group_counts: u64,
        mut group_slots: u64,
        mut num_unique: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
        mut delta_gu: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (inter as u32).div_ceil(8);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut w13_amax as *mut _ as *mut c_void,
            &mut w13_outer_denom as *mut _ as *mut c_void,
            &mut unique_e as *mut _ as *mut c_void,
            &mut group_counts as *mut _ as *mut c_void,
            &mut group_slots as *mut _ as *mut c_void,
            &mut num_unique as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
            &mut delta_gu as *mut _ as *mut c_void,
        ];
        // `stage`: batched-prefill kernel sharing the group's input rows through
        // shared memory (8 * hidden * 2 bytes); identical results.
        if stage {
            let smem = Self::moe_stage_bytes(hidden)?;
            return launch_raw_smem(self.moe_nvfp4_w13_grouped_prefill, (grid_x, max_groups, 1), (256, 1, 1), smem, stream, &mut p);
        }
        if self.verify_v2() && hidden % 32 == 0 && hidden <= DV_MAX_W13_K {
            // Persistent v2 (bit-identical): walks *num_unique groups, no dead CTAs.
            let grid = self.sm_count * DV_W13_CTAS_PER_SM;
            return launch_raw(self.moe_nvfp4_w13_grouped_v2, (grid, 1, 1), (256, 1, 1), stream, &mut p);
        }
        launch_raw(self.moe_nvfp4_w13_grouped, (grid_x, max_groups, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn moe_nvfp4_w2_grouped(
        &self,
        stream: &CudaStream,
        max_groups: u32,
        stage: bool,
        mut act: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut w2_amax: u64,
        mut w2_outer_denom: u64,
        mut unique_e: u64,
        mut group_counts: u64,
        mut group_slots: u64,
        mut num_unique: u64,
        mut hidden: i32,
        mut inter: i32,
        mut out_f32: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (hidden as u32).div_ceil(16);
        let mut p = [
            &mut act as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut w2_amax as *mut _ as *mut c_void,
            &mut w2_outer_denom as *mut _ as *mut c_void,
            &mut unique_e as *mut _ as *mut c_void,
            &mut group_counts as *mut _ as *mut c_void,
            &mut group_slots as *mut _ as *mut c_void,
            &mut num_unique as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
        ];
        if stage {
            let smem = Self::moe_stage_bytes(inter)?;
            return launch_raw_smem(self.moe_nvfp4_w2_grouped_prefill, (grid_x, max_groups, 1), (128, 1, 1), smem, stream, &mut p);
        }
        if self.verify_v2() && hidden % 4 == 0 && inter % 32 == 0 && inter <= DV_MAX_W2_K {
            let grid = self.sm_count * DV_W2NV_CTAS_PER_SM;
            return launch_raw(self.moe_nvfp4_w2_grouped_v2, (grid, 1, 1), (128, 1, 1), stream, &mut p);
        }
        launch_raw(self.moe_nvfp4_w2_grouped, (grid_x, max_groups, 1), (128, 1, 1), stream, &mut p)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp8_w13_grouped(
        &self,
        stream: &CudaStream,
        max_groups: u32,
        x: u64,
        w13_weight: u64,
        w13_scale: u64,
        unique_e: u64,
        group_counts: u64,
        group_slots: u64,
        num_unique: u64,
        topk_weights: u64,
        hidden: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
        act_out: u64,
    ) -> Result<(), CudaError> {
        self.moe_mxfp8_w13_grouped_lora(
            stream,
            max_groups,
            x,
            w13_weight,
            w13_scale,
            unique_e,
            group_counts,
            group_slots,
            num_unique,
            topk_weights,
            hidden,
            inter,
            gate_cap,
            up_cap,
            act_out,
            0,
        )
    }

    /// [`Self::moe_mxfp8_w13_grouped`] with optional routed-expert LoRA pre-activation deltas
    /// `delta_gu [slots, 2 inter]` BF16 (gate | up; `0` = none), added before the softcap / sigmoid.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mxfp8_w13_grouped_lora(
        &self,
        stream: &CudaStream,
        max_groups: u32,
        mut x: u64,
        mut w13_weight: u64,
        mut w13_scale: u64,
        mut unique_e: u64,
        mut group_counts: u64,
        mut group_slots: u64,
        mut num_unique: u64,
        mut topk_weights: u64,
        mut hidden: i32,
        mut inter: i32,
        mut gate_cap: f32,
        mut up_cap: f32,
        mut act_out: u64,
        mut delta_gu: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (inter as u32).div_ceil(8);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w13_weight as *mut _ as *mut c_void,
            &mut w13_scale as *mut _ as *mut c_void,
            &mut unique_e as *mut _ as *mut c_void,
            &mut group_counts as *mut _ as *mut c_void,
            &mut group_slots as *mut _ as *mut c_void,
            &mut num_unique as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut gate_cap as *mut _ as *mut c_void,
            &mut up_cap as *mut _ as *mut c_void,
            &mut act_out as *mut _ as *mut c_void,
            &mut delta_gu as *mut _ as *mut c_void,
        ];
        if self.verify_v2() && hidden % 32 == 0 && hidden <= DV_MAX_W13_K {
            let grid = self.sm_count * DV_W13_CTAS_PER_SM;
            return launch_raw(self.moe_mxfp8_w13_grouped_v2, (grid, 1, 1), (256, 1, 1), stream, &mut p);
        }
        launch_raw(
            self.moe_mxfp8_w13_grouped,
            (grid_x, max_groups, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn moe_mxfp8_w2_grouped(
        &self,
        stream: &CudaStream,
        max_groups: u32,
        mut act: u64,
        mut w2_weight: u64,
        mut w2_scale: u64,
        mut unique_e: u64,
        mut group_counts: u64,
        mut group_slots: u64,
        mut num_unique: u64,
        mut hidden: i32,
        mut inter: i32,
        mut out_f32: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (hidden as u32).div_ceil(8);
        let mut p = [
            &mut act as *mut _ as *mut c_void,
            &mut w2_weight as *mut _ as *mut c_void,
            &mut w2_scale as *mut _ as *mut c_void,
            &mut unique_e as *mut _ as *mut c_void,
            &mut group_counts as *mut _ as *mut c_void,
            &mut group_slots as *mut _ as *mut c_void,
            &mut num_unique as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut out_f32 as *mut _ as *mut c_void,
        ];
        if self.verify_v2() && hidden % 4 == 0 && inter % 32 == 0 && inter <= DV_MAX_W2_K {
            let grid = self.sm_count * DV_W2MX_CTAS_PER_SM;
            return launch_raw(self.moe_mxfp8_w2_grouped_v2, (grid, 1, 1), (128, 1, 1), stream, &mut p);
        }
        launch_raw(
            self.moe_mxfp8_w2_grouped,
            (grid_x, max_groups, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn bw_read(
        &self,
        stream: &CudaStream,
        src: u64,
        n4: i32,
        sink: u64,
        blocks: u32,
        unroll: bool,
    ) -> Result<(), CudaError> {
        let mut src = src;
        let mut n4 = n4;
        let mut sink = sink;
        let mut p = [
            &mut src as *mut _ as *mut c_void,
            &mut n4 as *mut _ as *mut c_void,
            &mut sink as *mut _ as *mut c_void,
        ];
        let f = if unroll { self.bw_read_u4_unroll } else { self.bw_read_u4 };
        launch_raw(f, (blocks, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// Pads each segment start up to a whole block so no block ever straddles a
    /// segment boundary (a straddling block would drop the next segment's first
    /// rows). Returns the block row stride used for the alignment.
    fn align_segs(segs: &mut GemmSegsDesc, rows_per_block: i32) {
        let mut cur = 0i32;
        for i in 0..segs.count as usize {
            let n = segs.n[i];
            segs.start[i] = cur;
            cur += (n + rows_per_block - 1) / rows_per_block * rows_per_block;
        }
    }

    fn seg_rows_per_block(variant: SegVariant) -> i32 {
        match variant {
            SegVariant::R2U2 => 16,
            SegVariant::R4U2 => 32,
            SegVariant::R1U4 => 8,
        }
    }

    /// Multi-segment BF16 batched GEMM (M = 8). `variant` selects the tile shape.
    pub fn linear_seg_bf16(
        &self,
        stream: &CudaStream,
        mut x0: u64,
        mut x1: u64,
        mut x2: u64,
        mut k: i32,
        mut segs: GemmSegsDesc,
        variant: SegVariant,
    ) -> Result<(), CudaError> {
        if segs.count == 0 {
            return Ok(());
        }
        Self::align_segs(&mut segs, Self::seg_rows_per_block(variant));
        let grid = (segs.total_rows() as u32).div_ceil(Self::seg_rows_per_block(variant) as u32);
        let mut p = [
            &mut x0 as *mut _ as *mut c_void,
            &mut x1 as *mut _ as *mut c_void,
            &mut x2 as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut segs as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_seg_bf16[variant as usize],
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Multi-segment BF16 batched GEMM for `m_tokens` in `4..=8`.
    pub fn linear_seg_bf16_for_m(
        &self,
        stream: &CudaStream,
        m_tokens: usize,
        mut x0: u64,
        mut x1: u64,
        mut x2: u64,
        mut k: i32,
        mut segs: GemmSegsDesc,
    ) -> Result<(), CudaError> {
        if segs.count == 0 {
            return Ok(());
        }
        let idx = m_tokens.saturating_sub(4).min(4);
        Self::align_segs(&mut segs, Self::seg_rows_per_block(SegVariant::R2U2));
        let grid = (segs.total_rows() as u32)
            .div_ceil(Self::seg_rows_per_block(SegVariant::R2U2) as u32);
        let mut p = [
            &mut x0 as *mut _ as *mut c_void,
            &mut x1 as *mut _ as *mut c_void,
            &mut x2 as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut segs as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_seg_bf16_m[idx],
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    /// Multi-segment F32-output batched GEMM (M = 8).
    pub fn linear_seg_f32(
        &self,
        stream: &CudaStream,
        mut x0: u64,
        mut x1: u64,
        mut x2: u64,
        mut k: i32,
        mut segs: GemmSegsDesc,
        variant: SegVariant,
    ) -> Result<(), CudaError> {
        if segs.count == 0 {
            return Ok(());
        }
        Self::align_segs(&mut segs, Self::seg_rows_per_block(variant));
        let grid = (segs.total_rows() as u32).div_ceil(Self::seg_rows_per_block(variant) as u32);
        let mut p = [
            &mut x0 as *mut _ as *mut c_void,
            &mut x1 as *mut _ as *mut c_void,
            &mut x2 as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut segs as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_seg_f32[variant as usize],
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CudaContext, CudaGraphExec, DeviceBuffer};

    #[test]
    fn inkling2_cubin_loads_and_graph_exec_works() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let kernels = InklingKernels::load().unwrap();
        let stream = CudaStream::new_non_blocking().unwrap();

        let mut buf = DeviceBuffer::alloc_managed(4 * 4).unwrap();
        unsafe {
            let s = buf.as_host_slice_mut::<f32>();
            s[0] = 0.0;
            s[1] = 30.0;
            s[2] = -30.0;
            s[3] = 5.0;
        }
        let graph = CudaGraphExec::capture(&stream, || {
            kernels.softcap_mask_f32(&stream, buf.as_device_ptr(), 4, 3, 30.0)
        })
        .unwrap();
        graph.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        unsafe {
            let s = buf.as_host_slice::<f32>();
            assert!((s[0] - 0.0).abs() < 1e-5);
            assert!((s[1] - 30.0 * 1.0f32.tanh()).abs() < 1e-4);
            assert!((s[2] + 30.0 * 1.0f32.tanh()).abs() < 1e-4);
            assert!(s[3].is_infinite() && s[3].is_sign_negative());
        }
    }

    #[test]
    fn gpu_argmax_rows_works() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let kernels = InklingKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();

        let mut logits = DeviceBuffer::alloc_managed(2 * 512 * 4).unwrap();
        let out_ids = DeviceBuffer::alloc_managed(2 * 4).unwrap();
        unsafe {
            let s = logits.as_host_slice_mut::<f32>();
            for v in s.iter_mut() {
                *v = -10.0;
            }
            s[317] = 4.25;
            s[512 + 499] = 9.5;
        }
        kernels
            .argmax_rows_f32(
                &stream,
                2,
                logits.as_device_ptr(),
                512,
                out_ids.as_device_ptr(),
            )
            .unwrap();
        stream.synchronize().unwrap();
        unsafe {
            let ids = out_ids.as_host_slice::<i32>();
            assert_eq!(ids[0], 317);
            assert_eq!(ids[1], 499);
        }
        // The small and two-stage reductions must both honor row padding
        // and choose the first sampleable ID at a tie.
        for width in [511i32, 16401] {
            let stride = width + 1;
            let mut padded = DeviceBuffer::alloc_managed(2 * stride as usize * 4).unwrap();
            unsafe {
                let values = padded.as_host_slice_mut::<f32>();
                values.fill(-1.);
                values[18] = 2.;
                values[19] = 2.;
                values[width as usize] = 20.;
                values[(2 * stride - 2) as usize] = 3.;
                values[(2 * stride - 1) as usize] = 30.;
            }
            kernels.argmax_rows_strided(&stream, 2, padded.as_device_ptr(), width, stride,
                                        out_ids.as_device_ptr()).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(unsafe { out_ids.as_host_slice::<i32>() }, &[18, width - 1]);
        }
    }

    #[test]
    fn tensor_core_mma_batched_gemm_matches_cpu() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let kernels = InklingKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

        let k = 2304usize;
        let n = 152usize;
        let mut w_buf = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
        let mut x_buf = DeviceBuffer::alloc_managed(8 * k * 2).unwrap();
        let out_f32 = DeviceBuffer::alloc_managed(8 * n * 4).unwrap();
        let out_bf16 = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();

        unsafe {
            let ws = w_buf.as_host_slice_mut::<u16>();
            for row in 0..n {
                for col in 0..k {
                    let val = ((row as f32 * 0.13) - (col as f32 * 0.07)).sin() * 0.5;
                    ws[row * k + col] = f32_to_bf16(val);
                }
            }
            let xs = x_buf.as_host_slice_mut::<u16>();
            for t in 0..8 {
                for col in 0..k {
                    let val = ((t as f32 * 0.31) + (col as f32 * 0.11)).cos() * 0.75;
                    xs[t * k + col] = f32_to_bf16(val);
                }
            }
        }

        for m in [1usize, 7, 8] {
            kernels
                .linear_f32_batched_mma(
                    &stream,
                    x_buf.as_device_ptr(),
                    w_buf.as_device_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                    out_f32.as_device_ptr(),
                )
                .unwrap();
            kernels
                .linear_bf16_batched_mma(
                    &stream,
                    x_buf.as_device_ptr(),
                    w_buf.as_device_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                    out_bf16.as_device_ptr(),
                )
                .unwrap();
            stream.synchronize().unwrap();

            unsafe {
                let ws = w_buf.as_host_slice::<u16>();
                let xs = x_buf.as_host_slice::<u16>();
                let gpu_f32 = out_f32.as_host_slice::<f32>();
                let gpu_bf16 = out_bf16.as_host_slice::<u16>();
                for t in 0..m {
                    for row in 0..n {
                        let mut ref_sum = 0.0f32;
                        for col in 0..k {
                            ref_sum += bf16_to_f32(xs[t * k + col]) * bf16_to_f32(ws[row * k + col]);
                        }
                        let diff_f32 = (gpu_f32[t * n + row] - ref_sum).abs();
                        assert!(
                            diff_f32 < 1e-3,
                            "f32 mismatch at m={m}, t={t}, row={row}: gpu={} ref={}",
                            gpu_f32[t * n + row],
                            ref_sum
                        );
                        let diff_bf16 = (bf16_to_f32(gpu_bf16[t * n + row]) - ref_sum).abs();
                        let bf16_tol = ref_sum.abs() * 0.01 + 1e-2;
                        assert!(
                            diff_bf16 <= bf16_tol,
                            "bf16 mismatch at m={m}, t={t}, row={row}: gpu={} ref={}",
                            bf16_to_f32(gpu_bf16[t * n + row]),
                            ref_sum
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn swa_ring_buffer_kv_matches_linear() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let kernels = InklingKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let head_dim = 4usize;
        let kv_cap = 4usize;
        let k_ring = DeviceBuffer::alloc_managed(kv_cap * head_dim * 2).unwrap();
        let v_ring = DeviceBuffer::alloc_managed(kv_cap * head_dim * 2).unwrap();
        let k_lin = DeviceBuffer::alloc_managed(8 * head_dim * 2).unwrap();
        let v_lin = DeviceBuffer::alloc_managed(8 * head_dim * 2).unwrap();
        let mut q = DeviceBuffer::alloc_managed(head_dim * 2).unwrap();
        let mut k_step = DeviceBuffer::alloc_managed(head_dim * 2).unwrap();
        let mut v_step = DeviceBuffer::alloc_managed(head_dim * 2).unwrap();
        let mut rel = DeviceBuffer::alloc_managed(8 * 2).unwrap();
        let mut pos_buf = DeviceBuffer::alloc_managed(4).unwrap();
        let out_ring = DeviceBuffer::alloc_managed(head_dim * 4).unwrap();
        let out_lin = DeviceBuffer::alloc_managed(head_dim * 4).unwrap();
        let lse_ring = DeviceBuffer::alloc_managed(4).unwrap();
        let lse_lin = DeviceBuffer::alloc_managed(4).unwrap();

        unsafe {
            for r in rel.as_host_slice_mut::<u16>() {
                *r = f32_to_bf16(0.0);
            }
            for d in 0..head_dim {
                q.as_host_slice_mut::<u16>()[d] = f32_to_bf16(0.25 * (d as f32 + 1.0));
            }
        }

        for p in 0..6usize {
            unsafe {
                pos_buf.as_host_slice_mut::<i32>()[0] = p as i32;
                for d in 0..head_dim {
                    k_step.as_host_slice_mut::<u16>()[d] =
                        f32_to_bf16(((p * 3 + d) as f32 * 0.2).sin());
                    v_step.as_host_slice_mut::<u16>()[d] =
                        f32_to_bf16(((p * 5 + d) as f32 * 0.3).cos());
                }
            }
            kernels
                .kv_cache_write(
                    &stream,
                    k_step.as_device_ptr(),
                    v_step.as_device_ptr(),
                    k_ring.as_device_ptr(),
                    v_ring.as_device_ptr(),
                    pos_buf.as_device_ptr(),
                    head_dim as i32,
                    kv_cap as i32,
                )
                .unwrap();
            kernels
                .kv_cache_write(
                    &stream,
                    k_step.as_device_ptr(),
                    v_step.as_device_ptr(),
                    k_lin.as_device_ptr(),
                    v_lin.as_device_ptr(),
                    pos_buf.as_device_ptr(),
                    head_dim as i32,
                    8,
                )
                .unwrap();
            stream.synchronize().unwrap();
        }
        kernels
            .attention_gqa(
                &stream,
                q.as_device_ptr(),
                k_ring.as_device_ptr(),
                v_ring.as_device_ptr(),
                rel.as_device_ptr(),
                pos_buf.as_device_ptr(),
                1,
                1,
                head_dim as i32,
                8,
                kv_cap as i32,
                kv_cap as i32,
                0.5,
                out_ring.as_device_ptr(),
                lse_ring.as_device_ptr(),
            )
            .unwrap();
        kernels
            .attention_gqa(
                &stream,
                q.as_device_ptr(),
                k_lin.as_device_ptr(),
                v_lin.as_device_ptr(),
                rel.as_device_ptr(),
                pos_buf.as_device_ptr(),
                1,
                1,
                head_dim as i32,
                8,
                kv_cap as i32,
                8,
                0.5,
                out_lin.as_device_ptr(),
                lse_lin.as_device_ptr(),
            )
            .unwrap();
        stream.synchronize().unwrap();
        unsafe {
            assert_eq!(out_ring.as_host_slice::<f32>(), out_lin.as_host_slice::<f32>());
            assert_eq!(lse_ring.as_host_slice::<f32>(), lse_lin.as_host_slice::<f32>());
        }
    }

    #[test]
    fn flash_splitk_attention_matches_reference() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let kernels = InklingKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let m_tokens = 8usize;
        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let rel_extent = 128usize;
        let num_splits = 12usize;
        let base_pos = 1340usize;
        let attn_scale = (head_dim as f32).powf(-0.5);

        let mut q_buf = DeviceBuffer::alloc_managed(m_tokens * num_q_heads * head_dim * 2).unwrap();
        let mut rel_buf =
            DeviceBuffer::alloc_managed(m_tokens * num_q_heads * rel_extent * 2).unwrap();
        let mut pos_buf = DeviceBuffer::alloc_managed(4).unwrap();
        let out_ref = DeviceBuffer::alloc_managed(m_tokens * num_q_heads * head_dim * 4).unwrap();
        let lse_ref = DeviceBuffer::alloc_managed(m_tokens * num_q_heads * 4).unwrap();
        let out_flash = DeviceBuffer::alloc_managed(m_tokens * num_q_heads * head_dim * 4).unwrap();
        let lse_flash = DeviceBuffer::alloc_managed(m_tokens * num_q_heads * 4).unwrap();
        let part_out =
            DeviceBuffer::alloc_managed(m_tokens * num_q_heads * num_splits * head_dim * 4)
                .unwrap();
        let part_m = DeviceBuffer::alloc_managed(m_tokens * num_q_heads * num_splits * 4).unwrap();
        let part_l = DeviceBuffer::alloc_managed(m_tokens * num_q_heads * num_splits * 4).unwrap();

        unsafe {
            let q_s = q_buf.as_host_slice_mut::<u16>();
            for (i, v) in q_s.iter_mut().enumerate() {
                *v = f32_to_bf16(((i % 97) as f32 - 48.0) * 0.02);
            }
            let r_s = rel_buf.as_host_slice_mut::<u16>();
            for (i, v) in r_s.iter_mut().enumerate() {
                *v = f32_to_bf16(((i % 53) as f32 - 26.0) * 0.01);
            }
            pos_buf.as_host_slice_mut::<i32>()[0] = base_pos as i32;
        }

        for &(window, kv_cap) in &[(1024i32, 1024usize), (-1i32, 2048usize)] {
            let kv_dim = num_kv_heads * head_dim;
            let mut k_cache = DeviceBuffer::alloc_managed(kv_cap * kv_dim * 2).unwrap();
            let mut v_cache = DeviceBuffer::alloc_managed(kv_cap * kv_dim * 2).unwrap();
            unsafe {
                let ks = k_cache.as_host_slice_mut::<u16>();
                let vs = v_cache.as_host_slice_mut::<u16>();
                for i in 0..(kv_cap * kv_dim) {
                    ks[i] = f32_to_bf16((((i * 7 + 3) % 101) as f32 - 50.0) * 0.02);
                    vs[i] = f32_to_bf16((((i * 11 + 5) % 89) as f32 - 44.0) * 0.02);
                }
            }
            kernels
                .attention_gqa_batch(
                    &stream,
                    m_tokens as u32,
                    q_buf.as_device_ptr(),
                    k_cache.as_device_ptr(),
                    v_cache.as_device_ptr(),
                    rel_buf.as_device_ptr(),
                    pos_buf.as_device_ptr(),
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    rel_extent as i32,
                    window,
                    kv_cap as i32,
                    attn_scale,
                    out_ref.as_device_ptr(),
                    lse_ref.as_device_ptr(),
                )
                .unwrap();
            kernels
                .attention_gqa_flash_splitk(
                    &stream,
                    m_tokens as i32,
                    q_buf.as_device_ptr(),
                    k_cache.as_device_ptr(),
                    v_cache.as_device_ptr(),
                    rel_buf.as_device_ptr(),
                    pos_buf.as_device_ptr(),
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    rel_extent as i32,
                    window,
                    kv_cap as i32,
                    num_splits as i32,
                    attn_scale,
                    part_out.as_device_ptr(),
                    part_m.as_device_ptr(),
                    part_l.as_device_ptr(),
                )
                .unwrap();
            kernels
                .attention_gqa_splitk_reduce(
                    &stream,
                    m_tokens as u32,
                    part_out.as_device_ptr(),
                    part_m.as_device_ptr(),
                    part_l.as_device_ptr(),
                    num_q_heads as i32,
                    num_splits as i32,
                    out_flash.as_device_ptr(),
                    lse_flash.as_device_ptr(),
                )
                .unwrap();
            stream.synchronize().unwrap();

            unsafe {
                let ref_o = out_ref.as_host_slice::<f32>();
                let fl_o = out_flash.as_host_slice::<f32>();
                let mut max_o = 0.0f32;
                for i in 0..ref_o.len() {
                    max_o = max_o.max((ref_o[i] - fl_o[i]).abs());
                }
                let ref_l = lse_ref.as_host_slice::<f32>();
                let fl_l = lse_flash.as_host_slice::<f32>();
                let mut max_l = 0.0f32;
                for i in 0..ref_l.len() {
                    max_l = max_l.max((ref_l[i] - fl_l[i]).abs());
                }
                assert!(
                    max_o < 1e-4 && max_l < 1e-4,
                    "window={window} max_o={max_o} max_l={max_l}"
                );
            }
        }
    }
}
