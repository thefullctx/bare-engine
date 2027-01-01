//! NemoChonk-Nano kernels (`kernels/nemochonk.cu`): wide residual, BF16 linears, the Gated
//! DeltaProduct and sparse multi-query attention mixers, the MXFP4 MoE, and the MTP drafter's
//! extras.
//!
//! Buffers are raw device addresses (`u64`); `0` stands for an omitted optional buffer. Strides
//! (`ld*`) count elements. `rows` is the number of tokens in a launch. Position-dependent
//! kernels read the position of their first token from the device (`pos`, `*const i32`), so one
//! captured CUDA graph works at every position covered by its indexer grid.
//!
//! `[..]` shapes are BF16 unless they say otherwise. Norm weights, convolution taps, gate
//! logits and router biases are FP32.

use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const NEMOCHONK_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemochonk.cubin"));

/// Most residual streams [`NemoChonkKernels::wide_write_read`] handles.
pub const MAX_STREAMS: usize = 4;
/// Most experts the router and the pair sort handle.
pub const MAX_EXPERTS: usize = 1024;
/// Most indexer heads, and the widest indexer head.
pub const MAX_INDEX_HEADS: usize = 4;
pub const MAX_INDEX_DIM: usize = 128;
/// Widest attention head.
pub const MAX_HEAD_DIM: usize = 256;
/// Largest `[value, key]` recurrent state of one Gated DeltaProduct head.
pub const MAX_GDP_V_DIM: usize = 64;
pub const MAX_GDP_K_DIM: usize = 128;
/// Causal convolution width.
pub const GDP_CONV: usize = 4;
/// Row counts up to this one run on the scalar kernels, whose results do not depend on the row
/// count. Larger ones run on tensor cores.
pub const GEMV_ROWS: usize = 8;
/// Bytes of [`NemoChonkKernels::argmax`]'s scratch, which must start zeroed.
pub const ARGMAX_SCRATCH_BYTES: usize = 16;
/// Bytes per row written by [`NemoChonkKernels::row_nll_top1`].
pub const ROW_NLL_BYTES: usize = 16;

/// Output of one row of [`NemoChonkKernels::row_nll_top1`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowNllTop1 {
    pub nll: f32,
    pub top1_id: u32,
    pub max_logit: f32,
    pub target_logit: f32,
}
/// Entries of [`NemoChonkKernels::topk16_mapped`]'s output, and its bytes.
pub const TOPK16: usize = 16;
pub const TOPK16_OUT_BYTES: usize = TOPK16 * 8;
/// Most logits [`NemoChonkKernels::topk16_mapped`] takes.
pub const TOPK16_MAX_LOGITS: usize = TOPK16_MAX_BLOCKS * TOPK16_CHUNK;
/// Bytes of its scratch, which need not be initialized: 16 u64 keys per block of stage 1.
pub const TOPK16_SCRATCH_BYTES: usize = TOPK16_MAX_BLOCKS * TOPK16 * 8;
/// Bytes of [`DraftSampler::to_bytes`].
pub const DRAFT_SAMPLER_BYTES: usize = 24;
/// Most survivors [`NemoChonkKernels::survivors`] reports per row; more overflow.
pub const MAX_SURVIVORS: usize = 256;
/// Largest `k` of [`SurvivorRule::TopK`].
pub const MAX_SURVIVOR_TOPK: usize = 64;
/// Most logits per row it takes.
pub const MAX_SURVIVOR_LOGITS: usize = SURVIVOR_BLOCKS * TOPK16_CHUNK;
/// Bytes of its output per row, and of its scratch, which need not be initialized.
pub const SURVIVOR_ROW_BYTES: usize = 8 + MAX_SURVIVORS * 8;
pub const SURVIVOR_ROW_SCRATCH_BYTES: usize = SURVIVOR_BLOCKS * MAX_SURVIVOR_TOPK * 8;
/// Bytes of [`MoeJobs::jobs`] per job.
pub const MOE_JOB_BYTES: usize = 16;
pub const MAX_NZ_MASK_WORDS: usize = 8;

/// `u32` words needed for one pair's 32-column nonzero activation bitmask.
pub const fn moe_nz_mask_words(hidden: usize) -> usize {
    hidden.div_ceil(1024)
}

/// Most pairs per job of the scalar expert kernels, and of the tensor-core ones.
const MOE_JOB_PAIRS: usize = 8;
const MOE_PREFILL_JOB_PAIRS: usize = 64;
/// Tokens per chunk of the tensor-core recurrence, and its dynamic shared memory
/// (`NC_GDP_CHUNK_SMEM` in `nemochonk_gdp.cuh`), which is past the 48 KiB default limit.
const GDP_CHUNK_ROWS: usize = 16;
const GDP_CHUNK_SMEM: usize = 72_448;
/// State rows of one recurrence block.
const GDP_BLOCK_V: usize = 32;
/// Logits per block of the top 16's stage 1, and the most blocks its stage 2 merges
/// (`NC_TOPK16_*` in `nemochonk_mtp.cuh`).
const TOPK16_CHUNK: usize = 4096;
const TOPK16_MAX_BLOCKS: usize = 256;
/// Most blocks per row of the survivor kernels (`NC_SURVIVOR_BLOCKS`).
const SURVIVOR_BLOCKS: usize = 64;
/// Columns that share a scale in the Q4 LM head.
const Q4_GROUP: usize = 32;
/// Columns that share a UE8M0 scale in an MXFP8 matrix.
const MX_BLOCK: usize = 32;
/// Rows (or pairs per job) that each size of the decode kernels handles.
const ROW_SIZES: [usize; 3] = [1, 4, 8];
/// SMs of a GB10.
const SMS: usize = 48;
const INDEX_BLOCK_KEYS: usize = 512;
/// Fewest rows that BARE FAST scores the indexer on tensor cores for, and the rows and keys of one block there.
pub const INDEX_TC_MIN_ROWS: usize = 16;
const INDEX_TC_BLOCK_ROWS: usize = 64;
const INDEX_TC_BLOCK_KEYS: usize = 1024;
const FP8_GROUP: usize = 128;

/// Bytes of one FP8 KV row: `[K e4m3 | V e4m3 | K scales f32 | V scales f32]`, with one scale
/// per 128 channels.
pub const fn fp8_kv_row_bytes(head_dim: usize) -> usize {
    2 * head_dim + 8 * head_dim.div_ceil(FP8_GROUP)
}

/// Bytes of one FP8 indexer row: `[K e4m3 | scale f32]`.
pub const fn indexer_row_bytes(index_dim: usize) -> usize {
    index_dim + 4
}

/// Number of `u32` block-max entries per row for `indexer_score_topk_fast`.
pub const fn indexer_block_max_cols(ld_scores: usize) -> usize {
    ld_scores.div_ceil(INDEX_TC_BLOCK_KEYS)
}

/// Bytes of a Q4 LM head's `(packed, scales)`: a nibble per weight, and a BF16 scale per 32.
pub const fn q4_head_bytes(vocab: usize, dim: usize) -> (usize, usize) {
    (vocab * (dim / 2), vocab * (dim / Q4_GROUP) * 2)
}

/// Most jobs [`NemoChonkKernels::moe_align`] can produce, whatever the job size.
pub fn max_moe_jobs(pairs: usize, experts: usize) -> usize {
    pairs.min(experts + pairs / MOE_JOB_PAIRS)
}

/// What a linear stores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DenseOut {
    Bf16,
    /// Unrounded FP32.
    F32,
    /// `clamped_relu2` of the BF16 result, with this clamp scale.
    ClampedRelu2(f32),
}

impl DenseOut {
    /// The kernels' `mode` and `clamp` parameters.
    fn args(self) -> (i32, f32) {
        match self {
            Self::Bf16 => (0, 0.0),
            Self::F32 => (1, 0.0),
            Self::ClampedRelu2(scale) => (2, scale),
        }
    }
}

/// A residual write: `update + extra` (`[rows, dim]`, `extra` may be 0).
#[derive(Clone, Copy, Debug)]
pub struct WideWrite {
    pub update: u64,
    pub extra: u64,
    /// `[streams]` FP32.
    pub write_logit: u64,
    pub retention_logit: u64,
    pub max_forget: f32,
}

/// An RMS-normalized residual read into `out` (`[rows, dim]`).
#[derive(Clone, Copy, Debug)]
pub struct WideRead {
    /// `[streams]` FP32.
    pub read_logit: u64,
    /// `[dim]` FP32.
    pub norm: u64,
    pub out: u64,
}

/// Gated DeltaProduct head layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpShape {
    pub heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub householder: usize,
}

impl GdpShape {
    /// Convolved channels: `q [heads, k_dim] | k [heads, H, k_dim] | v [heads, H, v_dim]`.
    pub fn conv_dim(&self) -> usize {
        self.heads * (self.k_dim + self.householder * (self.k_dim + self.v_dim))
    }

    pub fn out_dim(&self) -> usize {
        self.heads * self.v_dim
    }
}

/// Inputs of [`NemoChonkKernels::gdp_recurrence`].
#[derive(Clone, Copy, Debug)]
pub struct GdpIn {
    /// Convolution output, `[rows, ld_qkv]`.
    pub qkv: u64,
    pub ld_qkv: usize,
    /// Projected `decay [heads]` and `beta [heads, H]` of row 0; rows are `ld_gates` apart.
    pub decay: u64,
    pub beta: u64,
    pub ld_gates: usize,
    /// `[heads]` FP32.
    pub a_log: u64,
    pub dt_bias: u64,
}

/// Indexer inputs of [`NemoChonkKernels::indexer_score_topk`].
#[derive(Clone, Copy, Debug)]
pub struct IndexerQuery {
    /// `[rows, ld_q]`, the first `heads * dim` of each row.
    pub q: u64,
    pub ld_q: usize,
    /// `[rows, ld_w]`, the first `heads` of each row.
    pub weights: u64,
    pub ld_w: usize,
    /// FP8 indexer cache.
    pub keys: u64,
    pub heads: usize,
    pub dim: usize,
    /// First of these rows within the chunk that starts at `pos`.
    pub row0: usize,
    /// BARE FAST: score enough rows on tensor cores, which add in another order. Otherwise
    /// every row count runs the scalar kernel.
    pub fast_indexer: bool,
}

/// Inputs of the attention kernels.
#[derive(Clone, Copy, Debug)]
pub struct MqaIn {
    /// `[rows, ld_q]`, the first `heads * head_dim` of each row.
    pub q: u64,
    pub ld_q: usize,
    /// KV cache in the kernel's format.
    pub cache: u64,
    /// `[rows, topk]` i32. Read only by rows with more than `topk` visible positions.
    pub selected: u64,
    pub topk: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// One MXFP4 matrix of every expert, contiguous.
#[derive(Clone, Copy, Debug)]
pub struct MxExperts {
    /// `[experts, rows, cols / 2]` E2M1 nibbles.
    pub packed: u64,
    /// `[experts, rows, cols / 32]` UE8M0.
    pub scales: u64,
}

/// Routed pairs sorted by expert, written by [`NemoChonkKernels::moe_align`].
#[derive(Clone, Copy, Debug)]
pub struct MoeJobs {
    /// `[pairs]` i32.
    pub order: u64,
    /// `[max_moe_jobs]` records of [`MOE_JOB_BYTES`].
    pub jobs: u64,
    /// One i32.
    pub n_jobs: u64,
}

/// Routed expert dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeShape {
    pub experts: usize,
    pub topk: usize,
    pub latent: usize,
    pub hidden: usize,
}

/// Whether passes of `rows` tokens run their experts on tensor cores. The pair sort and both
/// expert matrices must agree on it, because it sets the job size.
fn moe_on_tensor_cores(rows: usize, shape: MoeShape) -> bool {
    rows > GEMV_ROWS && shape.latent.is_multiple_of(32) && shape.hidden.is_multiple_of(32)
}

/// How an expert matrix runs every pair of a pass.
struct MoeLaunch {
    /// Index into [`ROW_SIZES`], or `None` for the tensor-core kernel.
    size: Option<usize>,
    grid_jobs: u32,
    jobs: MoeJobs,
}

impl MoeLaunch {
    /// A token never picks an expert twice, so a job has at most `rows` pairs. `tensor_cores`
    /// tells how `jobs` were sorted.
    fn new(jobs: Option<MoeJobs>, rows: usize, shape: MoeShape, tensor_cores: bool) -> Self {
        let pairs = rows * shape.topk;
        match jobs {
            Some(jobs) if tensor_cores => Self {
                size: None,
                grid_jobs: pairs.min(shape.experts + pairs / MOE_PREFILL_JOB_PAIRS) as u32,
                jobs,
            },
            Some(jobs) => Self {
                // The one-pair kernel does not read jobs.
                size: Some(row_size(rows.max(2))),
                grid_jobs: max_moe_jobs(pairs, shape.experts) as u32,
                jobs,
            },
            None => Self {
                size: Some(0),
                grid_jobs: pairs as u32,
                jobs: MoeJobs {
                    order: 0,
                    jobs: 0,
                    n_jobs: 0,
                },
            },
        }
    }

    /// The kernel and its grid for a matrix of `n` rows.
    fn kernel(
        &self,
        scalar: &[*mut c_void; 3],
        tensor_cores: *mut c_void,
        n: usize,
    ) -> (*mut c_void, (u32, u32)) {
        match self.size {
            Some(size) => (scalar[size], (blocks(n, 32), self.grid_jobs)),
            None => (tensor_cores, (blocks(n, 64), self.grid_jobs)),
        }
    }
}

/// Whether the indexer scores `rows` rows on tensor cores, which only BARE FAST may. Fewer rows
/// stay on the scalar kernel, whose results do not depend on the row count.
fn indexer_on_tensor_cores(rows: usize, query: &IndexerQuery) -> bool {
    query.fast_indexer
        && rows >= INDEX_TC_MIN_ROWS
        && (query.heads, query.dim) == (4, 128)
        && query.keys.is_multiple_of(16)
}

/// Grid of the indexer's scoring kernel.
fn indexer_grid(rows: usize, max_keys: usize, tensor_cores: bool) -> (u32, u32) {
    if tensor_cores {
        let keys = blocks(max_keys, INDEX_TC_BLOCK_KEYS);
        (keys, blocks(rows, INDEX_TC_BLOCK_ROWS))
    } else {
        (blocks(max_keys, INDEX_BLOCK_KEYS), rows as u32)
    }
}

/// Whether the chunkwise recurrence can run `rows` tokens.
fn gdp_in_chunks(rows: usize, snap: u64, shape: GdpShape) -> bool {
    snap == 0
        && rows >= GDP_CHUNK_ROWS
        && shape.k_dim == 128
        && shape.v_dim.is_multiple_of(GDP_BLOCK_V)
        && (1..=4).contains(&shape.householder)
}

#[derive(Clone, Copy)]
enum Arg {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

impl Arg {
    fn ptr(&mut self) -> *mut c_void {
        match self {
            Arg::P(v) => v as *mut u64 as *mut c_void,
            Arg::I(v) => v as *mut i32 as *mut c_void,
            Arg::L(v) => v as *mut i64 as *mut c_void,
            Arg::F(v) => v as *mut f32 as *mut c_void,
        }
    }
}

fn int(v: usize) -> Arg {
    Arg::I(v as i32)
}

fn long(v: usize) -> Arg {
    Arg::L(v as i64)
}

fn blocks(n: usize, per_block: usize) -> u32 {
    n.div_ceil(per_block) as u32
}

/// Which of [`ROW_SIZES`] runs `rows` rows: the smallest that fits, or the largest.
fn row_size(rows: usize) -> usize {
    let last = ROW_SIZES.len() - 1;
    ROW_SIZES.iter().position(|&n| rows <= n).unwrap_or(last)
}

/// Threads per GEMV block for `n` weight rows, of which a warp takes 4: the most that still give
/// every SM two blocks, so that short matrices do not leave SMs idle.
fn gemv_block(n: usize) -> usize {
    let fills = |threads: &usize| n.div_ceil(threads / 8) >= 2 * SMS;
    [256, 128].into_iter().find(fills).unwrap_or(64)
}

/// How a linear of `rows` rows runs: the index into [`ROW_SIZES`] of its GEMV, or `None` for the
/// tensor-core GEMM, then the grid and the threads per block.
fn dense_launch(rows: usize, n: usize, k: usize) -> (Option<usize>, (u32, u32), usize) {
    if rows > GEMV_ROWS && k.is_multiple_of(32) {
        return (None, (blocks(n, 128), blocks(rows, 64)), 256);
    }
    let (size, block) = (row_size(rows), gemv_block(n));
    let grid = (blocks(n, block / 8), blocks(rows, ROW_SIZES[size]));
    (Some(size), grid, block)
}

fn check_mxfp8_columns(what: &str, k: usize) -> Result<(), CudaError> {
    ensure(k.is_multiple_of(MX_BLOCK), || {
        format!("{what}: {k} columns are not a multiple of {MX_BLOCK}")
    })
}

fn check_topk16(n: usize) -> Result<(), CudaError> {
    ensure((1..=TOPK16_MAX_LOGITS).contains(&n), || {
        format!("topk16_mapped: {n} logits, not 1..={TOPK16_MAX_LOGITS}")
    })
}

fn check_survivors(n: usize, rule: SurvivorRule) -> Result<(), CudaError> {
    ensure((1..=MAX_SURVIVOR_LOGITS).contains(&n), || {
        format!("survivors: {n} logits, not 1..={MAX_SURVIVOR_LOGITS}")
    })?;
    match rule {
        SurvivorRule::TopK(k) => ensure((1..=MAX_SURVIVOR_TOPK).contains(&k), || {
            format!("survivors: top {k} is outside 1..={MAX_SURVIVOR_TOPK}")
        }),
        SurvivorRule::Near(span) => ensure(span.is_finite() && span >= 0.0, || {
            format!("survivors: span {span} is not finite and positive")
        }),
    }
}

/// Sampling parameters of a drafted chain, which the device reads at launch
/// (`NcDraftSampler` in `nemochonk_mtp.cuh`). All are finite, and `min_p` is at most 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftSampler {
    /// State of the SplitMix64 generator of the chain. Step `i` draws with its output `i`.
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    /// 0 keeps all.
    pub top_k: usize,
}

impl DraftSampler {
    pub fn to_bytes(&self) -> [u8; DRAFT_SAMPLER_BYTES] {
        let top_k = self.top_k.min(TOPK16) as i32;
        let mut bytes = [0; DRAFT_SAMPLER_BYTES];
        bytes[..8].copy_from_slice(&self.seed.to_le_bytes());
        for (at, word) in bytes[8..].as_chunks_mut::<4>().0.iter_mut().zip([
            self.temperature.to_le_bytes(),
            self.top_p.to_le_bytes(),
            self.min_p.to_le_bytes(),
            top_k.to_le_bytes(),
        ]) {
            *at = word;
        }
        bytes
    }
}

/// Which logits of a row [`NemoChonkKernels::survivors`] reports.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurvivorRule {
    /// Exactly the `k` largest, the lowest tokens among equals. NaN ranks and reads as `-inf`.
    /// Never overflows.
    TopK(usize),
    /// All that are at most this much below the largest finite one, and `+inf`.
    Near(f32),
}

/// The `(token, logit)` pairs of each row that [`NemoChonkKernels::survivors`] wrote, by token.
/// `None` for a row with more than [`MAX_SURVIVORS`].
pub fn read_survivors(bytes: &[u8]) -> Vec<Option<Vec<(u32, f32)>>> {
    let word = |b: &[u8; 4]| u32::from_le_bytes(*b);
    let row = |row: &[u8; SURVIVOR_ROW_BYTES]| {
        let words = row.as_chunks::<4>().0;
        let count = word(&words[0]) as usize;
        let entries = words[2..].as_chunks::<2>().0.get(..count)?.iter();
        let mut entries: Vec<(u32, f32)> = entries
            .map(|[id, logit]| (word(id), f32::from_bits(word(logit))))
            .collect();
        entries.sort_unstable_by_key(|e| e.0);
        Some(entries)
    };
    bytes.as_chunks().0.iter().map(row).collect()
}

fn check_q4_head(what: &str, vocab: usize, dim: usize) -> Result<(), CudaError> {
    ensure(vocab > 0 && dim > 0 && dim.is_multiple_of(Q4_GROUP), || {
        format!("{what}: needs a vocabulary ({vocab}) and a dim ({dim}) in steps of {Q4_GROUP}")
    })
}

fn ensure(ok: bool, what: impl FnOnce() -> String) -> Result<(), CudaError> {
    if ok {
        return Ok(());
    }
    Err(CudaError {
        code: -1,
        name: String::from("InvalidArgument"),
        message: what(),
        op: "nemochonk_kernels",
    })
}

pub struct NemoChonkKernels {
    wide_init: *mut c_void,
    wide_write_read: *mut c_void,
    rmsnorm: *mut c_void,
    layernorm: *mut c_void,
    clamped_relu2: *mut c_void,
    gemv: [*mut c_void; 3],
    gemm: *mut c_void,
    mxfp8_gemv: [*mut c_void; 3],
    mxfp8_gemm: *mut c_void,
    quantize_mxfp8_scaled: *mut c_void,
    quantize_mxfp8_dynamic: *mut c_void,
    quantize_act_mxfp8: *mut c_void,
    mxfp8_gemm_w8a8: *mut c_void,
    argmax: *mut c_void,
    row_nll_top1: *mut c_void,
    topk16: [*mut c_void; 2],
    gdp_conv: *mut c_void,
    gdp_conv_snap: *mut c_void,
    gdp_recurrence: *mut c_void,
    gdp_recurrence_snap: *mut c_void,
    gdp_recurrence_chunk: *mut c_void,
    gdp_gated_norm: *mut c_void,
    kv_write_fp8: *mut c_void,
    kv_write_bf16: *mut c_void,
    indexer_k_write: *mut c_void,
    indexer_score: *mut c_void,
    indexer_score_tc: *mut c_void,
    indexer_score_tc_fast: *mut c_void,
    indexer_topk: *mut c_void,
    indexer_topk_fast: *mut c_void,
    attn_fp8: *mut c_void,
    attn_fp8_tc: *mut c_void,
    attn_fp8_tc_fast: *mut c_void,
    attn_bf16: *mut c_void,
    attn_bf16_tc: *mut c_void,
    attn_bf16_tc_fast: *mut c_void,
    router: *mut c_void,
    moe_align: *mut c_void,
    moe_align_n: *mut c_void,
    moe_w1: [*mut c_void; 3],
    moe_w1_tc: *mut c_void,
    moe_w1_w4a4: *mut c_void,
    moe_w2: [*mut c_void; 3],
    moe_w2_tc: *mut c_void,
    moe_w2_w4a4: *mut c_void,
    repack_moe_w2_k32: *mut c_void,
    moe_nz_mask: *mut c_void,
    moe_w2_k32: [*mut c_void; 3],
    moe_w2_tc_k32: *mut c_void,
    moe_w2_w4a4_k32: *mut c_void,
    quantize_act_mxfp4: *mut c_void,
    moe_reduce: *mut c_void,
    mtp_concat_norm: *mut c_void,
    mtp_single_add: *mut c_void,
    lm_head_shortlist: *mut c_void,
    quantize_lm_head_q4: *mut c_void,
    lm_head_q4: *mut c_void,
    mtp_sample: *mut c_void,
    survivors_topk: [*mut c_void; 2],
    survivors_near: [*mut c_void; 2],
    _module: CudaModule,
}

// SAFETY: the function handles come from the owned module (`Send + Sync`), are never changed
// after `load`, and stay valid until the module unloads on drop. The driver allows launching a
// function from several threads.
unsafe impl Send for NemoChonkKernels {}
unsafe impl Sync for NemoChonkKernels {}

impl NemoChonkKernels {
    /// Loads the cubin into the current context.
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(NEMOCHONK_CUBIN)?;
        let get = |name: &str| {
            module
                .function(&format!("nemochonk_{name}"))
                .map(|f| f.raw())
        };
        let sizes = |name: &str| -> Result<[*mut c_void; 3], CudaError> {
            let [a, b, c] = ROW_SIZES.map(|rows| get(&format!("{name}_r{rows}")));
            Ok([a?, b?, c?])
        };
        let gdp_recurrence_chunk = get("gdp_recurrence_chunk_f32")?;
        let op = "cuFuncSetAttribute(nemochonk_gdp_recurrence_chunk_f32)";
        crate::kernels::set_max_dyn_smem(gdp_recurrence_chunk, GDP_CHUNK_SMEM, op)?;
        Ok(Self {
            wide_init: get("wide_init_bf16")?,
            wide_write_read: get("wide_write_read_rmsnorm_bf16")?,
            rmsnorm: get("rmsnorm_bf16")?,
            layernorm: get("layernorm_bf16")?,
            clamped_relu2: get("clamped_relu2_bf16")?,
            gemv: sizes("dense_gemv")?,
            gemm: get("dense_gemm_mma")?,
            mxfp8_gemv: sizes("mxfp8_gemv")?,
            mxfp8_gemm: get("mxfp8_gemm_mma")?,
            quantize_mxfp8_scaled: get("quantize_bf16_to_mxfp8_scaled")?,
            quantize_mxfp8_dynamic: get("quantize_bf16_to_mxfp8_dynamic")?,
            quantize_act_mxfp8: get("quantize_act_mxfp8_bf16")?,
            mxfp8_gemm_w8a8: get("mxfp8_gemm_w8a8_mma")?,
            argmax: get("argmax_f32")?,
            row_nll_top1: get("row_nll_top1_f32")?,
            topk16: [get("topk16_mapped_stage1")?, get("topk16_mapped_stage2")?],
            gdp_conv: get("gdp_conv1d_silu_bf16")?,
            gdp_conv_snap: get("gdp_conv1d_silu_snap_bf16")?,
            gdp_recurrence: get("gdp_recurrence_f32")?,
            gdp_recurrence_snap: get("gdp_recurrence_snap_f32")?,
            gdp_recurrence_chunk,
            gdp_gated_norm: get("gdp_gated_rmsnorm_bf16")?,
            kv_write_fp8: get("dsa_kv_write_fp8")?,
            kv_write_bf16: get("dsa_kv_write_bf16")?,
            indexer_k_write: get("indexer_k_write_fp8")?,
            indexer_score: get("indexer_score")?,
            indexer_score_tc: get("indexer_score_tc")?,
            indexer_score_tc_fast: get("indexer_score_tc_fast")?,
            indexer_topk: get("indexer_topk")?,
            indexer_topk_fast: get("indexer_topk_fast")?,
            attn_fp8: get("dsa_mqa_attn_fp8")?,
            attn_fp8_tc: get("dsa_mqa_attn_fp8_tc")?,
            attn_fp8_tc_fast: get("dsa_mqa_attn_fp8_tc_fast")?,
            attn_bf16: get("dsa_mqa_attn_bf16")?,
            attn_bf16_tc: get("dsa_mqa_attn_bf16_tc")?,
            attn_bf16_tc_fast: get("dsa_mqa_attn_bf16_tc_fast")?,
            router: get("router_topk_sigmoid_bias")?,
            moe_align: get("moe_align")?,
            moe_align_n: get("moe_align_n")?,
            moe_w1: sizes("mxfp4_moe_w1_act")?,
            moe_w1_tc: get("mxfp4_moe_w1_act_tc")?,
            moe_w1_w4a4: get("mxfp4_moe_w1_act_w4a4_tc")?,
            moe_w2: sizes("mxfp4_moe_w2")?,
            moe_w2_tc: get("mxfp4_moe_w2_tc")?,
            moe_w2_w4a4: get("mxfp4_moe_w2_w4a4_tc")?,
            repack_moe_w2_k32: get("repack_moe_w2_k32")?,
            moe_nz_mask: get("moe_nz_mask")?,
            moe_w2_k32: sizes("mxfp4_moe_w2_k32")?,
            moe_w2_tc_k32: get("mxfp4_moe_w2_tc_k32")?,
            moe_w2_w4a4_k32: get("mxfp4_moe_w2_w4a4_tc_k32")?,
            quantize_act_mxfp4: get("quantize_act_mxfp4_bf16")?,
            moe_reduce: get("moe_reduce_bf16")?,
            mtp_concat_norm: get("mtp_concat_norm_bf16")?,
            mtp_single_add: get("mtp_single_add_rmsnorm_bf16")?,
            lm_head_shortlist: get("lm_head_shortlist_f32")?,
            quantize_lm_head_q4: get("quantize_lm_head_q4")?,
            lm_head_q4: get("lm_head_q4_f32")?,
            mtp_sample: get("mtp_sample_topk16")?,
            survivors_topk: [get("survivors_topk_stage1")?, get("survivors_topk_stage2")?],
            survivors_near: [get("survivors_near_stage1")?, get("survivors_near_stage2")?],
            _module: module,
        })
    }

    fn launch<const N: usize>(
        &self,
        stream: &CudaStream,
        func: *mut c_void,
        grid: (u32, u32),
        block: usize,
        shared_bytes: usize,
        mut args: [Arg; N],
    ) -> Result<(), CudaError> {
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut params = args.each_mut().map(Arg::ptr);
        // SAFETY: `func` is a live handle of the owned module. `params` points at `args`, which
        // outlive the call and match the kernel's parameters (each wrapper mirrors its kernel).
        let code = unsafe {
            crate::ffi::cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                1,
                block as u32,
                1,
                1,
                shared_bytes as u32,
                stream.raw(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        crate::check(code, "cuLaunchKernel(nemochonk)")
    }

    // ------------------------------------------------------------------ residual and norms

    /// `streams [rows, n_streams, dim]`: every stream becomes `embeddings[tokens[row]]`.
    pub fn wide_init(
        &self,
        stream: &CudaStream,
        tokens: u64,
        embeddings: u64,
        streams: u64,
        rows: usize,
        n_streams: usize,
        dim: usize,
    ) -> Result<(), CudaError> {
        ensure(dim.is_multiple_of(8), || {
            format!("wide_init: dim {dim} % 8")
        })?;
        self.launch(
            stream,
            self.wide_init,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(tokens),
                Arg::P(embeddings),
                Arg::P(streams),
                int(rows),
                int(n_streams),
                int(dim),
            ],
        )
    }

    /// Applies `write`, if any, to `streams [rows, n_streams, dim]`, then does one or two reads
    /// of the result, all in one pass.
    pub fn wide_write_read(
        &self,
        stream: &CudaStream,
        streams: u64,
        rows: usize,
        n_streams: usize,
        dim: usize,
        eps: f32,
        write: Option<WideWrite>,
        read: WideRead,
        second_read: Option<WideRead>,
    ) -> Result<(), CudaError> {
        ensure(dim.is_multiple_of(8) && n_streams <= MAX_STREAMS, || {
            format!("wide_write_read: dim {dim}, {n_streams} streams")
        })?;
        let write = write.unwrap_or(WideWrite {
            update: 0,
            extra: 0,
            write_logit: 0,
            retention_logit: 0,
            max_forget: 0.0,
        });
        let reads = 1 + usize::from(second_read.is_some());
        let second = second_read.unwrap_or(WideRead {
            read_logit: 0,
            norm: 0,
            out: 0,
        });
        self.launch(
            stream,
            self.wide_write_read,
            (rows as u32, 1),
            256,
            reads * dim * 2,
            [
                Arg::P(streams),
                int(rows),
                int(n_streams),
                int(dim),
                Arg::F(eps),
                Arg::P(write.update),
                Arg::P(write.extra),
                Arg::P(write.write_logit),
                Arg::P(write.retention_logit),
                Arg::F(write.max_forget),
                Arg::P(read.read_logit),
                Arg::P(read.norm),
                Arg::P(read.out),
                Arg::P(second.read_logit),
                Arg::P(second.norm),
                Arg::P(second.out),
            ],
        )
    }

    /// `y = x * rsqrt(mean(x^2) + eps) * weight` over `dim` channels per row.
    pub fn rmsnorm(
        &self,
        stream: &CudaStream,
        (x, ldx): (u64, usize),
        weight: u64,
        (y, ldy): (u64, usize),
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure([dim, ldx, ldy].iter().all(|n| n.is_multiple_of(8)), || {
            format!("rmsnorm: dim {dim}, strides {ldx} and {ldy} must be multiples of 8")
        })?;
        self.launch(
            stream,
            self.rmsnorm,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(x),
                long(ldx),
                Arg::P(weight),
                Arg::P(y),
                long(ldy),
                int(rows),
                int(dim),
                Arg::F(eps),
            ],
        )
    }

    /// `y = (x - mean) * rsqrt(variance + eps) * weight + bias` over `dim` channels per row.
    pub fn layernorm(
        &self,
        stream: &CudaStream,
        (x, ldx): (u64, usize),
        weight: u64,
        bias: u64,
        (y, ldy): (u64, usize),
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure([dim, ldx, ldy].iter().all(|n| n.is_multiple_of(8)), || {
            format!("layernorm: dim {dim}, strides {ldx} and {ldy} must be multiples of 8")
        })?;
        self.launch(
            stream,
            self.layernorm,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(x),
                long(ldx),
                Arg::P(weight),
                Arg::P(bias),
                Arg::P(y),
                long(ldy),
                int(rows),
                int(dim),
                Arg::F(eps),
            ],
        )
    }

    /// `y = max(0, bf16(scale * tanh(x / scale)))^2` for `n` contiguous values.
    pub fn clamped_relu2(
        &self,
        stream: &CudaStream,
        x: u64,
        y: u64,
        n: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        self.launch(
            stream,
            self.clamped_relu2,
            (blocks(n, 256), 1),
            256,
            0,
            [Arg::P(x), Arg::P(y), long(n), Arg::F(scale)],
        )
    }

    // -------------------------------------------------------------------------- linears

    /// `y [rows, n] = x [rows, k] W [n, k]^T`. Up to [`GEMV_ROWS`] rows use the GEMV, whose
    /// results do not depend on `rows`; more use tensor cores.
    pub fn dense(
        &self,
        stream: &CudaStream,
        (x, ldx): (u64, usize),
        weight: u64,
        (y, ldy): (u64, usize),
        rows: usize,
        n: usize,
        k: usize,
        out: DenseOut,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(8) && ldx.is_multiple_of(8), || {
            format!("dense: K {k} and stride {ldx} must be multiples of 8")
        })?;
        let (size, grid, block) = dense_launch(rows, n, k);
        let func = size.map_or(self.gemm, |size| self.gemv[size]);
        let (mode, clamp) = out.args();
        self.launch(
            stream,
            func,
            grid,
            block,
            0,
            [
                Arg::P(x),
                long(ldx),
                Arg::P(weight),
                Arg::P(y),
                long(ldy),
                int(rows),
                int(n),
                int(k),
                Arg::I(mode),
                Arg::F(clamp),
            ],
        )
    }

    /// [`Self::dense`] with an MXFP8 weight: `w_e4m3 [n, k]` E4M3FN bytes and
    /// `s_ue8m0 [n, k / 32]`, the UE8M0 exponent of each 32 columns. Again up to
    /// [`GEMV_ROWS`] rows give the same bits whatever their number.
    pub fn dense_mxfp8(
        &self,
        stream: &CudaStream,
        (x, ldx): (u64, usize),
        (w_e4m3, s_ue8m0): (u64, u64),
        (y, ldy): (u64, usize),
        rows: usize,
        n: usize,
        k: usize,
        out: DenseOut,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(MX_BLOCK) && ldx.is_multiple_of(8), || {
            format!("dense_mxfp8: K {k} % {MX_BLOCK} and stride {ldx} % 8 must be 0")
        })?;
        let (size, grid, block) = dense_launch(rows, n, k);
        let func = size.map_or(self.mxfp8_gemm, |size| self.mxfp8_gemv[size]);
        let (mode, clamp) = out.args();
        self.launch(
            stream,
            func,
            grid,
            block,
            0,
            [
                Arg::P(x),
                long(ldx),
                Arg::P(w_e4m3),
                Arg::P(s_ue8m0),
                Arg::P(y),
                long(ldy),
                int(rows),
                int(n),
                int(k),
                Arg::I(mode),
                Arg::F(clamp),
            ],
        )
    }

    /// Quantizes `src_bf16 [n, k]` to MXFP8 with the FP32 scales `qscale_f32 [n, k / 32]` of
    /// the checkpoint. They must be positive powers of two: the kernel writes zeros for any
    /// other scale, so check them on the host.
    pub fn quantize_mxfp8_scaled(
        &self,
        stream: &CudaStream,
        src_bf16: u64,
        qscale_f32: u64,
        dst_e4m3: u64,
        dst_ue8m0: u64,
        n: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        check_mxfp8_columns("quantize_mxfp8_scaled", k)?;
        self.launch(
            stream,
            self.quantize_mxfp8_scaled,
            (n as u32, 1),
            256,
            0,
            [
                Arg::P(src_bf16),
                Arg::P(qscale_f32),
                Arg::P(dst_e4m3),
                Arg::P(dst_ue8m0),
                int(n),
                int(k),
            ],
        )
    }

    /// Quantizes `src_bf16 [n, k]` to MXFP8, scaling each 32 columns by the smallest power of
    /// two that fits their maximum.
    pub fn quantize_mxfp8_dynamic(
        &self,
        stream: &CudaStream,
        src_bf16: u64,
        dst_e4m3: u64,
        dst_ue8m0: u64,
        n: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        check_mxfp8_columns("quantize_mxfp8_dynamic", k)?;
        self.launch(
            stream,
            self.quantize_mxfp8_dynamic,
            (n as u32, 1),
            256,
            0,
            [
                Arg::P(src_bf16),
                Arg::P(dst_e4m3),
                Arg::P(dst_ue8m0),
                int(n),
                int(k),
            ],
        )
    }

    /// Vectorized dynamic 1x32 MXFP8 activation quantizer supporting arbitrary `ldx % 8 == 0`.
    pub fn quantize_act_mxfp8(
        &self,
        stream: &CudaStream,
        (src_bf16, ldx): (u64, usize),
        (dst_e4m3, dst_ue8m0): (u64, u64),
        rows: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(MX_BLOCK) && ldx.is_multiple_of(8), || {
            format!("quantize_act_mxfp8: K {k} % {MX_BLOCK} and stride {ldx} % 8 must be 0")
        })?;
        self.launch(
            stream,
            self.quantize_act_mxfp8,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(src_bf16),
                long(ldx),
                Arg::P(dst_e4m3),
                Arg::P(dst_ue8m0),
                int(rows),
                int(k),
            ],
        )
    }

    /// Opt-in BARE FAST native `sm_121a` W8A8 MXFP8 GEMM (`m16n8k32`, `128x128x64` tiles).
    /// Requires `k % 64 == 0`.
    pub fn dense_mxfp8_w8a8(
        &self,
        stream: &CudaStream,
        (aq, a_s): (u64, u64),
        (w_e4m3, w_s): (u64, u64),
        (y, ldy): (u64, usize),
        rows: usize,
        n: usize,
        k: usize,
        out: DenseOut,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(64), || {
            format!("dense_mxfp8_w8a8: K {k} must be a multiple of 64")
        })?;
        let (mode, clamp) = out.args();
        self.launch(
            stream,
            self.mxfp8_gemm_w8a8,
            (blocks(n, 128), blocks(rows, 128)),
            256,
            0,
            [
                Arg::P(aq),
                Arg::P(a_s),
                Arg::P(w_e4m3),
                Arg::P(w_s),
                Arg::P(y),
                long(ldy),
                int(rows),
                int(n),
                int(k),
                Arg::I(mode),
                Arg::F(clamp),
            ],
        )
    }

    /// Writes `{ i32 id, f32 max }` of `logits [vocab]` FP32 to `out`; the lowest id wins ties.
    pub fn argmax(
        &self,
        stream: &CudaStream,
        logits: u64,
        vocab: usize,
        scratch: u64,
        out: u64,
    ) -> Result<(), CudaError> {
        self.argmax_mapped(stream, logits, vocab, 0, scratch, out)
    }

    /// Computes per-row FP64 log-sum-exp teacher-forced NLL and greedy argmax (lowest id wins ties).
    /// `logits [rows, vocab]` FP32, `targets [rows]` u32, `out [rows]` of [`ROW_NLL_BYTES`].
    pub fn row_nll_top1(
        &self,
        stream: &CudaStream,
        logits: u64,
        targets: u64,
        out: u64,
        rows: usize,
        vocab: usize,
    ) -> Result<(), CudaError> {
        ensure(rows > 0 && vocab > 0, || {
            format!("row_nll_top1: rows {rows} and vocab {vocab} must be positive")
        })?;
        self.launch(
            stream,
            self.row_nll_top1,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(logits),
                Arg::P(targets),
                Arg::P(out),
                int(rows),
                int(vocab),
            ],
        )
    }

    /// [`Self::argmax`] over the logits of a shortlist: writes `ids[index]` instead of the
    /// index. `ids [n]` u32 ascend, so the lowest token wins ties. `ids = 0` keeps the index.
    pub fn argmax_mapped(
        &self,
        stream: &CudaStream,
        logits: u64,
        n: usize,
        ids: u64,
        scratch: u64,
        out: u64,
    ) -> Result<(), CudaError> {
        self.launch(
            stream,
            self.argmax,
            (blocks(n, 4096), 1),
            256,
            0,
            [
                Arg::P(logits),
                int(n),
                Arg::P(scratch),
                Arg::P(out),
                Arg::P(ids),
            ],
        )
    }

    /// Writes the 16 largest of `logits [n]` FP32 to `out` as `{ u32 id, f32 logit }`, best
    /// first. Token `i` is `ids[i]` (u32, distinct), or `i` if `ids` is 0; the lowest token wins
    /// ties, and NaN ranks and reads as `-inf`. With `n < 16` the rest is `{ 0, -inf }`.
    ///
    /// `scratch` takes [`TOPK16_SCRATCH_BYTES`], `out` [`TOPK16_OUT_BYTES`]. Two launches, which
    /// a graph may capture.
    pub fn topk16_mapped(
        &self,
        stream: &CudaStream,
        logits: u64,
        n: usize,
        ids: u64,
        scratch: u64,
        out: u64,
    ) -> Result<(), CudaError> {
        check_topk16(n)?;
        let [stage1, stage2] = self.topk16;
        let blocks = blocks(n, TOPK16_CHUNK);
        let args = [Arg::P(logits), int(n), Arg::P(ids), Arg::P(scratch)];
        self.launch(stream, stage1, (blocks, 1), 256, 0, args)?;
        let args = [Arg::P(scratch), Arg::I(blocks as i32), Arg::P(out)];
        self.launch(stream, stage2, (1, 1), 256, 0, args)
    }

    // --------------------------------------------------------------- Gated DeltaProduct

    /// Causal depthwise convolution with SiLU. `weight [channels, 4]` FP32, oldest input first.
    /// Advances `state [channels, 3]` by `rows` tokens. Unless `snap` is 0, it receives the
    /// state from before each token, `[rows, channels, 3]`.
    pub fn gdp_conv(
        &self,
        stream: &CudaStream,
        (x, ldx): (u64, usize),
        weight: u64,
        state: u64,
        snap: u64,
        (y, ldy): (u64, usize),
        rows: usize,
        channels: usize,
    ) -> Result<(), CudaError> {
        ensure(
            [channels, ldx, ldy].iter().all(|n| n.is_multiple_of(8)),
            || {
                format!(
                    "gdp_conv: {channels} channels, strides {ldx} and {ldy} must be multiples of 8"
                )
            },
        )?;
        let grid = (blocks(channels, 2048), 1);
        let (x, ldx, y, ldy) = (Arg::P(x), long(ldx), Arg::P(y), long(ldy));
        let (weight, state) = (Arg::P(weight), Arg::P(state));
        let (rows, channels) = (int(rows), int(channels));
        if snap == 0 {
            let args = [x, ldx, weight, state, y, ldy, rows, channels];
            return self.launch(stream, self.gdp_conv, grid, 256, 0, args);
        }
        let args = [x, ldx, weight, state, Arg::P(snap), y, ldy, rows, channels];
        self.launch(stream, self.gdp_conv_snap, grid, 256, 0, args)
    }

    /// Advances `state [heads, v_dim, k_dim]` FP32 by `rows` tokens and writes the reads to
    /// `out [rows, heads, v_dim]`. Unless `snap` is 0, it receives the state from before each
    /// token, `[rows, heads, v_dim, k_dim]`.
    ///
    /// Passes of 16 or more tokens without `snap` run in chunks of 16 on tensor cores, if the
    /// shape allows. They agree with the token-by-token kernel up to rounding. Cutting a sequence
    /// at multiples of 16 tokens keeps its bits, if every pass still has at least 16.
    pub fn gdp_recurrence(
        &self,
        stream: &CudaStream,
        input: GdpIn,
        state: u64,
        snap: u64,
        out: u64,
        rows: usize,
        shape: GdpShape,
    ) -> Result<(), CudaError> {
        let chunks = gdp_in_chunks(rows, snap, shape);
        self.gdp_recurrence_on(chunks, stream, input, state, snap, out, rows, shape)
    }

    fn gdp_recurrence_on(
        &self,
        chunks: bool,
        stream: &CudaStream,
        input: GdpIn,
        state: u64,
        snap: u64,
        out: u64,
        rows: usize,
        shape: GdpShape,
    ) -> Result<(), CudaError> {
        let GdpShape {
            heads,
            k_dim,
            v_dim,
            householder,
        } = shape;
        ensure(
            k_dim <= MAX_GDP_K_DIM
                && v_dim <= MAX_GDP_V_DIM
                && [k_dim, v_dim, input.ld_qkv]
                    .iter()
                    .all(|n| n.is_multiple_of(8)),
            || format!("gdp_recurrence: {shape:?}, stride {}", input.ld_qkv),
        )?;
        let grid = (heads as u32, blocks(v_dim, GDP_BLOCK_V));
        let [qkv, decay, beta, a_log, dt_bias] = [
            input.qkv,
            input.decay,
            input.beta,
            input.a_log,
            input.dt_bias,
        ]
        .map(Arg::P);
        let (ld_qkv, ld_gates) = (long(input.ld_qkv), long(input.ld_gates));
        let (state, out) = (Arg::P(state), Arg::P(out));
        let [rows, heads, householder, k_dim, v_dim] =
            [rows, heads, householder, k_dim, v_dim].map(int);
        if snap == 0 {
            let args = [
                qkv,
                ld_qkv,
                decay,
                beta,
                ld_gates,
                a_log,
                dt_bias,
                state,
                out,
                rows,
                heads,
                householder,
                k_dim,
                v_dim,
            ];
            let (func, shared) = if chunks {
                (self.gdp_recurrence_chunk, GDP_CHUNK_SMEM)
            } else {
                (self.gdp_recurrence, 0)
            };
            return self.launch(stream, func, grid, 256, shared, args);
        }
        let snap = Arg::P(snap);
        let args = [
            qkv,
            ld_qkv,
            decay,
            beta,
            ld_gates,
            a_log,
            dt_bias,
            state,
            snap,
            out,
            rows,
            heads,
            householder,
            k_dim,
            v_dim,
        ];
        self.launch(stream, self.gdp_recurrence_snap, grid, 256, 0, args)
    }

    /// `y = rmsnorm(o * silu(gate)) * weight` per head. `o`, `y [rows, heads, v_dim]`.
    pub fn gdp_gated_norm(
        &self,
        stream: &CudaStream,
        o: u64,
        (gate, ld_gate): (u64, usize),
        weight: u64,
        y: u64,
        rows: usize,
        shape: GdpShape,
        eps: f32,
    ) -> Result<(), CudaError> {
        self.launch(
            stream,
            self.gdp_gated_norm,
            (blocks(shape.heads, 8), rows as u32),
            256,
            0,
            [
                Arg::P(o),
                Arg::P(gate),
                long(ld_gate),
                Arg::P(weight),
                Arg::P(y),
                int(rows),
                int(shape.heads),
                int(shape.v_dim),
                Arg::F(eps),
            ],
        )
    }

    // ---------------------------------------------------------------- sparse attention

    /// Quantizes `k`, `v [rows, ld]` into FP8 cache rows `*pos ..` ([`fp8_kv_row_bytes`]).
    pub fn kv_write_fp8(
        &self,
        stream: &CudaStream,
        k: u64,
        v: u64,
        ld: usize,
        cache: u64,
        pos: u64,
        rows: usize,
        head_dim: usize,
    ) -> Result<(), CudaError> {
        ensure(
            head_dim <= MAX_HEAD_DIM
                && head_dim.is_multiple_of(8)
                && (head_dim < FP8_GROUP || head_dim.is_multiple_of(FP8_GROUP))
                && ld.is_multiple_of(4),
            || format!("kv_write_fp8: head_dim {head_dim}, stride {ld}"),
        )?;
        self.launch(
            stream,
            self.kv_write_fp8,
            (rows as u32, 1),
            64 * head_dim.div_ceil(FP8_GROUP),
            0,
            [
                Arg::P(k),
                Arg::P(v),
                long(ld),
                Arg::P(cache),
                Arg::P(pos),
                int(rows),
                int(head_dim),
            ],
        )
    }

    /// Copies `k`, `v [rows, ld]` into BF16 cache rows `*pos ..` (`4 * head_dim` bytes each).
    pub fn kv_write_bf16(
        &self,
        stream: &CudaStream,
        k: u64,
        v: u64,
        ld: usize,
        cache: u64,
        pos: u64,
        rows: usize,
        head_dim: usize,
    ) -> Result<(), CudaError> {
        ensure(head_dim.is_multiple_of(8) && ld.is_multiple_of(8), || {
            format!("kv_write_bf16: head_dim {head_dim}, stride {ld}")
        })?;
        self.launch(
            stream,
            self.kv_write_bf16,
            (rows as u32, 1),
            128,
            0,
            [
                Arg::P(k),
                Arg::P(v),
                long(ld),
                Arg::P(cache),
                Arg::P(pos),
                int(rows),
                int(head_dim),
            ],
        )
    }

    /// Quantizes layer-normed keys `[rows, ld]` into indexer rows `*pos ..`
    /// ([`indexer_row_bytes`]).
    pub fn indexer_k_write(
        &self,
        stream: &CudaStream,
        (k, ld): (u64, usize),
        cache: u64,
        pos: u64,
        rows: usize,
        dim: usize,
    ) -> Result<(), CudaError> {
        ensure(
            dim <= MAX_INDEX_DIM && dim.is_multiple_of(4) && ld.is_multiple_of(4),
            || format!("indexer_k_write: dim {dim}, stride {ld}"),
        )?;
        self.launch(
            stream,
            self.indexer_k_write,
            (rows as u32, 1),
            32,
            0,
            [
                Arg::P(k),
                long(ld),
                Arg::P(cache),
                Arg::P(pos),
                int(rows),
                int(dim),
            ],
        )
    }

    /// Picks the `topk` best-scored visible positions of each row into `selected [rows, topk]`
    /// i32, ascending; the lowest position wins ties. A row that sees at most `topk` positions
    /// gets all of them. `scores [rows, ld_scores]` FP32 is scratch and covers `max_keys`
    /// positions, which bounds the grid but not the work. With [`IndexerQuery::fast_indexer`],
    /// from [`INDEX_TC_MIN_ROWS`] rows on, 4 heads of 128 channels are scored on tensor cores,
    /// which may round scores differently.
    pub fn indexer_score_topk(
        &self,
        stream: &CudaStream,
        query: IndexerQuery,
        pos: u64,
        topk: usize,
        (scores, ld_scores): (u64, usize),
        max_keys: usize,
        selected: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        let IndexerQuery { heads, dim, .. } = query;
        ensure(
            heads <= MAX_INDEX_HEADS
                && dim <= MAX_INDEX_DIM
                && [dim, query.ld_q, ld_scores]
                    .iter()
                    .all(|n| n.is_multiple_of(4))
                && max_keys <= ld_scores,
            || format!("indexer_score_topk: {query:?}, {max_keys} keys, stride {ld_scores}"),
        )?;
        let tensor_cores = indexer_on_tensor_cores(rows, &query);
        let to = (scores, ld_scores);
        self.indexer_score_on(stream, tensor_cores, query, pos, topk, to, max_keys, rows)?;
        self.indexer_topk(stream, to, pos, query.row0, topk, selected, rows)
    }

    fn indexer_score_on(
        &self,
        stream: &CudaStream,
        tensor_cores: bool,
        query: IndexerQuery,
        pos: u64,
        topk: usize,
        (scores, ld_scores): (u64, usize),
        max_keys: usize,
        rows: usize,
    ) -> Result<(), CudaError> {
        let IndexerQuery { heads, dim, .. } = query;
        let gain = ((dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32;
        let grid = indexer_grid(rows, max_keys, tensor_cores);
        let (q, ld_q) = (Arg::P(query.q), long(query.ld_q));
        let (weights, ld_w) = (Arg::P(query.weights), long(query.ld_w));
        let (keys, pos) = (Arg::P(query.keys), Arg::P(pos));
        let (row0, topk, gain) = (int(query.row0), int(topk), Arg::F(gain));
        let (scores, ld_scores) = (Arg::P(scores), long(ld_scores));
        if tensor_cores {
            let args = [
                q,
                ld_q,
                weights,
                ld_w,
                keys,
                pos,
                row0,
                topk,
                gain,
                scores,
                ld_scores,
                int(rows),
            ];
            return self.launch(stream, self.indexer_score_tc, grid, 256, 0, args);
        }
        let args = [
            q,
            ld_q,
            weights,
            ld_w,
            keys,
            pos,
            row0,
            topk,
            int(heads),
            int(dim),
            gain,
            scores,
            ld_scores,
        ];
        self.launch(stream, self.indexer_score, grid, 256, 0, args)
    }

    fn indexer_topk(
        &self,
        stream: &CudaStream,
        (scores, ld_scores): (u64, usize),
        pos: u64,
        row0: usize,
        topk: usize,
        selected: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        self.launch(
            stream,
            self.indexer_topk,
            (rows as u32, 1),
            1024,
            0,
            [
                Arg::P(scores),
                long(ld_scores),
                Arg::P(pos),
                int(row0),
                int(topk),
                Arg::P(selected),
            ],
        )
    }

    /// Opt-in BARE FAST block-max pruned tensor-core indexer scoring + exact radix top-k.
    /// Produces bit-identical `selected` indices to `indexer_score_topk` with `fast_indexer: true`.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_score_topk_fast(
        &self,
        stream: &CudaStream,
        query: IndexerQuery,
        pos: u64,
        topk: usize,
        (scores, ld_scores): (u64, usize),
        (block_max, ld_bmax): (u64, usize),
        max_keys: usize,
        selected: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        let IndexerQuery { heads, dim, .. } = query;
        ensure(
            indexer_on_tensor_cores(rows, &query)
                && heads == 4
                && dim == 128
                && ld_scores.is_multiple_of(4)
                && max_keys <= ld_scores
                && ld_bmax >= indexer_block_max_cols(max_keys),
            || format!("indexer_score_topk_fast: {query:?}, {max_keys} keys, ld_scores {ld_scores}, ld_bmax {ld_bmax}"),
        )?;
        let gain = ((dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32;
        let grid = indexer_grid(rows, max_keys, true);
        self.launch(
            stream,
            self.indexer_score_tc_fast,
            grid,
            256,
            0,
            [
                Arg::P(query.q),
                long(query.ld_q),
                Arg::P(query.weights),
                long(query.ld_w),
                Arg::P(query.keys),
                Arg::P(pos),
                int(query.row0),
                int(topk),
                Arg::F(gain),
                Arg::P(scores),
                long(ld_scores),
                Arg::P(block_max),
                long(ld_bmax),
                int(rows),
            ],
        )?;
        self.launch(
            stream,
            self.indexer_topk_fast,
            (rows as u32, 1),
            1024,
            0,
            [
                Arg::P(scores),
                long(ld_scores),
                Arg::P(block_max),
                long(ld_bmax),
                Arg::P(pos),
                int(query.row0),
                int(topk),
                Arg::P(selected),
            ],
        )
    }

    /// Opt-in BARE FAST 8-warp `ldmatrix` Flash-MQA over FP8 cache (falls back unless `rows > 8 && heads == 16 && head_dim == 256`).
    pub fn attn_fp8_fast(
        &self,
        stream: &CudaStream,
        input: MqaIn,
        pos: u64,
        y: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        let fast = rows > GEMV_ROWS && input.heads == 16 && input.head_dim == 256;
        if fast {
            self.attn_fast_launch(stream, self.attn_fp8_tc_fast, input, pos, y, rows)
        } else {
            self.attn_fp8(stream, input, pos, y, rows)
        }
    }

    /// Opt-in BARE FAST 8-warp `ldmatrix` Flash-MQA over BF16 cache (falls back unless `rows > 8 && heads == 16 && head_dim == 256`).
    pub fn attn_bf16_fast(
        &self,
        stream: &CudaStream,
        input: MqaIn,
        pos: u64,
        y: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        let fast = rows > GEMV_ROWS && input.heads == 16 && input.head_dim == 256;
        if fast {
            self.attn_fast_launch(stream, self.attn_bf16_tc_fast, input, pos, y, rows)
        } else {
            self.attn_bf16(stream, input, pos, y, rows)
        }
    }

    fn attn_fast_launch(
        &self,
        stream: &CudaStream,
        func: *mut c_void,
        input: MqaIn,
        pos: u64,
        y: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        ensure(input.ld_q.is_multiple_of(8), || {
            format!("attn_fast: stride {} must be a multiple of 8", input.ld_q)
        })?;
        self.launch(
            stream,
            func,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(input.q),
                long(input.ld_q),
                Arg::P(input.cache),
                Arg::P(input.selected),
                int(input.topk),
                Arg::P(pos),
                Arg::P(y),
                int(rows),
                int(input.heads),
                int(input.head_dim),
                Arg::F((input.head_dim as f64).powf(-0.5) as f32),
            ],
        )
    }

    /// Multi-query attention over an FP8 cache, `y [rows, heads, head_dim]`.
    pub fn attn_fp8(
        &self,
        stream: &CudaStream,
        input: MqaIn,
        pos: u64,
        y: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        self.attn(stream, self.attn_fp8, self.attn_fp8_tc, input, pos, y, rows)
    }

    /// Multi-query attention over a BF16 cache, `y [rows, heads, head_dim]`.
    pub fn attn_bf16(
        &self,
        stream: &CudaStream,
        input: MqaIn,
        pos: u64,
        y: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        self.attn(
            stream,
            self.attn_bf16,
            self.attn_bf16_tc,
            input,
            pos,
            y,
            rows,
        )
    }

    fn attn(
        &self,
        stream: &CudaStream,
        func: *mut c_void,
        func_tc: *mut c_void,
        input: MqaIn,
        pos: u64,
        y: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        let MqaIn {
            heads, head_dim, ..
        } = input;
        ensure(
            head_dim <= MAX_HEAD_DIM && head_dim.is_multiple_of(8) && input.ld_q.is_multiple_of(8),
            || format!("attn: {input:?}"),
        )?;
        let use_tc = rows > GEMV_ROWS && heads == 16 && head_dim.is_multiple_of(16);
        let (target, grid) = if use_tc {
            (func_tc, (rows as u32, 1))
        } else {
            (func, (heads as u32, rows as u32))
        };
        self.launch(
            stream,
            target,
            grid,
            256,
            0,
            [
                Arg::P(input.q),
                long(input.ld_q),
                Arg::P(input.cache),
                Arg::P(input.selected),
                int(input.topk),
                Arg::P(pos),
                Arg::P(y),
                int(rows),
                int(heads),
                int(head_dim),
                Arg::F((head_dim as f64).powf(-0.5) as f32),
            ],
        )
    }

    // ------------------------------------------------------------------------------ MoE

    /// Selects experts by `sigmoid(logits) + biases` and weighs them by `sigmoid(logits)`,
    /// scaled to sum to `routed_scale`. `logits [rows, experts]`, `biases [experts]` and
    /// `weights [rows, topk]` are FP32, `ids [rows, topk]` i32, best expert first.
    /// Optional error_flag points at one stream-cleared i32. An invalid row sets
    /// it to one and emits zero weights. Successful rows never clear the flag.
    pub fn router(
        &self,
        stream: &CudaStream,
        logits: u64,
        biases: u64,
        ids: u64,
        weights: u64,
        rows: usize,
        shape: MoeShape,
        routed_scale: f32,
        error_flag: u64,
    ) -> Result<(), CudaError> {
        ensure(
            shape.experts <= MAX_EXPERTS && shape.topk <= shape.experts && shape.topk > 0,
            || format!("router: {shape:?}"),
        )?;
        self.launch(
            stream,
            self.router,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(logits),
                Arg::P(biases),
                Arg::P(ids),
                Arg::P(weights),
                int(rows),
                int(shape.experts),
                int(shape.topk),
                Arg::F(routed_scale),
                Arg::P(error_flag),
            ],
        )
    }

    /// Sorts the `rows * topk` routed pairs by expert for the grouped expert kernels:
    /// into jobs of up to 8 for at most [`GEMV_ROWS`] rows, and of up to 64 for more. The expert
    /// launches that read the jobs must have the same `rows` and `shape`.
    pub fn moe_align(
        &self,
        stream: &CudaStream,
        ids: u64,
        out: MoeJobs,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        let tensor_cores = moe_on_tensor_cores(rows, shape);
        self.moe_align_on(tensor_cores, stream, ids, out, rows, shape)
    }

    fn moe_align_on(
        &self,
        tensor_cores: bool,
        stream: &CudaStream,
        ids: u64,
        out: MoeJobs,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        ensure(shape.experts <= MAX_EXPERTS, || {
            format!("moe_align: {shape:?}")
        })?;
        let (ids, pairs, experts) = (Arg::P(ids), int(rows * shape.topk), int(shape.experts));
        let [order, jobs, n_jobs] = [out.order, out.jobs, out.n_jobs].map(Arg::P);
        if tensor_cores {
            let job_pairs = int(MOE_PREFILL_JOB_PAIRS);
            let args = [ids, pairs, experts, order, jobs, n_jobs, job_pairs];
            return self.launch(stream, self.moe_align_n, (1, 1), 1024, 0, args);
        }
        let args = [ids, pairs, experts, order, jobs, n_jobs];
        self.launch(stream, self.moe_align, (1, 1), 1024, 0, args)
    }

    /// First expert matrix with its activation: `h [rows * topk, hidden]` from
    /// `x [rows, latent]`. Without `jobs` every pair reads its expert separately. More than
    /// [`GEMV_ROWS`] rows with `jobs` run on tensor cores, which widen the experts to BF16
    /// without loss; fewer give each token the bits it gets alone.
    pub fn moe_w1(
        &self,
        stream: &CudaStream,
        x: u64,
        ids: u64,
        jobs: Option<MoeJobs>,
        w1: MxExperts,
        h: u64,
        rows: usize,
        shape: MoeShape,
        clamp: f32,
    ) -> Result<(), CudaError> {
        let tensor_cores = moe_on_tensor_cores(rows, shape);
        self.moe_w1_on(
            tensor_cores,
            stream,
            x,
            ids,
            jobs,
            w1,
            h,
            rows,
            shape,
            clamp,
        )
    }

    fn moe_w1_on(
        &self,
        tensor_cores: bool,
        stream: &CudaStream,
        x: u64,
        ids: u64,
        jobs: Option<MoeJobs>,
        w1: MxExperts,
        h: u64,
        rows: usize,
        shape: MoeShape,
        clamp: f32,
    ) -> Result<(), CudaError> {
        ensure(shape.latent.is_multiple_of(32) && clamp > 0.0, || {
            format!("moe_w1: {shape:?}, clamp {clamp}")
        })?;
        let launch = MoeLaunch::new(jobs, rows, shape, tensor_cores);
        let jobs = launch.jobs;
        let (func, grid) = launch.kernel(&self.moe_w1, self.moe_w1_tc, shape.hidden);
        self.launch(
            stream,
            func,
            grid,
            256,
            0,
            [
                Arg::P(x),
                Arg::P(ids),
                Arg::P(jobs.jobs),
                Arg::P(jobs.n_jobs),
                Arg::P(jobs.order),
                Arg::P(w1.packed),
                Arg::P(w1.scales),
                Arg::P(h),
                int(shape.topk),
                int(shape.hidden),
                int(shape.latent),
                Arg::F(clamp),
            ],
        )
    }

    /// Second expert matrix, pair by pair: `y [rows * topk, latent]` from `h`.
    pub fn moe_w2(
        &self,
        stream: &CudaStream,
        h: u64,
        ids: u64,
        jobs: Option<MoeJobs>,
        w2: MxExperts,
        y: u64,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        let tensor_cores = moe_on_tensor_cores(rows, shape);
        self.moe_w2_on(tensor_cores, stream, h, ids, jobs, w2, y, rows, shape)
    }

    fn moe_w2_on(
        &self,
        tensor_cores: bool,
        stream: &CudaStream,
        h: u64,
        ids: u64,
        jobs: Option<MoeJobs>,
        w2: MxExperts,
        y: u64,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        ensure(shape.hidden.is_multiple_of(32), || {
            format!("moe_w2: {shape:?}")
        })?;
        let launch = MoeLaunch::new(jobs, rows, shape, tensor_cores);
        let jobs = launch.jobs;
        let (func, grid) = launch.kernel(&self.moe_w2, self.moe_w2_tc, shape.latent);
        self.launch(
            stream,
            func,
            grid,
            256,
            0,
            [
                Arg::P(h),
                Arg::P(ids),
                Arg::P(jobs.jobs),
                Arg::P(jobs.n_jobs),
                Arg::P(jobs.order),
                Arg::P(w2.packed),
                Arg::P(w2.scales),
                Arg::P(y),
                int(shape.latent),
                int(shape.hidden),
            ],
        )
    }

    /// Dynamic 1x32 MXFP4 quantizer for BF16 `[rows, k]` (`k % 32 == 0, ldx % 8 == 0`).
    pub fn quantize_act_mxfp4(
        &self,
        stream: &CudaStream,
        (src_bf16, ldx): (u64, usize),
        (dst_e2m1, dst_ue8m0): (u64, u64),
        rows: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(MX_BLOCK) && ldx.is_multiple_of(8), || {
            format!("quantize_act_mxfp4: K {k} % {MX_BLOCK} and stride {ldx} % 8 must be 0")
        })?;
        self.launch(
            stream,
            self.quantize_act_mxfp4,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(src_bf16),
                long(ldx),
                Arg::P(dst_e2m1),
                Arg::P(dst_ue8m0),
                int(rows),
                int(k),
            ],
        )
    }

    /// Opt-in BARE FAST native `sm_121a` W4A4 MXFP4 `w1_act` fusing MXFP4 quantization of `pair_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_w1_w4a4(
        &self,
        stream: &CudaStream,
        (x_q, x_s): (u64, u64),
        ids: u64,
        jobs: MoeJobs,
        w1: MxExperts,
        (h_q, h_s): (u64, u64),
        rows: usize,
        shape: MoeShape,
        clamp: f32,
    ) -> Result<(), CudaError> {
        ensure(
            shape.latent.is_multiple_of(128) && shape.hidden.is_multiple_of(128) && clamp > 0.0,
            || format!("moe_w1_w4a4: {shape:?}, clamp {clamp}"),
        )?;
        let pairs = rows * shape.topk;
        let grid_jobs = pairs.min(shape.experts + pairs / MOE_PREFILL_JOB_PAIRS) as u32;
        self.launch(
            stream,
            self.moe_w1_w4a4,
            (blocks(shape.hidden, 128), grid_jobs),
            256,
            0,
            [
                Arg::P(x_q),
                Arg::P(x_s),
                Arg::P(ids),
                Arg::P(jobs.jobs),
                Arg::P(jobs.n_jobs),
                Arg::P(jobs.order),
                Arg::P(w1.packed),
                Arg::P(w1.scales),
                Arg::P(h_q),
                Arg::P(h_s),
                int(shape.topk),
                int(shape.hidden),
                int(shape.latent),
                Arg::F(clamp),
            ],
        )
    }

    /// Repacks `e_count` experts of W2 from row-major into sector-aligned `K32xRow4` layout.
    pub fn repack_moe_w2_k32(
        &self,
        stream: &CudaStream,
        src: MxExperts,
        dst: MxExperts,
        e_count: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        ensure(
            e_count > 0 && shape.latent.is_multiple_of(4) && shape.hidden.is_multiple_of(32),
            || format!("repack_moe_w2_k32: e_count={e_count}, {shape:?}"),
        )?;
        let steps = shape.hidden / 32;
        let grid = (blocks(steps, 32), (e_count * (shape.latent / 4)) as u32);
        self.launch(
            stream,
            self.repack_moe_w2_k32,
            grid,
            128,
            0,
            [
                Arg::P(src.packed),
                Arg::P(src.scales),
                Arg::P(dst.packed),
                Arg::P(dst.scales),
                int(e_count),
                int(shape.latent),
                int(steps),
            ],
        )
    }

    /// Computes per-pair 32-column nonzero bitmasks over `h [rows * topk, hidden]` BF16.
    pub fn moe_nz_mask(
        &self,
        stream: &CudaStream,
        h: u64,
        nz_mask: u64,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        let words = moe_nz_mask_words(shape.hidden);
        ensure(
            rows > 0 && shape.hidden.is_multiple_of(32) && words <= MAX_NZ_MASK_WORDS,
            || format!("moe_nz_mask: rows={rows}, {shape:?}"),
        )?;
        let pairs = rows * shape.topk;
        self.launch(
            stream,
            self.moe_nz_mask,
            (pairs as u32, 1),
            256,
            0,
            [
                Arg::P(h),
                Arg::P(nz_mask),
                int(pairs),
                int(shape.hidden),
                int(words),
            ],
        )
    }

    /// Sector-aligned `K32xRow4` W2 with optional activation-sparse block skipping (`nz_mask = 0`
    /// runs all blocks for A/B comparison).
    pub fn moe_w2_k32(
        &self,
        stream: &CudaStream,
        h: u64,
        ids: u64,
        jobs: Option<MoeJobs>,
        w2: MxExperts,
        nz_mask: u64,
        y: u64,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        let tensor_cores = moe_on_tensor_cores(rows, shape);
        let words = moe_nz_mask_words(shape.hidden);
        ensure(
            shape.latent.is_multiple_of(4)
                && shape.hidden.is_multiple_of(32)
                && words <= MAX_NZ_MASK_WORDS,
            || format!("moe_w2_k32: {shape:?}"),
        )?;
        let launch = MoeLaunch::new(jobs, rows, shape, tensor_cores);
        let jobs = launch.jobs;
        if tensor_cores {
            let (_, grid) = launch.kernel(&self.moe_w2_k32, self.moe_w2_tc_k32, shape.latent);
            return self.launch(
                stream,
                self.moe_w2_tc_k32,
                grid,
                256,
                0,
                [
                    Arg::P(h),
                    Arg::P(ids),
                    Arg::P(jobs.jobs),
                    Arg::P(jobs.n_jobs),
                    Arg::P(jobs.order),
                    Arg::P(w2.packed),
                    Arg::P(w2.scales),
                    Arg::P(y),
                    int(shape.latent),
                    int(shape.hidden),
                ],
            );
        }
        let (func, grid) = launch.kernel(&self.moe_w2_k32, self.moe_w2_tc_k32, shape.latent);
        self.launch(
            stream,
            func,
            grid,
            256,
            0,
            [
                Arg::P(h),
                Arg::P(ids),
                Arg::P(jobs.jobs),
                Arg::P(jobs.n_jobs),
                Arg::P(jobs.order),
                Arg::P(w2.packed),
                Arg::P(w2.scales),
                Arg::P(nz_mask),
                int(words),
                Arg::P(y),
                int(shape.latent),
                int(shape.hidden),
            ],
        )
    }

    /// Opt-in BARE FAST W4A4 MXFP4 `w2` reading sector-aligned `K32xRow4` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_w2_w4a4_k32(
        &self,
        stream: &CudaStream,
        (h_q, h_s): (u64, u64),
        ids: u64,
        jobs: MoeJobs,
        w2: MxExperts,
        y: u64,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        ensure(
            shape.latent.is_multiple_of(128) && shape.hidden.is_multiple_of(128),
            || format!("moe_w2_w4a4_k32: {shape:?}"),
        )?;
        let pairs = rows * shape.topk;
        let grid_jobs = pairs.min(shape.experts + pairs / MOE_PREFILL_JOB_PAIRS) as u32;
        self.launch(
            stream,
            self.moe_w2_w4a4_k32,
            (blocks(shape.latent, 128), grid_jobs),
            256,
            0,
            [
                Arg::P(h_q),
                Arg::P(h_s),
                Arg::P(ids),
                Arg::P(jobs.jobs),
                Arg::P(jobs.n_jobs),
                Arg::P(jobs.order),
                Arg::P(w2.packed),
                Arg::P(w2.scales),
                Arg::P(y),
                int(shape.latent),
                int(shape.hidden),
            ],
        )
    }

    /// Opt-in BARE FAST native `sm_121a` W4A4 MXFP4 `w2` reading fused MXFP4 `pair_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_w2_w4a4(
        &self,
        stream: &CudaStream,
        (h_q, h_s): (u64, u64),
        ids: u64,
        jobs: MoeJobs,
        w2: MxExperts,
        y: u64,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        ensure(
            shape.latent.is_multiple_of(128) && shape.hidden.is_multiple_of(128),
            || format!("moe_w2_w4a4: {shape:?}"),
        )?;
        let pairs = rows * shape.topk;
        let grid_jobs = pairs.min(shape.experts + pairs / MOE_PREFILL_JOB_PAIRS) as u32;
        self.launch(
            stream,
            self.moe_w2_w4a4,
            (blocks(shape.latent, 128), grid_jobs),
            256,
            0,
            [
                Arg::P(h_q),
                Arg::P(h_s),
                Arg::P(ids),
                Arg::P(jobs.jobs),
                Arg::P(jobs.n_jobs),
                Arg::P(jobs.order),
                Arg::P(w2.packed),
                Arg::P(w2.scales),
                Arg::P(y),
                int(shape.latent),
                int(shape.hidden),
            ],
        )
    }

    /// `out [rows, latent] = sum_i weights[i] * y[i]` over each token's pairs.
    pub fn moe_reduce(
        &self,
        stream: &CudaStream,
        y: u64,
        weights: u64,
        out: u64,
        rows: usize,
        shape: MoeShape,
    ) -> Result<(), CudaError> {
        ensure(shape.latent.is_multiple_of(8), || {
            format!("moe_reduce: {shape:?}")
        })?;
        self.launch(
            stream,
            self.moe_reduce,
            (rows as u32, 1),
            256,
            0,
            [
                Arg::P(y),
                Arg::P(weights),
                Arg::P(out),
                int(rows),
                int(shape.topk),
                int(shape.latent),
            ],
        )
    }

    // ---------------------------------------------------------------------- MTP drafter

    /// Input of the drafter's fusion linear, `out [rows, 2 * dim]`: the RMS-normalized
    /// embedding of each token, then the RMS-normalized hidden state that predicted it
    /// (`h_prev [rows, dim]`). `tokens [rows]` u32; `norm_e`, `norm_h [dim]` FP32.
    pub fn mtp_concat_norm(
        &self,
        stream: &CudaStream,
        tokens: u64,
        embeddings: u64,
        h_prev: u64,
        (norm_e, norm_h): (u64, u64),
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure(dim.is_multiple_of(8), || {
            format!("mtp_concat_norm: dim {dim} % 8")
        })?;
        let args = [
            Arg::P(tokens),
            Arg::P(embeddings),
            Arg::P(h_prev),
            Arg::P(norm_e),
            Arg::P(norm_h),
            Arg::P(out),
            int(rows),
            int(dim),
            Arg::F(eps),
        ];
        self.launch(stream, self.mtp_concat_norm, (rows as u32, 1), 256, 0, args)
    }

    /// `residual += update + extra` (`extra` may be 0) on the drafter's single residual
    /// stream, then `out = rmsnorm(residual) * norm` of the sum before it is rounded. All
    /// `[rows, dim]`; `norm [dim]` FP32.
    pub fn mtp_single_add_rmsnorm(
        &self,
        stream: &CudaStream,
        residual: u64,
        (update, extra): (u64, u64),
        norm: u64,
        out: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        ensure(dim.is_multiple_of(8), || {
            format!("mtp_single_add_rmsnorm: dim {dim} % 8")
        })?;
        let args = [
            Arg::P(residual),
            Arg::P(update),
            Arg::P(extra),
            Arg::P(norm),
            Arg::P(out),
            int(rows),
            int(dim),
            Arg::F(eps),
        ];
        let grid = (rows as u32, 1);
        self.launch(stream, self.mtp_single_add, grid, 256, dim * 4, args)
    }

    /// `y [n] = weight[ids[i]] . h` FP32: the logits of `n` tokens for one hidden state
    /// `h [k]`, bit-identical to [`Self::dense`] over the whole head. `ids [n]` u32 must be
    /// rows of `weight`.
    pub fn lm_head_shortlist(
        &self,
        stream: &CudaStream,
        h: u64,
        weight: u64,
        ids: u64,
        y: u64,
        n: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        ensure(k.is_multiple_of(8), || {
            format!("lm_head_shortlist: K {k} % 8")
        })?;
        let args = [
            Arg::P(h),
            Arg::P(weight),
            Arg::P(ids),
            Arg::P(y),
            int(n),
            int(k),
        ];
        let grid = (blocks(n, 32), 1);
        self.launch(stream, self.lm_head_shortlist, grid, 256, 0, args)
    }

    /// Quantizes the LM head `w_bf16 [vocab, dim]` to symmetric Q4 in groups of 32 columns:
    /// `packed [vocab, dim / 2]` nibbles and `scales [vocab, dim / 32]`, [`q4_head_bytes`] in
    /// all. `w_bf16` is only read.
    pub fn quantize_lm_head_q4(
        &self,
        stream: &CudaStream,
        w_bf16: u64,
        packed: u64,
        scales: u64,
        vocab: usize,
        dim: usize,
    ) -> Result<(), CudaError> {
        check_q4_head("quantize_lm_head_q4", vocab, dim)?;
        let args = [
            Arg::P(w_bf16),
            Arg::P(packed),
            Arg::P(scales),
            int(vocab),
            int(dim),
        ];
        let grid = (blocks(vocab * (dim / Q4_GROUP), 8), 1);
        self.launch(stream, self.quantize_lm_head_q4, grid, 256, 0, args)
    }

    /// `y [vocab]` FP32: approximate logits of one hidden state `h [dim]` from a head that
    /// [`Self::quantize_lm_head_q4`] wrote. For drafting only.
    pub fn lm_head_q4(
        &self,
        stream: &CudaStream,
        h: u64,
        packed: u64,
        scales: u64,
        y: u64,
        vocab: usize,
        dim: usize,
    ) -> Result<(), CudaError> {
        check_q4_head("lm_head_q4", vocab, dim)?;
        let args = [
            Arg::P(h),
            Arg::P(packed),
            Arg::P(scales),
            Arg::P(y),
            int(vocab),
            int(dim),
        ];
        let grid = (blocks(vocab, 32), 1);
        self.launch(stream, self.lm_head_q4, grid, 256, dim * 4, args)
    }

    /// Draws a token from the candidates at `best`, [`Self::topk16_mapped`]'s output, under the
    /// [`DraftSampler`] at `sampler`, with its generator's output `step`. `proposal` gets the
    /// distribution, 16 `{ u32 id, f32 p }` with the most likely first and `{ 0, 0 }` at the end,
    /// and `draft` the drawn `{ u32 id, f32 p }`.
    pub fn mtp_sample(
        &self,
        stream: &CudaStream,
        best: u64,
        sampler: u64,
        step: usize,
        proposal: u64,
        draft: u64,
    ) -> Result<(), CudaError> {
        let args = [
            Arg::P(best),
            Arg::P(sampler),
            int(step),
            Arg::P(proposal),
            Arg::P(draft),
        ];
        self.launch(stream, self.mtp_sample, (1, 1), 1, 0, args)
    }

    /// Reports the logits of each row of `logits [rows, n]` FP32 that `rule` keeps, for
    /// [`read_survivors`]. `scratch` takes [`SURVIVOR_ROW_SCRATCH_BYTES`] per row, `out`
    /// [`SURVIVOR_ROW_BYTES`].
    pub fn survivors(
        &self,
        stream: &CudaStream,
        logits: u64,
        (rows, n): (usize, usize),
        rule: SurvivorRule,
        scratch: u64,
        out: u64,
    ) -> Result<(), CudaError> {
        check_survivors(n, rule)?;
        let blocks = blocks(n, TOPK16_CHUNK);
        let grid = (blocks, rows as u32);
        match rule {
            SurvivorRule::TopK(k) => {
                let [stage1, stage2] = self.survivors_topk;
                let args = [Arg::P(logits), int(n), int(k), Arg::P(scratch)];
                self.launch(stream, stage1, grid, 256, 0, args)?;
                let args = [
                    Arg::P(scratch),
                    Arg::I(blocks as i32),
                    int(n),
                    int(k),
                    Arg::P(out),
                ];
                self.launch(stream, stage2, (rows as u32, 1), 256, 0, args)
            }
            SurvivorRule::Near(span) => {
                let [stage1, stage2] = self.survivors_near;
                let args = [Arg::P(logits), int(n), Arg::P(scratch), Arg::P(out)];
                self.launch(stream, stage1, grid, 256, 0, args)?;
                let args = [
                    Arg::P(logits),
                    int(n),
                    Arg::F(span),
                    Arg::P(scratch),
                    Arg::P(out),
                ];
                self.launch(stream, stage2, grid, 256, 0, args)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceBuffer;

    #[test]
    fn cache_row_sizes() {
        assert_eq!(fp8_kv_row_bytes(256), 528);
        assert_eq!(fp8_kv_row_bytes(64), 136);
        assert_eq!(indexer_row_bytes(128), 132);
    }

    #[test]
    fn q4_head_shapes() {
        assert_eq!(q4_head_bytes(4096, 3072), (4096 * 1536, 4096 * 192));
        assert!(check_q4_head("test", 1, 32).is_ok());
        for (vocab, dim) in [(0, 32), (1, 0), (1, 48)] {
            assert!(check_q4_head("test", vocab, dim).is_err(), "{vocab} {dim}");
        }
    }

    const JOBS: MoeJobs = MoeJobs {
        order: 1,
        jobs: 2,
        n_jobs: 3,
    };

    #[test]
    fn job_bound_covers_every_split() {
        // All pairs on one expert, one pair per expert, and a mix.
        for counts in [vec![5120], vec![1; 512], vec![9, 8, 1, 0, 17]] {
            let pairs: usize = counts.iter().sum();
            let jobs = |size| -> usize { counts.iter().map(|c: &usize| c.div_ceil(size)).sum() };
            let (small, large) = (jobs(MOE_JOB_PAIRS), jobs(MOE_PREFILL_JOB_PAIRS));
            let experts = counts.len();
            assert!(small <= max_moe_jobs(pairs, experts), "{counts:?}");
            // The grid of the tensor-core kernels covers their jobs, and the buffers cover it.
            let shape = MoeShape {
                experts,
                topk: 1,
                latent: 32,
                hidden: 32,
            };
            let grid = MoeLaunch::new(Some(JOBS), pairs, shape, true).grid_jobs as usize;
            assert!(large <= grid, "{counts:?}");
            assert!(grid <= max_moe_jobs(pairs, experts), "{counts:?}");
        }
    }

    #[test]
    fn decode_kernels_cover_every_launch() {
        assert_eq!([1, 2, 4, 5, 8, 9].map(row_size), [0, 1, 1, 2, 2, 2]);
        // LM head, GDP, down projection, router.
        assert_eq!(
            [262_144, 18_528, 3072, 768, 512].map(gemv_block),
            [256, 256, 256, 64, 64]
        );
        let shape = MoeShape {
            experts: 512,
            topk: 10,
            latent: 768,
            hidden: 4096,
        };
        // Pairs per job, rows of the first matrix per block, and grid rows.
        let launch = |jobs, rows, shape: MoeShape| {
            let launch = MoeLaunch::new(jobs, rows, shape, moe_on_tensor_cores(rows, shape));
            let pairs = launch
                .size
                .map_or(MOE_PREFILL_JOB_PAIRS, |size| ROW_SIZES[size]);
            let scalar = [1, 4, 8].map(|n| n as *mut c_void);
            let (func, grid) = launch.kernel(&scalar, 64 as *mut c_void, shape.hidden);
            assert_eq!(func as usize, pairs);
            (pairs, grid)
        };
        assert_eq!(launch(None, 1, shape), (1, (128, 10)));
        assert_eq!(launch(None, 512, shape), (1, (128, 5120)));
        assert_eq!(launch(Some(JOBS), 1, shape), (4, (128, 10)));
        assert_eq!(launch(Some(JOBS), 4, shape), (4, (128, 40)));
        assert_eq!(launch(Some(JOBS), 8, shape), (8, (128, 80)));
        assert_eq!(launch(Some(JOBS), 9, shape), (64, (64, 90)));
        assert_eq!(launch(Some(JOBS), 512, shape), (64, (64, 592)));
        assert_eq!(launch(Some(JOBS), 2048, shape), (64, (64, 832)));
        let odd = MoeShape {
            latent: 760,
            ..shape
        };
        assert_eq!(launch(Some(JOBS), 512, odd), (8, (128, 1152)));
    }

    #[test]
    fn linears_leave_the_gemv_past_eight_rows() {
        assert_eq!(dense_launch(1, 3072, 4096), (Some(0), (96, 1), 256));
        assert_eq!(dense_launch(4, 768, 3072), (Some(1), (96, 1), 64));
        assert_eq!(dense_launch(8, 1536, 3072), (Some(2), (96, 1), 128));
        assert_eq!(dense_launch(9, 3072, 4096), (None, (24, 1), 256));
        assert_eq!(dense_launch(65, 129, 32), (None, (2, 2), 256));
        // No tensor cores for this width.
        assert_eq!(dense_launch(9, 3072, 40), (Some(2), (96, 2), 256));
        assert!(check_mxfp8_columns("test", 64).is_ok());
        assert!(check_mxfp8_columns("test", 40).is_err());
    }

    #[test]
    fn recurrence_chunks_are_for_long_plain_passes() {
        let shape = GdpShape {
            heads: 24,
            k_dim: 128,
            v_dim: 64,
            householder: 3,
        };
        assert!(gdp_in_chunks(16, 0, shape) && gdp_in_chunks(2048, 0, shape));
        assert!(!gdp_in_chunks(15, 0, shape));
        assert!(!gdp_in_chunks(16, 1, shape));
        for (k_dim, v_dim, householder) in [(64, 64, 3), (128, 40, 3), (128, 64, 0), (128, 64, 5)] {
            let shape = GdpShape {
                k_dim,
                v_dim,
                householder,
                ..shape
            };
            assert!(!gdp_in_chunks(512, 0, shape), "{shape:?}");
        }
    }

    #[test]
    fn nemochonk_indexer_uses_tensor_cores_from_sixteen_rows() {
        let query = IndexerQuery {
            q: 0,
            ld_q: 512,
            weights: 0,
            ld_w: 4,
            keys: 4096,
            heads: 4,
            dim: 128,
            row0: 0,
            fast_indexer: true,
        };
        for rows in 1..INDEX_TC_MIN_ROWS {
            assert!(!indexer_on_tensor_cores(rows, &query), "{rows}");
        }
        for rows in [16, 17, 32, 64, 65] {
            assert!(indexer_on_tensor_cores(rows, &query), "{rows}");
        }
        for (heads, dim, keys) in [(2, 128, 4096), (4, 64, 4096), (4, 128, 4100)] {
            let query = IndexerQuery {
                heads,
                dim,
                keys,
                ..query
            };
            assert!(!indexer_on_tensor_cores(64, &query), "{query:?}");
        }
    }

    #[test]
    fn nemochonk_exact_indexer_never_uses_tensor_cores() {
        let exact = IndexerQuery {
            q: 0,
            ld_q: 512,
            weights: 0,
            ld_w: 4,
            keys: 4096,
            heads: 4,
            dim: 128,
            row0: 0,
            fast_indexer: false,
        };
        let fast = IndexerQuery {
            fast_indexer: true,
            ..exact
        };
        for rows in 1..=2048 {
            assert!(!indexer_on_tensor_cores(rows, &exact), "{rows}");
            let on = indexer_on_tensor_cores(rows, &fast);
            assert_eq!(on, rows >= INDEX_TC_MIN_ROWS, "{rows}");
        }
    }

    #[test]
    fn nemochonk_indexer_grids_cover_every_row_and_key() {
        assert_eq!(indexer_grid(8, 70_000, false), (137, 8));
        assert_eq!(indexer_grid(64, 70_000, true), (69, 1));
        assert_eq!(indexer_grid(64, 262_144, true), (256, 1));
        assert_eq!(indexer_grid(16, 1024, true), (1, 1));
        assert_eq!(indexer_grid(65, 1025, true), (2, 2));
    }

    #[test]
    fn nemochonk_topk16_takes_what_its_scratch_holds() {
        for n in [1, 7, 65_536, 262_144, TOPK16_MAX_LOGITS] {
            assert!(check_topk16(n).is_ok(), "{n}");
            let winners = blocks(n, TOPK16_CHUNK) as usize * TOPK16;
            assert!(winners * 8 <= TOPK16_SCRATCH_BYTES, "{n}");
        }
        assert!(check_topk16(0).is_err());
        assert!(check_topk16(TOPK16_MAX_LOGITS + 1).is_err());
        assert_eq!(TOPK16_OUT_BYTES, 128);
    }

    #[test]
    fn nemochonk_survivor_requests_are_checked() {
        let (top, near) = (SurvivorRule::TopK(64), SurvivorRule::Near(5.0));
        for rule in [top, near, SurvivorRule::TopK(1), SurvivorRule::Near(0.0)] {
            assert!(check_survivors(MAX_SURVIVOR_LOGITS, rule).is_ok());
            assert!(check_survivors(0, rule).is_err());
            assert!(check_survivors(MAX_SURVIVOR_LOGITS + 1, rule).is_err());
        }
        for rule in [
            SurvivorRule::TopK(0),
            SurvivorRule::TopK(65),
            SurvivorRule::Near(f32::NAN),
            SurvivorRule::Near(f32::INFINITY),
            SurvivorRule::Near(-1.0),
        ] {
            assert!(check_survivors(100, rule).is_err(), "{rule:?}");
        }
        assert_eq!(MAX_SURVIVOR_LOGITS, 262_144);
    }

    #[test]
    fn nemochonk_survivors_are_read_by_token_and_overflow() {
        let mut bytes = vec![0u8; 3 * SURVIVOR_ROW_BYTES];
        let mut put = |row: usize, word: usize, value: u32| {
            let at = row * SURVIVOR_ROW_BYTES + 4 * word;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        for (i, (id, logit)) in [(9, 1.5f32), (2, -3.0)].into_iter().enumerate() {
            put(0, 2 + 2 * i, id);
            put(0, 3 + 2 * i, logit.to_bits());
        }
        put(0, 0, 2);
        put(1, 0, MAX_SURVIVORS as u32 + 1);
        let rows = read_survivors(&bytes);
        assert_eq!(rows, [Some(vec![(2, -3.0), (9, 1.5)]), None, Some(vec![])]);
        bytes[SURVIVOR_ROW_BYTES..][..4].copy_from_slice(&(MAX_SURVIVORS as u32).to_le_bytes());
        let full = read_survivors(&bytes)[1].as_ref().map(Vec::len);
        assert_eq!(full, Some(MAX_SURVIVORS));
    }

    #[test]
    fn nemochonk_draft_sampler_has_the_layout_of_the_kernel() {
        let sampler = DraftSampler {
            seed: 0x0102_0304_0506_0708,
            temperature: 0.5,
            top_p: 0.9,
            min_p: 0.05,
            top_k: usize::MAX,
        };
        let bytes = sampler.to_bytes();
        assert_eq!(bytes[..8], 0x0102_0304_0506_0708u64.to_le_bytes());
        for (at, value) in [(8, 0.5f32), (12, 0.9), (16, 0.05)] {
            assert_eq!(bytes[at..at + 4], value.to_le_bytes());
        }
        assert_eq!(bytes[20..], 16i32.to_le_bytes());
    }

    #[test]
    fn nemochonk_bucket_grids_drop_only_invisible_tiles() {
        for tc in [false, true] {
            let tile = if tc { INDEX_TC_BLOCK_KEYS } else { INDEX_BLOCK_KEYS };
            for end in [4095_usize, 4096, 4097, 8192, 32768, 65537, 262144] {
                let bound = end.next_power_of_two().max(4096);
                let grid = indexer_grid(16, bound, tc);
                let full = indexer_grid(16, 262144, tc);
                assert_eq!(grid.1, full.1);
                assert!(grid.0 <= full.0);
                assert!(grid.0 as usize * tile >= end);
            }
        }
    }

    // --- GPU ---

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_router_sticky_invalid_mass_and_ties() {
        let g = Gpu::new();
        let shape = MoeShape { experts: 4, topk: 2, latent: 32, hidden: 32 };
        let bias = g.upload([0.0_f32; 4].into_iter().map(f32::to_le_bytes));
        let ids = DeviceBuffer::alloc(8).unwrap();
        let weights = DeviceBuffer::alloc(8).unwrap();
        let mut flag = DeviceBuffer::alloc(4).unwrap();
        let run = |values: [f32; 4], flag: &DeviceBuffer, want_flag, want_ids: [i32; 2], want: [f32; 2]| {
            let logits = g.upload(values.into_iter().map(f32::to_le_bytes));
            g.k.router(
                &g.st, logits.as_device_ptr(), bias.as_device_ptr(), ids.as_device_ptr(),
                weights.as_device_ptr(), 1, shape, 2.0, flag.as_device_ptr(),
            ).unwrap();
            assert_eq!(g.download(flag), [i32::to_le_bytes(want_flag)]);
            assert_eq!(g.download(&ids), want_ids.map(i32::to_le_bytes));
            assert_eq!(g.download(&weights), want.map(f32::to_le_bytes));
        };
        flag.memset_zero(&g.st).unwrap();
        run([0.0; 4], &flag, 0, [0, 1], [1.0; 2]);
        run([-100.0; 4], &flag, 1, [0, 1], [0.0; 2]);
        run([0.0; 4], &flag, 1, [0, 1], [1.0; 2]);
        flag.memset_zero(&g.st).unwrap();
        // sigmoid(100) rounds to 1, sigmoid(0) is exactly 0.5.
        run([-2.0, 0.0, 100.0, -1.0], &flag, 0, [2, 1], [4.0 / 3.0, 2.0 / 3.0]);
        run([f32::NAN; 4], &flag, 1, [0, 1], [0.0; 2]);
    }

    struct Gpu {
        k: NemoChonkKernels,
        st: CudaStream,
        _ctx: crate::CudaContext,
    }

    impl Gpu {
        fn new() -> Self {
            let device = crate::CudaDevice::get(0).expect("CUDA device 0");
            let ctx = crate::CudaContext::primary(&device).expect("primary context");
            Self {
                k: NemoChonkKernels::load().expect("nemochonk cubin"),
                st: CudaStream::new().expect("stream"),
                _ctx: ctx,
            }
        }

        fn upload<const N: usize>(&self, values: impl Iterator<Item = [u8; N]>) -> DeviceBuffer {
            let bytes: Vec<u8> = values.flatten().collect();
            let buffer = DeviceBuffer::alloc(bytes.len()).unwrap();
            crate::copy_to_device_sync(buffer.as_device_ptr(), &bytes).unwrap();
            buffer
        }

        fn upload_bf16(&self, values: &[f32]) -> DeviceBuffer {
            self.upload(values.iter().map(|&v| bf16(v).to_le_bytes()))
        }

        fn download<const N: usize>(&self, buffer: &DeviceBuffer) -> Vec<[u8; N]> {
            let mut bytes = vec![0u8; buffer.len_bytes()];
            crate::copy_from_device_on_stream(&mut bytes, buffer.as_device_ptr(), &self.st)
                .unwrap();
            bytes.as_chunks().0.to_vec()
        }

        fn download_bf16(&self, buffer: &DeviceBuffer) -> Vec<f32> {
            let bits = self.download(buffer).into_iter().map(u16::from_le_bytes);
            bits.map(|b| f32::from_bits((b as u32) << 16)).collect()
        }
    }

    /// Nearest BF16 bits, ties to even.
    fn bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
    }

    /// A small deterministic generator (splitmix64).
    fn random(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_argmax_prefers_the_lowest_index_across_blocks() {
        let g = Gpu::new();
        let vocab = 262_144;
        let scratch = g.upload([[0u8; ARGMAX_SCRATCH_BYTES]].into_iter());
        let out = DeviceBuffer::alloc(8).unwrap();
        let mut next = random(1);
        // The scratch is reused, so each case also checks that the last one cleaned up.
        for peaks in [
            vec![200_001, 77_777, 77_778],
            vec![262_143],
            vec![0, 4096],
            vec![],
        ] {
            let mut logits: Vec<f32> = (0..vocab)
                .map(|_| -((next() % 1000) as f32) - 1.0)
                .collect();
            logits[5] = f32::NAN;
            peaks.iter().for_each(|&i| logits[i] = -0.5);
            let device = g.upload(logits.iter().map(|v| v.to_le_bytes()));
            let (x, s, o) = (&device, &scratch, &out);
            let [x, s, o] = [x, s, o].map(DeviceBuffer::as_device_ptr);
            g.k.argmax(&g.st, x, vocab, s, o).unwrap();
            let got = g.download::<4>(&out);
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let want = logits.iter().position(|&v| v == max).unwrap();
            assert_eq!(u32::from_le_bytes(got[0]) as usize, want);
            assert_eq!(f32::from_le_bytes(got[1]), max);
        }
    }

    /// The 16 best as [`NemoChonkKernels::topk16_mapped`] defines them, by a full sort.
    fn topk16_reference(logits: &[f32], ids: Option<&[u32]>) -> Vec<(u32, f32)> {
        let id = |i: usize| ids.map_or(i as u32, |ids| ids[i]);
        // Adding zero turns -0 into +0.
        let rank = |v: f32| {
            if v.is_nan() {
                f32::NEG_INFINITY
            } else {
                v + 0.0
            }
        };
        let mut all: Vec<(u32, f32)> = (0..)
            .map(id)
            .zip(logits.iter().copied().map(rank))
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.resize(all.len().max(TOPK16), (0, f32::NEG_INFINITY));
        all.truncate(TOPK16);
        all
    }

    /// What [`NemoChonkKernels::survivors`] defines, by a full scan.
    fn survivors_reference(logits: &[f32], rule: SurvivorRule) -> Option<Vec<(u32, f32)>> {
        let clean = |v: f32| {
            if v.is_nan() {
                f32::NEG_INFINITY
            } else {
                v + 0.0
            }
        };
        let all = (0..).zip(logits.iter().copied());
        let mut kept: Vec<(u32, f32)> = match rule {
            SurvivorRule::TopK(k) => {
                let mut all: Vec<(u32, f32)> = all.map(|(i, v)| (i, clean(v))).collect();
                all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                all.truncate(k);
                all
            }
            SurvivorRule::Near(span) => {
                let finite = logits.iter().copied().filter(|v| v.is_finite());
                let max = finite.fold(f32::NEG_INFINITY, f32::max);
                all.filter(|&(_, v)| v > f32::NEG_INFINITY && max - v <= span)
                    .collect()
            }
        };
        kept.sort_by_key(|e| e.0);
        (kept.len() <= MAX_SURVIVORS).then_some(kept)
    }

    /// Both rules over several rows of any length, with ties, non-finite logits, a row without
    /// a finite one, and rows that overflow, from memory that holds garbage.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_survivors_match_cpu() {
        let g = Gpu::new();
        const ROWS: usize = 8;
        let scratch = g.upload([[0xFFu8; ROWS * SURVIVOR_ROW_SCRATCH_BYTES]].into_iter());
        let out = g.upload([[0xFFu8; ROWS * SURVIVOR_ROW_BYTES]].into_iter());
        let mut next = random(21);
        let (mut fits, mut overflows) = (0, 0);
        for n in [
            1,
            7,
            63,
            65,
            4095,
            4096,
            4097,
            131_072,
            262_143,
            MAX_SURVIVOR_LOGITS,
        ] {
            for steps in [1 << 24, 300, 1] {
                let mut logits: Vec<f32> = (0..ROWS * n)
                    .map(|_| 40.0 * (next() % steps) as f32 / steps as f32 - 20.0)
                    .collect();
                for (i, v) in logits[n..2 * n].iter_mut().enumerate() {
                    match i % 7 {
                        0 => *v = f32::NAN,
                        2 => *v = f32::NEG_INFINITY,
                        3 => *v = -0.0,
                        4 => *v = 0.0,
                        _ => {}
                    }
                }
                logits[2 * n..3 * n].fill(f32::NEG_INFINITY);
                logits[3 * n + n / 2] = f32::INFINITY;
                let x = g.upload(logits.iter().map(|v| v.to_le_bytes()));
                let rules = [1, 2, 40, 64].map(SurvivorRule::TopK);
                let near = [0.0, 1e-3, 0.02, 5.0].map(SurvivorRule::Near);
                for rule in rules.into_iter().chain(near) {
                    let [x, s, o] = [&x, &scratch, &out].map(DeviceBuffer::as_device_ptr);
                    g.k.survivors(&g.st, x, (ROWS, n), rule, s, o).unwrap();
                    let bytes: Vec<u8> = g.download::<1>(&out).concat();
                    for (r, got) in read_survivors(&bytes).into_iter().enumerate() {
                        let want = survivors_reference(&logits[r * n..][..n], rule);
                        assert_eq!(got, want, "{rule:?}, n = {n}, {steps} steps, row {r}");
                        *(if got.is_some() {
                            &mut fits
                        } else {
                            &mut overflows
                        }) += 1;
                    }
                }
            }
        }
        assert!(fits > 0 && overflows > 0);
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_topk16_mapped_matches_cpu() {
        let g = Gpu::new();
        let ptr = DeviceBuffer::as_device_ptr;
        // Garbage in the scratch, which is then reused, must not matter.
        let scratch = g.upload([[0xFFu8; TOPK16_SCRATCH_BYTES]].into_iter());
        let out = DeviceBuffer::alloc(TOPK16_OUT_BYTES).unwrap();
        let check = |label: &str, logits: &[f32], ids: Option<&[u32]>| {
            let x = g.upload(logits.iter().map(|v| v.to_le_bytes()));
            let d_ids = ids.map(|ids| g.upload(ids.iter().map(|i| i.to_le_bytes())));
            let (n, ids_at) = (logits.len(), d_ids.as_ref().map_or(0, ptr));
            g.k.topk16_mapped(&g.st, ptr(&x), n, ids_at, ptr(&scratch), ptr(&out))
                .unwrap();
            let got: Vec<u32> = g
                .download(&out)
                .into_iter()
                .map(u32::from_le_bytes)
                .collect();
            let want = topk16_reference(logits, ids).into_iter();
            let want: Vec<u32> = want.flat_map(|(id, v)| [id, v.to_bits()]).collect();
            assert_eq!(got, want, "{label}, n = {n}");
        };
        let mut next = random(12);
        let mut noise = |n: usize, steps: u64| -> Vec<f32> {
            let unit = (0..n).map(|_| (next() % steps) as f32 / steps as f32);
            unit.map(|u| 40.0 * u - 20.0).collect()
        };
        for n in [
            1,
            7,
            15,
            16,
            17,
            4095,
            4096,
            4097,
            65_536,
            262_143,
            262_144,
            TOPK16_MAX_LOGITS,
        ] {
            let ids: Vec<u32> = (0..n as u32).map(|i| 3 * i + 2).collect();
            let backwards: Vec<u32> = ids.iter().rev().copied().collect();
            // Mostly distinct logits, many exact ties, and nothing but ties.
            for steps in [1 << 24, 50, 1] {
                let mut logits = noise(n, steps);
                for ids in [None, Some(&ids[..]), Some(&backwards[..])] {
                    check(&format!("{steps} steps"), &logits, ids);
                }
                // NaN, both infinities, and zeros of both signs among them.
                for (i, v) in logits.iter_mut().enumerate() {
                    match i % 11 {
                        0 => *v = f32::NAN,
                        3 => *v = f32::NEG_INFINITY,
                        5 => *v = -0.0,
                        6 => *v = 0.0,
                        _ => *v = -v.abs(),
                    }
                }
                check("specials", &logits, None);
                logits[n / 2] = f32::INFINITY;
                check("+inf", &logits, Some(&ids));
            }
            check("all -inf", &vec![f32::NEG_INFINITY; n], None);
            check("all NaN", &vec![f32::NAN; n], Some(&ids));
            // Fewer finite logits than entries, spread over the blocks.
            let few = |i: usize| {
                if i.is_multiple_of(n.div_ceil(5)) {
                    i as f32
                } else {
                    f32::NEG_INFINITY
                }
            };
            check("few finite", &(0..n).map(few).collect::<Vec<_>>(), None);
        }
        // All 16 winners in one block, at its edges.
        let mut logits = vec![-5.0f32; 262_144];
        (0..8).for_each(|i| logits[8192 + i] = i as f32);
        (0..8).for_each(|i| logits[12_287 - i] = i as f32);
        check("one block", &logits, None);
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_clamped_relu2_matches_the_formula() {
        let g = Gpu::new();
        let x: Vec<f32> = (0..1000).map(|i| (i as f32 - 300.0) * 0.125).collect();
        let (input, out) = (g.upload_bf16(&x), DeviceBuffer::alloc(2000).unwrap());
        let (from, to) = (input.as_device_ptr(), out.as_device_ptr());
        g.k.clamped_relu2(&g.st, from, to, x.len(), 16.0).unwrap();
        for (x, y) in x.iter().zip(g.download_bf16(&out)) {
            let c = (16.0 * (x / 16.0).tanh()).max(0.0);
            assert!((y - c * c).abs() <= 0.02 * c * c, "{x}: {y} vs {}", c * c);
        }
    }

    /// Selection and ties at the published size: 4 heads of 128, top 2048.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_indexer_selects_like_a_stable_sort() {
        let g = Gpu::new();
        let (heads, dim, topk, rows) = (4, 128, 2048, 3);
        let mut next = random(2);
        // Values that FP8 stores exactly; repeated keys give exact ties.
        let mut small =
            |n: usize| -> Vec<f32> { (0..n).map(|_| (next() % 5) as f32 - 2.0).collect() };
        for (prefix, distinct) in [
            (9000usize, 40usize),
            (2046, 9000),
            (5000, 1),
            (20_000, 20_000),
        ] {
            let total = prefix + rows;
            let patterns = small(distinct * dim);
            let keys: Vec<f32> = (0..total)
                .flat_map(|j| &patterns[(j * 7919 % distinct) * dim..][..dim])
                .copied()
                .collect();
            let q = small(rows * heads * dim);
            let weights = [1.0, 0.5, -0.25, 2.0].repeat(rows);
            let cache = DeviceBuffer::alloc(total * indexer_row_bytes(dim)).unwrap();
            let (zero, pos) = (0i32, prefix as i32);
            let zero = g.upload([zero.to_le_bytes()].into_iter());
            let pos = g.upload([pos.to_le_bytes()].into_iter());
            let d_keys = g.upload_bf16(&keys);
            let from = (d_keys.as_device_ptr(), dim);
            let cache_ptr = cache.as_device_ptr();
            g.k.indexer_k_write(&g.st, from, cache_ptr, zero.as_device_ptr(), total, dim)
                .unwrap();
            let (d_q, d_w) = (g.upload_bf16(&q), g.upload_bf16(&weights));
            let ld = total.next_multiple_of(4);
            let scores = DeviceBuffer::alloc(rows * ld * 4).unwrap();
            let selected = DeviceBuffer::alloc(rows * topk * 4).unwrap();
            let query = IndexerQuery {
                q: d_q.as_device_ptr(),
                ld_q: heads * dim,
                weights: d_w.as_device_ptr(),
                ld_w: heads,
                keys: cache_ptr,
                heads,
                dim,
                row0: 0,
                fast_indexer: true,
            };
            g.k.indexer_score_topk(
                &g.st,
                query,
                pos.as_device_ptr(),
                topk,
                (scores.as_device_ptr(), ld),
                total,
                selected.as_device_ptr(),
                rows,
            )
            .unwrap();
            let computed = g.download(&scores).into_iter().map(f32::from_le_bytes);
            let computed: Vec<f32> = computed.collect();
            let got: Vec<i32> = g
                .download(&selected)
                .into_iter()
                .map(i32::from_le_bytes)
                .collect();
            for r in 0..rows {
                let visible = prefix + r + 1;
                let score = |j: usize| -> f64 {
                    (0..heads)
                        .map(|h| {
                            let q = &q[(r * heads + h) * dim..][..dim];
                            let k = &keys[j * dim..][..dim];
                            let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                            (weights[h] * dot.max(0.0)) as f64
                        })
                        .sum()
                };
                let mut want: Vec<usize> = (0..visible).collect();
                if visible > topk {
                    // Rounding may separate distinct keys whose ideal scores tie, so the
                    // selection is judged by the scores it was given.
                    let scored = &computed[r * ld..][..visible];
                    for (j, &got) in scored.iter().enumerate() {
                        let ideal = score(j) / ((heads * dim) as f64).sqrt();
                        assert!(
                            (got as f64 - ideal).abs() < 1e-4,
                            "key {j}: {got} vs {ideal}"
                        );
                    }
                    want.sort_by(|&a, &b| scored[b].total_cmp(&scored[a]));
                }
                want.truncate(topk);
                want.sort_unstable();
                let got: Vec<usize> = got[r * topk..][..want.len()]
                    .iter()
                    .map(|&i| i as usize)
                    .collect();
                assert!(got == want, "{prefix} keys, {distinct} distinct, row {r}");
            }
        }
    }

    /// Positions of the `topk` best scores, ascending, as a stable sort ranks them. NaN is on
    /// top and zeros of either sign are equal.
    fn stable_topk(scores: &[f32], topk: usize) -> Vec<i32> {
        let value = |i: i32| match scores[i as usize] {
            v if v.is_nan() => f32::INFINITY,
            v => v + 0.0,
        };
        let mut order: Vec<i32> = (0..scores.len() as i32).collect();
        if order.len() > topk {
            order.sort_by(|&a, &b| value(b).total_cmp(&value(a)));
            order.truncate(topk);
            order.sort_unstable();
        }
        order
    }

    /// Ties, clustered scores and special values, against a stable sort.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_indexer_topk_matches_a_stable_sort() {
        let g = Gpu::new();
        let ptr = DeviceBuffer::as_device_ptr;
        let mut next = random(23);
        type Scores<'a> = (&'a str, Box<dyn FnMut() -> f32 + 'a>);
        let mut other = random(29);
        let mut bits = random(31);
        let cases: [Scores; 4] = [
            ("constant", Box::new(|| 0.25)),
            (
                "mostly zero",
                Box::new(move || match next() % 1000 {
                    v @ 800.. => (v - 799) as f32 / 977.0,
                    v if v % 2 == 0 => -0.0,
                    _ => 0.0,
                }),
            ),
            (
                "clustered",
                Box::new(move || 1.0 + (other() % 4096) as f32 * f32::EPSILON),
            ),
            ("any bits", Box::new(move || f32::from_bits(bits() as u32))),
        ];
        let rows = 5;
        for (label, mut score) in cases {
            for (n, topk) in [(67, 3), (2050, 2048), (4097, 2048), (20_003, 2048)] {
                let ld = usize::next_multiple_of(n, 4);
                let scores: Vec<f32> = (0..rows * ld).map(|_| score()).collect();
                let d_scores = g.upload(scores.iter().map(|v| v.to_le_bytes()));
                let pos = g.upload([((n - rows) as i32).to_le_bytes()].into_iter());
                let selected = DeviceBuffer::alloc(rows * topk * 4).unwrap();
                let from = (ptr(&d_scores), ld);
                g.k.indexer_topk(&g.st, from, ptr(&pos), 0, topk, ptr(&selected), rows)
                    .unwrap();
                let got = g.download(&selected).into_iter().map(i32::from_le_bytes);
                let got: Vec<i32> = got.collect();
                for r in 0..rows {
                    let want = stable_topk(&scores[r * ld..][..n - rows + r + 1], topk);
                    assert!(
                        got[r * topk..][..want.len()] == want,
                        "{label}: {n} keys, top {topk}, row {r}"
                    );
                }
            }
        }
    }

    /// Scores and selections of the tensor-core kernel against the scalar one at the published
    /// size. Small integers sum without rounding, so there both kernels must agree bit for bit,
    /// ties included. On noise a dot product may round differently, so a selection may differ
    /// only in keys whose scores lie that close to the last one taken.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_indexer_tc_matches_scalar_and_bench() {
        const TOLERANCE: f32 = 4e-6;
        let g = Gpu::new();
        let ptr = DeviceBuffer::as_device_ptr;
        let (heads, dim, topk, max_rows, most) = (4, 128, 2048, 64, 70_000usize);
        let ld = most.next_multiple_of(4);
        let zero = g.upload([0i32.to_le_bytes()].into_iter());
        let scratch = [(); 2].map(|_| DeviceBuffer::alloc(max_rows * ld * 4).unwrap());
        let picks = [(); 2].map(|_| DeviceBuffer::alloc(max_rows * topk * 4).unwrap());
        let mut next = random(17);
        for exact in [true, false] {
            let mut values = |n: usize| -> Vec<f32> {
                let mut value = || match exact {
                    true => (next() % 5) as f32 - 2.0,
                    false => (next() % 4096) as f32 / 2048.0 - 1.0,
                };
                (0..n).map(|_| value()).collect()
            };
            // Repeated keys tie exactly.
            let distinct = if exact { 5000 } else { most };
            let patterns = values(distinct * dim);
            let keys: Vec<f32> = (0..most)
                .flat_map(|j| &patterns[(j * 7919 % distinct) * dim..][..dim])
                .copied()
                .collect();
            let d_keys = g.upload_bf16(&keys);
            let cache = DeviceBuffer::alloc(most * indexer_row_bytes(dim)).unwrap();
            let from = (ptr(&d_keys), dim);
            g.k.indexer_k_write(&g.st, from, ptr(&cache), ptr(&zero), most, dim)
                .unwrap();
            let d_q = g.upload_bf16(&values(max_rows * heads * dim));
            let d_w = g.upload_bf16(&[1.0, 0.5, 0.25, 2.0].repeat(max_rows));
            let query = IndexerQuery {
                q: ptr(&d_q),
                ld_q: heads * dim,
                weights: ptr(&d_w),
                ld_w: heads,
                keys: ptr(&cache),
                heads,
                dim,
                row0: 0,
                // Set for each launch below.
                fast_indexer: false,
            };
            for n in [128, 2048, 2049, 4096, 16_384, most] {
                for rows in [1, 4, 16, 32, 64] {
                    let label = format!("exact {exact}, {n} keys, {rows} rows");
                    let pos = g.upload([((n - rows) as i32).to_le_bytes()].into_iter());
                    let pos = ptr(&pos);
                    let [scored, picked] = [&scratch, &picks].map(|b| [ptr(&b[0]), ptr(&b[1])]);
                    let score = |tc: bool| {
                        let to = (scored[tc as usize], ld);
                        g.k.indexer_score_on(&g.st, tc, query, pos, topk, to, n, rows)
                            .unwrap();
                    };
                    let select = |tc: bool| {
                        let (from, to) = ((scored[tc as usize], ld), picked[tc as usize]);
                        g.k.indexer_topk(&g.st, from, pos, 0, topk, to, rows)
                            .unwrap();
                    };
                    for tc in [false, true] {
                        score(tc);
                        select(tc);
                    }
                    let scores = scratch.each_ref().map(|b| -> Vec<f32> {
                        g.download(b).into_iter().map(f32::from_le_bytes).collect()
                    });
                    let selected = picks.each_ref().map(|b| -> Vec<i32> {
                        g.download(b).into_iter().map(i32::from_le_bytes).collect()
                    });
                    let mut swapped = 0;
                    for r in 0..rows {
                        let visible = n - rows + r + 1;
                        let [scalar, tc] = scores.each_ref().map(|s| &s[r * ld..][..visible]);
                        let [from_scalar, from_tc] = selected
                            .each_ref()
                            .map(|s| &s[r * topk..][..visible.min(topk)]);
                        if visible <= topk {
                            let all: Vec<i32> = (0..visible as i32).collect();
                            assert!(from_scalar == all && from_tc == all, "{label}, row {r}");
                            continue;
                        }
                        assert!(from_scalar == stable_topk(scalar, topk), "{label}, row {r}");
                        assert!(from_tc == stable_topk(tc, topk), "{label}, row {r}");
                        if exact {
                            let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
                            assert!(scalar.iter().zip(tc).all(same), "{label}, row {r}");
                            assert!(from_scalar == from_tc, "{label}, row {r}");
                            continue;
                        }
                        let scale = scalar.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        let slack = scale * TOLERANCE;
                        let close = |(a, b): (&f32, &f32)| (a - b).abs() <= slack;
                        assert!(scalar.iter().zip(tc).all(close), "{label}, row {r}");
                        let at = |&i: &i32| scalar[i as usize];
                        let last = from_scalar.iter().map(at).fold(f32::INFINITY, f32::min);
                        for i in from_tc {
                            if from_scalar.binary_search(i).is_err() {
                                swapped += 1;
                                assert!(last - at(i) <= 2.0 * slack, "{label}, row {r}, key {i}");
                            }
                        }
                    }
                    if !exact && n > topk {
                        let pairs = rows * topk;
                        eprintln!("indexer {label}: {swapped} of {pairs} picks swapped");
                    }
                    if exact || n != most {
                        continue;
                    }
                    let ms = |run: &dyn Fn()| {
                        const RUNS: u32 = 50;
                        run();
                        g.st.synchronize().unwrap();
                        let start = std::time::Instant::now();
                        (0..RUNS).for_each(|_| run());
                        g.st.synchronize().unwrap();
                        start.elapsed().as_secs_f64() * 1e3 / RUNS as f64
                    };
                    let (scalar, tc) = (ms(&|| score(false)), ms(&|| score(true)));
                    let top = ms(&|| select(true));
                    eprintln!(
                        "indexer {n} keys, {rows} rows: scalar {scalar:.3} ms, tensor cores \
                         {tc:.3} ms ({:.2}x), top-k {top:.3} ms",
                        scalar / tc
                    );
                }
            }
        }
    }

    /// The BF16 cache of the MTP layer, over all keys and over a selection.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_bf16_attention_matches_a_direct_softmax() {
        let g = Gpu::new();
        let (heads, hd, topk, prefix, rows) = (3, 256, 40, 37, 6);
        let mut next = random(3);
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| f32::from_bits((bf16((next() % 4096) as f32 / 2048.0 - 1.0) as u32) << 16))
                .collect()
        };
        let total = prefix + rows;
        let (k, v, q) = (
            noise(total * hd),
            noise(total * hd),
            noise(rows * heads * hd),
        );
        let [d_k, d_v, d_q] = [&k, &v, &q].map(|x| g.upload_bf16(x));
        let cache = DeviceBuffer::alloc(total * 4 * hd).unwrap();
        // Written in two launches, the second one at a nonzero position.
        for (start, n) in [(0, prefix), (prefix, rows)] {
            let pos = g.upload([(start as i32).to_le_bytes()].into_iter());
            let at = |b: &DeviceBuffer| b.as_device_ptr() + (start * hd * 2) as u64;
            let (cache, pos) = (cache.as_device_ptr(), pos.as_device_ptr());
            g.k.kv_write_bf16(&g.st, at(&d_k), at(&d_v), hd, cache, pos, n, hd)
                .unwrap();
            g.st.synchronize().unwrap();
        }
        let pick = |r: usize, i: usize| (i * 3 + r) % (prefix + r + 1);
        let selected = (0..rows).flat_map(|r| (0..topk).map(move |i| pick(r, i) as i32));
        let selected = g.upload(selected.map(i32::to_le_bytes));
        let pos = g.upload([(prefix as i32).to_le_bytes()].into_iter());
        let out = DeviceBuffer::alloc(rows * heads * hd * 2).unwrap();
        let input = MqaIn {
            q: d_q.as_device_ptr(),
            ld_q: heads * hd,
            cache: cache.as_device_ptr(),
            selected: selected.as_device_ptr(),
            topk,
            heads,
            head_dim: hd,
        };
        g.k.attn_bf16(&g.st, input, pos.as_device_ptr(), out.as_device_ptr(), rows)
            .unwrap();
        let got = g.download_bf16(&out);
        for r in 0..rows {
            let visible = prefix + r + 1;
            let keys: Vec<usize> = if visible > topk {
                (0..topk).map(|i| pick(r, i)).collect()
            } else {
                (0..visible).collect()
            };
            for h in 0..heads {
                let q = &q[(r * heads + h) * hd..][..hd];
                let weight = |&j: &usize| {
                    let dot = q
                        .iter()
                        .zip(&k[j * hd..])
                        .map(|(a, b)| (a * b) as f64)
                        .sum::<f64>();
                    (dot / (hd as f64).sqrt()).exp()
                };
                let weights: Vec<f64> = keys.iter().map(weight).collect();
                let total: f64 = weights.iter().sum();
                for c in 0..hd {
                    let sum: f64 = keys
                        .iter()
                        .zip(&weights)
                        .map(|(j, w)| w * v[j * hd + c] as f64)
                        .sum();
                    let (want, got) = (sum / total, got[(r * heads + h) * hd + c] as f64);
                    assert!(
                        (got - want).abs() < 4e-3,
                        "row {r} head {h} channel {c}: {got} vs {want}"
                    );
                }
            }
        }
    }

    fn rms_normed(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let mean = x.iter().map(|v| (v * v) as f64).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (mean as f32 + eps).sqrt();
        x.iter().zip(weight).map(|(x, w)| x * inv * w).collect()
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{label}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 0.01 * w.abs() + 1e-6,
                "{label} {i}: {g} vs {w}"
            );
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mtp_fusion_and_single_stream_match_the_formulas() {
        let g = Gpu::new();
        let (dim, rows, vocab, eps) = (3072, 3, 7, 1e-5);
        let mut next = random(4);
        let mut noise =
            |n: usize| -> Vec<f32> { (0..n).map(|_| (next() % 256) as f32 / 64.0 - 2.0).collect() };
        let (table, mut h) = (noise(vocab * dim), noise(rows * dim));
        // An unknown hidden state is a zero row.
        h[dim..2 * dim].fill(0.0);
        let (norm_a, norm_b) = (noise(dim), noise(dim));
        let tokens = [6u32, 0, 3];
        let d_tokens = g.upload(tokens.iter().map(|t| t.to_le_bytes()));
        let [d_table, d_h] = [&table, &h].map(|x| g.upload_bf16(x));
        let [d_a, d_b] = [&norm_a, &norm_b].map(|x| g.upload(x.iter().map(|v| v.to_le_bytes())));
        let ptr = DeviceBuffer::as_device_ptr;
        let out = DeviceBuffer::alloc(rows * dim * 4).unwrap();
        let norms = (ptr(&d_a), ptr(&d_b));
        let (tokens_at, table_at, h_at) = (ptr(&d_tokens), ptr(&d_table), ptr(&d_h));
        g.k.mtp_concat_norm(
            &g.st,
            tokens_at,
            table_at,
            h_at,
            norms,
            ptr(&out),
            rows,
            dim,
            eps,
        )
        .unwrap();
        let want: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let mut row = rms_normed(&table[tokens[r] as usize * dim..][..dim], &norm_a, eps);
                row.extend(rms_normed(&h[r * dim..][..dim], &norm_b, eps));
                row
            })
            .collect();
        assert_close("concat", &g.download_bf16(&out), &want);

        let (residual, update, extra) = (noise(rows * dim), noise(rows * dim), noise(rows * dim));
        for with_extra in [false, true] {
            let [d_r, d_u, d_e] = [&residual, &update, &extra].map(|x| g.upload_bf16(x));
            let out = DeviceBuffer::alloc(rows * dim * 2).unwrap();
            let updates = (ptr(&d_u), if with_extra { ptr(&d_e) } else { 0 });
            g.k.mtp_single_add_rmsnorm(
                &g.st,
                ptr(&d_r),
                updates,
                ptr(&d_a),
                ptr(&out),
                rows,
                dim,
                eps,
            )
            .unwrap();
            let sum: Vec<f32> = (0..rows * dim)
                .map(|i| residual[i] + update[i] + if with_extra { extra[i] } else { 0.0 })
                .collect();
            assert_close("residual", &g.download_bf16(&d_r), &sum);
            let want: Vec<f32> = sum
                .chunks(dim)
                .flat_map(|row| rms_normed(row, &norm_a, eps))
                .collect();
            assert_close("normed", &g.download_bf16(&out), &want);
        }
    }

    /// Every GEMV size and block shape gives a row the same bits.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_gemv_rows_do_not_depend_on_the_launch() {
        let g = Gpu::new();
        let k = 3072;
        let mut next = random(6);
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| (next() % 4096) as f32 / 1024.0 - 2.0)
                .collect()
        };
        let ptr = DeviceBuffer::as_device_ptr;
        // One matrix per block shape; the first rows of each are the same.
        let (weight, x) = (noise(4000 * k), noise(GEMV_ROWS * k));
        let (d_weight, d_x) = (g.upload_bf16(&weight), g.upload_bf16(&x));
        let run = |row0: usize, rows: usize, n: usize| {
            let y = DeviceBuffer::alloc(rows * n * 4).unwrap();
            let from = (ptr(&d_x) + (row0 * k * 2) as u64, k);
            let to = (ptr(&y), n);
            g.k.dense(&g.st, from, ptr(&d_weight), to, rows, n, k, DenseOut::F32)
                .unwrap();
            g.download::<4>(&y)
        };
        let single: Vec<_> = (0..GEMV_ROWS).map(|r| run(r, 1, 4000)).collect();
        for n in [500, 768, 2000, 4000] {
            for rows in 1..=GEMV_ROWS {
                let got = run(0, rows, n);
                for (r, row) in got.chunks(n).enumerate() {
                    assert!(row == &single[r][..n], "{n} weight rows, row {r} of {rows}");
                }
            }
        }
    }

    /// E4M3FN with round-to-nearest-even, for |x| <= 448, like `f32_to_e4m3fn` of bare-model.
    fn e4m3(x: f32) -> u8 {
        let sign = ((x.to_bits() >> 24) & 0x80) as u8;
        let magnitude = x.abs();
        if magnitude < 2f32.powi(-6) {
            return sign | (magnitude * 512.0).round_ties_even() as u8;
        }
        let bits = magnitude.to_bits();
        let rounded = (bits + 0x7_FFFF + ((bits >> 20) & 1)) >> 20;
        sign | (rounded - (120 << 3)) as u8
    }

    /// The CPU rules of bare-model's `nemochonk_mxfp8.rs`: values and UE8M0 exponents of a
    /// matrix, with the given scales or, without any, dynamic ones.
    fn mxfp8(weight: &[f32], qscale: Option<&[f32]>) -> (Vec<u8>, Vec<u8>) {
        let (mut data, mut scales) = (Vec::new(), Vec::new());
        for (b, block) in weight.chunks(MX_BLOCK).enumerate() {
            let exponent = match qscale {
                Some(qscale) => qscale[b].to_bits() >> 23,
                None => {
                    let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let bits = (amax / 448.0).to_bits();
                    let (exp, mant) = ((bits >> 23) & 0xFF, bits & 0x7F_FFFF);
                    let up = mant != 0 && (exp != 0 || mant > 0x40_0000);
                    (exp + u32::from(up)).min(254)
                }
            };
            let scale = match exponent {
                0 => 2f32.powi(-127),
                e => f32::from_bits(e << 23),
            };
            data.extend(block.iter().map(|v| e4m3((v * (1.0 / scale)).clamp(-448.0, 448.0))));
            scales.push(exponent as u8);
        }
        (data, scales)
    }

    /// Both quantizers give the CPU's bytes, and the MXFP8 linears follow the BF16 ones, at
    /// every GEMV size and on tensor cores with a partial (16) and a full tile of rows (96).
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mxfp8_kernels_match_bf16_reference() {
        let g = Gpu::new();
        let ptr = DeviceBuffer::as_device_ptr;
        let bytes = |b: &DeviceBuffer| g.download::<1>(b).concat();
        let (n, k) = (1536usize, 3072usize);
        let blocks = k / MX_BLOCK;
        let mut next = random(8);
        let mut noise = |n: usize, scale: f32| -> Vec<f32> {
            let unit = |v: u64| (v % 65536) as f32 / 32768.0 - 1.0;
            let bits = |v: f32| f32::from_bits((bf16(v) as u32) << 16);
            (0..n).map(|_| bits(unit(next()) * scale)).collect()
        };

        // Unit-scale outputs for unit-scale inputs.
        let mut weight = noise(n * k, 1.0 / (k as f32).sqrt());
        // Some blocks of zeros, and some of a much larger and smaller range.
        weight[..MX_BLOCK].fill(0.0);
        weight[5 * MX_BLOCK] = -0.0;
        let edge: Vec<f32> = [448.0, -448.0, 1e6, -1e6, 1e-30, 0.0, 449.0, 464.0]
            .map(|v: f32| f32::from_bits((bf16(v) as u32) << 16))
            .repeat(MX_BLOCK / 8);
        let small: Vec<f32> = edge.iter().map(|v| v * 2f32.powi(-20)).collect();

        // The scales a checkpoint ships: the power of two at or above amax / 448.
        let ceil_pow2 = |v: f32| f32::from_bits((v.to_bits() + 0x7F_FFFF) & 0x7F80_0000);
        let shipped = |weight: &[f32]| -> Vec<f32> {
            let amax = |b: &[f32]| b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = |b| ceil_pow2(amax(b) / 448.0).max(2f32.powi(-20));
            weight.chunks(MX_BLOCK).map(scale).collect()
        };
        let edges = [edge.clone(), small.clone(), edge, small].concat();
        // Scale 1 saturates the large values.
        let edge_scales = vec![1.0, 2f32.powi(-20), 2f32.powi(-3), 2.0];
        let quantized = |weight: &[f32], qscale: &[f32], n: usize, k: usize| {
            let alloc = |bytes: usize| DeviceBuffer::alloc(bytes).unwrap();
            let src = g.upload_bf16(weight);
            let scales = g.upload(qscale.iter().map(|v| v.to_le_bytes()));
            let out = [alloc(n * k), alloc(qscale.len())];
            g.k.quantize_mxfp8_scaled(
                &g.st, ptr(&src), ptr(&scales), ptr(&out[0]), ptr(&out[1]), n, k,
            )
            .unwrap();
            let (data, exponents) = mxfp8(weight, Some(qscale));
            assert!(bytes(&out[0]) == data, "scaled values [{n}, {k}]");
            assert!(bytes(&out[1]) == exponents, "scaled exponents [{n}, {k}]");
            let dynamic = [alloc(n * k), alloc(qscale.len())];
            g.k.quantize_mxfp8_dynamic(&g.st, ptr(&src), ptr(&dynamic[0]), ptr(&dynamic[1]), n, k)
                .unwrap();
            let (data, exponents) = mxfp8(weight, None);
            assert!(bytes(&dynamic[0]) == data, "dynamic values [{n}, {k}]");
            assert!(bytes(&dynamic[1]) == exponents, "dynamic exponents [{n}, {k}]");
            (src, out, dynamic)
        };
        quantized(&edges, &edge_scales, 2, 2 * MX_BLOCK);
        let (d_weight, scaled, dynamic) = quantized(&weight, &shipped(&weight), n, k);
        assert_eq!(scaled[1].len_bytes(), n * blocks);

        let x = noise(96 * k, 1.0);
        let d_x = g.upload_bf16(&x);
        let floats = |y: &DeviceBuffer| -> Vec<f32> {
            g.download::<4>(y).into_iter().map(f32::from_le_bytes).collect()
        };
        for (name, w) in [("scaled", &scaled), ("dynamic", &dynamic)] {
            let mut first_row = Vec::new();
            for rows in [1, 4, 8, 16, 96] {
                let [want, got] = [0, 1].map(|_| DeviceBuffer::alloc(rows * n * 4).unwrap());
                let (from, out) = ((ptr(&d_x), k), DenseOut::F32);
                g.k.dense(&g.st, from, ptr(&d_weight), (ptr(&want), n), rows, n, k, out)
                    .unwrap();
                let weight = (ptr(&w[0]), ptr(&w[1]));
                g.k.dense_mxfp8(&g.st, from, weight, (ptr(&got), n), rows, n, k, out)
                    .unwrap();
                let (want, got) = (floats(&want), floats(&got));
                let (mut gw, mut gg, mut ww, mut worst) = (0f64, 0f64, 0f64, 0f32);
                for (&g, &w) in got.iter().zip(&want) {
                    gw += g as f64 * w as f64;
                    gg += g as f64 * g as f64;
                    ww += w as f64 * w as f64;
                    worst = worst.max((g - w).abs());
                }
                let cosine = gw / (gg * ww).sqrt();
                eprintln!("{name}, {rows} rows: cosine {cosine:.6}, max |diff| {worst:.5}");
                assert!(cosine > 0.9995, "{name}, {rows} rows: cosine {cosine}");
                assert!(worst < 5e-2, "{name}, {rows} rows: max |diff| {worst}");
                if rows == 1 {
                    first_row = got;
                } else if rows <= GEMV_ROWS {
                    assert!(got[..n] == first_row, "{name}: row 0 of {rows}");
                }
            }
        }
    }

    /// Tokens that share experts get the bits they get alone, whatever the job size of the scalar
    /// kernels. The tensor cores come close to them.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_grouped_experts_equal_single_tokens_bitwise() {
        let g = Gpu::new();
        let shape = MoeShape {
            experts: 24,
            topk: 10,
            latent: 768,
            hidden: 4096,
        };
        let (e, topk, latent, hidden) = (shape.experts, shape.topk, shape.latent, shape.hidden);
        let mut next = random(7);
        let ptr = DeviceBuffer::as_device_ptr;
        let cells = e * latent * hidden;
        let packed: [Vec<u8>; 2] =
            std::array::from_fn(|_| (0..cells / 2).map(|_| next() as u8).collect());
        let scales: [Vec<u8>; 2] =
            std::array::from_fn(|_| (0..cells / 32).map(|_| 118 + (next() % 6) as u8).collect());
        let packed = packed.map(|b| g.upload(b.into_iter().map(|b| [b])));
        let scales = scales.map(|b| g.upload(b.into_iter().map(|b| [b])));
        let experts: [MxExperts; 2] = std::array::from_fn(|i| MxExperts {
            packed: ptr(&packed[i]),
            scales: ptr(&scales[i]),
        });
        // Past 12 tokens the pair sort leaves its small path, and past 8 a job can be full.
        let most = 20;
        let x: Vec<f32> = (0..most * latent)
            .map(|_| (next() % 256) as f32 / 128.0 - 1.0)
            .collect();
        let ids: Vec<i32> = (0..most)
            .flat_map(|_| {
                let first = next() as usize % e;
                (0..topk).map(move |i| ((first + 7 * i) % e) as i32)
            })
            .collect();
        let weights: Vec<f32> = (0..most * topk)
            .map(|_| (next() % 1000) as f32 / 1000.0)
            .collect();
        let d_x = g.upload_bf16(&x);
        let d_ids = g.upload(ids.iter().map(|v| v.to_le_bytes()));
        let d_weights = g.upload(weights.iter().map(|v| v.to_le_bytes()));
        let run = |row0: usize, rows: usize, grouped: bool| {
            let pairs = rows * topk;
            let alloc = |bytes: usize| DeviceBuffer::alloc(bytes).unwrap();
            let (order, records) = (alloc(pairs * 4), alloc(max_moe_jobs(pairs, e) * 16));
            let (n_jobs, h) = (alloc(4), alloc(pairs * hidden * 2));
            let (y, out) = (alloc(pairs * latent * 2), alloc(rows * latent * 2));
            let from = |b: &DeviceBuffer, bytes: usize| ptr(b) + (row0 * bytes) as u64;
            let (x, ids) = (from(&d_x, latent * 2), from(&d_ids, topk * 4));
            let weights = from(&d_weights, topk * 4);
            let jobs = grouped.then(|| MoeJobs {
                order: ptr(&order),
                jobs: ptr(&records),
                n_jobs: ptr(&n_jobs),
            });
            if let Some(jobs) = jobs {
                g.k.moe_align(&g.st, ids, jobs, rows, shape).unwrap();
            }
            let [w1, w2] = experts;
            let (h, y) = (ptr(&h), ptr(&y));
            g.k.moe_w1(&g.st, x, ids, jobs, w1, h, rows, shape, 16.0)
                .unwrap();
            g.k.moe_w2(&g.st, h, ids, jobs, w2, y, rows, shape).unwrap();
            g.k.moe_reduce(&g.st, y, weights, ptr(&out), rows, shape)
                .unwrap();
            g.download::<2>(&out)
        };
        let single: Vec<_> = (0..most).map(|r| run(r, 1, false)).collect();
        assert!(single.iter().flatten().any(|v| *v != [0, 0]));
        for rows in [1, 2, 3, 4, 5, GEMV_ROWS] {
            let got = run(0, rows, true);
            assert!(got == single[..rows].concat(), "{rows} tokens, grouped");
        }
        let floats = |v: &[[u8; 2]]| -> Vec<f32> {
            let bits = v.iter().map(|&b| u16::from_le_bytes(b) as u32);
            bits.map(|b| f32::from_bits(b << 16)).collect()
        };
        let mut longest: Vec<[u8; 2]> = Vec::new();
        for rows in [most, 13, 12, 9] {
            let got = run(0, rows, true);
            let (_, cosine) = difference(&floats(&got), &floats(&single[..rows].concat()));
            assert!(cosine > 0.99999, "{rows} tokens, grouped: cosine {cosine}");
            // A token's bits do not depend on the others, as on the scalar kernels.
            if longest.is_empty() {
                longest = got;
            } else {
                assert!(got == longest[..got.len()], "{rows} tokens, tensor cores");
            }
        }
        assert!(
            run(0, 4, false) == single[..4].concat(),
            "4 tokens, ungrouped"
        );
    }

    /// Largest absolute difference, and the cosine.
    fn difference(got: &[f32], want: &[f32]) -> (f32, f64) {
        assert_eq!(got.len(), want.len());
        let (mut worst, mut gw, mut gg, mut ww) = (0f32, 0f64, 0f64, 0f64);
        for (&g, &w) in got.iter().zip(want) {
            assert!(g.is_finite() && w.is_finite(), "{g} vs {w}");
            worst = worst.max((g - w).abs());
            gw += g as f64 * w as f64;
            gg += g as f64 * g as f64;
            ww += w as f64 * w as f64;
        }
        (worst, gw / (gg * ww).sqrt())
    }

    /// Both expert matrices on tensor cores against the 8-pair kernels, with jobs that fill any
    /// part of a tile.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mxfp4_moe_tc_matches_scalar_r8() {
        let g = Gpu::new();
        let (rows, topk, latent, hidden) = (128, 10, 768, 4096);
        // Pairs of each expert. Those past 64 also leave a second job of the rest.
        let counts = [
            1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48, 49, 56, 63, 64, 65, 128,
            128, 100, 97, 80, 72, 20, 10, 7, 6,
        ];
        let shape = MoeShape {
            experts: counts.len(),
            topk,
            latent,
            hidden,
        };
        let pairs = rows * topk;
        assert_eq!((shape.experts, counts.iter().sum::<usize>()), (32, pairs));
        // Dealing each expert to consecutive tokens gives every token `topk` distinct experts.
        let mut ids = vec![Vec::new(); rows];
        let dealt = counts.iter().enumerate();
        for (at, e) in dealt.flat_map(|(e, &n)| vec![e as i32; n]).enumerate() {
            ids[at % rows].push(e);
        }
        let d_ids = g.upload(ids.concat().into_iter().map(i32::to_le_bytes));

        let mut next = random(9);
        let ptr = DeviceBuffer::as_device_ptr;
        let cells = shape.experts * latent * hidden;
        // Scales that keep the results around 1 at most, where a BF16 step is below 0.01.
        let matrices = [117u64, 122].map(|scale| {
            let packed = g.upload((0..cells / 2).map(|_| [next() as u8]));
            let scales = g.upload((0..cells / 32).map(|_| [(scale + next() % 3) as u8]));
            (packed, scales)
        });
        let [w1, w2] = matrices.each_ref().map(|(packed, scales)| MxExperts {
            packed: ptr(packed),
            scales: ptr(scales),
        });
        let x: Vec<f32> = (0..rows * latent)
            .map(|_| (next() % 256) as f32 / 128.0 - 1.0)
            .collect();
        let d_x = g.upload_bf16(&x);

        let alloc = |bytes: usize| DeviceBuffer::alloc(bytes).unwrap();
        // Both read the same input: `h_in`, or what they write to `h` if it is 0.
        let run = |tensor_cores: bool, h_in: u64| {
            let (order, n_jobs) = (alloc(pairs * 4), alloc(4));
            let records = alloc(max_moe_jobs(pairs, shape.experts) * MOE_JOB_BYTES);
            let (h, y) = (alloc(pairs * hidden * 2), alloc(pairs * latent * 2));
            let (st, ids, tc) = (&g.st, ptr(&d_ids), tensor_cores);
            let jobs = MoeJobs {
                order: ptr(&order),
                jobs: ptr(&records),
                n_jobs: ptr(&n_jobs),
            };
            g.k.moe_align_on(tc, st, ids, jobs, rows, shape).unwrap();
            let (x, jobs) = (ptr(&d_x), Some(jobs));
            g.k.moe_w1_on(tc, st, x, ids, jobs, w1, ptr(&h), rows, shape, 16.0)
                .unwrap();
            let from = if h_in == 0 { ptr(&h) } else { h_in };
            g.k.moe_w2_on(tc, st, from, ids, jobs, w2, ptr(&y), rows, shape)
                .unwrap();
            let n = i32::from_le_bytes(g.download::<4>(&n_jobs)[0]) as usize;
            (h, g.download_bf16(&y), n)
        };
        let (h_scalar, y_scalar, scalar_jobs) = run(false, 0);
        let (h, y, jobs) = run(true, ptr(&h_scalar));
        let split = |size: usize| counts.iter().map(|n| n.div_ceil(size)).sum::<usize>();
        assert_eq!((scalar_jobs, jobs), (split(8), split(64)));
        let (h_scalar, h) = (g.download_bf16(&h_scalar), g.download_bf16(&h));
        for (label, got, want) in [("w1_act", &h, &h_scalar), ("w2", &y, &y_scalar)] {
            let (worst, cosine) = difference(got, want);
            eprintln!("{label}: max |diff| {worst:.6}, cosine {cosine:.8}");
            assert!(worst <= 1e-2, "{label}: max |diff| {worst}");
            assert!(cosine > 0.99999, "{label}: cosine {cosine}");
        }
    }

    /// The chunkwise recurrence against the token-by-token one, for whole chunks and with a
    /// partial last one.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_gdp_chunk_matches_serial() {
        let g = Gpu::new();
        let shape = GdpShape {
            heads: 24,
            k_dim: 128,
            v_dim: 64,
            householder: 3,
        };
        let (heads, channels, most) = (shape.heads, shape.conv_dim(), 128);
        let mut next = random(10);
        let mut noise = |n: usize, low: f32, high: f32| -> Vec<f32> {
            let unit = (0..n).map(|_| (next() % 65536) as f32 / 65536.0);
            unit.map(|u| low + (high - low) * u).collect()
        };
        let ptr = DeviceBuffer::as_device_ptr;
        let ld_gates = heads * (1 + shape.householder);
        let d_qkv = g.upload_bf16(&noise(most * channels, -1.0, 1.0));
        let d_gates = g.upload_bf16(&noise(most * ld_gates, -2.0, 2.0));
        let floats = |v: Vec<f32>| g.upload(v.into_iter().map(f32::to_le_bytes));
        // Heads that forget within a few tokens, and heads that hardly forget.
        let (a_log, dt_bias) = (
            floats(noise(heads, -4.0, 1.0)),
            floats(noise(heads, -3.0, 0.0)),
        );
        let start = noise(heads * shape.v_dim * shape.k_dim, -0.5, 0.5);
        let input = GdpIn {
            qkv: ptr(&d_qkv),
            ld_qkv: channels,
            decay: ptr(&d_gates),
            beta: ptr(&d_gates) + (heads * 2) as u64,
            ld_gates,
            a_log: ptr(&a_log),
            dt_bias: ptr(&dt_bias),
        };
        for rows in [most, 73] {
            let run = |chunks: bool| {
                let state = floats(start.clone());
                let out = DeviceBuffer::alloc(rows * shape.out_dim() * 2).unwrap();
                let (to, st) = (ptr(&out), &g.st);
                g.k.gdp_recurrence_on(chunks, st, input, ptr(&state), 0, to, rows, shape)
                    .unwrap();
                let state = g.download(&state).into_iter().map(f32::from_le_bytes);
                (g.download_bf16(&out), state.collect::<Vec<f32>>())
            };
            assert!(gdp_in_chunks(rows, 0, shape));
            let (serial, chunk) = (run(false), run(true));
            for (label, got, want) in [("o", &chunk.0, &serial.0), ("state", &chunk.1, &serial.1)] {
                let (worst, cosine) = difference(got, want);
                eprintln!("{rows} rows, {label}: max |diff| {worst:.6}, cosine {cosine:.8}");
                assert!(worst < 5e-3, "{rows} rows, {label}: max |diff| {worst}");
            }
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_shortlist_head_equals_the_full_head_bitwise() {
        let g = Gpu::new();
        let (vocab, k) = (5000, 3072);
        let mut next = random(5);
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| (next() % 4096) as f32 / 1024.0 - 2.0)
                .collect()
        };
        let (weight, h) = (g.upload_bf16(&noise(vocab * k)), g.upload_bf16(&noise(k)));
        let ids: Vec<u32> = (0..vocab as u32).filter(|i| i % 7 == 3).collect();
        let d_ids = g.upload(ids.iter().map(|i| i.to_le_bytes()));
        let full = DeviceBuffer::alloc(vocab * 4).unwrap();
        let short = DeviceBuffer::alloc(ids.len() * 4).unwrap();
        let scratch = g.upload([[0u8; ARGMAX_SCRATCH_BYTES]].into_iter());
        let best = DeviceBuffer::alloc(8).unwrap();
        let ptr = DeviceBuffer::as_device_ptr;
        let (x, y) = ((ptr(&h), k), (ptr(&full), vocab));
        g.k.dense(&g.st, x, ptr(&weight), y, 1, vocab, k, DenseOut::F32)
            .unwrap();
        let (n, ids_at, short_at) = (ids.len(), ptr(&d_ids), ptr(&short));
        g.k.lm_head_shortlist(&g.st, ptr(&h), ptr(&weight), ids_at, short_at, n, k)
            .unwrap();
        g.k.argmax_mapped(&g.st, short_at, n, ids_at, ptr(&scratch), ptr(&best))
            .unwrap();
        let (full, short) = (g.download::<4>(&full), g.download::<4>(&short));
        for (id, logit) in ids.iter().zip(&short) {
            assert_eq!(*logit, full[*id as usize], "token {id}");
        }
        let logit = |id: u32| f32::from_le_bytes(full[id as usize]);
        let want = ids
            .iter()
            .copied()
            .reduce(|a, b| if logit(b) > logit(a) { b } else { a })
            .unwrap();
        assert_eq!(u32::from_le_bytes(g.download::<4>(&best)[0]), want);
    }
    /// Q4 logits point the same way as the BF16 head's and choose the same token, also when the
    /// last warp has fewer than 4 rows.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_q4_lm_head_matches_bf16_closely() {
        let g = Gpu::new();
        let (most, k, winner, zero) = (4096, 3072, 2741, 17);
        let mut next = random(8);
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| (next() % 4096) as f32 / 1024.0 - 2.0)
                .collect()
        };
        // One row leans towards the hidden state, enough to win clearly but too little to
        // dominate the cosine. Another is zero, and so are its scales.
        let (mut weight, h) = (noise(most * k), noise(k));
        for (w, h) in weight[winner * k..][..k].iter_mut().zip(&h) {
            *w += 0.2 * h;
        }
        weight[zero * k..][..k].fill(0.0);
        let (d_weight, d_h) = (g.upload_bf16(&weight), g.upload_bf16(&h));
        let ptr = DeviceBuffer::as_device_ptr;
        let argmax = |y: &[f32]| (0..y.len()).max_by(|&a, &b| y[a].total_cmp(&y[b]));
        for vocab in [most, most - 3] {
            let (packed, scales) = q4_head_bytes(vocab, k);
            let packed = DeviceBuffer::alloc(packed).unwrap();
            let scales = DeviceBuffer::alloc(scales).unwrap();
            let full = DeviceBuffer::alloc(vocab * 4).unwrap();
            let q4 = DeviceBuffer::alloc(vocab * 4).unwrap();
            let (x, y) = ((ptr(&d_h), k), (ptr(&full), vocab));
            g.k.dense(&g.st, x, ptr(&d_weight), y, 1, vocab, k, DenseOut::F32)
                .unwrap();
            let (p, s) = (ptr(&packed), ptr(&scales));
            g.k.quantize_lm_head_q4(&g.st, ptr(&d_weight), p, s, vocab, k)
                .unwrap();
            g.k.lm_head_q4(&g.st, ptr(&d_h), p, s, ptr(&q4), vocab, k)
                .unwrap();
            let floats = |buffer| -> Vec<f32> {
                let bytes = g.download::<4>(buffer).into_iter();
                bytes.map(f32::from_le_bytes).collect()
            };
            let (full, q4) = (floats(&full), floats(&q4));
            let dot = |a: &[f32], b: &[f32]| -> f64 {
                a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum()
            };
            let cosine = dot(&full, &q4) / (dot(&full, &full) * dot(&q4, &q4)).sqrt();
            eprintln!("{vocab} rows: cosine {cosine:.6}");
            assert!(cosine > 0.995, "{vocab} rows: cosine {cosine}");
            assert_eq!(argmax(&full), Some(winner), "{vocab} rows: BF16");
            assert_eq!(argmax(&q4), Some(winner), "{vocab} rows: Q4");
            assert_eq!(q4[zero], 0.0, "{vocab} rows: zero row");
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_dsa_mqa_attn_tc_matches_scalar() {
        let g = Gpu::new();
        let (heads, hd, rows, topk, prefix) = (16, 256, 24, 32, 40);
        let mut next = random(11);
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| f32::from_bits((bf16((next() % 4096) as f32 / 2048.0 - 1.0) as u32) << 16))
                .collect()
        };
        let total = prefix + rows;
        let (k, v, q) = (
            noise(total * hd),
            noise(total * hd),
            noise(rows * heads * hd),
        );
        let [d_k, d_v, d_q] = [&k, &v, &q].map(|x| g.upload_bf16(x));
        let pos_all = g.upload([0i32.to_le_bytes()].into_iter());
        let ptr = DeviceBuffer::as_device_ptr;
        let pick = |r: usize, i: usize| (i * 3 + r) % (prefix + r + 1);
        let selected = (0..rows).flat_map(|r| (0..topk).map(move |i| pick(r, i) as i32));
        let selected = g.upload(selected.map(i32::to_le_bytes));
        let pos_sparse = g.upload([(prefix as i32).to_le_bytes()].into_iter());
        let scale = (hd as f64).powf(-0.5) as f32;

        // BF16 cache
        let bf16_cache = DeviceBuffer::alloc(total * 4 * hd).unwrap();
        g.k.kv_write_bf16(
            &g.st,
            ptr(&d_k),
            ptr(&d_v),
            hd,
            ptr(&bf16_cache),
            ptr(&pos_all),
            total,
            hd,
        )
        .unwrap();
        // FP8 cache
        let fp8_cache = DeviceBuffer::alloc(total * fp8_kv_row_bytes(hd)).unwrap();
        g.k.kv_write_fp8(
            &g.st,
            ptr(&d_k),
            ptr(&d_v),
            hd,
            ptr(&fp8_cache),
            ptr(&pos_all),
            total,
            hd,
        )
        .unwrap();
        g.st.synchronize().unwrap();

        for (label, cache, scalar_fn, tc_fn) in [
            ("bf16", ptr(&bf16_cache), g.k.attn_bf16, g.k.attn_bf16_tc),
            ("fp8", ptr(&fp8_cache), g.k.attn_fp8, g.k.attn_fp8_tc),
        ] {
            for (regime, pos, n_rows) in [
                ("dense", ptr(&pos_all), rows),
                ("sparse", ptr(&pos_sparse), rows),
            ] {
                let out_scalar = DeviceBuffer::alloc(n_rows * heads * hd * 2).unwrap();
                let out_tc = DeviceBuffer::alloc(n_rows * heads * hd * 2).unwrap();
                let make_args = |y: u64| {
                    [
                        Arg::P(ptr(&d_q)),
                        long(heads * hd),
                        Arg::P(cache),
                        Arg::P(ptr(&selected)),
                        int(topk),
                        Arg::P(pos),
                        Arg::P(y),
                        int(n_rows),
                        int(heads),
                        int(hd),
                        Arg::F(scale),
                    ]
                };
                g.k.launch(
                    &g.st,
                    scalar_fn,
                    (heads as u32, n_rows as u32),
                    256,
                    0,
                    make_args(ptr(&out_scalar)),
                )
                .unwrap();
                g.k.launch(
                    &g.st,
                    tc_fn,
                    (n_rows as u32, 1),
                    256,
                    0,
                    make_args(ptr(&out_tc)),
                )
                .unwrap();
                let (got_scalar, got_tc) = (g.download_bf16(&out_scalar), g.download_bf16(&out_tc));
                let worst = got_scalar
                    .iter()
                    .zip(&got_tc)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("dsa mqa {label} {regime}: max |diff| {worst:.6}");
                assert!(
                    worst < 5e-3,
                    "dsa mqa {label} {regime}: max |diff| {worst}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_dense_gemm_short_m_matches_gemv() {
        let g = Gpu::new();
        let (k, n, max_rows) = (3072usize, 512usize, 85usize);
        let mut next = random(19);
        let mut noise = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|_| ((next() % 65536) as f32 / 32768.0 - 1.0) * scale)
                .collect()
        };
        let x = g.upload_bf16(&noise(max_rows * k, 1.0));
        let w = g.upload_bf16(&noise(n * k, (k as f32).powf(-0.5)));
        let ptr = DeviceBuffer::as_device_ptr;
        let download_f32 = |buf: &DeviceBuffer| -> Vec<f32> {
            g.download::<4>(buf)
                .into_iter()
                .map(f32::from_le_bytes)
                .collect()
        };
        for (label, out, elem_bytes) in [
            ("bf16", DenseOut::Bf16, 2usize),
            ("f32", DenseOut::F32, 4usize),
        ] {
            let ref_buf = DeviceBuffer::alloc(max_rows * n * elem_bytes).unwrap();
            for r in 0..max_rows {
                let x_row = ptr(&x) + (r * k * 2) as u64;
                let y_row = ptr(&ref_buf) + (r * n * elem_bytes) as u64;
                g.k.dense(&g.st, (x_row, k), ptr(&w), (y_row, n), 1, n, k, out)
                    .unwrap();
            }
            let want_all = if elem_bytes == 2 {
                g.download_bf16(&ref_buf)
            } else {
                download_f32(&ref_buf)
            };
            for rows in [19usize, 21, 32, 64, 85] {
                assert!(rows > GEMV_ROWS);
                let got_buf = DeviceBuffer::alloc(rows * n * elem_bytes).unwrap();
                g.k.dense(
                    &g.st,
                    (ptr(&x), k),
                    ptr(&w),
                    (ptr(&got_buf), n),
                    rows,
                    n,
                    k,
                    out,
                )
                .unwrap();
                let got = if elem_bytes == 2 {
                    g.download_bf16(&got_buf)
                } else {
                    download_f32(&got_buf)
                };
                let (worst, cosine) = difference(&got, &want_all[..rows * n]);
                eprintln!("dense {label} rows={rows}: max |diff| {worst:.6}, cosine {cosine:.8}");
                assert!(
                    worst < 1e-2,
                    "dense {label} rows={rows}: max |diff| {worst}"
                );
                assert!(
                    cosine > 0.99999,
                    "dense {label} rows={rows}: cosine {cosine}"
                );
            }
        }
    }

    fn ptr(buf: &DeviceBuffer) -> u64 {
        buf.as_device_ptr()
    }

    fn download_f32(g: &Gpu, buf: &DeviceBuffer) -> Vec<f32> {
        g.download::<4>(buf)
            .into_iter()
            .map(f32::from_le_bytes)
            .collect()
    }

    fn e2m1_decode(code: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = LUT[(code & 7) as usize];
        if (code & 8) != 0 { -v } else { v }
    }

    fn ue8m0_f32(e: u8) -> f32 {
        if e == 0 { 2f32.powi(-127) } else { f32::from_bits((e as u32) << 23) }
    }

    fn e4m3_decode(byte: u8) -> f32 {
        let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (byte >> 3) & 0x0f;
        let mant = byte & 0x07;
        if exp == 0 {
            sign * (mant as f32) * 2f32.powi(-9)
        } else if exp == 15 && mant == 7 {
            f32::NAN
        } else {
            sign * (1.0 + (mant as f32) / 8.0) * 2f32.powi(exp as i32 - 7)
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_w8a8_mxfp8_matches_ref() {
        let g = Gpu::new();
        let mut next = random(0x5738_4138_0001);
        let rf = |n: &mut dyn FnMut() -> u64| ((n() >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
        let (rows, n, k) = (137usize, 130usize, 256usize);
        let x: Vec<f32> = (0..rows * k)
            .map(|i| {
                // Asymmetric scale magnitudes across 32-col blocks so scale_vec::1X indexing errors fail loudly.
                let blk = (i % k) / 32;
                let r = i / k;
                rf(&mut next) * if blk.is_multiple_of(2) { 2.0 } else { 0.25 } * if (r % 16) < 8 { 1.0 } else { 4.0 }
            })
            .collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| {
                let blk = (i % k) / 32;
                rf(&mut next) * if blk.is_multiple_of(3) { 3.0 } else { 0.5 }
            })
            .collect();
        let (wq, ws) = mxfp8(&w, None);
        let x_buf = g.upload_bf16(&x);
        let mut wq_buf = DeviceBuffer::alloc(wq.len()).unwrap();
        wq_buf.copy_from_host(&wq, &g.st).unwrap();
        let mut ws_buf = DeviceBuffer::alloc(ws.len()).unwrap();
        ws_buf.copy_from_host(&ws, &g.st).unwrap();
        let aq_buf = DeviceBuffer::alloc(rows * k).unwrap();
        let as_buf = DeviceBuffer::alloc(rows * (k / 32)).unwrap();
        let y_f32_buf = DeviceBuffer::alloc(rows * n * 4).unwrap();
        let y_bf16_buf = DeviceBuffer::alloc(rows * n * 2).unwrap();
        let y_relu_buf = DeviceBuffer::alloc(rows * n * 2).unwrap();

        g.k.quantize_act_mxfp8(
            &g.st,
            (ptr(&x_buf), k),
            (ptr(&aq_buf), ptr(&as_buf)),
            rows,
            k,
        )
        .unwrap();
        g.k.dense_mxfp8_w8a8(
            &g.st,
            (ptr(&aq_buf), ptr(&as_buf)),
            (ptr(&wq_buf), ptr(&ws_buf)),
            (ptr(&y_f32_buf), n),
            rows,
            n,
            k,
            DenseOut::F32,
        )
        .unwrap();
        g.k.dense_mxfp8_w8a8(
            &g.st,
            (ptr(&aq_buf), ptr(&as_buf)),
            (ptr(&wq_buf), ptr(&ws_buf)),
            (ptr(&y_bf16_buf), n),
            rows,
            n,
            k,
            DenseOut::Bf16,
        )
        .unwrap();
        g.k.dense_mxfp8_w8a8(
            &g.st,
            (ptr(&aq_buf), ptr(&as_buf)),
            (ptr(&wq_buf), ptr(&ws_buf)),
            (ptr(&y_relu_buf), n),
            rows,
            n,
            k,
            DenseOut::ClampedRelu2(10.0),
        )
        .unwrap();
        g.st.synchronize().unwrap();

        let aq = g.download::<1>(&aq_buf).into_iter().map(|b| b[0]).collect::<Vec<_>>();
        let a_s = g.download::<1>(&as_buf).into_iter().map(|b| b[0]).collect::<Vec<_>>();
        let got_f32 = download_f32(&g, &y_f32_buf);
        let got_bf16 = g.download_bf16(&y_bf16_buf);
        let got_relu = g.download_bf16(&y_relu_buf);

        let mut want = vec![0.0f32; rows * n];
        for r in 0..rows {
            for col in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    let av = e4m3_decode(aq[r * k + kk]) as f64 * ue8m0_f32(a_s[r * (k / 32) + kk / 32]) as f64;
                    let wv = e4m3_decode(wq[col * k + kk]) as f64 * ue8m0_f32(ws[col * (k / 32) + kk / 32]) as f64;
                    acc += av * wv;
                }
                want[r * n + col] = acc as f32;
            }
        }
        let (w_f32, c_f32) = difference(&got_f32, &want);
        let (w_bf16, c_bf16) = difference(&got_bf16, &want);
        let want_relu: Vec<f32> = want
            .iter()
            .map(|&v| {
                let c = f32::from_bits(((10.0 * (v / 10.0).tanh()).to_bits() + 0x8000) & 0xFFFF_0000);
                c.max(0.0).powi(2)
            })
            .collect();
        let (w_relu, c_relu) = difference(&got_relu, &want_relu);
        eprintln!(
            "w8a8 mxfp8: f32(max={w_f32:.5}, cos={c_f32:.7}) bf16(max={w_bf16:.5}, cos={c_bf16:.7}) relu(max={w_relu:.5}, cos={c_relu:.7})"
        );
        assert!(c_f32 > 0.99999, "w8a8 f32 cosine {c_f32}");
        assert!(c_bf16 > 0.9999, "w8a8 bf16 cosine {c_bf16}");
        assert!(c_relu > 0.999, "w8a8 relu cosine {c_relu}");
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_w4a4_mxfp4_matches_ref() {
        let g = Gpu::new();
        let mut next = random(0x5734_4134_0002);
        let rf = |n: &mut dyn FnMut() -> u64| ((n() >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
        let shape = MoeShape {
            experts: 4,
            topk: 2,
            latent: 256,
            hidden: 256,
        };
        let rows = 32usize;
        let pairs = rows * shape.topk;
        let clamp = 7.0f32;
        let x: Vec<f32> = (0..rows * shape.latent)
            .map(|i| {
                let blk = (i % shape.latent) / 32;
                let r = i / shape.latent;
                // Distinct scales in blk 0 vs blk 1 and rows 0..7 vs 8..15 catch scale_vec::2X swaps.
                rf(&mut next) * if blk.is_multiple_of(2) { 4.0 } else { 0.5 } * if (r % 16) < 8 { 1.0 } else { 2.0 }
            })
            .collect();
        let make_exp = |out_r: usize, in_k: usize, n: &mut dyn FnMut() -> u64| {
            let packed: Vec<u8> = (0..shape.experts * out_r * (in_k / 2))
                .map(|_| (n() & 0xff) as u8)
                .collect();
            let scales: Vec<u8> = (0..shape.experts * out_r * (in_k / 32))
                .map(|i| {
                    let blk = i % (in_k / 32);
                    if blk.is_multiple_of(2) { 126 } else { 128 } // 0.5 vs 2.0
                })
                .collect();
            (packed, scales)
        };
        let (w1p, w1s) = make_exp(shape.hidden, shape.latent, &mut next);
        let (w2p, mut w2s) = make_exp(shape.latent, shape.hidden, &mut next);
        // Row-dependent W2 scales catch row swaps in the K32xRow4 scale transpose.
        for (i, s) in w2s.iter_mut().enumerate() {
            *s += (i / (shape.hidden / 32) % 7) as u8;
        }
        let ids: Vec<i32> = (0..rows)
            .flat_map(|r| {
                let a = (r % shape.experts) as i32;
                let b = ((r + 1) % shape.experts) as i32;
                [a, b]
            })
            .collect();

        let x_buf = g.upload_bf16(&x);
        let xq_buf = DeviceBuffer::alloc(rows * (shape.latent / 2)).unwrap();
        let xs_buf = DeviceBuffer::alloc(rows * (shape.latent / 32)).unwrap();
        let ids_buf = g.upload(ids.iter().map(|v| v.to_le_bytes()));
        let order_buf = DeviceBuffer::alloc(pairs * 4).unwrap();
        let jobs_buf = DeviceBuffer::alloc(max_moe_jobs(pairs, shape.experts) * MOE_JOB_BYTES).unwrap();
        let n_jobs_buf = DeviceBuffer::alloc(4).unwrap();
        let jobs = MoeJobs {
            order: ptr(&order_buf),
            jobs: ptr(&jobs_buf),
            n_jobs: ptr(&n_jobs_buf),
        };
        let upload_u8 = |v: &[u8]| {
            let mut b = DeviceBuffer::alloc(v.len()).unwrap();
            b.copy_from_host(v, &g.st).unwrap();
            b
        };
        let (w1p_b, w1s_b, w2p_b, w2s_b) = (
            upload_u8(&w1p),
            upload_u8(&w1s),
            upload_u8(&w2p),
            upload_u8(&w2s),
        );
        let hq_buf = DeviceBuffer::alloc(pairs * (shape.hidden / 2)).unwrap();
        let hs_buf = DeviceBuffer::alloc(pairs * (shape.hidden / 32)).unwrap();
        let y_buf = DeviceBuffer::alloc(pairs * shape.latent * 2).unwrap();

        g.k.moe_align(&g.st, ptr(&ids_buf), jobs, rows, shape).unwrap();
        g.k.quantize_act_mxfp4(
            &g.st,
            (ptr(&x_buf), shape.latent),
            (ptr(&xq_buf), ptr(&xs_buf)),
            rows,
            shape.latent,
        )
        .unwrap();
        g.k.moe_w1_w4a4(
            &g.st,
            (ptr(&xq_buf), ptr(&xs_buf)),
            ptr(&ids_buf),
            jobs,
            MxExperts { packed: ptr(&w1p_b), scales: ptr(&w1s_b) },
            (ptr(&hq_buf), ptr(&hs_buf)),
            rows,
            shape,
            clamp,
        )
        .unwrap();
        g.k.moe_w2_w4a4(
            &g.st,
            (ptr(&hq_buf), ptr(&hs_buf)),
            ptr(&ids_buf),
            jobs,
            MxExperts { packed: ptr(&w2p_b), scales: ptr(&w2s_b) },
            ptr(&y_buf),
            rows,
            shape,
        )
        .unwrap();
        let w2p_k32 = DeviceBuffer::alloc(w2p.len()).unwrap();
        let w2s_k32 = DeviceBuffer::alloc(w2s.len()).unwrap();
        let y_k32_buf = DeviceBuffer::alloc(pairs * shape.latent * 2).unwrap();
        let w2_k32 = MxExperts { packed: ptr(&w2p_k32), scales: ptr(&w2s_k32) };
        g.k.repack_moe_w2_k32(
            &g.st,
            MxExperts { packed: ptr(&w2p_b), scales: ptr(&w2s_b) },
            w2_k32,
            shape.experts,
            shape,
        )
        .unwrap();
        g.k.moe_w2_w4a4_k32(
            &g.st,
            (ptr(&hq_buf), ptr(&hs_buf)),
            ptr(&ids_buf),
            jobs,
            w2_k32,
            ptr(&y_k32_buf),
            rows,
            shape,
        )
        .unwrap();
        g.st.synchronize().unwrap();
        assert!(
            g.download::<2>(&y_buf) == g.download::<2>(&y_k32_buf),
            "w4a4 W2 K32xRow4 output differs from row-major"
        );

        let xq = g.download::<1>(&xq_buf).into_iter().map(|b| b[0]).collect::<Vec<_>>();
        let xs = g.download::<1>(&xs_buf).into_iter().map(|b| b[0]).collect::<Vec<_>>();
        let hq = g.download::<1>(&hq_buf).into_iter().map(|b| b[0]).collect::<Vec<_>>();
        let hs = g.download::<1>(&hs_buf).into_iter().map(|b| b[0]).collect::<Vec<_>>();
        let got_y = g.download_bf16(&y_buf);

        let mut want_y = vec![0.0f32; pairs * shape.latent];
        let mut h_ref_q = vec![0.0f32; pairs * shape.hidden];
        for r in 0..rows {
            for rk in 0..shape.topk {
                let p = r * shape.topk + rk;
                let e = ids[p] as usize;
                for h in 0..shape.hidden {
                    let mut acc = 0.0f64;
                    for d in 0..shape.latent {
                        let xb = xq[r * (shape.latent / 2) + d / 2];
                        let xn = if d.is_multiple_of(2) { xb & 0xf } else { xb >> 4 };
                        let xv = e2m1_decode(xn) * ue8m0_f32(xs[r * (shape.latent / 32) + d / 32]);
                        let wb = w1p[(e * shape.hidden + h) * (shape.latent / 2) + d / 2];
                        let wn = if d.is_multiple_of(2) { wb & 0xf } else { wb >> 4 };
                        let wv = e2m1_decode(wn) * ue8m0_f32(w1s[(e * shape.hidden + h) * (shape.latent / 32) + d / 32]);
                        acc += xv as f64 * wv as f64;
                    }
                    let c = (clamp * ((acc as f32) / clamp).tanh()).max(0.0);
                    h_ref_q[p * shape.hidden + h] = c * c;
                }
                for d in 0..shape.latent {
                    let mut acc = 0.0f64;
                    for h in 0..shape.hidden {
                        let hb = hq[p * (shape.hidden / 2) + h / 2];
                        let hn = if h.is_multiple_of(2) { hb & 0xf } else { hb >> 4 };
                        let hv = e2m1_decode(hn) * ue8m0_f32(hs[p * (shape.hidden / 32) + h / 32]);
                        let wb = w2p[(e * shape.latent + d) * (shape.hidden / 2) + h / 2];
                        let wn = if h.is_multiple_of(2) { wb & 0xf } else { wb >> 4 };
                        let wv = e2m1_decode(wn) * ue8m0_f32(w2s[(e * shape.latent + d) * (shape.hidden / 32) + h / 32]);
                        acc += hv as f64 * wv as f64;
                    }
                    want_y[p * shape.latent + d] = acc as f32;
                }
            }
        }
        let h_got_deq: Vec<f32> = (0..pairs * shape.hidden)
            .map(|i| {
                let p = i / shape.hidden;
                let h = i % shape.hidden;
                let hb = hq[p * (shape.hidden / 2) + h / 2];
                let hn = if h.is_multiple_of(2) { hb & 0xf } else { hb >> 4 };
                e2m1_decode(hn) * ue8m0_f32(hs[p * (shape.hidden / 32) + h / 32])
            })
            .collect();
        let (hw, hc) = difference(&h_got_deq, &h_ref_q);
        let (yw, yc) = difference(&got_y, &want_y);
        eprintln!("w4a4 mxfp4: h_deq(max={hw:.4}, cos={hc:.6}) w2(max={yw:.4}, cos={yc:.7})");
        assert!(hc > 0.90, "w4a4 fused W1 MXFP4 cosine {hc}");
        assert!(yc > 0.9999, "w4a4 W2 vs exact dequantized h_q cosine {yc}");
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_fast_topk_and_mqa_match_ref() {
        let g = Gpu::new();
        let mut next = random(0xF457_70F0_0003);
        let rf = |n: &mut dyn FnMut() -> u64| ((n() >> 40) as f32 / (1u64 << 23) as f32) - 1.0;

        // 1. Pruned indexer score_tc_fast + topk_fast exact bit parity vs score_tc + topk.
        let (rows, heads, dim, topk, max_keys) = (17usize, 4usize, 128usize, 2048usize, 4500usize);
        let ld_scores = max_keys.next_multiple_of(4);
        let ld_bmax = indexer_block_max_cols(max_keys);
        let q: Vec<f32> = (0..rows * heads * dim).map(|_| rf(&mut next)).collect();
        let w: Vec<f32> = (0..rows * heads).map(|_| rf(&mut next)).collect();
        let k_row = indexer_row_bytes(dim);
        let mut keys = vec![0u8; max_keys * k_row];
        for r in 0..max_keys {
            for c in 0..dim {
                keys[r * k_row + c] = e4m3(rf(&mut next));
            }
            let sc = 0.05f32 + ((r % 17) as f32) * 0.02;
            keys[r * k_row + dim..r * k_row + dim + 4].copy_from_slice(&sc.to_le_bytes());
        }
        let q_buf = g.upload_bf16(&q);
        let w_buf = g.upload_bf16(&w);
        let mut k_buf = DeviceBuffer::alloc(keys.len()).unwrap();
        k_buf.copy_from_host(&keys, &g.st).unwrap();
        let sc_ref = DeviceBuffer::alloc(rows * ld_scores * 4).unwrap();
        let sc_fast = DeviceBuffer::alloc(rows * ld_scores * 4).unwrap();
        let bmax_buf = DeviceBuffer::alloc(rows * ld_bmax * 4).unwrap();
        let sel_ref = DeviceBuffer::alloc(rows * topk * 4).unwrap();
        let sel_fast = DeviceBuffer::alloc(rows * topk * 4).unwrap();
        for pos in [1500i32, 2048, max_keys as i32 - rows as i32] {
            let pos_buf = g.upload(std::iter::once(pos.to_le_bytes()));
            let query = IndexerQuery {
                q: ptr(&q_buf),
                ld_q: heads * dim,
                weights: ptr(&w_buf),
                ld_w: heads,
                keys: ptr(&k_buf),
                heads,
                dim,
                row0: 0,
                fast_indexer: true,
            };
            g.k.indexer_score_topk(&g.st, query, ptr(&pos_buf), topk, (ptr(&sc_ref), ld_scores), max_keys, ptr(&sel_ref), rows).unwrap();
            g.k.indexer_score_topk_fast(&g.st, query, ptr(&pos_buf), topk, (ptr(&sc_fast), ld_scores), (ptr(&bmax_buf), ld_bmax), max_keys, ptr(&sel_fast), rows).unwrap();
            g.st.synchronize().unwrap();
            let got_ref = g.download::<4>(&sel_ref);
            let got_fast = g.download::<4>(&sel_fast);
            for r in 0..rows {
                let n = ((pos as usize) + r + 1).min(topk);
                assert_eq!(&got_fast[r * topk..r * topk + n], &got_ref[r * topk..r * topk + n], "topk_fast mismatch at pos={pos}, row={r}");
            }
        }

        // 2. 8-warp ldmatrix Flash-MQA (FP8 and BF16) vs existing mqa_attn_tc.
        let (mqa_rows, mqa_heads, hd, mqa_n) = (17usize, 16usize, 256usize, 2500usize);
        let mq_q: Vec<f32> = (0..mqa_rows * mqa_heads * hd).map(|_| rf(&mut next)).collect();
        let mq_q_buf = g.upload_bf16(&mq_q);
        let sel_ids: Vec<i32> = (0..mqa_rows * topk)
            .map(|i| ((i * 7 + 13) % mqa_n) as i32)
            .collect();
        let sel_buf = g.upload(sel_ids.iter().map(|v| v.to_le_bytes()));
        let pos_mqa = g.upload(std::iter::once(((mqa_n - mqa_rows) as i32).to_le_bytes()));

        // BF16 cache
        let kv_bf16_vals: Vec<f32> = (0..mqa_n * 2 * hd).map(|_| rf(&mut next)).collect();
        let kv_bf16 = g.upload_bf16(&kv_bf16_vals);
        let y_bf16_ref = DeviceBuffer::alloc(mqa_rows * mqa_heads * hd * 2).unwrap();
        let y_bf16_fast = DeviceBuffer::alloc(mqa_rows * mqa_heads * hd * 2).unwrap();
        let inp_bf16 = MqaIn { q: ptr(&mq_q_buf), ld_q: mqa_heads * hd, cache: ptr(&kv_bf16), selected: ptr(&sel_buf), topk, heads: mqa_heads, head_dim: hd };
        g.k.attn_bf16(&g.st, inp_bf16, ptr(&pos_mqa), ptr(&y_bf16_ref), mqa_rows).unwrap();
        g.k.attn_bf16_fast(&g.st, inp_bf16, ptr(&pos_mqa), ptr(&y_bf16_fast), mqa_rows).unwrap();

        // FP8 cache
        let row_b = fp8_kv_row_bytes(hd);
        let mut kv_fp8_bytes = vec![0u8; mqa_n * row_b];
        for r in 0..mqa_n {
            for c in 0..2 * hd {
                kv_fp8_bytes[r * row_b + c] = e4m3(rf(&mut next));
            }
            for g_i in 0..4 {
                let sc = 0.25f32 + g_i as f32 * 0.1;
                let off = r * row_b + 2 * hd + g_i * 4;
                kv_fp8_bytes[off..off + 4].copy_from_slice(&sc.to_le_bytes());
            }
        }
        let mut kv_fp8 = DeviceBuffer::alloc(kv_fp8_bytes.len()).unwrap();
        kv_fp8.copy_from_host(&kv_fp8_bytes, &g.st).unwrap();
        let y_fp8_ref = DeviceBuffer::alloc(mqa_rows * mqa_heads * hd * 2).unwrap();
        let y_fp8_fast = DeviceBuffer::alloc(mqa_rows * mqa_heads * hd * 2).unwrap();
        let inp_fp8 = MqaIn { q: ptr(&mq_q_buf), ld_q: mqa_heads * hd, cache: ptr(&kv_fp8), selected: ptr(&sel_buf), topk, heads: mqa_heads, head_dim: hd };
        g.k.attn_fp8(&g.st, inp_fp8, ptr(&pos_mqa), ptr(&y_fp8_ref), mqa_rows).unwrap();
        g.k.attn_fp8_fast(&g.st, inp_fp8, ptr(&pos_mqa), ptr(&y_fp8_fast), mqa_rows).unwrap();
        g.st.synchronize().unwrap();

        let (wb, cb) = difference(&g.download_bf16(&y_bf16_fast), &g.download_bf16(&y_bf16_ref));
        let (wf, cf) = difference(&g.download_bf16(&y_fp8_fast), &g.download_bf16(&y_fp8_ref));
        eprintln!("mqa_fast bf16(max={wb:.5}, cos={cb:.8}) fp8(max={wf:.5}, cos={cf:.8})");
        assert!(cb > 0.99999 && wb < 1e-2, "mqa_fast bf16 max={wb} cos={cb}");
        assert!(cf > 0.99999 && wf < 1e-2, "mqa_fast fp8 max={wf} cos={cf}");
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_row_nll_top1_matches_cpu() {
        let g = Gpu::new();
        let mut next = random(0x4E4C_4C00_0007);
        let (rows, vocab) = (65usize, 4100usize);
        let mut logits = vec![0.0f32; rows * vocab];
        let mut targets = vec![0u32; rows];
        for r in 0..rows {
            for v in 0..vocab {
                let raw = ((next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
                logits[r * vocab + v] = raw * if r == 1 { 40.0 } else { 6.0 };
            }
            if r == 0 {
                // Force an exact tie: lowest index (17) must win.
                logits[17] = 12.5;
                logits[3011] = 12.5;
                targets[r] = 3011;
            } else if r == 2 {
                // Shift every logit by -500 to verify log-sum-exp shift stability.
                for v in 0..vocab {
                    logits[r * vocab + v] -= 500.0;
                }
                targets[r] = (vocab - 1) as u32;
            } else {
                targets[r] = (next() as usize % vocab) as u32;
            }
        }
        let log_buf = g.upload(logits.iter().map(|v| v.to_le_bytes()));
        let tgt_buf = g.upload(targets.iter().map(|v| v.to_le_bytes()));
        let out_buf = DeviceBuffer::alloc(rows * ROW_NLL_BYTES).unwrap();
        g.k.row_nll_top1(&g.st, ptr(&log_buf), ptr(&tgt_buf), ptr(&out_buf), rows, vocab)
            .unwrap();
        g.st.synchronize().unwrap();
        let got = g.download::<16>(&out_buf);
        for (r, raw) in got.iter().enumerate() {
            let nll = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let top1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
            let max_l = f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
            let tgt_l = f32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut want_top1 = 0u32;
            let mut want_max = f32::NEG_INFINITY;
            for (v, &x) in row.iter().enumerate() {
                if x > want_max {
                    want_max = x;
                    want_top1 = v as u32;
                }
            }
            let sum: f64 = row.iter().map(|&x| (x as f64 - want_max as f64).exp()).sum();
            let want_tgt = row[targets[r] as usize];
            let want_nll = (want_max as f64 + sum.ln() - want_tgt as f64) as f32;
            assert_eq!(top1, want_top1, "row {r} top1");
            assert_eq!(max_l, want_max, "row {r} max_logit");
            assert_eq!(tgt_l, want_tgt, "row {r} target_logit");
            let diff = (nll - want_nll).abs();
            assert!(diff < 1e-5, "row {r}: got nll={nll}, want={want_nll}, diff={diff}");
        }
    }
}
