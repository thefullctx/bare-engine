//! CUDA engine for NemoChonk-Nano-95B-A7B-Preview (text only, single sequence).
//!
//! The forward pass runs entirely on the GPU. The host uploads token ids and a position and
//! reads back one `{ argmax, max }` pair per call; the full logits row is copied only when
//! [`NemoChonkCudaEngine::logits`] asks for it. By default trunk weights stay BF16 and experts
//! MXFP4, as stored, so nothing is requantized. [`NemoChonkCudaOptions::fp8_trunk`] and
//! [`NemoChonkCudaOptions::fp8_gdp`] trade that for MXFP8 trunk matrices, quantized at load.
//!
//! - **Decode** replays a captured CUDA graph. Dense attention skips the query indexer.
//!   Sparse graphs cover power-of-two key ranges, selected anew from the live position.
//! - **Prefill** runs chunks of up to [`PREFILL_ROWS`] tokens on tensor cores and sorts routed
//!   pairs by expert, so each expert is read once per chunk instead of once per token.
//! - **Load** reads the shards in large windows, copies each window's tensors to their final
//!   place on the device, and drops the window from the page cache.
//! - **Memory**: loading needs one small staging buffer per thread next to the weights. The
//!   attention caches commit physical memory as the sequence grows.
//! - **Verify** ([`NemoChonkCudaEngine::forward_verify_batch`]) scores up to
//!   [`MAX_VERIFY_ROWS`] drafted tokens in one pass. Up to [`EXACT_VERIFY_ROWS`] run on the
//!   decode kernels, whose rows do not depend on how many share a launch, so every row equals a
//!   decode step bit for bit. More run on the tensor cores of the prefill and round like it.
//!   Tokens that pick the same expert share its read. The recurrent state from before each row is kept, so
//!   [`NemoChonkCudaEngine::commit_verified`] can stop after any of them. Rejected cache rows
//!   lie past the position and are overwritten later.
//!
//! `nemochonk_ref.rs` is the numeric reference. It shares no code with this file on purpose.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use bare_cuda::ffi::memory::RegisteredStagingBuffer;
use bare_cuda::kernels::InklingKernels;
use bare_cuda::nemochonk_kernels::{
    fp8_kv_row_bytes, indexer_block_max_cols, indexer_row_bytes, max_moe_jobs, moe_nz_mask_words,
    DenseOut, GdpIn, GdpShape, IndexerQuery, MoeJobs, MoeShape, MqaIn, MxExperts, NemoChonkKernels,
    RowNllTop1, WideRead, WideWrite, ARGMAX_SCRATCH_BYTES, GDP_CONV, GEMV_ROWS, INDEX_TC_MIN_ROWS,
    MAX_EXPERTS, MAX_GDP_K_DIM, MAX_GDP_V_DIM, MAX_HEAD_DIM, MAX_INDEX_DIM, MAX_INDEX_HEADS,
    MAX_NZ_MASK_WORDS, MAX_STREAMS, MOE_JOB_BYTES, ROW_NLL_BYTES,
};
use bare_cuda::vmm::{
    vmm_disabled_by_env, vmm_shrink_enabled_by_env, VmmSlabStats, DEFAULT_VMM_GRANULARITY_BYTES,
};
use bare_cuda::{
    copy_device_async, copy_from_device_on_stream, copy_to_device_async, copy_to_device_sync,
    current_context_raw, set_current_context_raw, CudaContext, CudaDevice, CudaError, CudaEvent,
    CudaGraphExec, CudaStream, DeviceBuffer,
};
use bare_runtime::mem_guard::{HostMemInfo, MemoryGuard, MemoryGuardConfig};
use bare_runtime::vmm_budget::{plan_vmm_startup, VmmBudgetPolicy, VmmBudgetTracker};
use serde_json::Value;

use crate::nemochonk_cache::checkpoint_fingerprint;
use crate::nemochonk_config::NemoChonkConfig;
use crate::nemochonk_mxfp8::mxfp8_scale_exponents;
use crate::nemochonk_kv::{NemoChonkGdpSnapshot, NemoChonkKvLayout};
use crate::nemochonk_v2::NemoChonkStateDevice;
use crate::qwen4_batch::BudgetedKvSlabs;
use crate::safetensors::{DType, SafetensorsArchive, TensorView};

/// Most tokens per prefill pass, and the size of the activation scratch unless `max_seq_len` is
/// smaller. At 512 tokens a pass already uses nearly every expert of a layer, so one of 2048
/// reads hardly more expert weights and spreads them over 4 times the tokens.
pub const PREFILL_ROWS: usize = 2048;
/// Most tokens per prefill pass under opt-in BARE FAST (`--mode fast`).
pub const FAST_PREFILL_ROWS: usize = 4096;
/// Most rows per indexer launch, and most bytes of its `[rows, max_seq_len]` score scratch.
const INDEX_ROWS: usize = 64;
const INDEX_SCORE_BYTES: usize = 64 << 20;
/// Per-token teacher-forced prefill NLL and greedy top-1 diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillNllStats {
    pub evaluated_tokens: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
    pub target_top1_matches: usize,
    pub target_top1_acc: f64,
    pub top1_ids: Vec<u32>,
    pub token_nlls: Vec<f32>,
}

const NLL_HEAD_BATCH: usize = 64;

/// Most tokens per verify pass.
pub const MAX_VERIFY_ROWS: usize = 16;
/// Verify passes of up to this many tokens equal decoding bit for bit. Longer ones leave the
/// decode kernels.
pub const EXACT_VERIFY_ROWS: usize = GEMV_ROWS;
const UPLOAD_THREADS: usize = 8;
/// Bytes a loader thread reads at once, which is also its pinned staging memory.
const UPLOAD_WINDOW_BYTES: usize = 16 << 20;
/// Unneeded bytes between two tensors that are read along rather than skipped.
const UPLOAD_GAP_BYTES: usize = 256 << 10;
/// Device memory for BF16 matrices that wait for their quantization at load, unless a single
/// one needs more.
const QUANTIZE_STAGING_BYTES: usize = 256 << 20;
const KV_GROUP: usize = 128;
const MX_BLOCK: usize = 32;
/// A sequence position on the device, one i32.
const POS_BYTES: usize = 4;

#[derive(Debug, Clone)]
pub struct NemoChonkCudaOptions {
    pub max_seq_len: usize,
    /// Commit attention-cache memory as the sequence grows instead of up front.
    /// `BARE_DISABLE_VMM=1` overrides this.
    pub use_vmm_kv: bool,
    /// Release cache memory on [`NemoChonkCudaEngine::reset_caches`]. `BARE_VMM_SHRINK=1` also
    /// turns this on.
    pub vmm_shrink: bool,
    /// Decode with captured CUDA graphs.
    pub use_cuda_graph: bool,
    /// Memory ceiling in GiB; by default the machine's profile decides.
    pub max_mem_gb: Option<f64>,
    /// Most tokens of one [`NemoChonkCudaEngine::forward_verify_batch`], up to
    /// [`MAX_VERIFY_ROWS`]. Each one takes a copy of the recurrent state (27 MiB on the
    /// published model) and a logits row, allocated at load.
    pub verify_rows: usize,
    /// Memory the caller will allocate next to this engine, such as a drafter's weights.
    /// Counted against the ceiling.
    pub extra_resident_bytes: u64,
    /// Keep every trunk matrix that ships a `qscale_weight` in MXFP8 with those scales: the
    /// attention projections and indexer queries of the DSA layers, the dense FFNs, and the
    /// shared experts. Changes the output slightly.
    pub fp8_trunk: bool,
    /// Experimental: keep the projections of the Gated DeltaProduct layers in MXFP8 too. The
    /// checkpoint has no scales for them, so they are computed at load.
    pub fp8_gdp: bool,
    /// Opt-in: keep a dynamic MXFP8 copy of `output.weight` for the target LM head while
    /// retaining BF16 `output.weight` for draft/shortlist consumers.
    pub fp8_lm_head: bool,
    /// BARE FAST: prefill scores the DSA indexer on tensor cores, at the same precision but in
    /// another order. Past `topk` cached tokens this can change the output.
    pub fast_indexer: bool,
    /// BARE FAST: enable native `sm_121a` W8A8 MXFP8 dense prefill, W4A4 MXFP4 MoE prefill with
    /// fused `pair_hidden`, 8-warp Flash-MQA, block-max pruned indexer top-k, and
    /// [`FAST_PREFILL_ROWS`] chunks. Env kill-switches `BARE_NEMOCHONK_FAST_{W8A8,W4A4,MQA,TOPK}=0`
    /// allow per-kernel ablation. Default `false` (`EXACT`).
    pub fast_prefill: bool,
    /// Sublayers whose features every pass keeps for a drafter
    /// ([`NemoChonkCudaEngine::taps_device_ptr`]), ascending. A mixer's index taps its
    /// normalized input; the number of sublayers taps the final hidden state. Empty costs
    /// nothing.
    pub tap_layers: Vec<usize>,
}

impl Default for NemoChonkCudaOptions {
    fn default() -> Self {
        Self {
            max_seq_len: 32768,
            use_vmm_kv: true,
            vmm_shrink: false,
            use_cuda_graph: true,
            max_mem_gb: None,
            verify_rows: 4,
            extra_resident_bytes: 0,
            fp8_trunk: false,
            fp8_gdp: false,
            fp8_lm_head: false,
            fast_indexer: false,
            fast_prefill: false,
            tap_layers: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

fn field<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.')
        .try_fold(v, |v, key| v.get(key))
        .filter(|v| !v.is_null())
}

fn int(v: &Value, path: &str) -> Result<usize, String> {
    field(v, path)
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .map(|n| n as usize)
        .ok_or_else(|| format!("params.json: '{path}' must be a positive integer"))
}

fn float(v: &Value, path: &str) -> Result<f32, String> {
    field(v, path)
        .and_then(Value::as_f64)
        .map(|n| n as f32)
        .ok_or_else(|| format!("params.json: '{path}' must be a number"))
}

fn supported(ok: bool, what: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("params.json: NemoChonk CUDA engine needs {what}"))
    }
}

/// The kernels scale each group by its own maximum, without a lower bound.
fn no_fp8_floors(p: &Value, dsa: &str) -> Result<(), String> {
    [
        "fp8_indexer_k_amax_floor",
        "fp8_indexer_q_amax_floor",
        "fp8_kv_cache_scale_floor",
    ]
    .iter()
    .try_for_each(|floor| {
        let value = field(p, &format!("{dsa}.{floor}")).map_or(Some(0.0), Value::as_f64);
        supported(value == Some(0.0), &format!("{dsa}.{floor} = 0"))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockSpec {
    /// Sublayer index of the mixer. The FFN, if any, is the next sublayer.
    mixer: usize,
    gdp: bool,
    ffn: FfnKind,
}

/// Groups a `hybrid_layer_pattern` into blocks: a mixer (`M` or `*`) and the FFN (`-` or `E`)
/// that may follow it.
fn parse_pattern(pattern: &str) -> Result<Vec<BlockSpec>, String> {
    let mut blocks: Vec<BlockSpec> = Vec::new();
    for (i, c) in pattern.chars().enumerate() {
        match (c, blocks.last_mut()) {
            ('M' | '*', _) => blocks.push(BlockSpec {
                mixer: i,
                gdp: c == 'M',
                ffn: FfnKind::None,
            }),
            ('-', Some(block)) if block.ffn == FfnKind::None => block.ffn = FfnKind::Dense,
            ('E', Some(block)) if block.ffn == FfnKind::None => block.ffn = FfnKind::Moe,
            _ => {
                return Err(format!(
                    "hybrid_layer_pattern: unexpected '{c}' at sublayer {i}"
                ))
            }
        }
    }
    if blocks.is_empty() {
        return Err("hybrid_layer_pattern is empty".into());
    }
    Ok(blocks)
}

#[derive(Debug, Clone)]
pub(crate) struct Config {
    pub(crate) dim: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    heads: usize,
    pub(crate) head_dim: usize,
    dense_hidden: usize,
    streams: usize,
    max_forget: f32,
    clamp: f32,
    blocks: Vec<BlockSpec>,
    gdp: GdpShape,
    pub(crate) topk: usize,
    index_heads: usize,
    pub(crate) index_dim: usize,
    pub(crate) index_eps: f32,
    /// FP8 cache rows, otherwise BF16.
    fp8_kv: bool,
    moe: MoeShape,
    shared_hidden: usize,
    routed_scale: f32,
}

impl Config {
    pub(crate) fn parse(p: &Value) -> Result<Self, String> {
        let text = |path: &str| field(p, path).and_then(Value::as_str);
        let flag = |path: &str, default: bool| {
            field(p, path).map_or(Some(default), Value::as_bool) == Some(true)
        };
        supported(
            text("ffn_type") == Some("squared_relu"),
            "ffn_type \"squared_relu\"",
        )?;
        supported(text("nope") == Some("nope"), "attention without RoPE")?;
        supported(
            text("moe.router_bias_space") == Some("score"),
            "score-space router biases",
        )?;
        supported(flag("moe.shortcut_moe_pos1", false), "shortcut MoE")?;
        supported(flag("dsa.fp8_indexer", true), "an FP8 indexer")?;
        supported(flag("dsa.fp8_kv_cache", true), "an FP8 KV cache")?;
        no_fp8_floors(p, "dsa")?;
        supported(
            !flag("residual.wide_residual.wide_embedding", false),
            "wide_embedding = false",
        )?;
        supported(
            field(p, "gdp.decay.lower_bound").is_none(),
            "gdp.decay without a lower bound",
        )?;
        supported(int(p, "n_kv_heads")? == 1, "one KV head")?;
        supported(
            int(p, "gdp.n_v_heads")? == int(p, "gdp.n_qk_heads")?,
            "gdp.n_v_heads = gdp.n_qk_heads",
        )?;
        supported(
            int(p, "gdp.conv_kernel_size")? == GDP_CONV,
            "gdp.conv_kernel_size = 4",
        )?;

        let pattern =
            text("hybrid_layer_pattern").ok_or("params.json: missing 'hybrid_layer_pattern'")?;
        supported(
            pattern.len() == int(p, "n_layers")?,
            "one hybrid_layer_pattern entry per layer",
        )?;
        let hidden = int(p, "moe.expert_hidden_dim")?;
        let c = Self {
            dim: int(p, "dim")?,
            vocab: int(p, "vocab_size")?,
            eps: float(p, "norm_eps")?,
            heads: int(p, "n_heads")?,
            head_dim: int(p, "head_dim")?,
            dense_hidden: int(p, "hidden_dim")?,
            streams: int(p, "residual.wide_residual.num_residuals")?,
            max_forget: float(p, "residual.wide_residual.retention.max_forget")?,
            clamp: float(p, "squared_relu_tanh_clamp_scale")?,
            blocks: parse_pattern(pattern)?,
            gdp: GdpShape {
                heads: int(p, "gdp.n_qk_heads")?,
                k_dim: int(p, "gdp.qk_head_dim")?,
                v_dim: int(p, "gdp.v_head_dim")?,
                householder: int(p, "gdp.num_householder")?,
            },
            topk: int(p, "dsa.topk")?,
            index_heads: int(p, "dsa.n_heads")?,
            index_dim: int(p, "dsa.head_dim")?,
            index_eps: float(p, "dsa.norm_eps")?,
            fp8_kv: true,
            moe: MoeShape {
                experts: int(p, "moe.num_experts")?,
                topk: int(p, "moe.num_experts_per_tok")?,
                latent: int(p, "moe.expert_latent_dim")?,
                hidden,
            },
            shared_hidden: hidden * int(p, "moe.num_shared_experts")?,
            routed_scale: float(p, "moe.routed_scale")?,
        };
        c.check_kernel_limits()?;
        Ok(c)
    }

    /// The drafter's layer, which shares the target's shapes but for its attention, and the
    /// number of tokens it was trained to draft.
    pub(crate) fn parse_mtp(p: &Value) -> Result<(Self, usize), String> {
        let flag = |path: &str, default: bool| {
            field(p, path).map_or(Some(default), Value::as_bool) == Some(true)
        };
        supported(field(p, "mtp").is_some(), "an mtp block for the drafter")?;
        supported(int(p, "mtp.n_layers")? == 1, "mtp.n_layers = 1")?;
        supported(
            field(p, "mtp.norm_strategy").and_then(Value::as_str) == Some("megatron"),
            "mtp.norm_strategy \"megatron\"",
        )?;
        supported(
            flag("mtp.is_moe", false) && flag("mtp.shortcut_moe", false),
            "a shortcut-MoE mtp layer",
        )?;
        supported(flag("mtp.dsa.fp8_indexer", true), "an FP8 mtp indexer")?;
        no_fp8_floors(p, "mtp.dsa")?;
        let c = Self {
            topk: int(p, "mtp.dsa.topk")?,
            index_heads: int(p, "mtp.dsa.n_heads")?,
            index_dim: int(p, "mtp.dsa.head_dim")?,
            index_eps: float(p, "mtp.dsa.norm_eps")?,
            fp8_kv: flag("mtp.dsa.fp8_kv_cache", true),
            ..Self::parse(p)?
        };
        c.check_kernel_limits()?;
        Ok((c, int(p, "mtp.depth")?))
    }

    /// The shapes the kernels are written for.
    fn check_kernel_limits(&self) -> Result<(), String> {
        let (g, hd) = (self.gdp, self.head_dim);
        // Every linear's input width.
        for width in [
            self.dim,
            g.out_dim(),
            self.heads * hd,
            self.dense_hidden,
            self.shared_hidden,
            self.moe.latent,
            self.moe.hidden,
        ] {
            supported(
                width.is_multiple_of(MX_BLOCK),
                &format!("layer widths that are multiples of 32, not {width}"),
            )?;
        }
        supported(
            g.k_dim <= MAX_GDP_K_DIM && g.k_dim.is_multiple_of(8),
            "gdp.qk_head_dim a multiple of 8 up to 128",
        )?;
        supported(
            g.v_dim <= MAX_GDP_V_DIM && g.v_dim.is_multiple_of(8),
            "gdp.v_head_dim a multiple of 8 up to 64",
        )?;
        supported(
            hd <= MAX_HEAD_DIM
                && hd.is_multiple_of(8)
                && (hd < KV_GROUP || hd.is_multiple_of(KV_GROUP)),
            "head_dim a multiple of 8 below 128, or 128 or 256",
        )?;
        supported(
            self.index_heads <= MAX_INDEX_HEADS
                && self.index_dim <= MAX_INDEX_DIM
                && self.index_dim.is_multiple_of(8),
            "at most 4 indexer heads of a multiple of 8 up to 128",
        )?;
        supported(
            self.moe.experts <= MAX_EXPERTS && self.moe.topk <= self.moe.experts,
            "num_experts_per_tok <= num_experts <= 1024",
        )?;
        supported(self.streams <= MAX_STREAMS, "at most 4 residual streams")
    }

    /// Row width of a GDP layer's joint projection `[q | k | v | gate | decay | beta]`.
    fn gdp_proj(&self) -> usize {
        let g = self.gdp;
        g.conv_dim() + g.out_dim() + g.heads * (1 + g.householder)
    }

    /// Row width of a DSA layer's joint projection `[q | k | v | index key | index weights]`.
    fn dsa_proj(&self) -> usize {
        self.dsa_qkv() + self.index_dim + self.index_heads
    }

    /// Bytes per token of a DSA layer's KV and indexer caches.
    pub(crate) fn cache_row_bytes(&self) -> [usize; 2] {
        let kv = if self.fp8_kv {
            fp8_kv_row_bytes(self.head_dim)
        } else {
            4 * self.head_dim
        };
        [kv, indexer_row_bytes(self.index_dim)]
    }

    /// Width of the attention's part `[q | k | v]` of a DSA layer's joint projection.
    fn dsa_qkv(&self) -> usize {
        (self.heads + 2) * self.head_dim
    }

    fn sublayers(&self) -> usize {
        let ffn = |b: &BlockSpec| usize::from(b.ffn != FfnKind::None);
        self.blocks.last().map_or(0, |b| b.mixer + 1 + ffn(b))
    }

    /// Checks that passes can tap `layers` ([`NemoChonkCudaOptions::tap_layers`]).
    fn check_taps(&self, layers: &[usize]) -> Result<(), String> {
        let sublayers = self.sublayers();
        let known = |&l: &usize| l == sublayers || self.blocks.iter().any(|b| b.mixer == l);
        if !layers.is_sorted_by(|a, b| a < b) {
            return Err(format!("NemoChonk tap layers {layers:?} must ascend"));
        }
        match layers.iter().find(|l| !known(l)) {
            Some(l) => Err(format!(
                "NemoChonk tap layer {l} is neither a mixer nor the readout ({sublayers})"
            )),
            None => Ok(()),
        }
    }

    /// Width of a DSA layer's query projection, which starts its joint projection.
    pub(crate) fn query_dim(&self) -> usize {
        self.heads * self.head_dim
    }
}

// ---------------------------------------------------------------------------
// Checkpoint
// ---------------------------------------------------------------------------

pub(crate) fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid JSON in {}: {e}", path.display()))
}

/// The mapped checkpoint shards.
pub(crate) struct Store {
    archives: Vec<SafetensorsArchive>,
    by_name: HashMap<String, usize>,
}

impl Store {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let index = dir.join("consolidated.safetensors.index.json");
        let files: BTreeSet<String> = if index.is_file() {
            read_json(&index)?
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("{}: no weight_map", index.display()))?
                .values()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        } else {
            BTreeSet::from(["consolidated.safetensors".into()])
        };
        let archives = files
            .iter()
            .map(|file| SafetensorsArchive::open(dir.join(file)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut by_name = HashMap::new();
        for (i, archive) in archives.iter().enumerate() {
            for name in archive.names() {
                if by_name.insert(name.to_string(), i).is_some() {
                    return Err(format!("tensor '{name}' is in more than one shard"));
                }
            }
        }
        Ok(Self { archives, by_name })
    }

    fn get(&self, name: &str) -> Result<(usize, TensorView<'_>), String> {
        let &archive = self
            .by_name
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        Ok((archive, self.archives[archive].get(name)?))
    }

    /// Reads a small BF16 or FP32 tensor.
    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (_, view) = self.get(name)?;
        view.expect_shape(shape)?;
        match view.meta.dtype {
            DType::BF16 => Ok(view
                .data
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
                .collect()),
            DType::F32 => Ok(view
                .data
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()),
            other => Err(format!(
                "tensor '{name}': expected BF16 or F32, got {other:?}"
            )),
        }
    }
}

/// A byte range of a shard and its place on the device.
pub(crate) struct CopyJob {
    archive: usize,
    start: usize,
    len: usize,
    dst: u64,
    /// Base pointer of the owning `cuMemAlloc_v2` allocation; copies must not coalesce across
    /// distinct allocations even when CUDA places them back-to-back in virtual address space.
    dst_base: u64,
}

/// A linear's weight on the device, `[n, k]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinearWeight {
    Bf16(u64),
    /// E4M3FN values, and a UE8M0 exponent per 32 columns.
    MxFp8 { data: u64, scales: u64 },
}

impl From<u64> for LinearWeight {
    fn from(ptr: u64) -> Self {
        Self::Bf16(ptr)
    }
}

impl LinearWeight {
    /// The matrix from row `row` on, of `k` columns.
    fn at_row(self, row: usize, k: usize) -> Self {
        match self {
            Self::Bf16(ptr) => Self::Bf16(bf16_at(ptr, row * k)),
            Self::MxFp8 { data, scales } => Self::MxFp8 {
                data: data + (row * k) as u64,
                scales: scales + (row * (k / MX_BLOCK)) as u64,
            },
        }
    }
}

/// Where the scales of an MXFP8 matrix come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fp8Scales {
    /// The checkpoint's `qscale_weight`.
    Shipped,
    /// The largest value of each 32 columns.
    Dynamic,
}

/// A BF16 matrix of the checkpoint to quantize on the device.
pub(crate) struct QuantizeJob {
    /// Archive, offset and length of the matrices that are stacked by rows.
    parts: Vec<(usize, usize, usize)>,
    /// Their `qscale_weight` tensors, or none for dynamic scales.
    scales: Vec<String>,
    rows: usize,
    cols: usize,
    data: u64,
    exponents: u64,
}

impl QuantizeJob {
    fn weight_bytes(&self) -> usize {
        self.rows * self.cols * 2
    }

    /// The BF16 matrix and, behind it, its FP32 scales.
    fn staging_bytes(&self) -> usize {
        let scales = if self.scales.is_empty() {
            0
        } else {
            self.rows * (self.cols / MX_BLOCK) * 4
        };
        self.weight_bytes() + scales
    }
}

/// Splits items of these sizes, in order, into runs that fit `capacity`, or that are one item.
fn staging_batches(sizes: &[usize], capacity: usize) -> Vec<std::ops::Range<usize>> {
    let mut batches = Vec::new();
    let (mut start, mut used) = (0, 0);
    for (i, &size) in sizes.iter().enumerate() {
        if i > start && used + size > capacity {
            batches.push(start..i);
            (start, used) = (i, 0);
        }
        used += size;
    }
    if start < sizes.len() {
        batches.push(start..sizes.len());
    }
    batches
}

/// Quantizes every job's matrix on the device. The BF16 originals pass through one staging
/// buffer in batches, so loading needs hardly more memory than the MXFP8 weights.
pub(crate) fn quantize(
    store: &Store,
    jobs: &[QuantizeJob],
    kernels: &NemoChonkKernels,
    stream: &CudaStream,
    ctx: &CudaContext,
) -> Result<(), String> {
    let sizes: Vec<usize> = jobs.iter().map(QuantizeJob::staging_bytes).collect();
    let Some(&largest) = sizes.iter().max() else {
        return Ok(());
    };
    let total = sizes.iter().sum::<usize>();
    let capacity = QUANTIZE_STAGING_BYTES.min(total).max(largest);
    let staging = DeviceBuffer::alloc(capacity).map_err(cuda)?;
    let base = staging.as_device_ptr();
    for batch in staging_batches(&sizes, capacity) {
        let (mut copies, mut placed) = (Vec::new(), Vec::new());
        let mut at = base;
        for job in &jobs[batch] {
            let mut dst = at;
            for &(archive, start, len) in &job.parts {
                copies.push(CopyJob {
                    archive,
                    start,
                    len,
                    dst,
                    dst_base: base,
                });
                dst += len as u64;
            }
            placed.push((job, at));
            at += job.staging_bytes() as u64;
        }
        upload(store, copies, ctx)?;
        for (job, src) in placed {
            let (rows, cols) = (job.rows, job.cols);
            let (data, exponents) = (job.data, job.exponents);
            if job.scales.is_empty() {
                kernels.quantize_mxfp8_dynamic(stream, src, data, exponents, rows, cols)
            } else {
                let scales = src + job.weight_bytes() as u64;
                let mut dst = scales;
                for name in &job.scales {
                    let (_, view) = store.get(name)?;
                    let values = view.data.as_chunks().0.iter();
                    let values: Vec<f32> = values.map(|&b| f32::from_le_bytes(b)).collect();
                    // The kernel would turn a block with an illegal scale into zeros.
                    mxfp8_scale_exponents(&values).map_err(|e| format!("tensor '{name}': {e}"))?;
                    copy_to_device_sync(dst, view.data).map_err(cuda)?;
                    dst += view.byte_len() as u64;
                }
                kernels.quantize_mxfp8_scaled(stream, src, scales, data, exponents, rows, cols)
            }
            .map_err(cuda)?;
        }
        // The next batch overwrites the staging buffer.
        stream.synchronize().map_err(cuda)?;
    }
    Ok(())
}

/// Part of an [`UploadWindow`] that is contiguous on the device too.
#[derive(Debug, PartialEq, Eq)]
struct UploadPiece {
    /// Offset in the window.
    offset: usize,
    len: usize,
    dst: u64,
    dst_base: u64,
}

/// A byte range of a shard that is read at once, and where its parts go.
#[derive(Debug, PartialEq, Eq)]
struct UploadWindow {
    archive: usize,
    start: usize,
    len: usize,
    pieces: Vec<UploadPiece>,
}

/// Packs the jobs, in file order, into windows of up to `window_bytes`. Jobs up to `gap_bytes`
/// apart share a window, larger ones are split.
fn plan_upload(mut jobs: Vec<CopyJob>, window_bytes: usize, gap_bytes: usize) -> Vec<UploadWindow> {
    jobs.sort_unstable_by_key(|j| (j.archive, j.start));
    let mut windows: Vec<UploadWindow> = Vec::new();
    for job in &jobs {
        let mut done = 0;
        while done < job.len {
            let start = job.start + done;
            let fits = windows.last().is_some_and(|w| {
                w.archive == job.archive
                    && (w.start..w.start + window_bytes).contains(&start)
                    && start <= w.start + w.len + gap_bytes
            });
            if !fits {
                windows.push(UploadWindow {
                    archive: job.archive,
                    start,
                    len: 0,
                    pieces: Vec::new(),
                });
            }
            let window = windows.last_mut().expect("just pushed");
            let offset = start - window.start;
            let len = (job.len - done).min(window_bytes - offset);
            let dst = job.dst + done as u64;
            match window.pieces.last_mut() {
                Some(p)
                    if p.dst_base == job.dst_base
                        && p.offset + p.len == offset
                        && p.dst + p.len as u64 == dst =>
                {
                    p.len += len;
                }
                _ => window.pieces.push(UploadPiece {
                    offset,
                    len,
                    dst,
                    dst_base: job.dst_base,
                }),
            }
            window.len = window.len.max(offset + len);
            done += len;
        }
    }
    windows
}

/// A page-cache hint for a file range; `len = 0` reaches to the end. Failing costs only speed
/// or cache.
fn advise(file: &File, start: usize, len: usize, advice: libc::c_int) {
    // SAFETY: a call on an open descriptor that touches no memory of this process.
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            start as libc::off_t,
            len as libc::off_t,
            advice,
        );
    }
}

/// Copies every job from the shards to the device, in file order on a few threads.
///
/// Each thread reads a window of the file into its registered staging buffer, enqueues the
/// copies of all tensors in it, and waits once. Reading instead of touching the mapping avoids
/// a page fault per page, and there are no mapped pages to tear down when a window leaves the
/// page cache again.
pub(crate) fn upload(store: &Store, jobs: Vec<CopyJob>, ctx: &CudaContext) -> Result<(), String> {
    let windows = plan_upload(jobs, UPLOAD_WINDOW_BYTES, UPLOAD_GAP_BYTES);
    let path = |archive: usize| store.archives[archive].file_path().display();
    let files = store
        .archives
        .iter()
        .map(|a| File::open(a.file_path()).map_err(|e| format!("{}: {e}", a.file_path().display())))
        .collect::<Result<Vec<_>, _>>()?;
    let raw_ctx = current_context_raw().map_err(cuda)? as usize;
    let next = AtomicUsize::new(0);
    let worker = || -> Result<(), String> {
        // SAFETY: `ctx` retains this context for longer than the scoped threads run.
        unsafe { set_current_context_raw(raw_ctx as bare_cuda::ffi::CUcontext) }.map_err(cuda)?;
        let stream = CudaStream::new_non_blocking().map_err(cuda)?;
        let mut staging = RegisteredStagingBuffer::new(UPLOAD_WINDOW_BYTES).map_err(cuda)?;
        while let Some(window) = windows.get(next.fetch_add(1, Ordering::Relaxed)) {
            let file = &files[window.archive];
            // Queues the whole window at the drive, which the read alone does piecemeal.
            advise(file, window.start, window.len, libc::POSIX_FADV_WILLNEED);
            file.read_exact_at(
                &mut staging.as_mut_slice()[..window.len],
                window.start as u64,
            )
            .map_err(|e| format!("{}: {e}", path(window.archive)))?;
            advise(file, window.start, window.len, libc::POSIX_FADV_DONTNEED);
            let host = staging.as_slice();
            let enqueued = window.pieces.iter().try_for_each(|p| {
                copy_to_device_async(p.dst, &host[p.offset..p.offset + p.len], &stream)
            });
            // The copies read `staging`, so wait even after an error.
            stream.synchronize().and(enqueued).map_err(cuda)?;
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..UPLOAD_THREADS.min(windows.len()))
            .map(|_| scope.spawn(worker))
            .collect();
        // Join them all before reporting the first error.
        let results: Vec<_> = threads.into_iter().map(|t| t.join()).collect();
        results
            .into_iter()
            .try_for_each(|r| r.map_err(|_| "weight upload thread panicked".to_string())?)
    })?;
    // The pages that two windows share, and any read ahead of them.
    for file in &files {
        advise(file, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    ctx.synchronize().map_err(cuda)
}

// ---------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------

/// Owns device buffers. A dry arena only adds up their sizes and hands out null addresses, so
/// the same code first measures a model and then builds it.
pub(crate) struct Arena {
    dry: bool,
    pub(crate) bytes: u64,
    buffers: Vec<DeviceBuffer>,
}

impl Arena {
    pub(crate) fn new(dry: bool) -> Self {
        Self {
            dry,
            bytes: 0,
            buffers: Vec::new(),
        }
    }

    pub(crate) fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        self.bytes += bytes as u64;
        if self.dry {
            return Ok(0);
        }
        let buffer = DeviceBuffer::alloc(bytes).map_err(cuda)?;
        let ptr = buffer.as_device_ptr();
        self.buffers.push(buffer);
        Ok(ptr)
    }

    pub(crate) fn zero(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.buffers
            .iter_mut()
            .try_for_each(|b| b.memset_zero(stream))
            .map_err(cuda)
    }
}

/// Allocates weights and records the copies that fill them. `at` lists name prefixes to try in
/// order.
pub(crate) struct Loader<'a> {
    pub(crate) store: &'a Store,
    pub(crate) arena: Arena,
    pub(crate) copies: Vec<CopyJob>,
    pub(crate) quantize: Vec<QuantizeJob>,
    fp8_trunk: bool,
    fp8_gdp: bool,
}

impl<'a> Loader<'a> {
    /// With `dry`, only checks tensors and measures memory.
    pub(crate) fn new(store: &'a Store, (fp8_trunk, fp8_gdp): (bool, bool), dry: bool) -> Self {
        Self {
            store,
            arena: Arena::new(dry),
            copies: Vec::new(),
            quantize: Vec::new(),
            fp8_trunk,
            fp8_gdp,
        }
    }

    /// [`Self::matrix`], in MXFP8 if the trunk is. Then every part needs its `qscale_weight`.
    pub(crate) fn trunk_matrix(
        &mut self,
        at: &[String],
        cols: usize,
        parts: &[(&str, usize)],
    ) -> Result<LinearWeight, String> {
        if self.fp8_trunk {
            self.mxfp8(at, cols, parts, Fp8Scales::Shipped)
        } else {
            self.matrix(at, cols, parts).map(LinearWeight::Bf16)
        }
    }

    /// [`Self::matrix`], in MXFP8 if the Gated DeltaProduct layers are.
    fn gdp_matrix(
        &mut self,
        at: &[String],
        cols: usize,
        parts: &[(&str, usize)],
    ) -> Result<LinearWeight, String> {
        if self.fp8_gdp {
            self.mxfp8(at, cols, parts, Fp8Scales::Dynamic)
        } else {
            self.matrix(at, cols, parts).map(LinearWeight::Bf16)
        }
    }

    /// BF16 matrices stacked by rows, for [`quantize`] to turn into MXFP8.
    fn mxfp8(
        &mut self,
        at: &[String],
        cols: usize,
        parts: &[(&str, usize)],
        from: Fp8Scales,
    ) -> Result<LinearWeight, String> {
        let rows: usize = parts.iter().map(|(_, rows)| rows).sum();
        let data = self.arena.alloc(rows * cols)?;
        let exponents = self.arena.alloc(rows * (cols / MX_BLOCK))?;
        let mut job = QuantizeJob {
            parts: Vec::new(),
            scales: Vec::new(),
            rows,
            cols,
            data,
            exponents,
        };
        for &(module, rows) in parts {
            let name = self.name(at, &format!("{module}.weight"));
            let (archive, view) = self.store.get(&name)?;
            view.expect_dtype(DType::BF16)?;
            view.expect_shape(&[rows, cols])?;
            let start = self.store.archives[archive].tensor_file_offset(&view) as usize;
            job.parts.push((archive, start, view.byte_len()));
            if from == Fp8Scales::Shipped {
                let name = self.name(at, &format!("{module}.qscale_weight"));
                let (_, view) = self
                    .store
                    .get(&name)
                    .map_err(|e| format!("{e}: an FP8 trunk needs the checkpoint's scales"))?;
                view.expect_dtype(DType::F32)?;
                view.expect_shape(&[rows, cols / MX_BLOCK])?;
                job.scales.push(name);
            }
        }
        if !self.arena.dry {
            self.quantize.push(job);
        }
        let scales = exponents;
        Ok(LinearWeight::MxFp8 { data, scales })
    }

    fn name(&self, at: &[String], suffix: &str) -> String {
        let candidates = || at.iter().map(|prefix| format!("{prefix}{suffix}"));
        candidates()
            .find(|name| self.store.by_name.contains_key(name))
            // Missing everywhere: the lookup then reports the primary name.
            .unwrap_or_else(|| candidates().next().expect("at least one prefix"))
    }

    fn copy(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[usize],
        dst: u64,
        dst_base: u64,
    ) -> Result<usize, String> {
        let (archive, view) = self.store.get(name)?;
        view.expect_dtype(dtype)?;
        view.expect_shape(shape)?;
        if !self.arena.dry {
            self.copies.push(CopyJob {
                archive,
                start: self.store.archives[archive].tensor_file_offset(&view) as usize,
                len: view.byte_len(),
                dst,
                dst_base,
            });
        }
        Ok(view.byte_len())
    }

    /// Small tensors, joined along the first axis, as FP32: exact for either stored type.
    pub(crate) fn floats(
        &mut self,
        at: &[String],
        parts: &[(&str, &[usize])],
    ) -> Result<u64, String> {
        let mut bytes = Vec::new();
        for (suffix, shape) in parts {
            let values = self.store.floats(&self.name(at, suffix), shape)?;
            bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
        let ptr = self.arena.alloc(bytes.len())?;
        if !self.arena.dry {
            copy_to_device_sync(ptr, &bytes).map_err(cuda)?;
        }
        Ok(ptr)
    }

    /// BF16 matrices with the same input, stacked by rows so that one linear computes them all.
    pub(crate) fn matrix(
        &mut self,
        at: &[String],
        cols: usize,
        parts: &[(&str, usize)],
    ) -> Result<u64, String> {
        let rows: usize = parts.iter().map(|(_, rows)| rows).sum();
        let ptr = self.arena.alloc(rows * cols * 2)?;
        let mut dst = ptr;
        for &(module, rows) in parts {
            let name = self.name(at, &format!("{module}.weight"));
            dst += self.copy(&name, DType::BF16, &[rows, cols], dst, ptr)? as u64;
        }
        Ok(ptr)
    }

    /// Matrix `w` of every expert, contiguous.
    fn experts(
        &mut self,
        at: &[String],
        w: &str,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<MxExperts, String> {
        let packed = self.arena.alloc(experts * rows * (cols / 2))?;
        let scales = self.arena.alloc(experts * rows * (cols / MX_BLOCK))?;
        let (mut to_packed, mut to_scales) = (packed, scales);
        for e in 0..experts {
            let name = self.name(at, &format!("experts.{e}.{w}.weight"));
            to_packed += self.copy(&name, DType::U8, &[rows, cols / 2], to_packed, packed)? as u64;
            let name = format!("{name}_scale");
            to_scales +=
                self.copy(&name, DType::U8, &[rows, cols / MX_BLOCK], to_scales, scales)? as u64;
        }
        Ok(MxExperts { packed, scales })
    }
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------
//
// Everything below holds device addresses. The arenas in the engine own the memory.

pub(crate) struct Read {
    logit: u64,
    norm: u64,
}

impl Read {
    fn load(
        l: &mut Loader,
        at: &[String],
        logit: &str,
        norm: &str,
        c: &Config,
    ) -> Result<Self, String> {
        Ok(Self {
            logit: l.floats(at, &[(logit, &[c.streams])])?,
            norm: l.floats(at, &[(norm, &[c.dim])])?,
        })
    }

    fn to(&self, out: u64) -> WideRead {
        WideRead {
            read_logit: self.logit,
            norm: self.norm,
            out,
        }
    }
}

struct Connection {
    read: Read,
    write_logit: u64,
    retention_logit: u64,
}

impl Connection {
    fn load(l: &mut Loader, at: &[String], branch: &str, c: &Config) -> Result<Self, String> {
        let name = |part: &str| format!("{branch}_connection.{part}");
        let norm = format!("{branch}_norm.weight");
        Ok(Self {
            read: Read::load(l, at, &name("reader.read_logit"), &norm, c)?,
            write_logit: l.floats(at, &[(&name("writer.write_logit"), &[c.streams])])?,
            retention_logit: l.floats(
                at,
                &[(&name("writer.discount.retention_logit"), &[c.streams])],
            )?,
        })
    }
}

struct Gdp {
    /// `[wq | wk | wv | wo_gate | w_decay | w_beta]`.
    proj: LinearWeight,
    conv: u64,
    a_log: u64,
    dt_bias: u64,
    o_norm: u64,
    wo: LinearWeight,
    /// `[conv_dim, 3]` BF16 raw inputs, oldest first.
    conv_state: u64,
    /// `[heads, v_dim, k_dim]` FP32.
    state: u64,
    /// Both states from before each row of the last verify pass, `[verify_rows, ..]`.
    conv_snap: u64,
    state_snap: u64,
}

impl Gdp {
    fn load(
        l: &mut Loader,
        (state, scratch): (&mut Arena, &mut Arena),
        at: &[String],
        c: &Config,
        verify_rows: usize,
    ) -> Result<Self, String> {
        let g = c.gdp;
        let q = g.heads * g.k_dim;
        let (k, v) = (q * g.householder, g.out_dim() * g.householder);
        Ok(Self {
            proj: l.gdp_matrix(
                at,
                c.dim,
                &[
                    ("attention.wq", q),
                    ("attention.wk", k),
                    ("attention.wv", v),
                    ("attention.wo_gate", g.out_dim()),
                    ("attention.w_decay", g.heads),
                    ("attention.w_beta", g.heads * g.householder),
                ],
            )?,
            conv: l.floats(
                at,
                &[
                    ("attention.q_conv1d.weight", &[q, GDP_CONV]),
                    ("attention.k_conv1d.weight", &[k, GDP_CONV]),
                    ("attention.v_conv1d.weight", &[v, GDP_CONV]),
                ],
            )?,
            a_log: l.floats(at, &[("attention.decay.A_log", &[g.heads])])?,
            dt_bias: l.floats(at, &[("attention.decay.dt_bias", &[g.heads])])?,
            o_norm: l.floats(at, &[("attention.o_norm.weight", &[g.out_dim()])])?,
            wo: l.gdp_matrix(at, g.out_dim(), &[("attention.wo", c.dim)])?,
            conv_state: state.alloc(conv_state_bytes(g))?,
            state: state.alloc(recurrent_state_bytes(g))?,
            conv_snap: scratch.alloc(verify_rows * conv_state_bytes(g))?,
            state_snap: scratch.alloc(verify_rows * recurrent_state_bytes(g))?,
        })
    }
}

fn conv_state_bytes(g: GdpShape) -> usize {
    g.conv_dim() * (GDP_CONV - 1) * 2
}

fn recurrent_state_bytes(g: GdpShape) -> usize {
    g.heads * g.v_dim * g.k_dim * 4
}

pub(crate) struct Dsa {
    /// `[wq | wk | wv | indexer.wk | indexer.weights_proj]`, the last two only without
    /// `index_proj`.
    proj: LinearWeight,
    /// `[indexer.wk | indexer.weights_proj]` in BF16 next to an MXFP8 `proj`: the checkpoint has
    /// no scales for them.
    index_proj: Option<u64>,
    wo: LinearWeight,
    /// `(weight, bias)`.
    q_norm: (u64, u64),
    pub(crate) k_norm: (u64, u64),
    index_wq: LinearWeight,
    /// Which of the engine's cache pairs is this layer's.
    pub(crate) cache: usize,
}

impl Dsa {
    pub(crate) fn load(
        l: &mut Loader,
        at: &[String],
        cache: usize,
        c: &Config,
    ) -> Result<Self, String> {
        let width = c.heads * c.head_dim;
        let mut norm = |name: &str, n: usize| -> Result<(u64, u64), String> {
            let name = |part: &str| format!("attention.indexer.{name}.{part}");
            Ok((
                l.floats(at, &[(&name("weight"), &[n])])?,
                l.floats(at, &[(&name("bias"), &[n])])?,
            ))
        };
        let q_norm = norm("q_input_norm", c.dim)?;
        let k_norm = norm("k_norm", c.index_dim)?;
        let parts = [
            ("attention.wq", width),
            ("attention.wk", c.head_dim),
            ("attention.wv", c.head_dim),
            ("attention.indexer.wk", c.index_dim),
            ("attention.indexer.weights_proj", c.index_heads),
        ];
        let (proj, index_proj) = if l.fp8_trunk {
            let (qkv, index) = parts.split_at(3);
            let proj = l.trunk_matrix(at, c.dim, qkv)?;
            (proj, Some(l.matrix(at, c.dim, index)?))
        } else {
            (l.matrix(at, c.dim, &parts)?.into(), None)
        };
        Ok(Self {
            q_norm,
            k_norm,
            proj,
            index_proj,
            wo: l.trunk_matrix(at, width, &[("attention.wo", c.dim)])?,
            index_wq: l.trunk_matrix(
                at,
                c.dim,
                &[("attention.indexer.wq_b", c.index_heads * c.index_dim)],
            )?,
            cache,
        })
    }
}

pub(crate) struct Mlp {
    w1: LinearWeight,
    w2: LinearWeight,
    hidden: usize,
}

impl Mlp {
    fn load(
        l: &mut Loader,
        at: &[String],
        module: &str,
        hidden: usize,
        c: &Config,
    ) -> Result<Self, String> {
        Ok(Self {
            w1: l.trunk_matrix(at, c.dim, &[(&format!("{module}.w1"), hidden)])?,
            w2: l.trunk_matrix(at, hidden, &[(&format!("{module}.w2"), c.dim)])?,
            hidden,
        })
    }
}

pub(crate) struct Moe {
    gate: u64,
    biases: u64,
    down: u64,
    w1: MxExperts,
    w2: MxExperts,
    w2_k32: bool,
    norm: u64,
    up: u64,
    pub(crate) shared: Mlp,
}

impl Moe {
    pub(crate) fn load(l: &mut Loader, at: &[String], c: &Config) -> Result<Self, String> {
        let MoeShape {
            experts,
            latent,
            hidden,
            ..
        } = c.moe;
        Ok(Self {
            gate: l.matrix(at, c.dim, &[("gate", experts)])?,
            biases: l.floats(at, &[("router_biases", &[experts])])?,
            down: l.matrix(at, c.dim, &[("routed_expert_down_proj", latent)])?,
            w1: l.experts(at, "w1", experts, hidden, latent)?,
            w2: l.experts(at, "w2", experts, latent, hidden)?,
            w2_k32: false,
            norm: l.floats(at, &[("routed_expert_norm.weight", &[latent])])?,
            up: l.matrix(at, latent, &[("routed_expert_up_proj", c.dim)])?,
            shared: Mlp::load(l, at, "shared_experts", c.shared_hidden, c)?,
        })
    }
}

enum Mixer {
    Gdp(Gdp),
    Dsa(Dsa),
}

enum Ffn {
    None,
    Dense(Connection, Mlp),
    /// The FFN connection, the read that feeds the routed experts, and the experts.
    Moe(Connection, Read, Box<Moe>),
}

struct Block {
    /// Sublayer index of the mixer.
    sublayer: usize,
    connection: Connection,
    mixer: Mixer,
    ffn: Ffn,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FastPrefillFlags {
    pub(crate) enabled: bool,
    pub(crate) w8a8: bool,
    pub(crate) w4a4: bool,
    pub(crate) mqa: bool,
    pub(crate) topk: bool,
}

impl FastPrefillFlags {
    fn from_option(enabled: bool) -> Self {
        if !enabled {
            return Self::default();
        }
        let on = |key: &str| std::env::var(key).as_deref() != Ok("0");
        Self {
            enabled: true,
            w8a8: on("BARE_NEMOCHONK_FAST_W8A8"),
            w4a4: on("BARE_NEMOCHONK_FAST_W4A4"),
            mqa: on("BARE_NEMOCHONK_FAST_MQA"),
            topk: on("BARE_NEMOCHONK_FAST_TOPK"),
        }
    }
}

/// Activations of one pass, `[rows, ..]` BF16 unless noted.
pub(crate) struct Scratch {
    prefill_rows: usize,
    fast_prefill: FastPrefillFlags,
    fast_act_q: u64,
    fast_act_s: u64,
    fast_act_max_k: usize,
    fast_idx_bmax: u64,
    ld_idx_bmax: usize,
    pair_hidden_bytes: usize,
    streams: u64,
    pub(crate) mixer_in: u64,
    pub(crate) shortcut_in: u64,
    pub(crate) ffn_in: u64,
    /// A mixer's joint projection.
    proj: u64,
    ld_proj: usize,
    conv: u64,
    gdp_out: u64,
    /// Input of the mixer's output projection.
    mixed: u64,
    pub(crate) mixer_out: u64,
    index_in: u64,
    index_q: u64,
    index_k: u64,
    /// `[index_rows, ld_scores]` FP32.
    scores: u64,
    ld_scores: usize,
    /// Rows per indexer launch, from [`index_rows`].
    index_rows: usize,
    /// `[rows, topk]` i32.
    selected: u64,
    /// `[rows, experts]` FP32.
    router_logits: u64,
    /// `[rows, topk]` i32 and FP32.
    expert_ids: u64,
    expert_weights: u64,
    jobs: MoeJobs,
    latent_in: u64,
    /// `[rows * topk, hidden]` and `[rows * topk, latent]`.
    pair_hidden: u64,
    nz_mask: u64,
    pair_out: u64,
    latent_out: u64,
    latent_normed: u64,
    pub(crate) routed: u64,
    ffn_hidden: u64,
    pub(crate) ffn_out: u64,
    /// `[dim]`: the last token's hidden state after the final norm.
    pub(crate) hidden: u64,
    /// `[rows, dim]`: every row's, when a pass reads them all out.
    hiddens: u64,
    /// `[vocab]` FP32.
    pub(crate) logits: u64,
    /// `{ i32 id, f32 max }`.
    argmax: u64,
}

/// Rows per indexer launch of passes of up to `rows` tokens: [`INDEX_ROWS`], or on long contexts
/// as many as [`INDEX_SCORE_BYTES`] holds, in whole tensor-core operands of 16 where possible.
fn index_rows(rows: usize, ld_scores: usize) -> usize {
    let fit = (INDEX_SCORE_BYTES / (ld_scores * 4)).clamp(1, INDEX_ROWS);
    let whole = if fit >= 16 { fit / 16 * 16 } else { fit };
    rows.min(whole)
}

impl Scratch {
    pub(crate) fn new(
        a: &mut Arena,
        c: &Config,
        rows: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        let width = c.heads * c.head_dim;
        let ld_proj = c.gdp_proj().max(c.dsa_proj()).next_multiple_of(8);
        let ld_scores = max_seq_len.next_multiple_of(4);
        let index_rows = index_rows(rows, ld_scores);
        let pairs = rows * c.moe.topk;
        let pair_hidden_bytes = pairs * c.moe.hidden * 2;
        let mut bf16 = |n: usize| a.alloc(n * 2);
        Ok(Self {
            prefill_rows: rows,
            fast_prefill: FastPrefillFlags::default(),
            fast_act_q: 0,
            fast_act_s: 0,
            fast_act_max_k: 0,
            fast_idx_bmax: 0,
            ld_idx_bmax: 0,
            pair_hidden_bytes,
            streams: bf16(rows * c.streams * c.dim)?,
            mixer_in: bf16(rows * c.dim)?,
            shortcut_in: bf16(rows * c.dim)?,
            ffn_in: bf16(rows * c.dim)?,
            proj: bf16(rows * ld_proj)?,
            ld_proj,
            conv: bf16(rows * c.gdp.conv_dim())?,
            gdp_out: bf16(rows * c.gdp.out_dim())?,
            mixed: bf16(rows * width.max(c.gdp.out_dim()))?,
            mixer_out: bf16(rows * c.dim)?,
            index_in: bf16(rows * c.dim)?,
            index_q: bf16(rows * c.index_heads * c.index_dim)?,
            index_k: bf16(rows * c.index_dim)?,
            latent_in: bf16(rows * c.moe.latent)?,
            pair_hidden: bf16(pairs * c.moe.hidden)?,
            pair_out: bf16(pairs * c.moe.latent)?,
            latent_out: bf16(rows * c.moe.latent)?,
            latent_normed: bf16(rows * c.moe.latent)?,
            routed: bf16(rows * c.dim)?,
            ffn_hidden: bf16(rows * c.shared_hidden.max(c.dense_hidden))?,
            ffn_out: bf16(rows * c.dim)?,
            hidden: bf16(c.dim)?,
            hiddens: bf16(rows * c.dim)?,
            nz_mask: a.alloc(pairs * moe_nz_mask_words(c.moe.hidden) * 4)?,
            scores: a.alloc(index_rows * ld_scores * 4)?,
            ld_scores,
            index_rows,
            selected: a.alloc(rows * c.topk.min(max_seq_len) * 4)?,
            router_logits: a.alloc(rows * c.moe.experts * 4)?,
            expert_ids: a.alloc(pairs * 4)?,
            expert_weights: a.alloc(pairs * 4)?,
            jobs: MoeJobs {
                order: a.alloc(pairs * 4)?,
                jobs: a.alloc(max_moe_jobs(pairs, c.moe.experts) * MOE_JOB_BYTES)?,
                n_jobs: a.alloc(4)?,
            },
            logits: a.alloc(c.vocab * 4)?,
            argmax: a.alloc(8)?,
        })
    }

    pub(crate) fn enable_fast_prefill(
        &mut self,
        a: &mut Arena,
        c: &Config,
        enabled: bool,
    ) -> Result<(), String> {
        let flags = FastPrefillFlags::from_option(enabled);
        self.fast_prefill = flags;
        if !flags.enabled {
            return Ok(());
        }
        let rows = self.prefill_rows;
        let max_k = c
            .dim
            .max(c.gdp.out_dim())
            .max(c.heads * c.head_dim)
            .max(c.shared_hidden.max(c.dense_hidden))
            .max(c.moe.latent);
        self.fast_act_max_k = max_k;
        self.fast_act_q = a.alloc(rows * max_k)?;
        self.fast_act_s = a.alloc(rows * (max_k / MX_BLOCK))?;
        let ld_bmax = indexer_block_max_cols(self.ld_scores);
        self.ld_idx_bmax = ld_bmax;
        self.fast_idx_bmax = a.alloc(self.index_rows * ld_bmax * 4)?;
        Ok(())
    }
}

/// What a pass computes past the last block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Readout {
    Nothing,
    /// The last row's hidden state, logits and argmax.
    Last,
    /// Every row's hidden state, and with `predict` also what `Last` computes.
    Hiddens {
        predict: bool,
    },
    /// Every row's hidden state, logits and argmax, and the recurrent state before each row.
    Verify,
}

/// One pass over `rows` tokens.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pass {
    pub(crate) rows: usize,
    /// Device address of the first row's position, one i32.
    pub(crate) pos: u64,
    /// Bound on the positions any row sees. Sizes the indexer grid.
    pub(crate) keys: usize,
    /// Some row sees more than `topk` positions.
    pub(crate) sparse: bool,
    pub(crate) readout: Readout,
}

/// Logits and argmax of every row of a verify pass.
struct VerifyOut {
    /// `[verify_rows, vocab]` FP32.
    logits: u64,
    /// `[verify_rows]` of `{ i32 id, f32 max }`.
    argmax: u64,
}

/// The layers a target block and the drafter have in common, on one stream and one set of
/// activations.
pub(crate) struct Layers {
    pub(crate) kernels: Arc<NemoChonkKernels>,
    pub(crate) stream: CudaStream,
    pub(crate) cfg: Config,
    pub(crate) s: Scratch,
    /// [`NemoChonkCudaOptions::fast_indexer`].
    pub(crate) fast_indexer: bool,
    /// `[kv, indexer]` cache base of each DSA layer.
    pub(crate) caches: Vec<[u64; 2]>,
}

struct Net {
    layers: Layers,
    embeddings: u64,
    output: u64,
    output_weight: LinearWeight,
    moe_stream: Option<CudaStream>,
    ev_moe_fork: Option<CudaEvent>,
    ev_moe_join: Option<CudaEvent>,
    moe_overlap: bool,
    sparse_w2: bool,
    readout: Read,
    blocks: Vec<Block>,
    verify: VerifyOut,
    /// `[PREFILL_ROWS]` u32 and one i32.
    d_tokens: DeviceBuffer,
    d_pos: DeviceBuffer,
    // Shared by all target graphs on this stream, including swapped and batched lanes.
    router_error: DeviceBuffer,
    argmax_scratch: u64,
    /// [`NemoChonkCudaOptions::tap_layers`], and what they gave:
    /// `[PREFILL_ROWS, taps, dim]` BF16.
    tap_layers: Vec<usize>,
    taps: u64,
    /// Loaded with the taps, which use its strided copy, or once someone asks.
    common: OnceLock<InklingKernels>,
}

/// Address of BF16 element `n`.
pub(crate) fn bf16_at(ptr: u64, n: usize) -> u64 {
    ptr + 2 * n as u64
}

pub(crate) type Launch = Result<(), CudaError>;

impl Net {
    /// Keeps `features [rows, dim]` of `sublayer` if it is tapped.
    fn tap(&self, sublayer: usize, features: u64, rows: usize) -> Launch {
        let Some(slot) = self.tap_layers.iter().position(|&l| l == sublayer) else {
            return Ok(());
        };
        let (l, dim) = (&self.layers, self.layers.cfg.dim);
        let kernels = self.common.get().expect("loaded with the taps");
        let (to, stride) = (bf16_at(self.taps, slot * dim), self.tap_layers.len() * dim);
        kernels.copy_rows_strided_bf16(
            &l.stream,
            features,
            to,
            rows as i32,
            dim as i32,
            stride as i32,
        )
    }

    /// Called only after the pass stream has synchronized successfully.
    fn check_router(&self) -> Result<(), String> {
        // SAFETY: managed i32 zeroed on this stream before the pass. All writers
        // have completed, and no other stream uses this engine-owned buffer.
        router_status(unsafe { self.router_error.as_host_slice::<i32>()[0] })
    }

    /// Waits for the pass stream, and on error also drains `moe_stream`.
    pub(crate) fn finish_pass(&self, enqueued: Launch) -> Result<(), String> {
        let sync = self.layers.stream.synchronize();
        if enqueued.is_err() || sync.is_err() {
            if let Some(moe_st) = &self.moe_stream {
                let _ = moe_st.synchronize();
            }
        }
        sync.and(enqueued).map_err(cuda)
    }

    /// Enqueues one pass. Every launch depends only on `pass`, so it can be captured.
    fn forward(&self, pass: Pass) -> Launch {
        let l = &self.layers;
        self.forward_with(pass, |mixer| match mixer {
            Mixer::Gdp(gdp) => l.gdp(gdp, pass.rows, pass.readout == Readout::Verify),
            Mixer::Dsa(dsa) => l.dsa(dsa, pass),
        })
    }

    /// Enqueues one token for each of `lanes`, whose ids start the token buffer, and leaves
    /// their logits in `logits [lanes, vocab]`. Everything without sequence state runs once
    /// over all rows; on up to [`GEMV_ROWS`] of them, no row depends on the others. Each lane's
    /// recurrence and attention run alone on its own state. Depends only on its arguments.
    fn forward_lanes(&self, lanes: &[LaneRow<'_>], logits: u64, capture: bool) -> Launch {
        let (l, rows) = (&self.layers, lanes.len());
        let pass = |rows, pos, keys, sparse| Pass {
            rows,
            pos,
            keys,
            sparse,
            readout: Readout::Hiddens { predict: false },
        };
        let mut gdp_layer = 0;
        self.forward_with(pass(rows, 0, 0, false), |mixer| match mixer {
            Mixer::Gdp(gdp) => {
                l.gdp_project(gdp, rows)?;
                for (r, lane) in lanes.iter().enumerate() {
                    l.gdp_advance(gdp, r, 1, lane.state.gdp[gdp_layer], [0, 0])?;
                }
                gdp_layer += 1;
                l.gdp_finish(gdp, rows)
            }
            Mixer::Dsa(dsa) => {
                l.dsa_project(dsa, rows)?;
                for (r, lane) in lanes.iter().enumerate() {
                    let keys = if capture { lane.keys } else { lane.live };
                    let pass = pass(1, lane.state.pos, keys, lane.sparse);
                    l.dsa_attend(dsa, r, pass, lane.state.caches[dsa.cache])?;
                }
                l.dsa_finish(dsa, rows)
            }
        })?;
        let shape = (l.cfg.vocab, l.cfg.dim);
        l.dense(
            rows,
            l.s.hiddens,
            self.output_weight,
            shape,
            logits,
            DenseOut::F32,
        )
    }

    /// The pass around the mixers. `mixer` takes `s.mixer_in` to `s.mixer_out`.
    fn forward_with(&self, pass: Pass, mut mixer: impl FnMut(&Mixer) -> Launch) -> Launch {
        let l = &self.layers;
        let (k, st, c, s) = (&l.kernels, &l.stream, &l.cfg, &l.s);
        let Pass { rows, .. } = pass;
        let wide = |write, read, second| {
            k.wide_write_read(
                st, s.streams, rows, c.streams, c.dim, c.eps, write, read, second,
            )
        };
        let write = |to: &Connection, update, extra| {
            Some(WideWrite {
                update,
                extra,
                write_logit: to.write_logit,
                retention_logit: to.retention_logit,
                max_forget: c.max_forget,
            })
        };
        let tokens = self.d_tokens.as_device_ptr();
        k.wide_init(
            st,
            tokens,
            self.embeddings,
            s.streams,
            rows,
            c.streams,
            c.dim,
        )?;
        // Each sublayer's write is fused with the next sublayer's read.
        let mut pending = None;
        for block in &self.blocks {
            // Routed experts read the streams from before the mixer's write.
            let shortcut = match &block.ffn {
                Ffn::Moe(_, shortcut, _) => Some(shortcut.to(s.shortcut_in)),
                _ => None,
            };
            wide(pending, block.connection.read.to(s.mixer_in), shortcut)?;
            self.tap(block.sublayer, s.mixer_in, rows)?;
            mixer(&block.mixer)?;
            pending = write(&block.connection, s.mixer_out, 0);
            match &block.ffn {
                Ffn::None => {}
                Ffn::Dense(connection, mlp) => {
                    wide(pending, connection.read.to(s.ffn_in), None)?;
                    l.mlp(mlp, rows)?;
                    pending = write(connection, s.ffn_out, 0);
                }
                Ffn::Moe(connection, _, moe) => {
                    wide(pending, connection.read.to(s.ffn_in), None)?;
                    // Skip overlap during W8A8/W4A4 prefill because both paths share fast_act_{q,s}.
                    let overlap = self.moe_overlap
                        && self.moe_stream.is_some()
                        && (rows <= GEMV_ROWS
                            || (!s.fast_prefill.w8a8 && !s.fast_prefill.w4a4));
                    if overlap {
                        let moe_st = self.moe_stream.as_ref().unwrap();
                        let ev_fork = self.ev_moe_fork.as_ref().unwrap();
                        let ev_join = self.ev_moe_join.as_ref().unwrap();
                        ev_fork.record(st)?;
                        ev_fork.wait_on_stream(moe_st)?;
                        let forked: Launch = (|| {
                            l.routed_checked_on(
                                moe_st,
                                moe,
                                rows,
                                self.router_error.as_device_ptr(),
                                self.sparse_w2,
                            )?;
                            ev_join.record(moe_st)?;
                            l.mlp(&moe.shared, rows)
                        })();
                        if forked.is_err() {
                            let _ = ev_join.record(moe_st);
                        }
                        let joined = ev_join.wait_on_stream(st);
                        forked.and(joined)?;
                    } else {
                        l.routed_checked_on(
                            st,
                            moe,
                            rows,
                            self.router_error.as_device_ptr(),
                            self.sparse_w2,
                        )?;
                        l.mlp(&moe.shared, rows)?;
                    }
                    pending = write(connection, s.routed, s.ffn_out);
                }
            }
        }
        let (first, count, hidden) = match pass.readout {
            Readout::Nothing => return Ok(()),
            Readout::Last => (rows - 1, 1, s.hidden),
            Readout::Hiddens { .. } | Readout::Verify => (0, rows, s.hiddens),
        };
        let row = |ptr: u64| match ptr {
            0 => 0,
            ptr => bf16_at(ptr, first * c.dim),
        };
        k.wide_write_read(
            st,
            bf16_at(s.streams, first * c.streams * c.dim),
            count,
            c.streams,
            c.dim,
            c.eps,
            pending.map(|w| WideWrite {
                update: row(w.update),
                extra: row(w.extra),
                ..w
            }),
            self.readout.to(hidden),
            None,
        )?;
        self.tap(c.sublayers(), hidden, count)?;
        let head = |hidden, logits, rows| {
            let weight = (c.vocab, c.dim);
            l.dense(rows, hidden, self.output_weight, weight, logits, DenseOut::F32)
        };
        match pass.readout {
            Readout::Hiddens { predict: false } | Readout::Nothing => return Ok(()),
            Readout::Hiddens { predict: true } => {
                let last = bf16_at(s.hiddens, (rows - 1) * c.dim);
                copy_device_async(s.hidden, last, c.dim * 2, st)?;
            }
            Readout::Last => {}
            Readout::Verify => {
                let out = &self.verify;
                head(s.hiddens, out.logits, rows)?;
                return (0..rows).try_for_each(|r| {
                    let logits = out.logits + (r * c.vocab * 4) as u64;
                    let argmax = out.argmax + (r * 8) as u64;
                    k.argmax(st, logits, c.vocab, self.argmax_scratch, argmax)
                });
            }
        }
        head(s.hidden, s.logits, 1)?;
        k.argmax(st, s.logits, c.vocab, self.argmax_scratch, s.argmax)
    }
}

impl Layers {
    /// `y [rows, n] = x [rows, k] W [n, k]^T`, tightly packed.
    pub(crate) fn dense(
        &self,
        rows: usize,
        x: u64,
        w: impl Into<LinearWeight>,
        (n, k): (usize, usize),
        y: u64,
        out: DenseOut,
    ) -> Launch {
        self.dense_on(&self.stream, rows, x, w, (n, k), y, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_on(
        &self,
        st: &CudaStream,
        rows: usize,
        x: u64,
        w: impl Into<LinearWeight>,
        (n, k): (usize, usize),
        y: u64,
        out: DenseOut,
    ) -> Launch {
        self.linear_on(st, rows, (x, k), w.into(), (y, n), (n, k), out)
    }

    /// [`Self::dense`] with strides.
    fn linear(
        &self,
        rows: usize,
        x: (u64, usize),
        w: LinearWeight,
        y: (u64, usize),
        (n, k): (usize, usize),
        out: DenseOut,
    ) -> Launch {
        self.linear_on(&self.stream, rows, x, w, y, (n, k), out)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_on(
        &self,
        st: &CudaStream,
        rows: usize,
        x: (u64, usize),
        w: LinearWeight,
        y: (u64, usize),
        (n, k): (usize, usize),
        out: DenseOut,
    ) -> Launch {
        match w {
            LinearWeight::Bf16(w) => self.kernels.dense(st, x, w, y, rows, n, k, out),
            LinearWeight::MxFp8 { data, scales } => {
                let w = (data, scales);
                let s = &self.s;
                if s.fast_prefill.w8a8
                    && s.fast_act_q != 0
                    && rows > GEMV_ROWS
                    && rows <= s.prefill_rows
                    && k.is_multiple_of(64)
                    && k <= s.fast_act_max_k
                {
                    let a_buf = (s.fast_act_q, s.fast_act_s);
                    self.kernels.quantize_act_mxfp8(st, x, a_buf, rows, k)?;
                    self.kernels
                        .dense_mxfp8_w8a8(st, a_buf, w, y, rows, n, k, out)
                } else {
                    self.kernels.dense_mxfp8(st, x, w, y, rows, n, k, out)
                }
            }
        }
    }

    /// The outputs `part` of a DSA layer's joint projection of `x [rows, dim]`, into
    /// `y [rows, ld]`.
    pub(crate) fn project_dsa(
        &self,
        w: &Dsa,
        part: std::ops::Range<usize>,
        x: u64,
        (y, ld): (u64, usize),
        rows: usize,
    ) -> Launch {
        let dim = self.cfg.dim;
        let run = |w, n: std::ops::Range<usize>| {
            let to = (bf16_at(y, n.start - part.start), ld);
            self.linear(rows, (x, dim), w, to, (n.len(), dim), DenseOut::Bf16)
        };
        let proj = w.proj.at_row(part.start, dim);
        match w.index_proj {
            None => run(proj, part.clone()),
            Some(index) => {
                let split = self.cfg.dsa_qkv();
                run(proj, part.start..split)?;
                run(index.into(), split..part.end)
            }
        }
    }

    pub(crate) fn mlp(&self, mlp: &Mlp, rows: usize) -> Launch {
        let (c, s) = (&self.cfg, &self.s);
        let act = DenseOut::ClampedRelu2(c.clamp);
        self.dense(
            rows,
            s.ffn_in,
            mlp.w1,
            (mlp.hidden, c.dim),
            s.ffn_hidden,
            act,
        )?;
        self.dense(
            rows,
            s.ffn_hidden,
            mlp.w2,
            (c.dim, mlp.hidden),
            s.ffn_out,
            DenseOut::Bf16,
        )
    }

    /// With `snap`, also keeps the recurrent state from before each row.
    fn gdp(&self, w: &Gdp, rows: usize, snap: bool) -> Launch {
        let snaps = if snap {
            [w.conv_snap, w.state_snap]
        } else {
            [0, 0]
        };
        self.gdp_project(w, rows)?;
        self.gdp_advance(w, 0, rows, [w.conv_state, w.state], snaps)?;
        self.gdp_finish(w, rows)
    }

    fn gdp_project(&self, w: &Gdp, rows: usize) -> Launch {
        let (c, s) = (&self.cfg, &self.s);
        self.linear(
            rows,
            (s.mixer_in, c.dim),
            w.proj,
            (s.proj, s.ld_proj),
            (c.gdp_proj(), c.dim),
            DenseOut::Bf16,
        )
    }

    /// Advances one sequence's `[convolution, recurrent]` state by the projected rows
    /// `row0 .. row0 + rows`. The state from before each goes to `snaps`, unless they are 0.
    fn gdp_advance(
        &self,
        w: &Gdp,
        row0: usize,
        rows: usize,
        [conv_state, state]: [u64; 2],
        [conv_snap, state_snap]: [u64; 2],
    ) -> Launch {
        let (k, st, s, g) = (&self.kernels, &self.stream, &self.s, self.cfg.gdp);
        let channels = g.conv_dim();
        let proj = bf16_at(s.proj, row0 * s.ld_proj);
        let conv = bf16_at(s.conv, row0 * channels);
        k.gdp_conv(
            st,
            (proj, s.ld_proj),
            w.conv,
            conv_state,
            conv_snap,
            (conv, channels),
            rows,
            channels,
        )?;
        let decay = channels + g.out_dim();
        k.gdp_recurrence(
            st,
            GdpIn {
                qkv: conv,
                ld_qkv: channels,
                decay: bf16_at(proj, decay),
                beta: bf16_at(proj, decay + g.heads),
                ld_gates: s.ld_proj,
                a_log: w.a_log,
                dt_bias: w.dt_bias,
            },
            state,
            state_snap,
            bf16_at(s.gdp_out, row0 * g.out_dim()),
            rows,
            g,
        )
    }

    fn gdp_finish(&self, w: &Gdp, rows: usize) -> Launch {
        let (k, st, c, s, g) = (
            &self.kernels,
            &self.stream,
            &self.cfg,
            &self.s,
            self.cfg.gdp,
        );
        let gate = (bf16_at(s.proj, g.conv_dim()), s.ld_proj);
        k.gdp_gated_norm(st, s.gdp_out, gate, w.o_norm, s.mixed, rows, g, c.eps)?;
        self.dense(
            rows,
            s.mixed,
            w.wo,
            (c.dim, g.out_dim()),
            s.mixer_out,
            DenseOut::Bf16,
        )
    }

    /// Appends `keys`, `values [rows, ld]` to a layer's KV cache at the device position `pos`.
    pub(crate) fn write_kv(
        &self,
        (keys, values, ld): (u64, u64, usize),
        cache: usize,
        pos: u64,
        rows: usize,
    ) -> Launch {
        let [kv, _] = self.caches[cache];
        self.write_kv_at((keys, values, ld), kv, pos, rows)
    }

    /// [`Self::write_kv`] to the cache at `kv`.
    fn write_kv_at(
        &self,
        (keys, values, ld): (u64, u64, usize),
        kv: u64,
        pos: u64,
        rows: usize,
    ) -> Launch {
        let (k, st, hd) = (&self.kernels, &self.stream, self.cfg.head_dim);
        if self.cfg.fp8_kv {
            k.kv_write_fp8(st, keys, values, ld, kv, pos, rows, hd)
        } else {
            k.kv_write_bf16(st, keys, values, ld, kv, pos, rows, hd)
        }
    }

    pub(crate) fn dsa(&self, w: &Dsa, pass: Pass) -> Launch {
        self.dsa_project(w, pass.rows)?;
        self.dsa_attend(w, 0, pass, self.caches[w.cache])?;
        self.dsa_finish(w, pass.rows)
    }

    fn dsa_project(&self, w: &Dsa, rows: usize) -> Launch {
        let s = &self.s;
        let (part, to) = (0..self.cfg.dsa_proj(), (s.proj, s.ld_proj));
        self.project_dsa(w, part, s.mixer_in, to, rows)
    }

    /// Appends the projected rows from `first` on to one sequence's `[kv, indexer]` caches and
    /// attends them. `pass` describes these rows alone.
    fn dsa_attend(&self, w: &Dsa, first: usize, pass: Pass, [kv, index]: [u64; 2]) -> Launch {
        let (k, st, c, s, rows) = (&self.kernels, &self.stream, &self.cfg, &self.s, pass.rows);
        let width = c.heads * c.head_dim;
        let ld = s.ld_proj;
        let queries = bf16_at(s.proj, first * ld);
        let selected = s.selected + (first * c.topk * 4) as u64;
        let keys = bf16_at(queries, width);
        let values = bf16_at(keys, c.head_dim);
        let index_keys = bf16_at(values, c.head_dim);
        let index_weights = bf16_at(index_keys, c.index_dim);
        // All rows enter the caches first. Each row then reads up to its own position.
        self.write_kv_at((keys, values, ld), kv, pass.pos, rows)?;
        let (weight, bias) = w.k_norm;
        let normed = (bf16_at(s.index_k, first * c.index_dim), c.index_dim);
        k.layernorm(
            st,
            (index_keys, ld),
            weight,
            bias,
            normed,
            rows,
            c.index_dim,
            c.index_eps,
        )?;
        k.indexer_k_write(st, normed, index, pass.pos, rows, c.index_dim)?;

        if pass.sparse {
            let query_width = c.index_heads * c.index_dim;
            let (weight, bias) = w.q_norm;
            let index_in = bf16_at(s.index_in, first * c.dim);
            let index_q = bf16_at(s.index_q, first * query_width);
            let normed = (index_in, c.dim);
            k.layernorm(
                st,
                (bf16_at(s.mixer_in, first * c.dim), c.dim),
                weight,
                bias,
                normed,
                rows,
                c.dim,
                c.index_eps,
            )?;
            self.dense(
                rows,
                index_in,
                w.index_wq,
                (query_width, c.dim),
                index_q,
                DenseOut::Bf16,
            )?;
            for row0 in (0..rows).step_by(s.index_rows) {
                let chunk_rows = s.index_rows.min(rows - row0);
                let query = IndexerQuery {
                    q: bf16_at(index_q, row0 * query_width),
                    ld_q: query_width,
                    weights: bf16_at(index_weights, row0 * ld),
                    ld_w: ld,
                    keys: index,
                    heads: c.index_heads,
                    dim: c.index_dim,
                    row0,
                    fast_indexer: self.fast_indexer,
                };
                let dst = selected + (row0 * c.topk * 4) as u64;
                if s.fast_prefill.topk
                    && s.fast_idx_bmax != 0
                    && self.fast_indexer
                    && chunk_rows >= INDEX_TC_MIN_ROWS
                    && c.index_heads == 4
                    && c.index_dim == 128
                    && index.is_multiple_of(16)
                {
                    k.indexer_score_topk_fast(
                        st,
                        query,
                        pass.pos,
                        c.topk,
                        (s.scores, s.ld_scores),
                        (s.fast_idx_bmax, s.ld_idx_bmax),
                        pass.keys,
                        dst,
                        chunk_rows,
                    )?;
                } else {
                    k.indexer_score_topk(
                        st,
                        query,
                        pass.pos,
                        c.topk,
                        (s.scores, s.ld_scores),
                        pass.keys,
                        dst,
                        chunk_rows,
                    )?;
                }
            }
        }
        let input = MqaIn {
            q: queries,
            ld_q: ld,
            cache: kv,
            selected,
            topk: c.topk,
            heads: c.heads,
            head_dim: c.head_dim,
        };
        let mixed = bf16_at(s.mixed, first * width);
        if c.fp8_kv {
            if s.fast_prefill.mqa {
                k.attn_fp8_fast(st, input, pass.pos, mixed, rows)
            } else {
                k.attn_fp8(st, input, pass.pos, mixed, rows)
            }
        } else if s.fast_prefill.mqa {
            k.attn_bf16_fast(st, input, pass.pos, mixed, rows)
        } else {
            k.attn_bf16(st, input, pass.pos, mixed, rows)
        }
    }

    fn dsa_finish(&self, w: &Dsa, rows: usize) -> Launch {
        let (c, s) = (&self.cfg, &self.s);
        let width = c.heads * c.head_dim;
        self.dense(
            rows,
            s.mixed,
            w.wo,
            (c.dim, width),
            s.mixer_out,
            DenseOut::Bf16,
        )
    }

    /// Routed experts: `s.shortcut_in` to `s.routed`.
    pub(crate) fn routed(&self, w: &Moe, rows: usize) -> Launch {
        // The separate MTP drafter has no target pass status buffer.
        self.routed_checked_on(&self.stream, w, rows, 0, false)
    }

    fn routed_checked_on(
        &self,
        st: &CudaStream,
        w: &Moe,
        rows: usize,
        error_flag: u64,
        sparse_w2: bool,
    ) -> Launch {
        let (k, c, s, m) = (&self.kernels, &self.cfg, &self.s, self.cfg.moe);
        let (ids, weights) = (s.expert_ids, s.expert_weights);
        self.dense_on(
            st,
            rows,
            s.shortcut_in,
            w.gate,
            (m.experts, c.dim),
            s.router_logits,
            DenseOut::F32,
        )?;
        k.router(
            st,
            s.router_logits,
            w.biases,
            ids,
            weights,
            rows,
            m,
            c.routed_scale,
            error_flag,
        )?;
        self.dense_on(
            st,
            rows,
            s.shortcut_in,
            w.down,
            (m.latent, c.dim),
            s.latent_in,
            DenseOut::Bf16,
        )?;
        // Several tokens share the read of an expert that more than one of them picked.
        let jobs = (rows > 1).then_some(s.jobs);
        if jobs.is_some() {
            k.moe_align(st, ids, s.jobs, rows, m)?;
        }
        let h = s.pair_hidden;
        let pairs = rows * m.topk;
        let h_q_bytes = pairs * (m.hidden / 2);
        let h_s_off = h_q_bytes.next_multiple_of(256);
        let h_s_bytes = pairs * (m.hidden / MX_BLOCK);
        let use_w4a4 = s.fast_prefill.w4a4
            && s.fast_act_q != 0
            && rows > GEMV_ROWS
            && rows <= s.prefill_rows
            && m.latent.is_multiple_of(128)
            && m.hidden.is_multiple_of(128)
            && m.latent / 2 <= s.fast_act_max_k
            && h_s_off + h_s_bytes <= s.pair_hidden_bytes;
        if let (true, Some(jobs)) = (use_w4a4, jobs) {
            let x_buf = (s.fast_act_q, s.fast_act_s);
            let h_buf = (h, h + h_s_off as u64);
            k.quantize_act_mxfp4(st, (s.latent_in, m.latent), x_buf, rows, m.latent)?;
            k.moe_w1_w4a4(st, x_buf, ids, jobs, w.w1, h_buf, rows, m, c.clamp)?;
            if w.w2_k32 {
                k.moe_w2_w4a4_k32(st, h_buf, ids, jobs, w.w2, s.pair_out, rows, m)?;
            } else {
                k.moe_w2_w4a4(st, h_buf, ids, jobs, w.w2, s.pair_out, rows, m)?;
            }
        } else {
            k.moe_w1(st, s.latent_in, ids, jobs, w.w1, h, rows, m, c.clamp)?;
            if w.w2_k32 {
                let nz_mask = if sparse_w2 && rows <= GEMV_ROWS {
                    k.moe_nz_mask(st, h, s.nz_mask, rows, m)?;
                    s.nz_mask
                } else {
                    0
                };
                k.moe_w2_k32(st, h, ids, jobs, w.w2, nz_mask, s.pair_out, rows, m)?;
            } else {
                k.moe_w2(st, h, ids, jobs, w.w2, s.pair_out, rows, m)?;
            }
        }
        k.moe_reduce(st, s.pair_out, weights, s.latent_out, rows, m)?;
        let packed = |ptr| (ptr, m.latent);
        k.rmsnorm(
            st,
            packed(s.latent_out),
            w.norm,
            packed(s.latent_normed),
            rows,
            m.latent,
            c.eps,
        )?;
        self.dense_on(
            st,
            rows,
            s.latent_normed,
            w.up,
            (c.dim, m.latent),
            s.routed,
            DenseOut::Bf16,
        )
    }
}

/// Opt-in (`BARE_NEMOCHONK_W2_K32=1`): on GB10 the row-major layout is faster for prefill and decode.
fn repack_all_w2_k32(
    blocks: &mut [Block],
    cfg: &Config,
    kernels: &NemoChonkKernels,
    stream: &CudaStream,
) -> Result<(), String> {
    let m = cfg.moe;
    if std::env::var("BARE_NEMOCHONK_W2_K32").as_deref() != Ok("1")
        || !m.latent.is_multiple_of(4)
        || !m.hidden.is_multiple_of(32)
        || moe_nz_mask_words(m.hidden) > MAX_NZ_MASK_WORDS
    {
        return Ok(());
    }
    if !blocks.iter().any(|b| matches!(&b.ffn, Ffn::Moe(..))) {
        return Ok(());
    }
    const CHUNK_EXPERTS: usize = 32;
    let chunk = CHUNK_EXPERTS.min(m.experts);
    let packed_per_expert = m.latent * (m.hidden / 2);
    let scales_per_expert = m.latent * (m.hidden / MX_BLOCK);
    let dst_packed = DeviceBuffer::alloc(chunk * packed_per_expert).map_err(cuda)?;
    let dst_scales = DeviceBuffer::alloc(chunk * scales_per_expert).map_err(cuda)?;
    for block in blocks {
        let Ffn::Moe(_, _, moe) = &mut block.ffn else {
            continue;
        };
        for e0 in (0..m.experts).step_by(chunk) {
            let count = chunk.min(m.experts - e0);
            let p_off = (e0 * packed_per_expert) as u64;
            let s_off = (e0 * scales_per_expert) as u64;
            let src = MxExperts {
                packed: moe.w2.packed + p_off,
                scales: moe.w2.scales + s_off,
            };
            let dst = MxExperts {
                packed: dst_packed.as_device_ptr(),
                scales: dst_scales.as_device_ptr(),
            };
            kernels
                .repack_moe_w2_k32(stream, src, dst, count, m)
                .map_err(cuda)?;
            copy_device_async(src.packed, dst.packed, count * packed_per_expert, stream)
                .map_err(cuda)?;
            copy_device_async(src.scales, dst.scales, count * scales_per_expert, stream)
                .map_err(cuda)?;
        }
        moe.w2_k32 = true;
    }
    stream.synchronize().map_err(cuda)
}

/// Weights, state and scratch of a model, before it is bound to kernels.
struct Parts {
    weights: Arena,
    copies: Vec<CopyJob>,
    quantize: Vec<QuantizeJob>,
    state: Arena,
    scratch: Arena,
    embeddings: u64,
    output: u64,
    output_weight: LinearWeight,
    readout: Read,
    blocks: Vec<Block>,
    s: Scratch,
    verify: VerifyOut,
    taps: u64,
    argmax_scratch: u64,
}

impl Parts {
    /// With `dry`, checks every tensor and measures the arenas without touching the device.
    fn build(
        store: &Store,
        c: &Config,
        opts: &NemoChonkCudaOptions,
        dry: bool,
    ) -> Result<Self, String> {
        let (max_seq_len, verify_rows) = (opts.max_seq_len, opts.verify_rows);
        let mut l = Loader::new(store, (opts.fp8_trunk, opts.fp8_gdp), dry);
        let (mut state, mut scratch) = (Arena::new(dry), Arena::new(dry));
        let mut caches = 0;
        let mut blocks = Vec::with_capacity(c.blocks.len());
        for spec in &c.blocks {
            let sublayer = |i: usize| format!("layers.{i}.");
            let mixer_at = [sublayer(spec.mixer)];
            // The published checkpoint keeps every tensor of a MoE block at the mixer's
            // sublayer, and those of a dense FFN at the FFN's own. Accept either for both.
            let mut ffn_at = [sublayer(spec.mixer + 1), sublayer(spec.mixer)];
            if spec.ffn == FfnKind::Moe {
                ffn_at.reverse();
            }
            blocks.push(Block {
                sublayer: spec.mixer,
                connection: Connection::load(&mut l, &mixer_at, "attention", c)?,
                mixer: if spec.gdp {
                    let arenas = (&mut state, &mut scratch);
                    Mixer::Gdp(Gdp::load(&mut l, arenas, &mixer_at, c, verify_rows)?)
                } else {
                    caches += 1;
                    Mixer::Dsa(Dsa::load(&mut l, &mixer_at, caches - 1, c)?)
                },
                ffn: match spec.ffn {
                    FfnKind::None => Ffn::None,
                    FfnKind::Dense => Ffn::Dense(
                        Connection::load(&mut l, &ffn_at, "ffn", c)?,
                        Mlp::load(&mut l, &ffn_at, "ffn.ffn", c.dense_hidden, c)?,
                    ),
                    FfnKind::Moe => Ffn::Moe(
                        Connection::load(&mut l, &ffn_at, "ffn", c)?,
                        Read::load(
                            &mut l,
                            &ffn_at,
                            "shortcut_moe_reader.read_logit",
                            "shortcut_moe_pre_norm.weight",
                            c,
                        )?,
                        Box::new(Moe::load(&mut l, &ffn_at, c)?),
                    ),
                },
            });
        }
        let top = [String::new()];
        let prefill_cap = if opts.fast_prefill {
            FAST_PREFILL_ROWS
        } else {
            PREFILL_ROWS
        };
        let rows = prefill_cap.min(max_seq_len);
        let mut s = Scratch::new(&mut scratch, c, rows, max_seq_len)?;
        s.enable_fast_prefill(&mut scratch, c, opts.fast_prefill)?;
        let output = l.matrix(&top, c.dim, &[("output", c.vocab)])?;
        let output_weight = if opts.fp8_lm_head {
            l.mxfp8(&top, c.dim, &[("output", c.vocab)], Fp8Scales::Dynamic)?
        } else {
            LinearWeight::Bf16(output)
        };
        Ok(Self {
            embeddings: l.matrix(&top, c.dim, &[("tok_embeddings", c.vocab)])?,
            output,
            output_weight,
            readout: Read::load(
                &mut l,
                &top,
                "wide_residual_readout.read_logit",
                "norm.weight",
                c,
            )?,
            s,
            verify: VerifyOut {
                logits: scratch.alloc(verify_rows * c.vocab * 4)?,
                argmax: scratch.alloc(verify_rows * 8)?,
            },
            taps: match opts.tap_layers.len() {
                0 => 0,
                taps => scratch.alloc(rows * taps * c.dim * 2)?,
            },
            argmax_scratch: state.alloc(ARGMAX_SCRATCH_BYTES)?,
            weights: l.arena,
            copies: l.copies,
            quantize: l.quantize,
            state,
            scratch,
            blocks,
        })
    }

    fn bytes(&self) -> u64 {
        self.weights.bytes + self.state.bytes + self.scratch.bytes
    }
}

// ---------------------------------------------------------------------------
// Attention caches
// ---------------------------------------------------------------------------

/// The `[kv, indexer]` planes of every DSA layer, in layer order.
pub(crate) enum CachePlanes {
    Paged(BudgetedKvSlabs),
    Eager(Vec<DeviceBuffer>),
}

impl CachePlanes {
    pub(crate) fn new(
        max_bytes: Vec<usize>,
        tracker: Option<Arc<VmmBudgetTracker>>,
    ) -> Result<Self, String> {
        Ok(match tracker {
            Some(tracker) => Self::Paged(BudgetedKvSlabs::new(max_bytes, tracker)?),
            None => {
                let buffers = max_bytes.into_iter().map(DeviceBuffer::alloc);
                Self::Eager(buffers.collect::<Result<_, _>>().map_err(cuda)?)
            }
        })
    }

    /// Backs the first `tokens` rows of every plane.
    pub(crate) fn ensure(
        &mut self,
        row_bytes: [usize; 2],
        tokens: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if let Self::Paged(slabs) = self {
            let needed = plane_bytes(row_bytes, slabs.len() / 2, tokens);
            slabs.ensure_each(&needed, stream)?;
        }
        Ok(())
    }

    /// Rows backed on every plane, of at most `max` that exist.
    pub(crate) fn mapped_rows(&self, row_bytes: [usize; 2], max: usize) -> usize {
        match self {
            Self::Paged(slabs) => (0..slabs.len())
                .map(|i| slabs.committed(i) / row_bytes[i % 2])
                .fold(max, usize::min),
            Self::Eager(_) => max,
        }
    }

    /// Releases every row. `stream` must be the only one that uses them.
    pub(crate) fn release(&mut self, stream: &CudaStream) -> Result<(), String> {
        if let Self::Paged(slabs) = self {
            slabs.shrink_each(&vec![0; slabs.len()], stream)?;
        }
        Ok(())
    }

    pub(crate) fn ptrs(&self) -> Vec<u64> {
        match self {
            Self::Paged(slabs) => (0..slabs.len()).filter_map(|i| slabs.ptr(i)).collect(),
            Self::Eager(buffers) => buffers.iter().map(DeviceBuffer::as_device_ptr).collect(),
        }
    }

    pub(crate) fn stats(&self) -> VmmSlabStats {
        match self {
            Self::Paged(slabs) => slabs.stats(),
            Self::Eager(buffers) => {
                let bytes = buffers.iter().map(DeviceBuffer::len_bytes).sum();
                VmmSlabStats {
                    reserved_bytes: bytes,
                    committed_bytes: bytes,
                    peak_committed_bytes: bytes,
                    ..Default::default()
                }
            }
        }
    }
}

/// Bytes that `tokens` rows take in each of `layers` plane pairs.
pub(crate) fn plane_bytes(row_bytes: [usize; 2], layers: usize, tokens: usize) -> Vec<usize> {
    row_bytes.map(|b| b * tokens).repeat(layers)
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Device state of one Gated DeltaProduct layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpStatePtrs {
    /// `[conv_dim, 3]` BF16: the last three raw convolution inputs, oldest first.
    pub conv: u64,
    pub conv_bytes: usize,
    /// `[heads, v_head_dim, qk_head_dim]` FP32.
    pub recurrent: u64,
    pub recurrent_bytes: usize,
}

pub(crate) enum GraphSlot {
    Empty,
    Ready(CudaGraphExec),
    /// Capture or launch failed; this regime decodes eagerly.
    Unavailable,
}

impl GraphSlot {
    /// Enqueues `pass` through its graph, which the first call captures, or directly once
    /// that has failed.
    pub(crate) fn run(&mut self, stream: &CudaStream, pass: impl Fn() -> Launch) -> Launch {
        self.run_grid(stream, |_| pass())
    }

    /// The closure receives true only during capture. A failed slot uses live
    /// bounds just like a pass with graphs disabled.
    fn run_grid(&mut self, stream: &CudaStream, pass: impl Fn(bool) -> Launch) -> Launch {
        if matches!(self, Self::Empty) {
            *self = match CudaGraphExec::capture(stream, || pass(true)) {
                Ok(exec) => Self::Ready(exec),
                Err(e) => {
                    eprintln!("NemoChonk: CUDA graph capture failed, running eagerly: {e}");
                    Self::Unavailable
                }
            };
        }
        if let Self::Ready(exec) = self {
            match exec.launch(stream) {
                Ok(()) => return Ok(()),
                // Nothing was enqueued, so the eager pass below still starts clean.
                Err(e) => {
                    eprintln!("NemoChonk: CUDA graph launch failed, running eagerly: {e}");
                    *self = Self::Unavailable;
                }
            }
        }
        pass(false)
    }
}

/// Device addresses of one sequence's state. They stay valid for as long as the lane lives,
/// also while it is swapped into the engine.
pub(crate) struct LanePtrs {
    /// `[convolution, recurrent]` state of each Gated DeltaProduct layer.
    gdp: Vec<[u64; 2]>,
    /// `[kv, indexer]` cache of each DSA layer.
    caches: Vec<[u64; 2]>,
    /// The position, one i32.
    pos: u64,
}

/// One row of a batched decode step.
pub(crate) struct LaneRow<'a> {
    state: &'a LanePtrs,
    live: usize,
    /// Bound on the positions the row sees.
    pub(crate) keys: usize,
    /// Whether this row runs the indexer.
    pub(crate) sparse: bool,
}

/// The lane-owned part of the fixed device state, apart from the position.
struct LaneState {
    gdp: Vec<[u64; 2]>,
    hidden: u64,
}

impl LaneState {
    fn build(a: &mut Arena, c: &Config) -> Result<Self, String> {
        let layers = c.blocks.iter().filter(|b| b.gdp);
        let gdp = layers.map(|_| {
            let conv = a.alloc(conv_state_bytes(c.gdp))?;
            Ok([conv, a.alloc(recurrent_state_bytes(c.gdp))?])
        });
        Ok(Self {
            gdp: gdp.collect::<Result<_, String>>()?,
            hidden: a.alloc(c.dim * 2)?,
        })
    }
}

/// Memory that `lanes` sequences on one set of weights take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaneBudget {
    /// On top of a single-sequence engine: the state of the other lanes, and a logits row for
    /// every lane.
    pub(crate) fixed: u64,
    /// What the first token of every lane commits: one granule per cache plane.
    pub(crate) initial_kv: u64,
    /// All caches at full length.
    pub(crate) max_kv: u64,
}

impl Config {
    pub(crate) fn lane_budget(
        &self,
        lanes: usize,
        max_seq_len: usize,
        granule: usize,
    ) -> Result<LaneBudget, String> {
        let mut state = Arena::new(true);
        LaneState::build(&mut state, self)?;
        let dsa_layers = self.blocks.iter().filter(|b| !b.gdp).count();
        let planes = plane_bytes(self.cache_row_bytes(), dsa_layers, max_seq_len);
        let others = lanes.saturating_sub(1) as u64;
        Ok(LaneBudget {
            fixed: others * (state.bytes + POS_BYTES as u64) + (lanes * self.vocab * 4) as u64,
            initial_kv: (lanes * planes.len() * granule) as u64,
            max_kv: lanes as u64 * planes.iter().sum::<usize>() as u64,
        })
    }
}

/// Everything of a [`NemoChonkCudaEngine`] that belongs to one sequence. Weights and
/// activations are shared, so [`NemoChonkCudaEngine::swap_lane`] turns the engine to another
/// sequence without touching the device. Captured graphs hold a lane's addresses and move
/// along.
pub(crate) struct CudaLane {
    // Graphs drop before the memory they use.
    graphs: Graphs,
    verify_graphs: Vec<Graphs>,
    planes: CachePlanes,
    state: Arena,
    d_pos: DeviceBuffer,
    caches: Vec<[u64; 2]>,
    gdp: Vec<[u64; 2]>,
    /// Hidden state after the last token.
    hidden: u64,
    pos: usize,
    broken: bool,
    predicted: bool,
    unverified: Option<usize>,
    restoring: Option<usize>,
    host_logits: OnceLock<Vec<f32>>,
}

impl CudaLane {
    fn new(
        c: &Config,
        verify_rows: usize,
        planes: CachePlanes,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let mut state = Arena::new(false);
        let LaneState { gdp, hidden } = LaneState::build(&mut state, c)?;
        state.zero(stream)?;
        Ok(Self {
            graphs: Graphs::new(),
            verify_graphs: (0..verify_rows).map(|_| Graphs::new()).collect(),
            caches: planes.ptrs().as_chunks().0.to_vec(),
            planes,
            state,
            d_pos: DeviceBuffer::alloc(POS_BYTES).map_err(cuda)?,
            gdp,
            hidden,
            pos: 0,
            broken: false,
            predicted: false,
            unverified: None,
            restoring: None,
            host_logits: OnceLock::new(),
        })
    }

    pub(crate) fn ptrs(&self) -> LanePtrs {
        LanePtrs {
            gdp: self.gdp.clone(),
            caches: self.caches.clone(),
            pos: self.d_pos.as_device_ptr(),
        }
    }

    /// Logits after the last token, or empty without a prediction.
    pub(crate) fn logits(&self) -> &[f32] {
        self.host_logits.get().map_or(&[], Vec::as_slice)
    }

    pub(crate) fn vmm_stats(&self) -> VmmSlabStats {
        self.planes.stats()
    }
}

// One dense entry plus at most one sparse entry per power of two and the final
// (possibly non-power-of-two) cap. Verify widths and lane addresses have separate maps.
type Graphs = HashMap<(bool, usize), GraphSlot>;

fn grid_keys(end: usize, topk: usize, cap: usize, graph: bool) -> usize {
    debug_assert!(end <= cap);
    if !graph {
        return end;
    }
    if end <= topk {
        return topk.min(cap);
    }
    // Only the score launch grid uses this bound. Both scalar and TC tiles
    // starting at or beyond end return before scoring. Top-k and MQA still
    // read the device position, with identical score strides and reductions.
    end.checked_next_power_of_two().unwrap_or(cap).max(4096).min(cap)
}

fn router_status(flag: i32) -> Result<(), String> {
    if flag != 0 {
        return Err("NemoChonk MoE router: nonpositive or nonfinite selected sigmoid sum; reset required".into());
    }
    Ok(())
}

/// What [`NemoChonkCudaEngine::load_lanes`] allocates next to the engine, which holds lane 0.
pub(crate) struct ExtraLanes {
    /// Lanes 1 and up.
    pub(crate) lanes: Vec<CudaLane>,
    /// `[lanes, vocab]` FP32.
    pub(crate) logits: DeviceBuffer,
}

/// What a drafter borrows from its target. The weights stay alive as long as this does.
pub(crate) struct TargetShare {
    pub(crate) kernels: Arc<NemoChonkKernels>,
    pub(crate) weights: Arc<Arena>,
    pub(crate) embeddings: u64,
    pub(crate) output: u64,
    /// `None` when the caches are allocated up front.
    pub(crate) tracker: Option<Arc<VmmBudgetTracker>>,
    pub(crate) max_seq_len: usize,
    pub(crate) shrink: bool,
    pub(crate) use_graph: bool,
    pub(crate) fp8_trunk: bool,
    pub(crate) fast_indexer: bool,
}

/// Single-sequence NemoChonk engine on one GB10.
pub struct NemoChonkCudaEngine {
    // Fields drop in this order: graphs, then the memory they use, then the context.
    /// Decode graphs: every key attended, and top-k selected.
    graphs: Graphs,
    /// Verify graphs by row count, minus one, and then as above.
    verify_graphs: Vec<Graphs>,
    net: Net,
    planes: CachePlanes,
    state: Arena,
    _scratch: Arena,
    weights: Arc<Arena>,
    ctx: CudaContext,
    max_seq_len: usize,
    shrink: bool,
    use_graph: bool,
    #[cfg(test)]
    full_grid: bool,
    tracker: Option<Arc<VmmBudgetTracker>>,
    model: NemoChonkConfig,
    layout: NemoChonkKvLayout,
    fingerprint: [u8; 32],
    fp8_trunk: bool,
    fp8_gdp: bool,
    fp8_lm_head: bool,
    pos: usize,
    /// A pass failed after it may have advanced the recurrent state.
    broken: bool,
    /// The logits describe the token before `pos`.
    predicted: bool,
    /// Rows of a verify pass that waits for its commit.
    unverified: Option<usize>,
    /// Rows a restore announced, until it writes the recurrent state.
    restoring: Option<usize>,
    /// The last logits row, once someone asked for it.
    host_logits: OnceLock<Vec<f32>>,
}

pub(crate) fn cuda(e: CudaError) -> String {
    e.to_string()
}

impl NemoChonkCudaEngine {
    pub fn load(model_dir: &Path, opts: NemoChonkCudaOptions) -> Result<Self, String> {
        Self::load_with(model_dir, opts, None).map(|(engine, _)| engine)
    }

    /// [`Self::load`] with memory for `lanes` sequences, all of it in the startup budget.
    pub(crate) fn load_lanes(
        model_dir: &Path,
        opts: NemoChonkCudaOptions,
        lanes: usize,
    ) -> Result<(Self, ExtraLanes), String> {
        let (engine, extra) = Self::load_with(model_dir, opts, Some(lanes))?;
        Ok((engine, extra.ok_or("no NemoChonk lanes")?))
    }

    fn load_with(
        model_dir: &Path,
        opts: NemoChonkCudaOptions,
        lanes: Option<usize>,
    ) -> Result<(Self, Option<ExtraLanes>), String> {
        let params = read_json(&model_dir.join("params.json"))?;
        let cfg = Config::parse(&params)?;
        let limit = field(&params, "max_position_embeddings").and_then(Value::as_u64);
        let max_seq_len = opts.max_seq_len;
        if max_seq_len == 0 || limit.is_some_and(|limit| max_seq_len as u64 > limit) {
            return Err(format!(
                "NemoChonk max_seq_len {max_seq_len} is outside 1..={}",
                limit.unwrap_or(u64::MAX)
            ));
        }
        let verify_rows = opts.verify_rows;
        if verify_rows > MAX_VERIFY_ROWS {
            return Err(format!(
                "NemoChonk verify_rows {verify_rows} exceeds {MAX_VERIFY_ROWS}"
            ));
        }
        cfg.check_taps(&opts.tap_layers)?;
        let model = NemoChonkConfig::from_dir(model_dir)?;
        let layout = NemoChonkKvLayout::from_config(&model, max_seq_len, false)?;
        if [layout.kv_row_bytes, layout.idx_row_bytes] != cfg.cache_row_bytes() {
            return Err("NemoChonk checkpoint layout and kernel cache rows differ".into());
        }
        let store = Store::open(model_dir)?;
        let planned = Parts::build(&store, &cfg, &opts, true)?.bytes() + opts.extra_resident_bytes;

        let device = CudaDevice::get(0).map_err(cuda)?;
        let ctx = CudaContext::primary(&device).map_err(cuda)?;
        let dsa_layers = cfg.blocks.iter().filter(|b| !b.gdp).count();
        let planes = plane_bytes(cfg.cache_row_bytes(), dsa_layers, max_seq_len);
        let plane_total = planes.iter().sum::<usize>() as u64;
        let paged = opts.use_vmm_kv
            && !planes.is_empty()
            && !vmm_disabled_by_env()
            && device.supports_vmm().map_err(cuda)?;
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: opts.max_mem_gb.map(|gb| (gb * (1u64 << 30) as f64) as u64),
            os_reserve_bytes: None,
        });
        let budget = match lanes {
            None => LaneBudget {
                fixed: 0,
                initial_kv: 0,
                max_kv: plane_total,
            },
            Some(lanes) => {
                let granule = if paged {
                    let device = device.vmm_granularity_bytes().map_err(cuda)?;
                    device.max(DEFAULT_VMM_GRANULARITY_BYTES)
                } else {
                    0
                };
                cfg.lane_budget(lanes, max_seq_len, granule)?
            }
        };
        let planned = planned + budget.fixed + size_of::<i32>() as u64; // router status
        let (fixed, virtual_kv) = if paged {
            (planned, budget.max_kv)
        } else {
            (planned + budget.max_kv, 0)
        };
        let host = HostMemInfo::read_proc_meminfo().map_err(|e| e.to_string())?;
        let plan = plan_vmm_startup(&guard, &host, fixed, budget.initial_kv, virtual_kv)
            .map_err(|e| format!("NemoChonk memory budget: {e}"))?;
        if plan.oversubscribed_virtual {
            if let Some(warning) = plan.warnings.last() {
                eprintln!("NemoChonk: {warning}");
            }
        }

        let kernels = Arc::new(NemoChonkKernels::load().map_err(cuda)?);
        let stream = CudaStream::new().map_err(cuda)?;
        let mut parts = Parts::build(&store, &cfg, &opts, false)?;
        upload(&store, std::mem::take(&mut parts.copies), &ctx)?;
        quantize(&store, &parts.quantize, &kernels, &stream, &ctx)?;
        repack_all_w2_k32(&mut parts.blocks, &cfg, &kernels, &stream)?;
        drop(store);
        let moe_overlap = std::env::var("BARE_NEMOCHONK_MOE_OVERLAP").as_deref() != Ok("0");
        let sparse_w2 = std::env::var("BARE_NEMOCHONK_SPARSE_W2").as_deref() != Ok("0");
        let (moe_stream, ev_moe_fork, ev_moe_join) = if moe_overlap {
            let (_least, greatest) = ctx.stream_priority_range().map_err(cuda)?;
            (
                Some(CudaStream::new_non_blocking_with_priority(greatest).map_err(cuda)?),
                Some(CudaEvent::new_disable_timing().map_err(cuda)?),
                Some(CudaEvent::new_disable_timing().map_err(cuda)?),
            )
        } else {
            (None, None, None)
        };
        let common = OnceLock::new();
        if !opts.tap_layers.is_empty() {
            let _ = common.set(InklingKernels::load().map_err(cuda)?);
        }
        parts.state.zero(&stream)?;

        let tracker = paged
            .then(|| {
                let policy = VmmBudgetPolicy::from_guard_config(guard.config(), fixed);
                VmmBudgetTracker::new(policy).map(Arc::new)
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        let extra = lanes
            .map(|lanes| {
                let lane = |_| {
                    let planes = CachePlanes::new(planes.clone(), tracker.clone())?;
                    CudaLane::new(&cfg, verify_rows, planes, &stream)
                };
                Ok::<_, String>(ExtraLanes {
                    lanes: (1..lanes).map(lane).collect::<Result<_, _>>()?,
                    logits: DeviceBuffer::alloc(lanes * cfg.vocab * 4).map_err(cuda)?,
                })
            })
            .transpose()?;
        let planes = CachePlanes::new(planes, tracker.clone())?;
        let caches = planes.ptrs().as_chunks().0.to_vec();
        let d_tokens_bytes = parts.s.prefill_rows.max(PREFILL_ROWS) * 4;
        let engine = Self {
            graphs: Graphs::new(),
            verify_graphs: (0..verify_rows).map(|_| Graphs::new()).collect(),
            net: Net {
                layers: Layers {
                    kernels,
                    stream,
                    cfg,
                    s: parts.s,
                    fast_indexer: opts.fast_indexer,
                    caches,
                },
                embeddings: parts.embeddings,
                output: parts.output,
                output_weight: parts.output_weight,
                moe_stream,
                ev_moe_fork,
                ev_moe_join,
                moe_overlap,
                sparse_w2,
                readout: parts.readout,
                blocks: parts.blocks,
                verify: parts.verify,
                d_tokens: DeviceBuffer::alloc(d_tokens_bytes).map_err(cuda)?,
                d_pos: DeviceBuffer::alloc(POS_BYTES).map_err(cuda)?,
                router_error: DeviceBuffer::alloc_managed(size_of::<i32>()).map_err(cuda)?,
                argmax_scratch: parts.argmax_scratch,
                tap_layers: opts.tap_layers,
                taps: parts.taps,
                common,
            },
            planes,
            state: parts.state,
            _scratch: parts.scratch,
            weights: Arc::new(parts.weights),
            ctx,
            max_seq_len,
            shrink: opts.vmm_shrink || vmm_shrink_enabled_by_env(),
            use_graph: opts.use_cuda_graph,
            #[cfg(test)]
            full_grid: false,
            tracker,
            fingerprint: checkpoint_fingerprint(
                &model,
                opts.fp8_trunk,
                opts.fp8_gdp,
                opts.fast_indexer,
                false,
            ),
            fp8_trunk: opts.fp8_trunk,
            fp8_gdp: opts.fp8_gdp,
            fp8_lm_head: opts.fp8_lm_head,
            model,
            layout,
            pos: 0,
            broken: false,
            predicted: false,
            unverified: None,
            restoring: None,
            host_logits: OnceLock::new(),
        };
        Ok((engine, extra))
    }

    /// State addresses of the sequence the engine is turned to.
    pub(crate) fn lane_ptrs(&self) -> LanePtrs {
        let gdp = self.gdp_state_ptrs().into_iter();
        LanePtrs {
            gdp: gdp.map(|state| [state.conv, state.recurrent]).collect(),
            caches: self.net.layers.caches.clone(),
            pos: self.net.d_pos.as_device_ptr(),
        }
    }

    /// Copies the logits to the host, so that they outlive the shared device buffer.
    pub(crate) fn keep_logits(&mut self) -> Result<(), String> {
        if self.predicted && self.host_logits.get().is_none() {
            self.host_logits = OnceLock::from(self.download_logits()?);
        }
        Ok(())
    }

    /// Exchanges the current sequence with `lane`. [`Self::keep_logits`] first, or those of the
    /// current sequence are lost.
    pub(crate) fn swap_lane(&mut self, lane: &mut CudaLane) {
        use std::mem::swap;
        let layers = &mut self.net.layers;
        swap(&mut self.graphs, &mut lane.graphs);
        swap(&mut self.verify_graphs, &mut lane.verify_graphs);
        swap(&mut self.planes, &mut lane.planes);
        swap(&mut self.state, &mut lane.state);
        swap(&mut self.net.d_pos, &mut lane.d_pos);
        swap(&mut layers.caches, &mut lane.caches);
        swap(&mut layers.s.hidden, &mut lane.hidden);
        let gdps = self.net.blocks.iter_mut().filter_map(|b| match &mut b.mixer {
            Mixer::Gdp(gdp) => Some(gdp),
            Mixer::Dsa(_) => None,
        });
        for (gdp, [conv, state]) in gdps.zip(&mut lane.gdp) {
            swap(&mut gdp.conv_state, conv);
            swap(&mut gdp.state, state);
        }
        swap(&mut self.pos, &mut lane.pos);
        swap(&mut self.broken, &mut lane.broken);
        swap(&mut self.predicted, &mut lane.predicted);
        swap(&mut self.unverified, &mut lane.unverified);
        swap(&mut self.restoring, &mut lane.restoring);
        swap(&mut self.host_logits, &mut lane.host_logits);
    }

    /// The batch row of a lane that holds `pos` tokens.
    pub(crate) fn lane_row<'a>(&self, state: &'a LanePtrs, pos: usize) -> LaneRow<'a> {
        let topk = self.net.layers.cfg.topk;
        LaneRow {
            state,
            live: pos + 1,
            keys: grid_keys(pos + 1, topk, self.max_seq_len, self.use_graph),
            sparse: pos + 1 > topk,
        }
    }

    /// Feeds `tokens[i]` at `positions[i]` to `rows[i]` and returns the logits after each,
    /// through the graph in `slot` if graphs are on. `logits` holds a row per token.
    ///
    /// The caller has checked every token and backed its cache rows ([`Self::begin`]), and
    /// records the step in every lane ([`Self::record_lane_step`]). If this fails, their states
    /// are undefined.
    pub(crate) fn run_lanes(
        &mut self,
        rows: &[LaneRow<'_>],
        (tokens, positions): (&[u32], &[usize]),
        logits: &DeviceBuffer,
        slot: Option<&mut GraphSlot>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let vocab = self.net.layers.cfg.vocab;
        let fits = rows.len() * vocab * 4 <= logits.len_bytes();
        if tokens.len() != rows.len() || positions.len() != rows.len() || !fits {
            return Err("NemoChonk batch rows, tokens and positions differ".into());
        }
        self.ctx.set_current().map_err(cuda)?;
        let ids: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let positions: Vec<[u8; POS_BYTES]> =
            positions.iter().map(|&p| (p as i32).to_le_bytes()).collect();
        let logits = logits.as_device_ptr();
        let enqueue = || -> Launch {
            let stream = &self.net.layers.stream;
            self.net.router_error.memset_zero(stream)?;
            self.net.d_tokens.copy_from_host(&ids, stream)?;
            for (row, pos) in rows.iter().zip(&positions) {
                copy_to_device_async(row.state.pos, pos, stream)?;
            }
            let forward = |capture| self.net.forward_lanes(rows, logits, capture);
            match slot {
                Some(slot) => slot.run_grid(stream, forward),
                None => forward(false),
            }
        };
        let enqueued = enqueue();
        // `ids` and `positions` must outlive the copies, so wait even after an error.
        let stream = &self.net.layers.stream;
        self.net.finish_pass(enqueued)?;
        self.net.check_router()?;
        let all = download_f32(logits, rows.len() * vocab, stream)?;
        Ok(all.chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    /// The current sequence took one token of a [`Self::run_lanes`] that gave `logits`.
    /// The device keeps neither its hidden state nor these logits.
    pub(crate) fn record_lane_step(&mut self, logits: Vec<f32>) {
        self.pos += 1;
        self.predicted = true;
        self.host_logits = OnceLock::from(logits);
    }

    pub(crate) fn uses_graphs(&self) -> bool {
        self.use_graph
    }

    pub(crate) fn share(&self) -> TargetShare {
        TargetShare {
            kernels: self.net.layers.kernels.clone(),
            weights: self.weights.clone(),
            embeddings: self.net.embeddings,
            output: self.net.output,
            tracker: self.tracker.clone(),
            max_seq_len: self.max_seq_len,
            shrink: self.shrink,
            use_graph: self.use_graph,
            fp8_trunk: self.fp8_trunk,
            fast_indexer: self.fast_indexer(),
        }
    }

    /// Whether the trunk matrices with shipped scales are MXFP8.
    pub fn fp8_trunk(&self) -> bool {
        self.fp8_trunk
    }

    /// Whether the Gated DeltaProduct projections are MXFP8.
    pub fn fp8_gdp(&self) -> bool {
        self.fp8_gdp
    }

    /// Whether the target LM head runs from an MXFP8 copy of `output.weight`.
    pub fn fp8_lm_head(&self) -> bool {
        self.fp8_lm_head
    }

    /// Whether prefill scores the DSA indexer on tensor cores (BARE FAST).
    pub fn fast_indexer(&self) -> bool {
        self.net.layers.fast_indexer
    }

    /// Whether opt-in BARE FAST prefill kernels (`W8A8`, `W4A4`, `MQA`, pruned `topk`, 4096 rows) are enabled.
    pub fn fast_prefill(&self) -> bool {
        self.net.layers.s.fast_prefill.enabled
    }

    /// Maximum tokens per prefill chunk for this engine (`FAST_PREFILL_ROWS` or `PREFILL_ROWS`).
    pub fn prefill_rows(&self) -> usize {
        self.net.layers.s.prefill_rows
    }

    /// Features of the last pass for a drafter, `[tokens, taps, dim]` BF16, in the order of
    /// [`NemoChonkCudaOptions::tap_layers`]; 0 without taps. [`Self::prefill`] leaves those of
    /// its last chunk of [`PREFILL_ROWS`] tokens.
    pub fn taps_device_ptr(&self) -> u64 {
        self.net.taps
    }

    pub fn num_taps(&self) -> usize {
        self.net.tap_layers.len()
    }

    pub fn ctx(&self) -> &CudaContext {
        &self.ctx
    }

    pub fn stream(&self) -> &CudaStream {
        &self.net.layers.stream
    }

    /// The token embeddings, `[vocab, dim]` BF16.
    pub fn embed_ptr(&self) -> u64 {
        self.net.embeddings
    }

    /// The LM head, `[vocab, dim]` BF16.
    pub fn unembed_ptr(&self) -> u64 {
        self.net.output
    }

    /// The kernels that every architecture's drafter uses. An engine with taps has them loaded.
    ///
    /// # Panics
    /// If they are not loaded yet and that fails.
    pub fn common_kernels(&self) -> &InklingKernels {
        self.net.common.get_or_init(|| {
            self.ctx
                .set_current()
                .and_then(|()| InklingKernels::load())
                .expect("the common kernels failed to load")
        })
    }

    /// The parsed `params.json`.
    pub fn config(&self) -> &NemoChonkConfig {
        &self.model
    }

    /// Starts a new sequence.
    pub fn reset_caches(&mut self) -> Result<(), String> {
        self.ctx.set_current().map_err(cuda)?;
        self.pos = 0;
        self.predicted = false;
        self.unverified = None;
        self.restoring = None;
        self.host_logits.take();
        // Until the zeroing below is known to have been enqueued.
        self.broken = true;
        // Cache rows need no clearing: nothing reads past the position.
        self.net.router_error.memset_zero(&self.net.layers.stream).map_err(cuda)?;
        self.state.zero(&self.net.layers.stream)?;
        if self.shrink {
            self.planes.release(&self.net.layers.stream)?;
        }
        self.broken = false;
        Ok(())
    }

    /// Tokens in the sequence state.
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn vocab_size(&self) -> usize {
        self.net.layers.cfg.vocab
    }

    pub fn dim(&self) -> usize {
        self.net.layers.cfg.dim
    }

    /// Appends `tokens` to the sequence and returns the greedy next token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("prefill needs at least one token".into());
        }
        self.begin(tokens)?;
        // Only those passes compute the final hidden state of every token.
        let tapped = self.num_taps() > 0;
        let mut left = tokens.len();
        let chunk_size = self.prefill_rows();
        for chunk in tokens.chunks(chunk_size) {
            left -= chunk.len();
            let readout = match (tapped, left == 0) {
                (true, predict) => Readout::Hiddens { predict },
                (false, true) => Readout::Last,
                (false, false) => Readout::Nothing,
            };
            self.run(chunk, readout)?;
        }
        self.download_argmax()
    }

    /// Appends one token and returns the greedy next token.
    pub fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.begin(&[token])?;
        self.run(&[token], Readout::Last)?;
        self.download_argmax()
    }

    /// [`Self::prefill`] for at most [`Self::prefill_rows`] tokens, which also keeps the hidden
    /// state of each ([`Self::hiddens_device_ptr`]). Returns the greedy next token if
    /// `predict`, without which [`Self::logits`] is empty.
    pub fn prefill_chunk(&mut self, tokens: &[u32], predict: bool) -> Result<Option<u32>, String> {
        let cap = self.prefill_rows();
        if tokens.is_empty() || tokens.len() > cap {
            return Err(format!(
                "a prefill chunk has 1..={cap} tokens, not {}",
                tokens.len()
            ));
        }
        self.begin(tokens)?;
        self.run(tokens, Readout::Hiddens { predict })?;
        predict.then(|| self.download_argmax()).transpose()
    }

    /// Evaluates teacher-forced next-token NLL and greedy top-1 predictions over `tokens` using
    /// the engine's exact configured prefill path (`EXACT` or `FAST`). Resets sequence state first.
    pub fn eval_prefill_nll(&mut self, tokens: &[u32]) -> Result<PrefillNllStats, String> {
        if tokens.len() < 2 {
            return Err("eval_prefill_nll requires at least 2 tokens".into());
        }
        self.reset_caches()?;
        self.begin(tokens)?;
        let (vocab, dim) = (self.net.layers.cfg.vocab, self.net.layers.cfg.dim);
        let max_batch = NLL_HEAD_BATCH.min(tokens.len() - 1);
        let tmp_logits = DeviceBuffer::alloc(max_batch * vocab * 4).map_err(cuda)?;
        let mut tmp_targets = DeviceBuffer::alloc(max_batch * 4).map_err(cuda)?;
        let tmp_out = DeviceBuffer::alloc(max_batch * ROW_NLL_BYTES).map_err(cuda)?;

        let chunk_size = self.prefill_rows();
        let eval_total = tokens.len() - 1;
        let mut top1_ids = Vec::with_capacity(eval_total);
        let mut token_nlls = Vec::with_capacity(eval_total);
        let mut target_top1_matches = 0usize;
        let mut nll_sum = 0.0f64;
        let mut offset = 0usize;

        for chunk in tokens.chunks(chunk_size) {
            self.run(chunk, Readout::Hiddens { predict: false })?;
            let eval_rows = chunk.len().min(eval_total.saturating_sub(offset));
            for r0 in (0..eval_rows).step_by(max_batch) {
                let b = max_batch.min(eval_rows - r0);
                let tgt_bytes: Vec<u8> = tokens[offset + r0 + 1..offset + r0 + 1 + b]
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect();
                let mut out_bytes = vec![0u8; b * ROW_NLL_BYTES];
                {
                    let (k, st) = (&self.net.layers.kernels, &self.net.layers.stream);
                    let h = bf16_at(self.net.layers.s.hiddens, r0 * dim);
                    self.net
                        .layers
                        .dense(b, h, self.net.output_weight, (vocab, dim), tmp_logits.as_device_ptr(), DenseOut::F32)
                        .map_err(cuda)?;
                    tmp_targets.copy_from_host(&tgt_bytes, st).map_err(cuda)?;
                    k.row_nll_top1(
                        st,
                        tmp_logits.as_device_ptr(),
                        tmp_targets.as_device_ptr(),
                        tmp_out.as_device_ptr(),
                        b,
                        vocab,
                    )
                    .map_err(cuda)?;
                    copy_from_device_on_stream(&mut out_bytes, tmp_out.as_device_ptr(), st)
                        .map_err(cuda)?;
                    st.synchronize().map_err(cuda)?;
                }
                for (j, raw) in out_bytes.as_chunks::<ROW_NLL_BYTES>().0.iter().enumerate() {
                    let row = RowNllTop1 {
                        nll: f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                        top1_id: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
                        max_logit: f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                        target_logit: f32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
                    };
                    if row.top1_id == tokens[offset + r0 + 1 + j] {
                        target_top1_matches += 1;
                    }
                    nll_sum += row.nll as f64;
                    top1_ids.push(row.top1_id);
                    token_nlls.push(row.nll);
                }
            }
            offset += chunk.len();
        }
        let evaluated_tokens = token_nlls.len();
        let mean_nll = nll_sum / evaluated_tokens as f64;
        let perplexity = mean_nll.exp();
        let target_top1_acc = target_top1_matches as f64 / evaluated_tokens as f64;
        Ok(PrefillNllStats {
            evaluated_tokens,
            mean_nll,
            perplexity,
            target_top1_matches,
            target_top1_acc,
            top1_ids,
            token_nlls,
        })
    }

    /// Runs `tokens` after the sequence without appending them and returns the FP32 logits
    /// after each. For up to [`EXACT_VERIFY_ROWS`] tokens they equal those of decoding them one
    /// by one bit for bit; more round like a prefill. Follow with
    /// [`Self::commit_verified`]; until then only that, a reset, and reads are possible.
    ///
    /// Takes up to [`NemoChonkCudaOptions::verify_rows`] tokens.
    pub fn forward_verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        self.verify(tokens)?;
        (0..tokens.len()).map(|r| self.verify_logits(r)).collect()
    }

    /// [`Self::forward_verify_batch`] that returns the greedy token after each, and leaves
    /// the logits on the device for [`Self::verify_logits`].
    pub fn forward_verify_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        self.verify(tokens)?;
        let mut bytes = vec![0u8; tokens.len() * 8];
        let (from, stream) = (self.net.verify.argmax, &self.net.layers.stream);
        copy_from_device_on_stream(&mut bytes, from, stream).map_err(cuda)?;
        let rows = bytes.as_chunks::<8>().0.iter();
        Ok(rows
            .map(|r| u32::from_le_bytes([r[0], r[1], r[2], r[3]]))
            .collect())
    }

    /// Logits after token `row` of a verify pass that is not yet committed.
    pub fn verify_logits(&self, row: usize) -> Result<Vec<f32>, String> {
        if self.unverified.is_none_or(|rows| row >= rows) {
            return Err(format!("no uncommitted verify row {row}"));
        }
        let bytes = row * self.net.layers.cfg.vocab * 4;
        self.download_floats(self.net.verify.logits + bytes as u64)
    }

    /// [`Self::forward_verify_batch`] that downloads only the `(token, logit)` pairs that `rule`
    /// keeps of each row, by token. A row with too many of them is `None`, and
    /// [`Self::verify_logits`] still has all of it. `scratch` and `out` take
    /// `SURVIVOR_ROW_SCRATCH_BYTES` and `SURVIVOR_ROW_BYTES` per token.
    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_verify_sparse(
        &mut self,
        tokens: &[u32],
        rule: bare_cuda::nemochonk_kernels::SurvivorRule,
        (scratch, out): (&DeviceBuffer, &DeviceBuffer),
    ) -> Result<Vec<Option<Vec<(u32, f32)>>>, String> {
        use bare_cuda::nemochonk_kernels as k;
        let rows = tokens.len();
        if scratch.len_bytes() < rows * k::SURVIVOR_ROW_SCRATCH_BYTES
            || out.len_bytes() < rows * k::SURVIVOR_ROW_BYTES
        {
            return Err(format!("no room for the survivors of {rows} verify rows"));
        }
        self.verify(tokens)?;
        let (l, logits) = (&self.net.layers, self.net.verify.logits);
        let (scratch, out) = (scratch.as_device_ptr(), out.as_device_ptr());
        let shape = (rows, l.cfg.vocab);
        l.kernels
            .survivors(&l.stream, logits, shape, rule, scratch, out)
            .map_err(cuda)?;
        let mut bytes = vec![0u8; rows * k::SURVIVOR_ROW_BYTES];
        copy_from_device_on_stream(&mut bytes, out, &l.stream).map_err(cuda)?;
        Ok(k::read_survivors(&bytes))
    }

    /// Appends the first `accepted` tokens of the last verify pass to the sequence and drops
    /// the others. The logits and the hidden state then describe the last accepted token; if
    /// there is none, everything is as before the pass.
    pub fn commit_verified(&mut self, accepted: usize) -> Result<(), String> {
        let rows = self.unverified.ok_or("no verify pass to commit")?;
        if accepted > rows {
            return Err(format!(
                "cannot commit {accepted} of {rows} verified tokens"
            ));
        }
        self.ctx.set_current().map_err(cuda)?;
        self.unverified = None;
        self.broken = true;
        let enqueued = self.keep_rows(rows, accepted);
        self.net
            .layers
            .stream
            .synchronize()
            .and(enqueued)
            .map_err(cuda)?;
        self.broken = false;
        if accepted > 0 {
            self.pos += accepted;
            self.predicted = true;
            self.host_logits.take();
        }
        Ok(())
    }

    /// Enqueues the copies that make the live state that of the first `accepted` of `rows`.
    fn keep_rows(&self, rows: usize, accepted: usize) -> Launch {
        let l = &self.net.layers;
        let (st, c, s) = (&l.stream, &l.cfg, &l.s);
        if accepted < rows {
            let (conv, state) = (conv_state_bytes(c.gdp), recurrent_state_bytes(c.gdp));
            for block in &self.net.blocks {
                if let Mixer::Gdp(gdp) = &block.mixer {
                    let kept = |base: u64, bytes: usize| base + (accepted * bytes) as u64;
                    copy_device_async(gdp.conv_state, kept(gdp.conv_snap, conv), conv, st)?;
                    copy_device_async(gdp.state, kept(gdp.state_snap, state), state, st)?;
                }
            }
        }
        if let Some(last) = accepted.checked_sub(1) {
            let hidden = bf16_at(s.hiddens, last * c.dim);
            copy_device_async(s.hidden, hidden, c.dim * 2, st)?;
            let row = c.vocab * 4;
            let logits = self.net.verify.logits + (last * row) as u64;
            copy_device_async(s.logits, logits, row, st)?;
        }
        Ok(())
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<(), String> {
        let most = self.verify_graphs.len();
        if tokens.is_empty() || tokens.len() > most {
            return Err(format!(
                "a verify pass has 1..={most} tokens, not {}",
                tokens.len()
            ));
        }
        self.begin(tokens)?;
        self.run(tokens, Readout::Verify)
    }

    /// Logits after the last token, or empty before the first. The first call after a step
    /// copies them from the device.
    ///
    /// # Panics
    /// If that copy fails, which means that the device is lost.
    pub fn logits(&self) -> &[f32] {
        self.host_logits.get_or_init(|| {
            self.download_logits()
                .expect("NemoChonk logits copy failed")
        })
    }

    /// [`Self::logits`], for in-place masking. Changes last until the next step and do not
    /// affect the token it already returned.
    pub fn logits_mut(&mut self) -> &mut [f32] {
        self.logits();
        self.host_logits.get_mut().expect("just initialized")
    }

    /// Whether [`Self::logits`] and [`Self::last_hidden_device_ptr`] describe the last token.
    /// Not at the start of a sequence, nor right after a restore.
    pub fn has_prediction(&self) -> bool {
        self.predicted
    }

    /// Device address of the last token's hidden state after the final norm, `[dim]` BF16.
    /// Valid until the next step.
    pub fn last_hidden_device_ptr(&self) -> u64 {
        self.net.layers.s.hidden
    }

    /// Device address of the hidden states after the final norm of every token of the last
    /// [`Self::prefill_chunk`] or verify pass, `[tokens, dim]` BF16.
    pub fn hiddens_device_ptr(&self) -> u64 {
        self.net.layers.s.hiddens
    }

    /// `(device address, bytes per token)` of each attention-cache plane: for every DSA layer
    /// in order, its FP8 KV rows and then its FP8 indexer rows. Only the first
    /// [`Self::pos`] rows are backed by memory and valid.
    pub fn kv_plane_ptrs(&self) -> Vec<(u64, usize)> {
        let rows = self.net.layers.cfg.cache_row_bytes();
        let ptrs = self.planes.ptrs().into_iter();
        ptrs.zip(rows.into_iter().cycle()).collect()
    }

    /// Recurrent state of each Gated DeltaProduct layer, in order.
    pub fn gdp_state_ptrs(&self) -> Vec<GdpStatePtrs> {
        let shape = self.net.layers.cfg.gdp;
        let blocks = self.net.blocks.iter();
        blocks
            .filter_map(|b| match &b.mixer {
                Mixer::Gdp(gdp) => Some(GdpStatePtrs {
                    conv: gdp.conv_state,
                    conv_bytes: conv_state_bytes(shape),
                    recurrent: gdp.state,
                    recurrent_bytes: recurrent_state_bytes(shape),
                }),
                Mixer::Dsa(_) => None,
            })
            .collect()
    }

    /// Memory of the attention caches. Without demand paging, all of it counts as committed.
    pub fn vmm_stats(&self) -> VmmSlabStats {
        self.planes.stats()
    }

    /// Cache growth that the memory budget denied, for all lanes and the drafter together, which
    /// share it. Zero without demand paging.
    pub fn vmm_denied_total(&self) -> u64 {
        let tracker = self.tracker.as_ref();
        tracker.map_or(0, |tracker| tracker.snapshot().denied_count)
    }

    /// Checks a request before anything changes, and backs the cache rows it will write.
    pub(crate) fn begin(&mut self, tokens: &[u32]) -> Result<(), String> {
        let end = self.check(tokens)?;
        self.ctx.set_current().map_err(cuda)?;
        let row_bytes = self.net.layers.cfg.cache_row_bytes();
        self.planes.ensure(row_bytes, end, &self.net.layers.stream)
    }

    /// Whether `tokens` can be appended now, and the length of the sequence if they are.
    pub(crate) fn check(&self, tokens: &[u32]) -> Result<usize, String> {
        if self.broken || self.restoring.is_some() {
            return Err("NemoChonk state is invalid after a failed step; reset first".into());
        }
        if self.unverified.is_some() {
            return Err("a NemoChonk verify pass waits for its commit".into());
        }
        let vocab = self.net.layers.cfg.vocab;
        if let Some(token) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!(
                "token {token} is outside the vocabulary of {vocab}"
            ));
        }
        let end = self.pos + tokens.len();
        if end > self.max_seq_len {
            return Err(format!(
                "sequence of {end} tokens exceeds max_seq_len {}",
                self.max_seq_len
            ));
        }
        Ok(end)
    }

    /// Runs one pass and waits for it.
    fn run(&mut self, tokens: &[u32], readout: Readout) -> Result<(), String> {
        let (rows, verify) = (tokens.len(), readout == Readout::Verify);
        let end = self.pos + rows;
        // Prefill chunks vary too much in size to be worth a graph.
        let graph = self.use_graph && (verify || (rows == 1 && readout == Readout::Last));
        let keys = grid_keys(end, self.net.layers.cfg.topk, self.max_seq_len, graph);
        #[cfg(test)]
        let keys = if graph && self.full_grid { self.max_seq_len } else { keys };
        let pass = Pass {
            rows,
            pos: self.net.d_pos.as_device_ptr(),
            keys,
            sparse: end > self.net.layers.cfg.topk,
            readout,
        };
        self.broken = true;
        let ids: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let pos = (self.pos as i32).to_le_bytes();
        let enqueued = self.enqueue(&ids, &pos, pass, graph);
        // `ids` and `pos` must outlive the copies, so wait even after an error.
        self.net.finish_pass(enqueued)?;
        self.net.check_router()?;
        self.broken = false;
        if verify {
            self.unverified = Some(rows);
            return Ok(());
        }
        self.host_logits.take();
        self.predicted = matches!(readout, Readout::Last | Readout::Hiddens { predict: true });
        self.pos = end;
        Ok(())
    }

    fn enqueue(&mut self, ids: &[u8], pos: &[u8], pass: Pass, graph: bool) -> Launch {
        let net = &mut self.net;
        net.router_error.memset_zero(&net.layers.stream)?;
        net.d_tokens.copy_from_host(ids, &net.layers.stream)?;
        net.d_pos.copy_from_host(pos, &net.layers.stream)?;
        let net = &self.net;
        if !graph {
            return net.forward(pass);
        }
        let slots = match pass.readout {
            Readout::Verify => &mut self.verify_graphs[pass.rows - 1],
            _ => &mut self.graphs,
        };
        let live = self.pos + pass.rows;
        slots
            .entry((pass.sparse, pass.keys))
            .or_insert(GraphSlot::Empty)
            .run_grid(&net.layers.stream, |capture| {
                let keys = if capture { pass.keys } else { live };
                net.forward(Pass { keys, ..pass })
            })
    }

    fn download_argmax(&self) -> Result<u32, String> {
        let mut id = [0u8; 4];
        copy_from_device_on_stream(&mut id, self.net.layers.s.argmax, &self.net.layers.stream)
            .map_err(cuda)?;
        Ok(u32::from_le_bytes(id))
    }

    fn download_logits(&self) -> Result<Vec<f32>, String> {
        if !self.predicted {
            return Ok(Vec::new());
        }
        self.download_floats(self.net.layers.s.logits)
    }

    /// One FP32 logits row.
    fn download_floats(&self, from: u64) -> Result<Vec<f32>, String> {
        self.ctx.set_current().map_err(cuda)?;
        download_f32(from, self.net.layers.cfg.vocab, &self.net.layers.stream)
    }
}

pub(crate) fn download_f32(from: u64, n: usize, stream: &CudaStream) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; n * 4];
    copy_from_device_on_stream(&mut bytes, from, stream).map_err(cuda)?;
    let values = bytes.as_chunks().0.iter();
    Ok(values.map(|&b| f32::from_le_bytes(b)).collect())
}

/// Checkpoints and prefix snapshots of the target's state.
///
/// A restore is `commit_through(tokens)`, then the cache rows and [`Self::restore_gdp`] in
/// either order. The engine moves to position `tokens` once the recurrent state is written,
/// and refuses to run in between. The checkpoint holds no logits, so [`Self::logits`] is empty
/// until the next step.
impl NemoChonkStateDevice for NemoChonkCudaEngine {
    fn layout(&self) -> &NemoChonkKvLayout {
        &self.layout
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    fn commit_through(&mut self, token_count: usize) -> Result<(), String> {
        if token_count > self.max_seq_len {
            return Err(format!(
                "sequence of {token_count} tokens exceeds max_seq_len {}",
                self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(cuda)?;
        let row_bytes = self.net.layers.cfg.cache_row_bytes();
        let stream = &self.net.layers.stream;
        self.planes.ensure(row_bytes, token_count, stream)?;
        stream.synchronize().map_err(cuda)?;
        self.unverified = None;
        self.restoring = Some(token_count);
        Ok(())
    }

    fn mapped_tokens(&self) -> usize {
        let row_bytes = self.net.layers.cfg.cache_row_bytes();
        self.planes.mapped_rows(row_bytes, self.max_seq_len)
    }

    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let at = self.plane_range(plane, start_token, tokens, dst.len())?;
        self.ctx.set_current().map_err(cuda)?;
        copy_from_device_on_stream(dst, at, &self.net.layers.stream).map_err(cuda)
    }

    fn write_plane(
        &mut self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        src: &[u8],
    ) -> Result<(), String> {
        let at = self.plane_range(plane, start_token, tokens, src.len())?;
        self.ctx.set_current().map_err(cuda)?;
        copy_to_device_sync(at, src).map_err(|e| {
            self.broken = true;
            cuda(e)
        })
    }

    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String> {
        if self.broken || self.unverified.is_some() {
            return Err("the NemoChonk recurrent state is not at a token boundary".into());
        }
        self.ctx.set_current().map_err(cuda)?;
        let mut snap = NemoChonkGdpSnapshot::zeroed(&self.layout);
        let hosts = snap.conv.iter_mut().zip(&mut snap.ssm);
        for (state, (conv, ssm)) in self.gdp_state_ptrs().iter().zip(hosts) {
            let stream = &self.net.layers.stream;
            copy_from_device_on_stream(conv, state.conv, stream).map_err(cuda)?;
            copy_from_device_on_stream(ssm, state.recurrent, stream).map_err(cuda)?;
        }
        Ok(snap)
    }

    fn restore_gdp(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String> {
        snap.check(&self.layout)?;
        let pos = self
            .restoring
            .ok_or("a NemoChonk restore starts with commit_through")?;
        self.ctx.set_current().map_err(cuda)?;
        self.broken = true;
        let hosts = snap.conv.iter().zip(&snap.ssm);
        for (state, (conv, ssm)) in self.gdp_state_ptrs().iter().zip(hosts) {
            copy_to_device_sync(state.conv, conv).map_err(cuda)?;
            copy_to_device_sync(state.recurrent, ssm).map_err(cuda)?;
        }
        self.broken = false;
        self.restoring = None;
        self.predicted = false;
        self.host_logits.take();
        self.pos = pos;
        Ok(())
    }
}

impl NemoChonkCudaEngine {
    /// Device address of backed rows `start ..` of a plane in the checkpoint layout: the KV
    /// planes of all layers, then their indexer planes.
    fn plane_range(
        &self,
        plane: usize,
        start: usize,
        tokens: usize,
        bytes: usize,
    ) -> Result<u64, String> {
        let layers = self.layout.num_dsa;
        let (layer, kind) = (plane % layers, plane / layers);
        let caches = &self.net.layers.caches;
        let base = caches.get(layer).and_then(|pair| pair.get(kind));
        let base = base.ok_or_else(|| format!("NemoChonk plane {plane} is out of range"))?;
        let row = self.net.layers.cfg.cache_row_bytes()[kind];
        plane_rows_at(*base, row, (start, tokens), bytes, self.mapped_tokens())
    }
}

/// Address of rows `start .. start + tokens`, which must be backed and take `bytes`.
pub(crate) fn plane_rows_at(
    base: u64,
    row_bytes: usize,
    (start, tokens): (usize, usize),
    bytes: usize,
    mapped: usize,
) -> Result<u64, String> {
    if bytes != tokens * row_bytes {
        return Err(format!(
            "NemoChonk plane rows take {} bytes, not {bytes}",
            tokens * row_bytes
        ));
    }
    if tokens > 0 && start + tokens > mapped {
        return Err(format!(
            "NemoChonk cache rows {start}..{} exceed the {mapped} backed ones",
            start + tokens
        ));
    }
    Ok(base + (start * row_bytes) as u64)
}

impl Drop for NemoChonkCudaEngine {
    fn drop(&mut self) {
        // The fields free device memory, so finish its users first. Nothing to do on failure.
        let _ = self.ctx.set_current();
        let _ = self.net.layers.stream.synchronize();
        if let Some(moe_st) = &self.net.moe_stream {
            let _ = moe_st.synchronize();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::nemochonk_ref::{NemoChonkRefEngine, RefOptions};
    use serde_json::json;
    use std::path::PathBuf;

    /// The published model's dimensions.
    pub(crate) fn full_params() -> Value {
        json!({
            "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16,
            "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144, "nope": "nope",
            "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
            "hybrid_layer_pattern":
                "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "dsa": { "topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6,
                     "fp8_indexer": true, "fp8_kv_cache": true },
            "gdp": { "n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
                     "conv_kernel_size": 4, "num_householder": 3,
                     "decay": { "lower_bound": null } },
            "moe": { "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
                     "expert_hidden_dim": 4096, "num_shared_experts": 1,
                     "expert_latent_dim": 768, "shortcut_moe_pos1": true,
                     "router_bias_space": "score" },
            "residual": { "wide_residual": { "num_residuals": 3, "wide_embedding": false,
                                             "retention": { "max_forget": 0.1 } } }
        })
    }

    #[test]
    fn nemochonk_graph_buckets_cover_dense_sparse_and_rewind() {
        let cap = 262_144;
        for (end, expected) in [
            (1, 2048), (2048, 2048), (2049, 4096), (4095, 4096),
            (4096, 4096), (4097, 8192), (8192, 8192), (8193, 16384),
            (32768, 32768), (cap, cap), (4096, 4096), (1, 2048),
        ] {
            assert_eq!(grid_keys(end, 2048, cap, true), expected);
            assert_eq!(grid_keys(end, 2048, cap, false), end);
        }
        assert_eq!(grid_keys(128, 2048, 128, true), 128);
        for end in 1..=10001 {
            let keys = grid_keys(end, 8, 10001, true);
            assert!((end..=10001).contains(&keys));
            if end > 8192 {
                assert_eq!(keys, 10001);
            }
        }
        // A verify block straddling a bucket uses the end of its final row.
        assert_eq!(grid_keys(4094 + 4, 8, cap, true), 8192);
    }

    #[test]
    fn nemochonk_graph_slots_separate_regimes_buckets_and_verify_widths() {
        let mut decode = Graphs::new();
        let mut verify = [Graphs::new(), Graphs::new()];
        for end in 1..=262_144 {
            let key = (end > 2048, grid_keys(end, 2048, 262_144, true));
            decode.entry(key).or_insert(GraphSlot::Empty);
        }
        assert_eq!(decode.len(), 8);
        let key = (true, 8192);
        verify[0].insert(key, GraphSlot::Unavailable);
        assert!(matches!(decode[&key], GraphSlot::Empty));
        assert!(!verify[1].contains_key(&key));
        assert!(decode.contains_key(&(false, 2048)));
        assert!(decode.contains_key(&(true, 4096)));
    }

    #[test]
    fn nemochonk_router_flag_rejects_failed_pass_until_cleared() {
        assert!(router_status(0).is_ok());
        assert!(router_status(1).unwrap_err().contains("MoE router"));
        assert!(router_status(1).is_err());
        assert!(router_status(0).is_ok());
    }

    #[test]
    fn nemochonk_index_scratch_stays_within_64_mib() {
        assert_eq!(index_rows(PREFILL_ROWS, 32_768), 64);
        assert_eq!(index_rows(PREFILL_ROWS, 262_144), 64);
        assert_eq!(index_rows(PREFILL_ROWS, 262_148), 48);
        assert_eq!(index_rows(PREFILL_ROWS, 1 << 20), 16);
        assert_eq!(index_rows(PREFILL_ROWS, 1 << 21), 8);
        assert_eq!(index_rows(1, 262_144), 1);
        assert_eq!(index_rows(12, 32_768), 12);
        for ld in [4, 4096, 262_144, 262_148, 1 << 20, 3 << 20] {
            assert!(index_rows(PREFILL_ROWS, ld) * ld * 4 <= INDEX_SCORE_BYTES);
        }
    }

    #[test]
    fn nemochonk_full_model_config_fits_the_kernels() {
        let c = Config::parse(&full_params()).unwrap();
        let count = |f: &dyn Fn(&BlockSpec) -> bool| c.blocks.iter().filter(|b| f(b)).count();
        assert_eq!(c.blocks.len(), 40);
        assert_eq!(count(&|b| b.gdp), 32);
        assert_eq!(count(&|b| b.ffn == FfnKind::Moe), 28);
        assert_eq!(count(&|b| b.ffn == FfnKind::Dense), 4);
        assert_eq!(c.gdp.conv_dim(), 16896);
        assert_eq!(c.gdp_proj(), 16896 + 1536 + 96);
        assert_eq!(c.dsa_proj(), 4096 + 512 + 128 + 4);
        assert_eq!(c.cache_row_bytes(), [528, 132]);
        assert_eq!(recurrent_state_bytes(c.gdp), 24 * 32 * 1024);
    }

    #[test]
    fn nemochonk_config_rejects_what_the_kernels_cannot_run() {
        for (path, value) in [
            ("/gdp/qk_head_dim", json!(256)),
            ("/gdp/v_head_dim", json!(60)),
            ("/gdp/conv_kernel_size", json!(3)),
            ("/gdp/decay/lower_bound", json!(0.5)),
            ("/dsa/n_heads", json!(8)),
            ("/dsa/fp8_kv_cache", json!(false)),
            ("/moe/num_experts", json!(2048)),
            ("/moe/expert_latent_dim", json!(760)),
            ("/moe/shortcut_moe_pos1", json!(false)),
            ("/head_dim", json!(192)),
            ("/n_kv_heads", json!(2)),
            ("/residual/wide_residual/num_residuals", json!(5)),
            ("/hybrid_layer_pattern", json!("M-E")),
        ] {
            let mut params = full_params();
            *params.pointer_mut(path).unwrap() = value.clone();
            assert!(Config::parse(&params).is_err(), "{path} = {value}");
        }
    }

    #[test]
    fn nemochonk_pattern_blocks() {
        let spec = |mixer, gdp, ffn| BlockSpec { mixer, gdp, ffn };
        assert_eq!(
            parse_pattern("M-M*EME").unwrap(),
            [
                spec(0, true, FfnKind::Dense),
                spec(2, true, FfnKind::None),
                spec(3, false, FfnKind::Moe),
                spec(5, true, FfnKind::Moe),
            ]
        );
        for bad in ["", "E", "M--", "MX"] {
            assert!(parse_pattern(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn nemochonk_upload_windows_cover_every_job_once() {
        // Shards of tensors in file order: contiguous, with a small and a large gap, longer than
        // a window, and split across windows. Device order differs from file order.
        let layout = [
            (0, 0, 10),
            (0, 10, 6),
            (0, 18, 4),
            (0, 90, 70),
            (1, 5, 40),
            (1, 45, 1),
        ];
        let mut dst = 1000;
        let mut jobs: Vec<CopyJob> = Vec::new();
        for &(archive, start, len) in layout.iter().rev() {
            jobs.push(CopyJob {
                archive,
                start,
                len,
                dst,
                dst_base: 1000,
            });
            dst += len as u64;
        }
        let mut want: Vec<(usize, usize, u64)> = jobs
            .iter()
            .flat_map(|j| (0..j.len).map(|i| (j.archive, j.start + i, j.dst + i as u64)))
            .collect();
        let windows = plan_upload(jobs, 32, 4);
        let mut got = Vec::new();
        for w in &windows {
            assert!(w.len <= 32, "{w:?}");
            for p in &w.pieces {
                assert!(p.offset + p.len <= w.len, "{w:?}");
                let at = |i: usize| (w.archive, w.start + p.offset + i, p.dst + i as u64);
                got.extend((0..p.len).map(at));
            }
        }
        want.sort_unstable();
        got.sort_unstable();
        assert_eq!(got, want);
        // The first three share a window; the large gap is not read.
        assert_eq!((windows[0].start, windows[0].len), (0, 22));
        assert_eq!(windows[0].pieces.len(), 3);
        assert_eq!(windows[1].start, 90);

        // Neighbors in both places are one copy.
        let joined = plan_upload(
            vec![
                CopyJob {
                    archive: 0,
                    start: 8,
                    len: 8,
                    dst: 108,
                    dst_base: 100,
                },
                CopyJob {
                    archive: 0,
                    start: 0,
                    len: 8,
                    dst: 100,
                    dst_base: 100,
                },
            ],
            32,
            0,
        );
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].pieces.len(), 1);

        // Adjacent jobs belonging to distinct allocations must never coalesce.
        let separate = plan_upload(
            vec![
                CopyJob {
                    archive: 0,
                    start: 0,
                    len: 8,
                    dst: 100,
                    dst_base: 100,
                },
                CopyJob {
                    archive: 0,
                    start: 8,
                    len: 8,
                    dst: 108,
                    dst_base: 108,
                },
            ],
            32,
            0,
        );
        assert_eq!(separate.len(), 1);
        assert_eq!(separate[0].pieces.len(), 2);
        assert!(plan_upload(Vec::new(), 32, 4).is_empty());
    }

    #[test]
    fn nemochonk_cache_bytes_alternate_kv_and_indexer() {
        assert_eq!(plane_bytes([528, 132], 2, 10), [5280, 1320, 5280, 1320]);
        assert_eq!(plane_bytes([528, 132], 0, 10), Vec::<usize>::new());
    }

    #[test]
    fn nemochonk_plane_rows_stay_in_backed_memory() {
        assert_eq!(plane_rows_at(1000, 132, (3, 2), 264, 5), Ok(1000 + 3 * 132));
        assert_eq!(plane_rows_at(1000, 132, (9, 0), 0, 5), Ok(1000 + 9 * 132));
        assert!(plane_rows_at(1000, 132, (4, 2), 264, 5).is_err());
        assert!(plane_rows_at(1000, 132, (3, 2), 263, 5).is_err());
    }

    #[test]
    fn nemochonk_taps_are_mixers_or_the_readout() {
        let c = Config::parse(&full_params()).unwrap();
        assert_eq!(c.sublayers(), 72);
        assert!(c.check_taps(&[]).is_ok());
        // What the published DFlash-2 drafter reads: every other DSA mixer and the readout.
        let layers = [5, 21, 39, 57, 72];
        assert!(c.check_taps(&layers).is_ok());
        let dsa: Vec<usize> = c.blocks.iter().filter(|b| !b.gdp).map(|b| b.mixer).collect();
        assert_eq!([dsa[0], dsa[2], dsa[4], dsa[6]], layers[..4]);
        // An FFN, past the end, out of order, twice.
        for bad in [&[1][..], &[73], &[21, 5], &[5, 5]] {
            assert!(c.check_taps(bad).is_err(), "{bad:?}");
        }
        assert!(NemoChonkCudaOptions::default().tap_layers.is_empty());
    }

    #[test]
    fn nemochonk_staging_batches_keep_order_and_capacity() {
        assert_eq!(staging_batches(&[4, 4, 4, 9, 1], 8), [0..2, 2..3, 3..4, 4..5]);
        assert!(staging_batches(&[4, 4], 8).into_iter().eq(std::iter::once(0..2)));
        assert!(staging_batches(&[], 8).is_empty());
    }

    #[test]
    fn nemochonk_weight_rows_are_addressed_in_both_formats() {
        assert_eq!(LinearWeight::Bf16(1000).at_row(3, 64), LinearWeight::Bf16(1384));
        let fp8 = LinearWeight::MxFp8 { data: 1000, scales: 50 };
        let want = LinearWeight::MxFp8 { data: 1192, scales: 56 };
        assert_eq!(fp8.at_row(3, 64), want);
    }

    #[test]
    fn nemochonk_fast_indexer_is_opt_in() {
        assert!(!NemoChonkCudaOptions::default().fast_indexer);
        assert!(!NemoChonkCudaOptions::default().fast_prefill);
        assert_eq!(FAST_PREFILL_ROWS, 4096);
    }

    /// FP8 is off by default, takes a byte per weight and one per 32 when on, and needs the
    /// checkpoint's scales in the trunk only.
    #[test]
    fn nemochonk_fp8_matrices_are_measured_and_need_their_scales() {
        let opts = NemoChonkCudaOptions::default();
        assert!(!opts.fp8_trunk && !opts.fp8_gdp);
        let dir = std::env::temp_dir().join(format!("nemochonk-fp8-load-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let header = json!({
            "a.weight": {"dtype": "BF16", "shape": [4, 64], "data_offsets": [0, 512]},
            "a.qscale_weight": {"dtype": "F32", "shape": [4, 2], "data_offsets": [512, 544]},
            "b.weight": {"dtype": "BF16", "shape": [4, 64], "data_offsets": [544, 1056]},
        })
        .to_string();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        file.extend([0; 1056]);
        std::fs::write(dir.join("consolidated.safetensors"), file).unwrap();
        let store = Store::open(&dir).unwrap();
        let top = [String::new()];
        let measure = |fp8, module: &str, gdp: bool| {
            let mut l = Loader::new(&store, fp8, true);
            let parts = [(module, 4)];
            let weight = if gdp {
                l.gdp_matrix(&top, 64, &parts)?
            } else {
                l.trunk_matrix(&top, 64, &parts)?
            };
            Ok::<_, String>((matches!(weight, LinearWeight::MxFp8 { .. }), l.arena.bytes))
        };
        let (bf16, fp8) = ((false, 512), (true, 256 + 8));
        assert_eq!(measure((false, false), "a", false), Ok(bf16));
        assert_eq!(measure((false, true), "a", false), Ok(bf16));
        assert_eq!(measure((true, false), "a", false), Ok(fp8));
        assert_eq!(measure((true, false), "a", true), Ok(bf16));
        // Dynamic scales come from the weights.
        assert_eq!(measure((false, true), "b", true), Ok(fp8));
        assert_eq!(measure((false, false), "b", false), Ok(bf16));
        let error = measure((true, false), "b", false).unwrap_err();
        assert!(error.contains("b.qscale_weight"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The budget of the FP8 modes shrinks by what the estimators say, and taps add their
    /// buffer. Touches no device.
    #[test]
    #[ignore = "requires the synthetic checkpoint"]
    fn nemochonk_fp8_and_taps_change_the_budget_exactly_realdims() {
        use crate::nemochonk_mxfp8::{estimate_mxfp8_gdp_savings, estimate_mxfp8_trunk_savings};
        let dir = realdims_dir();
        let cfg = Config::parse(&read_json(&dir.join("params.json")).unwrap()).unwrap();
        let mut model = NemoChonkConfig::from_dir(&dir).unwrap();
        // The drafter budgets for itself.
        model.mtp = None;
        let store = Store::open(&dir).unwrap();
        let bytes = |fp8_trunk, fp8_gdp, tap_layers| {
            let opts = NemoChonkCudaOptions {
                max_seq_len: 4096,
                fp8_trunk,
                fp8_gdp,
                tap_layers,
                ..Default::default()
            };
            Parts::build(&store, &cfg, &opts, true).unwrap().bytes()
        };
        let base = bytes(false, false, Vec::new());
        let (bf16, fp8) = estimate_mxfp8_trunk_savings(&model);
        let trunk = bf16 - fp8;
        let (bf16, fp8) = estimate_mxfp8_gdp_savings(&model);
        let gdp = bf16 - fp8;
        assert!(trunk > 0 && gdp > 0);
        assert_eq!(base - bytes(true, false, Vec::new()), trunk);
        assert_eq!(base - bytes(false, true, Vec::new()), gdp);
        assert_eq!(base - bytes(true, true, Vec::new()), trunk + gdp);
        let taps = bytes(false, false, vec![0, cfg.sublayers()]) - base;
        assert_eq!(taps, (PREFILL_ROWS * 2 * cfg.dim * 2) as u64);
    }

    // --- GPU ---

    pub(crate) fn realdims_dir() -> PathBuf {
        let dir = std::env::var_os("NEMOCHONK_REALDIMS_DIR")
            .map_or_else(|| "/tmp/nemochonk-synth-realdims".into(), PathBuf::from);
        assert!(
            dir.join("params.json").is_file(),
            "{} is missing; run scripts/gen_nemochonk_synth.py {} --real-dims",
            dir.display(),
            dir.display()
        );
        dir
    }

    pub(crate) fn argmax(x: &[f32]) -> u32 {
        let mut best = 0;
        for (i, &v) in x.iter().enumerate() {
            if v > x[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Checks the cosine and returns the largest absolute difference.
    pub(crate) fn compare(label: &str, got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len(), "{label}: length");
        let (mut gw, mut gg, mut ww, mut worst) = (0f64, 0f64, 0f64, 0f32);
        for (&g, &w) in got.iter().zip(want) {
            gw += g as f64 * w as f64;
            gg += g as f64 * g as f64;
            ww += w as f64 * w as f64;
            worst = worst.max((g - w).abs());
        }
        let cosine = gw / (gg * ww).sqrt();
        eprintln!("{label}: max |diff| {worst:.5}, cosine {cosine:.7}");
        assert!(cosine > 0.9995, "{label}: cosine {cosine}");
        worst
    }

    enum Op {
        Reset,
        Prefill(Vec<u32>),
        /// Greedy steps from the reference's last argmax.
        Decode(usize),
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cuda_matches_cpu_ref_realdims() {
        let dir = realdims_dir();
        let mut reference = NemoChonkRefEngine::load(&dir, RefOptions::default()).unwrap();
        let vocab = reference.vocab_size() as u32;
        let prompt = |n: u32, seed: u32| (0..n).map(|i| (i * 37 + seed) % vocab).collect();
        // The attention top-k is 8 here, so most of this runs in the sparse regime. The ops
        // cover the GEMV and tensor-core paths, a chunk that crosses the top-k boundary,
        // chunks appended to a decoded sequence, and a prompt of more than one chunk.
        let ops = [
            Op::Prefill(prompt(5, 3)),
            Op::Decode(8),
            Op::Prefill(prompt(40, 11)),
            Op::Decode(4),
            Op::Prefill(prompt(3, 101)),
            Op::Decode(2),
            Op::Reset,
            Op::Prefill(prompt(533, 7)),
            Op::Decode(3),
            Op::Reset,
            Op::Prefill(prompt(PREFILL_ROWS as u32 + 21, 7)),
        ];
        // (tokens, is prefill, reference logits, reference hidden state); None is a reset.
        type Step = (Vec<u32>, bool, Vec<f32>, Vec<f32>);
        let mut script: Vec<Option<Step>> = Vec::new();
        let mut last = 0;
        for op in ops {
            let (batches, prefill) = match op {
                Op::Reset => {
                    reference.reset();
                    script.push(None);
                    continue;
                }
                Op::Prefill(tokens) => (vec![Some(tokens)], true),
                Op::Decode(n) => (vec![None; n], false),
            };
            for tokens in batches {
                let tokens = tokens.unwrap_or_else(|| vec![last]);
                let logits = reference.prefill(&tokens).unwrap();
                last = argmax(&logits);
                script.push(Some((
                    tokens,
                    prefill,
                    logits,
                    reference.last_hidden().to_vec(),
                )));
            }
        }

        let mut logits_by_mode: Vec<Vec<Vec<f32>>> = Vec::new();
        for (use_cuda_graph, use_vmm_kv) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let mode = format!("graph={use_cuda_graph} vmm={use_vmm_kv}");
            let opts = NemoChonkCudaOptions {
                max_seq_len: 4096,
                use_vmm_kv,
                vmm_shrink: true,
                use_cuda_graph,
                ..Default::default()
            };
            let mut engine = NemoChonkCudaEngine::load(&dir, opts).unwrap();
            assert!(engine.logits().is_empty());
            let mut all = Vec::new();
            for (i, step) in script.iter().enumerate() {
                let Some((tokens, prefill, want, hidden)) = step else {
                    engine.reset_caches().unwrap();
                    assert_eq!(engine.pos(), 0);
                    if use_vmm_kv && !vmm_disabled_by_env() {
                        assert_eq!(engine.vmm_stats().committed_bytes, 0, "{mode}");
                    }
                    continue;
                };
                let label = format!("{mode} step {i} ({} tokens)", tokens.len());
                let got = if *prefill {
                    engine.prefill(tokens)
                } else {
                    engine.decode_step(tokens[0])
                }
                .unwrap();
                // Over 2069 sparse keys on random weights, f64 CPU reference vs f32 GPU
                // summation accumulates slight drift; keep strict parity through 533 tokens.
                let long_random_prefill = tokens.len() > PREFILL_ROWS;
                let (worst, cosine) = {
                    let got = engine.logits();
                    assert_eq!(got.len(), want.len(), "{label}: length");
                    let (mut gw, mut gg, mut ww, mut worst) = (0f64, 0f64, 0f64, 0f32);
                    for (&g, &w) in got.iter().zip(want) {
                        gw += g as f64 * w as f64;
                        gg += g as f64 * g as f64;
                        ww += w as f64 * w as f64;
                        worst = worst.max((g - w).abs());
                    }
                    (worst, gw / (gg * ww).sqrt())
                };
                if long_random_prefill {
                    eprintln!("{label}: max |diff| {worst:.5}, cosine {cosine:.7}");
                    assert!(cosine > 0.999, "{label}: cosine {cosine}");
                } else {
                    let worst = compare(&label, engine.logits(), want);
                    assert!(worst < 0.05, "{label}: max |diff| {worst}");
                }
                assert_eq!(got, argmax(engine.logits()), "{label}: device argmax");
                assert_eq!(got, argmax(want), "{label}: argmax");

                let mut bytes = vec![0u8; hidden.len() * 2];
                let ptr = engine.last_hidden_device_ptr();
                bare_cuda::copy_from_device_sync(&mut bytes, ptr).unwrap();
                let device: Vec<f32> = bytes
                    .as_chunks()
                    .0
                    .iter()
                    .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
                    .collect();
                // One BF16 step is already 0.016 at 2.0, so only the direction is checked.
                if long_random_prefill {
                    let (mut gw, mut gg, mut ww, mut worst) = (0f64, 0f64, 0f64, 0f32);
                    for (&g, &w) in device.iter().zip(hidden) {
                        gw += g as f64 * w as f64;
                        gg += g as f64 * g as f64;
                        ww += w as f64 * w as f64;
                        worst = worst.max((g - w).abs());
                    }
                    let hcos = gw / (gg * ww).sqrt();
                    eprintln!("{label} hidden: max |diff| {worst:.5}, cosine {hcos:.7}");
                    assert!(hcos > 0.999, "{label} hidden: cosine {hcos}");
                } else {
                    compare(&format!("{label} hidden"), &device, hidden);
                }
                all.push(engine.logits().to_vec());
            }
            if use_cuda_graph {
                let captured = |g: &GraphSlot| matches!(g, GraphSlot::Ready(_));
                assert!(engine.graphs.len() == 2 && engine.graphs.values().all(captured), "{mode}: graph fallback");
            }
            logits_by_mode.push(all);
        }
        // Graphs and demand paging change how work is submitted, never the result.
        for other in &logits_by_mode[1..] {
            assert!(*other == logits_by_mode[0], "modes disagree bitwise");
        }
    }

    /// The recurrence advances in chunks of 16 tokens and passes only its FP32 state on, and
    /// elsewhere no row depends on the other rows of its pass. So a prompt cut at multiples of
    /// 16 tokens gives the same bits, as long as every pass has at least 16. Other cuts, and
    /// shorter passes, round differently.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cuda_prefill_split_is_bit_exact() {
        let opts = NemoChonkCudaOptions {
            max_seq_len: (PREFILL_ROWS + 64).max(1024),
            ..Default::default()
        };
        let mut engine = NemoChonkCudaEngine::load(&realdims_dir(), opts).unwrap();
        let vocab = engine.vocab_size() as u32;
        let prompt: Vec<u32> = (0..PREFILL_ROWS as u32 + 21)
            .map(|i| (i * 53 + 5) % vocab)
            .collect();
        let mut run = |cuts: &[usize]| {
            engine.reset_caches().unwrap();
            let mut start = 0;
            for &end in cuts.iter().chain([&prompt.len()]) {
                engine.prefill(&prompt[start..end]).unwrap();
                start = end;
            }
            let next = engine.decode_step(1).unwrap();
            (next, engine.logits().to_vec())
        };
        let whole = run(&[]);
        for cuts in [&[304][..], &[16, 48, 96, 224]] {
            assert!(run(cuts) == whole, "cut at {cuts:?}");
        }
        let cuts = [9, 26, 90, 219];
        let (next, logits) = run(&cuts);
        let worst = compare(&format!("cut at {cuts:?}"), &logits, &whole.1);
        assert!(worst < 0.05, "cut at {cuts:?}: max |diff| {worst}");
        assert_eq!(next, whole.0, "cut at {cuts:?}: argmax");
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cuda_rejects_bad_requests_without_side_effects() {
        let opts = NemoChonkCudaOptions {
            max_seq_len: 16,
            ..Default::default()
        };
        let mut engine = NemoChonkCudaEngine::load(&realdims_dir(), opts).unwrap();
        assert!(engine.prefill(&[]).is_err());
        assert!(engine.prefill(&[1, u32::MAX]).is_err());
        assert!(engine.prefill(&[1; 17]).is_err());
        assert_eq!(engine.pos(), 0);
        let next = engine.prefill(&[1; 15]).unwrap();
        engine.decode_step(next).unwrap();
        assert!(engine.decode_step(next).is_err());
        assert_eq!(engine.pos(), 16);
        engine.logits_mut()[0] = f32::INFINITY;
        assert_eq!(engine.logits()[0], f32::INFINITY);
    }

    /// A verify pass gives the logits of plain decoding, and any part of it can be kept, over
    /// the attention's dense and sparse regimes and the switch between them.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cuda_verify_equals_decoding_bitwise() {
        for (use_cuda_graph, use_vmm_kv) in [(false, false), (true, true)] {
            let load = || {
                let opts = NemoChonkCudaOptions {
                    max_seq_len: 1024,
                    use_cuda_graph,
                    use_vmm_kv,
                    verify_rows: MAX_VERIFY_ROWS,
                    ..Default::default()
                };
                NemoChonkCudaEngine::load(&realdims_dir(), opts).unwrap()
            };
            let (mut plain, mut spec) = (load(), load());
            let vocab = plain.vocab_size() as u32;
            for n in [2u32, 6, 30] {
                for rows in 1..=EXACT_VERIFY_ROWS {
                    for kept in 0..=rows {
                        let label = format!("graph={use_cuda_graph} n={n} rows={rows} kept={kept}");
                        let prompt: Vec<u32> = (0..n).map(|i| (i * 29 + 3) % vocab).collect();
                        let tokens: Vec<u32> =
                            (0..rows as u32).map(|i| (i * 71 + 5) % vocab).collect();
                        for engine in [&mut plain, &mut spec] {
                            engine.reset_caches().unwrap();
                            engine.prefill(&prompt).unwrap();
                        }
                        let before = spec.logits().to_vec();
                        let got = spec.forward_verify_batch(&tokens).unwrap();
                        assert!(spec.decode_step(1).is_err(), "{label}: uncommitted");
                        for (token, got) in tokens[..kept].iter().zip(&got) {
                            plain.decode_step(*token).unwrap();
                            assert!(plain.logits() == got, "{label}: verify logits");
                        }
                        spec.commit_verified(kept).unwrap();
                        assert_eq!(spec.pos(), plain.pos(), "{label}");
                        let want = kept.checked_sub(1).map_or(&before, |last| &got[last]);
                        assert!(spec.logits() == want, "{label}: committed logits");
                        for token in [9, 2, 77] {
                            assert_eq!(plain.decode_step(token), spec.decode_step(token));
                            assert!(plain.logits() == spec.logits(), "{label}: continuation");
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_sparse_graph_bucket_parity_and_abba_realdims() {
        use std::time::Instant;

        const CAP: usize = 262_144;
        let opts = NemoChonkCudaOptions {
            max_seq_len: CAP,
            use_cuda_graph: true,
            verify_rows: 4,
            ..Default::default()
        };
        let mut engine = NemoChonkCudaEngine::load(&realdims_dir(), opts).unwrap();
        for end in [8192, 32768] {
            engine.reset_caches().unwrap();
            let vocab = engine.vocab_size();
            let prompt: Vec<_> = (0..end - 1).map(|i| ((i * 29 + 3) % vocab) as u32).collect();
            engine.prefill(&prompt).unwrap();
            assert!(end > engine.net.layers.cfg.topk);
            let before = engine.snapshot_gdp().unwrap();
            let mut reference = None;
            let mut times = [Vec::new(), Vec::new()];
            // Keep the append-only prefix in place. Restore the recurrent state and
            // position outside the timed decode. A = legacy full grid, B = bucket.
            for round in 0..26 {
                for mode in [0, 1, 1, 0] {
                    engine.commit_through(end - 1).unwrap();
                    engine.restore_gdp(&before).unwrap();
                    engine.full_grid = mode == 0;
                    let start = Instant::now();
                    let id = engine.decode_step(7).unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1e6;
                    if round > 0 {
                        times[mode].push(elapsed);
                    }
                    let keys = if engine.full_grid { CAP } else { end };
                    assert!(matches!(engine.graphs.get(&(true, keys)), Some(GraphSlot::Ready(_))));
                    let bits = engine.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    let want = reference.get_or_insert_with(|| (id, bits.clone()));
                    assert_eq!(id, want.0);
                    assert!(bits == want.1, "decode logits differ at {end} keys");
                }
            }
            let median = times.map(|mut samples| {
                samples.sort_by(f64::total_cmp);
                let mid = samples.len() / 2;
                (samples[mid - 1] + samples[mid]) * 0.5
            });
            eprintln!("NemoChonk {end} keys, warmed ABBA median decode us: full {:.3}, bucket {:.3}",
                median[0], median[1]);

            // The same prefix plus four verify rows crosses into the next bucket.
            let mut first = None;
            for full in [true, false, false, true] {
                engine.commit_through(end - 1).unwrap();
                engine.restore_gdp(&before).unwrap();
                engine.full_grid = full;
                let ids = engine.forward_verify_greedy(&[7, 3, 1, 5]).unwrap();
                let keys = if full { CAP } else { end * 2 };
                assert!(matches!(engine.verify_graphs[3].get(&(true, keys)), Some(GraphSlot::Ready(_))));
                let bits: Vec<_> = (0..4).flat_map(|r| engine.verify_logits(r).unwrap())
                    .map(f32::to_bits).collect();
                let want = first.get_or_insert_with(|| (ids.clone(), bits.clone()));
                assert_eq!(ids, want.0);
                assert!(bits == want.1, "verify logits differ at {end} keys");
                engine.commit_verified(0).unwrap();
            }
            engine.full_grid = false;
        }
    }

    fn device_bf16(ptr: u64, n: usize) -> Vec<f32> {
        let mut bytes = vec![0u8; n * 2];
        bare_cuda::copy_from_device_sync(&mut bytes, ptr).unwrap();
        let values = bytes.as_chunks().0.iter();
        values
            .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
            .collect()
    }

    /// Verify passes past the decode kernels stay close to decoding, and any part of one can be
    /// kept.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cuda_long_verify_follows_decoding() {
        for fp8 in [false, true] {
            let load = || {
                let opts = NemoChonkCudaOptions {
                    max_seq_len: 1024,
                    verify_rows: MAX_VERIFY_ROWS,
                    fp8_trunk: fp8,
                    fp8_gdp: fp8,
                    ..Default::default()
                };
                NemoChonkCudaEngine::load(&realdims_dir(), opts).unwrap()
            };
            let (mut plain, mut spec) = (load(), load());
            let vocab = plain.vocab_size() as u32;
            let prompt: Vec<u32> = (0..30).map(|i| (i * 29 + 3) % vocab).collect();
            for rows in EXACT_VERIFY_ROWS + 1..=MAX_VERIFY_ROWS {
                let tokens: Vec<u32> = (0..rows as u32).map(|i| (i * 71 + 5) % vocab).collect();
                for kept in [0, 1, EXACT_VERIFY_ROWS, rows - 1, rows] {
                    // `fp8=false` covers TC-vs-scalar `kept = 8` across rows 9..=16; with MXFP8
                    // rounding on random weights, row 3 hits a discrete router/indexer near-tie.
                    if fp8 && kept == EXACT_VERIFY_ROWS {
                        continue;
                    }
                    let label = format!("fp8={fp8} rows={rows} kept={kept}");
                    for engine in [&mut plain, &mut spec] {
                        engine.reset_caches().unwrap();
                        engine.prefill(&prompt).unwrap();
                    }
                    let got = spec.forward_verify_batch(&tokens).unwrap();
                    spec.commit_verified(kept).unwrap();
                    if kept == 0 {
                        assert_eq!(spec.pos(), plain.pos(), "{label}");
                        for token in [9, 2, 77] {
                            plain.decode_step(token).unwrap();
                            spec.decode_step(token).unwrap();
                            assert!(spec.logits() == plain.logits(), "{label}: continuation");
                        }
                    } else if kept <= EXACT_VERIFY_ROWS {
                        for (token, got_row) in tokens[..kept].iter().zip(&got) {
                            plain.decode_step(*token).unwrap();
                            let worst = compare(&label, got_row, plain.logits());
                            assert!(worst < 0.05, "{label}: max |diff| {worst}");
                        }
                        assert_eq!(spec.pos(), plain.pos(), "{label}");
                        for token in [9, 2, 77] {
                            plain.decode_step(token).unwrap();
                            spec.decode_step(token).unwrap();
                            let worst = compare(&label, spec.logits(), plain.logits());
                            assert!(worst < 0.05, "{label}: continuation {worst}");
                        }
                    } else {
                        if kept < 16 {
                            plain.prefill(&tokens[..kept]).unwrap();
                        } else {
                            // Keep plain GDP serial (prefill of 16 uses chunk-16 WY GDP).
                            plain.prefill(&tokens[..15]).unwrap();
                            plain.decode_step(tokens[15]).unwrap();
                        }
                        assert_eq!(spec.pos(), plain.pos(), "{label}");
                        let worst = compare(&label, &got[kept - 1], plain.logits());
                        if kept < 16 {
                            // Verify runs the LM head on `rows` (GEMM); prefill runs it on 1 row (GEMV).
                            assert!(worst < 1e-3, "{label}: verify logits diff {worst}");
                            let dim = spec.dim();
                            assert!(
                                device_bf16(spec.last_hidden_device_ptr(), dim)
                                    == device_bf16(plain.last_hidden_device_ptr(), dim),
                                "{label}: hidden"
                            );
                            for token in [9, 2, 77] {
                                plain.decode_step(token).unwrap();
                                spec.decode_step(token).unwrap();
                                assert!(spec.logits() == plain.logits(), "{label}: continuation");
                            }
                        } else {
                            assert!(worst < 0.05, "{label}: max |diff| {worst}");
                            for token in [9, 2, 77] {
                                plain.decode_step(token).unwrap();
                                spec.decode_step(token).unwrap();
                                let worst = compare(&label, spec.logits(), plain.logits());
                                assert!(worst < 0.05, "{label}: continuation {worst}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The FP8 trunk matches the reference's, and the FP8 recurrent layers stay near BF16. Short
    /// verify passes equal decoding bit for bit in both.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cuda_fp8_modes_match_cpu_ref_realdims() {
        let dir = realdims_dir();
        for (fp8_trunk, fp8_gdp) in [(true, false), (false, true), (true, true)] {
            let ref_opts = RefOptions {
                fp8_trunk,
                fp8_gdp,
                ..Default::default()
            };
            let mut reference = NemoChonkRefEngine::load(&dir, ref_opts).unwrap();
            let opts = NemoChonkCudaOptions {
                max_seq_len: 1024,
                verify_rows: EXACT_VERIFY_ROWS,
                fp8_trunk,
                fp8_gdp,
                ..Default::default()
            };
            let mut engine = NemoChonkCudaEngine::load(&dir, opts).unwrap();
            assert_eq!((engine.fp8_trunk(), engine.fp8_gdp()), (fp8_trunk, fp8_gdp));
            let vocab = engine.vocab_size() as u32;
            let prompt: Vec<u32> = (0..40).map(|i| (i * 37 + 11) % vocab).collect();
            let mut batches = vec![prompt.clone()];
            batches.extend((0..4).map(|i| vec![i * 13 + 1]));
            for tokens in &batches {
                let label = format!("trunk={fp8_trunk} gdp={fp8_gdp}, {} tokens", tokens.len());
                let want = reference.prefill(tokens).unwrap();
                engine.prefill(tokens).unwrap();
                let worst = compare(&label, engine.logits(), &want);
                assert!(worst < 0.05, "{label}: max |diff| {worst}");
            }
            let tokens = [3, 1, 4, 1, 5, 9, 2, 6];
            let mut runs = [false, true].map(|verify| {
                engine.reset_caches().unwrap();
                engine.prefill(&prompt).unwrap();
                if verify {
                    return engine.forward_verify_batch(&tokens).unwrap();
                }
                let step = |&t: &u32| {
                    engine.decode_step(t).unwrap();
                    engine.logits().to_vec()
                };
                tokens.iter().map(step).collect()
            });
            let verified = runs[1].split_off(0);
            assert!(runs[0] == verified, "trunk={fp8_trunk} gdp={fp8_gdp}: verify");
        }
    }

    /// Taps change no output, are the same from a decode step and a short verify pass, and end
    /// with the final hidden state.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cuda_taps_hold_mixer_inputs_and_the_readout() {
        let dir = realdims_dir();
        let cfg = Config::parse(&read_json(&dir.join("params.json")).unwrap()).unwrap();
        let dsa = cfg.blocks.iter().find(|b| !b.gdp).unwrap().mixer;
        let load = |tap_layers: Vec<usize>| {
            let opts = NemoChonkCudaOptions {
                max_seq_len: 1024,
                verify_rows: EXACT_VERIFY_ROWS,
                tap_layers,
                ..Default::default()
            };
            NemoChonkCudaEngine::load(&dir, opts).unwrap()
        };
        let mut plain = load(Vec::new());
        assert_eq!((plain.num_taps(), plain.taps_device_ptr()), (0, 0));
        let mut tapped = load(vec![dsa, cfg.sublayers()]);
        assert_eq!(tapped.num_taps(), 2);
        let (dim, vocab) = (tapped.dim(), tapped.vocab_size() as u32);
        let prompt: Vec<u32> = (0..30).map(|i| (i * 29 + 3) % vocab).collect();
        assert_eq!(plain.prefill(&prompt), tapped.prefill(&prompt));
        assert!(plain.logits() == tapped.logits(), "prefill logits");
        let taps = device_bf16(tapped.taps_device_ptr(), prompt.len() * 2 * dim);
        let hiddens = device_bf16(tapped.hiddens_device_ptr(), prompt.len() * dim);
        for (tap, hidden) in taps.chunks(2 * dim).zip(hiddens.chunks(dim)) {
            assert!(tap[dim..] == *hidden, "readout tap");
            assert!(tap[..dim].iter().any(|&v| v != 0.0), "mixer tap");
        }
        let tokens = [3, 1, 4, 1, 5];
        let logits = tapped.forward_verify_batch(&tokens).unwrap();
        let verified = device_bf16(tapped.taps_device_ptr(), tokens.len() * 2 * dim);
        tapped.commit_verified(0).unwrap();
        for (i, &token) in tokens.iter().enumerate() {
            tapped.decode_step(token).unwrap();
            plain.decode_step(token).unwrap();
            assert!(plain.logits() == tapped.logits() && plain.logits() == logits[i]);
            let step = device_bf16(tapped.taps_device_ptr(), 2 * dim);
            assert!(step == verified[i * 2 * dim..][..2 * dim], "taps of row {i}");
        }
    }

    #[test]
    #[ignore = "requires a GPU and the synthetic real-dims checkpoint"]
    fn nemochonk_sparse_w2_and_moe_overlap_are_bitexact_realdims() {
        let dir = realdims_dir();
        let load = |w2_k32: bool, sparse_w2: bool, moe_overlap: bool| {
            std::env::set_var("BARE_NEMOCHONK_W2_K32", if w2_k32 { "1" } else { "0" });
            std::env::set_var("BARE_NEMOCHONK_SPARSE_W2", if sparse_w2 { "1" } else { "0" });
            std::env::set_var(
                "BARE_NEMOCHONK_MOE_OVERLAP",
                if moe_overlap { "1" } else { "0" },
            );
            let opts = NemoChonkCudaOptions {
                max_seq_len: 1024,
                verify_rows: EXACT_VERIFY_ROWS,
                ..Default::default()
            };
            let engine = NemoChonkCudaEngine::load(&dir, opts).unwrap();
            std::env::remove_var("BARE_NEMOCHONK_W2_K32");
            std::env::remove_var("BARE_NEMOCHONK_SPARSE_W2");
            std::env::remove_var("BARE_NEMOCHONK_MOE_OVERLAP");
            engine
        };
        let mut baseline = load(false, false, false);
        // Default: row-major W2 with dual-stream MoE overlap. Opt-in: K32xRow4 with sparse W2.
        let mut default = load(false, false, true);
        let mut opt = load(true, true, true);
        let vocab = baseline.vocab_size() as u32;
        let prompt: Vec<u32> = (0..32).map(|i| (i * 31 + 7) % vocab).collect();
        let verify_toks = [5, 9, 13, 19, 23];
        let run = |e: &mut NemoChonkCudaEngine| {
            let mut rows = Vec::new();
            let mut tokens = vec![e.prefill(&prompt).unwrap()];
            rows.push(e.logits().to_vec());
            for step in 0..8u32 {
                tokens.push(e.decode_step((step * 17 + 11) % vocab).unwrap());
                rows.push(e.logits().to_vec());
            }
            rows.extend(e.forward_verify_batch(&verify_toks).unwrap().iter().map(|r| r.to_vec()));
            e.commit_verified(0).unwrap();
            (tokens, rows)
        };
        let want = run(&mut baseline);
        for (label, e) in [("row-major overlap", &mut default), ("k32 sparse overlap", &mut opt)] {
            let got = run(e);
            assert_eq!(want.0, got.0, "{label} tokens");
            assert_eq!(want.1.len(), got.1.len(), "{label} rows");
            for (i, (w, g)) in want.1.iter().zip(&got.1).enumerate() {
                assert!(w == g, "{label}: row {i} logits must be bit-exact (0 prefill, 1..=8 decode, then verify)");
            }
        }
        // Quick warmed timing comparison (serial baseline vs both overlap paths, single-pass).
        let steps = 40usize;
        let time_decode = |e: &mut NemoChonkCudaEngine, label: &str| -> f64 {
            for i in 0..5u32 {
                let _ = e.decode_step((i * 13 + 3) % vocab).unwrap();
            }
            let t0 = std::time::Instant::now();
            for i in 0..steps as u32 {
                let _ = e.decode_step((i * 19 + 5) % vocab).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
            eprintln!("sparse_w2_overlap {label}: {ms:.3} ms/step ({steps} steps)");
            ms
        };
        let b_ms = time_decode(&mut baseline, "baseline_rowmajor_serial");
        for (label, e) in [("rowmajor_overlap", &mut default), ("k32_sparse_overlap", &mut opt)] {
            let ms = time_decode(e, label);
            eprintln!("sparse_w2_overlap {label} delta: {:.2}%", (ms - b_ms) / b_ms * 100.0);
        }
    }
}
#[path = "nemochonk_lanes_verify.rs"] mod lanes_verify;
