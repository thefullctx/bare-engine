//! Qwen3-MoE backend (`model_type: "qwen3_moe"`, e.g. Qwen3-30B-A3B) with ModelOpt NVFP4
//! weights: RMSNorm, NeoX RoPE, GQA with per-head q/k RMSNorm, softmax top-8 MoE.
//!
//! Every linear except the router (`mlp.gate`) and `lm_head` is NVFP4 (`U8 [out, in/2]`
//! e2m1 pairs, `F8_E4M3 [out, in/16]` block scales, an `F32` per-tensor `weight_scale_2`).
//! Activations and the KV cache stay BF16 (the checkpoint's FP4 `input_scale` and FP8
//! `k_scale` / `v_scale` are not used).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bare_cuda::fp8_kernels::Fp8DenseKernels;
use bare_cuda::kernels::InklingKernels;
use bare_cuda::qwen_kernels::QwenKernels;
use bare_cuda::vmm::{vmm_shrink_enabled_by_env, VmmBackingMode};
use bare_cuda::{CudaContext, CudaGraphExec, CudaStream, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;
use serde::Deserialize;

use crate::engine::{argmax_f32, compute_prefix_reuse_len, DEFAULT_PREFILL_B, MAX_VERIFY_B};

/// Qwen3-MoE batched-prefill chunk. It stays at DEFAULT_PREFILL_B: 4096-row chunks
/// measured ~1% faster at 8K for twice the per-batch scratch.
const MAX_PREFILL_B: usize = DEFAULT_PREFILL_B;
use crate::safetensors::{DType, SafetensorsArchive, TensorView};

// ---------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3MoeConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    #[serde(default = "default_one")]
    pub decoder_sparse_step: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub use_sliding_window: bool,
}

fn default_head_dim() -> usize {
    128
}
fn default_true() -> bool {
    true
}
fn default_one() -> usize {
    1
}

impl Qwen3MoeConfig {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let cfg: Self = serde_json::from_str(text).map_err(|e| format!("invalid qwen3_moe config.json: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::from_json(&text)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Device bytes for K and V across all layers at the configured context capacity.
    pub fn kv_cache_bytes(&self, max_seq_len: usize) -> Option<usize> {
        self.num_key_value_heads
            .checked_mul(self.head_dim)?
            .checked_mul(size_of::<u16>())?
            .checked_mul(max_seq_len)?
            .checked_next_multiple_of(DEFAULT_ARENA_ALIGN)?
            .checked_mul(2)?
            .checked_mul(self.num_hidden_layers)
    }

    /// Rejects configurations the kernels do not implement.
    pub fn validate(&self) -> Result<(), String> {
        let fail = |m: String| Err(format!("unsupported qwen3_moe config: {m}"));
        if self.model_type != "qwen3_moe" {
            return fail(format!("model_type {:?}", self.model_type));
        }
        if self.head_dim != 128 {
            return fail(format!("head_dim {} (attention kernels need 128)", self.head_dim));
        }
        if self.num_experts_per_tok != 8 {
            return fail(format!("num_experts_per_tok {} (MoE kernels route top-8)", self.num_experts_per_tok));
        }
        if self.num_experts == 0 || self.num_experts > 256 {
            return fail(format!("num_experts {} (1..=256)", self.num_experts));
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            return fail(String::from("num_attention_heads must be a multiple of num_key_value_heads"));
        }
        if !self.mlp_only_layers.is_empty() || self.decoder_sparse_step != 1 {
            return fail(String::from("dense MLP layers (mlp_only_layers / decoder_sparse_step)"));
        }
        if self.attention_bias || self.use_sliding_window {
            return fail(String::from("attention bias / sliding window"));
        }
        if self.tie_word_embeddings {
            return fail(String::from("tied word embeddings"));
        }
        for (name, v, m) in [
            ("hidden_size", self.hidden_size, 128),
            ("moe_intermediate_size", self.moe_intermediate_size, 64),
            ("q_dim", self.q_dim(), 128),
            ("kv_dim", self.kv_dim(), 128),
        ] {
            if v == 0 || v % m != 0 {
                return fail(format!("{name} {v} must be a positive multiple of {m}"));
            }
        }
        Ok(())
    }
}

/// `hf_quant_config.json` (ModelOpt): only NVFP4 with 16-element groups is supported.
pub fn check_quant_config(path: impl AsRef<Path>) -> Result<Vec<String>, String> {
    #[derive(Deserialize)]
    struct Quant {
        quant_algo: String,
        #[serde(default)]
        group_size: Option<usize>,
        #[serde(default)]
        exclude_modules: Vec<String>,
    }
    #[derive(Deserialize)]
    struct Root {
        quantization: Quant,
    }
    let p = path.as_ref();
    let text = std::fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    let root: Root = serde_json::from_str(&text).map_err(|e| format!("invalid {}: {e}", p.display()))?;
    if root.quantization.quant_algo != "NVFP4" || root.quantization.group_size.unwrap_or(16) != 16 {
        return Err(format!(
            "unsupported quantization {} (group {:?}); qwen3_moe needs ModelOpt NVFP4 / 16",
            root.quantization.quant_algo, root.quantization.group_size
        ));
    }
    Ok(root.quantization.exclude_modules)
}

// ---------------------------------------------------------------------------------------
// Sharded safetensors
// ---------------------------------------------------------------------------------------

/// One or more safetensors files addressed by tensor name (`model.safetensors.index.json`
/// weight map, or a single `model.safetensors`).
pub struct ShardedSafetensors {
    archives: Vec<SafetensorsArchive>,
    by_name: HashMap<String, usize>,
}

impl ShardedSafetensors {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let index = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index.is_file() {
            #[derive(Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let text = std::fs::read_to_string(&index).map_err(|e| format!("failed to read {}: {e}", index.display()))?;
            let idx: Index = serde_json::from_str(&text).map_err(|e| format!("invalid {}: {e}", index.display()))?;
            let mut names: Vec<String> = idx.weight_map.into_values().collect();
            names.sort();
            names.dedup();
            names.into_iter().map(|f| dir.join(f)).collect()
        } else {
            vec![dir.join("model.safetensors")]
        };
        let archives = files.iter().map(SafetensorsArchive::open).collect::<Result<_, _>>()?;
        Ok(Self::from_archives(archives))
    }

    pub(crate) fn from_archives(archives: Vec<SafetensorsArchive>) -> Self {
        let mut by_name = HashMap::new();
        for (i, a) in archives.iter().enumerate() {
            for n in a.names() {
                by_name.insert(n.to_string(), i);
            }
        }
        Self { archives, by_name }
    }

    pub(crate) fn archives(&self) -> &[SafetensorsArchive] {
        &self.archives
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<(usize, TensorView<'_>), String> {
        let i = *self.by_name.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok((i, self.archives[i].get(name)?))
    }

    pub fn archive(&self, i: usize) -> &SafetensorsArchive {
        &self.archives[i]
    }

    /// Total bytes of all shard files.
    pub fn total_file_bytes(&self) -> u64 {
        self.archives.iter().map(|a| a.file_size_bytes() as u64).sum()
    }
}

// ---------------------------------------------------------------------------------------
// Weight binding (names + shapes, CPU only)
// ---------------------------------------------------------------------------------------

/// Tensor names of one NVFP4 linear (`out_features x in_features`).
#[derive(Debug, Clone)]
pub struct Nvfp4Names {
    pub weight: String,
    pub weight_scale: String,
    pub weight_scale_2: String,
    pub out_features: usize,
    pub in_features: usize,
}

#[derive(Debug, Clone)]
pub struct QwenLayerNames {
    pub input_layernorm: String,
    pub post_attention_layernorm: String,
    pub q_norm: String,
    pub k_norm: String,
    pub q: Nvfp4Names,
    pub k: Nvfp4Names,
    pub v: Nvfp4Names,
    pub o: Nvfp4Names,
    pub router: String,
    /// Per expert: (gate, up, down).
    pub experts: Vec<(Nvfp4Names, Nvfp4Names, Nvfp4Names)>,
}

#[derive(Debug, Clone)]
pub struct QwenBinding {
    pub embed: String,
    pub final_norm: String,
    pub lm_head: String,
    pub layers: Vec<QwenLayerNames>,
}

pub(crate) fn expect(st: &ShardedSafetensors, name: &str, dtype: DType, shape: &[usize]) -> Result<(), String> {
    let (_, v) = st.get(name)?;
    v.expect_dtype(dtype).map_err(|e| format!("{name}: {e}"))?;
    v.expect_shape(shape).map_err(|e| format!("{name}: {e}"))
}

pub(crate) fn bind_nvfp4(st: &ShardedSafetensors, prefix: &str, out_f: usize, in_f: usize) -> Result<Nvfp4Names, String> {
    let n = Nvfp4Names {
        weight: format!("{prefix}.weight"),
        weight_scale: format!("{prefix}.weight_scale"),
        weight_scale_2: format!("{prefix}.weight_scale_2"),
        out_features: out_f,
        in_features: in_f,
    };
    expect(st, &n.weight, DType::U8, &[out_f, in_f / 2])?;
    expect(st, &n.weight_scale, DType::F8E4M3, &[out_f, in_f / 16])?;
    let (_, s2) = st.get(&n.weight_scale_2)?;
    s2.expect_dtype(DType::F32).map_err(|e| format!("{}: {e}", n.weight_scale_2))?;
    if s2.numel() != 1 {
        return Err(format!("{}: expected a scalar", n.weight_scale_2));
    }
    Ok(n)
}

impl QwenBinding {
    pub fn bind(cfg: &Qwen3MoeConfig, st: &ShardedSafetensors) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let embed = String::from("model.embed_tokens.weight");
        expect(st, &embed, DType::BF16, &[cfg.vocab_size, h])?;
        let final_norm = String::from("model.norm.weight");
        expect(st, &final_norm, DType::BF16, &[h])?;
        let lm_head = String::from("lm_head.weight");
        expect(st, &lm_head, DType::BF16, &[cfg.vocab_size, h])?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let ln = |s: &str| format!("{p}.{s}.weight");
            let names = QwenLayerNames {
                input_layernorm: ln("input_layernorm"),
                post_attention_layernorm: ln("post_attention_layernorm"),
                q_norm: ln("self_attn.q_norm"),
                k_norm: ln("self_attn.k_norm"),
                q: bind_nvfp4(st, &format!("{p}.self_attn.q_proj"), cfg.q_dim(), h)?,
                k: bind_nvfp4(st, &format!("{p}.self_attn.k_proj"), cfg.kv_dim(), h)?,
                v: bind_nvfp4(st, &format!("{p}.self_attn.v_proj"), cfg.kv_dim(), h)?,
                o: bind_nvfp4(st, &format!("{p}.self_attn.o_proj"), h, cfg.q_dim())?,
                router: ln("mlp.gate"),
                experts: (0..cfg.num_experts)
                    .map(|e| {
                        let ep = format!("{p}.mlp.experts.{e}");
                        let i = cfg.moe_intermediate_size;
                        Ok((
                            bind_nvfp4(st, &format!("{ep}.gate_proj"), i, h)?,
                            bind_nvfp4(st, &format!("{ep}.up_proj"), i, h)?,
                            bind_nvfp4(st, &format!("{ep}.down_proj"), h, i)?,
                        ))
                    })
                    .collect::<Result<_, String>>()?,
            };
            for n in [&names.input_layernorm, &names.post_attention_layernorm] {
                expect(st, n, DType::BF16, &[h])?;
            }
            for n in [&names.q_norm, &names.k_norm] {
                expect(st, n, DType::BF16, &[cfg.head_dim])?;
            }
            expect(st, &names.router, DType::BF16, &[cfg.num_experts, h])?;
            layers.push(names);
        }
        Ok(Self { embed, final_norm, lm_head, layers })
    }
}

// ---------------------------------------------------------------------------------------
// GPU weights
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct GpuNvfp4 {
    w: u64,
    scale: u64,
    gscale: u64, // device f32 [1]
}

struct GpuQwenLayer {
    input_ln: u64,
    post_ln: u64,
    q_norm: u64,
    k_norm: u64,
    q: GpuNvfp4,
    k: GpuNvfp4,
    v: GpuNvfp4,
    o: GpuNvfp4,
    router: u64,
    w13: u64,       // [E][2*inter][hidden/2], rows interleaved gate j / up j
    w13_scale: u64, // [E][2*inter][hidden/16]
    w13_gs: u64,    // [E] f32 (gate == up global scale)
    w2: u64,        // [E][hidden][inter/2]
    w2_scale: u64,  // [E][hidden][inter/16]
    w2_gs: u64,     // [E] f32
}

/// One "file range -> device address" copy.
pub(crate) struct CopyTask {
    pub(crate) file: usize,
    pub(crate) off: u64,
    pub(crate) len: usize,
    pub(crate) dst: u64,
}

/// Executes copy tasks on 8 threads (tasks over 32 MiB are split so large tensors such as
/// the embedding table do not leave one thread running alone at the end).
pub(crate) fn run_copy_tasks(st: &ShardedSafetensors, tasks: &[CopyTask]) -> Result<(), String> {
    const PIECE: usize = 32 << 20;
    let mut pieces = Vec::with_capacity(tasks.len());
    for t in tasks {
        let mut o = 0;
        while o < t.len {
            let n = (t.len - o).min(PIECE);
            pieces.push((t.file, t.off + o as u64, n, t.dst + o as u64));
            o += n;
        }
    }
    let ctx = bare_cuda::current_context_raw().map_err(|e| e.to_string())? as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| -> Result<(), String> {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                sc.spawn(|| -> Result<(), String> {
                    // SAFETY: `ctx` is the caller's current context, which outlives this
                    // scoped thread.
                    unsafe { bare_cuda::set_current_context_raw(ctx as *mut _) }.map_err(|e| e.to_string())?;
                    let files = st
                        .archives
                        .iter()
                        .map(|a| File::open(a.file_path()).map_err(|e| format!("failed to open {}: {e}", a.file_path().display())))
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut stage = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(f, off, len, dst)) = pieces.get(i) else { break };
                        stage.resize(len, 0);
                        files[f].read_exact_at(&mut stage, off).map_err(|e| format!("read failed: {e}"))?;
                        bare_cuda::copy_to_device_sync(dst, &stage).map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            h.join().map_err(|_| String::from("weight upload thread panicked"))??;
        }
        Ok(())
    })
}

/// How a staged tensor reaches its final device location.
#[derive(Clone, Copy)]
pub(crate) enum Scatter {
    /// Contiguous copy.
    Plain,
    /// Rows of `row` bytes written with a stride of `2 * row` (gate / up interleave).
    Rows { row: usize },
}

/// One layer's upload: coalesced file spans, their staging offsets, and the scatter of
/// every tensor from staging to its destination.
pub(crate) struct SpanPlan {
    spans: Vec<CopyTask>, // dst = staging offset (relative)
    scatter: Vec<(u64, u64, usize, Scatter)>, // (staging offset, dst, len, how)
    stage_bytes: usize,
}

/// Groups tensors by shard, sorts by file offset and starts a new span at gaps over 4 MiB,
/// so the staging buffer holds about only the bytes that are needed whatever the file order.
pub(crate) fn plan_spans(st: &ShardedSafetensors, places: &[(String, u64, Scatter)]) -> Result<SpanPlan, String> {
    const GAP: u64 = 4 << 20;
    let mut items = Vec::with_capacity(places.len());
    for (name, dst, how) in places {
        let (dst, how) = (*dst, *how);
        let (i, v) = st.get(name)?;
        items.push((i, st.archive(i).tensor_file_offset(&v), v.data.len(), dst, how));
    }
    items.sort_by_key(|t| (t.0, t.1));
    let mut spans: Vec<CopyTask> = Vec::new();
    let mut scatter = Vec::with_capacity(items.len());
    let mut stage = 0usize;
    for (file, off, len, dst, how) in items {
        let extend = spans.last().is_some_and(|s| s.file == file && off >= s.off && off <= s.off + s.len as u64 + GAP);
        if !extend {
            stage = stage.next_multiple_of(DEFAULT_ARENA_ALIGN);
            spans.push(CopyTask { file, off, len: 0, dst: stage as u64 });
        }
        let s = spans.last_mut().unwrap();
        let rel = (off - s.off) as usize;
        s.len = s.len.max(rel + len);
        stage = s.dst as usize + s.len;
        scatter.push((s.dst + rel as u64, dst, len, how));
    }
    Ok(SpanPlan { spans, scatter, stage_bytes: stage })
}

impl SpanPlan {
    pub(crate) fn run(&self, st: &ShardedSafetensors, staging: u64, stream: &CudaStream, ik: &InklingKernels) -> Result<(), String> {
        let tasks: Vec<CopyTask> = self
            .spans
            .iter()
            .map(|s| CopyTask { file: s.file, off: s.off, len: s.len, dst: staging + s.dst })
            .collect();
        run_copy_tasks(st, &tasks)?;
        for &(src, dst, len, how) in &self.scatter {
            let src = staging + src;
            match how {
                Scatter::Plain => bare_cuda::copy_device_async(dst, src, len, stream).map_err(|e| e.to_string())?,
                Scatter::Rows { row } => {
                    let rows = len / row;
                    let mut r0 = 0;
                    while r0 < rows {
                        let n = (rows - r0).min(32768);
                        ik.copy_rows_strided_bf16(
                            stream,
                            src + (r0 * row) as u64,
                            dst + (r0 * 2 * row) as u64,
                            n as i32,
                            (row / 2) as i32,
                            row as i32,
                        )
                        .map_err(|e| e.to_string())?;
                        r0 += n;
                    }
                }
            }
        }
        // The staging buffer is reused by the next layer.
        stream.synchronize().map_err(|e| e.to_string())
    }
}

pub(crate) fn upload_bytes(arena: &mut UnifiedArena, bytes: &[u8]) -> Result<u64, String> {
    let s = arena.alloc_aligned(bytes.len().max(16), DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?;
    bare_cuda::copy_to_device_sync(s.device_ptr, bytes).map_err(|e| e.to_string())?;
    Ok(s.device_ptr)
}

pub(crate) fn upload_f32(arena: &mut UnifiedArena, vals: &[f32]) -> Result<u64, String> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(arena, &bytes)
}

fn binding_bytes(cfg: &Qwen3MoeConfig, st: &ShardedSafetensors, b: &QwenBinding) -> Result<usize, String> {
    let mut total = 0usize;
    let mut add = |name: &str| -> Result<(), String> {
        total += st.get(name)?.1.data.len() + DEFAULT_ARENA_ALIGN;
        Ok(())
    };
    add(&b.embed)?;
    add(&b.final_norm)?;
    add(&b.lm_head)?;
    for l in &b.layers {
        for n in [&l.input_layernorm, &l.post_attention_layernorm, &l.q_norm, &l.k_norm, &l.router] {
            add(n)?;
        }
        for p in [&l.q, &l.k, &l.v, &l.o] {
            add(&p.weight)?;
            add(&p.weight_scale)?;
        }
        for (g, u, d) in &l.experts {
            for p in [g, u, d] {
                add(&p.weight)?;
                add(&p.weight_scale)?;
            }
        }
    }
    // Per-tensor scalars and per-expert global scales.
    total += cfg.num_hidden_layers * (4 + 2 * cfg.num_experts) * 4 + cfg.num_hidden_layers * 16 * DEFAULT_ARENA_ALIGN;
    Ok(total)
}

// ---------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------

fn exchange_kv_rows<E>(
    live_k: &[u64],
    live_v: &[u64],
    stored: &[(u64, u64)],
    bytes: usize,
    mut swap: impl FnMut(u64, u64, usize) -> Result<(), E>,
) -> Result<(), E> {
    for ((&live_k, &live_v), &(stored_k, stored_v)) in live_k.iter().zip(live_v).zip(stored) {
        swap(live_k, stored_k, bytes)?;
        swap(live_v, stored_v, bytes)?;
    }
    Ok(())
}

/// A stored conversation with its own device KV buffers and host token history.
pub struct QwenSnapshot {
    _arena: UnifiedArena,
    kv: Vec<(u64, u64)>,
    owner: u64,
    max_seq_len: usize,
    cached_tokens: Vec<u32>,
    pos: usize,
}

impl QwenSnapshot {
    pub fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        compute_prefix_reuse_len(&self.cached_tokens, false, self.pos, prompt, false)
    }
}

pub struct Qwen3MoeEngine {
    prefill_counter: Option<Arc<AtomicU64>>,
    stream: CudaStream,
    ik: InklingKernels,
    qk: QwenKernels,
    cfg: Qwen3MoeConfig,
    _weights_arena: UnifiedArena,
    _arena: UnifiedArena,
    embed: u64,
    final_norm: u64,
    lm_head: u64,
    w2_denom: u64, // device f32 [1] = 1.0 (global scale = per-expert gs / 1)
    layers: Vec<GpuQwenLayer>,
    k_caches: Vec<u64>,
    v_caches: Vec<u64>,

    tok_ids: DeviceBuffer,   // [MAX_PREFILL_B] i32
    base_pos: DeviceBuffer,  // [1] i32
    tile_pos: DeviceBuffer,  // [MAX_PREFILL_B / ATTN_TILE] i32: base_pos + i * ATTN_TILE
    argmax_ids: DeviceBuffer, // [MAX_VERIFY_B] i32
    logits_host: DeviceBuffer, // [1][vocab] f32
    hidden: u64,
    normed: u64,
    q: u64,
    k: u64,
    v: u64,
    attn_out_f32: u64,
    lse_f32: u64,
    attn_part_out: u64,
    attn_part_m: u64,
    attn_part_l: u64,
    attn_bf16: u64,
    proj_out: u64,
    router_logits: u64,
    topk_ids: u64,
    topk_weights: u64,
    moe_act: u64,
    moe_part: u64,
    moe_perm: u64,
    moe_unique_e: u64,
    moe_counts: u64,
    moe_slots: u64,
    moe_num: u64,
    moe_sorted: u64,
    moe_work: u64,
    final_normed: u64,

    /// Optional E4M3 copy of the LM head (row-wise scales) used by decode.
    fp8_lm_head: Option<(Fp8DenseKernels, UnifiedArena, u64, u64)>,
    decode_graph: Option<CudaGraphExec>,
    pub pos: usize,
    pub max_seq_len: usize,
    prefill_chunk: usize,
    resident_tokens: Vec<u32>,
    // Dropped last: every buffer, module and stream above needs the context alive.
    kv: crate::engine::ContiguousKv,
    ctx: CudaContext,
}

const ATTN_SPLITS: i32 = 12;
/// Tokens per launch of the decode split-K attention kernel on the exact prefill path:
/// it uses 32 * G * m threads, and Qwen3-MoE's GQA group G = 8 caps m at 4.
const ATTN_TILE: usize = 4;

impl Qwen3MoeEngine {
    /// Loads a Qwen3-MoE NVFP4 checkpoint directory onto the GPU.
    pub fn load(dir: &Path, ctx: CudaContext, guard: &MemoryGuard, max_seq_len: usize) -> Result<Self, String> {
        let cfg = Qwen3MoeConfig::from_file(dir.join("config.json"))?;
        let excluded = check_quant_config(dir.join("hf_quant_config.json"))?;
        if !excluded.iter().any(|m| m == "lm_head") {
            return Err(String::from("expected lm_head to be excluded from NVFP4 quantization"));
        }
        let st = ShardedSafetensors::open_dir(dir)?;
        let binding = QwenBinding::bind(&cfg, &st)?;
        Self::from_binding(cfg, &st, &binding, ctx, guard, max_seq_len)
    }

    pub fn from_binding(
        cfg: Qwen3MoeConfig,
        st: &ShardedSafetensors,
        b: &QwenBinding,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(|e| e.to_string())?;
        let stream = CudaStream::new().map_err(|e| e.to_string())?;
        let ik = InklingKernels::load().map_err(|e| e.to_string())?;
        let qk = QwenKernels::load().map_err(|e| e.to_string())?;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let e_n = cfg.num_experts;

        // ---- weights ----
        // Per layer, the tensors' file ranges are coalesced into a few contiguous spans,
        // uploaded in large pieces by 8 threads into a device staging buffer, then scattered
        // on the GPU: plain tensors by async device copies, expert gate / up rows by strided
        // copies into the fused W13 layout (row 2j = gate j, 2j + 1 = up j) that the shared MoE
        // kernels expect. Embedding and LM head are uploaded directly.
        let startup = crate::engine::KvStartup::probe(guard)?;
        let mut warena =
            UnifiedArena::allocate_device(binding_bytes(&cfg, st, b)?, guard).map_err(|e| e.to_string())?;
        let scalar = |name: &str| -> Result<f32, String> {
            let (_, v) = st.get(name)?;
            Ok(f32::from_le_bytes([v.data[0], v.data[1], v.data[2], v.data[3]]))
        };
        let alloc = |a: &mut UnifiedArena, n: usize| -> Result<u64, String> {
            a.alloc_aligned(n.max(16), DEFAULT_ARENA_ALIGN).map(|s| s.device_ptr).map_err(|e| e.to_string())
        };
        let mut direct = Vec::new();
        let mut place_direct = |a: &mut UnifiedArena, name: &str| -> Result<u64, String> {
            let (i, v) = st.get(name)?;
            let dst = alloc(a, v.data.len())?;
            direct.push(CopyTask { file: i, off: st.archive(i).tensor_file_offset(&v), len: v.data.len(), dst });
            Ok(dst)
        };
        let embed = place_direct(&mut warena, &b.embed)?;
        let final_norm = place_direct(&mut warena, &b.final_norm)?;
        let lm_head = place_direct(&mut warena, &b.lm_head)?;
        run_copy_tasks(st, &direct)?;
        let w2_denom = upload_f32(&mut warena, &[1.0])?;

        let (w13_row, s13_row) = (h / 2, h / 16);
        let (w2_row, s2_row) = (inter / 2, inter / 16);
        let mut layers = Vec::with_capacity(b.layers.len());
        let mut plans = Vec::with_capacity(b.layers.len());
        for l in &b.layers {
            let mut places: Vec<(String, u64, Scatter)> = Vec::new();
            let plain = |a: &mut UnifiedArena, places: &mut Vec<(String, u64, Scatter)>, name: &str| -> Result<u64, String> {
                let dst = alloc(a, st.get(name)?.1.data.len())?;
                places.push((name.to_string(), dst, Scatter::Plain));
                Ok(dst)
            };
            let nv = |a: &mut UnifiedArena, places: &mut Vec<(String, u64, Scatter)>, p: &Nvfp4Names| -> Result<GpuNvfp4, String> {
                let w = plain(a, places, &p.weight)?;
                let scale = plain(a, places, &p.weight_scale)?;
                Ok(GpuNvfp4 { w, scale, gscale: upload_f32(a, &[scalar(&p.weight_scale_2)?])? })
            };
            let q = nv(&mut warena, &mut places, &l.q)?;
            let k = nv(&mut warena, &mut places, &l.k)?;
            let v = nv(&mut warena, &mut places, &l.v)?;
            let o = nv(&mut warena, &mut places, &l.o)?;
            let input_ln = plain(&mut warena, &mut places, &l.input_layernorm)?;
            let post_ln = plain(&mut warena, &mut places, &l.post_attention_layernorm)?;
            let q_norm = plain(&mut warena, &mut places, &l.q_norm)?;
            let k_norm = plain(&mut warena, &mut places, &l.k_norm)?;
            let router = plain(&mut warena, &mut places, &l.router)?;

            let w13 = alloc(&mut warena, e_n * 2 * inter * w13_row)?;
            let w13_scale = alloc(&mut warena, e_n * 2 * inter * s13_row)?;
            let w2 = alloc(&mut warena, e_n * h * w2_row)?;
            let w2_scale = alloc(&mut warena, e_n * h * s2_row)?;
            let mut g13 = Vec::with_capacity(e_n);
            let mut g2 = Vec::with_capacity(e_n);
            for (e, (gp, upp, dp)) in l.experts.iter().enumerate() {
                let (gs_g, gs_u) = (scalar(&gp.weight_scale_2)?, scalar(&upp.weight_scale_2)?);
                if gs_g != gs_u {
                    return Err(format!(
                        "{} and {} have different global scales ({gs_g} vs {gs_u}); fused W13 needs them equal",
                        gp.weight_scale_2, upp.weight_scale_2
                    ));
                }
                g13.push(gs_g);
                g2.push(scalar(&dp.weight_scale_2)?);
                let e13 = (e * 2 * inter * w13_row) as u64;
                let s13 = (e * 2 * inter * s13_row) as u64;
                places.push((gp.weight.clone(), w13 + e13, Scatter::Rows { row: w13_row }));
                places.push((upp.weight.clone(), w13 + e13 + w13_row as u64, Scatter::Rows { row: w13_row }));
                places.push((gp.weight_scale.clone(), w13_scale + s13, Scatter::Rows { row: s13_row }));
                places.push((upp.weight_scale.clone(), w13_scale + s13 + s13_row as u64, Scatter::Rows { row: s13_row }));
                places.push((dp.weight.clone(), w2 + (e * h * w2_row) as u64, Scatter::Plain));
                places.push((dp.weight_scale.clone(), w2_scale + (e * h * s2_row) as u64, Scatter::Plain));
            }
            layers.push(GpuQwenLayer {
                input_ln,
                post_ln,
                q_norm,
                k_norm,
                q,
                k,
                v,
                o,
                router,
                w13,
                w13_scale,
                w13_gs: upload_f32(&mut warena, &g13)?,
                w2,
                w2_scale,
                w2_gs: upload_f32(&mut warena, &g2)?,
            });
            plans.push(plan_spans(st, &places)?);
        }
        let stage_bytes = plans.iter().map(|p| p.stage_bytes).max().unwrap_or(0);
        let mut sarena =
            UnifiedArena::allocate_device(stage_bytes + DEFAULT_ARENA_ALIGN, guard).map_err(|e| e.to_string())?;
        let staging = sarena.alloc_aligned(stage_bytes.max(16), DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
        for plan in &plans {
            plan.run(st, staging, &stream, &ik)?;
        }
        drop(sarena);

        // ---- KV caches + scratch ----
        let mb = MAX_PREFILL_B;
        let heads = cfg.num_attention_heads;
        let kv_row = cfg.kv_dim() * 2;
        let topk = 8usize;
        let max_groups = (e_n + mb).min(mb * 8).max(64);
        let max_work = InklingKernels::moe_mma_max_work(e_n, mb);
        let scratch_sizes = [
            mb * h * 2,                     // hidden
            mb * h * 2,                     // normed
            mb * cfg.q_dim() * 2,           // q
            mb * cfg.kv_dim() * 2,          // k
            mb * cfg.kv_dim() * 2,          // v
            mb * cfg.q_dim() * 4,           // attn_out_f32
            mb * heads * 4,                 // lse
            MAX_VERIFY_B * heads * ATTN_SPLITS as usize * cfg.head_dim * 4, // split-K partials (<= 8 tokens)
            MAX_VERIFY_B * heads * ATTN_SPLITS as usize * 4,
            MAX_VERIFY_B * heads * ATTN_SPLITS as usize * 4,
            mb * cfg.q_dim() * 2,           // attn_bf16
            mb * h * 2,                     // proj_out
            mb * e_n * 4,                   // router logits
            mb * topk * 4,                  // topk ids
            mb * topk * 4,                  // topk weights
            mb * topk * inter * 2,          // moe act
            mb * topk * h * 4,              // moe partials
            mb * topk * 4,                  // tok perm
            max_groups * 4,
            max_groups * 4,
            max_groups * 8 * 4,
            16,
            mb * topk * 4,                  // sorted slots
            max_work * 16,                  // work items
            mb * h * 2,                     // final normed
        ];
        let arena_bytes = scratch_sizes.iter().map(|s| s + DEFAULT_ARENA_ALIGN).sum::<usize>();
        let managed = 4 * (mb + 1 + mb.div_ceil(ATTN_TILE) + MAX_VERIFY_B + cfg.vocab_size);
        let fixed = warena.capacity_bytes().checked_add(arena_bytes)
            .and_then(|n| n.checked_add(managed)).ok_or("fixed size overflow")?;
        let kv = crate::engine::ContiguousKv::new(
            startup, guard, fixed, &vec![max_seq_len; cfg.num_hidden_layers], kv_row, max_seq_len,
        )?;
        let (k_caches, v_caches) = kv.pointers();
        let mut arena = UnifiedArena::allocate_device(arena_bytes, guard).map_err(|e| e.to_string())?;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena.alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN).map(|s| s.device_ptr).map_err(|e| e.to_string())
        };
        let mut sp = scratch_sizes.iter().map(|&s| alloc(s)).collect::<Result<Vec<_>, _>>()?.into_iter();
        let mut nx = || sp.next().unwrap();
        let (hidden, normed, q, k, v) = (nx(), nx(), nx(), nx(), nx());
        let (attn_out_f32, lse_f32, attn_part_out, attn_part_m, attn_part_l) = (nx(), nx(), nx(), nx(), nx());
        let (attn_bf16, proj_out, router_logits, topk_ids, topk_weights) = (nx(), nx(), nx(), nx(), nx());
        let (moe_act, moe_part, moe_perm, moe_unique_e, moe_counts) = (nx(), nx(), nx(), nx(), nx());
        let (moe_slots, moe_num, moe_sorted, moe_work, final_normed) = (nx(), nx(), nx(), nx(), nx());

        let alloc_managed = |bytes: usize| DeviceBuffer::alloc_managed(bytes).map_err(|e| e.to_string());
        Ok(Self {
            prefill_counter: None,
            tok_ids: alloc_managed(mb * 4)?,
            base_pos: alloc_managed(4)?,
            tile_pos: alloc_managed(MAX_PREFILL_B.div_ceil(ATTN_TILE) * 4)?,
            argmax_ids: alloc_managed(MAX_VERIFY_B * 4)?,
            logits_host: alloc_managed(cfg.vocab_size * 4)?,
            ctx,
            stream,
            ik,
            qk,
            cfg,
            _weights_arena: warena,
            _arena: arena,
            embed,
            final_norm,
            lm_head,
            w2_denom,
            layers,
            kv,
            k_caches,
            v_caches,
            hidden,
            normed,
            q,
            k,
            v,
            attn_out_f32,
            lse_f32,
            attn_part_out,
            attn_part_m,
            attn_part_l,
            attn_bf16,
            proj_out,
            router_logits,
            topk_ids,
            topk_weights,
            moe_act,
            moe_part,
            moe_perm,
            moe_unique_e,
            moe_counts,
            moe_slots,
            moe_num,
            moe_sorted,
            moe_work,
            final_normed,
            fp8_lm_head: None,
            decode_graph: None,
            pos: 0,
            max_seq_len,
            prefill_chunk: MAX_PREFILL_B,
            resident_tokens: Vec::new(),
        })
    }

    pub fn config(&self) -> &Qwen3MoeConfig {
        &self.cfg
    }

    /// Quantizes the BF16 LM head to E4M3 with per-row scales (`--fp8-dense`), halving its
    /// share of the bytes each decoded token reads. The BF16 copy is kept.
    pub fn enable_fp8_lm_head(&mut self, guard: &MemoryGuard) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let fp8k = Fp8DenseKernels::load().map_err(|e| e.to_string())?;
        let (n, k) = (self.cfg.vocab_size, self.cfg.hidden_size);
        let mut arena = UnifiedArena::allocate_device(n * k + n * 4 + 2 * DEFAULT_ARENA_ALIGN, guard)
            .map_err(|e| e.to_string())?;
        let w = arena.alloc_aligned(n * k, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
        let sc = arena.alloc_aligned(n * 4, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
        fp8k.quantize_bf16_to_fp8_rowwise(&self.stream, self.lm_head, n as i32, k as i32, w, sc)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.fp8_lm_head = Some((fp8k, arena, w, sc));
        self.decode_graph = None; // recapture with the FP8 head
        Ok(())
    }

    pub fn set_prefill_chunk(&mut self, n: usize) {
        self.prefill_chunk = n.clamp(1, MAX_PREFILL_B);
    }

    /// `true` runs prefill on the CUDA-core kernels (8-token tiles, identical arithmetic to
    /// decode); `false` (default) uses tensor-core MMA kernels for batches > 8 tokens.
    pub fn set_exact_prefill(&mut self, exact: bool) {
        self.ik.set_mma_prefill(!exact);
    }

    /// NVFP4 linear for `m` tokens: warp kernel (m <= 8), tensor cores (m > 8), or 8-token
    /// tiles of the warp kernel under exact prefill.
    fn linear_nvfp4(&self, x: u64, wt: &GpuNvfp4, m: usize, k: usize, n: usize, out: u64) -> Result<(), String> {
        let e = |e: bare_cuda::CudaError| e.to_string();
        if m > MAX_VERIFY_B && self.ik.mma_prefill() {
            return self
                .ik
                .linear_nvfp4_mma_prefill(&self.stream, x, wt.w, wt.scale, wt.gscale, m as i32, k as i32, n as i32, out)
                .map_err(e);
        }
        let mut t0 = 0;
        while t0 < m {
            let mt = (m - t0).min(MAX_VERIFY_B);
            self.qk
                .linear_nvfp4_batched(
                    &self.stream,
                    x + (t0 * k * 2) as u64,
                    wt.w,
                    wt.scale,
                    wt.gscale,
                    mt as i32,
                    k as i32,
                    n as i32,
                    out + (t0 * n * 2) as u64,
                )
                .map_err(e)?;
            t0 += mt;
        }
        Ok(())
    }

    /// Forward pass for `m` tokens whose ids / base position are already in `tok_ids` /
    /// `base_pos`. Writes KV for positions base..base+m. With `lm_head`, writes the last
    /// row's logits to `logits_host` and its argmax to `argmax_ids[0]`.
    fn enqueue_forward(&self, m: usize, lm_head: bool) -> Result<(), String> {
        let c = &self.cfg;
        let e = |e: bare_cuda::CudaError| e.to_string();
        let s = &self.stream;
        let h = c.hidden_size;
        let (qd, kvd) = (c.q_dim(), c.kv_dim());
        let heads = c.num_attention_heads as i32;
        let kv_heads = c.num_key_value_heads as i32;
        let hd = c.head_dim as i32;
        let eps = c.rms_norm_eps;
        let inter = c.moe_intermediate_size as i32;
        let e_n = c.num_experts;
        let base_pos_ptr = self.base_pos.as_device_ptr();
        let mma = m > MAX_VERIFY_B && self.ik.mma_prefill();
        let attn_scale = (c.head_dim as f32).powf(-0.5);

        self.qk.embed_rows(s, m as u32, self.embed, self.tok_ids.as_device_ptr(), h as i32, self.hidden).map_err(e)?;
        for (li, l) in self.layers.iter().enumerate() {
            // ---- attention ----
            self.ik.rms_norm_bf16(s, m as u32, self.hidden, l.input_ln, h as i32, eps, self.normed).map_err(e)?;
            self.linear_nvfp4(self.normed, &l.q, m, h, qd, self.q)?;
            self.linear_nvfp4(self.normed, &l.k, m, h, kvd, self.k)?;
            self.linear_nvfp4(self.normed, &l.v, m, h, kvd, self.v)?;
            self.ik.rms_norm_bf16(s, (m * c.num_attention_heads) as u32, self.q, l.q_norm, hd, eps, self.q).map_err(e)?;
            self.ik.rms_norm_bf16(s, (m * c.num_key_value_heads) as u32, self.k, l.k_norm, hd, eps, self.k).map_err(e)?;
            self.qk.rope_neox(s, m as u32, self.q, base_pos_ptr, heads, hd, c.rope_theta).map_err(e)?;
            self.qk.rope_neox(s, m as u32, self.k, base_pos_ptr, kv_heads, hd, c.rope_theta).map_err(e)?;
            self.ik
                .kv_cache_write_batch(s, self.k, self.v, self.k_caches[li], self.v_caches[li], base_pos_ptr, m as i32, kvd as i32, self.max_seq_len as i32)
                .map_err(e)?;
            if mma {
                // BF16 output straight from the kernel (same values as F32 + f32_to_bf16).
                self.ik
                    .attention_prefill_mma_bf16(
                        s, m as i32, self.q, self.k_caches[li], self.v_caches[li], self.q, base_pos_ptr, heads, kv_heads, 0, -1,
                        self.max_seq_len as i32, attn_scale, self.attn_bf16, self.lse_f32,
                    )
                    .map_err(e)?;
            } else {
                // Decode-path split-K kernel; exact prefill runs it in ATTN_TILE-token tiles,
                // each reading its own base position from `tile_pos`.
                let mut t0 = 0;
                while t0 < m {
                    let mt = (m - t0).min(ATTN_TILE);
                    let pos_ptr = if m == 1 { base_pos_ptr } else { self.tile_pos.as_device_ptr() + (t0 / ATTN_TILE * 4) as u64 };
                    self.ik
                        .attention_gqa_flash_splitk(
                            s, mt as i32, self.q + (t0 * qd * 2) as u64, self.k_caches[li], self.v_caches[li], self.q, pos_ptr,
                            heads, kv_heads, 0, -1, self.max_seq_len as i32, ATTN_SPLITS, attn_scale, self.attn_part_out,
                            self.attn_part_m, self.attn_part_l,
                        )
                        .map_err(e)?;
                    self.ik
                        .attention_gqa_splitk_reduce(
                            s, mt as u32, self.attn_part_out, self.attn_part_m, self.attn_part_l, heads, ATTN_SPLITS,
                            self.attn_out_f32 + (t0 * qd * 4) as u64, self.lse_f32,
                        )
                        .map_err(e)?;
                    t0 += mt;
                }
                self.ik.f32_to_bf16(s, self.attn_out_f32, (m * qd) as i32, self.attn_bf16).map_err(e)?;
            }
            self.linear_nvfp4(self.attn_bf16, &l.o, m, qd, h, self.proj_out)?;
            self.qk.residual_add(s, self.hidden, self.proj_out, (m * h) as i32).map_err(e)?;

            // ---- MoE ----
            self.ik.rms_norm_bf16(s, m as u32, self.hidden, l.post_ln, h as i32, eps, self.normed).map_err(e)?;
            self.ik.linear_f32_batched(s, self.normed, l.router, m as i32, h as i32, e_n as i32, self.router_logits).map_err(e)?;
            self.qk
                .route_softmax_topk8(s, m as u32, self.router_logits, e_n as i32, c.norm_topk_prob, self.topk_ids, self.topk_weights)
                .map_err(e)?;
            if mma {
                let max_work = InklingKernels::moe_mma_max_work(e_n, m) as u32;
                self.ik
                    .moe_group_experts_mma(s, self.topk_ids, m as i32, e_n as i32, self.moe_sorted, self.moe_work, self.moe_num)
                    .map_err(e)?;
                self.ik
                    .moe_w13_mma(
                        s, false, max_work, self.normed, l.w13, l.w13_scale, l.w13_gs, self.w2_denom, self.moe_sorted, self.moe_work,
                        self.moe_num, self.topk_weights, h as i32, inter, 0.0, 0.0, self.moe_act,
                    )
                    .map_err(e)?;
                self.ik
                    .moe_w2_mma(
                        s, false, max_work, self.moe_act, l.w2, l.w2_scale, l.w2_gs, self.w2_denom, self.moe_sorted, self.moe_work,
                        self.moe_num, h as i32, inter, self.moe_part,
                    )
                    .map_err(e)?;
            } else {
                let max_groups = if m <= MAX_VERIFY_B {
                    self.ik
                        .moe_group_experts(s, self.topk_ids, m as i32, self.moe_unique_e, self.moe_counts, self.moe_slots, self.moe_num, self.moe_perm, 0)
                        .map_err(e)?;
                    64
                } else {
                    self.ik
                        .moe_group_experts_prefill(s, self.topk_ids, m as i32, e_n as i32, self.moe_unique_e, self.moe_counts, self.moe_slots, self.moe_num)
                        .map_err(e)?;
                    (e_n + m).min(m * 8) as u32
                };
                let stage = m > MAX_VERIFY_B
                    && InklingKernels::moe_stage_fits(h as i32)
                    && InklingKernels::moe_stage_fits(inter);
                self.ik
                    .moe_nvfp4_w13_grouped(
                        s, max_groups, stage, self.normed, l.w13, l.w13_scale, l.w13_gs, self.w2_denom, self.moe_unique_e, self.moe_counts,
                        self.moe_slots, self.moe_num, self.topk_weights, h as i32, inter, 0.0, 0.0, self.moe_act,
                    )
                    .map_err(e)?;
                self.ik
                    .moe_nvfp4_w2_grouped(
                        s, max_groups, stage, self.moe_act, l.w2, l.w2_scale, l.w2_gs, self.w2_denom, self.moe_unique_e, self.moe_counts,
                        self.moe_slots, self.moe_num, h as i32, inter, self.moe_part,
                    )
                    .map_err(e)?;
            }
            self.ik.moe_w2_reduce(s, self.moe_part, self.moe_perm, m as i32, h as i32, self.proj_out).map_err(e)?;
            self.qk.residual_add(s, self.hidden, self.proj_out, (m * h) as i32).map_err(e)?;
        }

        if lm_head {
            let last = self.hidden + ((m - 1) * h * 2) as u64;
            self.ik.rms_norm_bf16(s, 1, last, self.final_norm, h as i32, eps, self.final_normed).map_err(e)?;
            if let Some((fp8k, _, w, sc)) = self.fp8_lm_head.as_ref() {
                fp8k.linear_fp8_batched_f32(s, self.final_normed, *w, *sc, 1, h as i32, c.vocab_size as i32, self.logits_host.as_device_ptr())
                    .map_err(e)?;
            } else {
                self.ik
                    .linear_f32_batched(s, self.final_normed, self.lm_head, 1, h as i32, c.vocab_size as i32, self.logits_host.as_device_ptr())
                    .map_err(e)?;
            }
            self.ik
                .argmax_rows_f32(s, 1, self.logits_host.as_device_ptr(), c.vocab_size as i32, self.argmax_ids.as_device_ptr())
                .map_err(e)?;
        }
        Ok(())
    }

    fn set_batch(&mut self, tokens: &[u32]) -> Result<(), String> {
        if self.pos + tokens.len() > self.max_seq_len {
            return Err(format!("sequence length {} exceeded max_seq_len {}", self.pos + tokens.len(), self.max_seq_len));
        }
        self.ensure_kv(self.pos + tokens.len())?;
        unsafe {
            let ids = self.tok_ids.as_host_slice_mut::<i32>();
            for (i, &t) in tokens.iter().enumerate() {
                ids[i] = t as i32;
            }
            self.base_pos.as_host_slice_mut::<i32>()[0] = self.pos as i32;
            for (i, p) in self.tile_pos.as_host_slice_mut::<i32>().iter_mut().enumerate() {
                *p = (self.pos + i * ATTN_TILE) as i32;
            }
        }
        Ok(())
    }

    pub fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.prefill_counter = Some(counter);
    }

    /// Prefills `tokens` after the current position; returns the greedy next token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err(String::from("prefill: empty tokens"));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let n_chunks = tokens.len().div_ceil(self.prefill_chunk);
        for (ci, chunk) in tokens.chunks(self.prefill_chunk).enumerate() {
            self.set_batch(chunk)?;
            self.enqueue_forward(chunk.len(), ci + 1 == n_chunks)?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            self.pos += chunk.len();
            self.resident_tokens.extend_from_slice(chunk);
            if let Some(counter) = &self.prefill_counter {
                counter.fetch_add(chunk.len() as u64, Ordering::Relaxed);
            }
        }
        Ok(unsafe { self.argmax_ids.as_host_slice::<i32>()[0] as u32 })
    }

    /// Feeds one token (CUDA-graphed); returns the greedy next token.
    pub fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.set_batch(&[token])?;
        if self.decode_graph.is_none() {
            let mut err: Option<String> = None;
            let graph = CudaGraphExec::capture(&self.stream, || {
                if let Err(e) = self.enqueue_forward(1, true) {
                    err = Some(e);
                    return Err(bare_cuda::CudaError {
                        code: -1,
                        name: String::from("CAPTURE_ABORT"),
                        message: String::from("qwen3_moe decode capture failed"),
                        op: "enqueue_forward",
                    });
                }
                Ok(())
            })
            .map_err(|e| err.unwrap_or_else(|| e.to_string()))?;
            self.decode_graph = Some(graph);
        }
        self.decode_graph.as_ref().unwrap().launch(&self.stream).map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.pos += 1;
        self.resident_tokens.push(token);
        Ok(unsafe { self.argmax_ids.as_host_slice::<i32>()[0] as u32 })
    }

    /// Logits of the most recent prefill / decode step.
    pub fn logits(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.logits_host.as_device_ptr() as *const f32, self.cfg.vocab_size) }
    }

    pub fn vmm_stats(&self) -> bare_cuda::vmm::VmmSlabStats {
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
        self.ctx.set_current().map_err(|e| e.to_string())?;
        // Forget the prefix first: a failed shrink may already have released part of it.
        self.pos = 0;
        self.resident_tokens.clear();
        if vmm_shrink_enabled_by_env() && self.kv.mode() == VmmBackingMode::Vmm {
            self.kv.shrink_all(&self.stream)?;
        } else {
            self.kv.clear(&self.stream)?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    /// Device bytes each stored conversation requires at the live context capacity.
    pub fn snapshot_bytes(&self) -> usize {
        self.cfg.kv_cache_bytes(self.max_seq_len).expect("live KV layout must fit in usize")
    }

    pub fn alloc_snapshot(&self, guard: &MemoryGuard) -> Result<QwenSnapshot, String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let capacity = self.snapshot_bytes();
        if capacity == 0 {
            return Err("Qwen stored prefixes require a nonempty KV cache".into());
        }
        let mut arena = UnifiedArena::allocate_device(capacity, guard)
            .map_err(|e| e.to_string())?;
        let layer_bytes = self.max_seq_len * self.cfg.kv_dim() * size_of::<u16>();
        let mut alloc = || {
            arena.alloc_aligned(layer_bytes, DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };
        let kv = (0..self.k_caches.len())
            .map(|_| Ok((alloc()?, alloc()?)))
            .collect::<Result<_, String>>()?;
        Ok(QwenSnapshot {
            _arena: arena,
            kv,
            owner: self.tok_ids.as_device_ptr(),
            max_seq_len: self.max_seq_len,
            cached_tokens: Vec::new(),
            pos: 0,
        })
    }

    /// Exchanges populated KV rows without changing the engine's device addresses.
    pub fn swap_state(&mut self, snap: &mut QwenSnapshot) -> Result<(), String> {
        if snap.owner != self.tok_ids.as_device_ptr() || snap.max_seq_len != self.max_seq_len {
            return Err("Qwen snapshot does not belong to this engine's KV layout".into());
        }
        let rows = self.pos.max(snap.pos);
        if rows > self.max_seq_len {
            return Err("Qwen snapshot position exceeds the KV cache capacity".into());
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(rows)?;
        let bytes = rows * self.cfg.kv_dim() * size_of::<u16>();
        let launches = exchange_kv_rows(
            &self.k_caches, &self.v_caches, &snap.kv, bytes,
            |live, stored, bytes| self.ik.swap_bytes(&self.stream, live, stored, bytes),
        );
        let sync = self.stream.synchronize();
        if let Err(e) = launches.and(sync) {
            // A partial exchange can leave both sides with mixed KV rows.
            self.reset_caches()?;
            snap.pos = 0;
            snap.cached_tokens.clear();
            return Err(e.to_string());
        }
        std::mem::swap(&mut self.pos, &mut snap.pos);
        std::mem::swap(&mut self.resident_tokens, &mut snap.cached_tokens);
        Ok(())
    }

    pub fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        compute_prefix_reuse_len(&self.resident_tokens, false, self.pos, prompt, false)
    }

    pub fn committed_tokens(&self) -> &[u32] {
        &self.resident_tokens
    }

    pub(crate) fn v2_planes(&self) -> impl Iterator<Item = u64> + '_ {
        self.k_caches.iter().zip(&self.v_caches).flat_map(|(&k, &v)| [k, v])
    }

    pub(crate) fn v2_logits_ptr(&self) -> u64 {
        self.logits_host.as_device_ptr()
    }

    pub(crate) fn v2_stream(&self) -> &CudaStream {
        &self.stream
    }

    pub(crate) fn adopt_v2(&mut self, tokens: Vec<u32>) {
        self.pos = tokens.len();
        self.resident_tokens = tokens;
    }

    pub fn ctx(&self) -> &CudaContext {
        &self.ctx
    }

    /// Greedy reference loop (used by tests): `max_new` tokens after `prompt`.
    pub fn generate_greedy(&mut self, prompt: &[u32], max_new: usize) -> Result<Vec<u32>, String> {
        self.reset_caches()?;
        let mut out = vec![self.prefill(prompt)?];
        while out.len() < max_new && *out.last().unwrap() != self.cfg.eos_token_id {
            let next = self.decode_step(*out.last().unwrap())?;
            out.push(next);
        }
        debug_assert_eq!(argmax_f32(self.logits()) as u32, *out.last().unwrap());
        Ok(out)
    }
}

impl crate::prefix_cache::ssd_cache::SsdStateSource for Qwen3MoeEngine {
    fn ssd_fingerprint(&self) -> crate::prefix_cache::ssd_cache::SsdFingerprint {
        use crate::prefix_cache::ssd_cache::checksum;
        let geom = format!(
            "qwen3_moe layers={} kv_dim={} max_seq={} order=k,v",
            self.k_caches.len(),
            self.cfg.kv_dim(),
            self.max_seq_len
        );
        let quant = format!(
            "fp8_lm_head={} mma_prefill={}",
            self.fp8_lm_head.is_some(),
            self.ik.mma_prefill()
        );
        crate::prefix_cache::ssd_cache::SsdFingerprint {
            model: checksum(format!("{:?}", self.cfg).as_bytes()),
            geometry: checksum(geom.as_bytes()),
            quant: checksum(quant.as_bytes()),
        }
    }

    fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
        (self.pos > 0 && self.resident_tokens.len() == self.pos)
            .then(|| (self.pos, self.resident_tokens.clone()))
    }

    fn ssd_payload_bytes(&self, pos: usize) -> usize {
        let row_bytes = self.cfg.kv_dim() * size_of::<u16>();
        2 * self.k_caches.len() * pos.min(self.max_seq_len) * row_bytes
    }

    fn ssd_gather(&self, dst: u64) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let bytes = self.pos.min(self.max_seq_len) * self.cfg.kv_dim() * size_of::<u16>();
        let mut off = 0u64;
        for i in 0..self.k_caches.len() {
            bare_cuda::copy_device_async(dst + off, self.k_caches[i], bytes, &self.stream)
                .map_err(|e| e.to_string())?;
            off += bytes as u64;
            bare_cuda::copy_device_async(dst + off, self.v_caches[i], bytes, &self.stream)
                .map_err(|e| e.to_string())?;
            off += bytes as u64;
        }
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String> {
        if tokens.len() != pos || pos > self.max_seq_len {
            return Err(format!(
                "qwen ssd_scatter: {} tokens for pos {pos} (max {})",
                tokens.len(),
                self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(pos)?;
        let bytes = pos * self.cfg.kv_dim() * size_of::<u16>();
        let mut off = 0u64;
        for i in 0..self.k_caches.len() {
            bare_cuda::copy_device_async(self.k_caches[i], src + off, bytes, &self.stream)
                .map_err(|e| e.to_string())?;
            off += bytes as u64;
            bare_cuda::copy_device_async(self.v_caches[i], src + off, bytes, &self.stream)
                .map_err(|e| e.to_string())?;
            off += bytes as u64;
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.pos = pos;
        self.resident_tokens = tokens.to_vec();
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Chat template (ChatML)
// ---------------------------------------------------------------------------------------

fn message_text(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(t)) => t.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Renders OpenAI-style chat messages with Qwen3's ChatML template and opens the
/// assistant turn. `reasoning_effort <= 0` disables thinking with an empty think block, as
/// Qwen3's `enable_thinking=False` does.
///
/// Every assistant turn is generated after a think block (the model's own, or that empty
/// one), so assistant history is rendered with its think block too: `reasoning_content`
/// inside `<think>` tags, empty when absent. A follow-up prompt then reproduces exactly the
/// tokens that were generated and hits the prefix KV cache. (Qwen's reference template
/// strips thinking from history instead, which forces a re-prefill of the whole turn.)
pub fn render_qwen_chat(messages: &[serde_json::Value], reasoning_effort: f32) -> String {
    let mut out = String::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let text = message_text(m.get("content"));
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        if role == "assistant" {
            match m.get("reasoning_content").and_then(|r| r.as_str()).map(|r| r.trim_matches('\n')) {
                Some(r) if !r.is_empty() => {
                    out.push_str("<think>\n");
                    out.push_str(r);
                    out.push_str("\n</think>\n\n");
                }
                _ => out.push_str("<think>\n\n</think>\n\n"),
            }
        }
        out.push_str(&text);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if reasoning_effort <= 0.0 {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demand_paged_prefix_and_reset_lengths() {
        use crate::engine::{kv_targets, reset_bytes};
        let g = 2 * 1024 * 1024;
        let max = g + 1024;
        for (tokens, expected) in [(0, 0), (1, g), (2048, g), (2049, max)] {
            assert_eq!(kv_targets(&[max; 4], 1024, tokens, g).unwrap(), [expected; 4]);
        }
        assert!(kv_targets(&[max], 1024, usize::MAX, g).is_err());
        assert_eq!(reset_bytes(0, max), 0);
        assert_eq!(reset_bytes(g, max), g);
        assert_eq!(reset_bytes(2 * g, max), max);
    }

    #[test]
    fn kv_watermark_resets_after_shrink_and_recommits() {
        use crate::engine::{backed_rows, kv_targets};
        let g = 2 * 1024 * 1024;
        let (row, capacity) = (1024, 4096);
        let maxima = [row * capacity; 4];
        let rows = |committed: &[usize]| backed_rows(&maxima, row, capacity, |i| committed[i]);
        let grown = kv_targets(&maxima, row, 2049, g).unwrap();
        assert_eq!(rows(&grown), capacity);
        assert_eq!(rows(&[0; 4]), 0);
        // One token after the shrink needs its granule back.
        let regrown = kv_targets(&maxima, row, 1, g).unwrap();
        assert_eq!(regrown, [g; 4]);
        assert_eq!(rows(&regrown), 2048);
        assert_eq!(kv_targets(&maxima, row, 2049, g).unwrap(), grown);
    }

    #[test]
    fn renders_chatml() {
        let msgs = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": [{"type": "text", "text": "Hi"}]}),
            serde_json::json!({"role": "assistant", "content": "Hello!", "reasoning_content": "\nGreet back.\n"}),
            serde_json::json!({"role": "user", "content": "Bye"}),
        ];
        assert_eq!(
            render_qwen_chat(&msgs, 0.9),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\nGreet back.\n</think>\n\nHello!<|im_end|>\n\
             <|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(render_qwen_chat(&msgs[..2], 0.0).ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        // Without reasoning, history keeps the empty think block the turn was generated after.
        let plain = vec![
            serde_json::json!({"role": "user", "content": "Hi"}),
            serde_json::json!({"role": "assistant", "content": "Hello!"}),
            serde_json::json!({"role": "user", "content": "Bye"}),
        ];
        let first = render_qwen_chat(&plain[..1], 0.0);
        let second = render_qwen_chat(&plain, 0.0);
        assert!(second.starts_with(&format!("{first}Hello!<|im_end|>\n")), "{second}");
    }

    const REAL_CONFIG: &str = r#"{
        "architectures": ["Qwen3MoeForCausalLM"], "attention_bias": false, "bos_token_id": 151643,
        "decoder_sparse_step": 1, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
        "hidden_size": 2048, "intermediate_size": 6144, "max_position_embeddings": 40960,
        "mlp_only_layers": [], "model_type": "qwen3_moe", "moe_intermediate_size": 768,
        "norm_topk_prob": true, "num_attention_heads": 32, "num_experts": 128,
        "num_experts_per_tok": 8, "num_hidden_layers": 48, "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000.0,
        "tie_word_embeddings": false, "use_sliding_window": false, "vocab_size": 151936
    }"#;

    #[test]
    fn parses_qwen3_30b_a3b_config() {
        let c = Qwen3MoeConfig::from_json(REAL_CONFIG).unwrap();
        assert_eq!((c.hidden_size, c.num_hidden_layers, c.num_experts, c.moe_intermediate_size), (2048, 48, 128, 768));
        assert_eq!((c.q_dim(), c.kv_dim(), c.eos_token_id, c.vocab_size), (4096, 512, 151645, 151936));
        assert!(c.norm_topk_prob);
        assert_eq!(c.rope_theta, 1e6);
    }

    #[test]
    fn qwen_30b_snapshot_layout_holds_all_layers() {
        let cfg = Qwen3MoeConfig::from_json(REAL_CONFIG).unwrap();
        assert_eq!(cfg.kv_cache_bytes(1), Some(96 * 1024));
        assert_eq!(cfg.kv_cache_bytes(2048), Some(192 * 1024 * 1024));
        assert_eq!(cfg.kv_cache_bytes(32768), Some(3 * 1024 * 1024 * 1024));
        assert_eq!(cfg.kv_cache_bytes(usize::MAX), None);
    }

    #[test]
    fn exchanges_key_and_value_rows_in_each_layer_only_to_the_high_water_mark() {
        // Index the simulated allocations by their address. The CUDA path uses
        // the same pairs and byte length with live and stored device pointers.
        let mut cache: [[u8; 8]; 8] = std::array::from_fn(|i| [i as u8; 8]);
        let populated = 3 * 2;
        exchange_kv_rows(&[0, 2], &[1, 3], &[(4, 5), (6, 7)], populated, |live, stored, bytes| {
            let (before, stored) = cache.split_at_mut(stored as usize);
            before[live as usize][..bytes].swap_with_slice(&mut stored[0][..bytes]);
            Ok::<(), ()>(())
        }).unwrap();
        for (i, rows) in cache.iter().enumerate() {
            assert_eq!(rows[..populated], [((i + 4) % 8) as u8; 6]);
            assert_eq!(rows[populated..], [i as u8; 2]);
        }
    }

    #[test]
    fn rejects_unsupported_configs() {
        let bad = |from: &str, to: &str| {
            let e = Qwen3MoeConfig::from_json(&REAL_CONFIG.replace(from, to)).unwrap_err();
            assert!(e.contains("unsupported"), "{e}");
        };
        bad(r#""num_experts_per_tok": 8"#, r#""num_experts_per_tok": 4"#);
        bad(r#""head_dim": 128"#, r#""head_dim": 64"#);
        bad(r#""mlp_only_layers": []"#, r#""mlp_only_layers": [0]"#);
        bad(r#""tie_word_embeddings": false"#, r#""tie_word_embeddings": true"#);
        bad(r#""model_type": "qwen3_moe""#, r#""model_type": "qwen3""#);
    }
}
