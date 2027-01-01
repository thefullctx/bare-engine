use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use bare_cuda::dflash2_kernels::{Dflash2Kernels, SampledSelectParams, SAMPLED_IO_FLAGS, SAMPLED_IO_Q, SAMPLED_IO_WORDS, SAMPLED_IO_K32_WORDS, SAMPLED_IO_K32_FLAGS, SAMPLED_IO_K32_Q};
use bare_cuda::dspark_kernels::DsparkKernels;
use bare_cuda::{CudaError, CudaGraphExec, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;
use serde::Deserialize;

use crate::engine::InklingEngine;
use crate::model_engine::{
    SpecTargetBf16HeadId, SpecTargetEngine, SpecTargetHeadSource, SpecTargetHeadSourceId,
};
use crate::safetensors::{SafetensorsArchive, TensorView};
use crate::sampling::{Rng, SamplingParams, SparseProposal, TokenHistory};

const CTX_PREFILL_BATCH: usize = 1024;
const TOPK_CHUNKS: usize = 64;
#[cfg(test)]
const TOP_K: usize = 16;
/// Largest vocabulary the two-stage top-16 covers (64 chunks x 256 threads x 16 slots).
const MAX_TOPK_VOCAB: usize = TOPK_CHUNKS * 256 * 16;
pub(crate) const DFLASH_UPLOAD_SLAB_BYTES: usize = 4 << 20;

#[derive(Debug, Clone, Deserialize)]
struct RawRopeParams {
    rope_type: Option<String>,
    rope_theta: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDflashSubConfig {
    tap_mode: Option<String>,
    arch: Option<String>,
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    /// `null` (Qwen4) disables the selector's tanh softcap.
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    mask_token_id: u32,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDflash2Config {
    is_causal: Option<bool>,
    hidden_act: Option<String>,
    attention_bias: Option<bool>,
    #[serde(default)]
    layer_types: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_parameters: Option<RawRopeParams>,
    rope_theta: Option<f32>,
    architectures: Option<Vec<String>>,
    model_type: Option<String>,
    max_window_layers: Option<usize>,
    use_sliding_window: Option<bool>,
    no_rope_layers: Option<Vec<usize>>,
    sliding_window: usize,
    vocab_size: usize,
    dflash_config: RawDflashSubConfig,
}

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub is_causal: bool,
    pub tap_mode: Option<String>,
    nemo_attention_supported: bool,
    qwen_attention_supported: bool,
    bias_free_swiglu: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub conv_group_size: usize,
    /// Selector score softcap (`None`: no tanh capping).
    pub final_logit_softcapping: Option<f32>,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Target layers whose hidden states feed `fc` (`fc` input width = len * hidden).
    pub target_layer_ids: Vec<usize>,
    conv_kernel_size: usize,
}

#[test]
fn tensor_upload_reads_bounded_slabs_at_the_tensor_offset() {
    let path = std::env::temp_dir().join(format!("dflash-upload-{}", std::process::id()));
    let data: Vec<u8> = (0..35).collect();
    std::fs::write(&path, &data).unwrap();
    let file = File::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let mut copies = Vec::new();
    upload_tensor_slabs(&file, 3, 25, &mut [0; 8], |offset, slab| {
        copies.push((offset, slab.to_vec()));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        copies,
        vec![
            (0, data[3..11].to_vec()),
            (8, data[11..19].to_vec()),
            (16, data[19..27].to_vec()),
            (24, data[27..28].to_vec()),
        ]
    );
}

#[test]
fn qwen_dflash_config_accepts_five_taps_without_softcap() {
    let raw: RawDflash2Config =
        serde_json::from_str(include_str!("qwen35/fixtures/dflash2-config.json")).unwrap();
    assert_eq!(raw.dflash_config.target_layer_ids, [5, 19, 33, 47, 61]);
    assert_eq!(raw.dflash_config.final_logit_softcapping, None);
}

#[test]
#[ignore = "requires the pinned BARE_QWEN35_DFLASH2 checkpoint"]
fn qwen_dflash_rejects_unsupported_attention_semantics() {
    let source = std::path::PathBuf::from(std::env::var_os("BARE_QWEN35_DFLASH2").unwrap());
    let archive = SafetensorsArchive::open(source.join("model.safetensors")).unwrap();
    check_qwen_negative_cases(&archive);
}

#[cfg(test)]
fn check_qwen_negative_cases(archive: &SafetensorsArchive) {
    let temp = std::env::temp_dir().join(format!("qwen-dflash-config-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir(&temp).unwrap();
    for (field, invalid) in [
        ("/hidden_act", serde_json::json!("gelu")),
        ("/attention_bias", serde_json::json!(true)),
        ("/is_causal", serde_json::json!(true)),
        ("/layer_types/2", serde_json::json!("full_attention")),
        ("/rope_parameters/rope_type", serde_json::json!("linear")),
    ] {
        let mut cfg: serde_json::Value =
            serde_json::from_str(include_str!("qwen35/fixtures/dflash2-config.json")).unwrap();
        *cfg.pointer_mut(field).unwrap() = invalid;
        std::fs::write(temp.join("config.json"), cfg.to_string()).unwrap();
        let config = DFlash2Config::from_dir(&temp).unwrap();
        assert!(config.validate_qwen(archive).is_err(), "accepted {field}");
    }
    std::fs::remove_file(temp.join("config.json")).unwrap();
    std::fs::remove_dir(temp).unwrap();
}

/// Whether the drafter must match the NemoChonk DFlash-2 geometry. `is_causal`
/// cannot decide this: Qwen4's drafter is causal too.
fn is_nemochonk_target(model_type: &str, cfg: &DFlash2Config) -> bool {
    model_type == "mistral_large5" || cfg.tap_mode.as_deref() == Some("readout")
}

impl DFlash2Config {
    pub(crate) fn validate_qwen(&self, archive: &SafetensorsArchive) -> Result<(), String> {
        if !self.bias_free_swiglu {
            return Err("Qwen DFlash2 requires hidden_act=silu and attention_bias=false".into());
        }
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        if (h, inter, self.vocab_size, self.num_hidden_layers) != (5120, 17408, 248320, 5)
            || (
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            ) != (32, 8, 128)
            || (self.block_size, self.mask_token_id, self.sliding_window) != (8, 248070, 2048)
            || (
                self.conv_group_size,
                self.conv_kernel_size,
                self.selector_rank,
                self.selector_top_k,
            ) != (16, 2, 256, 16)
            || !self.qwen_attention_supported
            || self.final_logit_softcapping.unwrap_or_default() != 0.
            || self.target_layer_ids != [5, 19, 33, 47, 61]
            || self.rope_theta != 10_000_000.
            || self.rms_norm_eps != 1e-6
        {
            return Err("unsupported Qwen3.8-27B DFlash2 configuration".into());
        }
        self.validate_tensors(archive)
    }

    pub(crate) fn validate_nemochonk(&self, archive: &SafetensorsArchive) -> Result<(), String> {
        if !self.bias_free_swiglu || !self.is_causal || !self.nemo_attention_supported
            || self.tap_mode.as_deref() != Some("readout")
            || self.target_layer_ids != [5, 21, 39, 57, 72]
            || (self.hidden_size, self.intermediate_size, self.vocab_size, self.num_hidden_layers)
                != (3072, 6144, 262144, 5)
            || (self.num_attention_heads, self.num_key_value_heads, self.head_dim) != (16, 2, 128)
            || (self.block_size, self.mask_token_id, self.sliding_window) != (16, 999, 2048)
            || (self.conv_group_size, self.conv_kernel_size, self.selector_rank, self.selector_top_k)
                != (16, 2, 256, 32)
            || self.rope_theta != 10000.0 || self.rms_norm_eps != 1e-6
            || self.final_logit_softcapping.unwrap_or_default() != 0.
        {
            return Err("unsupported NemoChonk DFlash2 configuration".into());
        }
        if archive.len() != 81 {
            return Err(format!("expected 81 NemoChonk tensors, found {}", archive.len()));
        }
        self.validate_tensors(archive)
    }

    fn validate_tensors(&self, archive: &SafetensorsArchive) -> Result<(), String> {
        let (h, inter) = (self.hidden_size, self.intermediate_size);
        let q = self.num_attention_heads * self.head_dim;
        let kv = self.num_key_value_heads * self.head_dim;
        let conv = 4 * (h / self.conv_group_size);
        let check = |name: &str, shape: &[usize]| {
            let view = archive.get(name)?;
            view.expect_dtype(crate::DType::BF16)?;
            view.expect_shape(shape)
        };
        check("fc.weight", &[h, h * self.target_layer_ids.len()])?;
        for name in ["norm.weight", "hidden_norm.weight"] {
            check(name, &[h])?;
        }
        check("candidate_selector.hidden_projection.weight", &[256, h])?;
        for cb in ["predecessor_codebook", "successor_codebook"] {
            check(&format!("candidate_selector.{cb}"), &[self.vocab_size, 256])?;
        }
        for i in 0..self.num_hidden_layers {
            for (name, shape) in [
                ("input_layernorm.weight", &[h][..]),
                ("post_attention_layernorm.weight", &[h]),
                ("self_attn.q_norm.weight", &[128]),
                ("self_attn.k_norm.weight", &[128]),
                ("self_attn.q_proj.weight", &[q, h]),
                ("self_attn.k_proj.weight", &[kv, h]),
                ("self_attn.v_proj.weight", &[kv, h]),
                ("self_attn.o_proj.weight", &[h, q]),
                ("mlp.gate_proj.weight", &[inter, h]),
                ("mlp.up_proj.weight", &[inter, h]),
                ("mlp.down_proj.weight", &[h, inter]),
                ("attention_conv.base_kernel", &[2, 2, h]),
                ("mlp_conv.base_kernel", &[2, 2, h]),
                ("attention_conv.kernel_projection.weight", &[conv, h]),
                ("mlp_conv.kernel_projection.weight", &[conv, h]),
            ] {
                check(&format!("layers.{i}.{name}"), shape)?;
            }
        }
        Ok(())
    }

    fn check_active_block_size(&self, size: usize) -> Result<(), String> {
        if !(2..=self.block_size).contains(&size) || (!self.is_causal && size != self.block_size) {
            return Err("DFlash2 block must fit the checkpoint and truncation requires causal attention".into());
        }
        Ok(())
    }

    // (penalty flags, probabilities, total words). Preserve the legacy 264-word ABI.
    fn sampled_layout(&self) -> (usize, usize, usize) {
        match (self.selector_top_k, self.block_size) {
            (32, _) => (SAMPLED_IO_K32_FLAGS, SAMPLED_IO_K32_Q, SAMPLED_IO_K32_WORDS),
            (16, 10..) => (16, 16 + 16 * 16, 16 + 32 * 16),
            _ => (SAMPLED_IO_FLAGS, SAMPLED_IO_Q, SAMPLED_IO_WORDS),
        }
    }

    /// Arena sizes shared by startup planning and allocation. Quantization adds
    /// an arena; the original tensors and KV ring stay live.
    pub(crate) fn arena_sizes(
        &self,
        archive: &SafetensorsArchive,
        max_seq_len: usize,
        vocab: usize,
    ) -> Result<(usize, usize, usize), String> {
        let overflow = "DFlash2 arena size overflow";
        let product = |terms: &[usize]| {
            terms.iter().copied().try_fold(1usize, usize::checked_mul).ok_or(overflow)
        };
        let sum = |terms: &[usize]| {
            terms.iter().copied().try_fold(0usize, usize::checked_add).ok_or(overflow)
        };
        let h = self.hidden_size;
        let q = product(&[self.num_attention_heads, self.head_dim])?;
        let kv = product(&[self.num_key_value_heads, self.head_dim])?;
        let layers = self.num_hidden_layers;
        let ring = product(&[layers, 4, self.ctx_ring_len(max_seq_len), kv])?;
        let base = sum(&[
            archive.file_size_bytes(), ring, product(&[self.block_size, vocab, 4])?,
            48 * 1024 * 1024, product(&[sum(&[archive.len(), 48])?, DEFAULT_ARENA_ALIGN])?,
        ])?;
        // Q, K, V, O, gate, up and down: one byte per weight + f32 row scales.
        let i = self.intermediate_size;
        let weights = product(&[h, sum(&[q, kv, kv, q, i, i, i])?])?;
        let scales = product(&[4, sum(&[q, kv, kv, h, i, i, h])?])?;
        let fp8 = sum(&[
            product(&[h, self.num_taps(), h])?, product(&[h, 4])?,
            product(&[layers, sum(&[weights, scales])?])?,
            product(&[sum(&[2, product(&[layers, 14])?])?, DEFAULT_ARENA_ALIGN])?,
        ])?;
        Ok((base, fp8, ring))
    }

    // Tensor data and its alignment allowance are read-only after upload.
    // Everything else in the base arena remains private to a single lane.
    fn weight_bytes(archive: &SafetensorsArchive) -> Result<usize, String> {
        archive.len().checked_mul(DEFAULT_ARENA_ALIGN)
            .and_then(|pad| archive.file_size_bytes().checked_add(pad))
            .ok_or_else(|| "DFlash2 weight size overflow".into())
    }

    pub(crate) fn qwen4_shared_bytes(&self, dir: &Path, fp8: bool) -> Result<usize, String> {
        let archive = SafetensorsArchive::open(dir.join("model.safetensors"))?;
        let (_, extra, _) = self.arena_sizes(&archive, 1, 1)?;
        Self::weight_bytes(&archive)?.checked_add(if fp8 { extra } else { 0 })
            .ok_or_else(|| "DFlash2 shared size overflow".into())
    }

    pub(crate) fn qwen4_device_bytes(
        &self,
        dir: &Path,
        max_seq_len: usize,
        vocab: usize,
        fp8: bool,
        shortlist: usize,
    ) -> Result<usize, String> {
        let archive = SafetensorsArchive::open(dir.join("model.safetensors"))?;
        let (base, extra, _) = self.arena_sizes(&archive, max_seq_len, vocab)?;
        // Qwen4 has no distinct BF16 head alongside the FP8 head, so
        // Nvfp4Head::load is never called. Include shortlist IDs and scales.
        let row = if fp8 {
            self.hidden_size.checked_add(8)
        } else {
            self.hidden_size.checked_mul(2).and_then(|n| n.checked_add(4))
        };
        row.and_then(|n| n.checked_mul(shortlist))
            .and_then(|n| n.checked_add(base))
            .and_then(|n| n.checked_add(if fp8 { extra } else { 0 }))
            // pos, tree selector output, draft tokens and sampled selector I/O.
            .and_then(|n| n.checked_add((1 + 24 + self.block_size + self.sampled_layout().2) * 4))
            .ok_or_else(|| "DFlash2 device size overflow".into())
    }

    /// Hidden-state taps the drafter consumes per context token.
    pub fn num_taps(&self) -> usize {
        self.target_layer_ids.len()
    }

    /// Context KV rows kept per layer: the attention window, as a ring indexed by
    /// `position % ctx_ring_len` (the whole sequence when there is no window).
    pub fn ctx_ring_len(&self, max_seq_len: usize) -> usize {
        if self.sliding_window > 0 {
            self.sliding_window.min(max_seq_len.max(1))
        } else {
            max_seq_len
        }
    }
}

impl DFlash2Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let raw: RawDflash2Config = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", cfg_path.display()))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawDflash2Config) -> Result<Self, String> {
        let rope = raw.rope_parameters.as_ref();
        let rope_theta = rope.and_then(|r| r.rope_theta).or(raw.rope_theta)
            .ok_or("missing DFlash2 rope_theta")?;
        let sliding = raw.layer_types.len() == raw.num_hidden_layers
            && raw.layer_types.iter().all(|kind| kind == "sliding_attention")
            && rope.and_then(|r| r.rope_type.as_deref()).unwrap_or("default") == "default";
        Ok(Self {
            is_causal: raw.is_causal.unwrap_or(false),
            tap_mode: raw.dflash_config.tap_mode,
            bias_free_swiglu: raw.hidden_act.as_deref().unwrap_or("silu") == "silu"
                && !raw.attention_bias.unwrap_or(false),
            qwen_attention_supported: raw.is_causal == Some(false) && sliding,
            nemo_attention_supported: sliding
                && raw.architectures.as_ref().is_some_and(|a| a == &["DFlash2DraftModel"])
                && raw.model_type.as_deref() == Some("qwen3")
                && raw.use_sliding_window == Some(true)
                && raw.max_window_layers == Some(5)
                && raw.no_rope_layers.is_none_or(|v| v.is_empty())
                && raw.dflash_config.arch.as_deref() == Some("A"),
            conv_kernel_size: raw.dflash_config.conv_kernel_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta,
            sliding_window: raw.sliding_window,
            vocab_size: raw.vocab_size,
            block_size: raw.dflash_config.block_size,
            conv_group_size: raw.dflash_config.conv_group_size,
            final_logit_softcapping: raw.dflash_config.final_logit_softcapping,
            mask_token_id: raw.dflash_config.mask_token_id,
            selector_rank: raw.dflash_config.selector_rank,
            selector_top_k: raw.dflash_config.selector_top_k,
            target_layer_ids: raw.dflash_config.target_layer_ids,
        })
    }
}

#[derive(Clone, Copy)]
struct DenseMat {
    bf16: u64,
    fp8: Option<(u64, u64)>,
}

struct GpuDflash2Layer {
    input_layernorm: u64,
    post_attention_layernorm: u64,
    attn_base_kernel: u64,
    attn_kernel_proj: u64,
    mlp_base_kernel: u64,
    mlp_kernel_proj: u64,
    q_proj: DenseMat,
    k_proj: DenseMat,
    v_proj: DenseMat,
    o_proj: DenseMat,
    q_norm: u64,
    k_norm: u64,
    gate_proj: DenseMat,
    up_proj: DenseMat,
    down_proj: DenseMat,
}

pub struct Dflash2Snapshot {
    _arena: UnifiedArena,
    k_ctx_caches: Vec<u64>,
    v_ctx_caches: Vec<u64>,
}

struct Nvfp4Head {
    source: SpecTargetBf16HeadId,
    packed: DeviceBuffer,
    block_scales: DeviceBuffer,
    row_scales: DeviceBuffer,
}

impl Nvfp4Head {
    fn load(
        engine: &dyn SpecTargetEngine,
        kernels: &Dflash2Kernels,
        guard: &MemoryGuard,
        n: usize,
        k: usize,
    ) -> Result<Self, String> {
        if k == 0 || !k.is_multiple_of(16) {
            return Err(format!(
                "DFlash2 NVFP4 head requires K divisible by 16, got {k}"
            ));
        }
        let weights = n.checked_mul(k).ok_or("DFlash2 NVFP4 head size overflow")?;
        let sizes = [weights / 2, weights / 16, n * size_of::<f32>()];
        let bytes: usize = sizes
            .iter()
            .map(|n| n.next_multiple_of(DEFAULT_ARENA_ALIGN))
            .sum();
        // Keep the same memory-guard headroom check, but give each allocation a typed owner.
        // CUDA device allocations are aligned for the kernel inputs; each size was already
        // rounded to DEFAULT_ARENA_ALIGN above.
        let _ = guard
            .check_headroom(bytes as u64)
            .map_err(|e| e.to_string())?;
        let alloc = |size| DeviceBuffer::alloc(size).map_err(|e| e.to_string());
        let (packed, block_scales, row_scales) =
            (alloc(sizes[0])?, alloc(sizes[1])?, alloc(sizes[2])?);
        let target_head = engine.target_head();
        target_head.quantize_nvfp4(
            kernels,
            n,
            k,
            &packed,
            &block_scales,
            &row_scales,
        )?;
        crate::startup::diagnostic(
            || format!("DFlash2 drafter NVFP4 head allocated {bytes} device bytes"),
            |size| format!("DFlash2 drafter NVFP4 head allocated {}", size(bytes as u64)),
        );
        Ok(Self {
            source: target_head.bf16_id(),
            packed,
            block_scales,
            row_scales,
        })
    }
}

enum ShortlistHead {
    Nvfp4 {
        packed: DeviceBuffer,
        block_scales: DeviceBuffer,
        row_scales: DeviceBuffer,
    },
    Fp8 {
        weights: DeviceBuffer,
        scales: DeviceBuffer,
    },
    Bf16(DeviceBuffer),
}

struct GpuDraftShortlist {
    head: ShortlistHead,
    ids: DeviceBuffer,
    len: usize,
    // Opaque identity of the BF16 or FP8 target head used for this shortlist.
    source: SpecTargetHeadSourceId,
}

/// Shared only by lanes built together on the same primary CUDA context.
/// No writes after the loading stream finishes quantization.
pub(crate) struct DraftWeights {
    _base: UnifiedArena,
    _fp8: Option<UnifiedArena>,
    fc: DenseMat,
    hidden_norm: u64,
    final_norm: u64,
    layers: Vec<GpuDflash2Layer>,
    selector_hidden_proj: u64,
    pred_codebook: u64,
    succ_codebook: u64,
}

#[derive(Clone, Copy)]
enum DraftMode {
    Greedy,
    Sampled,
}

struct DraftGraphs<T> {
    greedy: [Option<T>; 17],
    sampled: [Option<T>; 17],
}

impl<T> DraftGraphs<T> {
    fn new() -> Self {
        Self {
            greedy: std::array::from_fn(|_| None),
            sampled: std::array::from_fn(|_| None),
        }
    }

    fn slots(&mut self, mode: DraftMode) -> &mut [Option<T>; 17] {
        match mode {
            DraftMode::Greedy => &mut self.greedy,
            DraftMode::Sampled => &mut self.sampled,
        }
    }
}

#[test]
fn draft_graph_modes_and_widths_are_independent() {
    let mut graphs = DraftGraphs::new();
    for blk in [2, 8, 16] {
        graphs.slots(DraftMode::Greedy)[blk] = Some(blk);
        assert!(graphs.slots(DraftMode::Sampled)[blk].is_none());
        graphs.slots(DraftMode::Sampled)[blk] = Some(blk + 20);
        assert_eq!(graphs.greedy[blk], Some(blk));
    }
    graphs = DraftGraphs::new();
    assert!(graphs.greedy.iter().chain(&graphs.sampled).all(Option::is_none));
}

pub struct DFlash2Engine {
    /// Where the decode loops leave each verified proposal for `bare xray`.
    pub tap: crate::xray::Tap,
    // Destroy executable graphs before releasing their modules and buffers.
    draft_graphs: DraftGraphs<CudaGraphExec>,
    /// Draft graphs ending in the tree selector (`draft_tree`), by block size.
    tree_draft_graphs: [Option<CudaGraphExec>; 9],
    pub cfg: DFlash2Config,
    active_block_size: usize,
    d2k: Dflash2Kernels,
    dk: DsparkKernels,
    _arena: UnifiedArena,
    weights: Arc<DraftWeights>,
    nvfp4_head: Option<Nvfp4Head>,
    shortlist: Option<GpuDraftShortlist>,
    valid_vocab_size: usize,
    /// Context KV rows per layer (ring slots; see `DFlash2Config::ctx_ring_len`).
    ctx_ring_len: usize,
    mask_embed: u64,
    k_ctx_caches: Vec<u64>,
    v_ctx_caches: Vec<u64>,
    pos_buf: DeviceBuffer,
    draft_toks_buf: DeviceBuffer,
    // Context commit scratch
    ctx_fc_out: u64,
    ctx_k: u64,
    ctx_v: u64,
    // Draft block scratch
    blk_hidden: u64,
    blk_residual: u64,
    blk_normed: u64,
    blk_delta_w: u64,
    blk_conv: u64,
    blk_q: u64,
    blk_k: u64,
    blk_v: u64,
    blk_attn_part_out: u64,
    blk_attn_part_m: u64,
    blk_attn_part_l: u64,
    blk_attn_out: u64,
    blk_o: u64,
    blk_gate: u64,
    blk_up: u64,
    blk_mlp: u64,
    // Selector scratch
    logits_f32: u64,
    h_proj_bf16: u64,
    topk_s1_vals: u64,
    topk_s1_ids: u64,
    topk_vals: u64,
    topk_ids: u64,
    sel_scores_f32: u64,
    // Tree selector output: i32 alt [8], alt successor [8]; f32 margin [8].
    tree_out_buf: DeviceBuffer,
    /// Sampled selector I/O: uniforms and penalty states in, sparse proposals out.
    sampled_io: DeviceBuffer,
}

fn upload_tensor_slabs(
    file: &File,
    file_offset: u64,
    tensor_bytes: usize,
    staging: &mut [u8],
    mut copy: impl FnMut(usize, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    for offset in (0..tensor_bytes).step_by(staging.len()) {
        let len = staging.len().min(tensor_bytes - offset);
        let slab = &mut staging[..len];
        file.read_exact_at(slab, file_offset + offset as u64)
            .map_err(|e| format!("read_at failed: {e}"))?;
        copy(offset, slab)?;
    }
    Ok(())
}

/// Target-owned stream, projections and activation conventions used by the shared drafter.
#[derive(Copy, Clone)]
pub(crate) enum DraftTarget<'a> {
    Spec(&'a dyn SpecTargetEngine),
    Qwen(
        &'a crate::qwen35::Qwen35Engine,
        &'a bare_cuda::kernels::InklingKernels,
    ),
}
impl<'a> DraftTarget<'a> {
    fn capacity(self) -> usize {
        match self {
            Self::Spec(e) => e.max_seq_len(),
            Self::Qwen(e, _) => crate::BareModelEngine::max_seq_len(e),
        }
    }
    fn stream(self) -> &'a bare_cuda::CudaStream {
        match self {
            Self::Spec(e) => e.stream(),
            Self::Qwen(e, _) => e.dflash_stream(),
        }
    }
    fn common_kernels(self) -> &'a bare_cuda::kernels::InklingKernels {
        match self {
            Self::Spec(e) => e.common_kernels(),
            Self::Qwen(_, k) => k,
        }
    }
    fn fp8_kernels(self) -> Option<&'a bare_cuda::fp8_kernels::Fp8DenseKernels> {
        match self {
            Self::Spec(e) => e.fp8_kernels(),
            Self::Qwen(..) => None,
        }
    }
}

fn linear_bf16_or_fp8(
    engine: DraftTarget<'_>,
    mat: DenseMat,
    x: u64,
    m: i32,
    k: i32,
    n: i32,
    out: u64,
) -> Result<(), String> {
    let stream = engine.stream();
    if let (Some((w_fp8, scales)), Some(fk)) = (mat.fp8, engine.fp8_kernels()) {
        fk.linear_fp8_batched_bf16(stream, x, w_fp8, scales, m, k, n, out)
            .map_err(|e| e.to_string())
    } else if matches!(engine, DraftTarget::Qwen(..)) && m == 8 && k % 512 == 0 && n % 16 == 0 {
        engine
            .common_kernels()
            .linear_bf16_mma_eight(stream, x, mat.bf16, k, n, out)
            .map_err(|e| e.to_string())
    } else {
        engine
            .common_kernels()
            .linear_bf16_batched(stream, x, mat.bf16, m, k, n, out)
            .map_err(|e| e.to_string())
    }
}

fn linear_ctx(
    engine: DraftTarget<'_>,
    mat: DenseMat,
    x: u64,
    m: i32,
    k: i32,
    n: i32,
    out: u64,
) -> Result<(), String> {
    if m <= 8 {
        linear_bf16_or_fp8(engine, mat, x, m, k, n, out)
    } else {
        engine
            .common_kernels()
            .linear_bf16_batched(engine.stream(), x, mat.bf16, m, k, n, out)
            .map_err(|e| e.to_string())
    }
}

impl DFlash2Engine {
    #[cfg(test)]
    pub(crate) fn shared_weight_bytes(&self) -> usize {
        self.weights._base.capacity_bytes()
            + self.weights._fp8.as_ref().map_or(0, UnifiedArena::capacity_bytes)
    }

    #[cfg(test)]
    pub(crate) fn resident_bytes_without_head(&self) -> usize {
        assert!(self.shortlist.is_none() && self.nvfp4_head.is_none());
        self._arena.capacity_bytes()
            + self.shared_weight_bytes()
            + self.pos_buf.len_bytes()
            + self.tree_out_buf.len_bytes()
            + self.sampled_io.len_bytes()
            + self.draft_toks_buf.len_bytes()
    }

    pub fn load(
        dir: &Path,
        engine: &dyn SpecTargetEngine,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_for_lane(dir, engine, guard, max_seq_len, &mut None)
    }

    /// Limit subsequent draft calls without resizing buffers or changing checkpoint geometry.
    /// The anchor counts as one row. Graphs are cached separately by actual block size.
    pub fn set_active_block_size(&mut self, size: usize) -> Result<(), String> {
        self.cfg.check_active_block_size(size)?;
        self.active_block_size = size;
        Ok(())
    }

    pub fn draft_len(&self) -> usize {
        self.active_block_size - 1
    }

    pub(crate) fn load_for_lane(
        dir: &Path,
        engine: &dyn SpecTargetEngine,
        guard: &MemoryGuard,
        max_seq_len: usize,
        shared: &mut Option<Arc<DraftWeights>>,
    ) -> Result<Self, String> {
        engine.ctx().set_current().map_err(|e| e.to_string())?;
        Self::load_target_for_lane(dir, DraftTarget::Spec(engine), guard, max_seq_len, shared)
    }

    pub(crate) fn load_target(
        dir: &Path,
        engine: DraftTarget<'_>,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_target_for_lane(dir, engine, guard, max_seq_len, &mut None)
    }

    fn load_target_for_lane(
        dir: &Path,
        engine: DraftTarget<'_>,
        guard: &MemoryGuard,
        max_seq_len: usize,
        shared: &mut Option<Arc<DraftWeights>>,
    ) -> Result<Self, String> {
        if max_seq_len != engine.capacity() {
            return Err(format!(
                "DFlash2 cache capacity {max_seq_len} must match target capacity {}",
                engine.capacity()
            ));
        }
        let cfg = DFlash2Config::from_dir(dir)?;
        if !(2..=16).contains(&cfg.block_size) {
            return Err(format!("DFlash2 block_size must be in 2..=16, got {}", cfg.block_size));
        }
        if cfg.selector_rank != 256 || !matches!(cfg.selector_top_k, 16 | 32) {
            return Err(format!(
                "DFlash2 expects selector_rank=256 and selector_top_k in [16,32], got {} and {}",
                cfg.selector_rank, cfg.selector_top_k
            ));
        }

        let d2k = Dflash2Kernels::load().map_err(|e| e.to_string())?;
        let dk = DsparkKernels::load().map_err(|e| e.to_string())?;
        let model_path = dir.join("model.safetensors");
        let archive = SafetensorsArchive::open(&model_path)?;

        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let blk = cfg.block_size;
        let valid_vocab_size = match engine {
            DraftTarget::Spec(e) => {
                if is_nemochonk_target(e.model_type(), &cfg) {
                    cfg.validate_nemochonk(&archive)?;
                    if e.vocab_size() != cfg.vocab_size {
                        return Err("NemoChonk target vocabulary mismatch".into());
                    }
                }
                e.vocab_size()
            }
            DraftTarget::Qwen(e, _) => {
                cfg.validate_qwen(&archive)?;
                crate::BareModelEngine::vocab_size(e)
            }
        };
        if valid_vocab_size > MAX_TOPK_VOCAB {
            return Err(format!(
                "DFlash2 selector covers at most {MAX_TOPK_VOCAB} vocabulary entries, target has {valid_vocab_size}"
            ));
        }
        if cfg.vocab_size < valid_vocab_size || cfg.vocab_size > i32::MAX as usize {
            return Err("DFlash2 codebook size incompatible with target vocabulary".into());
        }
        for cb in ["predecessor_codebook", "successor_codebook"] {
            let view = archive.get(&format!("candidate_selector.{cb}"))?;
            view.expect_dtype(crate::DType::BF16)?;
            view.expect_shape(&[cfg.vocab_size, 256])?;
        }
        let num_taps = cfg.num_taps();
        if let DraftTarget::Spec(engine) = engine {
            if num_taps == 0 || num_taps != engine.num_tap_layers() {
                return Err(format!(
                    "DFlash2 expects {num_taps} target layer taps, the target exports {}",
                    engine.num_tap_layers()
                ));
            }
            if engine.hidden_size() != h {
                return Err(format!("DFlash2 hidden_size {h} differs from the target's {}", engine.hidden_size()));
            }
        }
        let fc_shape = archive.get("fc.weight")?.meta.shape.clone();
        if fc_shape != [h, num_taps * h] {
            return Err(format!("DFlash2 fc.weight is {fc_shape:?}, expected [{h}, {}]", num_taps * h));
        }
        if !(1..=8).contains(&(cfg.num_attention_heads / cfg.num_key_value_heads.max(1))) || cfg.head_dim != 128 {
            return Err(format!(
                "DFlash2 attention needs head_dim 128 and 1..=8 query heads per KV head, got {} / {} / {}",
                cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }
        let ctx_ring_len = cfg.ctx_ring_len(max_seq_len);

        let (arena_bytes, total_fp8_bytes, kv_bytes) =
            cfg.arena_sizes(&archive, max_seq_len, valid_vocab_size)?;

        let weight_bytes = DFlash2Config::weight_bytes(&archive)?;
        let weights = if let Some(weights) = shared.as_ref() {
            Arc::clone(weights)
        } else {
            guard
                .check_headroom(weight_bytes as u64 + DFLASH_UPLOAD_SLAB_BYTES as u64)
                .map_err(|e| e.to_string())?;
            let mut arena =
                UnifiedArena::allocate_device(weight_bytes, guard).map_err(|e| e.to_string())?;
            let file = File::open(&model_path)
                .map_err(|e| format!("failed to open {}: {e}", model_path.display()))?;
            let mut stage = vec![0; DFLASH_UPLOAD_SLAB_BYTES];

            let mut load_tensor = |name: &str| -> Result<u64, String> {
                let view: TensorView<'_> = archive.get(name)?;
                let s = arena
                    .alloc_aligned(view.data.len(), DEFAULT_ARENA_ALIGN)
                    .map_err(|e| e.to_string())?;
                let off = archive.tensor_file_offset(&view);
                upload_tensor_slabs(&file, off, view.data.len(), &mut stage, |offset, slab| {
                    bare_cuda::copy_to_device_sync(s.device_ptr + offset as u64, slab)
                        .map_err(|e| format!("uploading {name}: {e}"))
                })?;
                Ok(s.device_ptr)
            };

            let fc_bf16 = load_tensor("fc.weight")?;
            let hidden_norm = load_tensor("hidden_norm.weight")?;
            let final_norm = load_tensor("norm.weight")?;
            let selector_hidden_proj = load_tensor("candidate_selector.hidden_projection.weight")?;
            let pred_codebook = load_tensor("candidate_selector.predecessor_codebook")?;
            let succ_codebook = load_tensor("candidate_selector.successor_codebook")?;

            let mut raw_layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                let p = format!("layers.{i}");
                raw_layers.push(GpuDflash2Layer {
                    input_layernorm: load_tensor(&format!("{p}.input_layernorm.weight"))?,
                    post_attention_layernorm: load_tensor(&format!(
                        "{p}.post_attention_layernorm.weight"
                    ))?,
                    attn_base_kernel: load_tensor(&format!("{p}.attention_conv.base_kernel"))?,
                    attn_kernel_proj: load_tensor(&format!(
                        "{p}.attention_conv.kernel_projection.weight"
                    ))?,
                    mlp_base_kernel: load_tensor(&format!("{p}.mlp_conv.base_kernel"))?,
                    mlp_kernel_proj: load_tensor(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
                    q_proj: DenseMat {
                        bf16: load_tensor(&format!("{p}.self_attn.q_proj.weight"))?,
                        fp8: None,
                    },
                    k_proj: DenseMat {
                        bf16: load_tensor(&format!("{p}.self_attn.k_proj.weight"))?,
                        fp8: None,
                    },
                    v_proj: DenseMat {
                        bf16: load_tensor(&format!("{p}.self_attn.v_proj.weight"))?,
                        fp8: None,
                    },
                    o_proj: DenseMat {
                        bf16: load_tensor(&format!("{p}.self_attn.o_proj.weight"))?,
                        fp8: None,
                    },
                    q_norm: load_tensor(&format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: load_tensor(&format!("{p}.self_attn.k_norm.weight"))?,
                    gate_proj: DenseMat {
                        bf16: load_tensor(&format!("{p}.mlp.gate_proj.weight"))?,
                        fp8: None,
                    },
                    up_proj: DenseMat {
                        bf16: load_tensor(&format!("{p}.mlp.up_proj.weight"))?,
                        fp8: None,
                    },
                    down_proj: DenseMat {
                        bf16: load_tensor(&format!("{p}.mlp.down_proj.weight"))?,
                        fp8: None,
                    },
                });
            }

            // Release upload staging before allocating FP8 weights or lane-local state.
            drop(stage);
            let mut fc = DenseMat {
                bf16: fc_bf16,
                fp8: None,
            };

            // Optional FP8 quantization of fc + 5-layer dense weights when --fp8-dense is active.
            let fp8_arena = if let Some(fk) = engine.fp8_kernels() {
                let fc_n = h;
                let fc_k = num_taps * h;
                let mut fa =
                    UnifiedArena::allocate_device(total_fp8_bytes, guard).map_err(|e| e.to_string())?;
                let stream = engine.stream();
                let mut quant = |w_bf16: u64, n: usize, k: usize| -> Result<(u64, u64), String> {
                    let w_fp8 = fa
                        .alloc_aligned(n * k, DEFAULT_ARENA_ALIGN)
                        .map_err(|e| e.to_string())?
                        .device_ptr;
                    let scales = fa
                        .alloc_aligned(n * 4, DEFAULT_ARENA_ALIGN)
                        .map_err(|e| e.to_string())?
                        .device_ptr;
                    fk.quantize_bf16_to_fp8_rowwise(stream, w_bf16, n as i32, k as i32, w_fp8, scales)
                        .map_err(|e| e.to_string())?;
                    Ok((w_fp8, scales))
                };
                fc.fp8 = Some(quant(fc.bf16, fc_n, fc_k)?);
                for l in &mut raw_layers {
                    l.q_proj.fp8 = Some(quant(l.q_proj.bf16, q_dim, h)?);
                    l.k_proj.fp8 = Some(quant(l.k_proj.bf16, kv_dim, h)?);
                    l.v_proj.fp8 = Some(quant(l.v_proj.bf16, kv_dim, h)?);
                    l.o_proj.fp8 = Some(quant(l.o_proj.bf16, h, q_dim)?);
                    l.gate_proj.fp8 = Some(quant(l.gate_proj.bf16, inter, h)?);
                    l.up_proj.fp8 = Some(quant(l.up_proj.bf16, inter, h)?);
                    l.down_proj.fp8 = Some(quant(l.down_proj.bf16, h, inter)?);
                }
                stream.synchronize().map_err(|e| e.to_string())?;
                Some(fa)
            } else {
                None
            };

            let weights = Arc::new(DraftWeights {
                _base: arena, _fp8: fp8_arena, fc, hidden_norm, final_norm,
                layers: raw_layers, selector_hidden_proj, pred_codebook, succ_codebook,
            });
            *shared = Some(Arc::clone(&weights));
            weights
        };
        let arena_bytes = arena_bytes - weight_bytes;
        let mut arena = UnifiedArena::allocate_device(arena_bytes, guard)
            .map_err(|e| e.to_string())?;

        let nvfp4_head = if let DraftTarget::Spec(engine) = engine {
            let has_distinct_bf16_unembed = engine.unembed_ptr() != 0
                && engine
                    .fp8_unembed()
                    .is_none_or(|(fp8_ptr, _)| fp8_ptr != engine.unembed_ptr());
            if engine.fp8_unembed().is_some()
                && has_distinct_bf16_unembed
                && std::env::var("BARE_DFLASH2_FP4_HEAD").as_deref() != Ok("0")
            {
                Some(Nvfp4Head::load(engine, &d2k, guard, valid_vocab_size, h)?)
            } else {
                None
            }
        } else {
            None
        };

        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };

        let mut k_ctx_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ctx_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_ctx_caches.push(alloc(ctx_ring_len * kv_dim * 2)?);
            v_ctx_caches.push(alloc(ctx_ring_len * kv_dim * 2)?);
        }

        let mask_embed = alloc(h * 2)?;
        let pos_buf = DeviceBuffer::alloc_managed(4).map_err(|e| e.to_string())?;
        let tree_out_buf = DeviceBuffer::alloc_managed(24 * 4).map_err(|e| e.to_string())?;
        let sampled_io = DeviceBuffer::alloc_managed(cfg.sampled_layout().2 * 4).map_err(|e| e.to_string())?;
        let mut draft_toks_buf = DeviceBuffer::alloc_managed(blk * 4).map_err(|e| e.to_string())?;
        unsafe {
            draft_toks_buf.as_host_slice_mut::<i32>()[0] = cfg.mask_token_id as i32;
        }
        // Precompute mask_embed with the target's input-embedding convention.
        match engine {
            DraftTarget::Spec(engine) => match engine.embed_norm_ptr() {
                Some((norm, eps)) => engine.common_kernels().embed_lookup(
                    engine.stream(),
                    engine.embed_ptr(),
                    norm,
                    draft_toks_buf.as_device_ptr(),
                    h as i32,
                    eps,
                    mask_embed,
                ),
                None => d2k.embed_gather(
                    engine.stream(),
                    mask_embed,
                    engine.embed_ptr(),
                    draft_toks_buf.as_device_ptr(),
                    1,
                    h as i32,
                ),
            },
            DraftTarget::Qwen(e, _) => e.dflash_embedding(cfg.mask_token_id, mask_embed),
        }
        .map_err(|e| e.to_string())?;
        engine.stream().synchronize().map_err(|e| e.to_string())?;
        crate::startup::diagnostic(
            || format!(
                "DFlash2 drafter arena {arena_bytes} device bytes (context KV ring {ctx_ring_len} rows x {} layers = {kv_bytes} bytes, {num_taps} taps)",
                cfg.num_hidden_layers
            ),
            |size| format!(
                "DFlash2 drafter arena {} (KV ring {ctx_ring_len} rows × {} layers, {}, {num_taps} taps)",
                size(arena_bytes as u64), cfg.num_hidden_layers, size(kv_bytes as u64)
            ),
        );

        let ctx_fc_out = alloc(CTX_PREFILL_BATCH * h * 2)?;
        let ctx_k = alloc(CTX_PREFILL_BATCH * kv_dim * 2)?;
        let ctx_v = alloc(CTX_PREFILL_BATCH * kv_dim * 2)?;

        let dw_dim = 2 * 2 * (h / cfg.conv_group_size);
        let blk_hidden = alloc(blk * h * 2)?;
        let blk_residual = alloc(blk * h * 2)?;
        let blk_normed = alloc(blk * h * 2)?;
        let blk_delta_w = alloc(blk * dw_dim * 2)?;
        let blk_conv = alloc(blk * h * 2)?;
        let blk_q = alloc(blk * q_dim * 2)?;
        let blk_k = alloc(blk * kv_dim * 2)?;
        let blk_v = alloc(blk * kv_dim * 2)?;
        const NUM_SPLITS: usize = 8;
        let blk_attn_part_out = alloc(blk * cfg.num_attention_heads * NUM_SPLITS * cfg.head_dim * 4)?;
        let blk_attn_part_m = alloc(blk * cfg.num_attention_heads * NUM_SPLITS * 4)?;
        let blk_attn_part_l = alloc(blk * cfg.num_attention_heads * NUM_SPLITS * 4)?;
        let blk_attn_out = alloc(blk * q_dim * 2)?;
        let blk_o = alloc(blk * h * 2)?;
        let blk_gate = alloc(blk * inter * 2)?;
        let blk_up = alloc(blk * inter * 2)?;
        let blk_mlp = alloc(blk * h * 2)?;

        let m_draft = blk - 1;
        let logits_f32 = alloc(m_draft * valid_vocab_size * 4)?;
        let h_proj_bf16 = alloc(m_draft * cfg.selector_rank * 2)?;
        let topk_s1_vals = alloc(m_draft * TOPK_CHUNKS * cfg.selector_top_k * 4)?;
        let topk_s1_ids = alloc(m_draft * TOPK_CHUNKS * cfg.selector_top_k * 4)?;
        let topk_vals = alloc(m_draft * cfg.selector_top_k * 4)?;
        let topk_ids = alloc(m_draft * cfg.selector_top_k * 4)?;
        let sel_scores_f32 = alloc(m_draft * cfg.selector_top_k * 4)?;

        Ok(Self {
            tap: Default::default(),
            active_block_size: blk,
            draft_graphs: DraftGraphs::new(),
            tree_draft_graphs: std::array::from_fn(|_| None),
            tree_out_buf,
            sampled_io,
            cfg,
            d2k,
            dk,
            _arena: arena,
            weights,
            nvfp4_head,
            shortlist: None,
            valid_vocab_size,
            ctx_ring_len,
            mask_embed,
            k_ctx_caches,
            v_ctx_caches,
            pos_buf,
            draft_toks_buf,
            ctx_fc_out,
            ctx_k,
            ctx_v,
            blk_hidden,
            blk_residual,
            blk_normed,
            blk_delta_w,
            blk_conv,
            blk_q,
            blk_k,
            blk_v,
            blk_attn_part_out,
            blk_attn_part_m,
            blk_attn_part_l,
            blk_attn_out,
            blk_o,
            blk_gate,
            blk_up,
            blk_mlp,
            logits_f32,
            h_proj_bf16,
            topk_s1_vals,
            topk_s1_ids,
            topk_vals,
            topk_ids,
            sel_scores_f32,
        })
    }

    /// Pack the target head on its stream. The shortlist is draft-only.
    pub fn attach_shortlist(
        &mut self,
        target: &dyn SpecTargetEngine,
        shortlist: &crate::qwen4_shortlist::DraftShortlist,
    ) -> Result<(), String> {
        self.attach_shortlist_ids(target, shortlist.token_ids())
    }

    /// Also supports explicitly listed IDs for reduced or synthetic vocabularies.
    pub fn attach_shortlist_ids(
        &mut self,
        target: &dyn SpecTargetEngine,
        token_ids: &[u32],
    ) -> Result<(), String> {
        if target.hidden_size() != self.cfg.hidden_size
            || target.vocab_size() != self.valid_vocab_size
        {
            return Err("shortlist target geometry differs from the drafter".into());
        }
        if token_ids.len() < self.cfg.selector_top_k
            || token_ids.windows(2).any(|pair| pair[0] >= pair[1])
            || token_ids
                .last()
                .is_none_or(|&id| id as usize >= self.valid_vocab_size)
        {
            return Err(
                "shortlist requires at least selector_top_k strictly ascending in-vocabulary IDs".into(),
            );
        }
        let len = token_ids.len();
        let target_head = target.target_head();
        let ids = target_head.upload_ids(token_ids)?;
        let gather = |source: SpecTargetHeadSource<'_>, width: usize| -> Result<DeviceBuffer, String> {
            target_head.gather_shortlist_rows(&self.d2k, &ids, source, len, width)
        };
        let h = self.cfg.hidden_size;
        let bf16_id = target_head.bf16_id();
        let (head, source) = if let Some(nvfp4) = self
            .nvfp4_head
            .as_ref()
            .filter(|_| (h / 2).is_multiple_of(4) && (h / 16).is_multiple_of(4))
        {
            if nvfp4.source != bf16_id {
                return Err("NVFP4 head was quantized from a different target head".into());
            }
            (
                ShortlistHead::Nvfp4 {
                    packed: gather(SpecTargetHeadSource::Device(&nvfp4.packed), h / 2)?,
                    block_scales: gather(
                        SpecTargetHeadSource::Device(&nvfp4.block_scales),
                        h / 16,
                    )?,
                    row_scales: gather(
                        SpecTargetHeadSource::Device(&nvfp4.row_scales),
                        size_of::<f32>(),
                    )?,
                },
                SpecTargetHeadSourceId::Bf16(bf16_id),
            )
        } else if target_head.fp8_available() {
            let fp8_id = target_head
                .fp8_id()
                .ok_or("shortlist target head is unavailable")?;
            (
                ShortlistHead::Fp8 {
                    weights: gather(SpecTargetHeadSource::Fp8Weights, h)?,
                    scales: gather(SpecTargetHeadSource::Fp8Scales, size_of::<f32>())?,
                },
                SpecTargetHeadSourceId::Fp8(fp8_id),
            )
        } else {
            (
                ShortlistHead::Bf16(gather(SpecTargetHeadSource::Bf16, h * 2)?),
                SpecTargetHeadSourceId::Bf16(bf16_id),
            )
        };
        self.clear_shortlist();
        self.shortlist = Some(GpuDraftShortlist {
            head,
            ids,
            len,
            source,
        });
        Ok(())
    }

    pub fn clear_shortlist(&mut self) {
        // Graphs contain the shortlist pointers and projection dimensions.
        self.draft_graphs = DraftGraphs::new();
        self.tree_draft_graphs.fill_with(|| None);
        self.shortlist = None;
    }

    /// Read the raw draft head logits for parity checks, alongside selected IDs.
    pub fn draft_block_with_logits(
        &mut self,
        target: &dyn SpecTargetEngine,
        anchor: u32,
        pos: usize,
        steps: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let tokens = self.draft_block(target, anchor, pos, steps)?;
        let width = self.shortlist.as_ref().map_or(self.valid_vocab_size, |head| head.len);
        let mut logits = vec![0.0f32; (tokens.len() - 1) * width];
        // SAFETY: f32 is plain data, and the synchronized draft has initialized these slots.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(logits.as_mut_ptr().cast::<u8>(), logits.len() * 4)
        };
        bare_cuda::copy_from_device_sync(bytes, self.logits_f32).map_err(|e| e.to_string())?;
        Ok((tokens, logits))
    }

    /// Mean elapsed CUDA time for replaying a warmed draft graph.
    pub fn benchmark_draft_step_ms(
        &mut self,
        target: &dyn SpecTargetEngine,
        anchor: u32,
        pos: usize,
        steps: usize,
        repeats: u32,
    ) -> Result<f32, String> {
        if repeats == 0 {
            return Err("draft benchmark requires at least one replay".into());
        }
        let block = steps.clamp(1, self.draft_len()) + 1;
        self.launch_draft_graph(DraftTarget::Spec(target), anchor, pos, block)?;
        let graph = self.draft_graphs.greedy[block].as_ref().ok_or("draft graph is unavailable")?;
        let stream = target.stream();
        let start = bare_cuda::CudaEvent::new().map_err(|e| e.to_string())?;
        let stop = bare_cuda::CudaEvent::new().map_err(|e| e.to_string())?;
        start.record(stream).map_err(|e| e.to_string())?;
        for _ in 0..repeats {
            graph.launch(stream).map_err(|e| e.to_string())?;
        }
        stop.record(stream).map_err(|e| e.to_string())?;
        stop.synchronize().map_err(|e| e.to_string())?;
        Ok(stop.elapsed_ms(&start).map_err(|e| e.to_string())? / repeats as f32)
    }

    fn ctx_row_bytes(&self) -> usize {
        self.cfg.num_key_value_heads * self.cfg.head_dim * 2
    }

    /// Context KV rows kept per layer (the ring size).
    pub fn ctx_ring_len(&self) -> usize {
        self.ctx_ring_len
    }

    pub fn ctx_snapshot_bytes(&self, engine: &dyn SpecTargetEngine) -> usize {
        let _ = engine;
        2 * self.k_ctx_caches.len() * (self.ctx_ring_len * self.ctx_row_bytes() + DEFAULT_ARENA_ALIGN)
    }

    pub fn alloc_ctx_snapshot(
        &self,
        engine: &dyn SpecTargetEngine,
        guard: &MemoryGuard,
    ) -> Result<Dflash2Snapshot, String> {
        let layer_bytes = self.ctx_ring_len * self.ctx_row_bytes();
        let n = self.k_ctx_caches.len();
        let mut arena = UnifiedArena::allocate_device(self.ctx_snapshot_bytes(engine), guard)
            .map_err(|e| e.to_string())?;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };
        let mut k = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            k.push(alloc(layer_bytes)?);
            v.push(alloc(layer_bytes)?);
        }
        Ok(Dflash2Snapshot {
            _arena: arena,
            k_ctx_caches: k,
            v_ctx_caches: v,
        })
    }

    /// Swaps the context KV of the first `rows` positions with `snap`. Position `p` lives
    /// in slot `p % ctx_ring_len`, so `rows` positions occupy the first
    /// `min(rows, ctx_ring_len)` slots.
    pub fn swap_ctx(
        &self,
        engine: &dyn SpecTargetEngine,
        snap: &mut Dflash2Snapshot,
        rows: usize,
    ) -> Result<(), String> {
        let ik = engine.common_kernels();
        let stream = engine.stream();
        let bytes = rows.min(self.ctx_ring_len) * self.ctx_row_bytes();
        for i in 0..self.k_ctx_caches.len() {
            ik.swap_bytes(stream, self.k_ctx_caches[i], snap.k_ctx_caches[i], bytes)
                .map_err(|e| e.to_string())?;
            ik.swap_bytes(stream, self.v_ctx_caches[i], snap.v_ctx_caches[i], bytes)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())
    }

    pub(crate) fn ssd_ctx_geom(&self) -> String {
        format!(
            "dflash2 layers={} row={} ring={}",
            self.k_ctx_caches.len(),
            self.ctx_row_bytes(),
            self.ctx_ring_len
        )
    }

    pub(crate) fn ssd_ctx_regions(&self, max_seq_len: usize, pos: usize) -> Vec<(u64, usize)> {
        let bytes = pos.min(max_seq_len).min(self.ctx_ring_len) * self.ctx_row_bytes();
        let mut r = Vec::with_capacity(2 * self.k_ctx_caches.len());
        for i in 0..self.k_ctx_caches.len() {
            r.push((self.k_ctx_caches[i], bytes));
            r.push((self.v_ctx_caches[i], bytes));
        }
        r
    }

    pub fn prewarm_draft_graphs(
        &mut self,
        engine: &dyn SpecTargetEngine,
        steps: impl IntoIterator<Item = usize>,
    ) -> Result<(), String> {
        if self.cfg.block_size <= 1 {
            return Ok(());
        }
        engine.ctx().set_current().map_err(|e| e.to_string())?;
        for k in steps {
            let blk = k.clamp(1, self.draft_len()) + 1;
            self.ensure_draft_graph(DraftTarget::Spec(engine), blk)?;
        }
        Ok(())
    }

    pub fn commit_context(
        &mut self,
        engine: &dyn SpecTargetEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        self.enqueue_context(engine, taps_bf16, start_pos, count)?;
        engine.stream().synchronize().map_err(|e| e.to_string())
    }

    /// Like [`Self::commit_context`], skipping complete `CTX_PREFILL_BATCH` tiles (or the
    /// entire chunk) strictly before `window_start` that would be overwritten in the
    /// sliding ring before decode starts. Keeping `skip` aligned to `CTX_PREFILL_BATCH`
    /// ensures every surviving ring slot is computed by the exact same batch width,
    /// pointer, and position as an unwindowed prefill.
    pub fn commit_context_from(
        &mut self,
        engine: &dyn SpecTargetEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
        window_start: usize,
    ) -> Result<(), String> {
        let raw_skip = window_start.saturating_sub(start_pos).min(count);
        if raw_skip == count {
            return Ok(());
        }
        let skip = (raw_skip / CTX_PREFILL_BATCH) * CTX_PREFILL_BATCH;
        let tap_offset = (skip * self.cfg.num_taps() * self.cfg.hidden_size * 2) as u64;
        self.commit_context(engine, taps_bf16 + tap_offset, start_pos + skip, count - skip)
    }

    pub(crate) fn enqueue_context(
        &self,
        engine: &dyn SpecTargetEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        self.enqueue_target_context(DraftTarget::Spec(engine), taps_bf16, start_pos, count)
    }

    pub(crate) fn enqueue_target_context(
        &self,
        engine: DraftTarget<'_>,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        let stream = engine.stream();
        let ik = engine.common_kernels();
        let qwen4 = matches!(engine, DraftTarget::Spec(e) if e.model_type() == "qwen4_moe");
        let rms = |rows, input, weights, width, eps, out| {
            if qwen4 {
                self.d2k.reference_rms(stream, rows, input, weights, width, eps, out)
            } else {
                ik.rms_norm_bf16(stream, rows, input, weights, width, eps, out)
            }
        };
        let num_taps = self.cfg.num_taps();
        let h = self.cfg.hidden_size as i32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let eps = self.cfg.rms_norm_eps;

        let mut done = 0usize;
        while done < count {
            let m_usize = (count - done).min(CTX_PREFILL_BATCH);
            let m = m_usize as i32;
            let m_u32 = m_usize as u32;
            let pos = start_pos + done;
            let taps_chunk = taps_bf16 + (done * num_taps * self.cfg.hidden_size * 2) as u64;

            linear_ctx(engine, self.weights.fc, taps_chunk, m, num_taps as i32 * h, h, self.ctx_fc_out)?;
            rms(
                m_u32,
                self.ctx_fc_out,
                self.weights.hidden_norm,
                h,
                eps,
                self.ctx_fc_out,
            )
            .map_err(|e| e.to_string())?;

            for (i, l) in self.weights.layers.iter().enumerate() {
                linear_ctx(engine, l.k_proj, self.ctx_fc_out, m, h, kv_dim, self.ctx_k)?;
                linear_ctx(engine, l.v_proj, self.ctx_fc_out, m, h, kv_dim, self.ctx_v)?;
                rms(
                    m_u32 * self.cfg.num_key_value_heads as u32,
                    self.ctx_k,
                    l.k_norm,
                    self.cfg.head_dim as i32,
                    eps,
                    self.ctx_k,
                )
                .map_err(|e| e.to_string())?;
                if qwen4 {
                    self.d2k.reference_rope(
                        stream, self.ctx_k, (0, pos as i32), m,
                        self.cfg.num_key_value_heads as i32, self.cfg.head_dim as i32,
                        self.cfg.rope_theta,
                    )
                } else {
                    self.dk.rope_neox(
                        stream, self.ctx_k, pos as i32, m,
                        self.cfg.num_key_value_heads as i32, self.cfg.head_dim as i32,
                        self.cfg.rope_theta,
                    )
                }.map_err(|e| e.to_string())?;
                self.d2k.write_context_kv(
                    stream,
                    self.ctx_k,
                    self.ctx_v,
                    self.k_ctx_caches[i],
                    self.v_ctx_caches[i],
                    pos as i32,
                    m,
                    kv_dim,
                    self.ctx_ring_len as i32,
                )
                .map_err(|e| e.to_string())?;
            }

            done += m_usize;
        }

        Ok(())
    }

    fn run_draft_block_backbone(
        &self,
        engine: DraftTarget<'_>,
        blk: usize,
    ) -> Result<(), String> {
        let stream = engine.stream();
        let ik = engine.common_kernels();
        let qwen4 = matches!(engine, DraftTarget::Spec(e) if e.model_type() == "qwen4_moe");
        let rms = |rows, input, weights, width, eps, out| {
            if qwen4 {
                self.d2k.reference_rms(stream, rows, input, weights, width, eps, out)
            } else {
                ik.rms_norm_bf16(stream, rows, input, weights, width, eps, out)
            }
        };
        let m = blk as i32;
        let m_u32 = blk as u32;
        let h = self.cfg.hidden_size as i32;
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as i32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let inter = self.cfg.intermediate_size as i32;
        let eps = self.cfg.rms_norm_eps;
        let group_size = self.cfg.conv_group_size as i32;
        let groups = (self.cfg.hidden_size / self.cfg.conv_group_size) as i32;
        let dw_dim = 2 * 2 * groups;
        let attn_scale = (self.cfg.head_dim as f32).powf(-0.5);
        let win = self.cfg.sliding_window as i32;

        if let DraftTarget::Spec(engine) = engine {
            // Anchor row. The normed lookup keeps the drafter's eps (historical numerics).
            match engine.embed_norm_ptr() {
                Some((norm, _)) => ik.embed_lookup(
                    stream,
                    engine.embed_ptr(),
                    norm,
                    self.draft_toks_buf.as_device_ptr(),
                    h,
                    eps,
                    self.blk_hidden,
                ),
                None => self.d2k.embed_gather(
                    stream,
                    self.blk_hidden,
                    engine.embed_ptr(),
                    self.draft_toks_buf.as_device_ptr(),
                    1,
                    h,
                ),
            }
            .map_err(|e| e.to_string())?;
        }
        for b in 1..blk {
            ik.copy_bf16(
                stream,
                self.mask_embed,
                self.blk_hidden + (b * self.cfg.hidden_size * 2) as u64,
                h,
            )
            .map_err(|e| e.to_string())?;
        }

        ik.copy_bf16(stream, self.blk_hidden, self.blk_residual, m * h)
            .map_err(|e| e.to_string())?;

        for (i, l) in self.weights.layers.iter().enumerate() {
            rms(
                m_u32,
                self.blk_residual,
                l.input_layernorm,
                h,
                eps,
                self.blk_normed,
            )
            .map_err(|e| e.to_string())?;

            ik.linear_bf16_batched(
                stream,
                self.blk_normed,
                l.attn_kernel_proj,
                m,
                h,
                dw_dim,
                self.blk_delta_w,
            )
            .map_err(|e| e.to_string())?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_normed,
                    l.attn_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    0,
                )
                .map_err(|e| e.to_string())?;

            linear_bf16_or_fp8(engine, l.q_proj, self.blk_conv, m, h, q_dim, self.blk_q)?;
            linear_bf16_or_fp8(engine, l.k_proj, self.blk_conv, m, h, kv_dim, self.blk_k)?;
            linear_bf16_or_fp8(engine, l.v_proj, self.blk_conv, m, h, kv_dim, self.blk_v)?;

            rms(
                m_u32 * self.cfg.num_attention_heads as u32,
                self.blk_q,
                l.q_norm,
                self.cfg.head_dim as i32,
                eps,
                self.blk_q,
            )
            .map_err(|e| e.to_string())?;
            rms(
                m_u32 * self.cfg.num_key_value_heads as u32,
                self.blk_k,
                l.k_norm,
                self.cfg.head_dim as i32,
                eps,
                self.blk_k,
            )
            .map_err(|e| e.to_string())?;

            let rope = |ptr, heads| {
                let position = self.pos_buf.as_device_ptr();
                let (dim, theta) = (self.cfg.head_dim as i32, self.cfg.rope_theta);
                if qwen4 {
                    self.d2k.reference_rope(stream, ptr, (position, 0), m, heads, dim, theta)
                } else {
                    self.d2k.rope_neox_posptr(stream, ptr, position, m, heads, dim, theta)
                }
            };
            rope(self.blk_q, self.cfg.num_attention_heads as i32).map_err(|e| e.to_string())?;
            rope(self.blk_k, self.cfg.num_key_value_heads as i32).map_err(|e| e.to_string())?;

            const NUM_SPLITS: i32 = 8;
            self.d2k
                .attn_flash_splitk_window_with_options(
                    stream,
                    self.blk_q,
                    self.k_ctx_caches[i],
                    self.v_ctx_caches[i],
                    self.blk_k,
                    self.blk_v,
                    self.pos_buf.as_device_ptr(),
                    m,
                    self.cfg.num_attention_heads as i32,
                    self.cfg.num_key_value_heads as i32,
                    win,
                    NUM_SPLITS,
                    attn_scale,
                    self.blk_attn_part_out,
                    self.blk_attn_part_m,
                    self.blk_attn_part_l,
                    self.ctx_ring_len as i32,
                    matches!(engine, DraftTarget::Qwen(..)),
                    self.cfg.is_causal,
                )
                .map_err(|e| e.to_string())?;
            self.dk
                .dspark_attn_splitk_reduce(
                    stream,
                    self.blk_attn_part_out,
                    self.blk_attn_part_m,
                    self.blk_attn_part_l,
                    self.cfg.num_attention_heads as i32,
                    m,
                    NUM_SPLITS,
                    self.blk_attn_out,
                )
                .map_err(|e| e.to_string())?;

            linear_bf16_or_fp8(engine, l.o_proj, self.blk_attn_out, m, q_dim, h, self.blk_o)?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_o,
                    l.attn_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    1,
                )
                .map_err(|e| e.to_string())?;
            ik.residual_add2(
                stream,
                self.blk_residual,
                self.blk_conv,
                m * h,
                self.blk_residual,
            )
            .map_err(|e| e.to_string())?;

            rms(
                m_u32,
                self.blk_residual,
                l.post_attention_layernorm,
                h,
                eps,
                self.blk_normed,
            )
            .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(
                stream,
                self.blk_normed,
                l.mlp_kernel_proj,
                m,
                h,
                dw_dim,
                self.blk_delta_w,
            )
            .map_err(|e| e.to_string())?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_normed,
                    l.mlp_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    0,
                )
                .map_err(|e| e.to_string())?;

            linear_bf16_or_fp8(engine, l.gate_proj, self.blk_conv, m, h, inter, self.blk_gate)?;
            linear_bf16_or_fp8(engine, l.up_proj, self.blk_conv, m, h, inter, self.blk_up)?;
            if qwen4 {
                self.d2k.reference_swiglu(stream, self.blk_gate, self.blk_up, m * inter)
            } else {
                self.dk.swiglu(stream, self.blk_gate, self.blk_up, m * inter, self.blk_gate)
            }.map_err(|e| e.to_string())?;
            linear_bf16_or_fp8(engine, l.down_proj, self.blk_gate, m, inter, h, self.blk_mlp)?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_mlp,
                    l.mlp_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    1,
                )
                .map_err(|e| e.to_string())?;
            ik.residual_add2(
                stream,
                self.blk_residual,
                self.blk_conv,
                m * h,
                self.blk_residual,
            )
            .map_err(|e| e.to_string())?;
        }

        rms(
            m_u32,
            self.blk_residual,
            self.weights.final_norm,
            h,
            eps,
            self.blk_normed,
        )
        .map_err(|e| e.to_string())?;

        // Project rows 1..blk-1 through the draft head and selector.
        let m_draft = (blk - 1) as i32;
        let h_draft = self.blk_normed + (self.cfg.hidden_size * 2) as u64;
        let vocab = self
            .shortlist
            .as_ref()
            .map_or(self.valid_vocab_size, |head| head.len) as i32;
        if let DraftTarget::Spec(engine) = engine {
            let nvfp4 = match self.shortlist.as_ref().map(|shortlist| &shortlist.head) {
                Some(ShortlistHead::Nvfp4 {
                    packed,
                    block_scales,
                    row_scales,
                }) => Some((
                    packed.as_device_ptr(),
                    block_scales.as_device_ptr(),
                    row_scales.as_device_ptr(),
                )),
                None => self.nvfp4_head.as_ref().map(|head| (
                    head.packed.as_device_ptr(),
                    head.block_scales.as_device_ptr(),
                    head.row_scales.as_device_ptr(),
                )),
                _ => None,
            };
            let fp8 = match self.shortlist.as_ref().map(|shortlist| &shortlist.head) {
                Some(ShortlistHead::Fp8 { weights, scales }) => {
                    Some((weights.as_device_ptr(), scales.as_device_ptr()))
                }
                None => engine
                    .fp8_unembed()
                    .filter(|_| engine.fp8_kernels().is_some()),
                _ => None,
            };
            if let Some((packed, block_scales, row_scales)) = nvfp4 {
                self.d2k
                    .linear_nvfp4_batched_f32(
                        stream,
                        h_draft,
                        packed,
                        block_scales,
                        row_scales,
                        m_draft,
                        h,
                        vocab,
                        self.logits_f32,
                    )
                    .map_err(|e| e.to_string())?;
            } else if let Some((weights, scales)) = fp8 {
                let fk = engine
                    .fp8_kernels()
                    .ok_or("shortlist requires FP8 dense kernels")?;
                fk.linear_fp8_batched_f32(
                    stream,
                    h_draft,
                    weights,
                    scales,
                    m_draft,
                    h,
                    vocab,
                    self.logits_f32,
                )
                .map_err(|e| e.to_string())?;
            } else {
                let weights = match self.shortlist.as_ref().map(|shortlist| &shortlist.head) {
                    Some(ShortlistHead::Bf16(weights)) => weights.as_device_ptr(),
                    _ => engine.unembed_ptr(),
                };
                ik.linear_f32_batched(stream, h_draft, weights, m_draft, h, vocab, self.logits_f32)
                    .map_err(|e| e.to_string())?;
            }

            if qwen4 && nvfp4.is_none() && fp8.is_none() {
                self.d2k
                    .round_head_logits(stream, self.logits_f32, m_draft * vocab)
                    .map_err(|e| e.to_string())?;
            }

        } else if let DraftTarget::Qwen(e, _) = engine {
            e.dflash_project_head(h_draft, m_draft as usize, self.logits_f32)?;
        }

        ik.linear_bf16_batched(
            stream,
            h_draft,
            self.weights.selector_hidden_proj,
            m_draft,
            h,
            self.cfg.selector_rank as i32,
            self.h_proj_bf16,
        )
        .map_err(|e| e.to_string())?;

        let topk = if self.cfg.selector_top_k == 32 {
            Dflash2Kernels::topk32
        } else {
            Dflash2Kernels::topk16
        };
        topk(
            &self.d2k,
            stream,
            self.topk_vals,
            self.topk_ids,
            self.topk_s1_vals,
            self.topk_s1_ids,
            self.logits_f32,
            m_draft,
            vocab,
            TOPK_CHUNKS as i32,
        )
        .map_err(|e| e.to_string())?;
        if let Some(head) = &self.shortlist {
            self.d2k.remap_shortlist_topk(
                stream, self.topk_ids, head.ids.as_device_ptr(), vocab, m_draft * self.cfg.selector_top_k as i32,
            ).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn check_shortlist_source(&self, engine: &dyn SpecTargetEngine) -> Result<(), String> {
        if let Some(head) = &self.shortlist {
            let target_head = engine.target_head();
            let current_source = match head.source {
                SpecTargetHeadSourceId::Bf16(_) => {
                    Some(SpecTargetHeadSourceId::Bf16(target_head.bf16_id()))
                }
                SpecTargetHeadSourceId::Fp8(_) => target_head
                    .fp8_id()
                    .map(SpecTargetHeadSourceId::Fp8),
            };
            if current_source != Some(head.source) {
                return Err("shortlist is attached to a different target head".into());
            }
        }
        Ok(())
    }

    fn ensure_draft_graph(&mut self, engine: DraftTarget<'_>, blk: usize) -> Result<(), String> {
        self.ensure_graph(engine, blk, DraftMode::Greedy)
    }

    fn ensure_graph(&mut self, engine: DraftTarget<'_>, blk: usize, mode: DraftMode) -> Result<(), String> {
        if let DraftTarget::Spec(e) = engine {
            self.check_shortlist_source(e)?;
        }
        if self.draft_graphs.slots(mode)[blk].is_some() {
            return Ok(());
        }
        let stream = engine.stream();
        let mut launch_error = None;
        let graph = CudaGraphExec::capture(stream, || {
            if let Err(err) = self.run_draft_block_backbone(engine, blk) {
                launch_error = Some(err);
                return Err(CudaError {
                    code: -1,
                    name: "CAPTURE_ABORT".into(),
                    message: "DFlash2 draft capture failed".into(),
                    op: "run_draft_block_backbone",
                });
            }
            // Sampled selection reads the anchor, projected hidden states and remapped
            // top-k IDs/values. It scores its own chain and never reads sel_scores_f32.
            if matches!(mode, DraftMode::Sampled) {
                return Ok(());
            }
            self.d2k.select_step_with_options(
                stream,
                self.draft_toks_buf.as_device_ptr(),
                self.sel_scores_f32,
                self.topk_ids,
                self.topk_vals,
                self.h_proj_bf16,
                self.weights.pred_codebook,
                self.weights.succ_codebook,
                self.cfg.final_logit_softcapping.unwrap_or(0.0),
                (blk - 1) as i32,
                self.valid_vocab_size as i32,
                self.cfg.selector_top_k,
            )
        }).map_err(|e| launch_error.unwrap_or_else(|| e.to_string()))?;
        self.draft_graphs.slots(mode)[blk] = Some(graph);
        Ok(())
    }

    fn launch_draft_graph(
        &mut self,
        engine: DraftTarget<'_>,
        anchor_tok: u32,
        start_pos: usize,
        blk: usize,
    ) -> Result<(), String> {
        if let DraftTarget::Qwen(e, _) = engine {
            e.dflash_embedding(anchor_tok, self.blk_hidden).map_err(|e| e.to_string())?;
        }
        self.ensure_draft_graph(engine, blk)?;
        // Only the preceding draft graph touches these buffers, and it was
        // synchronized before its tokens were read. Commits use value positions.
        unsafe {
            self.draft_toks_buf.as_host_slice_mut::<i32>()[0] = anchor_tok as i32;
            self.pos_buf.as_host_slice_mut::<i32>()[0] = start_pos as i32;
        }
        let stream = engine.stream();
        self.draft_graphs.greedy[blk].as_ref().unwrap().launch(stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())
    }

    pub fn draft_block(
        &mut self,
        engine: &dyn SpecTargetEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<Vec<u32>, String> {
        self.draft_target_block(
            DraftTarget::Spec(engine),
            anchor_tok,
            start_pos,
            draft_steps,
        )
    }
    pub(crate) fn draft_target_block(
        &mut self,
        engine: DraftTarget<'_>,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<Vec<u32>, String> {
        let k_steps = draft_steps.clamp(1, self.draft_len());
        let blk = k_steps + 1;
        self.launch_draft_graph(engine, anchor_tok, start_pos, blk)?;


        let mut out = Vec::with_capacity(blk);
        unsafe {
            let s = self.draft_toks_buf.as_host_slice::<i32>();
            for &tok in &s[..blk] {
                if tok as usize >= self.valid_vocab_size {
                    return Err("invalid DFlash2 selector result".into());
                }
                out.push(tok as u32);
            }
        }
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn test_candidates(&self) -> Vec<i32> {
        let mut bytes = vec![0; self.draft_len() * self.cfg.selector_top_k * 4];
        bare_cuda::copy_from_device_sync(&mut bytes, self.topk_ids).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    fn ensure_tree_draft_graph(&mut self, engine: &dyn SpecTargetEngine, blk: usize) -> Result<(), String> {
        self.check_shortlist_source(engine)?;
        if blk > 8 || self.cfg.selector_top_k != 16 {
            return Err("tree drafting requires block <= 8 and selector_top_k=16".into());
        }
        if self.tree_draft_graphs[blk].is_some() {
            return Ok(());
        }
        let stream = engine.stream();
        let mut launch_error = None;
        let graph = CudaGraphExec::capture(stream, || {
            if let Err(err) = self.run_draft_block_backbone(DraftTarget::Spec(engine), blk) {
                launch_error = Some(err);
                return Err(CudaError {
                    code: -1,
                    name: "CAPTURE_ABORT".into(),
                    message: "DFlash2 tree draft capture failed".into(),
                    op: "run_draft_block_backbone",
                });
            }
            self.d2k.select_step_tree(
                stream,
                self.draft_toks_buf.as_device_ptr(),
                self.sel_scores_f32,
                self.tree_out_buf.as_device_ptr(),
                self.topk_ids,
                self.topk_vals,
                self.h_proj_bf16,
                self.weights.pred_codebook,
                self.weights.succ_codebook,
                self.cfg.final_logit_softcapping.unwrap_or(0.0),
                (blk - 1) as i32,
                self.valid_vocab_size as i32,
            )
        })
        .map_err(|e| launch_error.unwrap_or_else(|| e.to_string()))?;
        self.tree_draft_graphs[blk] = Some(graph);
        Ok(())
    }

    /// Captures (without executing) the tree draft graphs for each draft length in `steps`.
    pub fn prewarm_tree_draft_graphs(
        &mut self,
        engine: &dyn SpecTargetEngine,
        steps: impl IntoIterator<Item = usize>,
    ) -> Result<(), String> {
        for k in steps {
            let blk = k.clamp(1, self.draft_len()) + 1;
            self.ensure_tree_draft_graph(engine, blk)?;
        }
        Ok(())
    }

    /// Greedy draft block (the same tokens as `draft_block`) plus, per draft step, the
    /// selector's runner-up token, the runner-up's greedy successor and the top-1 / top-2
    /// score margin, at no extra backbone cost.
    pub fn draft_tree(
        &mut self,
        engine: &dyn SpecTargetEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<DraftTree, String> {
        let k_steps = draft_steps.clamp(1, self.draft_len());
        let blk = k_steps + 1;
        self.ensure_tree_draft_graph(engine, blk)?;
        unsafe {
            self.draft_toks_buf.as_host_slice_mut::<i32>()[0] = anchor_tok as i32;
            self.pos_buf.as_host_slice_mut::<i32>()[0] = start_pos as i32;
        }
        let stream = engine.stream();
        self.tree_draft_graphs[blk].as_ref().unwrap().launch(stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        unsafe {
            let toks = self.draft_toks_buf.as_host_slice::<i32>();
            let out = self.tree_out_buf.as_host_slice::<i32>();
            let margins = self.tree_out_buf.as_host_slice::<f32>();
            if toks[..blk].iter().any(|&t| t as usize >= self.valid_vocab_size) {
                return Err("invalid DFlash2 tree selector result".into());
            }
            Ok(DraftTree {
                chain: toks[..blk].iter().map(|&t| t as u32).collect(),
                alt: out[..k_steps].iter().map(|&t| t as u32).collect(),
                alt_next: out[8..8 + k_steps].iter().map(|&t| (t >= 0).then_some(t as u32)).collect(),
                margin: margins[16..16 + k_steps].to_vec(),
            })
        }
    }

    /// [`Self::draft_block_sampled_sparse`] without penalty history, with each proposal
    /// expanded to a dense vector over the drafter vocabulary (legacy callers).
    pub fn draft_block_sampled(
        &mut self,
        engine: &dyn SpecTargetEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let (tokens, q) = self.draft_block_sampled_candidates(
            engine,
            anchor_tok,
            start_pos,
            draft_steps,
            sampling,
            &TokenHistory::default(),
            rng,
        )?;
        let n = self.valid_vocab_size;
        Ok((tokens, q.iter().map(|pairs| {
            let mut row = vec![0.0; n];
            for &(id, p) in pairs {
                row[id as usize] += p;
            }
            row
        }).collect()))
    }

    /// Sampled draft block with sparse proposals. Step `s` scores its selector
    /// candidates conditioned on the token sampled at step `s - 1` (the anchor at `s = 0`)
    /// and folds the target's penalties (`history` plus the block's own earlier samples),
    /// `top_k`, temperature and `top_p` into its proposal `q`, so `q` tracks the
    /// target `p` closely. Any normalized `q` keeps speculative rejection sampling exact.
    /// Returns the block (anchor first) and one proposal per draft token.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_sampled_sparse(
        &mut self,
        engine: &dyn SpecTargetEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &SamplingParams,
        history: &TokenHistory,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<SparseProposal>), String> {
        self.sample_rows(engine, anchor_tok, start_pos, draft_steps, sampling, history, rng, sparse_row)
    }

    /// Compact full-width proposal rows for selectors wider than SparseProposal's capacity.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft_block_sampled_candidates(
        &mut self,
        engine: &dyn SpecTargetEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &SamplingParams,
        history: &TokenHistory,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), String> {
        self.sample_rows(engine, anchor_tok, start_pos, draft_steps, sampling, history, rng,
            |ids, q, vocab| Ok(ids.iter().zip(q)
                .filter(|&(&id, &p)| (id as usize) < vocab && p > 0.0)
                .map(|(&id, &p)| (id as u32, p)).collect()))
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_rows<T>(
        &mut self,
        engine: &dyn SpecTargetEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &SamplingParams,
        history: &TokenHistory,
        rng: &mut Rng,
        row: impl Fn(&[i32], &[f32], usize) -> Result<T, String>,
    ) -> Result<(Vec<u32>, Vec<T>), String> {
        let k_steps = draft_steps.clamp(1, self.draft_len());
        let width = self.cfg.selector_top_k;
        let (flags_offset, q_offset, _) = self.cfg.sampled_layout();
        let blk = k_steps + 1;
        self.ensure_graph(DraftTarget::Spec(engine), blk, DraftMode::Sampled)?;
        // The previous draft was synchronized before its outputs were read.
        unsafe {
            self.draft_toks_buf.as_host_slice_mut::<i32>()[0] = anchor_tok as i32;
            self.pos_buf.as_host_slice_mut::<i32>()[0] = start_pos as i32;
            let io = self.sampled_io.as_host_slice_mut::<f32>();
            for u in &mut io[..k_steps] {
                *u = rng.next_f32();
            }
            io[flags_offset..flags_offset + k_steps * width].fill(0.0);
        }
        let stream = engine.stream();
        self.draft_graphs.sampled[blk].as_ref().unwrap().launch(stream).map_err(|e| e.to_string())?;
        let mut ids = [0i32; 15 * 32];
        let ids = &mut ids[..k_steps * width];
        let read_ids = |ids: &mut [i32]| {
            stream.synchronize().map_err(|e| e.to_string())?;
            // SAFETY: i32 is plain data and the synchronized draft initialized these slots.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr().cast::<u8>(), ids.len() * 4) };
            bare_cuda::copy_from_device_sync(bytes, self.topk_ids).map_err(|e| e.to_string())
        };
        let penalties = sampling.has_penalties() && history.is_enabled();
        if penalties {
            read_ids(ids)?;
            unsafe {
                let flags = &mut self.sampled_io.as_host_slice_mut::<f32>()[flags_offset..];
                for (slot, &id) in flags.iter_mut().zip(ids.iter()) {
                    *slot = f32::from_bits(u32::from(history.state(id as u32)));
                }
            }
        }
        let params = SampledSelectParams {
            temperature: sampling.draft_proposal_temperature(),
            top_p: sampling.top_p,
            top_k: sampling.top_k.min(width) as i32,
            presence: sampling.presence_penalty,
            repetition: sampling.repetition_penalty,
            vocab: self.valid_vocab_size as i32,
            codebook_rows: self.cfg.vocab_size as i32,
        };
        self.d2k
            .select_step_sampled_with_options(
                stream,
                self.draft_toks_buf.as_device_ptr(),
                self.sampled_io.as_device_ptr(),
                self.topk_ids,
                self.topk_vals,
                self.h_proj_bf16,
                self.weights.pred_codebook,
                self.weights.succ_codebook,
                self.cfg.final_logit_softcapping.unwrap_or(0.0),
                k_steps as i32,
                params,
                width,
                flags_offset == 16,
            )
            .map_err(|e| e.to_string())?;
        if penalties {
            stream.synchronize().map_err(|e| e.to_string())?;
        } else {
            read_ids(ids)?;
        }
        let (tokens, proposals) = unsafe {
            let toks = self.draft_toks_buf.as_host_slice::<i32>();
            if toks[..blk].iter().any(|&t| t as usize >= self.valid_vocab_size) {
                return Err("invalid DFlash2 sampled selector result".into());
            }
            let q = &self.sampled_io.as_host_slice::<f32>()[q_offset..];
            let rows = ids.chunks_exact(width).zip(q.chunks_exact(width))
                .map(|(ids, probs)| row(ids, probs, self.valid_vocab_size))
                .collect::<Result<Vec<_>, _>>()?;
            (toks[..blk].iter().map(|&id| id as u32).collect(), rows)
        };
        Ok((tokens, proposals))
    }
}

fn sparse_row(ids: &[i32], q: &[f32], vocab: usize) -> Result<SparseProposal, String> {
    let mut proposal = SparseProposal::default();
    for (&id, &prob) in ids.iter().zip(q) {
        if (id as usize) < vocab && !proposal.push(id as u32, prob) {
            return Err("proposal exceeds SparseProposal capacity, use draft_block_sampled_candidates".into());
        }
    }
    Ok(proposal)
}

#[test]
fn sampled_selector_outputs_become_exact_sparse_proposals() {
    use crate::sampling::{sample_residual, TargetProbs};
    let vocab = 50usize;
    let toks = [7i32, 3, 44];
    let mut ids = [0i32; 2 * TOP_K];
    let mut q = [0.0f32; 2 * TOP_K];
    for j in 0..TOP_K {
        ids[j] = j as i32 * 3; // 48 is the last in-vocabulary id
        ids[TOP_K + j] = 40 + j as i32; // 50.. are padding rows
        q[j] = if j < 4 { 0.25 } else { 0.0 };
        q[TOP_K + j] = if j % 2 == 0 { 1.0 / 8.0 } else { 0.0 };
    }
    q[TOP_K + 14] = 0.125; // padding id 54 carries mass that must be dropped
    let tokens: Vec<_> = toks.iter().map(|&t| t as u32).collect();
    let proposals: Vec<_> = ids.as_chunks::<TOP_K>().0.iter().zip(q.as_chunks::<TOP_K>().0)
        .map(|(ids, q)| sparse_row(ids, q, vocab).unwrap()).collect();
    assert_eq!(tokens, [7, 3, 44]);
    assert_eq!(proposals.len(), 2);
    assert_eq!(proposals[0].iter().collect::<Vec<_>>(), [(0, 0.25), (3, 0.25), (6, 0.25), (9, 0.25)]);
    assert_eq!(proposals[1].len(), 5);
    assert_eq!(proposals[1].prob_of(54), 0.0);
    assert_eq!(proposals[1].prob_of(44), 0.125);
    // The sparse proposal verifies exactly like its dense expansion (legacy API).
    let p: Vec<f32> = (0..vocab).map(|i| if i % 4 == 0 { 1.0 / 13.0 } else { 0.0 }).collect();
    for (seed, proposal) in proposals.iter().enumerate() {
        let dense = proposal.to_dense(vocab);
        for round in 0..16u64 {
            let mut a = Rng::from_seed(Some(seed as u64 * 97 + round + 1));
            let mut b = a.clone();
            assert_eq!(TargetProbs::Dense(&p).sample_residual(proposal, &mut a), sample_residual(&p, &dense, &mut b));
        }
    }
}

#[test]
fn dflash2_draft_temp_scale_env_and_proposal_temperature() {
    use crate::sampling::{
        configured_draft_temp_scale, draft_temp_scale_test_lock, parse_draft_temp_scale,
        validate_draft_temp_scale_env, DraftTempScaleEnvGuard, SamplingParams, DEFAULT_DRAFT_TEMP_SCALE,
        DRAFT_TEMP_SCALE_ENV,
    };

    assert_eq!(parse_draft_temp_scale("0.85").unwrap(), 0.85);
    assert_eq!(parse_draft_temp_scale("2.0").unwrap(), 2.0);
    for bad in ["0.0", "-0.5", "2.01", "NaN", "inf", ""] {
        assert!(parse_draft_temp_scale(bad).is_err(), "expected parse error for {bad:?}");
    }

    let _lock = draft_temp_scale_test_lock();
    {
        let _env = DraftTempScaleEnvGuard::set(None);
        assert_eq!(validate_draft_temp_scale_env().unwrap(), None);
        assert_eq!(configured_draft_temp_scale(false), DEFAULT_DRAFT_TEMP_SCALE);
        assert_eq!(configured_draft_temp_scale(true), 1.0);
        let unseeded = SamplingParams { temperature: 1.0, seed: None, ..Default::default() };
        assert!((unseeded.draft_proposal_temperature() - 0.85).abs() < 1e-6);
        let seeded = SamplingParams { temperature: 1.0, seed: Some(42), ..Default::default() };
        assert_eq!(seeded.draft_proposal_temperature(), 1.0);
        let greedy = SamplingParams { temperature: 0.0, seed: None, ..Default::default() };
        assert_eq!(greedy.draft_proposal_temperature(), 0.0);
    }
    {
        let _env = DraftTempScaleEnvGuard::set(Some(""));
        assert_eq!(validate_draft_temp_scale_env().unwrap(), None);
    }
    for bad in ["0.0", "-1", "2.01", "NaN", "inf"] {
        let _env = DraftTempScaleEnvGuard::set(Some(bad));
        assert!(validate_draft_temp_scale_env().is_err(), "{DRAFT_TEMP_SCALE_ENV}={bad}");
    }
}

#[test]
fn dflash2_cooled_draft_rejection_sampling_is_lossless() {
    use crate::sampling::{assert_cooled_draft_rejection_exactness, draft_temp_scale_test_lock};
    let _lock = draft_temp_scale_test_lock();
    assert_cooled_draft_rejection_exactness("dflash2");
}

pub enum SpecSnapshot {
    Dspark(crate::dspark::DsparkSnapshot),
    Dflash2(Dflash2Snapshot),
}

pub enum SpecDrafter {
    Dspark(Box<crate::dspark::DsparkEngine>),
    Dflash2(Box<DFlash2Engine>),
}

impl SpecDrafter {
    pub fn tap(&self) -> &crate::xray::Tap {
        match self {
            Self::Dspark(d) => &d.tap,
            Self::Dflash2(d) => &d.tap,
        }
    }

    /// Leaves every verified proposal in `tap`.
    pub fn set_xray(&mut self, tap: crate::xray::Tap) {
        match self {
            Self::Dspark(d) => d.tap = tap,
            Self::Dflash2(d) => d.tap = tap,
        }
    }

    /// Reports the rows that the next target pass verifies. Row 0 is the anchor.
    pub(crate) fn propose_xray(&self, ids: &[u32], parents: Option<&[i32]>, from_lookup: bool) {
        use crate::xray::{Proposal, Source};
        let source = match self {
            _ if from_lookup => Source::Lookup,
            Self::Dspark(_) => Source::Dspark,
            Self::Dflash2(_) => Source::Dflash2,
        };
        self.tap().publish(|| Proposal::rows(ids, parents, |_| source));
    }

    /// `propose_xray`, then lets an unstructured callback show the draft before the verdict.
    /// It gets an empty slice, and only while someone watches.
    pub(crate) fn show_xray(
        &self,
        ids: &[u32],
        parents: Option<&[i32]>,
        from_lookup: bool,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    ) {
        self.propose_xray(ids, parents, from_lookup);
        if self.tap().active() {
            on_tokens(&[]);
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Dspark(_) => "dspark",
            Self::Dflash2(_) => "dflash2",
        }
    }

    pub fn attach_shortlist(
        &mut self,
        engine: &InklingEngine,
        shortlist: &crate::qwen4_shortlist::DraftShortlist,
    ) -> Result<(), String> {
        self.attach_shortlist_ids(engine, shortlist.token_ids())
    }

    pub fn attach_shortlist_ids(
        &mut self,
        engine: &InklingEngine,
        token_ids: &[u32],
    ) -> Result<(), String> {
        if let Self::Dflash2(draft) = self {
            draft.attach_shortlist_ids(engine, token_ids)?;
        }
        Ok(())
    }

    pub fn clear_shortlist(&mut self) {
        if let Self::Dflash2(draft) = self {
            draft.clear_shortlist();
        }
    }

    pub(crate) fn prewarm_sampled_graphs(
        &mut self,
        engine: &InklingEngine,
        steps: impl IntoIterator<Item = usize>,
    ) -> Result<(), String> {
        if let Self::Dflash2(d) = self {
            for k in steps {
                let blk = k.clamp(1, d.draft_len()) + 1;
                d.ensure_graph(DraftTarget::Spec(engine), blk, DraftMode::Sampled)?;
            }
        }
        Ok(())
    }

    pub(crate) fn prewarm_draft_graphs(
        &mut self,
        engine: &InklingEngine,
        steps: impl IntoIterator<Item = usize>,
    ) -> Result<(), String> {
        if let Self::Dflash2(d) = self {
            for k in steps {
                let blk = k.clamp(1, d.draft_len()) + 1;
                d.ensure_draft_graph(DraftTarget::Spec(engine), blk)?;
            }
        }
        Ok(())
    }

    pub(crate) fn commit_decode_context(
        &mut self,
        engine: &InklingEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
        final_step: bool,
    ) -> Result<(), String> {
        match self {
            Self::Dspark(d) => d.commit_context(engine, taps_bf16, start_pos, count),
            Self::Dflash2(d) if final_step => d.commit_context(engine, taps_bf16, start_pos, count),
            Self::Dflash2(d) => d.enqueue_context(engine, taps_bf16, start_pos, count),
        }
    }

    pub fn commit_context(
        &mut self,
        engine: &InklingEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        match self {
            Self::Dspark(d) => d.commit_context(engine, taps_bf16, start_pos, count),
            Self::Dflash2(d) => d.commit_context(engine, taps_bf16, start_pos, count),
        }
    }

    pub fn draft_block(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<Vec<u32>, String> {
        match self {
            Self::Dspark(d) => d.draft_block(engine, anchor_tok, start_pos, draft_steps),
            Self::Dflash2(d) => d.draft_block(engine, anchor_tok, start_pos, draft_steps),
        }
    }

    /// Greedy draft block with tree-drafting side information (DFlash2 only).
    pub fn draft_tree(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<DraftTree, String> {
        match self {
            Self::Dspark(_) => Err(String::from("tree drafting needs the DFlash2 drafter")),
            Self::Dflash2(d) => d.draft_tree(engine, anchor_tok, start_pos, draft_steps),
        }
    }

    pub fn draft_block_sampled(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        match self {
            Self::Dspark(d) => {
                d.draft_block_sampled(engine, anchor_tok, start_pos, draft_steps, sampling, rng)
            }
            Self::Dflash2(d) => {
                d.draft_block_sampled(engine, anchor_tok, start_pos, draft_steps, sampling, rng)
            }
        }
    }

    pub fn ctx_snapshot_bytes(&self, engine: &InklingEngine) -> usize {
        match self {
            Self::Dspark(d) => d.ctx_snapshot_bytes(engine),
            Self::Dflash2(d) => d.ctx_snapshot_bytes(engine),
        }
    }

    pub fn alloc_ctx_snapshot(
        &self,
        engine: &InklingEngine,
        guard: &MemoryGuard,
    ) -> Result<SpecSnapshot, String> {
        match self {
            Self::Dspark(d) => d.alloc_ctx_snapshot(engine, guard).map(SpecSnapshot::Dspark),
            Self::Dflash2(d) => d.alloc_ctx_snapshot(engine, guard).map(SpecSnapshot::Dflash2),
        }
    }

    pub fn swap_ctx(
        &self,
        engine: &InklingEngine,
        snap: &mut SpecSnapshot,
        rows: usize,
    ) -> Result<(), String> {
        match (self, snap) {
            (Self::Dspark(d), SpecSnapshot::Dspark(s)) => d.swap_ctx(engine, s, rows),
            (Self::Dflash2(d), SpecSnapshot::Dflash2(s)) => d.swap_ctx(engine, s, rows),
            _ => Err(String::from("mismatched drafter and snapshot types")),
        }
    }

    pub(crate) fn ssd_ctx_geom(&self) -> String {
        match self {
            Self::Dspark(d) => d.ssd_ctx_geom(),
            Self::Dflash2(d) => d.ssd_ctx_geom(),
        }
    }

    pub(crate) fn ssd_ctx_regions(&self, max_seq_len: usize, pos: usize) -> Vec<(u64, usize)> {
        match self {
            Self::Dspark(d) => d.ssd_ctx_regions(max_seq_len, pos),
            Self::Dflash2(d) => d.ssd_ctx_regions(max_seq_len, pos),
        }
    }
}

/// One DFlash2 draft block with tree-drafting side information (see `draft_tree`).
#[derive(Debug, Clone)]
pub struct DraftTree {
    /// Anchor followed by the greedy draft tokens (`draft_steps + 1` entries).
    pub chain: Vec<u32>,
    /// Per draft step: the selector's runner-up token.
    pub alt: Vec<u32>,
    /// Per draft step: greedy successor of `alt` at the next step (None for the last step).
    pub alt_next: Vec<Option<u32>>,
    /// Per draft step: top-1 minus top-2 selector score.
    pub margin: Vec<f32>,
}

/// How `generate_speculative_tree_greedy` shapes each verify block.
#[derive(Debug, Clone, Copy)]
pub struct TreeDraftPolicy {
    /// Fork at the earliest draft step whose top-1 / top-2 margin is below this.
    pub margin_threshold: f32,
    /// Alternate-branch tokens (0 = plain chain, 1 = runner-up, 2 = runner-up + successor).
    pub branch_len: usize,
    /// Verify-block node budget (<= 8).
    pub max_nodes: usize,
    /// Shorten the chain to make room for the branch only while the recent draft
    /// acceptance rate is below this; otherwise (a draft that is nearly always right, e.g.
    /// copying) the branch shrinks or is dropped when the full chain fills the budget.
    pub truncate_below_accept: f64,
}

impl Default for TreeDraftPolicy {
    fn default() -> Self {
        Self { margin_threshold: 2.0, branch_len: 2, max_nodes: 8, truncate_below_accept: 0.98 }
    }
}

impl TreeDraftPolicy {
    /// Default policy overridden by `BARE_TREE_MARGIN`, `BARE_TREE_BRANCH`, `BARE_TREE_NODES`.
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Some(v) = std::env::var("BARE_TREE_MARGIN").ok().and_then(|v| v.parse().ok()) {
            p.margin_threshold = v;
        }
        if let Some(v) = std::env::var("BARE_TREE_BRANCH").ok().and_then(|v| v.parse().ok()) {
            p.branch_len = v;
        }
        if let Some(v) = std::env::var("BARE_TREE_NODES").ok().and_then(|v| v.parse().ok()) {
            p.max_nodes = v;
        }
        if let Some(v) = std::env::var("BARE_TREE_TRUNC_ACCEPT").ok().and_then(|v| v.parse().ok()) {
            p.truncate_below_accept = v;
        }
        p.max_nodes = p.max_nodes.clamp(2, 8);
        p.branch_len = p.branch_len.min(2);
        p
    }

    /// Token tree for a draft block: the chain, plus (when some step is uncertain) the
    /// runner-up branch forking at the earliest such step. `recent_accept` is the recent
    /// draft acceptance rate (0..=1). Returns `(tokens, parents)`.
    pub fn build(&self, d: &DraftTree, recent_accept: f64) -> (Vec<u32>, Vec<i32>) {
        let k = d.chain.len() - 1;
        let chain = |n: usize| -> (Vec<u32>, Vec<i32>) {
            (d.chain[..=n].to_vec(), (0..=n as i32).map(|j| j - 1).collect())
        };
        let fork = if self.branch_len == 0 || k < 5 || (recent_accept > 0.0 && recent_accept < 0.40) {
            None
        } else {
            (0..k).find(|&b| d.margin[b] < self.margin_threshold)
        };
        let Some(b) = fork else {
            return chain(k.min(self.max_nodes - 1));
        };
        let truncate = recent_accept < self.truncate_below_accept;
        let room = self.max_nodes.saturating_sub(k + 1);
        if !truncate && room == 0 {
            return chain(k.min(self.max_nodes - 1));
        }
        let mut with_next = self.branch_len >= 2 && d.alt_next[b].is_some();
        if !truncate && room < 2 {
            with_next = false;
        }
        let branch = 1 + with_next as usize;
        let keep = k.min(self.max_nodes - 1 - branch);
        if b >= keep {
            return chain(k.min(self.max_nodes - 1));
        }
        let (mut toks, mut parents) = chain(keep);
        toks.push(d.alt[b]);
        parents.push(b as i32);
        if with_next {
            toks.push(d.alt_next[b].unwrap());
            parents.push(toks.len() as i32 - 2);
        }
        (toks, parents)
    }
}

/// Tree-specific counters of `generate_speculative_tree_greedy`.
#[derive(Debug, Clone, Default)]
pub struct TreeGenStats {
    /// Verify steps that carried an alternate branch.
    pub tree_steps: usize,
    /// Steps whose accepted path went through the alternate branch.
    pub branch_hits: usize,
    /// Mean verify-block node count.
    pub mean_nodes: f64,
}

impl TreeDraftPolicy {
    pub(crate) fn build_capped(&self, draft: &DraftTree, recent: f64, rows: usize) -> (Vec<u32>, Vec<i32>) {
        // Forks can add nodes beyond K+1. Parents precede children, so
        // dropping trailing nodes leaves all retained parent indices valid.
        let (mut tokens, mut parents) = self.build(draft, recent);
        tokens.truncate(rows);
        parents.truncate(rows);
        (tokens, parents)
    }
}

#[test]
fn tree_capacity_keeps_only_connected_nodes() {
    let draft = DraftTree {
        chain: (0..6).collect(),
        alt: vec![10; 5],
        alt_next: vec![Some(11); 5],
        margin: vec![0.0; 5],
    };
    let policy = TreeDraftPolicy::default();
    let full = policy.build(&draft, 0.5);
    assert_eq!(full.0.len(), 8);
    for rows in 1..=8 {
        let (tokens, parents) = policy.build_capped(&draft, 0.5, rows);
        assert_eq!(tokens, full.0[..rows]);
        assert_eq!(parents, full.1[..rows]);
        assert!(parents.iter().enumerate().all(|(i, &parent)| parent < i as i32));
    }
}

/// Greedy speculative decoding with depth-1 branching draft trees (DFlash2 only). Every
/// emitted token is the target's argmax at an exactly verified position (each tree node
/// is bit-identical to the sequential forward of its root path, see
/// `InklingEngine::verify_tree_argmax`), so the output equals chain speculative decoding
/// and plain greedy decoding token for token.
pub fn generate_speculative_tree_greedy(
    engine: &mut InklingEngine,
    drafter: &mut SpecDrafter,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    draft_steps: usize,
    policy: TreeDraftPolicy,
) -> Result<(crate::dspark::SpecGenOutput, TreeGenStats), String> {
    use crate::dspark::{DraftLenController, SpecGenOutput, DRAFT_STEPS_AUTO};
    use std::time::Instant;

    if let Some(empty) = crate::dspark::empty_generation(max_new_tokens, draft_steps) {
        return Ok((empty, TreeGenStats::default()));
    }
    if prompt_ids.is_empty() {
        return Err(String::from("prompt_ids cannot be empty"));
    }
    if !matches!(drafter, SpecDrafter::Dflash2(_)) {
        return Err(String::from("tree drafting needs the DFlash2 drafter"));
    }
    let mut kctl = DraftLenController::new(draft_steps);
    let cfg_draft_steps = if kctl.is_adaptive() { DRAFT_STEPS_AUTO } else { kctl.current() };
    let eos = engine.config().eos_token_id;

    let t_pre = Instant::now();
    let first_tok = engine.prefill_chunked(prompt_ids, &[], |eng, base_pos, taps, count| {
        drafter.commit_context(eng, taps, base_pos, count)
    })?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(max_new_tokens);
    generated.push(first_tok);
    let mut stats = TreeGenStats::default();
    if first_tok == eos || max_new_tokens <= 1 {
        return Ok((
            SpecGenOutput {
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                steps: 0,
                lookup_steps: None,
                draft_steps: cfg_draft_steps,
                mean_draft_steps: 0.0,
                k_switches: 0,
                mean_accept_len: 1.0,
                accept_rate_pct: 0.0,
                accepted: 0,
                mean_tpot_ms: 0.0,
                median_tpot_ms: 0.0,
                mean_unique_experts_per_layer: 0.0,
                draft_ms: 0.0,
                verify_ms: 0.0,
                commit_ms: 0.0,
            },
            stats,
        ));
    }

    engine.reset_unique_experts_counter();
    let ks = kctl.possible_ks();
    engine.prewarm_verify_graphs(ks.iter().map(|k| (k + 1).min(policy.max_nodes)))?;
    engine.prewarm_tree_graphs(ks.iter().flat_map(|&k| (k + 2).min(policy.max_nodes)..=(k + 3).min(policy.max_nodes)))?;
    if let SpecDrafter::Dflash2(d) = drafter {
        d.prewarm_tree_draft_graphs(engine, ks.iter().copied())?;
    }

    let host_accept = std::env::var("BARE_HOST_ACCEPT").as_deref() == Ok("1");
    if !host_accept {
        engine.prewarm_accept_graphs(ks.iter().flat_map(|&k| {
            let chain = (k + 1).min(policy.max_nodes);
            let trees = (k + 2).min(policy.max_nodes)..=(k + 3).min(policy.max_nodes);
            std::iter::once((chain, false)).chain(trees.map(|m| (m, true)))
        }))?;
    }
    let mut cur_tok = first_tok;
    let (mut steps, mut sum_k, mut sum_nodes) = (0usize, 0usize, 0usize);
    let (mut total_accepted_draft, mut total_drafted) = (0usize, 0usize);
    let (mut draft_ms, mut verify_ms, mut commit_ms) = (0.0, 0.0, 0.0);
    let mut tpot_samples_ms: Vec<f64> = Vec::new();
    // (accepted, examined) draft tokens of the last 8 steps.
    let mut recent: Vec<(usize, usize)> = Vec::with_capacity(8);
    let t_dec = Instant::now();

    while generated.len() < max_new_tokens {
        let base_pos = engine.pos();
        let t_step = Instant::now();
        let Some(k_steps) = crate::dspark::draft_capacity(base_pos, engine.max_seq_len(), kctl.current()) else {
            break;
        };

        let t0 = Instant::now();
        let recent_accept = if recent.is_empty() {
            0.0
        } else {
            let (a, e) = recent.iter().fold((0, 0), |(a, e), &(x, y)| (a + x, e + y));
            if e == 0 { 1.0 } else { a as f64 / e as f64 }
        };
        let (toks, parents) = if k_steps == 0 {
            (vec![cur_tok], vec![-1])
        } else {
            let dt = drafter.draft_tree(engine, cur_tok, base_pos, k_steps)?;
            policy.build_capped(&dt, recent_accept, engine.max_seq_len() - base_pos)
        };
        draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let is_tree = parents.iter().enumerate().any(|(j, &p)| p != j as i32 - 1);

        // Verify + greedy acceptance + commit: one fused graph with a single host sync
        // (BARE_HOST_ACCEPT=1: separate verify, host walk and commit launches).
        let step_start = generated.len();
        let (path, taps, hit_eos, accepted, examined) = if host_accept {
            let t1 = Instant::now();
            let (argmax, taps) = if is_tree {
                engine.verify_tree_argmax(&toks, &parents)?
            } else {
                engine.verify_block_argmax(&toks)?
            };
            verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
            // Walk the tree along the target's argmax.
            let mut path = vec![0usize];
            let (mut accepted, mut examined) = (0usize, 0usize);
            let mut hit_eos = false;
            loop {
                let cur = *path.last().unwrap();
                let t = argmax[cur];
                generated.push(t);
                if t == eos || generated.len() >= max_new_tokens {
                    hit_eos = true;
                    break;
                }
                let children: Vec<usize> = (0..toks.len()).filter(|&c| parents[c] == cur as i32).collect();
                if children.is_empty() {
                    break;
                }
                examined += 1;
                match children.into_iter().find(|&c| toks[c] == t) {
                    Some(c) => {
                        accepted += 1;
                        path.push(c);
                    }
                    None => break,
                }
            }
            let t2 = Instant::now();
            if is_tree {
                engine.commit_verified_tree(&path)?;
            } else {
                engine.commit_verified(path.len())?;
            }
            let committed: Vec<u32> = path.iter().map(|&n| toks[n]).collect();
            engine.record_committed_tokens(&committed, false);
            commit_ms += t2.elapsed().as_secs_f64() * 1000.0;
            (path, taps, hit_eos, accepted, examined)
        } else {
            let t1 = Instant::now();
            let out = engine.verify_accept_commit(&toks, Some(&parents), eos, max_new_tokens - generated.len())?;
            verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
            generated.extend_from_slice(&out.emitted);
            // Draft tokens examined: one per node whose emitted token was checked against
            // its children (every emitted token but a stop / leaf one).
            let accepted = out.path.len() - 1;
            let last = *out.path.last().unwrap();
            let last_has_children = parents.contains(&(last as i32));
            let examined = accepted + usize::from(!out.hit_stop && last_has_children);
            (out.path, out.taps, out.hit_stop, accepted, examined)
        };
        let n_commit = path.len();
        if is_tree {
            stats.tree_steps += 1;
            if path.iter().enumerate().any(|(d, &n)| n != d) {
                stats.branch_hits += 1;
            }
        }

        let t2 = Instant::now();
        drafter.commit_decode_context(engine, taps, base_pos, n_commit, hit_eos)?;
        commit_ms += t2.elapsed().as_secs_f64() * 1000.0;

        let emitted = generated.len() - step_start;
        let per_tok_ms = t_step.elapsed().as_secs_f64() * 1000.0 / emitted.max(1) as f64;
        tpot_samples_ms.extend(std::iter::repeat_n(per_tok_ms, emitted));
        total_accepted_draft += accepted;
        total_drafted += examined;
        kctl.observe(accepted, examined);
        if recent.len() == 8 {
            recent.remove(0);
        }
        recent.push((accepted, examined));
        sum_k += k_steps;
        sum_nodes += toks.len();
        steps += 1;
        cur_tok = *generated.last().unwrap();
        if hit_eos {
            break;
        }
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_toks = generated.len().saturating_sub(1);
    tpot_samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_tpot_ms = match tpot_samples_ms.len() {
        0 => 0.0,
        n if n % 2 == 0 => 0.5 * (tpot_samples_ms[n / 2 - 1] + tpot_samples_ms[n / 2]),
        n => tpot_samples_ms[n / 2],
    };
    let eff_layers = engine.config().text_config.effective_num_layers();
    stats.mean_nodes = if steps > 0 { sum_nodes as f64 / steps as f64 } else { 0.0 };
    let out = SpecGenOutput {
        token_ids: generated,
        prefill_ms,
        decode_ms,
        decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms / 1000.0) } else { 0.0 },
        steps,
        lookup_steps: None,
        draft_steps: cfg_draft_steps,
        mean_draft_steps: if steps > 0 { sum_k as f64 / steps as f64 } else { 0.0 },
        k_switches: kctl.switches(),
        mean_accept_len: if steps > 0 { decode_toks as f64 / steps as f64 } else { 0.0 },
        accepted: total_accepted_draft,
        accept_rate_pct: if total_drafted > 0 {
            total_accepted_draft as f64 * 100.0 / total_drafted as f64
        } else {
            0.0
        },
        mean_tpot_ms: if decode_toks > 0 { decode_ms / decode_toks as f64 } else { 0.0 },
        median_tpot_ms,
        mean_unique_experts_per_layer: if steps > 0 && eff_layers > 0 {
            engine.unique_experts_total() as f64 / (steps * eff_layers) as f64
        } else {
            0.0
        },
        draft_ms,
        verify_ms,
        commit_ms,
    };
    Ok((out, stats))
}

/// Chain vs tree speculative decoding on the real model (GB10 + Inkling-2-Mini + DFlash2):
/// `BARE_TREE_PROMPTS=a.txt,b.txt cargo test --release -p bare-model --lib tree_bench -- --ignored --nocapture`
/// Optional: `BARE_TREE_TOKENS` (512), `BARE_TREE_K` (auto), `BARE_TREE_RUNS` (1),
/// `BARE_TREE_MODES` (chain,tree), `BARE_TREE_M1=1` (also K=1 speculative and plain M = 1
/// greedy decode through the verify path, the FP8-dense reference),
/// `BARE_TREE_MARGIN` / `BARE_TREE_BRANCH` / `BARE_TREE_NODES` (policy).
#[cfg(test)]
mod tree_bench {
    use std::path::PathBuf;
    use std::sync::Arc;

    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::{generate_speculative_tree_greedy, DFlash2Engine, SpecDrafter, TreeDraftPolicy};
    use crate::{
        generate_speculative_multimodal_stream, BareTokenizer, InklingEngine, InklingModelConfig, InklingTextWeights,
        QuantConfig, SafetensorsArchive, ShardConfig, DRAFT_STEPS_AUTO,
    };

    fn snapshot(repo: &str, file: &str) -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let snaps =
            PathBuf::from(home).join(format!(".cache/huggingface/hub/models--{repo}/snapshots"));
        std::fs::read_dir(snaps)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.join(file).exists())
    }

    fn fnv1a(ids: &[u32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for id in ids {
            for b in id.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    #[test]
    #[ignore = "needs GB10 and cached Inkling-2-Mini target and DFlash2 weights"]
    fn inkling_shortlist_gpu_parity_and_benchmark() {
        use super::{ShortlistHead, TOP_K};
        use crate::dspark::generate_speculative_greedy;
        use crate::model_engine::BareModelEngine;
        use crate::qwen4_shortlist::{DraftShortlist, DEFAULT_SHORTLIST_LEN};
        use crate::sampling::{Rng, SamplingParams};

        const MAX_SEQ: usize = 4096;
        const STEPS: usize = 7;
        const REPLAYS: u32 = 200;
        const NEW_TOKENS: usize = 48;
        let dir = std::env::var_os("BARE_INKLING_TEST_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                snapshot(
                    "thinkingmachines--Inkling-2-Mini",
                    "model-00001-of-00001.safetensors",
                )
            })
            .expect("Inkling-2-Mini snapshot is required");
        let d2_dir = std::env::var_os("BARE_INKLING_DFLASH2_TEST_DIR")
            .map(PathBuf::from)
            .or_else(|| snapshot("incoai--Inkling-2-Mini-DFlash2", "model.safetensors"))
            .expect("Inkling-2-Mini-DFlash2 snapshot is required");
        let shortlist = DraftShortlist::for_inkling(&dir, DEFAULT_SHORTLIST_LEN).unwrap();
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let archive =
            SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let weights =
            InklingTextWeights::bind(&archive, &cfg, &quant, ShardConfig::default()).unwrap();
        let tokenizer = BareTokenizer::from_dir(&dir).unwrap();
        let prompt = crate::tokenizer::format_chat_prompt(
            None,
            "Write a Rust function that returns the sum of the even numbers in a slice. Explain it briefly.",
            0.0,
        );
        let prompt_ids = tokenizer.encode(&prompt, false).unwrap();
        let pos = prompt_ids.len();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let mut engine = InklingEngine::new(
            ctx,
            &archive,
            &weights,
            cfg,
            &guard,
            Arc::new(NoopCommunicator),
            MAX_SEQ,
        )
        .unwrap();

        for fp8_dense in [false, true] {
            engine.reset_caches().unwrap();
            if fp8_dense {
                engine.enable_fp8_dense(&guard).unwrap();
            }
            let mut draft = DFlash2Engine::load(&d2_dir, &engine, &guard, MAX_SEQ).unwrap();
            assert_eq!(draft.nvfp4_head.is_some(), fp8_dense);
            let anchor = engine
                .prefill_chunked(&prompt_ids, &[], |engine, base, taps, count| {
                    draft.commit_context(engine, taps, base, count)
                })
                .unwrap();

            let read_topk = |draft: &DFlash2Engine| {
                let mut bytes = [0; STEPS * TOP_K * size_of::<u32>()];
                bare_cuda::copy_from_device_sync(&mut bytes, draft.topk_ids).unwrap();
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect::<Vec<_>>()
            };

            let full = draft
                .benchmark_draft_step_ms(&engine, anchor, pos, STEPS, REPLAYS)
                .unwrap();
            if fp8_dense {
                let (tokens, logits) = draft
                    .draft_block_with_logits(&engine, anchor, pos, STEPS)
                    .unwrap();
                let topk = read_topk(&draft);
                let tree = draft.draft_tree(&engine, anchor, pos, STEPS).unwrap();
                let all: Vec<_> = (0..engine.vocab_size() as u32).collect();
                assert_eq!(all.len(), 200_058);
                draft.attach_shortlist_ids(&engine, &all).unwrap();
                let (got, got_logits) = draft
                    .draft_block_with_logits(&engine, anchor, pos, STEPS)
                    .unwrap();
                assert_eq!(got, tokens);
                assert_eq!(read_topk(&draft), topk);
                assert_eq!(logits.len(), got_logits.len());
                assert!(logits
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(got_logits.iter().map(|value| value.to_bits())));
                let got_tree = draft.draft_tree(&engine, anchor, pos, STEPS).unwrap();
                assert_eq!(got_tree.chain, tree.chain);
                assert_eq!(got_tree.alt, tree.alt);
                assert_eq!(got_tree.alt_next, tree.alt_next);
                assert_eq!(got_tree.margin, tree.margin);
                eprintln!("Full-vocabulary NVFP4 shortlist: logits and top-k IDs bit-identical");
            }
            draft.attach_shortlist(&engine, &shortlist).unwrap();
            let compact = draft
                .benchmark_draft_step_ms(&engine, anchor, pos, STEPS, REPLAYS)
                .unwrap();
            let head = &draft.shortlist.as_ref().unwrap().head;
            match (fp8_dense, head) {
                (true, ShortlistHead::Nvfp4 { .. }) | (false, ShortlistHead::Bf16(_)) => {}
                _ => panic!("unexpected shortlist head format"),
            }
            eprintln!(
                "Inkling {} draft step CUDA mean (k={STEPS}, {REPLAYS} replays): full {full:.6} ms, 64K {compact:.6} ms, {:.4}x",
                if fp8_dense { "NVFP4" } else { "BF16" },
                full / compact,
            );
            if fp8_dense {
                let in_shortlist = |id| shortlist.vocab_to_shortlist(id).is_some();
                let tree = draft.draft_tree(&engine, anchor, pos, STEPS).unwrap();
                assert_eq!(tree.chain.len(), STEPS + 1);
                assert!(tree.chain[1..]
                    .iter()
                    .chain(&tree.alt)
                    .chain(tree.alt_next.iter().flatten())
                    .copied()
                    .all(in_shortlist));
                let sampling = SamplingParams {
                    temperature: 0.7,
                    top_p: 0.95,
                    ..Default::default()
                };
                let (sampled, probs) = draft
                    .draft_block_sampled(
                        &engine,
                        anchor,
                        pos,
                        STEPS,
                        &sampling,
                        &mut Rng::from_seed(Some(42)),
                    )
                    .unwrap();
                // Swap in the original backbone + greedy graph for the exact same
                // sampled replay. Compare even masked candidate IDs and signed zero bits.
                for k in [1, STEPS] {
                    let blk = k + 1;
                    draft.ensure_draft_graph(super::DraftTarget::Spec(&engine), blk).unwrap();
                    for penalty in [0.0, 0.5] {
                        let params = SamplingParams { presence_penalty: penalty, ..sampling.clone() };
                        let history = params.history(&prompt_ids);
                        let replay = |d: &mut super::DFlash2Engine| {
                            let mut rng = Rng::from_seed(Some(42));
                            let result = d.sample_rows(&engine, anchor, pos, k, &params, &history, &mut rng,
                                |ids, q, _| Ok((ids.to_vec(), q.iter().map(|p| p.to_bits()).collect::<Vec<_>>())))
                                .unwrap();
                            (result, rng.next_u64())
                        };
                        let actual = replay(&mut draft);
                        let graphs = &mut draft.draft_graphs;
                        std::mem::swap(&mut graphs.greedy[blk], &mut graphs.sampled[blk]);
                        let reference = replay(&mut draft);
                        let graphs = &mut draft.draft_graphs;
                        std::mem::swap(&mut graphs.greedy[blk], &mut graphs.sampled[blk]);
                        assert_eq!(actual, reference);
                        // Warmed end-to-end sampled wall time, including selector and readback.
                        if k == STEPS && penalty == 0.0 {
                            for legacy in [true, false, false, true] {
                                let swap = |d: &mut DFlash2Engine| {
                                    let g = &mut d.draft_graphs;
                                    std::mem::swap(&mut g.greedy[blk], &mut g.sampled[blk]);
                                };
                                if legacy { swap(&mut draft); }
                                let start = std::time::Instant::now();
                                for _ in 0..REPLAYS {
                                    std::hint::black_box(replay(&mut draft));
                                }
                                let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(REPLAYS);
                                if legacy { swap(&mut draft); }
                                eprintln!("Inkling sampled k={k} legacy={legacy} {ms:.6} ms");
                            }
                        }
                    }
                }
                assert_eq!(probs.len(), STEPS);
                assert!(sampled[1..].iter().copied().all(in_shortlist));

                engine.reset_caches().unwrap();
                let plain = engine
                    .generate_greedy(&prompt_ids, NEW_TOKENS)
                    .unwrap()
                    .token_ids;
                engine.reset_caches().unwrap();
                let mut drafter = SpecDrafter::Dflash2(Box::new(draft));
                drafter.attach_shortlist(&engine, &shortlist).unwrap();
                let spec =
                    generate_speculative_greedy(&mut engine, &mut drafter, &prompt_ids, NEW_TOKENS)
                        .unwrap();
                assert!(
                    spec.steps > 0,
                    "test must exercise speculative verification"
                );
                assert_eq!(spec.token_ids, plain);
                eprintln!(
                    "64K NVFP4 speculative greedy: {} tokens, 0 token ID differences",
                    plain.len()
                );
                drafter.clear_shortlist();
            }
        }
    }

    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini + DFlash2 weights"]
    fn tree_bench() {
        let (Some(dir), Some(d2_dir)) = (
            std::env::var("BARE_MODEL_DIR")
                .ok()
                .map(PathBuf::from)
                .or_else(|| snapshot("thinkingmachines--Inkling-2-Mini", "model-00001-of-00001.safetensors")),
            snapshot("incoai--Inkling-2-Mini-DFlash2", "model.safetensors"),
        ) else {
            eprintln!("skipping: model directories not found");
            return;
        };
        let Ok(prompts) = std::env::var("BARE_TREE_PROMPTS") else {
            eprintln!("skipping: BARE_TREE_PROMPTS not set");
            return;
        };
        let env_usize = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let n_tokens = env_usize("BARE_TREE_TOKENS", 512);
        let runs = env_usize("BARE_TREE_RUNS", 1);
        let k = match std::env::var("BARE_TREE_K").as_deref() {
            Ok("auto") | Err(_) => DRAFT_STEPS_AUTO,
            Ok(v) => v.parse().unwrap(),
        };
        let modes = std::env::var("BARE_TREE_MODES").unwrap_or_else(|_| String::from("chain,tree"));
        let policy = TreeDraftPolicy::from_env();

        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let max_seq = 16384;
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), max_seq).unwrap();
        eng.enable_fp8_dense(&guard).unwrap();
        let d2 = DFlash2Engine::load(&d2_dir, &eng, &guard, max_seq).unwrap();
        let mut drafter = SpecDrafter::Dflash2(Box::new(d2));
        eprintln!("policy {policy:?} K={k} tokens={n_tokens}");

        for path in prompts.split(',') {
            let name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().to_string();
            let ids = tok.encode(&std::fs::read_to_string(path).unwrap(), false).unwrap();
            let mut hashes = Vec::new();
            for _ in 0..runs {
                for mode in modes.split(',') {
                    eng.reset_caches().unwrap();
                    let (out, extra) = match mode {
                        "chain" => {
                            let o = generate_speculative_multimodal_stream(
                                &mut eng, &mut drafter, &ids, &[], n_tokens, k, &mut |_| true,
                            )
                            .unwrap();
                            (o, String::new())
                        }
                        "tree" => {
                            let (o, s) =
                                generate_speculative_tree_greedy(&mut eng, &mut drafter, &ids, n_tokens, k, policy).unwrap();
                            let e = format!(
                                " | nodes={:.2} tree_steps={} branch_hits={}",
                                s.mean_nodes, s.tree_steps, s.branch_hits
                            );
                            (o, e)
                        }
                        other => panic!("unknown mode {other}"),
                    };
                    let h = fnv1a(&out.token_ids);
                    hashes.push(h);
                    eprintln!(
                        "{name} {mode:5} {:7.2} tok/s | tokens/step={:.2} steps={} mean_K={:.2} | draft={:.0} verify={:.0} commit={:.0} ms | verify/step={:.2} ms | hash={h:016x}{extra}",
                        out.decode_tok_s,
                        out.mean_accept_len,
                        out.steps,
                        out.mean_draft_steps,
                        out.draft_ms,
                        out.verify_ms,
                        out.commit_ms,
                        out.verify_ms / out.steps.max(1) as f64,
                    );
                }
            }
            if std::env::var("BARE_TREE_M1").is_ok() {
                eng.reset_caches().unwrap();
                let o = generate_speculative_multimodal_stream(&mut eng, &mut drafter, &ids, &[], n_tokens, 1, &mut |_| true)
                    .unwrap();
                let h = fnv1a(&o.token_ids);
                eprintln!("{name} K=1 speculative hash={h:016x}");
                hashes.push(h);
                // Target-only greedy, one M = 1 verify forward per token (same FP8-dense
                // numerics as the speculative paths; the single-token step_one_token path
                // ignores --fp8-dense and runs BF16 dense GEMMs).
                eng.reset_caches().unwrap();
                let eos = eng.config().eos_token_id;
                let mut out = vec![eng.prefill_chunked(&ids, &[], |_, _, _, _| Ok(())).unwrap()];
                while out.len() < n_tokens && *out.last().unwrap() != eos {
                    let (am, _) = eng.verify_block_argmax(&[*out.last().unwrap()]).unwrap();
                    eng.commit_verified(1).unwrap();
                    out.push(am[0]);
                }
                let h = fnv1a(&out);
                eprintln!("{name} M=1 greedy hash={h:016x}");
                hashes.push(h);
            }
            assert!(hashes.windows(2).all(|w| w[0] == w[1]), "{name}: output hashes differ: {hashes:x?}");
            eprintln!("{name}: all {} runs identical ({:016x})", hashes.len(), hashes[0]);
        }
    }
}

#[cfg(test)]
mod nemochonk_tests {
    use super::*;
    use serde_json::{Value, json};
    use std::io::Write;

    // Published config.json files, including the redundant top-level fields in v12.
    const ANDGINJA: &str = r#"{
  "architectures": [
    "DFlash2DraftModel"
  ],
  "model_type": "qwen3",
  "num_hidden_layers": 5,
  "hidden_size": 3072,
  "intermediate_size": 6144,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "conv_kernel_size": 2,
  "conv_group_size": 16,
  "block_size": 16,
  "mask_token_id": 999,
  "vocab_size": 262144,
  "rope_theta": 10000.0,
  "rms_norm_eps": 1e-06,
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "selector_rank": 256,
  "is_causal": true,
  "all_sliding": true,
  "num_target_layers": 72,
  "target_layer_ids": [
    5,
    21,
    39,
    57,
    72
  ],
  "no_rope_layers": [],
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 999,
    "target_layer_ids": [
      5,
      21,
      39,
      57,
      72
    ],
    "tap_mode": "readout",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 32,
    "arch": "A"
  }
}"#;
    const TLWU: &str = r#"{
  "architectures": [
    "DFlash2DraftModel"
  ],
  "model_type": "qwen3",
  "hidden_size": 3072,
  "intermediate_size": 6144,
  "num_hidden_layers": 5,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "vocab_size": 262144,
  "max_position_embeddings": 1048576,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "initializer_range": 0.02,
  "tie_word_embeddings": false,
  "is_causal": true,
  "num_target_layers": 72,
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "bos_token_id": 1,
  "eos_token_id": 2,
  "pad_token_id": 11,
  "dtype": "bfloat16",
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 999,
    "target_layer_ids": [
      5,
      21,
      39,
      57,
      72
    ],
    "tap_mode": "readout",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 32,
    "arch": "A"
  }
}"#;

    // RadixArk Qwen4-35B-A3B Dflash2/config.json: causal like NemoChonk, but not its geometry.
    const QWEN4: &str = r#"{
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": [
    "DFlash2DraftModel"
  ],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {
    "format": "sglang",
    "version": 1,
    "converter_version": 1,
    "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"
  },
  "dtype": "bfloat16"
}"#;

    fn parse(text: &str) -> Result<DFlash2Config, String> {
        DFlash2Config::from_raw(serde_json::from_str(text).map_err(|e| e.to_string())?)
    }

    // Sparse file: exercise the real archive parser without allocating checkpoint data.
    fn archive(qwen: bool, fault: &str) -> SafetensorsArchive {
        let (h, inter, q, kv, conv, vocab) = if qwen {
            (5120, 17408, 4096, 1024, 1280, 248320)
        } else {
            (3072, 6144, 2048, 256, 768, 262144)
        };
        let mut header = json!({});
        let mut offset = 0usize;
        let mut add = |name: &str, dims: &[usize]| {
            let end = offset + 2 * dims.iter().product::<usize>();
            let dtype = if fault == "dtype" && name == "norm.weight" { "F16" } else { "BF16" };
            header[name] = json!({"dtype": dtype, "shape": dims, "data_offsets": [offset, end]});
            offset = end;
        };
        add("fc.weight", &[h, 5 * h]);
        add("norm.weight", &[h]);
        add("hidden_norm.weight", &[h]);
        add("candidate_selector.hidden_projection.weight", &[256, h]);
        add("candidate_selector.predecessor_codebook", &[vocab, 256]);
        add("candidate_selector.successor_codebook", &[vocab, 256]);
        for i in 0..5 {
            let mut layer = |name: &str, dims: &[usize]| add(&format!("layers.{i}.{name}"), dims);
            layer("input_layernorm.weight", &[h]);
            layer("post_attention_layernorm.weight", &[h]);
            for name in ["attention_conv", "mlp_conv"] {
                layer(&format!("{name}.base_kernel"), &[2, 2, h]);
                layer(&format!("{name}.kernel_projection.weight"), &[conv, h]);
            }
            layer("self_attn.q_proj.weight", &[q, h]);
            layer("self_attn.k_proj.weight", &[kv, h]);
            layer("self_attn.v_proj.weight", &[kv, h]);
            layer("self_attn.o_proj.weight", &[h, q]);
            layer("self_attn.q_norm.weight", &[128]);
            layer("self_attn.k_norm.weight", &[128]);
            layer("mlp.gate_proj.weight", &[inter, h]);
            layer("mlp.up_proj.weight", &[inter, h]);
            layer("mlp.down_proj.weight", &[h, inter]);
        }
        match fault {
            "shape" => header["layers.4.self_attn.k_proj.weight"]["shape"] = json!([h, kv]),
            "name" => header["renamed"] = header.as_object_mut().unwrap().remove("fc.weight").unwrap(),
            "extra" => add("unexpected", &[1]),
            _ => {}
        }
        let bytes = serde_json::to_vec(&header).unwrap();
        let path = std::env::temp_dir().join(format!("dflash2-{}-{:?}", std::process::id(), std::thread::current().id()));
        let mut file = File::create_new(&path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len((8 + bytes.len() + offset) as u64).unwrap();
        let result = SafetensorsArchive::open(&path);
        std::fs::remove_file(path).unwrap();
        result.unwrap()
    }

    #[test]
    fn sparse_rows_never_silently_drop_mass() {
        let ids: Vec<_> = (0..32).collect();
        assert!(sparse_row(&ids, &[1.0 / 32.0; 32], 32).is_err());
    }

    #[test]
    fn both_configs_and_arena_sizes() {
        let weights = archive(false, "");
        assert_eq!(weights.len(), 81);
        for text in [ANDGINJA, TLWU] {
            let cfg = parse(text).unwrap();
            cfg.validate_nemochonk(&weights).unwrap();
            assert!(cfg.is_causal);
            assert_eq!(cfg.tap_mode.as_deref(), Some("readout"));
            assert_eq!(cfg.sampled_layout(), (16, 528, 1040));
            for size in 0..=17 {
                assert_eq!(cfg.check_active_block_size(size).is_ok(), (2..=16).contains(&size));
            }
            let (base, fp8, ring) = cfg.arena_sizes(&weights, 1048576, 262144).unwrap();
            assert_eq!(ring, 5 * 4 * 2048 * 256);
            assert!(base >= weights.file_size_bytes() + ring + 16 * 262144 * 4 + 16 * 16 * 8 * 130 * 4);
            assert!(fp8 > 0);
            assert!(cfg.arena_sizes(&weights, 2048, usize::MAX).is_err());
        }
    }

    #[test]
    fn rejects_bad_inventory_and_semantics() {
        let cfg = parse(ANDGINJA).unwrap();
        for fault in ["shape", "dtype", "name", "extra"] {
            assert!(cfg.validate_nemochonk(&archive(false, fault)).is_err(), "{fault}");
        }
        let weights = archive(false, "");
        for (field, value) in [
            ("/hidden_act", json!("gelu")), ("/attention_bias", json!(true)),
            ("/is_causal", json!(false)), ("/use_sliding_window", json!(false)),
            ("/rope_parameters/rope_type", json!("linear")), ("/layer_types/2", json!("full_attention")),
            ("/dflash_config/tap_mode", json!("hidden")), ("/dflash_config/target_layer_ids/4", json!(71)),
            ("/dflash_config/selector_top_k", json!(16)), ("/dflash_config/block_size", json!(8)),
            ("/dflash_config/arch", json!("B")),
        ] {
            let mut v: Value = serde_json::from_str(TLWU).unwrap();
            *v.pointer_mut(field).unwrap() = value;
            assert!(parse(&v.to_string()).unwrap().validate_nemochonk(&weights).is_err(), "{field}");
        }
        let mut v: Value = serde_json::from_str(ANDGINJA).unwrap();
        v["rope_parameters"] = json!({});
        parse(&v.to_string()).unwrap().validate_nemochonk(&weights).unwrap();
        v.as_object_mut().unwrap().remove("rope_theta");
        assert!(parse(&v.to_string()).is_err());
    }

    #[test]
    fn causal_qwen4_drafter_skips_nemochonk_validation() {
        let qwen4 = parse(QWEN4).unwrap();
        assert_eq!(
            (qwen4.hidden_size, qwen4.vocab_size, qwen4.block_size, qwen4.tap_mode.as_deref()),
            (2048, 248320, 8, None)
        );
        assert!(!is_nemochonk_target("qwen4_moe", &qwen4));
        assert!(is_nemochonk_target("mistral_large5", &qwen4));

        let nemo = parse(ANDGINJA).unwrap();
        assert!(is_nemochonk_target("mistral_large5", &nemo));
        assert!(is_nemochonk_target("qwen4_moe", &nemo), "a readout drafter is always NemoChonk");

        // The attention kernel's causal_block follows the checkpoint for both targets.
        assert!(qwen4.is_causal && nemo.is_causal);
    }

    #[test]
    fn qwen_schema_and_negative_cases_without_checkpoint() {
        let weights = archive(true, "");
        let cfg = parse(include_str!("qwen35/fixtures/dflash2-config.json")).unwrap();
        cfg.validate_qwen(&weights).unwrap();
        assert_eq!(cfg.sampled_layout(), (8, 136, 264));
        assert!(cfg.check_active_block_size(7).is_err());
        check_qwen_negative_cases(&weights);
    }
}
