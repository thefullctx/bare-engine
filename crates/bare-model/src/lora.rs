//! PEFT LoRA adapters: shared types and fingerprint contract, header inspection, the full
//! `.safetensors` loader (PEFT / Unsloth / Axolotl / LlamaFactory / MS-SWIFT prefixes), and
//! the GPU [`LoraBank`] that engines use for dynamic (graph-safe, zero-recapture) or
//! statically merged adapters.
//!
//! Engines describe their adaptable linears as a [`LoraHookRegistry`] (canonical module key
//! -> geometry, optional merge target). Canonical keys drop `base_model.model.` and the model
//! prefix (`model.language_model.`, `model.llm.`, `model.`), e.g.
//! `layers.3.linear_attn.in_proj_qkv`, `layers.0.attn.wq_du`, `lm_head`, `unembed`.
//!
//! Dynamic mode uploads each adapter's BF16 `A` / `B` slabs and a per-hook
//! [`GpuLoraLinearSlot`] table; the engine's captured graphs read the device-resident
//! `d_active_lora` table, and [`LoraBank::select`] only copies another table into it.
//!
//! Routed MoE experts ([`LoraMoeHookDesc`]) accept three HF layouts, all canonicalized to
//! `A [E_a, r_pad, K]` / `B [E_b, N, r_pad]` (`E_a`, `E_b` in `{1, E}`; 1 = one slice
//! broadcast to every expert through a zero expert stride):
//! 1. per-expert 2D: `layers.L.mlp.experts.{e}.{gate_proj|up_proj|gate_up_proj|down_proj|w1|w2|w3}`
//!    (`w1` = gate, `w3` = up, `w2` = down; experts without tensors get zero slices);
//! 2. 3D: `layers.L.mlp.experts.{gate_up_proj|gate_proj|up_proj|down_proj|w1|w2|w3}` with
//!    `A [E_a, r, K]`, `B [E_b, N, r]`;
//! 3. PEFT `ParamWrapper` / Unsloth packed 2D: `experts.{gate_up_proj|down_proj}` or
//!    `layers.L.mlp.experts{.base_layer}*` with `A [E r, K]` (grouped by expert) and
//!    `B [N, E r]` (rank-major `j E + e` unless `lora_B_layout` is `expert_major` /
//!    `grouped_by_expert`: `e r + j`); unnamed entries resolve by `(K, N)`: `(H, 2 I)` =
//!    gate_up, `(I, H)` = down.
//!
//! A fused `gate_up` B is `[gate; up]` along N. Every adapter's slots also live in the
//! static `all_linear_slots [adapters + 1, hooks]` / `all_moe_slots [adapters + 1, moe_hooks]`
//! tables (row 0 = base) that per-row multi-adapter batches index by adapter row.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use bare_cuda::lora_kernels::{
    moe_slots_as_bytes, pad_rank, slots_as_bytes, GpuLoraLinearSlot, GpuLoraMoeSlot, LoraKernels,
    LoraOut, LoraProjection, LoraScratch, MoeOut, RowAdapters, LORA_GROUP_MAX,
};
use bare_cuda::{CudaError, CudaStream, DeviceBuffer};
use serde::Deserialize;

/// 128-bit content + scale fingerprint identifying an active LoRA adapter in L1 / `.bssd` caches.
/// All-zero (`BASE_ADAPTER_FP`) denotes the unadapted base model (`slot 0`).
pub type AdapterFingerprint = [u8; 16];

/// Fingerprint of the unadapted base checkpoint (`0` overhead, backward-compatible with v0.5 `.bssd`).
pub const BASE_ADAPTER_FP: AdapterFingerprint = [0u8; 16];

/// Keep the last successful selection for the public fingerprint accessor.
/// A partial upload invalidates it for deduplication until a full retry succeeds.
struct Selection {
    last: AdapterFingerprint,
    dirty: bool,
}

impl Selection {
    fn update(&mut self, fp: AdapterFingerprint, upload: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        if !self.dirty && self.last == fp {
            return Ok(());
        }
        self.dirty = true;
        upload()?;
        self.last = fp;
        self.dirty = false;
        Ok(())
    }
}

/// Maximum supported LoRA rank per module in Wave 1.
pub const MAX_LORA_RANK: usize = 128;

/// CLI / server specification for one named LoRA adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterSpec {
    pub name: String,
    pub dir: PathBuf,
    pub scale: f32,
}

/// Validated metadata for a loaded or inspected LoRA adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterInfo {
    pub name: String,
    pub dir: PathBuf,
    pub base_model: Option<String>,
    pub rank: usize,
    pub alpha: f32,
    pub use_rslora: bool,
    pub user_scale: f32,
    pub num_modules: usize,
    pub gpu_bytes: usize,
    pub fingerprint: AdapterFingerprint,
}

#[derive(Debug, Deserialize)]
struct MinimalPeftConfig {
    #[serde(default)]
    peft_type: Option<String>,
    #[serde(default)]
    base_model_name_or_path: Option<String>,
    r: usize,
    lora_alpha: f32,
    #[serde(default)]
    use_rslora: bool,
}

/// Computes a deterministic 128-bit dual-lane FNV-1a fingerprint over `adapter_config.json`,
/// the `adapter_model.safetensors` header, and `user_scale.to_bits()`.
pub fn compute_adapter_fingerprint(dir: &Path, user_scale: f32) -> Result<AdapterFingerprint, String> {
    let cfg_bytes = fs::read(dir.join("adapter_config.json"))
        .map_err(|e| format!("missing adapter_config.json in {}: {e}", dir.display()))?;
    let st_path = dir.join("adapter_model.safetensors");
    let st_meta = fs::metadata(&st_path)
        .map_err(|e| format!("missing adapter_model.safetensors in {}: {e}", dir.display()))?;
    if st_meta.len() < 8 {
        return Err(format!("truncated adapter_model.safetensors in {}", dir.display()));
    }
    let st_prefix = {
        use std::io::Read;
        let mut f = fs::File::open(&st_path).map_err(|e| e.to_string())?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let hdr_len = u64::from_le_bytes(len_buf).min(4 * 1024 * 1024) as usize;
        let mut hdr = vec![0u8; hdr_len];
        f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        hdr
    };

    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in cfg_bytes
        .iter()
        .chain(st_prefix.iter())
        .chain(st_meta.len().to_le_bytes().iter())
        .chain(user_scale.to_bits().to_le_bytes().iter())
    {
        h0 = (h0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        h1 = (h1.wrapping_add(b as u64 ^ 0x9e37_79b9_7f4a_7c15)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h0.to_le_bytes());
    out[8..].copy_from_slice(&h1.to_le_bytes());
    if out == BASE_ADAPTER_FP {
        out[0] = 1;
    }
    Ok(out)
}

/// Header-only PEFT LoRA inspection used by `bare inspect` and pre-flight validation.
pub fn inspect_lora_dir(dir: &Path, name: &str, user_scale: f32) -> Result<LoraAdapterInfo, String> {
    let raw = fs::read_to_string(dir.join("adapter_config.json"))
        .map_err(|e| format!("failed reading {}/adapter_config.json: {e}", dir.display()))?;
    let cfg: MinimalPeftConfig = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid adapter_config.json in {}: {e}", dir.display()))?;
    if let Some(kind) = cfg.peft_type.as_deref() {
        if !kind.eq_ignore_ascii_case("LORA") {
            return Err(format!("unsupported peft_type {kind:?} (expected \"LORA\")"));
        }
    }
    if cfg.r == 0 || cfg.r > MAX_LORA_RANK {
        return Err(format!("LoRA rank r={} out of supported range 1..={MAX_LORA_RANK}", cfg.r));
    }
    let archive = crate::safetensors::SafetensorsArchive::open(dir.join("adapter_model.safetensors"))?;
    let num_a = archive
        .names()
        .filter(|n| n.contains(".lora_A."))
        .count();
    let gpu_bytes: usize = archive
        .names()
        .filter_map(|n| archive.get(n).ok())
        .map(|v| v.meta.shape.iter().product::<usize>() * 2)
        .sum();
    let fingerprint = compute_adapter_fingerprint(dir, user_scale)?;
    Ok(LoraAdapterInfo {
        name: name.to_owned(),
        dir: dir.to_path_buf(),
        base_model: cfg.base_model_name_or_path,
        rank: cfg.r,
        alpha: cfg.lora_alpha,
        use_rslora: cfg.use_rslora,
        user_scale,
        num_modules: num_a,
        gpu_bytes,
        fingerprint,
    })
}

// =========================================================================================
// Full PEFT config
// =========================================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct PeftConfig {
    #[serde(default)]
    pub peft_type: Option<String>,
    #[serde(default)]
    pub base_model_name_or_path: Option<String>,
    pub r: usize,
    pub lora_alpha: f32,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub use_dora: bool,
    #[serde(default)]
    pub rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    pub alpha_pattern: HashMap<String, f32>,
    #[serde(default)]
    pub fan_in_fan_out: bool,
    #[serde(default)]
    pub bias: Option<String>,
    /// Column order of packed expert `lora_B` (`rank_major` default, `expert_major` /
    /// `grouped_by_expert`).
    #[serde(default, rename = "lora_B_layout")]
    pub lora_b_layout: Option<String>,
    #[serde(default)]
    pub unsloth_fused_expert_lora: Option<serde_json::Value>,
}

impl PeftConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(dir.join("adapter_config.json"))
            .map_err(|e| format!("failed reading {}/adapter_config.json: {e}", dir.display()))?;
        let cfg: PeftConfig = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid adapter_config.json in {}: {e}", dir.display()))?;
        if let Some(kind) = cfg.peft_type.as_deref() {
            if !kind.eq_ignore_ascii_case("LORA") {
                return Err(format!("unsupported peft_type {kind:?} (expected \"LORA\")"));
            }
        }
        if cfg.use_dora {
            return Err("DoRA adapters (use_dora = true) are not supported; merge them offline".into());
        }
        if cfg.r == 0 || cfg.r > MAX_LORA_RANK {
            return Err(format!("LoRA rank r={} out of supported range 1..={MAX_LORA_RANK}", cfg.r));
        }
        Ok(cfg)
    }

    /// Longest `alpha_pattern` key matching `module` (exact, dotted suffix, then substring),
    /// else `lora_alpha`.
    pub fn alpha_for(&self, module: &str) -> f32 {
        best_pattern(&self.alpha_pattern, module).copied().unwrap_or(self.lora_alpha)
    }

    pub fn rank_for(&self, module: &str) -> usize {
        best_pattern(&self.rank_pattern, module)
            .copied()
            .unwrap_or(self.r)
    }

    /// Packed expert `lora_B` columns are expert-major (`e r + j`) instead of PEFT's
    /// rank-major (`j E + e`).
    pub fn expert_major_b(&self) -> Result<bool, String> {
        let nested = self
            .unsloth_fused_expert_lora
            .as_ref()
            .and_then(|v| v.get("lora_B_layout"))
            .and_then(|v| v.as_str());
        match self.lora_b_layout.as_deref().or(nested) {
            None | Some("rank_major") => Ok(false),
            Some("expert_major" | "grouped_by_expert") => Ok(true),
            Some(other) => Err(format!(
                "unsupported lora_B_layout {other:?} (rank_major / expert_major / grouped_by_expert)"
            )),
        }
    }

    /// `user_scale * alpha / r` (or `/ sqrt(r)` with rsLoRA).
    pub fn scale_for(&self, module: &str, rank: usize, user_scale: f32) -> f32 {
        let alpha = self.alpha_for(module);
        let denom = if self.use_rslora {
            (rank as f32).sqrt()
        } else {
            rank as f32
        };
        user_scale * alpha / denom
    }
}

fn best_pattern<'a, T>(pats: &'a HashMap<String, T>, module: &str) -> Option<&'a T> {
    let rank = |p: &str| -> Option<(u8, usize)> {
        if module == p {
            Some((3, p.len()))
        } else if module.ends_with(&format!(".{p}")) {
            Some((2, p.len()))
        } else if module.contains(p) {
            Some((1, p.len()))
        } else {
            None
        }
    };
    pats.iter()
        .filter_map(|(p, v)| rank(p).map(|r| (r, v)))
        .max_by_key(|(r, _)| *r)
        .map(|(_, v)| v)
}

// =========================================================================================
// Tensor-name normalization
// =========================================================================================

/// Which LoRA tensor of a module a safetensors entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraPart {
    A,
    B,
    BBias,
}

const MODEL_PREFIXES: &[&str] = &[
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.llm.",
    "model.",
];

/// Maps an adapter tensor name to `(canonical module key, part)`.
pub fn normalize_lora_tensor(name: &str) -> Result<(String, LoraPart), String> {
    if name.contains("lora_magnitude_vector") {
        return Err(format!("DoRA tensor {name:?} is not supported (lora_magnitude_vector)"));
    }
    let mut n = name;
    for pre in ["base_model.model.", "base_model."] {
        if let Some(rest) = n.strip_prefix(pre) {
            n = rest;
            break;
        }
    }
    let suffixes: [(&str, LoraPart); 6] = [
        (".lora_A.default.weight", LoraPart::A),
        (".lora_A.weight", LoraPart::A),
        (".lora_B.default.weight", LoraPart::B),
        (".lora_B.weight", LoraPart::B),
        (".lora_B.default.bias", LoraPart::BBias),
        (".lora_B.bias", LoraPart::BBias),
    ];
    let Some((module, part)) = suffixes
        .iter()
        .find_map(|(suf, part)| n.strip_suffix(suf).map(|m| (m, *part)))
    else {
        return Err(format!(
            "unsupported adapter tensor {name:?} (expected <module>.lora_A/.lora_B weights; \
             modules_to_save and embedding LoRA are not supported)"
        ));
    };
    let mut key = module;
    for pre in MODEL_PREFIXES {
        if let Some(rest) = key.strip_prefix(pre) {
            key = rest;
            break;
        }
    }
    // Mixtral-style `block_sparse_moe.experts.{e}.w1` -> `mlp.experts.{e}.w1`
    Ok((key.replace(".block_sparse_moe.", ".mlp."), part))
}

// =========================================================================================
// Hook registry
// =========================================================================================

/// Static-merge destination of a hook: a `[rows_total, in_features]` weight (BF16, or
/// rowwise E4M3 with `[rows_total]` f32 scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoraMergeTarget {
    pub weight: u64,
    /// 0 = BF16 weights.
    pub fp8_scale: u64,
    pub rows_total: usize,
    /// First weight row of this module inside `weight` (independent of the dynamic
    /// output placement, e.g. split q / k / v inside a fused `in_proj_qkv`).
    pub row_offset: usize,
}

/// One adaptable linear of an engine.
#[derive(Clone, Debug)]
pub struct LoraHookDesc {
    pub key: String,
    pub in_features: usize,
    /// Largest `out_rows` an adapter may have for this hook.
    pub out_rows: usize,
    pub row_offset: usize,
    /// Row stride of the destination activation (elements).
    pub ld_out: usize,
    /// Runtime (dynamic) side-branch supported.
    pub dynamic: bool,
    pub merge: Option<LoraMergeTarget>,
}

/// One routed-expert projection of an engine (`layers.L.mlp.experts.{gate_proj|up_proj|down_proj}`).
/// Gate / up write the pre-activation delta `delta_gu [pairs, 2 I]` (gate at offset 0, up at
/// offset `I`); down adds into the per-token or per-pair MoE output.
#[derive(Clone, Debug)]
pub struct LoraMoeHookDesc {
    pub key: String,
    pub n_experts: usize,
    pub topk: usize,
    pub in_features: usize,
    pub out_rows: usize,
    pub row_offset: usize,
    pub ld_out: usize,
}

#[derive(Default, Clone, Debug)]
pub struct LoraHookRegistry {
    pub hooks: Vec<LoraHookDesc>,
    pub moe_hooks: Vec<LoraMoeHookDesc>,
    by_key: HashMap<String, usize>,
    moe_by_key: HashMap<String, usize>,
    /// Extra launch geometries fed by the same adapter module (e.g. a decode delta scratch
    /// and a prefill activation buffer with different strides).
    twins: HashMap<usize, Vec<usize>>,
}

#[derive(Default)]
pub(crate) struct LoraBankBytes {
    pub fixed: usize,
    pub per_row: usize,
    pub merge_staging: usize,
    pub linear: bool,
    pub moe: bool,
}

impl LoraHookRegistry {
    /// Device storage of a bank, excluding the target-specific output buffers.
    /// Parse against the actual hooks: rank padding and fused expert tensors
    /// make the file size an unreliable estimate of the uploaded slab.
    pub(crate) fn bank_bytes(
        &self,
        specs: &[LoraAdapterSpec],
        merge: bool,
    ) -> Result<LoraBankBytes, String> {
        let overflow = "LoRA bank size overflow";
        let mut fixed = 0usize;
        let mut merge_staging = 0;
        let mut linear = false;
        let mut moe = false;
        for spec in specs {
            let p = parse_lora_adapter(spec, self, merge)?;
            if merge {
                // One module's A and B are staged at a time during the merge.
                for m in &p.modules {
                    let bytes = m.a.len().checked_add(m.b.len())
                        .and_then(|n| n.checked_mul(2)).ok_or(overflow)?;
                    merge_staging = merge_staging.max(bytes);
                }
                continue;
            }
            linear |= !p.modules.is_empty();
            moe |= !p.moe.is_empty();
            let tensors = p.modules.iter().flat_map(|m| {
                [m.a.len(), m.b.len(), m.bias.as_ref().map_or(0, Vec::len)]
            }).chain(p.moe.iter().flat_map(|m| [m.a.len(), m.b.len()]));
            let slab = tensors.map(|n| (n * 2).next_multiple_of(256))
                .try_fold(0usize, usize::checked_add).ok_or(overflow)?;
            fixed = fixed.checked_add(slab.max(256)).ok_or(overflow)?;
        }
        let tables = if merge { 1 } else { 1 + specs.len() };
        let lin = self.hooks.len() * size_of::<GpuLoraLinearSlot>();
        let routed = self.moe_hooks.len() * size_of::<GpuLoraMoeSlot>();
        let mut per_row = 0;
        if linear {
            per_row += LoraScratch::bf16_bytes(1);
        }
        if moe {
            let topk = self.moe_hooks.iter().map(|h| h.topk).max().unwrap_or(0);
            per_row += topk * MAX_LORA_RANK * 4;
        }
        fixed = [
            lin.max(48), routed.max(64),
            lin.checked_mul(tables).ok_or(overflow)?.max(64),
            routed.checked_mul(tables).ok_or(overflow)?.max(64),
            LoraScratch::f32_bytes(),
            if linear { 0 } else { LoraScratch::bf16_bytes(1) },
            if moe { 0 } else { 64 },
        ].into_iter().try_fold(fixed, usize::checked_add).ok_or(overflow)?;
        Ok(LoraBankBytes { fixed, per_row, merge_staging, linear, moe })
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a hook and returns its id.
    pub fn add(&mut self, desc: LoraHookDesc) -> usize {
        let id = self.hooks.len();
        self.by_key.insert(desc.key.clone(), id);
        self.hooks.push(desc);
        id
    }

    /// Registers a twin of `primary`: same adapter module, its own launch geometry (never
    /// resolved by key, never merged).
    pub fn add_twin(&mut self, primary: usize, mut desc: LoraHookDesc) -> usize {
        let id = self.hooks.len();
        desc.merge = None;
        self.hooks.push(desc);
        self.twins.entry(primary).or_default().push(id);
        id
    }

    /// The primary hook followed by its twins.
    pub fn with_twins(&self, primary: usize) -> Vec<usize> {
        let mut v = vec![primary];
        if let Some(t) = self.twins.get(&primary) {
            v.extend_from_slice(t);
        }
        v
    }

    /// Makes `alias` resolve to the hook registered as `key`.
    pub fn alias(&mut self, alias: &str, key: &str) {
        if let Some(&id) = self.by_key.get(key) {
            self.by_key.insert(alias.to_string(), id);
        }
    }

    pub fn find(&self, key: &str) -> Option<usize> {
        self.by_key.get(key).copied()
    }

    /// Registers a routed-expert hook and returns its MoE hook id.
    pub fn add_moe(&mut self, desc: LoraMoeHookDesc) -> usize {
        let id = self.moe_hooks.len();
        self.moe_by_key.insert(desc.key.clone(), id);
        self.moe_hooks.push(desc);
        id
    }

    pub fn find_moe(&self, key: &str) -> Option<usize> {
        self.moe_by_key.get(key).copied()
    }

    pub fn len(&self) -> usize {
        self.hooks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }
}

// =========================================================================================
// Adapter parsing
// =========================================================================================

/// One adapter module resolved to a hook, in padded BF16 layout.
#[derive(Clone, Debug)]
pub struct ParsedLoraModule {
    pub key: String,
    pub hook: usize,
    pub rank: usize,
    /// `[r_pad, in_features]` BF16 bits (rows `rank..r_pad` zero).
    pub a: Vec<u16>,
    /// `[out_rows, r_pad]` BF16 bits (cols `rank..r_pad` zero).
    pub b: Vec<u16>,
    pub bias: Option<Vec<u16>>,
    pub out_rows: usize,
    pub scale: f32,
}

/// One routed-expert projection in canonical padded BF16 layout.
#[derive(Clone, Debug)]
pub struct ParsedMoeModule {
    pub key: String,
    pub hook: usize,
    pub rank: usize,
    /// Expert slices of `a` / `b` (1 = shared by every expert).
    pub ea: usize,
    pub eb: usize,
    /// `[ea, r_pad, in_features]`.
    pub a: Vec<u16>,
    /// `[eb, out_rows, r_pad]`.
    pub b: Vec<u16>,
    pub out_rows: usize,
    pub scale: f32,
}

#[derive(Clone, Debug)]
pub struct ParsedLoraAdapter {
    pub info: LoraAdapterInfo,
    pub modules: Vec<ParsedLoraModule>,
    pub moe: Vec<ParsedMoeModule>,
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return 0x7FC0;
    }
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: normalise
            let mut e2 = -14i32;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (((e2 + 127) as u32) << 23) | ((m2 & 0x3FF) << 13)
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Any supported float tensor -> row-major BF16 bits.
fn to_bf16_bits(view: &crate::safetensors::TensorView<'_>) -> Result<Vec<u16>, String> {
    use crate::safetensors::DType;
    let d = view.data;
    Ok(match view.meta.dtype {
        DType::BF16 => d.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect(),
        DType::F16 => d
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32_to_bf16_bits(f16_to_f32(u16::from_le_bytes(c))))
            .collect(),
        DType::F32 => d
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32_to_bf16_bits(f32::from_le_bytes(c)))
            .collect(),
        other => {
            return Err(format!(
                "LoRA tensor {} has unsupported dtype {other:?} (BF16 / F16 / F32)",
                view.meta.name
            ))
        }
    })
}

fn transpose(v: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut t = vec![0u16; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = v[r * cols + c];
        }
    }
    t
}

#[derive(Default)]
struct RawModule {
    a: Option<(Vec<usize>, Vec<u16>)>,
    b: Option<(Vec<usize>, Vec<u16>)>,
    bias: Option<Vec<u16>>,
}

/// Parses and validates an adapter directory against `registry`. `merge` selects the
/// static-merge requirements (every target needs a merge destination, no `lora_B.bias`).
pub fn parse_lora_adapter(
    spec: &LoraAdapterSpec,
    registry: &LoraHookRegistry,
    merge: bool,
) -> Result<ParsedLoraAdapter, String> {
    let dir = &spec.dir;
    let cfg = PeftConfig::from_dir(dir)?;
    let archive =
        crate::safetensors::SafetensorsArchive::open(dir.join("adapter_model.safetensors"))?;
    let mut raw: HashMap<String, RawModule> = HashMap::new();
    let mut names: Vec<&str> = archive.names().collect();
    names.sort_unstable();
    for name in names {
        let (key, part) = normalize_lora_tensor(name)?;
        let view = archive.get(name)?;
        let bits = to_bf16_bits(&view)?;
        let shape = view.meta.shape.clone();
        let m = raw.entry(key).or_default();
        match part {
            LoraPart::A => m.a = Some((shape, bits)),
            LoraPart::B => m.b = Some((shape, bits)),
            LoraPart::BBias => m.bias = Some(bits),
        }
    }
    let expert_keys: Vec<String> = raw
        .keys()
        .filter(|k| split_expert_key(k).is_some())
        .cloned()
        .collect();
    if merge && !expert_keys.is_empty() {
        return Err(MOE_MERGE_ERR.into());
    }
    let expert_raw: Vec<(String, RawModule)> = expert_keys
        .into_iter()
        .map(|k| {
            let m = raw.remove(&k).expect("present");
            (k, m)
        })
        .collect();
    let moe = parse_expert_modules(expert_raw, registry, &cfg, spec)?;
    // fused shared-expert gate_up_proj -> gate_proj + up_proj (shared A, split B rows)
    let fused: Vec<String> = raw
        .keys()
        .filter(|k| k.ends_with(".gate_up_proj") && registry.find(k).is_none())
        .cloned()
        .collect();
    for key in fused {
        let m = raw.remove(&key).expect("present");
        let base = key.trim_end_matches("gate_up_proj");
        let (Some((ashape, a)), Some((bshape, b))) = (m.a, m.b) else {
            return Err(format!("LoRA module {key:?} is missing lora_A or lora_B"));
        };
        if bshape.len() != 2 || bshape[0] % 2 != 0 {
            return Err(format!("fused {key:?} lora_B shape {bshape:?} is not [2 I, r]"));
        }
        let half = bshape[0] / 2;
        let cols = bshape[1];
        for (i, name) in ["gate_proj", "up_proj"].iter().enumerate() {
            let rows = b[i * half * cols..(i + 1) * half * cols].to_vec();
            let bias = m.bias.as_ref().map(|v| v[i * half..(i + 1) * half].to_vec());
            raw.insert(
                format!("{base}{name}"),
                RawModule {
                    a: Some((ashape.clone(), a.clone())),
                    b: Some((vec![half, cols], rows)),
                    bias,
                },
            );
        }
    }
    let mut keys: Vec<String> = raw.keys().cloned().collect();
    keys.sort();
    let mut modules = Vec::with_capacity(keys.len());
    let mut max_rank = 0usize;
    let mut gpu_bytes = 0usize;
    for key in keys {
        let m = &raw[&key];
        let Some(hook) = registry.find(&key) else {
            return Err(format!(
                "LoRA target module {key:?} is not supported by this model (adapter {:?})",
                spec.name
            ));
        };
        let desc = &registry.hooks[hook];
        if merge && desc.merge.is_none() {
            return Err(format!("LoRA target {key:?} cannot be statically merged (--lora-merge)"));
        }
        if !merge && !desc.dynamic {
            return Err(format!(
                "LoRA target {key:?} is only supported statically merged: load with --lora-merge"
            ));
        }
        let (Some((ashape, a)), Some((bshape, b))) = (&m.a, &m.b) else {
            return Err(format!("LoRA module {key:?} is missing lora_A or lora_B"));
        };
        if ashape.len() != 2 || bshape.len() != 2 {
            return Err(format!("LoRA module {key:?} has non-2D lora_A / lora_B"));
        }
        let k = desc.in_features;
        // lora_A is [r, K]; fan_in_fan_out checkpoints may store [K, r] (and B as [r, N]).
        let (rank, a) = if ashape[1] == k {
            (ashape[0], a.clone())
        } else if cfg.fan_in_fan_out && ashape[0] == k {
            (ashape[1], transpose(a, ashape[0], ashape[1]))
        } else {
            return Err(format!(
                "LoRA module {key:?} lora_A shape {ashape:?} does not match in_features {k}"
            ));
        };
        let (out_rows, b) = if bshape[1] == rank {
            (bshape[0], b.clone())
        } else if cfg.fan_in_fan_out && bshape[0] == rank {
            (bshape[1], transpose(b, bshape[0], bshape[1]))
        } else {
            return Err(format!("LoRA module {key:?} lora_B shape {bshape:?} does not match rank {rank}"));
        };
        if rank == 0 || rank > MAX_LORA_RANK {
            return Err(format!("LoRA module {key:?} rank {rank} out of range 1..={MAX_LORA_RANK}"));
        }
        if out_rows == 0 || out_rows > desc.out_rows {
            return Err(format!(
                "LoRA module {key:?} has {out_rows} output rows (target allows {})",
                desc.out_rows
            ));
        }
        if let Some(bias) = &m.bias {
            if bias.len() != out_rows {
                return Err(format!("LoRA module {key:?} lora_B.bias length {} != {out_rows}", bias.len()));
            }
            if merge {
                return Err(format!(
                    "LoRA module {key:?} has lora_B.bias, which cannot be merged into a bias-free \
                     linear; load it dynamically (without --lora-merge)"
                ));
            }
        }
        let rp = pad_rank(rank);
        let mut ap = vec![0u16; rp * k];
        ap[..rank * k].copy_from_slice(&a);
        let mut bp = vec![0u16; out_rows * rp];
        for n in 0..out_rows {
            bp[n * rp..n * rp + rank].copy_from_slice(&b[n * rank..(n + 1) * rank]);
        }
        max_rank = max_rank.max(rank);
        gpu_bytes += (ap.len() + bp.len() + m.bias.as_ref().map_or(0, |v| v.len())) * 2;
        modules.push(ParsedLoraModule {
            scale: cfg.scale_for(&key, rank, spec.scale),
            key,
            hook,
            rank,
            a: ap,
            b: bp,
            bias: m.bias.clone(),
            out_rows,
        });
    }
    if modules.is_empty() && moe.is_empty() {
        return Err(format!(
            "LoRA adapter {:?} has no lora_A / lora_B tensors",
            spec.name
        ));
    }
    for m in &moe {
        max_rank = max_rank.max(m.rank);
        gpu_bytes += (m.a.len() + m.b.len()) * 2;
    }
    let info = LoraAdapterInfo {
        name: spec.name.clone(),
        dir: dir.clone(),
        base_model: cfg.base_model_name_or_path.clone(),
        rank: max_rank,
        alpha: cfg.lora_alpha,
        use_rslora: cfg.use_rslora,
        user_scale: spec.scale,
        num_modules: modules.len() + moe.len(),
        gpu_bytes,
        fingerprint: compute_adapter_fingerprint(dir, spec.scale)?,
    };
    Ok(ParsedLoraAdapter { info, modules, moe })
}

/// Error of `--lora-merge` on an adapter with routed-expert tensors.
pub const MOE_MERGE_ERR: &str =
    "--lora-merge cannot fuse routed 4-bit/MXFP8 MoE expert LoRAs; omit \
     --lora-merge to run them via the dynamic BF16 side-branch";

/// `layers.L.mlp.experts[.rest]` -> `("layers.L.mlp", "rest")`.
fn split_expert_key(key: &str) -> Option<(&str, &str)> {
    for (i, _) in key.match_indices(".experts") {
        let rest = &key[i + ".experts".len()..];
        if rest.is_empty() {
            return Some((&key[..i], ""));
        }
        if let Some(r) = rest.strip_prefix('.') {
            return Some((&key[..i], r));
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ExpertProj {
    Gate,
    Up,
    Down,
    GateUp,
}

impl ExpertProj {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "gate_proj" | "w1" => Self::Gate,
            "up_proj" | "w3" => Self::Up,
            "down_proj" | "w2" => Self::Down,
            "gate_up_proj" => Self::GateUp,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
            Self::GateUp => "gate_up_proj",
        }
    }
}

/// Unpadded canonical expert LoRA: `a [ea, rank, k]`, `b [eb, n, rank]`.
struct ExpertCanon {
    ea: usize,
    eb: usize,
    rank: usize,
    k: usize,
    n: usize,
    a: Vec<u16>,
    b: Vec<u16>,
}

/// Geometry of one expert group: `(E, H, I)`.
fn expert_geometry(
    registry: &LoraHookRegistry,
    group: &str,
    key: &str,
) -> Result<(usize, usize, usize), String> {
    let find = |p: &str| {
        registry
            .find_moe(&format!("{group}.experts.{p}"))
            .map(|i| &registry.moe_hooks[i])
    };
    match (find("gate_proj"), find("down_proj")) {
        (Some(g), Some(d)) => Ok((g.n_experts, g.in_features, d.in_features)),
        _ => Err(format!(
            "LoRA target module {key:?} (routed experts) is not supported by this model"
        )),
    }
}

/// Expected `(K, N)` of a routed-expert projection.
fn expert_kn(p: ExpertProj, h: usize, inter: usize) -> (usize, usize) {
    match p {
        ExpertProj::Gate | ExpertProj::Up => (h, inter),
        ExpertProj::GateUp => (h, 2 * inter),
        ExpertProj::Down => (inter, h),
    }
}

/// Transposes each of `e` `[rows, cols]` slices.
fn transpose_slices(v: &[u16], e: usize, rows: usize, cols: usize) -> Vec<u16> {
    (0..e)
        .flat_map(|x| transpose(&v[x * rows * cols..(x + 1) * rows * cols], rows, cols))
        .collect()
}

fn parse_expert_modules(
    raw: Vec<(String, RawModule)>,
    registry: &LoraHookRegistry,
    cfg: &PeftConfig,
    spec: &LoraAdapterSpec,
) -> Result<Vec<ParsedMoeModule>, String> {
    use std::collections::BTreeMap;
    type PerExpert = BTreeMap<usize, ((Vec<usize>, Vec<u16>), (Vec<usize>, Vec<u16>))>;
    let mut per_expert: BTreeMap<(String, ExpertProj), PerExpert> = BTreeMap::new();
    let mut canon: BTreeMap<(String, ExpertProj), ExpertCanon> = BTreeMap::new();
    let put = |canon: &mut BTreeMap<(String, ExpertProj), ExpertCanon>,
               group: &str,
               p: ExpertProj,
               c: ExpertCanon| {
        if canon.insert((group.to_string(), p), c).is_some() {
            return Err(format!(
                "LoRA adapter {:?} has duplicate routed-expert tensors for {group}.experts.{}",
                spec.name,
                p.name()
            ));
        }
        Ok(())
    };
    let expert_major = cfg.expert_major_b()?;
    for (key, m) in raw {
        let (group, rest) = split_expert_key(&key).expect("expert key");
        if m.bias.is_some() {
            return Err(format!(
                "routed-expert LoRA module {key:?} has lora_B.bias (not supported)"
            ));
        }
        let (Some(a), Some(b)) = (m.a, m.b) else {
            return Err(format!("LoRA module {key:?} is missing lora_A or lora_B"));
        };
        let (e_n, h, inter) = expert_geometry(registry, group, &key)?;
        let segs: Vec<&str> = if rest.is_empty() {
            Vec::new()
        } else {
            rest.split('.').collect()
        };
        // (1) per-expert 2D
        if let Some(Ok(e)) = segs.first().map(|s| s.parse::<usize>()) {
            let p = (segs.len() == 2)
                .then(|| ExpertProj::parse(segs[1]))
                .flatten()
                .ok_or_else(|| format!("unsupported routed-expert LoRA module {key:?}"))?;
            if e >= e_n {
                return Err(format!(
                    "LoRA module {key:?}: expert {e} out of range (model has {e_n})"
                ));
            }
            per_expert
                .entry((group.to_string(), p))
                .or_default()
                .insert(e, (a, b));
            continue;
        }
        let named = match segs.as_slice() {
            [n] if *n != "base_layer" => Some(
                ExpertProj::parse(n)
                    .ok_or_else(|| format!("unsupported routed-expert LoRA module {key:?}"))?,
            ),
            s if s.iter().all(|x| *x == "base_layer") => None,
            _ => return Err(format!("unsupported routed-expert LoRA module {key:?}")),
        };
        let ((ashape, a), (bshape, b)) = (a, b);
        if ashape.len() == 3 && bshape.len() == 3 {
            // (2) 3D [E_a, r, K] / [E_b, N, r] (or per-slice transposed [E, K, r] / [E, r, N])
            let p = named
                .ok_or_else(|| format!("3D routed-expert LoRA {key:?} needs a projection name"))?;
            let (k, _) = expert_kn(p, h, inter);
            let ea = ashape[0];
            let (rank, a) = if ashape[2] == k {
                (ashape[1], a)
            } else if ashape[1] == k {
                (ashape[2], transpose_slices(&a, ea, ashape[1], ashape[2]))
            } else {
                return Err(format!(
                    "LoRA module {key:?} lora_A shape {ashape:?} does not match in_features {k}"
                ));
            };
            let eb = bshape[0];
            let (n, b) = if bshape[2] == rank {
                (bshape[1], b)
            } else if bshape[1] == rank {
                (bshape[2], transpose_slices(&b, eb, bshape[1], bshape[2]))
            } else {
                return Err(format!(
                    "LoRA module {key:?} lora_B shape {bshape:?} does not match rank {rank}"
                ));
            };
            put(
                &mut canon,
                group,
                p,
                ExpertCanon {
                    ea,
                    eb,
                    rank,
                    k,
                    n,
                    a,
                    b,
                },
            )?;
        } else if ashape.len() == 2 && bshape.len() == 2 {
            // (3) packed A [E r, K] (grouped by expert), B [N, E r]
            let (k, n) = (ashape[1], bshape[0]);
            let p = match named {
                Some(p) => p,
                None if (k, n) == (h, 2 * inter) => ExpertProj::GateUp,
                None if (k, n) == (inter, h) => ExpertProj::Down,
                None => {
                    return Err(format!(
                        "packed routed-expert LoRA {key:?}: (K, N) = ({k}, {n}) is neither gate_up ({h}, {}) nor down ({inter}, {h})",
                        2 * inter
                    ))
                }
            };
            let er = ashape[0];
            if er % e_n != 0 || bshape[1] != er {
                return Err(format!(
                    "packed routed-expert LoRA {key:?}: lora_A {ashape:?} / lora_B {bshape:?} are not [E r, K] / [N, E r] with E = {e_n}"
                ));
            }
            let rank = er / e_n;
            let mut bc = vec![0u16; e_n * n * rank];
            for nn in 0..n {
                for e in 0..e_n {
                    for j in 0..rank {
                        let src = if expert_major {
                            nn * er + e * rank + j
                        } else {
                            nn * er + j * e_n + e
                        };
                        bc[(e * n + nn) * rank + j] = b[src];
                    }
                }
            }
            put(
                &mut canon,
                group,
                p,
                ExpertCanon {
                    ea: e_n,
                    eb: e_n,
                    rank,
                    k,
                    n,
                    a,
                    b: bc,
                },
            )?;
        } else {
            return Err(format!("routed-expert LoRA {key:?}: lora_A {ashape:?} / lora_B {bshape:?} are neither 2D nor 3D"));
        }
    }
    for ((group, p), experts) in per_expert {
        let (e_n, _, _) = expert_geometry(registry, &group, &group)?;
        let (_, ((ash, _), (bsh, _))) = experts.iter().next().expect("non-empty");
        if ash.len() != 2 || bsh.len() != 2 {
            return Err(format!(
                "per-expert LoRA {group}.experts.*.{} must be 2D",
                p.name()
            ));
        }
        let (rank, k, n) = (ash[0], ash[1], bsh[0]);
        let mut a = vec![0u16; e_n * rank * k];
        let mut b = vec![0u16; e_n * n * rank];
        for (&e, ((ashape, av), (bshape, bv))) in &experts {
            if ashape[..] != [rank, k] || bshape[..] != [n, rank] {
                return Err(format!(
                    "per-expert LoRA {group}.experts.{e}.{}: shapes {ashape:?} / {bshape:?} differ from expert 0's [{rank}, {k}] / [{n}, {rank}]",
                    p.name()
                ));
            }
            a[e * rank * k..(e + 1) * rank * k].copy_from_slice(av);
            b[e * n * rank..(e + 1) * n * rank].copy_from_slice(bv);
        }
        put(
            &mut canon,
            &group,
            p,
            ExpertCanon {
                ea: e_n,
                eb: e_n,
                rank,
                k,
                n,
                a,
                b,
            },
        )?;
    }
    // fused gate_up: B rows [gate; up], A shared
    let fused: Vec<(String, ExpertProj)> = canon
        .keys()
        .filter(|(_, p)| *p == ExpertProj::GateUp)
        .cloned()
        .collect();
    for key in fused {
        let c = canon.remove(&key).expect("present");
        if !c.n.is_multiple_of(2) {
            return Err(format!(
                "fused {}.experts.gate_up_proj has odd N = {}",
                key.0, c.n
            ));
        }
        let half = c.n / 2;
        for (i, p) in [ExpertProj::Gate, ExpertProj::Up].into_iter().enumerate() {
            let mut b = Vec::with_capacity(c.eb * half * c.rank);
            for e in 0..c.eb {
                let base = (e * c.n + i * half) * c.rank;
                b.extend_from_slice(&c.b[base..base + half * c.rank]);
            }
            put(
                &mut canon,
                &key.0,
                p,
                ExpertCanon {
                    a: c.a.clone(),
                    b,
                    n: half,
                    ..c
                },
            )?;
        }
    }
    let mut out = Vec::with_capacity(canon.len());
    for ((group, p), c) in canon {
        let key = format!("{group}.experts.{}", p.name());
        let hook = registry.find_moe(&key).ok_or_else(|| {
            format!("LoRA target module {key:?} (routed experts) is not supported by this model")
        })?;
        let d = &registry.moe_hooks[hook];
        if c.rank == 0 || c.rank > MAX_LORA_RANK {
            return Err(format!(
                "LoRA module {key:?} rank {} out of range 1..={MAX_LORA_RANK}",
                c.rank
            ));
        }
        if c.k != d.in_features {
            return Err(format!(
                "LoRA module {key:?} in_features {} != {}",
                c.k, d.in_features
            ));
        }
        if c.n == 0 || c.n > d.out_rows {
            return Err(format!(
                "LoRA module {key:?} has {} output rows (target allows {})",
                c.n, d.out_rows
            ));
        }
        for (what, ex) in [("lora_A", c.ea), ("lora_B", c.eb)] {
            if ex != 1 && ex != d.n_experts {
                return Err(format!(
                    "LoRA module {key:?} {what} has {ex} expert slices (expected 1 or {})",
                    d.n_experts
                ));
            }
        }
        let rp = pad_rank(c.rank);
        let mut a = vec![0u16; c.ea * rp * c.k];
        for e in 0..c.ea {
            let src = &c.a[e * c.rank * c.k..(e + 1) * c.rank * c.k];
            a[e * rp * c.k..e * rp * c.k + c.rank * c.k].copy_from_slice(src);
        }
        let mut b = vec![0u16; c.eb * c.n * rp];
        for row in 0..c.eb * c.n {
            b[row * rp..row * rp + c.rank].copy_from_slice(&c.b[row * c.rank..(row + 1) * c.rank]);
        }
        out.push(ParsedMoeModule {
            scale: cfg.scale_for(&key, c.rank, spec.scale),
            key,
            hook,
            rank: c.rank,
            ea: c.ea,
            eb: c.eb,
            a,
            b,
            out_rows: c.n,
        });
    }
    Ok(out)
}

// =========================================================================================
// GPU bank
// =========================================================================================

struct LoadedAdapter {
    table: Vec<GpuLoraLinearSlot>,
    moe_table: Vec<GpuLoraMoeSlot>,
    _slab: DeviceBuffer,
}

/// Device-resident LoRA adapters of one engine.
pub struct LoraBank {
    kernels: LoraKernels,
    hooks: Vec<LoraHookDesc>,
    base_table: Vec<GpuLoraLinearSlot>,
    adapters: Vec<LoadedAdapter>,
    infos: Vec<LoraAdapterInfo>,
    /// `d_active_lora`: `[hooks]` slots read by every LoRA launch.
    active: DeviceBuffer,
    /// Largest rank any loaded adapter has per hook (0 = hook never launched).
    hook_rmax: Vec<usize>,
    tmp_f32: DeviceBuffer,
    tmp_bf16: DeviceBuffer,
    max_rows: usize,
    active_fp: Selection,
    merged: bool,
    moe_hooks: Vec<LoraMoeHookDesc>,
    base_moe: Vec<GpuLoraMoeSlot>,
    /// `[moe_hooks]` active routed-expert slots.
    active_moe: DeviceBuffer,
    moe_rmax: Vec<usize>,
    /// `[max_rows * topk, 128]` f32 shrink scratch of the routed-expert hooks.
    moe_tmp: DeviceBuffer,
    moe_rows: usize,
    /// `[adapters + 1, hooks]` / `[adapters + 1, moe_hooks]` (row 0 = base), static after load.
    all_linear: DeviceBuffer,
    all_moe: DeviceBuffer,
}

fn ce(err: CudaError) -> String {
    err.to_string()
}

fn u16_bytes(v: &[u16]) -> &[u8] {
    // SAFETY: plain u16 scalars, read-only view.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

impl LoraBank {
    #[cfg(test)]
    pub(crate) fn resident_bytes(&self) -> usize {
        let buffers = [
            &self.active, &self.tmp_f32, &self.tmp_bf16, &self.active_moe,
            &self.moe_tmp, &self.all_linear, &self.all_moe,
        ];
        buffers.into_iter().chain(self.adapters.iter().map(|a| &a._slab))
            .map(DeviceBuffer::len_bytes).sum()
    }

    /// Parses every adapter and either uploads them for dynamic use (active adapter: base)
    /// or, with `merge_static` (exactly one adapter), merges it into the registry's merge
    /// targets on `stream` and keeps no side branch.
    pub fn load(
        registry: &LoraHookRegistry,
        specs: &[LoraAdapterSpec],
        merge_static: bool,
        stream: &CudaStream,
        max_rows: usize,
    ) -> Result<Self, String> {
        Self::load_impl(registry, specs, merge_static, true, stream, max_rows)
    }

    /// The bank of an engine whose (shared) weights another engine already merged `specs[0]`
    /// into with [`Self::load`] `merge_static`: validates the adapter and reports it as the
    /// merged one, without merging again.
    pub fn load_premerged(
        registry: &LoraHookRegistry,
        specs: &[LoraAdapterSpec],
        stream: &CudaStream,
    ) -> Result<Self, String> {
        Self::load_impl(registry, specs, true, false, stream, 1)
    }

    fn load_impl(
        registry: &LoraHookRegistry,
        specs: &[LoraAdapterSpec],
        merge_static: bool,
        apply_merge: bool,
        stream: &CudaStream,
        max_rows: usize,
    ) -> Result<Self, String> {
        if merge_static && specs.len() != 1 {
            return Err(format!(
                "--lora-merge statically merges exactly one adapter ({} given)",
                specs.len()
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for s in specs {
            if !seen.insert(s.name.as_str()) {
                return Err(format!("duplicate LoRA adapter name {:?}", s.name));
            }
        }
        let kernels = LoraKernels::load().map_err(ce)?;
        let hooks = registry.hooks.clone();
        let base_table: Vec<GpuLoraLinearSlot> = hooks
            .iter()
            .map(|h| GpuLoraLinearSlot::inactive(h.in_features, h.row_offset, h.out_rows, h.ld_out))
            .collect();
        let moe_hooks = registry.moe_hooks.clone();
        let base_moe: Vec<GpuLoraMoeSlot> = moe_hooks
            .iter()
            .map(|h| {
                GpuLoraMoeSlot::inactive(h.in_features, h.row_offset, h.out_rows, h.ld_out, h.topk)
            })
            .collect();
        let mut moe_rmax = vec![0usize; moe_hooks.len()];
        let parsed: Vec<ParsedLoraAdapter> = specs
            .iter()
            .map(|s| parse_lora_adapter(s, registry, merge_static))
            .collect::<Result<_, _>>()?;
        let mut hook_rmax = vec![0usize; hooks.len()];
        let mut adapters = Vec::new();
        let mut infos = Vec::new();
        let mut active_fp = BASE_ADAPTER_FP;
        if merge_static {
            let p = &parsed[0];
            for m in p.modules.iter().filter(|_| apply_merge) {
                merge_module(&kernels, stream, &hooks[m.hook], m)?;
            }
            stream.synchronize().map_err(ce)?;
            active_fp = p.info.fingerprint;
            infos.push(p.info.clone());
        } else {
            for p in &parsed {
                // one slab per adapter: [A | B | bias] per module, 256-byte aligned
                let align = |x: usize| x.div_ceil(256) * 256;
                let mut offs = Vec::with_capacity(p.modules.len());
                let mut total = 0usize;
                for m in &p.modules {
                    let a_off = total;
                    total = align(total + m.a.len() * 2);
                    let b_off = total;
                    total = align(total + m.b.len() * 2);
                    let bias_off = total;
                    total = align(total + m.bias.as_ref().map_or(0, |v| v.len() * 2));
                    offs.push((a_off, b_off, bias_off));
                }
                let mut moe_offs = Vec::with_capacity(p.moe.len());
                for m in &p.moe {
                    let a_off = total;
                    total = align(total + m.a.len() * 2);
                    let b_off = total;
                    total = align(total + m.b.len() * 2);
                    moe_offs.push((a_off, b_off));
                }
                let mut host = vec![0u8; total.max(256)];
                for (m, &(ao, bo, bio)) in p.modules.iter().zip(&offs) {
                    host[ao..ao + m.a.len() * 2].copy_from_slice(u16_bytes(&m.a));
                    host[bo..bo + m.b.len() * 2].copy_from_slice(u16_bytes(&m.b));
                    if let Some(bias) = &m.bias {
                        host[bio..bio + bias.len() * 2].copy_from_slice(u16_bytes(bias));
                    }
                }
                for (m, &(ao, bo)) in p.moe.iter().zip(&moe_offs) {
                    host[ao..ao + m.a.len() * 2].copy_from_slice(u16_bytes(&m.a));
                    host[bo..bo + m.b.len() * 2].copy_from_slice(u16_bytes(&m.b));
                }
                let mut slab = DeviceBuffer::alloc(host.len()).map_err(ce)?;
                slab.copy_from_host(&host, stream).map_err(ce)?;
                stream.synchronize().map_err(ce)?;
                let base = slab.as_device_ptr();
                let mut table = base_table.clone();
                for (m, &(ao, bo, bio)) in p.modules.iter().zip(&offs) {
                    for hid in registry.with_twins(m.hook) {
                        let h = &hooks[hid];
                        table[hid] = GpuLoraLinearSlot {
                            a_ptr: base + ao as u64,
                            b_ptr: base + bo as u64,
                            bias_ptr: if m.bias.is_some() { base + bio as u64 } else { 0 },
                            rank: m.rank as i32,
                            in_features: h.in_features as i32,
                            row_offset: h.row_offset as i32,
                            out_rows: m.out_rows as i32,
                            ld_out: h.ld_out as i32,
                            scale: m.scale,
                        };
                        hook_rmax[hid] = hook_rmax[hid].max(m.rank);
                    }
                }
                let mut moe_table = base_moe.clone();
                for (m, &(ao, bo)) in p.moe.iter().zip(&moe_offs) {
                    let h = &moe_hooks[m.hook];
                    let rp = pad_rank(m.rank);
                    moe_table[m.hook] = GpuLoraMoeSlot {
                        a_ptr: base + ao as u64,
                        b_ptr: base + bo as u64,
                        a_expert_stride: if m.ea == 1 {
                            0
                        } else {
                            (rp * h.in_features) as i64
                        },
                        b_expert_stride: if m.eb == 1 {
                            0
                        } else {
                            (m.out_rows * rp) as i64
                        },
                        rank: m.rank as i32,
                        in_features: h.in_features as i32,
                        row_offset: h.row_offset as i32,
                        out_rows: m.out_rows as i32,
                        ld_out: h.ld_out as i32,
                        topk: h.topk as i32,
                        scale: m.scale,
                        _pad: 0,
                    };
                    moe_rmax[m.hook] = moe_rmax[m.hook].max(m.rank);
                }
                adapters.push(LoadedAdapter {
                    table,
                    moe_table,
                    _slab: slab,
                });
                infos.push(p.info.clone());
            }
        }
        let mut active = DeviceBuffer::alloc((hooks.len() * 48).max(48)).map_err(ce)?;
        active
            .copy_from_host(slots_as_bytes(&base_table), stream)
            .map_err(ce)?;
        let any = hook_rmax.iter().any(|&r| r > 0);
        let tmp_f32 = DeviceBuffer::alloc(LoraScratch::f32_bytes()).map_err(ce)?;
        let rows = if any { max_rows } else { 1 };
        let tmp_bf16 = DeviceBuffer::alloc(LoraScratch::bf16_bytes(rows)).map_err(ce)?;
        let upload = |bytes: &[u8]| -> Result<DeviceBuffer, String> {
            let mut d = DeviceBuffer::alloc(bytes.len().max(64)).map_err(ce)?;
            if !bytes.is_empty() {
                d.copy_from_host(bytes, stream).map_err(ce)?;
            }
            Ok(d)
        };
        let mut all_lin = base_table.clone();
        let mut all_moe = base_moe.clone();
        for a in &adapters {
            all_lin.extend_from_slice(&a.table);
            all_moe.extend_from_slice(&a.moe_table);
        }
        let all_linear = upload(slots_as_bytes(&all_lin))?;
        let all_moe = upload(moe_slots_as_bytes(&all_moe))?;
        let active_moe = upload(moe_slots_as_bytes(&base_moe))?;
        let moe_rows = if moe_rmax.iter().any(|&r| r > 0) {
            max_rows
        } else {
            0
        };
        let topk_max = moe_hooks.iter().map(|h| h.topk).max().unwrap_or(0);
        let moe_tmp =
            DeviceBuffer::alloc((moe_rows * topk_max * MAX_LORA_RANK * 4).max(64)).map_err(ce)?;
        stream.synchronize().map_err(ce)?;
        Ok(Self {
            kernels,
            hooks,
            base_table,
            adapters,
            infos,
            active,
            hook_rmax,
            tmp_f32,
            tmp_bf16,
            max_rows: rows,
            active_fp: Selection { last: active_fp, dirty: false },
            merged: merge_static,
            moe_hooks,
            base_moe,
            active_moe,
            moe_rmax,
            moe_tmp,
            moe_rows,
            all_linear,
            all_moe,
        })
    }

    pub fn num_linear_hooks(&self) -> usize {
        self.hooks.len()
    }

    pub fn num_moe_hooks(&self) -> usize {
        self.moe_hooks.len()
    }

    /// Whether any loaded adapter adapts routed-expert hook `hook`.
    pub fn moe_hooked(&self, hook: usize) -> bool {
        self.moe_rmax.get(hook).is_some_and(|&r| r > 0)
    }

    pub fn any_moe_hooked(&self) -> bool {
        self.moe_rmax.iter().any(|&r| r > 0)
    }

    /// Device address of routed-expert hook `hook`'s active slot.
    pub fn moe_slot_ptr(&self, hook: usize) -> u64 {
        self.active_moe.as_device_ptr() + (hook * std::mem::size_of::<GpuLoraMoeSlot>()) as u64
    }

    /// [`Self::apply`] with per-row adapters: `rows` is a device `[m] u32` adapter-row array
    /// (0 = base, `i + 1` = adapter `i`); `rows == 0` uses the active slot.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_rows(
        &self,
        stream: &CudaStream,
        hook: usize,
        rows: u64,
        x: u64,
        ldx: usize,
        y: u64,
        m: usize,
        out: LoraOut,
    ) -> Result<(), String> {
        if rows == 0 {
            return self.apply(stream, hook, x, ldx, y, m, out).map_err(ce);
        }
        if !self.is_hooked(hook) {
            return Ok(());
        }
        let h = &self.hooks[hook];
        let sc = self.scratch();
        let elem = if matches!(out, LoraOut::F32Add) { 4 } else { 2 };
        let mut r0 = 0usize;
        while r0 < m {
            let c = (m - r0).min(8);
            let sel = RowAdapters {
                rows: rows + (r0 * 4) as u64,
                all_slots: self.all_linear.as_device_ptr(),
                stride: self.hooks.len(),
                hook,
            };
            self.kernels
                .apply_rows(
                    stream,
                    &sel,
                    x + (r0 * ldx * 2) as u64,
                    ldx,
                    y + (r0 * h.ld_out * elem) as u64,
                    c,
                    self.hook_rmax[hook],
                    h.out_rows,
                    out,
                    &sc,
                )
                .map_err(ce)?;
            r0 += c;
        }
        Ok(())
    }

    /// Routed-expert LoRA of `hook` over the `n_tok * topk` slots of `topk_ids` (see
    /// [`LoraKernels::moe_apply`]); `rows` (device `[n_tok] u32`, 0 = active slot) selects
    /// per-token adapters. `PairWrite` always launches (it zero-fills inactive rows); other
    /// modes launch only when an adapter adapts `hook`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_moe(
        &self,
        stream: &CudaStream,
        hook: usize,
        rows: u64,
        x: u64,
        ldx: usize,
        x_per_pair: bool,
        topk_ids: u64,
        n_tok: usize,
        y: u64,
        out: MoeOut,
    ) -> Result<(), String> {
        if n_tok == 0 || (out != MoeOut::PairWrite && !self.moe_hooked(hook)) {
            return Ok(());
        }
        if n_tok > self.moe_rows {
            return Err(format!(
                "MoE LoRA launch of {n_tok} tokens exceeds the bank's {} rows",
                self.moe_rows
            ));
        }
        let h = &self.moe_hooks[hook];
        let sel = (rows != 0).then(|| RowAdapters {
            rows,
            all_slots: self.all_moe.as_device_ptr(),
            stride: self.moe_hooks.len(),
            hook,
        });
        self.kernels
            .moe_apply(
                stream,
                self.moe_slot_ptr(hook),
                sel.as_ref(),
                x,
                ldx,
                x_per_pair,
                topk_ids,
                h.topk,
                n_tok,
                y,
                self.moe_rmax[hook],
                h.out_rows,
                out,
                self.moe_tmp.as_device_ptr(),
            )
            .map_err(ce)
    }

    pub fn kernels(&self) -> &LoraKernels {
        &self.kernels
    }

    pub fn infos(&self) -> &[LoraAdapterInfo] {
        &self.infos
    }

    pub fn is_merged(&self) -> bool {
        self.merged
    }

    pub fn active_fingerprint(&self) -> AdapterFingerprint {
        self.active_fp.last
    }

    /// Whether any loaded adapter adapts `hook` (only those hooks launch kernels).
    pub fn is_hooked(&self, hook: usize) -> bool {
        self.hook_rmax.get(hook).is_some_and(|&r| r > 0)
    }

    /// Whether any hook is adapted (dynamic mode with at least one module).
    pub fn any_hooked(&self) -> bool {
        self.hook_rmax.iter().any(|&r| r > 0)
    }

    /// Device address of `hook`'s active slot.
    pub fn slot_ptr(&self, hook: usize) -> u64 {
        self.active.as_device_ptr() + (hook * 48) as u64
    }

    pub fn scratch(&self) -> LoraScratch {
        LoraScratch {
            tmp_f32: self.tmp_f32.as_device_ptr(),
            tmp_bf16: self.tmp_bf16.as_device_ptr(),
            max_rows: self.max_rows,
        }
    }

    /// `y[m, off + n] (+)= scale (B A x_m + bias)` through the active slot of `hook`
    /// (unhooked adds are skipped, unhooked writes clear the destination).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        stream: &CudaStream,
        hook: usize,
        x: u64,
        ldx: usize,
        y: u64,
        m: usize,
        out: LoraOut,
    ) -> Result<(), CudaError> {
        self.apply_grouped(stream, x, ldx, m, [(hook, y, out)])
    }

    /// Group by invariant hook geometry only. Even a never-adapted write hook
    /// must clear its half of a shared delta buffer on every replay.
    pub fn apply_grouped(
        &self,
        stream: &CudaStream,
        x: u64,
        ldx: usize,
        m: usize,
        hooks: impl IntoIterator<Item = (usize, u64, LoraOut)>,
    ) -> Result<(), CudaError> {
        let mut group = [LoraProjection {
            slot_dev: 0,
            y: 0,
            out: LoraOut::Bf16Add,
            r_max: 0,
            row_offset: 0,
            out_rows: 0,
            ld_out: 0,
        }; LORA_GROUP_MAX];
        let mut count = 0;
        for (id, y, out) in hooks {
            if !self.is_hooked(id) && out != LoraOut::Bf16Write {
                continue;
            }
            let h = &self.hooks[id];
            group[count] = LoraProjection {
                slot_dev: self.slot_ptr(id),
                y,
                out,
                r_max: self.hook_rmax[id],
                row_offset: h.row_offset,
                out_rows: h.out_rows,
                ld_out: h.ld_out,
            };
            count += 1;
            if count == LORA_GROUP_MAX {
                self.kernels
                    .apply_grouped(stream, x, ldx, m, &group, &self.scratch())?;
                count = 0;
            }
        }
        if count > 0 {
            self.kernels
                .apply_grouped(stream, x, ldx, m, &group[..count], &self.scratch())?;
        }
        Ok(())
    }

    /// Activates `name` (`None` = base) by copying its slot table into `d_active_lora` on
    /// `stream`. Captured graphs stay valid.
    pub fn select(&mut self, name: Option<&str>, stream: &CudaStream) -> Result<AdapterFingerprint, String> {
        if self.merged {
            return match name {
                None => Err("cannot deselect a statically merged LoRA".into()),
                Some(n) if n == self.infos[0].name => Ok(self.active_fp.last),
                Some(n) => Err(format!("model_not_found: LoRA adapter {n:?} is not loaded")),
            };
        }
        let (table, moe_table, fp) = match name {
            None => (&self.base_table, &self.base_moe, BASE_ADAPTER_FP),
            Some(n) => {
                let Some(i) = self.infos.iter().position(|a| a.name == n) else {
                    return Err(format!("model_not_found: LoRA adapter {n:?} is not loaded"));
                };
                let a = &self.adapters[i];
                (&a.table, &a.moe_table, self.infos[i].fingerprint)
            }
        };
        self.active_fp.update(fp, || {
            self.active
                .copy_from_host(slots_as_bytes(table), stream)
                .map_err(ce)?;
            if !moe_table.is_empty() {
                self.active_moe
                    .copy_from_host(moe_slots_as_bytes(moe_table), stream)
                    .map_err(ce)?;
            }
            Ok(())
        })?;
        Ok(fp)
    }
}

fn merge_module(
    k: &LoraKernels,
    stream: &CudaStream,
    hook: &LoraHookDesc,
    m: &ParsedLoraModule,
) -> Result<(), String> {
    let t = hook.merge.expect("validated merge target");
    if t.row_offset + m.out_rows > t.rows_total {
        return Err(format!("LoRA merge of {:?} exceeds the weight rows", m.key));
    }
    let mut a = DeviceBuffer::alloc(m.a.len() * 2).map_err(ce)?;
    a.copy_from_host(u16_bytes(&m.a), stream).map_err(ce)?;
    let mut b = DeviceBuffer::alloc(m.b.len() * 2).map_err(ce)?;
    b.copy_from_host(u16_bytes(&m.b), stream).map_err(ce)?;
    let kk = hook.in_features;
    if t.fp8_scale == 0 {
        k.merge_bf16(
            stream,
            t.weight,
            kk,
            a.as_device_ptr(),
            b.as_device_ptr(),
            m.rank,
            m.out_rows,
            kk,
            t.row_offset,
            m.scale,
        )
    } else {
        k.merge_fp8_rowwise(
            stream,
            t.weight,
            kk,
            t.fp8_scale,
            a.as_device_ptr(),
            b.as_device_ptr(),
            m.rank,
            m.out_rows,
            kk,
            t.row_offset,
            m.scale,
        )
    }
    .map_err(ce)?;
    // the temporaries must outlive the queued kernels
    stream.synchronize().map_err(ce)
}

/// Test helpers: synthetic PEFT adapter directories.
#[cfg(test)]
pub(crate) mod test_util {
    use std::path::Path;

    /// Deterministic uniform values in `[-amp, amp)`.
    pub fn values(seed: u64, n: usize, amp: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    /// Writes `adapter_config.json` + `adapter_model.safetensors` (F32 tensors).
    pub fn write_adapter(dir: &Path, config_json: &str, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("adapter_config.json"), config_json).unwrap();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals) in tensors {
            assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        std::fs::write(dir.join("adapter_model.safetensors"), out).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_moe_upload_forces_both_tables_to_reload() {
        let a = [1; 16];
        let b = [2; 16];
        let mut selected = Selection { last: a, dirty: false };
        let mut copies = Vec::new();
        let mut upload = |fp, fail| {
            copies.push(("linear", fp));
            copies.push(("moe", fp));
            if fail { Err("second copy".into()) } else { Ok(()) }
        };
        assert!(selected.update(b, || upload(b, true)).is_err());
        assert!(selected.dirty);
        selected.update(a, || upload(a, false)).unwrap();
        selected.update(a, || panic!("duplicate upload")).unwrap();
        assert_eq!(copies, [("linear", b), ("moe", b), ("linear", a), ("moe", a)]);
    }

    #[test]
    fn normalizes_common_prefixes() {
        let cases = [
            (
                "base_model.model.model.language_model.layers.3.linear_attn.in_proj_qkv.lora_A.weight",
                "layers.3.linear_attn.in_proj_qkv",
                LoraPart::A,
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight",
                "layers.0.self_attn.q_proj",
                LoraPart::B,
            ),
            ("base_model.model.lm_head.lora_B.bias", "lm_head", LoraPart::BBias),
            (
                "base_model.model.model.llm.layers.7.attn.wq_du.lora_A.default.weight",
                "layers.7.attn.wq_du",
                LoraPart::A,
            ),
            ("model.llm.unembed.lora_A.weight", "unembed", LoraPart::A),
            ("layers.2.mlp.shared_expert.gate_proj.lora_A.weight", "layers.2.mlp.shared_expert.gate_proj", LoraPart::A),
        ];
        for (name, key, part) in cases {
            assert_eq!(normalize_lora_tensor(name).unwrap(), (key.to_string(), part), "{name}");
        }
        assert_eq!(
            normalize_lora_tensor(
                "base_model.model.model.layers.1.block_sparse_moe.experts.3.w1.lora_A.weight"
            )
            .unwrap(),
            ("layers.1.mlp.experts.3.w1".to_string(), LoraPart::A)
        );
        let e = normalize_lora_tensor(
            "base_model.model.model.layers.1.self_attn.q_proj.lora_magnitude_vector",
        )
        .unwrap_err();
        assert!(e.contains("DoRA"), "{e}");
    }

    #[test]
    fn scales_and_patterns() {
        let cfg: PeftConfig = serde_json::from_str(
            r#"{"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":true,
                "alpha_pattern":{"q_proj":4.0,"layers.1.self_attn.q_proj":2.0},"rank_pattern":{"v_proj":32}}"#,
        )
        .unwrap();
        assert_eq!(cfg.alpha_for("layers.0.self_attn.q_proj"), 4.0);
        assert_eq!(cfg.alpha_for("layers.1.self_attn.q_proj"), 2.0);
        assert_eq!(cfg.alpha_for("layers.1.self_attn.k_proj"), 16.0);
        assert_eq!(cfg.rank_for("layers.1.self_attn.v_proj"), 32);
        let s = cfg.scale_for("layers.1.self_attn.k_proj", 16, 0.5);
        assert!((s - 0.5 * 16.0 / 4.0).abs() < 1e-6);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
    }

    /// Rounds through BF16 so the file values are exact after the loader's conversion.
    fn bfv(seed: u64, n: usize) -> Vec<f32> {
        test_util::values(seed, n, 0.5)
            .into_iter()
            .map(|v| f32::from_bits((f32_to_bf16_bits(v) as u32) << 16))
            .collect()
    }

    fn bf(b: u16) -> f64 {
        f32::from_bits((b as u32) << 16) as f64
    }

    const E: usize = 4;
    const H: usize = 16;
    const I: usize = 8;
    const R: usize = 4;

    fn moe_registry() -> LoraHookRegistry {
        let mut reg = LoraHookRegistry::new();
        for (p, k, n, off, ld) in [
            ("gate_proj", H, I, 0, 2 * I),
            ("up_proj", H, I, I, 2 * I),
            ("down_proj", I, H, 0, H),
        ] {
            reg.add_moe(LoraMoeHookDesc {
                key: format!("layers.0.mlp.experts.{p}"),
                n_experts: E,
                topk: 2,
                in_features: k,
                out_rows: n,
                row_offset: off,
                ld_out: ld,
            });
        }
        reg
    }

    /// Unscaled `B_e A_e` `[N, K]` of a parsed module.
    fn moe_delta(m: &ParsedMoeModule, e: usize, k: usize) -> Vec<f64> {
        let rp = pad_rank(m.rank);
        let (sa, sb) = (if m.ea == 1 { 0 } else { e }, if m.eb == 1 { 0 } else { e });
        let mut d = vec![0f64; m.out_rows * k];
        for n in 0..m.out_rows {
            for kk in 0..k {
                d[n * k + kk] = (0..rp)
                    .map(|j| {
                        bf(m.b[(sb * m.out_rows + n) * rp + j]) * bf(m.a[(sa * rp + j) * k + kk])
                    })
                    .sum();
            }
        }
        d
    }

    /// Reference `B[e] A[e]` from per-expert f32 (BF16-exact) `a [r, k]`, `b [n, r]`.
    fn ref_delta(a: &[f32], b: &[f32], r: usize, k: usize, n: usize) -> Vec<f64> {
        let mut d = vec![0f64; n * k];
        for nn in 0..n {
            for kk in 0..k {
                d[nn * k + kk] = (0..pad_rank(r))
                    .map(|j| {
                        if j < r {
                            b[nn * r + j] as f64 * a[j * k + kk] as f64
                        } else {
                            0.0
                        }
                    })
                    .sum();
            }
        }
        d
    }

    fn parse_dir(
        name: &str,
        cfg: &str,
        tensors: &[(String, Vec<usize>, Vec<f32>)],
        merge: bool,
    ) -> Result<ParsedLoraAdapter, String> {
        let dir = std::env::temp_dir().join(format!("bare_moe_lora_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        test_util::write_adapter(&dir, cfg, tensors);
        let spec = LoraAdapterSpec {
            name: name.into(),
            dir: dir.clone(),
            scale: 1.0,
        };
        let r = parse_lora_adapter(&spec, &moe_registry(), merge);
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    const CFG: &str = r#"{"peft_type":"LORA","r":4,"lora_alpha":8}"#;
    const PRE: &str = "base_model.model.model.layers.0.mlp.experts";

    /// Per-expert reference: fused gate_up `A [E][r, H]`, `B [E][2 I, r]`; down `A [E][r, I]`, `B [E][H, r]`.
    struct Ref {
        agu: Vec<Vec<f32>>,
        bgu: Vec<Vec<f32>>,
        ad: Vec<Vec<f32>>,
        bd: Vec<Vec<f32>>,
    }

    fn reference() -> Ref {
        Ref {
            agu: (0..E).map(|e| bfv(10 + e as u64, R * H)).collect(),
            bgu: (0..E).map(|e| bfv(20 + e as u64, 2 * I * R)).collect(),
            ad: (0..E).map(|e| bfv(30 + e as u64, R * I)).collect(),
            bd: (0..E).map(|e| bfv(40 + e as u64, H * R)).collect(),
        }
    }

    /// Checks gate / up / down of `p` against `rf` for experts in `present` (others zero).
    fn check(p: &ParsedLoraAdapter, rf: &Ref, present: &[usize], shared_down_a: bool) {
        assert_eq!(
            p.moe.len(),
            3,
            "{:?}",
            p.moe.iter().map(|m| &m.key).collect::<Vec<_>>()
        );
        let get = |k: &str| {
            p.moe
                .iter()
                .find(|m| m.key == format!("layers.0.mlp.experts.{k}"))
                .unwrap()
        };
        let (g, u, d) = (get("gate_proj"), get("up_proj"), get("down_proj"));
        assert_eq!((g.hook, u.hook, d.hook), (0, 1, 2));
        assert!((g.scale - 2.0).abs() < 1e-6);
        for e in 0..E {
            let on = present.contains(&e);
            let gu = ref_delta(&rf.agu[e], &rf.bgu[e], R, H, 2 * I);
            let want_g: Vec<f64> = if on {
                gu[..I * H].to_vec()
            } else {
                vec![0.0; I * H]
            };
            let want_u: Vec<f64> = if on {
                gu[I * H..].to_vec()
            } else {
                vec![0.0; I * H]
            };
            let ad = if shared_down_a { &rf.ad[0] } else { &rf.ad[e] };
            let want_d = if on {
                ref_delta(ad, &rf.bd[e], R, I, H)
            } else {
                vec![0.0; H * I]
            };
            assert_eq!(moe_delta(g, e, H), want_g, "gate expert {e}");
            assert_eq!(moe_delta(u, e, H), want_u, "up expert {e}");
            assert_eq!(moe_delta(d, e, I), want_d, "down expert {e}");
        }
    }

    #[test]
    fn moe_expert_formats_per_expert_3d_and_packed() {
        let rf = reference();
        // (1) per-expert 2D (w1 / w3 / w2 names, expert 2 missing -> zero slice)
        let mut t = Vec::new();
        for e in [0usize, 1, 3] {
            let (g_b, u_b) = rf.bgu[e].split_at(I * R);
            for (nm, a, b, n, k) in [
                ("w1", &rf.agu[e], g_b.to_vec(), I, H),
                ("w3", &rf.agu[e], u_b.to_vec(), I, H),
                ("w2", &rf.ad[e], rf.bd[e].clone(), H, I),
            ] {
                t.push((
                    format!("{PRE}.{e}.{nm}.lora_A.weight"),
                    vec![R, k],
                    a.clone(),
                ));
                t.push((format!("{PRE}.{e}.{nm}.lora_B.weight"), vec![n, R], b));
            }
        }
        let p = parse_dir("per_expert", CFG, &t, false).unwrap();
        check(&p, &rf, &[0, 1, 3], false);
        assert!(p.moe.iter().all(|m| m.ea == E && m.eb == E));
        // (2) 3D fused gate_up [E, r, H] / [E, 2 I, r]; down with a shared A [1, r, I]
        let t = vec![
            (
                format!("{PRE}.gate_up_proj.lora_A.weight"),
                vec![E, R, H],
                rf.agu.concat(),
            ),
            (
                format!("{PRE}.gate_up_proj.lora_B.weight"),
                vec![E, 2 * I, R],
                rf.bgu.concat(),
            ),
            (
                format!("{PRE}.down_proj.lora_A.weight"),
                vec![1, R, I],
                rf.ad[0].clone(),
            ),
            (
                format!("{PRE}.down_proj.lora_B.weight"),
                vec![E, H, R],
                rf.bd.concat(),
            ),
        ];
        let p = parse_dir("three_d", CFG, &t, false).unwrap();
        check(&p, &rf, &[0, 1, 2, 3], true);
        let d = p.moe.iter().find(|m| m.key.ends_with("down_proj")).unwrap();
        assert_eq!(
            (d.ea, d.eb),
            (1, E),
            "shared A uploads one slice (expert stride 0)"
        );
        // (3) packed ParamWrapper (unnamed, resolved by shape), rank-major and expert-major B
        for (cfg, expert_major) in [
            (CFG.to_string(), false),
            (r#"{"peft_type":"LORA","r":4,"lora_alpha":8,"unsloth_fused_expert_lora":{"lora_B_layout":"grouped_by_expert"}}"#.to_string(), true),
            (r#"{"peft_type":"LORA","r":4,"lora_alpha":8,"lora_B_layout":"expert_major"}"#.to_string(), true),
        ] {
            let pack_b = |b: &[Vec<f32>], n: usize| {
                let mut out = vec![0f32; n * E * R];
                for (e, be) in b.iter().enumerate() {
                    for nn in 0..n {
                        for j in 0..R {
                            let col = if expert_major { e * R + j } else { j * E + e };
                            out[nn * E * R + col] = be[nn * R + j];
                        }
                    }
                }
                out
            };
            let t = vec![
                (format!("{PRE}.lora_A.weight"), vec![E * R, H], rf.agu.concat()),
                (format!("{PRE}.lora_B.weight"), vec![2 * I, E * R], pack_b(&rf.bgu, 2 * I)),
                (format!("{PRE}.base_layer.lora_A.weight"), vec![E * R, I], rf.ad.concat()),
                (format!("{PRE}.base_layer.lora_B.weight"), vec![H, E * R], pack_b(&rf.bd, H)),
            ];
            let p = parse_dir(if expert_major { "packed_em" } else { "packed_rm" }, &cfg, &t, false).unwrap();
            check(&p, &rf, &[0, 1, 2, 3], false);
            // named Unsloth keys
            let t: Vec<_> = t
                .into_iter()
                .map(|(n, s, v)| (n.replace("experts.base_layer.", "experts.down_proj.").replace("experts.lora_", "experts.gate_up_proj.lora_"), s, v))
                .collect();
            let p = parse_dir(if expert_major { "named_em" } else { "named_rm" }, &cfg, &t, false).unwrap();
            check(&p, &rf, &[0, 1, 2, 3], false);
        }
        // merge mode refuses routed-expert LoRA
        let e = parse_dir("merge", CFG, &t_small(&rf), true).unwrap_err();
        assert_eq!(e, MOE_MERGE_ERR);
        assert!(e.starts_with(
            "--lora-merge cannot fuse routed 4-bit/MXFP8 MoE expert LoRAs; omit --lora-merge"
        ));
        // unregistered expert group
        let bad: Vec<_> = t_small(&rf)
            .into_iter()
            .map(|(n, s, v)| (n.replace("layers.0.", "layers.5."), s, v))
            .collect();
        assert!(parse_dir("unreg", CFG, &bad, false)
            .unwrap_err()
            .contains("not supported by this model"));
    }

    fn t_small(rf: &Ref) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        vec![
            (
                format!("{PRE}.0.w2.lora_A.weight"),
                vec![R, I],
                rf.ad[0].clone(),
            ),
            (
                format!("{PRE}.0.w2.lora_B.weight"),
                vec![H, R],
                rf.bd[0].clone(),
            ),
        ]
    }
}
