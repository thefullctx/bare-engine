//! NemoChonk-Nano-95B-A7B-Preview (`params.json`) configuration, hybrid layer
//! grouping, and MemoryGuard sizing helpers.

use std::fs;
use std::path::Path;

use serde::Deserialize;

/// Published hybrid pattern: 72 sublayers grouped into 40 decoder blocks.
pub const NEMOCHONK_HYBRID_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
/// Sublayer count of the published Nano checkpoint.
pub const NEMOCHONK_N_LAYERS: usize = 72;
/// Decoder-block count of the published Nano checkpoint.
pub const NEMOCHONK_N_BLOCKS: usize = 40;

const VISION_PREFIXES: [&str; 4] = [
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
];

/// Mixer that starts a decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkMixerKind {
    /// Gated DeltaProduct (`M`).
    Gdp,
    /// Sparse-MQA / DSA (`*`).
    Dsa,
}

/// Feed-forward that may follow a mixer inside the same block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkFfnKind {
    None,
    Dense,
    Moe,
}

/// One decoder block derived from `hybrid_layer_pattern`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoChonkBlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub mixer: NemoChonkMixerKind,
    pub ffn: NemoChonkFfnKind,
    pub has_indexer: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkDsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub rope_head_dim: usize,
    #[serde(default)]
    pub match_nope: bool,
    #[serde(default)]
    pub ssmax_scaling: bool,
    pub norm_eps: f32,
    #[serde(default)]
    pub sharing: Option<String>,
    #[serde(default)]
    pub fp8_indexer: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkMoeConfig {
    #[serde(default)]
    pub expert_parallel: usize,
    #[serde(default)]
    pub expert_model_parallel: usize,
    #[serde(default)]
    pub route_every_n: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub num_expert_groups: usize,
    #[serde(default)]
    pub num_expert_groups_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default)]
    pub expert_latent_rms_norm: bool,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    #[serde(default)]
    pub renorm_strategy: Option<String>,
    #[serde(default)]
    pub use_load_balancing_bias: bool,
    #[serde(default)]
    pub router_bias_space: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkGdpDecayConfig {
    #[serde(default)]
    pub activation: Option<String>,
    #[serde(default)]
    pub lower_bound: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkGdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    #[serde(default)]
    pub output_gate: Option<String>,
    #[serde(default)]
    pub decay: Option<NemoChonkGdpDecayConfig>,
    pub num_householder: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkRetentionConfig {
    #[serde(default)]
    pub init: Option<f32>,
    pub max_forget: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkWideResidualConfig {
    pub num_residuals: usize,
    #[serde(default)]
    pub wide_embedding: bool,
    #[serde(default)]
    pub write_init_scale: Option<f32>,
    pub retention: NemoChonkRetentionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkResidualConfig {
    #[serde(default)]
    pub residual_discount: Option<serde_json::Value>,
    pub wide_residual: NemoChonkWideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkMtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    #[serde(default)]
    pub ragged_attention: Option<serde_json::Value>,
    #[serde(default)]
    pub target_activation_layers: Option<String>,
    #[serde(default)]
    pub norm_strategy: Option<String>,
    #[serde(default)]
    pub dspark: Option<serde_json::Value>,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub nope: Option<String>,
    #[serde(default)]
    pub shortcut_moe: bool,
    #[serde(default)]
    pub dsa: Option<NemoChonkDsaConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkQuantConfig {
    #[serde(default)]
    pub qscheme_act: Option<String>,
    #[serde(default)]
    pub qformat_weight: Option<String>,
    #[serde(default)]
    pub qdynamic_act: bool,
    #[serde(default)]
    pub qscheme_weight: Option<String>,
    #[serde(default)]
    pub use_ue8m0_for_qscales: bool,
    #[serde(default)]
    pub block_size_out: usize,
    #[serde(default)]
    pub block_size_in: usize,
    #[serde(default)]
    pub quantize_kv_a: bool,
    #[serde(default)]
    pub qformat_act: Option<String>,
    #[serde(default)]
    pub quantize_attn_projections: bool,
    #[serde(default)]
    pub quantize_indexer_q_projection: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawConverted {
    #[serde(default, rename = "PackMxfp4RoutedExperts")]
    pack_mxfp4_routed_experts: bool,
}

/// Full `params.json` for NemoChonk-Nano.
#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    pub norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub nope: Option<String>,
    pub dsa: NemoChonkDsaConfig,
    pub moe: NemoChonkMoeConfig,
    #[serde(default)]
    pub vision_encoder: Option<serde_json::Value>,
    #[serde(default)]
    pub mtp: Option<NemoChonkMtpConfig>,
    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub layer_naming_convention: Option<String>,
    #[serde(default)]
    pub ffn_type: Option<String>,
    #[serde(default)]
    pub squared_relu_tanh_clamp_scale: Option<f32>,
    #[serde(default)]
    pub unemb_logits_in_fp32: bool,
    pub gdp: NemoChonkGdpConfig,
    pub residual: NemoChonkResidualConfig,
    #[serde(default)]
    pub quantization: Option<NemoChonkQuantConfig>,
    #[serde(default)]
    converted: Option<RawConverted>,
    #[serde(skip)]
    pub blocks: Vec<NemoChonkBlockSpec>,
    #[serde(skip)]
    pub blocks_of_sublayers: Vec<usize>,
}

/// Byte breakdown reported by [`NemoChonkInspect`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NemoChonkWeightBytes {
    pub text_trunk: u64,
    pub mxfp4_routed_experts: u64,
    pub embed_and_head: u64,
    pub mtp: u64,
    pub vision_skipped: u64,
}

/// Lightweight checkpoint summary used by inspect / MemoryGuard sizing.
#[derive(Debug, Clone)]
pub struct NemoChonkInspect {
    pub config: NemoChonkConfig,
    pub n_blocks: usize,
    pub n_sublayers: usize,
    pub n_gdp: usize,
    pub n_dsa: usize,
    pub n_dense_ffn: usize,
    pub n_moe: usize,
    pub n_mixer_only: usize,
    pub active_params_per_token: u64,
    pub weights: NemoChonkWeightBytes,
    pub kv_bytes_per_token_target: u64,
    pub kv_bytes_per_token_mtp: u64,
}

/// Groups `hybrid_layer_pattern` into decoder blocks and a per-sublayer block map.
///
/// Each `M` or `*` starts a block. An immediately following `-` or `E` belongs to
/// that block. Consecutive mixers have `ffn = none`. Both the mixer sublayer and
/// the FFN sublayer map to the same `block_idx`.
pub fn parse_hybrid_layer_pattern(
    pattern: &str,
) -> Result<(Vec<NemoChonkBlockSpec>, Vec<usize>), String> {
    if pattern.is_empty() {
        return Err("hybrid_layer_pattern is empty".into());
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut blocks = Vec::new();
    let mut blocks_of_sublayers = vec![usize::MAX; chars.len()];
    let mut i = 0usize;
    while i < chars.len() {
        let mixer = match chars[i] {
            'M' => NemoChonkMixerKind::Gdp,
            '*' => NemoChonkMixerKind::Dsa,
            other => {
                return Err(format!(
                    "hybrid_layer_pattern[{i}] is {other:?}, expected mixer 'M' or '*'"
                ));
            }
        };
        let mixer_sublayer = i;
        let mut ffn = NemoChonkFfnKind::None;
        let mut ffn_sublayer = None;
        if i + 1 < chars.len() {
            match chars[i + 1] {
                '-' => {
                    ffn = NemoChonkFfnKind::Dense;
                    ffn_sublayer = Some(i + 1);
                }
                'E' => {
                    ffn = NemoChonkFfnKind::Moe;
                    ffn_sublayer = Some(i + 1);
                }
                'M' | '*' => {}
                other => {
                    return Err(format!(
                        "hybrid_layer_pattern[{}] is {other:?}, expected '-', 'E', 'M' or '*'",
                        i + 1
                    ));
                }
            }
        }
        let block_idx = blocks.len();
        blocks_of_sublayers[mixer_sublayer] = block_idx;
        if let Some(f) = ffn_sublayer {
            blocks_of_sublayers[f] = block_idx;
            i += 2;
        } else {
            i += 1;
        }
        blocks.push(NemoChonkBlockSpec {
            block_idx,
            mixer_sublayer,
            ffn_sublayer,
            mixer,
            ffn,
            has_indexer: mixer == NemoChonkMixerKind::Dsa,
        });
    }
    if blocks_of_sublayers.contains(&usize::MAX) {
        return Err("hybrid_layer_pattern left an unmapped sublayer".into());
    }
    Ok((blocks, blocks_of_sublayers))
}

/// True when `dir/params.json` declares the NemoChonk hybrid + GDP + wide residual triple.
pub fn is_nemochonk_dir(dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(dir.join("params.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    v.get("hybrid_layer_pattern").and_then(|x| x.as_str()).is_some()
        && v.get("gdp").is_some()
        && v.get("residual")
            .and_then(|r| r.get("wide_residual"))
            .is_some()
}

fn is_vision_tensor(name: &str) -> bool {
    VISION_PREFIXES.iter().any(|p| name.starts_with(p))
}

fn bf16_bytes(elems: u64) -> u64 {
    elems.saturating_mul(2)
}

fn dsa_fp8_kv_bytes(head_dim: usize) -> u64 {
    let groups = if head_dim < 128 { 1 } else { head_dim / 128 };
    (2 * head_dim + 2 * groups * 4) as u64
}

fn indexer_fp8_bytes(index_head_dim: usize) -> u64 {
    (index_head_dim + 4) as u64
}

impl NemoChonkConfig {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let path = dir.as_ref().join("params.json");
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let mut cfg: Self =
            serde_json::from_str(text).map_err(|e| format!("invalid params.json: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn pack_mxfp4_routed_experts(&self) -> bool {
        self.converted
            .as_ref()
            .map(|c| c.pack_mxfp4_routed_experts)
            .unwrap_or(true)
    }

    fn validate(&mut self) -> Result<(), String> {
        if self.hybrid_layer_pattern.chars().count() != self.n_layers {
            return Err(format!(
                "hybrid_layer_pattern length {} != n_layers {}",
                self.hybrid_layer_pattern.chars().count(),
                self.n_layers
            ));
        }
        let (blocks, map) = parse_hybrid_layer_pattern(&self.hybrid_layer_pattern)?;
        if map.len() != self.n_layers {
            return Err(format!(
                "blocks_of_sublayers length {} != n_layers {}",
                map.len(),
                self.n_layers
            ));
        }
        if self.residual.wide_residual.num_residuals == 0 {
            return Err("wide_residual.num_residuals must be >= 1".into());
        }
        if self.moe.num_experts == 0 || self.moe.num_experts_per_tok == 0 {
            return Err("moe expert counts must be >= 1".into());
        }
        self.blocks = blocks;
        self.blocks_of_sublayers = map;
        Ok(())
    }

    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn gdp_q_dim(&self) -> usize {
        self.gdp.n_qk_heads * self.gdp.qk_head_dim
    }
    pub fn gdp_k_dim(&self) -> usize {
        self.gdp.n_qk_heads * self.gdp.num_householder * self.gdp.qk_head_dim
    }
    pub fn gdp_v_dim(&self) -> usize {
        self.gdp.n_v_heads * self.gdp.num_householder * self.gdp.v_head_dim
    }
    pub fn gdp_out_dim(&self) -> usize {
        self.gdp.n_v_heads * self.gdp.v_head_dim
    }

    /// Active parameter count touched by one decode token (embeddings excluded).
    pub fn active_params_per_token(&self) -> u64 {
        let dim = self.dim as u64;
        let mut n = 0u64;
        for block in &self.blocks {
            n += match block.mixer {
                NemoChonkMixerKind::Gdp => self.gdp_active_params(),
                NemoChonkMixerKind::Dsa => self.dsa_active_params(),
            };
            n += match block.ffn {
                NemoChonkFfnKind::None => 0,
                NemoChonkFfnKind::Dense => 2 * dim * self.hidden_dim as u64,
                NemoChonkFfnKind::Moe => self.moe_active_params(),
            };
        }
        n += dim; // final norm
        n += dim * self.vocab_size as u64; // lm head
        n
    }

    fn gdp_active_params(&self) -> u64 {
        let dim = self.dim as u64;
        let q = self.gdp_q_dim() as u64;
        let k = self.gdp_k_dim() as u64;
        let v = self.gdp_v_dim() as u64;
        let out = self.gdp_out_dim() as u64;
        let ksz = self.gdp.conv_kernel_size as u64;
        q * dim
            + k * dim
            + v * dim
            + dim * out
            + out * dim
            + (self.gdp.n_v_heads as u64) * dim
            + (self.gdp.n_v_heads * self.gdp.num_householder) as u64 * dim
            + q * ksz
            + k * ksz
            + v * ksz
            + out
            + 2 * self.gdp.n_v_heads as u64
    }

    fn dsa_active_params(&self) -> u64 {
        let dim = self.dim as u64;
        let q = (self.n_heads * self.head_dim) as u64;
        let kv = (self.n_kv_heads * self.head_dim) as u64;
        let iq = (self.dsa.n_heads * self.dsa.head_dim) as u64;
        q * dim
            + kv * dim
            + kv * dim
            + dim * q
            + iq * dim
            + (self.dsa.head_dim as u64) * dim
            + (self.dsa.n_heads as u64) * dim
            + 4 * dim
            + 2 * self.dsa.head_dim as u64
    }

    fn moe_active_params(&self) -> u64 {
        let dim = self.dim as u64;
        let latent = self.moe.expert_latent_dim as u64;
        let hidden = self.moe.expert_hidden_dim as u64;
        let experts = self.moe.num_experts as u64;
        let topk = self.moe.num_experts_per_tok as u64;
        let shared = self.moe.num_shared_experts as u64;
        experts * dim
            + experts
            + latent * dim
            + dim * latent
            + latent
            + topk * (hidden * latent + latent * hidden)
            + shared * (hidden * dim + dim * hidden)
    }

    /// Architecture-derived weight bytes (BF16 trunk, MXFP4 routed experts).
    pub fn estimate_weights_bytes(&self) -> NemoChonkWeightBytes {
        let dim = self.dim as u64;
        let vocab = self.vocab_size as u64;
        let embed_and_head = bf16_bytes(2 * vocab * dim);
        let mut text_trunk = bf16_bytes(dim + self.residual.wide_residual.num_residuals as u64);
        let mut mxfp4 = 0u64;
        for block in &self.blocks {
            text_trunk += match block.mixer {
                NemoChonkMixerKind::Gdp => bf16_bytes(self.gdp_active_params()),
                NemoChonkMixerKind::Dsa => bf16_bytes(self.dsa_active_params()),
            };
            text_trunk += bf16_bytes(dim + 3 * self.residual.wide_residual.num_residuals as u64);
            match block.ffn {
                NemoChonkFfnKind::None => {}
                NemoChonkFfnKind::Dense => {
                    text_trunk += bf16_bytes(2 * dim * self.hidden_dim as u64);
                    text_trunk += bf16_bytes(dim + 3 * self.residual.wide_residual.num_residuals as u64);
                }
                NemoChonkFfnKind::Moe => {
                    let latent = self.moe.expert_latent_dim as u64;
                    let hidden = self.moe.expert_hidden_dim as u64;
                    let experts = self.moe.num_experts as u64;
                    // MXFP4 packed weights + UE8M0 scales.
                    mxfp4 += experts
                        * (hidden * latent / 2
                            + hidden * latent / 32
                            + latent * hidden / 2
                            + latent * hidden / 32);
                    let shared = self.moe.num_shared_experts as u64;
                    text_trunk += bf16_bytes(
                        experts * dim
                            + experts
                            + latent * dim
                            + dim * latent
                            + latent
                            + shared * (hidden * dim + dim * hidden)
                            + dim
                            + dim
                            + 3 * self.residual.wide_residual.num_residuals as u64,
                    );
                }
            }
        }
        let mut mtp = 0u64;
        if let Some(mtp_cfg) = &self.mtp {
            mtp += bf16_bytes(3 * dim + dim * 2 * dim);
            mtp += bf16_bytes(self.dsa_active_params());
            if mtp_cfg.is_moe {
                let latent = self.moe.expert_latent_dim as u64;
                let hidden = self.moe.expert_hidden_dim as u64;
                let experts = self.moe.num_experts as u64;
                mxfp4 += experts
                    * (hidden * latent / 2
                        + hidden * latent / 32
                        + latent * hidden / 2
                        + latent * hidden / 32);
                mtp += bf16_bytes(self.moe_active_params() - {
                    let topk = self.moe.num_experts_per_tok as u64;
                    topk * (hidden * latent + latent * hidden)
                });
            }
            let _ = mtp_cfg.depth;
        }
        NemoChonkWeightBytes {
            text_trunk,
            mxfp4_routed_experts: mxfp4,
            embed_and_head,
            mtp,
            vision_skipped: 0,
        }
    }

    /// Target FP8 DSA KV + indexer bytes per token, plus MTP BF16 KV + indexer.
    pub fn estimate_kv_bytes_per_token(&self) -> (u64, u64) {
        let n_dsa = self
            .blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Dsa)
            .count() as u64;
        let target = if self.dsa.fp8_kv_cache {
            n_dsa * dsa_fp8_kv_bytes(self.head_dim)
        } else {
            n_dsa * bf16_bytes(2 * self.head_dim as u64)
        } + if self.dsa.fp8_indexer {
            n_dsa * indexer_fp8_bytes(self.dsa.head_dim)
        } else {
            n_dsa * bf16_bytes(self.dsa.head_dim as u64)
        };
        let mtp = if let Some(mtp) = &self.mtp {
            let dsa = mtp.dsa.as_ref().unwrap_or(&self.dsa);
            let kv = if dsa.fp8_kv_cache {
                dsa_fp8_kv_bytes(self.head_dim)
            } else {
                bf16_bytes(2 * self.head_dim as u64)
            };
            let idx = if dsa.fp8_indexer {
                indexer_fp8_bytes(dsa.head_dim)
            } else {
                bf16_bytes(dsa.head_dim as u64)
            };
            kv + idx
        } else {
            0
        };
        (target, mtp)
    }
}

impl NemoChonkInspect {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let config = NemoChonkConfig::from_dir(dir)?;
        let mut weights = config.estimate_weights_bytes();
        weights.vision_skipped = vision_skipped_bytes(dir).unwrap_or(0);
        let n_gdp = config
            .blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Gdp)
            .count();
        let n_dsa = config
            .blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Dsa)
            .count();
        let n_dense = config
            .blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfnKind::Dense)
            .count();
        let n_moe = config
            .blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfnKind::Moe)
            .count();
        let n_mixer_only = config
            .blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfnKind::None)
            .count();
        let (kv_target, kv_mtp) = config.estimate_kv_bytes_per_token();
        Ok(Self {
            n_blocks: config.n_blocks(),
            n_sublayers: config.n_layers,
            n_gdp,
            n_dsa,
            n_dense_ffn: n_dense,
            n_moe,
            n_mixer_only,
            active_params_per_token: config.active_params_per_token(),
            weights,
            kv_bytes_per_token_target: kv_target,
            kv_bytes_per_token_mtp: kv_mtp,
            config,
        })
    }

    pub fn estimate_weights_bytes(&self) -> u64 {
        let w = &self.weights;
        w.text_trunk + w.mxfp4_routed_experts + w.embed_and_head + w.mtp
    }

    pub fn estimate_kv_bytes_per_token(&self) -> u64 {
        self.kv_bytes_per_token_target + self.kv_bytes_per_token_mtp
    }
}

fn read_index_map(dir: &Path) -> Result<std::collections::BTreeMap<String, String>, String> {
    let path = dir.join("consolidated.safetensors.index.json");
    if !path.is_file() {
        return Err("no consolidated index".into());
    }
    #[derive(Deserialize)]
    struct Index {
        weight_map: std::collections::BTreeMap<String, String>,
    }
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let idx: Index = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(idx.weight_map)
}

#[cfg(test)]
fn read_index_names(dir: &Path) -> Result<Vec<String>, String> {
    Ok(read_index_map(dir)?.into_keys().collect())
}

/// Sum skipped vision-tower payload bytes when shards are present; otherwise 0.
fn vision_skipped_bytes(dir: &Path) -> Result<u64, String> {
    let Ok(map) = read_index_map(dir) else {
        return Ok(0);
    };
    let mut shards: std::collections::BTreeMap<String, crate::safetensors::SafetensorsArchive> =
        std::collections::BTreeMap::new();
    let mut total = 0u64;
    for (name, shard) in map {
        if !is_vision_tensor(&name) {
            continue;
        }
        if !shards.contains_key(&shard) {
            let path = dir.join(&shard);
            if !path.is_file() {
                return Ok(0);
            }
            shards.insert(shard.clone(), crate::safetensors::SafetensorsArchive::open(&path)?);
        }
        let view = shards[&shard].get(&name)?;
        total += view.byte_len() as u64;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const REAL_GDP: [usize; 32] = [
        0, 2, 4, 7, 9, 11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34, 36, 38, 41, 43, 45, 47, 50, 52,
        54, 56, 59, 61, 63, 66, 68, 70,
    ];
    const REAL_DSA: [usize; 8] = [5, 12, 21, 30, 39, 48, 57, 64];
    const REAL_DENSE: [usize; 4] = [1, 3, 69, 71];
    const REAL_MOE_FFN: [usize; 28] = [
        6, 8, 10, 13, 15, 17, 19, 22, 24, 26, 28, 31, 33, 35, 37, 40, 42, 44, 46, 49, 51, 53, 55,
        58, 60, 62, 65, 67,
    ];

    #[test]
    fn parse_published_hybrid_pattern_groups_forty_blocks() {
        let (blocks, map) = parse_hybrid_layer_pattern(NEMOCHONK_HYBRID_PATTERN).unwrap();
        assert_eq!(NEMOCHONK_HYBRID_PATTERN.chars().count(), 72);
        assert_eq!(blocks.len(), NEMOCHONK_N_BLOCKS);
        assert_eq!(map.len(), NEMOCHONK_N_LAYERS);
        let gdp: Vec<usize> = blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Gdp)
            .map(|b| b.mixer_sublayer)
            .collect();
        let dsa: Vec<usize> = blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Dsa)
            .map(|b| b.mixer_sublayer)
            .collect();
        let dense: Vec<usize> = blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfnKind::Dense)
            .map(|b| b.ffn_sublayer.unwrap())
            .collect();
        let moe: Vec<usize> = blocks
            .iter()
            .filter(|b| b.ffn == NemoChonkFfnKind::Moe)
            .map(|b| b.ffn_sublayer.unwrap())
            .collect();
        assert_eq!(gdp, REAL_GDP);
        assert_eq!(dsa, REAL_DSA);
        assert_eq!(dense, REAL_DENSE);
        assert_eq!(moe, REAL_MOE_FFN);
        // Block 3 is `*` at 5 plus `E` at 6; both sublayers share block_idx 3.
        assert_eq!(map[5], 3);
        assert_eq!(map[6], 3);
        assert_eq!(blocks[3].mixer_sublayer, 5);
        assert_eq!(blocks[3].ffn_sublayer, Some(6));
        assert!(blocks[3].has_indexer);
        assert_eq!(blocks[3].ffn, NemoChonkFfnKind::Moe);
        // Consecutive mixers: block 0 is `M` with dense `-`.
        assert_eq!(blocks[0].ffn, NemoChonkFfnKind::Dense);
        assert_eq!(map[0], 0);
        assert_eq!(map[1], 0);
        assert!(blocks.iter().any(|b| b.ffn == NemoChonkFfnKind::None));
    }

    #[test]
    fn parse_rejects_leading_ffn_and_unknown_chars() {
        assert!(parse_hybrid_layer_pattern("").is_err());
        assert!(parse_hybrid_layer_pattern("-M").is_err());
        assert!(parse_hybrid_layer_pattern("MX").is_err());
    }

    fn real_meta_dir() -> Option<PathBuf> {
        let p = PathBuf::from("/tmp/nemochonk-meta");
        p.join("params.json").is_file().then_some(p)
    }

    #[test]
    fn parses_real_params_json_when_present() {
        let Some(dir) = real_meta_dir() else {
            return;
        };
        assert!(is_nemochonk_dir(&dir));
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        assert_eq!(cfg.dim, 3072);
        assert_eq!(cfg.n_layers, 72);
        assert_eq!(cfg.vocab_size, 262144);
        assert_eq!(cfg.hidden_dim, 12288);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.moe.num_experts, 512);
        assert_eq!(cfg.moe.num_experts_per_tok, 10);
        assert_eq!(cfg.moe.expert_latent_dim, 768);
        assert_eq!(cfg.moe.expert_hidden_dim, 4096);
        assert_eq!(cfg.gdp.n_qk_heads, 24);
        assert_eq!(cfg.gdp.num_householder, 3);
        assert_eq!(cfg.residual.wide_residual.num_residuals, 3);
        assert_eq!(cfg.blocks.len(), 40);
        assert_eq!(cfg.blocks_of_sublayers.len(), 72);
        assert!(cfg.pack_mxfp4_routed_experts());
        let inspect = NemoChonkInspect::from_dir(&dir).unwrap();
        assert_eq!(inspect.n_blocks, 40);
        assert_eq!(inspect.n_gdp, 32);
        assert_eq!(inspect.n_dsa, 8);
        assert_eq!(inspect.n_dense_ffn, 4);
        assert_eq!(inspect.n_moe, 28);
        assert!(inspect.active_params_per_token > 1_000_000_000);
        assert!(inspect.estimate_weights_bytes() > 10_000_000_000);
        // 8 DSA layers * (528 B FP8 KV + 132 B FP8 indexer) = 5280.
        assert_eq!(inspect.kv_bytes_per_token_target, 8 * (528 + 132));
        // MTP: BF16 KV 2*256*2 + FP8 indexer 132 = 1156.
        assert_eq!(inspect.kv_bytes_per_token_mtp, 1024 + 132);
        assert_eq!(
            inspect.estimate_kv_bytes_per_token(),
            inspect.kv_bytes_per_token_target + inspect.kv_bytes_per_token_mtp
        );
        if dir.join("consolidated.safetensors.index.json").is_file() {
            let names = read_index_names(&dir).unwrap();
            assert_eq!(names.iter().filter(|n| is_vision_tensor(n)).count(), 276);
        }
    }

    #[test]
    fn is_nemochonk_dir_requires_the_hybrid_gdp_wide_residual_triple() {
        let dir = std::env::temp_dir().join(format!(
            "nemochonk-detect-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_nemochonk_dir(&dir));
        std::fs::write(dir.join("params.json"), r#"{"dim": 8}"#).unwrap();
        assert!(!is_nemochonk_dir(&dir));
        std::fs::write(
            dir.join("params.json"),
            r#"{"hybrid_layer_pattern":"M-","gdp":{},"residual":{"wide_residual":{}}}"#,
        )
        .unwrap();
        assert!(is_nemochonk_dir(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
