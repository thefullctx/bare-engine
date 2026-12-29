//! Streaming zero-copy binder for NemoChonk consolidated safetensors shards.
//!
//! Checkpoint layout quirk (d381): for an `E` block with mixer sublayer `m` and
//! FFN sublayer `m+1`, MoE tensors live at `layers.{m}` while `ffn_norm` /
//! `ffn_connection` live at `layers.{m+1}`. Public HF exports may place every
//! MoE tensor on the mixer sublayer. Lookups try the primary site first and
//! fall back to the sibling sublayer. Dense `-` FFN tensors stay on `m+1`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;

use crate::nemochonk_config::{
    NemoChonkBlockSpec, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind,
};
use crate::safetensors::{DType, SafetensorsArchive, TensorView};

const VISION_PREFIXES: [&str; 4] = [
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
];

fn is_vision_tensor(name: &str) -> bool {
    VISION_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Lazily opened shard set. Tensor payloads stay mmapped; vision tensors are omitted.
pub struct NemoChonkWeightMap {
    cfg: NemoChonkConfig,
    shard_paths: Vec<PathBuf>,
    archives: Vec<OnceLock<SafetensorsArchive>>,
    by_name: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct IndexFile {
    weight_map: HashMap<String, String>,
}

/// Top-level text tensors.
pub struct NemoChonkTopLevelViews<'a> {
    pub tok_embeddings: TensorView<'a>,
    pub output: TensorView<'a>,
    pub norm: TensorView<'a>,
    pub wide_residual_readout: TensorView<'a>,
}

/// GDP mixer tensors for one block.
pub struct NemoChonkGdpViews<'a> {
    pub wq: TensorView<'a>,
    pub wk: TensorView<'a>,
    pub wv: TensorView<'a>,
    pub wo: TensorView<'a>,
    pub wo_gate: TensorView<'a>,
    pub w_decay: TensorView<'a>,
    pub w_beta: TensorView<'a>,
    pub q_conv1d: TensorView<'a>,
    pub k_conv1d: TensorView<'a>,
    pub v_conv1d: TensorView<'a>,
    pub o_norm: TensorView<'a>,
    pub a_log: TensorView<'a>,
    pub dt_bias: TensorView<'a>,
    pub attention_norm: TensorView<'a>,
    pub read_logit: TensorView<'a>,
    pub write_logit: TensorView<'a>,
    pub retention_logit: TensorView<'a>,
}

/// DSA mixer tensors for one block.
pub struct NemoChonkDsaViews<'a> {
    pub wq: TensorView<'a>,
    pub wk: TensorView<'a>,
    pub wv: TensorView<'a>,
    pub wo: TensorView<'a>,
    pub wq_qscale: Option<TensorView<'a>>,
    pub wk_qscale: Option<TensorView<'a>>,
    pub wv_qscale: Option<TensorView<'a>>,
    pub wo_qscale: Option<TensorView<'a>>,
    pub indexer_wq_b: TensorView<'a>,
    pub indexer_wq_b_qscale: Option<TensorView<'a>>,
    pub indexer_wk: TensorView<'a>,
    pub indexer_weights_proj: TensorView<'a>,
    pub indexer_q_input_norm_weight: TensorView<'a>,
    pub indexer_q_input_norm_bias: TensorView<'a>,
    pub indexer_k_norm_weight: TensorView<'a>,
    pub indexer_k_norm_bias: TensorView<'a>,
    pub attention_norm: TensorView<'a>,
    pub read_logit: Option<TensorView<'a>>,
    pub write_logit: Option<TensorView<'a>>,
    pub retention_logit: Option<TensorView<'a>>,
}

/// Dense FFN tensors (`ffn.ffn.{w1,w2}`).
pub struct NemoChonkDenseFfnViews<'a> {
    pub w1: TensorView<'a>,
    pub w2: TensorView<'a>,
    pub w1_qscale: Option<TensorView<'a>>,
    pub w2_qscale: Option<TensorView<'a>>,
    pub ffn_norm: TensorView<'a>,
    pub read_logit: TensorView<'a>,
    pub write_logit: TensorView<'a>,
    pub retention_logit: TensorView<'a>,
}

/// One routed expert (`w1`/`w2` MXFP4 packed weights + UE8M0 scales).
pub struct NemoChonkExpertViews<'a> {
    pub w1: TensorView<'a>,
    pub w1_scale: TensorView<'a>,
    pub w2: TensorView<'a>,
    pub w2_scale: TensorView<'a>,
}

/// Shortcut-MoE tensors for one `E` block.
pub struct NemoChonkMoeViews<'a> {
    pub gate: TensorView<'a>,
    pub router_biases: TensorView<'a>,
    pub down_proj: TensorView<'a>,
    pub up_proj: TensorView<'a>,
    pub routed_norm: TensorView<'a>,
    pub shared_w1: TensorView<'a>,
    pub shared_w2: TensorView<'a>,
    pub shared_w1_qscale: Option<TensorView<'a>>,
    pub shared_w2_qscale: Option<TensorView<'a>>,
    pub shortcut_pre_norm: TensorView<'a>,
    pub shortcut_read_logit: Option<TensorView<'a>>,
    pub ffn_norm: TensorView<'a>,
    pub read_logit: Option<TensorView<'a>>,
    pub write_logit: Option<TensorView<'a>>,
    pub retention_logit: Option<TensorView<'a>>,
    pub experts: Vec<NemoChonkExpertViews<'a>>,
}

/// MTP drafter tensors (`mtp_layers.0.*` plus the shared norms / linear).
pub struct NemoChonkMtpViews<'a> {
    pub mtp_norm_e: TensorView<'a>,
    pub mtp_norm_h: TensorView<'a>,
    pub mtp_linear: TensorView<'a>,
    pub mtp_linear_qscale: Option<TensorView<'a>>,
    pub mtp_norm: TensorView<'a>,
    pub attention_norm: TensorView<'a>,
    pub ffn_norm: TensorView<'a>,
    pub shortcut_pre_norm: TensorView<'a>,
    pub dsa: NemoChonkDsaViews<'a>,
    pub moe: NemoChonkMoeViews<'a>,
}

impl NemoChonkWeightMap {
    /// Loads `consolidated.safetensors.index.json`, falling back to a single
    /// `consolidated-00001-of-00001.safetensors` or `model.safetensors` shard.
    /// Shards are opened on first tensor lookup.
    pub fn open(dir: &Path, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let weight_map = load_weight_map(dir)?;
        let mut shard_names: Vec<String> = weight_map.values().cloned().collect();
        shard_names.sort();
        shard_names.dedup();
        let mut shard_index = HashMap::new();
        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut archives = Vec::with_capacity(shard_names.len());
        for (i, name) in shard_names.into_iter().enumerate() {
            shard_index.insert(name.clone(), i);
            shard_paths.push(dir.join(name));
            archives.push(OnceLock::new());
        }
        let mut by_name = HashMap::with_capacity(weight_map.len());
        for (tensor, shard) in weight_map {
            let i = *shard_index
                .get(&shard)
                .ok_or_else(|| format!("index maps {tensor} to unknown shard {shard}"))?;
            by_name.insert(tensor, i);
        }
        Ok(Self {
            cfg: cfg.clone(),
            shard_paths,
            archives,
            by_name,
        })
    }

    pub fn config(&self) -> &NemoChonkConfig {
        &self.cfg
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>, String> {
        if is_vision_tensor(name) {
            return Err(format!("vision tensor {name} is skipped in text-only mode"));
        }
        let i = *self
            .by_name
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        self.archive(i)?.get(name)
    }

    fn archive(&self, i: usize) -> Result<&SafetensorsArchive, String> {
        if let Some(a) = self.archives[i].get() {
            return Ok(a);
        }
        let opened = SafetensorsArchive::open(&self.shard_paths[i])?;
        let _ = self.archives[i].set(opened);
        self.archives[i]
            .get()
            .ok_or_else(|| format!("failed to cache shard {}", self.shard_paths[i].display()))
    }

    fn expect(
        &self,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<TensorView<'_>, String> {
        let view = self.tensor(name)?;
        view.expect_dtype(dtype)
            .map_err(|e| format!("{name}: {e}"))?;
        view.expect_shape(shape)
            .map_err(|e| format!("{name}: {e}"))?;
        Ok(view)
    }

    fn optional(
        &self,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<Option<TensorView<'_>>, String> {
        if self.contains(name) {
            Ok(Some(self.expect(name, dtype, shape)?))
        } else {
            Ok(None)
        }
    }

    fn layer_name(sublayer: usize, suffix: &str) -> String {
        format!("layers.{sublayer}.{suffix}")
    }

    fn lookup_layer(
        &self,
        primary: usize,
        fallback: Option<usize>,
        suffix: &str,
    ) -> Result<String, String> {
        let primary_name = Self::layer_name(primary, suffix);
        if self.contains(&primary_name) {
            return Ok(primary_name);
        }
        if let Some(fb) = fallback {
            let fallback_name = Self::layer_name(fb, suffix);
            if self.contains(&fallback_name) {
                return Ok(fallback_name);
            }
        }
        Err(format!(
            "missing tensor {primary_name}{}",
            fallback
                .map(|fb| format!(" (also tried layers.{fb}.{suffix})"))
                .unwrap_or_default()
        ))
    }

    fn block(&self, block_idx: usize) -> Result<&NemoChonkBlockSpec, String> {
        self.cfg
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("block_idx {block_idx} out of range"))
    }

    /// Top-level embedding, head, final norm and wide-residual readout.
    pub fn top_level(&self) -> Result<NemoChonkTopLevelViews<'_>, String> {
        let dim = self.cfg.dim;
        let vocab = self.cfg.vocab_size;
        let streams = self.cfg.residual.wide_residual.num_residuals;
        Ok(NemoChonkTopLevelViews {
            tok_embeddings: self.expect("tok_embeddings.weight", DType::BF16, &[vocab, dim])?,
            output: self.expect("output.weight", DType::BF16, &[vocab, dim])?,
            norm: self.expect("norm.weight", DType::BF16, &[dim])?,
            wide_residual_readout: self.expect(
                "wide_residual_readout.read_logit",
                DType::BF16,
                &[streams],
            )?,
        })
    }

    /// Mixer tensors for `block_idx` (GDP or DSA, including optional `qscale_weight`).
    pub fn mixer(&self, block_idx: usize) -> Result<MixerViews<'_>, String> {
        let block = self.block(block_idx)?;
        match block.mixer {
            NemoChonkMixerKind::Gdp => Ok(MixerViews::Gdp(self.gdp_mixer(block)?)),
            NemoChonkMixerKind::Dsa => Ok(MixerViews::Dsa(self.dsa_mixer_at(block.mixer_sublayer)?)),
        }
    }

    fn gdp_mixer(&self, block: &NemoChonkBlockSpec) -> Result<NemoChonkGdpViews<'_>, String> {
        let m = block.mixer_sublayer;
        let dim = self.cfg.dim;
        let q = self.cfg.gdp_q_dim();
        let k = self.cfg.gdp_k_dim();
        let v = self.cfg.gdp_v_dim();
        let out = self.cfg.gdp_out_dim();
        let ksz = self.cfg.gdp.conv_kernel_size;
        let streams = self.cfg.residual.wide_residual.num_residuals;
        let n = |s: &str| Self::layer_name(m, s);
        Ok(NemoChonkGdpViews {
            wq: self.expect(&n("attention.wq.weight"), DType::BF16, &[q, dim])?,
            wk: self.expect(&n("attention.wk.weight"), DType::BF16, &[k, dim])?,
            wv: self.expect(&n("attention.wv.weight"), DType::BF16, &[v, dim])?,
            wo: self.expect(&n("attention.wo.weight"), DType::BF16, &[dim, out])?,
            wo_gate: self.expect(&n("attention.wo_gate.weight"), DType::BF16, &[out, dim])?,
            w_decay: self.expect(
                &n("attention.w_decay.weight"),
                DType::BF16,
                &[self.cfg.gdp.n_v_heads, dim],
            )?,
            w_beta: self.expect(
                &n("attention.w_beta.weight"),
                DType::BF16,
                &[self.cfg.gdp.n_v_heads * self.cfg.gdp.num_householder, dim],
            )?,
            q_conv1d: self.expect(&n("attention.q_conv1d.weight"), DType::BF16, &[q, ksz])?,
            k_conv1d: self.expect(&n("attention.k_conv1d.weight"), DType::BF16, &[k, ksz])?,
            v_conv1d: self.expect(&n("attention.v_conv1d.weight"), DType::BF16, &[v, ksz])?,
            o_norm: self.expect(&n("attention.o_norm.weight"), DType::BF16, &[out])?,
            a_log: self.expect(
                &n("attention.decay.A_log"),
                DType::BF16,
                &[self.cfg.gdp.n_v_heads],
            )?,
            dt_bias: self.expect(
                &n("attention.decay.dt_bias"),
                DType::BF16,
                &[self.cfg.gdp.n_v_heads],
            )?,
            attention_norm: self.expect(&n("attention_norm.weight"), DType::BF16, &[dim])?,
            read_logit: self.expect(
                &n("attention_connection.reader.read_logit"),
                DType::BF16,
                &[streams],
            )?,
            write_logit: self.expect(
                &n("attention_connection.writer.write_logit"),
                DType::BF16,
                &[streams],
            )?,
            retention_logit: self.expect(
                &n("attention_connection.writer.discount.retention_logit"),
                DType::BF16,
                &[streams],
            )?,
        })
    }

    fn dsa_mixer_at(&self, sublayer: usize) -> Result<NemoChonkDsaViews<'_>, String> {
        self.dsa_named(&|s| Self::layer_name(sublayer, s), true, &self.cfg.dsa)
    }

    fn dsa_named(
        &self,
        n: &dyn Fn(&str) -> String,
        with_connections: bool,
        dsa: &crate::nemochonk_config::NemoChonkDsaConfig,
    ) -> Result<NemoChonkDsaViews<'_>, String> {
        let dim = self.cfg.dim;
        let q = self.cfg.n_heads * self.cfg.head_dim;
        let kv = self.cfg.n_kv_heads * self.cfg.head_dim;
        let iq = dsa.n_heads * dsa.head_dim;
        let streams = self.cfg.residual.wide_residual.num_residuals;
        let qscale = |out: usize, inn: usize| vec![out, inn / 32];
        let attention_norm = self.expect(&n("attention_norm.weight"), DType::BF16, &[dim])?;
        let (read_logit, write_logit, retention_logit) = if with_connections {
            (
                Some(self.expect(
                    &n("attention_connection.reader.read_logit"),
                    DType::BF16,
                    &[streams],
                )?),
                Some(self.expect(
                    &n("attention_connection.writer.write_logit"),
                    DType::BF16,
                    &[streams],
                )?),
                Some(self.expect(
                    &n("attention_connection.writer.discount.retention_logit"),
                    DType::BF16,
                    &[streams],
                )?),
            )
        } else {
            (None, None, None)
        };
        Ok(NemoChonkDsaViews {
            wq: self.expect(&n("attention.wq.weight"), DType::BF16, &[q, dim])?,
            wk: self.expect(&n("attention.wk.weight"), DType::BF16, &[kv, dim])?,
            wv: self.expect(&n("attention.wv.weight"), DType::BF16, &[kv, dim])?,
            wo: self.expect(&n("attention.wo.weight"), DType::BF16, &[dim, q])?,
            wq_qscale: self.optional(
                &n("attention.wq.qscale_weight"),
                DType::F32,
                &qscale(q, dim),
            )?,
            wk_qscale: self.optional(
                &n("attention.wk.qscale_weight"),
                DType::F32,
                &qscale(kv, dim),
            )?,
            wv_qscale: self.optional(
                &n("attention.wv.qscale_weight"),
                DType::F32,
                &qscale(kv, dim),
            )?,
            wo_qscale: self.optional(
                &n("attention.wo.qscale_weight"),
                DType::F32,
                &qscale(dim, q),
            )?,
            indexer_wq_b: self.expect(&n("attention.indexer.wq_b.weight"), DType::BF16, &[iq, dim])?,
            indexer_wq_b_qscale: self.optional(
                &n("attention.indexer.wq_b.qscale_weight"),
                DType::F32,
                &qscale(iq, dim),
            )?,
            indexer_wk: self.expect(
                &n("attention.indexer.wk.weight"),
                DType::BF16,
                &[dsa.head_dim, dim],
            )?,
            indexer_weights_proj: self.expect(
                &n("attention.indexer.weights_proj.weight"),
                DType::BF16,
                &[dsa.n_heads, dim],
            )?,
            indexer_q_input_norm_weight: self.expect(
                &n("attention.indexer.q_input_norm.weight"),
                DType::BF16,
                &[dim],
            )?,
            indexer_q_input_norm_bias: self.expect(
                &n("attention.indexer.q_input_norm.bias"),
                DType::BF16,
                &[dim],
            )?,
            indexer_k_norm_weight: self.expect(
                &n("attention.indexer.k_norm.weight"),
                DType::BF16,
                &[dsa.head_dim],
            )?,
            indexer_k_norm_bias: self.expect(
                &n("attention.indexer.k_norm.bias"),
                DType::BF16,
                &[dsa.head_dim],
            )?,
            attention_norm,
            read_logit,
            write_logit,
            retention_logit,
        })
    }

    /// Dense or Shortcut-MoE tensors for `block_idx`.
    pub fn ffn(&self, block_idx: usize) -> Result<FfnViews<'_>, String> {
        let block = self.block(block_idx)?;
        match block.ffn {
            NemoChonkFfnKind::None => Err(format!("block {block_idx} has no FFN")),
            NemoChonkFfnKind::Dense => Ok(FfnViews::Dense(self.dense_ffn(block)?)),
            NemoChonkFfnKind::Moe => Ok(FfnViews::Moe(self.moe_ffn(block)?)),
        }
    }

    fn dense_ffn(&self, block: &NemoChonkBlockSpec) -> Result<NemoChonkDenseFfnViews<'_>, String> {
        let f = block
            .ffn_sublayer
            .ok_or_else(|| format!("block {} missing dense ffn_sublayer", block.block_idx))?;
        let dim = self.cfg.dim;
        let hidden = self.cfg.hidden_dim;
        let streams = self.cfg.residual.wide_residual.num_residuals;
        let n = |s: &str| Self::layer_name(f, s);
        Ok(NemoChonkDenseFfnViews {
            w1: self.expect(&n("ffn.ffn.w1.weight"), DType::BF16, &[hidden, dim])?,
            w2: self.expect(&n("ffn.ffn.w2.weight"), DType::BF16, &[dim, hidden])?,
            w1_qscale: self.optional(
                &n("ffn.ffn.w1.qscale_weight"),
                DType::F32,
                &[hidden, dim / 32],
            )?,
            w2_qscale: self.optional(
                &n("ffn.ffn.w2.qscale_weight"),
                DType::F32,
                &[dim, hidden / 32],
            )?,
            ffn_norm: self.expect(&n("ffn_norm.weight"), DType::BF16, &[dim])?,
            read_logit: self.expect(
                &n("ffn_connection.reader.read_logit"),
                DType::BF16,
                &[streams],
            )?,
            write_logit: self.expect(
                &n("ffn_connection.writer.write_logit"),
                DType::BF16,
                &[streams],
            )?,
            retention_logit: self.expect(
                &n("ffn_connection.writer.discount.retention_logit"),
                DType::BF16,
                &[streams],
            )?,
        })
    }

    fn moe_ffn(&self, block: &NemoChonkBlockSpec) -> Result<NemoChonkMoeViews<'_>, String> {
        self.moe_named(
            block.mixer_sublayer,
            block.ffn_sublayer,
            self.cfg.moe.num_experts,
            true,
        )
    }

    fn moe_named(
        &self,
        mixer: usize,
        ffn: Option<usize>,
        n_experts: usize,
        wide: bool,
    ) -> Result<NemoChonkMoeViews<'_>, String> {
        let dim = self.cfg.dim;
        let latent = self.cfg.moe.expert_latent_dim;
        let hidden = self.cfg.moe.expert_hidden_dim;
        let streams = self.cfg.residual.wide_residual.num_residuals;
        let moe = |suffix: &str| self.lookup_layer(mixer, ffn, suffix);
        let conn_primary = ffn.unwrap_or(mixer);
        let conn_fallback = if ffn.is_some() { Some(mixer) } else { None };
        let conn = |suffix: &str| self.lookup_layer(conn_primary, conn_fallback, suffix);

        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            experts.push(NemoChonkExpertViews {
                w1: self.expect(
                    &moe(&format!("experts.{e}.w1.weight"))?,
                    DType::U8,
                    &[hidden, latent / 2],
                )?,
                w1_scale: self.expect(
                    &moe(&format!("experts.{e}.w1.weight_scale"))?,
                    DType::U8,
                    &[hidden, latent / 32],
                )?,
                w2: self.expect(
                    &moe(&format!("experts.{e}.w2.weight"))?,
                    DType::U8,
                    &[latent, hidden / 2],
                )?,
                w2_scale: self.expect(
                    &moe(&format!("experts.{e}.w2.weight_scale"))?,
                    DType::U8,
                    &[latent, hidden / 32],
                )?,
            });
        }
        let (read_logit, write_logit, retention_logit) = if wide {
            (
                Some(self.expect(
                    &conn("ffn_connection.reader.read_logit")?,
                    DType::BF16,
                    &[streams],
                )?),
                Some(self.expect(
                    &conn("ffn_connection.writer.write_logit")?,
                    DType::BF16,
                    &[streams],
                )?),
                Some(self.expect(
                    &conn("ffn_connection.writer.discount.retention_logit")?,
                    DType::BF16,
                    &[streams],
                )?),
            )
        } else {
            (None, None, None)
        };
        Ok(NemoChonkMoeViews {
            gate: self.expect(
                &moe("gate.weight")?,
                DType::BF16,
                &[self.cfg.moe.num_experts, dim],
            )?,
            router_biases: self.expect(
                &moe("router_biases")?,
                DType::F32,
                &[self.cfg.moe.num_experts],
            )?,
            down_proj: self.expect(
                &moe("routed_expert_down_proj.weight")?,
                DType::BF16,
                &[latent, dim],
            )?,
            up_proj: self.expect(
                &moe("routed_expert_up_proj.weight")?,
                DType::BF16,
                &[dim, latent],
            )?,
            routed_norm: self.expect(&moe("routed_expert_norm.weight")?, DType::BF16, &[latent])?,
            shared_w1: self.expect(&moe("shared_experts.w1.weight")?, DType::BF16, &[hidden, dim])?,
            shared_w2: self.expect(&moe("shared_experts.w2.weight")?, DType::BF16, &[dim, hidden])?,
            shared_w1_qscale: match moe("shared_experts.w1.qscale_weight") {
                Ok(name) => self.optional(&name, DType::F32, &[hidden, dim / 32])?,
                Err(_) => None,
            },
            shared_w2_qscale: match moe("shared_experts.w2.qscale_weight") {
                Ok(name) => self.optional(&name, DType::F32, &[dim, hidden / 32])?,
                Err(_) => None,
            },
            shortcut_pre_norm: self.expect(
                &moe("shortcut_moe_pre_norm.weight")?,
                DType::BF16,
                &[dim],
            )?,
            shortcut_read_logit: match moe("shortcut_moe_reader.read_logit") {
                Ok(name) => Some(self.expect(&name, DType::BF16, &[streams])?),
                Err(_) if !wide => None,
                Err(e) => return Err(e),
            },
            ffn_norm: self.expect(&conn("ffn_norm.weight")?, DType::BF16, &[dim])?,
            read_logit,
            write_logit,
            retention_logit,
            experts,
        })
    }

    /// MTP tensors. Attention uses the MTP DSA config (BF16 KV, FP8 indexer).
    pub fn mtp(&self) -> Result<NemoChonkMtpViews<'_>, String> {
        if self.cfg.mtp.is_none() {
            return Err("params.json has no mtp section".into());
        }
        let dim = self.cfg.dim;
        let dsa_cfg = self
            .cfg
            .mtp
            .as_ref()
            .and_then(|m| m.dsa.as_ref())
            .unwrap_or(&self.cfg.dsa);
        let dsa = self.dsa_named(&|s| format!("mtp_layers.0.{s}"), false, dsa_cfg)?;
        let moe = self.moe_mtp()?;
        Ok(NemoChonkMtpViews {
            mtp_norm_e: self.expect("mtp_norm_e.weight", DType::BF16, &[dim])?,
            mtp_norm_h: self.expect("mtp_norm_h.weight", DType::BF16, &[dim])?,
            mtp_linear: self.expect("mtp_linear.weight", DType::BF16, &[dim, 2 * dim])?,
            mtp_linear_qscale: self.optional(
                "mtp_linear.qscale_weight",
                DType::F32,
                &[dim, (2 * dim) / 32],
            )?,
            mtp_norm: self.expect("mtp_norm.weight", DType::BF16, &[dim])?,
            attention_norm: self.expect("mtp_layers.0.attention_norm.weight", DType::BF16, &[dim])?,
            ffn_norm: self.expect("mtp_layers.0.ffn_norm.weight", DType::BF16, &[dim])?,
            shortcut_pre_norm: self.expect(
                "mtp_layers.0.shortcut_moe_pre_norm.weight",
                DType::BF16,
                &[dim],
            )?,
            dsa,
            moe,
        })
    }

    fn moe_mtp(&self) -> Result<NemoChonkMoeViews<'_>, String> {
        let dim = self.cfg.dim;
        let latent = self.cfg.moe.expert_latent_dim;
        let hidden = self.cfg.moe.expert_hidden_dim;
        let n_experts = self.cfg.moe.num_experts;
        let n = |s: &str| format!("mtp_layers.0.{s}");
        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            experts.push(NemoChonkExpertViews {
                w1: self.expect(
                    &n(&format!("experts.{e}.w1.weight")),
                    DType::U8,
                    &[hidden, latent / 2],
                )?,
                w1_scale: self.expect(
                    &n(&format!("experts.{e}.w1.weight_scale")),
                    DType::U8,
                    &[hidden, latent / 32],
                )?,
                w2: self.expect(
                    &n(&format!("experts.{e}.w2.weight")),
                    DType::U8,
                    &[latent, hidden / 2],
                )?,
                w2_scale: self.expect(
                    &n(&format!("experts.{e}.w2.weight_scale")),
                    DType::U8,
                    &[latent, hidden / 32],
                )?,
            });
        }
        Ok(NemoChonkMoeViews {
            gate: self.expect(&n("gate.weight"), DType::BF16, &[n_experts, dim])?,
            router_biases: self.expect(&n("router_biases"), DType::F32, &[n_experts])?,
            down_proj: self.expect(
                &n("routed_expert_down_proj.weight"),
                DType::BF16,
                &[latent, dim],
            )?,
            up_proj: self.expect(
                &n("routed_expert_up_proj.weight"),
                DType::BF16,
                &[dim, latent],
            )?,
            routed_norm: self.expect(&n("routed_expert_norm.weight"), DType::BF16, &[latent])?,
            shared_w1: self.expect(&n("shared_experts.w1.weight"), DType::BF16, &[hidden, dim])?,
            shared_w2: self.expect(&n("shared_experts.w2.weight"), DType::BF16, &[dim, hidden])?,
            shared_w1_qscale: self.optional(
                &n("shared_experts.w1.qscale_weight"),
                DType::F32,
                &[hidden, dim / 32],
            )?,
            shared_w2_qscale: self.optional(
                &n("shared_experts.w2.qscale_weight"),
                DType::F32,
                &[dim, hidden / 32],
            )?,
            shortcut_pre_norm: self.expect(
                &n("shortcut_moe_pre_norm.weight"),
                DType::BF16,
                &[dim],
            )?,
            shortcut_read_logit: self.optional(
                &n("shortcut_moe_reader.read_logit"),
                DType::BF16,
                &[self.cfg.residual.wide_residual.num_residuals],
            )?,
            ffn_norm: self.expect(&n("ffn_norm.weight"), DType::BF16, &[dim])?,
            read_logit: None,
            write_logit: None,
            retention_logit: None,
            experts,
        })
    }
}

/// Mixer lookup result.
pub enum MixerViews<'a> {
    Gdp(NemoChonkGdpViews<'a>),
    Dsa(NemoChonkDsaViews<'a>),
}

/// FFN lookup result.
pub enum FfnViews<'a> {
    Dense(NemoChonkDenseFfnViews<'a>),
    Moe(NemoChonkMoeViews<'a>),
}

fn load_weight_map(dir: &Path) -> Result<HashMap<String, String>, String> {
    let index = dir.join("consolidated.safetensors.index.json");
    if index.is_file() {
        let text = fs::read_to_string(&index)
            .map_err(|e| format!("failed to read {}: {e}", index.display()))?;
        let idx: IndexFile =
            serde_json::from_str(&text).map_err(|e| format!("invalid {}: {e}", index.display()))?;
        return Ok(idx
            .weight_map
            .into_iter()
            .filter(|(name, _)| !is_vision_tensor(name))
            .collect());
    }
    for candidate in [
        "consolidated-00001-of-00001.safetensors",
        "model.safetensors",
        "consolidated.safetensors",
    ] {
        let path = dir.join(candidate);
        if path.is_file() {
            let archive = SafetensorsArchive::open(&path)?;
            let mut map = HashMap::new();
            for name in archive.names() {
                if !is_vision_tensor(name) {
                    map.insert(name.to_string(), candidate.to_string());
                }
            }
            return Ok(map);
        }
    }
    Err(format!(
        "no consolidated.safetensors.index.json or fallback shard in {}",
        dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_config::NemoChonkConfig;
    use std::collections::BTreeMap;

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nemochonk-weights-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (&str, Vec<usize>, Vec<u8>)>) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, (dtype, shape, bytes)) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let mut h = serde_json::Value::Object(header).to_string().into_bytes();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    fn zeros(dtype: &str, shape: &[usize]) -> Vec<u8> {
        let n: usize = shape.iter().product();
        let width = match dtype {
            "BF16" => 2,
            "F32" => 4,
            "U8" => 1,
            other => panic!("dtype {other}"),
        };
        vec![0u8; n * width]
    }

    fn insert(
        t: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
        name: &str,
        dtype: &'static str,
        shape: Vec<usize>,
    ) {
        t.insert(name.to_string(), (dtype, shape.clone(), zeros(dtype, &shape)));
    }

    /// Tiny hybrid `*E*-` : DSA+MoE block then DSA+dense. Dims divide by 32.
    fn tiny_params() -> String {
        r#"{
          "dim": 32,
          "n_layers": 4,
          "head_dim": 32,
          "hidden_dim": 64,
          "n_heads": 2,
          "n_kv_heads": 1,
          "norm_eps": 1e-5,
          "vocab_size": 16,
          "max_position_embeddings": 128,
          "dsa": {"topk": 8, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
          "moe": {
            "num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 1.0,
            "expert_hidden_dim": 32, "num_shared_experts": 1, "expert_latent_dim": 32
          },
          "hybrid_layer_pattern": "*E*-",
          "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 16, "v_head_dim": 16, "conv_kernel_size": 4, "num_householder": 1},
          "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
          "mtp": {"n_layers": 1, "depth": 1, "is_moe": true, "shortcut_moe": true,
                  "dsa": {"topk": 8, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": false}}
        }"#
        .into()
    }

    fn fill_dsa(t: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>, prefix: &str, connections: bool) {
        insert(t, &format!("{prefix}attention.wq.weight"), "BF16", vec![64, 32]);
        insert(t, &format!("{prefix}attention.wk.weight"), "BF16", vec![32, 32]);
        insert(t, &format!("{prefix}attention.wv.weight"), "BF16", vec![32, 32]);
        insert(t, &format!("{prefix}attention.wo.weight"), "BF16", vec![32, 64]);
        insert(t, &format!("{prefix}attention.wq.qscale_weight"), "F32", vec![64, 1]);
        insert(t, &format!("{prefix}attention.wk.qscale_weight"), "F32", vec![32, 1]);
        insert(t, &format!("{prefix}attention.wv.qscale_weight"), "F32", vec![32, 1]);
        insert(t, &format!("{prefix}attention.wo.qscale_weight"), "F32", vec![32, 2]);
        insert(t, &format!("{prefix}attention.indexer.wq_b.weight"), "BF16", vec![32, 32]);
        insert(t, &format!("{prefix}attention.indexer.wq_b.qscale_weight"), "F32", vec![32, 1]);
        insert(t, &format!("{prefix}attention.indexer.wk.weight"), "BF16", vec![16, 32]);
        insert(t, &format!("{prefix}attention.indexer.weights_proj.weight"), "BF16", vec![2, 32]);
        insert(t, &format!("{prefix}attention.indexer.q_input_norm.weight"), "BF16", vec![32]);
        insert(t, &format!("{prefix}attention.indexer.q_input_norm.bias"), "BF16", vec![32]);
        insert(t, &format!("{prefix}attention.indexer.k_norm.weight"), "BF16", vec![16]);
        insert(t, &format!("{prefix}attention.indexer.k_norm.bias"), "BF16", vec![16]);
        insert(t, &format!("{prefix}attention_norm.weight"), "BF16", vec![32]);
        if connections {
            insert(t, &format!("{prefix}attention_connection.reader.read_logit"), "BF16", vec![3]);
            insert(t, &format!("{prefix}attention_connection.writer.write_logit"), "BF16", vec![3]);
            insert(
                t,
                &format!("{prefix}attention_connection.writer.discount.retention_logit"),
                "BF16",
                vec![3],
            );
        }
    }

    fn fill_moe(
        t: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
        moe_prefix: &str,
        conn_prefix: &str,
        connections: bool,
    ) {
        for e in 0..2 {
            insert(t, &format!("{moe_prefix}experts.{e}.w1.weight"), "U8", vec![32, 16]);
            insert(t, &format!("{moe_prefix}experts.{e}.w1.weight_scale"), "U8", vec![32, 1]);
            insert(t, &format!("{moe_prefix}experts.{e}.w2.weight"), "U8", vec![32, 16]);
            insert(t, &format!("{moe_prefix}experts.{e}.w2.weight_scale"), "U8", vec![32, 1]);
        }
        insert(t, &format!("{moe_prefix}gate.weight"), "BF16", vec![2, 32]);
        insert(t, &format!("{moe_prefix}router_biases"), "F32", vec![2]);
        insert(t, &format!("{moe_prefix}routed_expert_down_proj.weight"), "BF16", vec![32, 32]);
        insert(t, &format!("{moe_prefix}routed_expert_up_proj.weight"), "BF16", vec![32, 32]);
        insert(t, &format!("{moe_prefix}routed_expert_norm.weight"), "BF16", vec![32]);
        insert(t, &format!("{moe_prefix}shared_experts.w1.weight"), "BF16", vec![32, 32]);
        insert(t, &format!("{moe_prefix}shared_experts.w2.weight"), "BF16", vec![32, 32]);
        insert(t, &format!("{moe_prefix}shared_experts.w1.qscale_weight"), "F32", vec![32, 1]);
        insert(t, &format!("{moe_prefix}shared_experts.w2.qscale_weight"), "F32", vec![32, 1]);
        insert(t, &format!("{moe_prefix}shortcut_moe_pre_norm.weight"), "BF16", vec![32]);
        insert(t, &format!("{moe_prefix}shortcut_moe_reader.read_logit"), "BF16", vec![3]);
        insert(t, &format!("{conn_prefix}ffn_norm.weight"), "BF16", vec![32]);
        if connections {
            insert(t, &format!("{conn_prefix}ffn_connection.reader.read_logit"), "BF16", vec![3]);
            insert(t, &format!("{conn_prefix}ffn_connection.writer.write_logit"), "BF16", vec![3]);
            insert(
                t,
                &format!("{conn_prefix}ffn_connection.writer.discount.retention_logit"),
                "BF16",
                vec![3],
            );
        }
    }

    fn fill_common(t: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>) {
        insert(t, "tok_embeddings.weight", "BF16", vec![16, 32]);
        insert(t, "output.weight", "BF16", vec![16, 32]);
        insert(t, "norm.weight", "BF16", vec![32]);
        insert(t, "wide_residual_readout.read_logit", "BF16", vec![3]);
        insert(t, "vision_encoder.dummy", "BF16", vec![1]);
        fill_dsa(t, "layers.0.", true);
        fill_dsa(t, "layers.2.", true);
        // Dense FFN on sublayer 3.
        insert(t, "layers.3.ffn.ffn.w1.weight", "BF16", vec![64, 32]);
        insert(t, "layers.3.ffn.ffn.w2.weight", "BF16", vec![32, 64]);
        insert(t, "layers.3.ffn.ffn.w1.qscale_weight", "F32", vec![64, 1]);
        insert(t, "layers.3.ffn.ffn.w2.qscale_weight", "F32", vec![32, 2]);
        insert(t, "layers.3.ffn_norm.weight", "BF16", vec![32]);
        insert(t, "layers.3.ffn_connection.reader.read_logit", "BF16", vec![3]);
        insert(t, "layers.3.ffn_connection.writer.write_logit", "BF16", vec![3]);
        insert(t, "layers.3.ffn_connection.writer.discount.retention_logit", "BF16", vec![3]);
        // MTP
        insert(t, "mtp_norm_e.weight", "BF16", vec![32]);
        insert(t, "mtp_norm_h.weight", "BF16", vec![32]);
        insert(t, "mtp_linear.weight", "BF16", vec![32, 64]);
        insert(t, "mtp_linear.qscale_weight", "F32", vec![32, 2]);
        insert(t, "mtp_norm.weight", "BF16", vec![32]);
        fill_dsa(t, "mtp_layers.0.", false);
        fill_moe(t, "mtp_layers.0.", "mtp_layers.0.", false);
    }

    fn write_checkpoint(dir: &Path, d381_quirk: bool) {
        std::fs::write(dir.join("params.json"), tiny_params()).unwrap();
        let mut t = BTreeMap::new();
        fill_common(&mut t);
        if d381_quirk {
            // MoE body on mixer sublayer 0; ffn_norm / connection on FFN sublayer 1.
            fill_moe(&mut t, "layers.0.", "layers.1.", true);
        } else {
            // Fallback layout: everything on the FFN sublayer.
            fill_moe(&mut t, "layers.1.", "layers.1.", true);
        }
        let shard = "consolidated-00001-of-00001.safetensors";
        write_safetensors(&dir.join(shard), &t);
        let mut map = serde_json::Map::new();
        for name in t.keys() {
            map.insert(name.clone(), serde_json::Value::String(shard.into()));
        }
        std::fs::write(
            dir.join("consolidated.safetensors.index.json"),
            serde_json::json!({"weight_map": map}).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn binds_d381_moe_quirk_and_dense_ffn_sublayer() {
        let dir = tmp_dir("d381");
        write_checkpoint(&dir, true);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        assert_eq!(cfg.blocks.len(), 2);
        assert_eq!(cfg.blocks_of_sublayers, vec![0, 0, 1, 1]);
        let map = NemoChonkWeightMap::open(&dir, &cfg).unwrap();
        assert!(!map.contains("vision_encoder.dummy"));
        let top = map.top_level().unwrap();
        assert_eq!(top.tok_embeddings.meta.shape, vec![16, 32]);
        match map.mixer(0).unwrap() {
            MixerViews::Dsa(dsa) => {
                assert_eq!(dsa.wq.meta.shape, vec![64, 32]);
                assert!(dsa.wq_qscale.is_some());
            }
            MixerViews::Gdp(_) => panic!("block 0 is DSA"),
        }
        match map.ffn(0).unwrap() {
            FfnViews::Moe(moe) => {
                assert_eq!(moe.experts.len(), 2);
                assert_eq!(moe.gate.meta.name, "layers.0.gate.weight");
                assert_eq!(moe.experts[0].w1.meta.name, "layers.0.experts.0.w1.weight");
                assert_eq!(moe.ffn_norm.meta.name, "layers.1.ffn_norm.weight");
                assert_eq!(
                    moe.read_logit.unwrap().meta.name,
                    "layers.1.ffn_connection.reader.read_logit"
                );
            }
            FfnViews::Dense(_) => panic!("block 0 is MoE"),
        }
        match map.ffn(1).unwrap() {
            FfnViews::Dense(dense) => {
                assert_eq!(dense.w1.meta.name, "layers.3.ffn.ffn.w1.weight");
                assert_eq!(dense.ffn_norm.meta.name, "layers.3.ffn_norm.weight");
            }
            FfnViews::Moe(_) => panic!("block 1 is dense"),
        }
        let mtp = map.mtp().unwrap();
        assert_eq!(mtp.mtp_linear.meta.shape, vec![32, 64]);
        assert_eq!(mtp.moe.experts.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn moe_lookup_falls_back_to_ffn_sublayer() {
        let dir = tmp_dir("fallback");
        write_checkpoint(&dir, false);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let map = NemoChonkWeightMap::open(&dir, &cfg).unwrap();
        match map.ffn(0).unwrap() {
            FfnViews::Moe(moe) => {
                assert_eq!(moe.gate.meta.name, "layers.1.gate.weight");
                assert_eq!(moe.ffn_norm.meta.name, "layers.1.ffn_norm.weight");
            }
            FfnViews::Dense(_) => panic!("expected MoE"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_shape_mismatch() {
        let dir = tmp_dir("shape");
        write_checkpoint(&dir, true);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let map = NemoChonkWeightMap::open(&dir, &cfg).unwrap();
        let err = map
            .expect("tok_embeddings.weight", DType::BF16, &[1, 1])
            .unwrap_err();
        assert!(err.contains("shape mismatch"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn public_hf_index_keeps_moe_and_ffn_on_the_mixer_sublayer() {
        let dir = PathBuf::from("/tmp/nemochonk-meta");
        if !dir.join("params.json").is_file()
            || !dir.join("consolidated.safetensors.index.json").is_file()
        {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let map = NemoChonkWeightMap::open(&dir, &cfg).unwrap();
        assert_eq!(cfg.blocks[3].mixer_sublayer, 5);
        assert_eq!(cfg.blocks[3].ffn_sublayer, Some(6));
        assert_eq!(cfg.blocks_of_sublayers[5], 3);
        assert_eq!(cfg.blocks_of_sublayers[6], 3);
        assert!(map.contains("layers.5.experts.0.w1.weight"));
        assert!(map.contains("layers.5.gate.weight"));
        assert!(map.contains("layers.5.ffn_norm.weight"));
        assert!(map.contains("layers.5.ffn_connection.reader.read_logit"));
        assert!(!map.contains("layers.6.experts.0.w1.weight"));
        assert!(!map.contains("layers.6.ffn_norm.weight"));
        assert!(!map.contains("vision_encoder.dummy"));
    }
}
