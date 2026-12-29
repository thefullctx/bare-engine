//! Inkling-2 loop checkpoints. Effective layer order is significant even
//! when multiple passes share the same physical weights.
use crate::{
    dspark::DsparkEngine,
    prefix_cache::ssd_cache::format::{quant_flags, ArchKind, BareCompatSpec},
    qwen3_moe_v2::{layout_hash, ContiguousAdapter, Qwen3MoeV2Layout, Regions, Target},
    InklingEngine,
};
use bare_cuda::CudaStream;

pub use crate::qwen3_moe_v2::{
    invalidate_from_pos, HybridPageSource, Qwen3MoeCompatIdentity as Inkling2CompatIdentity,
    PAGE_TOKENS,
};
pub type Inkling2HybridAdapter<'a> = ContiguousAdapter<'a, InklingEngine>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inkling2V2Layout {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub kv_caps: Vec<usize>,
    /// DSpark K/V layer count and bytes per row of one plane.
    pub drafter: Option<(usize, usize)>,
}
impl Inkling2V2Layout {
    pub fn from_engine(engine: &InklingEngine, draft: Option<&DsparkEngine>) -> Self {
        let cfg = &engine.config().text_config;
        Self {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            max_seq_len: engine.max_seq_len(),
            kv_caps: engine.v2_kv_caps().to_vec(),
            drafter: draft.map(|d| {
                let regions = d.ssd_ctx_regions(engine.max_seq_len(), 1);
                (regions.len() / 2, regions.first().map_or(0, |r| r.1))
            }),
        }
    }
    pub fn sha256(&self) -> [u8; 32] {
        let (layers, bytes) = self.drafter.unwrap_or_default();
        // Full planes have no capacity-dependent state. Encode them as zero
        // so contexts with the same window geometry remain interoperable.
        layout_hash(
            b"BARE-INKLING2-LOOP-BSSD-V2-LAYOUT\0",
            [
                self.vocab_size,
                self.hidden_size,
                self.num_kv_heads,
                self.head_dim,
                self.kv_caps.len(),
                layers,
                bytes,
            ]
            .into_iter()
            .chain(self.kv_caps.iter().map(|&cap| {
                if cap == self.max_seq_len {
                    0
                } else {
                    cap
                }
            })),
        )
    }
    pub fn compat_spec(&self, id: &Inkling2CompatIdentity) -> Result<BareCompatSpec, String> {
        if self.hidden_size == 0
            || self.kv_caps.iter().any(|&n| n == 0 || n > self.max_seq_len)
            || self.drafter.is_some() != (id.quant_flags & quant_flags::HAS_DRAFTER != 0)
            || self.drafter.is_some() != (id.drafter_fp != [0; 16])
            || self
                .drafter
                .is_some_and(|(layers, row)| layers == 0 || row == 0)
        {
            return Err("invalid Inkling layout or DSpark identity".into());
        }
        let full = self
            .kv_caps
            .iter()
            .filter(|&&n| n == self.max_seq_len)
            .count();
        Qwen3MoeV2Layout {
            vocab_size: self.vocab_size,
            num_hidden_layers: full,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
        }
        .spec(id, ArchKind::Inkling2Loop, self.sha256())
    }
    fn regions(
        &self,
        logits: u64,
        layers: &[(u64, usize, usize)],
        draft: Vec<(u64, usize)>,
    ) -> Regions {
        let mut fixed = vec![(logits, self.vocab_size * 4)];
        let mut planes = Vec::new();
        // ssd_regions returns K, V, k_conv, v_conv, attn_conv, mlp_conv per layer.
        for (&cap, layer) in self.kv_caps.iter().zip(layers.as_chunks::<6>().0) {
            for &(ptr, _, bytes) in &layer[..2] {
                if cap == self.max_seq_len {
                    planes.push(ptr);
                } else {
                    fixed.push((ptr, bytes));
                }
            }
        }
        let ring_planes = fixed.len() - 1;
        for layer in layers.as_chunks::<6>().0 {
            fixed.extend(layer[2..].iter().map(|&(ptr, _, n)| (ptr, n)));
        }
        Regions {
            magic: *b"IK2M",
            ring_planes,
            capacity: self.max_seq_len,
            planes,
            fixed,
            draft,
        }
    }
}
impl Target for InklingEngine {
    fn prepare_restore(&mut self, pos: usize) -> Result<(), String> {
        self.ctx().set_current().map_err(|e| e.to_string())?;
        self.ensure_kv(pos)?;
        InklingEngine::stream(self).synchronize().map_err(|e| e.to_string())
    }
    fn stream(&self) -> Result<&CudaStream, String> {
        self.ctx().set_current().map_err(|e| e.to_string())?;
        Ok(InklingEngine::stream(self))
    }
    fn publish(&mut self, tokens: Vec<u32>) {
        self.adopt_v2(tokens)
    }
    fn reset(&mut self) {
        let _ = self.ctx().set_current();
        let _ = self.reset_caches();
    }
}
impl<'a> Inkling2HybridAdapter<'a> {
    /// As for DSpark inference, the drafter must belong to this engine and
    /// have been loaded at its context capacity.
    pub fn new(
        engine: &'a mut InklingEngine,
        draft: Option<&'a mut DsparkEngine>,
        id: &Inkling2CompatIdentity,
    ) -> Result<Self, String> {
        if id.adapter_fp != engine.active_lora_fingerprint() {
            return Err("Inkling adapter identity mismatch".into());
        }
        let layout = Inkling2V2Layout::from_engine(engine, draft.as_deref());
        let spec = layout.compat_spec(id)?;
        let tokens = engine.v2_tokens()?.to_vec();
        let layers = engine.ssd_regions(engine.max_seq_len());
        let draft_rows = draft
            .as_deref()
            .map(|d| d.ssd_ctx_regions(engine.max_seq_len(), 1))
            .unwrap_or_default();
        let regions = layout.regions(engine.v2_logits_ptr(), &layers, draft_rows);
        Self::device(engine, draft, spec, regions, tokens)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3_moe_v2::fixture;
    fn layout() -> Inkling2V2Layout {
        Inkling2V2Layout {
            vocab_size: 4,
            hidden_size: 8,
            num_kv_heads: 1,
            head_dim: 4,
            max_seq_len: 192,
            kv_caps: vec![192, 16, 192],
            drafter: Some((1, 8)),
        }
    }
    fn identity() -> Inkling2CompatIdentity {
        Inkling2CompatIdentity {
            drafter_fp: [9; 16],
            quant_flags: quant_flags::HAS_DRAFTER,
            ..fixture::identity()
        }
    }
    fn regions() -> Regions {
        let l = layout();
        let mut regions = vec![];
        for (i, &cap) in l.kv_caps.iter().enumerate() {
            for n in [cap * 8, cap * 8, 24, 24, 48, 48] {
                regions.push(((regions.len() + 1) as u64 * 2048, i, n));
            }
        }
        l.regions(0, &regions, vec![(40960, 8), (43008, 8)])
    }
    #[test]
    fn heterogeneous_prefix_and_ring_restore() {
        use crate::engine::{kv_targets, reset_bytes};
        let maxima = [1536, 1536, 128, 128, 1536, 1536];
        assert_eq!(kv_targets(&maxima, 8, 3, 64).unwrap(), [64; 6]);
        assert_eq!(kv_targets(&maxima, 8, 17, 64).unwrap(), [192, 192, 128, 128, 192, 192]);
        assert_eq!(kv_targets(&maxima, 8, 192, 1024).unwrap(), maxima);
        assert_eq!(reset_bytes(0, 128), 0);
        assert_eq!(reset_bytes(64, 128), 64);
        assert_eq!(reset_bytes(1024, 128), 128);
        let short = regions().mutable(8, 3);
        assert_eq!(short[1], (14336, 24, 128));
        assert_eq!(short[2], (16384, 24, 128));
        assert_eq!(regions().mutable(8, 17)[1], (14336, 128, 128));
    }

    #[test]
    fn layout_and_compatibility() {
        let mut l = layout();
        let mut id = identity();
        let spec = l.compat_spec(&id).unwrap();
        assert_eq!(spec.arch_kind, ArchKind::Inkling2Loop);
        assert_eq!(spec.num_global_layers, 2);
        assert_eq!(spec.raw_page_bytes, 2048);
        assert_eq!(regions().planes, [2048, 4096, 26624, 28672]);
        assert_eq!(spec, l.compat_spec(&id).unwrap());
        l.kv_caps.swap(0, 1);
        assert_ne!(spec.layout_sha256, l.sha256());
        id.drafter_fp = [0; 16];
        assert!(l.compat_spec(&id).is_err());
        l.drafter = None;
        id.quant_flags = 0;
        assert_ne!(spec, l.compat_spec(&id).unwrap());
    }
    #[test]
    fn mutable_roundtrip_tamper_and_restore_shape() {
        fixture::mutable(
            layout().compat_spec(&identity()).unwrap(),
            regions(),
            32 + 16 + 16 * 8 * 2 + 3 * (24 + 24 + 48 + 48) + 2 * 67 * 8 + 4 * 3 * 8,
        );
    }
    #[test]
    fn incremental_store_lifecycle() {
        fixture::lifecycle(layout().compat_spec(&identity()).unwrap(), regions());
    }
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn gpu_roundtrip() {
        use crate::{
            BareModelEngine, InklingModelConfig, InklingTextWeights, QuantConfig,
            SafetensorsArchive, ShardConfig,
        };
        use bare_runtime::{
            comm::NoopCommunicator,
            mem_guard::{MemoryGuard, MemoryGuardConfig},
        };
        let dir = std::path::PathBuf::from(std::env::var("BARE_MODEL_DIR").unwrap());
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let weights = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let ctx = bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let mut e = InklingEngine::new(
            ctx,
            &st,
            &weights,
            cfg.clone(),
            &guard,
            std::sync::Arc::new(NoopCommunicator),
            4096,
        )
        .unwrap();
        e.prefill(&[1; 67]).unwrap();
        let mut source = Inkling2HybridAdapter::new(&mut e, None, &fixture::identity()).unwrap();
        fixture::gpu_roundtrip(&mut source);
    }
}
