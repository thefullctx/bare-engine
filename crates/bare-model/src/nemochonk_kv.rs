//! NemoChonk CUDA VMM demand-paged DSA KV/indexer slabs and GDP recurrent state.
//!
//! Target DSA layers keep one contiguous FP8 (or BF16) KV plane and one indexer-K
//! plane per layer. Optional MTP planes follow the same layout with BF16 KV.
//! GDP conv and SSM states are fixed-size eager buffers: they do not grow with
//! sequence length.

use std::sync::Arc;

use bare_cuda::vmm::{vmm_disabled_by_env, VmmBackingMode, VmmSlabStats};
use bare_cuda::{copy_from_device_sync, copy_to_device_sync, CudaContext, CudaStream, DeviceBuffer};
use bare_runtime::vmm_budget::VmmBudgetTracker;

use crate::kv_slab::align_up_granule;
#[cfg(test)]
use crate::kv_slab::DEFAULT_VMM_GRANULE_BYTES;
use crate::nemochonk_config::{NemoChonkConfig, NemoChonkDsaConfig, NemoChonkMixerKind};
use crate::qwen4_batch::BudgetedKvSlabs;

/// `.bssd` v2 page length shared with the other contiguous cache families.
pub const NEMOCHONK_PAGE_TOKENS: usize = 64;

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{what} overflow: {a} * {b}"))
}

fn require_nonzero(name: &str, value: usize) -> Result<(), String> {
    if value == 0 {
        Err(format!("{name} must be nonzero"))
    } else {
        Ok(())
    }
}

/// FP8 DSA KV row: `[K_e4m3 | V_e4m3 | K_scales | V_scales]`.
pub fn dsa_kv_row_bytes(head_dim: usize, fp8_kv_cache: bool) -> Result<usize, String> {
    require_nonzero("head_dim", head_dim)?;
    if fp8_kv_cache {
        let groups = (head_dim / 128).max(1);
        2usize
            .checked_mul(head_dim)
            .and_then(|n| n.checked_add(2 * groups * 4))
            .ok_or_else(|| "DSA FP8 KV row bytes overflow".into())
    } else {
        checked_mul(2 * head_dim, 2, "DSA BF16 KV row bytes")
    }
}

/// Indexer K row: FP8 payload plus one f32 scale, or BF16.
pub fn indexer_k_row_bytes(index_head_dim: usize, fp8_indexer: bool) -> Result<usize, String> {
    require_nonzero("index_head_dim", index_head_dim)?;
    if fp8_indexer {
        index_head_dim
            .checked_add(4)
            .ok_or_else(|| "indexer FP8 row bytes overflow".into())
    } else {
        checked_mul(index_head_dim, 2, "indexer BF16 row bytes")
    }
}

fn dsa_from_mtp(cfg: &NemoChonkConfig) -> &NemoChonkDsaConfig {
    cfg.mtp
        .as_ref()
        .and_then(|mtp| mtp.dsa.as_ref())
        .unwrap_or(&cfg.dsa)
}

/// Geometry of NemoChonk paged KV/indexer planes and fixed GDP state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoChonkKvLayout {
    pub num_dsa: usize,
    pub num_gdp: usize,
    pub max_seq_len: usize,
    pub include_mtp: bool,
    pub head_dim: usize,
    pub index_head_dim: usize,
    pub fp8_kv_cache: bool,
    pub fp8_indexer: bool,
    pub kv_row_bytes: usize,
    pub idx_row_bytes: usize,
    pub mtp_kv_row_bytes: usize,
    pub mtp_idx_row_bytes: usize,
    pub conv_dim: usize,
    pub conv_kernel_size: usize,
    pub n_v_heads: usize,
    pub v_head_dim: usize,
    pub qk_head_dim: usize,
    pub conv_state_bytes: usize,
    pub ssm_state_bytes: usize,
    pub bytes_per_token_target: usize,
    pub bytes_per_token_mtp: usize,
    pub gdp_state_bytes: usize,
}

impl NemoChonkKvLayout {
    /// Builds the layout from a parsed `params.json` plus the serving window.
    pub fn from_config(
        cfg: &NemoChonkConfig,
        max_seq_len: usize,
        include_mtp: bool,
    ) -> Result<Self, String> {
        require_nonzero("max_seq_len", max_seq_len)?;
        if include_mtp && cfg.mtp.is_none() {
            return Err("include_mtp requires an MTP block in params.json".into());
        }
        let num_dsa = cfg
            .blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Dsa)
            .count();
        let num_gdp = cfg
            .blocks
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Gdp)
            .count();
        require_nonzero("num_dsa", num_dsa)?;
        require_nonzero("num_gdp", num_gdp)?;
        let kv_row_bytes = dsa_kv_row_bytes(cfg.head_dim, cfg.dsa.fp8_kv_cache)?;
        let idx_row_bytes = indexer_k_row_bytes(cfg.dsa.head_dim, cfg.dsa.fp8_indexer)?;
        let mtp_dsa = dsa_from_mtp(cfg);
        let mtp_kv_row_bytes = if include_mtp {
            dsa_kv_row_bytes(cfg.head_dim, mtp_dsa.fp8_kv_cache)?
        } else {
            0
        };
        let mtp_idx_row_bytes = if include_mtp {
            indexer_k_row_bytes(mtp_dsa.head_dim, mtp_dsa.fp8_indexer)?
        } else {
            0
        };
        let conv_dim = cfg
            .gdp_q_dim()
            .checked_add(cfg.gdp_k_dim())
            .and_then(|n| n.checked_add(cfg.gdp_v_dim()))
            .ok_or_else(|| "GDP conv_dim overflow".to_string())?;
        require_nonzero("conv_kernel_size", cfg.gdp.conv_kernel_size)?;
        if cfg.gdp.conv_kernel_size < 2 {
            return Err("GDP conv_kernel_size must be >= 2".into());
        }
        let conv_state_bytes = checked_mul(
            conv_dim,
            (cfg.gdp.conv_kernel_size - 1) * 2,
            "GDP conv state bytes",
        )?;
        let ssm_state_bytes = checked_mul(
            cfg.gdp.n_v_heads,
            checked_mul(
                cfg.gdp.v_head_dim,
                checked_mul(cfg.gdp.qk_head_dim, 4, "GDP SSM inner bytes")?,
                "GDP SSM head bytes",
            )?,
            "GDP SSM state bytes",
        )?;
        let bytes_per_token_target = checked_mul(
            num_dsa,
            kv_row_bytes
                .checked_add(idx_row_bytes)
                .ok_or_else(|| "target KV+indexer row bytes overflow".to_string())?,
            "target bytes per token",
        )?;
        let bytes_per_token_mtp = if include_mtp {
            mtp_kv_row_bytes
                .checked_add(mtp_idx_row_bytes)
                .ok_or_else(|| "MTP bytes per token overflow".to_string())?
        } else {
            0
        };
        let gdp_state_bytes = checked_mul(
            num_gdp,
            conv_state_bytes
                .checked_add(ssm_state_bytes)
                .ok_or_else(|| "GDP per-layer state bytes overflow".to_string())?,
            "GDP total state bytes",
        )?;
        Ok(Self {
            num_dsa,
            num_gdp,
            max_seq_len,
            include_mtp,
            head_dim: cfg.head_dim,
            index_head_dim: cfg.dsa.head_dim,
            fp8_kv_cache: cfg.dsa.fp8_kv_cache,
            fp8_indexer: cfg.dsa.fp8_indexer,
            kv_row_bytes,
            idx_row_bytes,
            mtp_kv_row_bytes,
            mtp_idx_row_bytes,
            conv_dim,
            conv_kernel_size: cfg.gdp.conv_kernel_size,
            n_v_heads: cfg.gdp.n_v_heads,
            v_head_dim: cfg.gdp.v_head_dim,
            qk_head_dim: cfg.gdp.qk_head_dim,
            conv_state_bytes,
            ssm_state_bytes,
            bytes_per_token_target,
            bytes_per_token_mtp,
            gdp_state_bytes,
        })
    }

    pub fn plane_count(&self) -> usize {
        self.num_dsa * 2 + if self.include_mtp { 2 } else { 0 }
    }

    pub fn bytes_per_token(&self) -> usize {
        self.bytes_per_token_target + self.bytes_per_token_mtp
    }

    /// Unaligned `max_seq_len * row_bytes` for every plane, in slab order.
    pub fn plane_max_bytes(&self) -> Result<Vec<usize>, String> {
        let mut planes = Vec::with_capacity(self.plane_count());
        let kv = checked_mul(self.max_seq_len, self.kv_row_bytes, "DSA KV plane bytes")?;
        let idx = checked_mul(self.max_seq_len, self.idx_row_bytes, "DSA indexer plane bytes")?;
        for _ in 0..self.num_dsa {
            planes.push(kv);
        }
        for _ in 0..self.num_dsa {
            planes.push(idx);
        }
        if self.include_mtp {
            planes.push(checked_mul(
                self.max_seq_len,
                self.mtp_kv_row_bytes,
                "MTP KV plane bytes",
            )?);
            planes.push(checked_mul(
                self.max_seq_len,
                self.mtp_idx_row_bytes,
                "MTP indexer plane bytes",
            )?);
        }
        Ok(planes)
    }

    pub fn plane_row_bytes(&self) -> Vec<usize> {
        let mut rows = Vec::with_capacity(self.plane_count());
        rows.extend(std::iter::repeat_n(self.kv_row_bytes, self.num_dsa));
        rows.extend(std::iter::repeat_n(self.idx_row_bytes, self.num_dsa));
        if self.include_mtp {
            rows.push(self.mtp_kv_row_bytes);
            rows.push(self.mtp_idx_row_bytes);
        }
        rows
    }

    /// Granule-aligned bytes needed on each plane to hold `tokens` tokens.
    pub fn needed_bytes_per_plane_for_tokens(
        &self,
        tokens: usize,
        granularity_bytes: usize,
    ) -> Result<Vec<usize>, String> {
        if tokens > self.max_seq_len {
            return Err(format!(
                "needed tokens {tokens} exceed layout max_seq_len {}",
                self.max_seq_len
            ));
        }
        let maxima = self.plane_max_bytes()?;
        let rows = self.plane_row_bytes();
        let mut needed = Vec::with_capacity(rows.len());
        for (row, max_bytes) in rows.into_iter().zip(maxima) {
            let raw = checked_mul(tokens, row, "needed plane bytes")?;
            let aligned = align_up_granule(raw, granularity_bytes)?;
            let reserved = align_up_granule(max_bytes, granularity_bytes)?;
            needed.push(aligned.min(reserved));
        }
        Ok(needed)
    }

    pub fn committed_bytes_for_tokens(
        &self,
        tokens: usize,
        granularity_bytes: usize,
    ) -> Result<usize, String> {
        self.needed_bytes_per_plane_for_tokens(tokens, granularity_bytes)?
            .into_iter()
            .try_fold(0usize, |acc, n| {
                acc.checked_add(n)
                    .ok_or_else(|| "committed NemoChonk KV bytes overflow".to_string())
            })
    }

    pub fn reserved_bytes(&self, granularity_bytes: usize) -> Result<usize, String> {
        self.plane_max_bytes()?
            .into_iter()
            .try_fold(0usize, |acc, max_bytes| {
                let reserved = align_up_granule(max_bytes, granularity_bytes)?;
                acc.checked_add(reserved)
                    .ok_or_else(|| "reserved NemoChonk KV bytes overflow".to_string())
            })
    }

    pub fn eager_bytes(&self) -> Result<usize, String> {
        self.plane_max_bytes()?
            .into_iter()
            .try_fold(0usize, |acc, n| {
                acc.checked_add(n)
                    .ok_or_else(|| "eager NemoChonk KV bytes overflow".to_string())
            })
    }

    /// Unpadded `.bssd` v2 page covering every target DSA KV and indexer plane.
    pub fn raw_page_bytes(&self) -> Result<usize, String> {
        checked_mul(
            NEMOCHONK_PAGE_TOKENS,
            self.bytes_per_token_target,
            "NemoChonk v2 raw page bytes",
        )
    }
}

enum SlabBacking {
    Vmm(BudgetedKvSlabs),
    Eager(Vec<DeviceBuffer>),
}

/// Demand-paged (or eager) contiguous DSA KV and indexer planes.
pub struct NemoChonkKvSlabs {
    layout: NemoChonkKvLayout,
    backing: SlabBacking,
    stream: CudaStream,
    committed_tokens: usize,
    vmm_shrink: bool,
}

impl NemoChonkKvSlabs {
    /// Reserves every plane. VMM planes start uncommitted; eager planes are fully mapped.
    pub fn allocate(
        ctx: &CudaContext,
        budget: Arc<VmmBudgetTracker>,
        layout: NemoChonkKvLayout,
        use_vmm_kv: bool,
        vmm_shrink: bool,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(|e| e.to_string())?;
        let maxima = layout.plane_max_bytes()?;
        let stream = CudaStream::new_non_blocking().map_err(|e| e.to_string())?;
        let eager = !use_vmm_kv || vmm_disabled_by_env();
        let backing = if eager {
            let mut buffers = Vec::with_capacity(maxima.len());
            for &bytes in &maxima {
                let mut buf = DeviceBuffer::alloc(bytes).map_err(|e| e.to_string())?;
                buf.memset_zero(&stream).map_err(|e| e.to_string())?;
                buffers.push(buf);
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            SlabBacking::Eager(buffers)
        } else {
            SlabBacking::Vmm(BudgetedKvSlabs::new(maxima, budget)?)
        };
        let committed_tokens = if eager { layout.max_seq_len } else { 0 };
        Ok(Self {
            layout,
            backing,
            stream,
            committed_tokens,
            vmm_shrink,
        })
    }

    pub fn layout(&self) -> &NemoChonkKvLayout {
        &self.layout
    }

    pub fn committed_tokens(&self) -> usize {
        self.committed_tokens
    }

    pub fn mode(&self) -> VmmBackingMode {
        match &self.backing {
            SlabBacking::Vmm(slabs) => slabs.mode(),
            SlabBacking::Eager(_) => VmmBackingMode::EagerFallbackDisabled,
        }
    }

    /// Maps the granules required to hold `token_count` tokens on every plane.
    pub fn commit_through(&mut self, token_count: usize) -> Result<(), String> {
        if token_count > self.layout.max_seq_len {
            return Err(format!(
                "commit_through {token_count} exceeds max_seq_len {}",
                self.layout.max_seq_len
            ));
        }
        if token_count <= self.committed_tokens {
            return Ok(());
        }
        match &mut self.backing {
            SlabBacking::Eager(_) => {
                self.committed_tokens = self.layout.max_seq_len;
                Ok(())
            }
            SlabBacking::Vmm(slabs) => {
                // Pass exact logical bytes per plane: BudgetedKvSlabs::ensure_each
                // rounds each plane up to the VMM granule while clamping cleanly
                // against the slab's logical reservation (important for small
                // max_seq_len planes smaller than one 2 MiB VMM granule).
                let needed: Vec<usize> = self
                    .layout
                    .plane_row_bytes()
                    .into_iter()
                    .map(|row| checked_mul(token_count, row, "needed plane bytes"))
                    .collect::<Result<_, _>>()?;
                slabs.ensure_each(&needed, &self.stream)?;
                self.stream.synchronize().map_err(|e| e.to_string())?;
                self.committed_tokens = token_count;
                Ok(())
            }
        }
    }

    /// Zeros committed KV/indexer bytes, or releases every granule when shrink is on.
    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        match &mut self.backing {
            SlabBacking::Eager(buffers) => {
                for buf in buffers {
                    buf.memset_zero(stream).map_err(|e| e.to_string())?;
                }
                stream.synchronize().map_err(|e| e.to_string())?;
                self.committed_tokens = self.layout.max_seq_len;
            }
            SlabBacking::Vmm(slabs) => {
                if self.vmm_shrink && slabs.mode() == VmmBackingMode::Vmm {
                    let zeros = vec![0usize; slabs.len()];
                    slabs.shrink_each(&zeros, stream)?;
                    self.committed_tokens = 0;
                } else {
                    for i in 0..slabs.len() {
                        let committed = slabs.committed(i);
                        if committed == 0 {
                            continue;
                        }
                        let ptr = slabs.ptr(i).ok_or("missing NemoChonk KV plane")?;
                        zero_device(ptr, committed)?;
                    }
                    stream.synchronize().map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }

    fn plane_ptr(&self, index: usize) -> u64 {
        match &self.backing {
            SlabBacking::Vmm(slabs) => slabs.ptr(index).unwrap_or(0),
            SlabBacking::Eager(buffers) => buffers
                .get(index)
                .map(DeviceBuffer::as_device_ptr)
                .unwrap_or(0),
        }
    }

    pub fn kv_plane_ptr(&self, dsa_idx: usize) -> u64 {
        if dsa_idx >= self.layout.num_dsa {
            0
        } else {
            self.plane_ptr(dsa_idx)
        }
    }

    pub fn indexer_plane_ptr(&self, dsa_idx: usize) -> u64 {
        if dsa_idx >= self.layout.num_dsa {
            0
        } else {
            self.plane_ptr(self.layout.num_dsa + dsa_idx)
        }
    }

    pub fn mtp_kv_plane_ptr(&self) -> Option<u64> {
        self.layout
            .include_mtp
            .then(|| self.plane_ptr(self.layout.num_dsa * 2))
    }

    pub fn mtp_indexer_plane_ptr(&self) -> Option<u64> {
        self.layout
            .include_mtp
            .then(|| self.plane_ptr(self.layout.num_dsa * 2 + 1))
    }

    pub fn vmm_stats(&self) -> VmmSlabStats {
        match &self.backing {
            SlabBacking::Vmm(slabs) => slabs.stats(),
            SlabBacking::Eager(buffers) => {
                let bytes: usize = buffers.iter().map(DeviceBuffer::len_bytes).sum();
                VmmSlabStats {
                    reserved_bytes: bytes,
                    committed_bytes: bytes,
                    peak_committed_bytes: bytes,
                    ..VmmSlabStats::default()
                }
            }
        }
    }

    /// Device pointer of plane `index` in slab order.
    pub fn plane_device_ptr(&self, index: usize) -> Option<u64> {
        (index < self.layout.plane_count()).then(|| self.plane_ptr(index))
    }
}

fn zero_device(ptr: u64, bytes: usize) -> Result<(), String> {
    const CHUNK: usize = 1 << 20;
    let zeros = vec![0u8; CHUNK.min(bytes.max(1))];
    let mut remaining = bytes;
    let mut at = ptr;
    while remaining > 0 {
        let n = remaining.min(zeros.len());
        copy_to_device_sync(at, &zeros[..n]).map_err(|e| e.to_string())?;
        at += n as u64;
        remaining -= n;
    }
    Ok(())
}

/// Host copy of every GDP conv and SSM buffer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NemoChonkGdpSnapshot {
    pub conv: Vec<Vec<u8>>,
    pub ssm: Vec<Vec<u8>>,
}

impl NemoChonkGdpSnapshot {
    pub fn zeroed(layout: &NemoChonkKvLayout) -> Self {
        Self {
            conv: vec![vec![0; layout.conv_state_bytes]; layout.num_gdp],
            ssm: vec![vec![0; layout.ssm_state_bytes]; layout.num_gdp],
        }
    }

    pub fn host_bytes(&self) -> usize {
        self.conv.iter().chain(&self.ssm).map(Vec::len).sum()
    }

    pub fn check(&self, layout: &NemoChonkKvLayout) -> Result<(), String> {
        if self.conv.len() != layout.num_gdp || self.ssm.len() != layout.num_gdp {
            return Err(format!(
                "GDP snapshot has {}/{} layers, expected {}",
                self.conv.len(),
                self.ssm.len(),
                layout.num_gdp
            ));
        }
        for (i, conv) in self.conv.iter().enumerate() {
            if conv.len() != layout.conv_state_bytes {
                return Err(format!(
                    "GDP conv[{i}] is {} bytes, expected {}",
                    conv.len(),
                    layout.conv_state_bytes
                ));
            }
        }
        for (i, ssm) in self.ssm.iter().enumerate() {
            if ssm.len() != layout.ssm_state_bytes {
                return Err(format!(
                    "GDP ssm[{i}] is {} bytes, expected {}",
                    ssm.len(),
                    layout.ssm_state_bytes
                ));
            }
        }
        Ok(())
    }
}

/// Eager GDP conv (BF16) and SSM (FP32) buffers, one pair per GDP layer.
pub struct NemoChonkGdpStates {
    layout: NemoChonkKvLayout,
    conv: Vec<DeviceBuffer>,
    ssm: Vec<DeviceBuffer>,
}

impl NemoChonkGdpStates {
    pub fn allocate(ctx: &CudaContext, layout: NemoChonkKvLayout) -> Result<Self, String> {
        ctx.set_current().map_err(|e| e.to_string())?;
        let mut conv = Vec::with_capacity(layout.num_gdp);
        let mut ssm = Vec::with_capacity(layout.num_gdp);
        for _ in 0..layout.num_gdp {
            conv.push(DeviceBuffer::alloc(layout.conv_state_bytes).map_err(|e| e.to_string())?);
            ssm.push(DeviceBuffer::alloc(layout.ssm_state_bytes).map_err(|e| e.to_string())?);
        }
        Ok(Self { layout, conv, ssm })
    }

    pub fn layout(&self) -> &NemoChonkKvLayout {
        &self.layout
    }

    pub fn conv_ptr(&self, gdp_idx: usize) -> Option<u64> {
        self.conv.get(gdp_idx).map(DeviceBuffer::as_device_ptr)
    }

    pub fn ssm_ptr(&self, gdp_idx: usize) -> Option<u64> {
        self.ssm.get(gdp_idx).map(DeviceBuffer::as_device_ptr)
    }

    pub fn zero_all(&mut self, stream: &CudaStream) -> Result<(), String> {
        for buf in self.conv.iter_mut().chain(self.ssm.iter_mut()) {
            buf.memset_zero(stream).map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())
    }

    pub fn snapshot_to(&self) -> Result<NemoChonkGdpSnapshot, String> {
        let mut snap = NemoChonkGdpSnapshot::zeroed(&self.layout);
        for (dst, buf) in snap.conv.iter_mut().zip(&self.conv) {
            copy_from_device_sync(dst, buf.as_device_ptr()).map_err(|e| e.to_string())?;
        }
        for (dst, buf) in snap.ssm.iter_mut().zip(&self.ssm) {
            copy_from_device_sync(dst, buf.as_device_ptr()).map_err(|e| e.to_string())?;
        }
        Ok(snap)
    }

    pub fn restore_from(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String> {
        snap.check(&self.layout)?;
        for (src, buf) in snap.conv.iter().zip(&self.conv) {
            copy_to_device_sync(buf.as_device_ptr(), src).map_err(|e| e.to_string())?;
        }
        for (src, buf) in snap.ssm.iter().zip(&self.ssm) {
            copy_to_device_sync(buf.as_device_ptr(), src).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn tiny_nemochonk_json() -> &'static str {
    r#"{
      "dim": 64,
      "n_layers": 2,
      "head_dim": 64,
      "hidden_dim": 128,
      "n_heads": 4,
      "n_kv_heads": 1,
      "norm_eps": 1e-5,
      "vocab_size": 32,
      "max_position_embeddings": 256,
      "dsa": {
        "topk": 8,
        "n_heads": 2,
        "head_dim": 32,
        "norm_eps": 1e-6,
        "fp8_indexer": true,
        "fp8_kv_cache": true
      },
      "moe": {
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "routed_scale": 1.0,
        "expert_hidden_dim": 16,
        "num_shared_experts": 1,
        "expert_latent_dim": 8
      },
      "hybrid_layer_pattern": "M*",
      "gdp": {
        "n_qk_heads": 2,
        "n_v_heads": 2,
        "qk_head_dim": 8,
        "v_head_dim": 4,
        "conv_kernel_size": 4,
        "num_householder": 2
      },
      "residual": {
        "wide_residual": {
          "num_residuals": 2,
          "retention": { "max_forget": 0.1 }
        }
      },
      "mtp": {
        "n_layers": 1,
        "depth": 1,
        "dsa": {
          "topk": 8,
          "n_heads": 2,
          "head_dim": 32,
          "norm_eps": 1e-6,
          "fp8_indexer": true,
          "fp8_kv_cache": false
        }
      }
    }"#
}

#[cfg(test)]
pub(crate) fn nano_nemochonk_json() -> &'static str {
    r#"{
      "dim": 3072,
      "n_layers": 72,
      "head_dim": 256,
      "hidden_dim": 12288,
      "n_heads": 16,
      "n_kv_heads": 1,
      "norm_eps": 1e-5,
      "vocab_size": 262144,
      "max_position_embeddings": 1048576,
      "dsa": {
        "topk": 2048,
        "n_heads": 4,
        "head_dim": 128,
        "norm_eps": 1e-6,
        "fp8_indexer": true,
        "fp8_kv_cache": true
      },
      "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768
      },
      "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
      "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "num_householder": 3
      },
      "residual": {
        "wide_residual": {
          "num_residuals": 3,
          "retention": { "max_forget": 0.1 }
        }
      },
      "mtp": {
        "n_layers": 1,
        "depth": 3,
        "dsa": {
          "topk": 2048,
          "n_heads": 4,
          "head_dim": 128,
          "norm_eps": 1e-6,
          "fp8_indexer": true,
          "fp8_kv_cache": false
        }
      }
    }"#
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_config::NemoChonkConfig;
    use bare_runtime::vmm_budget::VmmBudgetPolicy;
    use std::sync::Arc;

    fn tiny_cfg() -> NemoChonkConfig {
        NemoChonkConfig::from_json(tiny_nemochonk_json()).unwrap()
    }

    fn nano_cfg() -> NemoChonkConfig {
        NemoChonkConfig::from_json(nano_nemochonk_json()).unwrap()
    }

    #[test]
    fn nano_95b_geometry_matches_published_row_sizes() {
        let cfg = nano_cfg();
        let layout = NemoChonkKvLayout::from_config(&cfg, 4096, true).unwrap();
        assert_eq!(layout.num_dsa, 8);
        assert_eq!(layout.num_gdp, 32);
        assert_eq!(layout.kv_row_bytes, 528);
        assert_eq!(layout.idx_row_bytes, 132);
        assert_eq!(layout.mtp_kv_row_bytes, 1024);
        assert_eq!(layout.mtp_idx_row_bytes, 132);
        assert_eq!(layout.bytes_per_token_target, 8 * (528 + 132));
        assert_eq!(layout.bytes_per_token_target, 5_280);
        assert_eq!(layout.bytes_per_token_mtp, 1_156);
        assert_eq!(layout.conv_dim, 16_896);
        assert_eq!(layout.conv_state_bytes, 101_376);
        assert_eq!(layout.ssm_state_bytes, 786_432);
        assert_eq!(layout.gdp_state_bytes, 28_409_856);
        assert_eq!(layout.raw_page_bytes().unwrap(), 64 * 5_280);
        assert_eq!(layout.raw_page_bytes().unwrap(), 337_920);
        assert_eq!(layout.plane_count(), 18);
        let no_mtp = NemoChonkKvLayout::from_config(&cfg, 4096, false).unwrap();
        assert_eq!(no_mtp.plane_count(), 16);
        assert_eq!(no_mtp.bytes_per_token(), 5_280);
    }

    #[test]
    fn tiny_synthetic_geometry_uses_one_fp8_group_below_128() {
        let cfg = tiny_cfg();
        let layout = NemoChonkKvLayout::from_config(&cfg, 128, true).unwrap();
        assert_eq!(layout.num_dsa, 1);
        assert_eq!(layout.num_gdp, 1);
        // head_dim 64 < 128 -> one scale group: 2*64 + 2*1*4 = 136.
        assert_eq!(layout.kv_row_bytes, 136);
        assert_eq!(layout.idx_row_bytes, 36);
        assert_eq!(layout.mtp_kv_row_bytes, 256);
        assert_eq!(layout.mtp_idx_row_bytes, 36);
        assert_eq!(layout.conv_dim, 16 + 32 + 16);
        assert_eq!(layout.conv_state_bytes, 64 * 3 * 2);
        assert_eq!(layout.ssm_state_bytes, 2 * 4 * 8 * 4);
        assert_eq!(dsa_kv_row_bytes(256, true).unwrap(), 528);
        assert_eq!(dsa_kv_row_bytes(256, false).unwrap(), 1024);
        assert_eq!(indexer_k_row_bytes(128, true).unwrap(), 132);
        assert_eq!(indexer_k_row_bytes(128, false).unwrap(), 256);
    }

    #[test]
    fn commit_through_granule_math_covers_pages_and_tail() {
        let layout = NemoChonkKvLayout::from_config(&nano_cfg(), 8_192, true).unwrap();
        const G: usize = DEFAULT_VMM_GRANULE_BYTES;
        assert_eq!(layout.committed_bytes_for_tokens(0, G).unwrap(), 0);
        for tokens in [1usize, 63, 64, 65, 2048, 4096, 4097] {
            let needed = layout.needed_bytes_per_plane_for_tokens(tokens, G).unwrap();
            assert_eq!(needed.len(), layout.plane_count());
            assert!(needed.iter().all(|&n| n.is_multiple_of(G) || n == 0));
            let kv_raw = tokens * layout.kv_row_bytes;
            assert!(needed[0] >= kv_raw);
            assert_eq!(needed[0], align_up_granule(kv_raw, G).unwrap());
            let pages = tokens / NEMOCHONK_PAGE_TOKENS;
            let tail = tokens % NEMOCHONK_PAGE_TOKENS;
            let restore = pages * NEMOCHONK_PAGE_TOKENS + tail;
            assert_eq!(
                layout.committed_bytes_for_tokens(restore, G).unwrap(),
                layout.committed_bytes_for_tokens(tokens, G).unwrap()
            );
        }
        // Already-committed watermark: asking for the same token count is a no-op delta.
        let a = layout.needed_bytes_per_plane_for_tokens(64, G).unwrap();
        let b = layout.needed_bytes_per_plane_for_tokens(64, G).unwrap();
        assert_eq!(a, b);
        assert!(layout
            .needed_bytes_per_plane_for_tokens(8_193, G)
            .is_err());
        // A 4 KiB granule keeps the same coverage with less padding.
        let small = layout
            .needed_bytes_per_plane_for_tokens(1, 4096)
            .unwrap();
        assert_eq!(small[0], 4096);
        assert!(small[0] < layout.needed_bytes_per_plane_for_tokens(1, G).unwrap()[0]);
    }

    #[test]
    fn vmm_budget_accounts_reservation_commit_and_denial() {
        let layout = NemoChonkKvLayout::from_config(&nano_cfg(), 4_096, false).unwrap();
        const G: usize = DEFAULT_VMM_GRANULE_BYTES;
        let reserved = layout.reserved_bytes(G).unwrap() as u64;
        let policy = VmmBudgetPolicy {
            max_mem_bytes: None,
            os_reserve_bytes: Some(0),
            fixed_resident_bytes: 0,
            max_virtual_bytes: Some(reserved),
            check_live_meminfo: false,
        };
        let tracker = Arc::new(VmmBudgetTracker::new(policy).unwrap());
        let _reservation = tracker.register_reservation(reserved).unwrap();
        assert_eq!(tracker.snapshot().reserved_virtual_bytes, reserved);
        assert!(tracker.register_reservation(1).is_err());

        let first = layout.committed_bytes_for_tokens(1, G).unwrap() as u64;
        tracker.try_reserve_commit(first).unwrap().confirm();
        assert_eq!(tracker.snapshot().committed_physical_bytes, first);
        let grown = layout.committed_bytes_for_tokens(64, G).unwrap() as u64;
        let delta = grown.saturating_sub(first);
        if delta > 0 {
            tracker.try_reserve_commit(delta).unwrap().confirm();
        }
        assert_eq!(tracker.snapshot().committed_physical_bytes, grown);
        tracker.record_decommit(grown);
        assert_eq!(tracker.snapshot().committed_physical_bytes, 0);
        assert!(tracker.snapshot().decommit_count >= 1);

        let tight = VmmBudgetPolicy {
            max_mem_bytes: Some(1),
            os_reserve_bytes: Some(0),
            fixed_resident_bytes: 0,
            max_virtual_bytes: None,
            check_live_meminfo: false,
        };
        let denied = VmmBudgetTracker::new(tight).unwrap();
        assert!(denied.try_reserve_commit(first.max(1)).is_err());
        assert!(denied.snapshot().denied_count >= 1);
    }

    #[test]
    fn layout_rejects_mtp_when_the_checkpoint_has_none() {
        let mut cfg = tiny_cfg();
        cfg.mtp = None;
        assert!(NemoChonkKvLayout::from_config(&cfg, 32, true).is_err());
        assert!(NemoChonkKvLayout::from_config(&cfg, 0, false).is_err());
        assert!(NemoChonkKvLayout::from_config(&tiny_cfg(), 32, false).is_ok());
    }

    #[test]
    fn gdp_snapshot_checks_layer_and_byte_counts() {
        let layout = NemoChonkKvLayout::from_config(&tiny_cfg(), 32, false).unwrap();
        let snap = NemoChonkGdpSnapshot::zeroed(&layout);
        snap.check(&layout).unwrap();
        assert_eq!(snap.host_bytes(), layout.gdp_state_bytes);
        let mut bad = snap.clone();
        bad.conv[0].pop();
        assert!(bad.check(&layout).is_err());
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn gpu_allocate_commit_reset_and_gdp_roundtrip() {
        use bare_cuda::{CudaContext, CudaDevice};
        let device = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&device).unwrap();
        let layout = NemoChonkKvLayout::from_config(&tiny_cfg(), 128, true).unwrap();
        let policy = VmmBudgetPolicy {
            max_mem_bytes: None,
            os_reserve_bytes: Some(0),
            fixed_resident_bytes: 0,
            max_virtual_bytes: None,
            check_live_meminfo: false,
        };
        let budget = Arc::new(VmmBudgetTracker::new(policy).unwrap());
        let mut slabs =
            NemoChonkKvSlabs::allocate(&ctx, budget, layout.clone(), true, true).unwrap();
        slabs.commit_through(65).unwrap();
        slabs.commit_through(65).unwrap();
        assert!(slabs.kv_plane_ptr(0) != 0);
        assert!(slabs.indexer_plane_ptr(0) != 0);
        assert!(slabs.mtp_kv_plane_ptr().is_some());
        let stats = slabs.vmm_stats();
        assert!(stats.committed_bytes > 0);
        let stream = CudaStream::new_non_blocking().unwrap();
        slabs.reset(&stream).unwrap();
        let mut gdp = NemoChonkGdpStates::allocate(&ctx, layout).unwrap();
        gdp.zero_all(&stream).unwrap();
        let snap = gdp.snapshot_to().unwrap();
        gdp.restore_from(&snap).unwrap();
    }
}
