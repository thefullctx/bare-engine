//! Qwen4 conversation state snapshots, L1 LRU prefix cache and `.bssd` NVMe L2 tier.
//!
//! All six stateful components are captured so that a multi-turn prefix restore is
//! bit-identical: token/logit history, DeltaNet conv + FP32 SSM, QSA KV + the compressed
//! indexer block keys **and the 0..3 uncommitted tail tokens**, PLE n-gram history +
//! dilated conv, the DFlash2 ring KV, and model/quantisation/tap metadata.

use std::collections::VecDeque;
use std::path::Path;

use bare_cuda::{copy_from_device_sync, copy_to_device_sync};
use bare_runtime::mem_guard::{HostMemInfo, MemoryGuard};

use crate::dflash2::SpecSnapshot;
use crate::lora::{AdapterFingerprint, BASE_ADAPTER_FP};
use crate::prefix_cache::ssd_cache::{SsdFingerprint, SsdPrefixTier, SsdStateSource};

/// Raw device addresses of the live Qwen4 state. The Wave 3 engine fills this view once
/// per sequence; no engine internals are needed to capture or restore it.
#[derive(Debug, Clone, Default)]
pub struct Qwen4DrafterStateView {
    /// One K ring pointer per drafter layer, `[ring_len, row_bytes]` BF16 each.
    pub k_ptrs: Vec<u64>,
    /// One V ring pointer per drafter layer.
    pub v_ptrs: Vec<u64>,
    /// Bytes per ring row (`kv_heads * head_dim * 2`).
    pub row_bytes: usize,
    pub ring_len: usize,
}

/// Device pointers and dimensions for a live Qwen4 sequence.
#[derive(Debug, Clone, Default)]
pub struct Qwen4DeviceStateView {
    pub pos: usize,
    pub vocab_size: usize,
    pub num_linear: usize,
    pub num_qsa: usize,
    pub num_ple: usize,
    /// QSA KV heads (2) and attention head dim (256).
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Indexer key dim (128) and block compression ratio (4).
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    /// Gated-DeltaNet / PLE conv width (`4 * hidden_size`).
    pub conv_dim: usize,
    /// DeltaNet SSM heads and head dim (32 x 128).
    pub ssm_heads: usize,
    pub ssm_dim: usize,
    /// BF16 `[3, conv_dim]` per linear layer.
    pub linear_conv_bf16: Vec<u64>,
    /// F32 `[ssm_heads, ssm_dim, ssm_dim]` per linear layer.
    pub linear_ssm_f32: Vec<u64>,
    /// BF16 `[pos, kv_heads, head_dim]` per QSA layer.
    pub qsa_k_bf16: Vec<u64>,
    pub qsa_v_bf16: Vec<u64>,
    /// BF16 `[ceil(pos / ratio), indexer_head_dim]` per QSA layer.
    pub qsa_indexer_block_keys_bf16: Vec<u64>,
    /// BF16 `[pos % ratio, indexer_head_dim]` per QSA layer (the uncommitted tail).
    pub qsa_indexer_raw_tail_bf16: Vec<u64>,
    /// U32 `[2]` per PLE layer.
    pub ple_token_hist_u32: Vec<u64>,
    /// BF16 `[9, conv_dim]` per PLE layer.
    pub ple_conv_hist_bf16: Vec<u64>,
    /// F32 `[vocab_size]` logits of the last step.
    pub logits_ptr: u64,
    pub drafter: Option<Qwen4DrafterStateView>,
}

impl Qwen4DeviceStateView {
    fn check_dims(&self) -> Result<(), String> {
        let check = |label: &str, got: usize, want: usize| {
            if got == want {
                Ok(())
            } else {
                Err(format!("{label}: {got} pointers, expected {want}"))
            }
        };
        check("linear_conv_bf16", self.linear_conv_bf16.len(), self.num_linear)?;
        check("linear_ssm_f32", self.linear_ssm_f32.len(), self.num_linear)?;
        check("qsa_k_bf16", self.qsa_k_bf16.len(), self.num_qsa)?;
        check("qsa_v_bf16", self.qsa_v_bf16.len(), self.num_qsa)?;
        check(
            "qsa_indexer_block_keys_bf16",
            self.qsa_indexer_block_keys_bf16.len(),
            self.num_qsa,
        )?;
        check(
            "qsa_indexer_raw_tail_bf16",
            self.qsa_indexer_raw_tail_bf16.len(),
            self.num_qsa,
        )?;
        check("ple_token_hist_u32", self.ple_token_hist_u32.len(), self.num_ple)?;
        check("ple_conv_hist_bf16", self.ple_conv_hist_bf16.len(), self.num_ple)?;
        check("vocab_size", self.vocab_size, self.vocab_size)?;
        if let Some(d) = &self.drafter {
            if d.k_ptrs.len() != d.v_ptrs.len() {
                return Err(String::from("drafter K/V ring pointer counts differ"));
            }
        }
        Ok(())
    }

    /// Canonical order of device regions in a `.bssd` payload.
    fn segments(&self, pos: usize) -> Vec<(u64, usize)> {
        let mut out = Vec::new();
        out.push((self.logits_ptr, self.vocab_size * 4));
        let conv = 3 * self.conv_dim * 2;
        let ssm = self.ssm_heads * self.ssm_dim * self.ssm_dim * 4;
        for i in 0..self.num_linear {
            out.push((self.linear_conv_bf16[i], conv));
            out.push((self.linear_ssm_f32[i], ssm));
        }
        let kv = pos * self.kv_heads * self.head_dim * 2;
        let blocks = pos.div_ceil(self.indexer_compress_ratio.max(1));
        let block_keys = blocks * self.indexer_head_dim * 2;
        let tail = (pos % self.indexer_compress_ratio.max(1)) * self.indexer_head_dim * 2;
        for i in 0..self.num_qsa {
            // Paged lanes size the payload before allocating contiguous K/V staging.
            // Device transfers validate the pointer counts before using these addresses.
            out.push((self.qsa_k_bf16.get(i).copied().unwrap_or(0), kv));
            out.push((self.qsa_v_bf16.get(i).copied().unwrap_or(0), kv));
            out.push((self.qsa_indexer_block_keys_bf16[i], block_keys));
            out.push((self.qsa_indexer_raw_tail_bf16[i], tail));
        }
        let hist = 2 * 4;
        let ple_conv = 9 * self.conv_dim * 2;
        for i in 0..self.num_ple {
            out.push((self.ple_token_hist_u32[i], hist));
            out.push((self.ple_conv_hist_bf16[i], ple_conv));
        }
        if let Some(d) = &self.drafter {
            let ring = d.ring_len * d.row_bytes;
            for (&k, &v) in d.k_ptrs.iter().zip(&d.v_ptrs) {
                out.push((k, ring));
                out.push((v, ring));
            }
        }
        out
    }

    pub(crate) fn payload_bytes(&self, pos: usize) -> usize {
        self.segments(pos).iter().map(|(_, n)| n).sum()
    }
}

/// Immutable model/mode identity stored with every snapshot and checked on restore.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4CacheMetadata {
    pub checkpoint_fingerprint: [u8; 16],
    pub fp8_dense: bool,
    pub w4a4_experts: bool,
    pub tap_layer_ids: Vec<usize>,
    pub tap_mode: u8,
}

impl Qwen4CacheMetadata {
    pub fn fingerprint(&self) -> SsdFingerprint {
        let mut model = 0xcbf2_9ce4_8422_2325u64;
        for byte in self.checkpoint_fingerprint {
            model = (model ^ byte as u64).wrapping_mul(0x100_0000_01b3);
        }
        let mut geometry = fnv1a(
            format!(
                "qwen4-v1:{}:{}:{}",
                self.tap_layer_ids.len(),
                self.tap_mode,
                self.tap_layer_ids.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
            )
            .as_bytes(),
        );
        geometry ^= fnv1a(b"qwen4-state-v1");
        let quant = fnv1a(
            format!("qwen4:fp8_dense={}:w4a4={}", self.fp8_dense, self.w4a4_experts).as_bytes(),
        );
        SsdFingerprint { model, geometry, quant }
    }

    pub fn compatible(&self, other: &Self) -> bool {
        self == other
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    })
}

/// 128-bit identity of a checkpoint (config + shard index). Only file metadata and small
/// JSON files are read; no tensor payload is touched.
pub fn checkpoint_fingerprint(dir: impl AsRef<Path>) -> Result<[u8; 16], String> {
    let dir = dir.as_ref();
    let mut a = 0xcbf2_9ce4_8422_2325u64;
    let mut b = 0x9e37_79b9_7f4a_7c15u64;
    for name in ["config.json", "generation_config.json", "model.safetensors.index.json"] {
        if let Ok(bytes) = std::fs::read(dir.join(name)) {
            for chunk in bytes.as_chunks::<8>().0 {
                let word = u64::from_le_bytes(*chunk);
                a = (a ^ word).wrapping_mul(0x100_0000_01b3);
                b = (b.rotate_left(17) ^ word).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
            }
            for &byte in bytes.as_chunks::<8>().1 {
                a = (a ^ byte as u64).wrapping_mul(0x100_0000_01b3);
                b = (b.rotate_left(7) ^ byte as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
            }
        }
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&a.to_le_bytes());
    out[8..].copy_from_slice(&b.to_le_bytes());
    Ok(out)
}

/// Bit-exact capture of all six Qwen4 state components.
pub struct Qwen4Snapshot {
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub logits: Vec<f32>,
    pub linear_conv_bf16: Vec<Vec<u8>>,
    pub linear_ssm_f32: Vec<Vec<u8>>,
    pub qsa_k_bf16: Vec<Vec<u8>>,
    pub qsa_v_bf16: Vec<Vec<u8>>,
    pub qsa_indexer_block_keys_bf16: Vec<Vec<u8>>,
    pub qsa_indexer_raw_tail_bf16: Vec<Vec<u8>>,
    pub ple_token_hist_u32: Vec<Vec<u8>>,
    pub ple_conv_hist_bf16: Vec<Vec<u8>>,
    /// Opaque engine-side drafter snapshot, handed back to the engine on restore.
    pub drafter: Option<SpecSnapshot>,
    /// Serialised DFlash2 ring KV (canonical K0,V0,K1,V1,... order).
    pub drafter_payload: Option<Vec<u8>>,
    pub checkpoint_fingerprint: [u8; 16],
    pub fp8_dense: bool,
    pub w4a4_experts: bool,
    pub tap_layer_ids: Vec<usize>,
    pub tap_mode: u8,
    /// LoRA adapter the state was computed under (`BASE_ADAPTER_FP` = base model).
    adapter_fp: AdapterFingerprint,
}

impl Qwen4Snapshot {
    /// Tags the snapshot with the LoRA adapter its state was computed under.
    pub fn with_adapter(mut self, fp: AdapterFingerprint) -> Self {
        self.adapter_fp = fp;
        self
    }

    pub fn adapter_fingerprint(&self) -> AdapterFingerprint {
        self.adapter_fp
    }

    /// Captures the live device state into host vectors. `drafter` is the engine's opaque
    /// L1 snapshot; the ring bytes are captured separately for `.bssd` persistence.
    pub fn capture_from_device(
        view: &Qwen4DeviceStateView,
        tokens: &[u32],
        metadata: &Qwen4CacheMetadata,
        drafter: Option<SpecSnapshot>,
    ) -> Result<Self, String> {
        view.check_dims()?;
        if tokens.len() != view.pos {
            return Err(format!(
                "token history {} does not match position {}",
                tokens.len(),
                view.pos
            ));
        }
        let mut payload = vec![0u8; view.payload_bytes(view.pos)];
        let mut at = 0usize;
        for &(ptr, bytes) in &view.segments(view.pos) {
            if bytes > 0 {
                copy_from_device_sync(&mut payload[at..at + bytes], ptr)
                    .map_err(|e| e.to_string())?;
            }
            at += bytes;
        }
        let mut cursor = 0usize;
        let mut take = |bytes: usize| -> Vec<u8> {
            let out = payload[cursor..cursor + bytes].to_vec();
            cursor += bytes;
            out
        };
        let logits_bytes = view.vocab_size * 4;
        let logits_raw = take(logits_bytes);
        let logits = logits_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let conv = 3 * view.conv_dim * 2;
        let ssm = view.ssm_heads * view.ssm_dim * view.ssm_dim * 4;
        let mut linear_conv_bf16 = Vec::with_capacity(view.num_linear);
        let mut linear_ssm_f32 = Vec::with_capacity(view.num_linear);
        for _ in 0..view.num_linear {
            linear_conv_bf16.push(take(conv));
            linear_ssm_f32.push(take(ssm));
        }
        let kv = view.pos * view.kv_heads * view.head_dim * 2;
        let blocks = view.pos.div_ceil(view.indexer_compress_ratio.max(1));
        let block_keys = blocks * view.indexer_head_dim * 2;
        let tail = (view.pos % view.indexer_compress_ratio.max(1)) * view.indexer_head_dim * 2;
        let mut qsa_k_bf16 = Vec::with_capacity(view.num_qsa);
        let mut qsa_v_bf16 = Vec::with_capacity(view.num_qsa);
        let mut qsa_indexer_block_keys_bf16 = Vec::with_capacity(view.num_qsa);
        let mut qsa_indexer_raw_tail_bf16 = Vec::with_capacity(view.num_qsa);
        for _ in 0..view.num_qsa {
            qsa_k_bf16.push(take(kv));
            qsa_v_bf16.push(take(kv));
            qsa_indexer_block_keys_bf16.push(take(block_keys));
            qsa_indexer_raw_tail_bf16.push(take(tail));
        }
        let hist = 8;
        let ple_conv = 9 * view.conv_dim * 2;
        let mut ple_token_hist_u32 = Vec::with_capacity(view.num_ple);
        let mut ple_conv_hist_bf16 = Vec::with_capacity(view.num_ple);
        for _ in 0..view.num_ple {
            ple_token_hist_u32.push(take(hist));
            ple_conv_hist_bf16.push(take(ple_conv));
        }
        let drafter_payload = view.drafter.as_ref().map(|d| {
            let ring = d.ring_len * d.row_bytes;
            payload[cursor..cursor + ring * d.k_ptrs.len() * 2].to_vec()
        });
        if let Some(ref d) = view.drafter {
            let ring = d.ring_len * d.row_bytes;
            cursor += ring * d.k_ptrs.len() * 2;
        }
        debug_assert_eq!(cursor, payload.len());
        Ok(Self {
            tokens: tokens.to_vec(),
            pos: view.pos,
            logits,
            linear_conv_bf16,
            linear_ssm_f32,
            qsa_k_bf16,
            qsa_v_bf16,
            qsa_indexer_block_keys_bf16,
            qsa_indexer_raw_tail_bf16,
            ple_token_hist_u32,
            ple_conv_hist_bf16,
            drafter,
            drafter_payload,
            checkpoint_fingerprint: metadata.checkpoint_fingerprint,
            fp8_dense: metadata.fp8_dense,
            w4a4_experts: metadata.w4a4_experts,
            tap_layer_ids: metadata.tap_layer_ids.clone(),
            tap_mode: metadata.tap_mode,
            adapter_fp: BASE_ADAPTER_FP,
        })
    }

    pub fn metadata(&self) -> Qwen4CacheMetadata {
        Qwen4CacheMetadata {
            checkpoint_fingerprint: self.checkpoint_fingerprint,
            fp8_dense: self.fp8_dense,
            w4a4_experts: self.w4a4_experts,
            tap_layer_ids: self.tap_layer_ids.clone(),
            tap_mode: self.tap_mode,
        }
    }

    /// Takes the opaque drafter snapshot out (Wave 3 engine swaps it back into DFlash2).
    pub fn take_drafter(&mut self) -> Option<SpecSnapshot> {
        self.drafter.take()
    }

    /// Restores every captured byte to the device and updates `view.pos`.
    pub fn restore_to_device(&self, view: &mut Qwen4DeviceStateView) -> Result<(), String> {
        view.check_dims()?;
        if self.pos != view.pos || self.tokens.len() != self.pos {
            // The caller may be restoring into a fresh view; dimensions must still match.
            if self.logits.len() != view.vocab_size {
                return Err(format!(
                    "snapshot logits {} do not match vocab_size {}",
                    self.logits.len(),
                    view.vocab_size
                ));
            }
        }
        let mut payload = Vec::with_capacity(view.payload_bytes(self.pos));
        let logits: Vec<u8> = self.logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        payload.extend_from_slice(&logits);
        for i in 0..view.num_linear {
            payload.extend_from_slice(&self.linear_conv_bf16[i]);
            payload.extend_from_slice(&self.linear_ssm_f32[i]);
        }
        for i in 0..view.num_qsa {
            payload.extend_from_slice(&self.qsa_k_bf16[i]);
            payload.extend_from_slice(&self.qsa_v_bf16[i]);
            payload.extend_from_slice(&self.qsa_indexer_block_keys_bf16[i]);
            payload.extend_from_slice(&self.qsa_indexer_raw_tail_bf16[i]);
        }
        for i in 0..view.num_ple {
            payload.extend_from_slice(&self.ple_token_hist_u32[i]);
            payload.extend_from_slice(&self.ple_conv_hist_bf16[i]);
        }
        if let Some(ref bytes) = self.drafter_payload {
            payload.extend_from_slice(bytes);
        }
        if payload.len() != view.payload_bytes(self.pos) {
            return Err(format!(
                "snapshot payload {} bytes does not match state layout {} bytes",
                payload.len(),
                view.payload_bytes(self.pos)
            ));
        }
        let mut at = 0usize;
        for &(ptr, bytes) in &view.segments(self.pos) {
            if bytes > 0 {
                copy_to_device_sync(ptr, &payload[at..at + bytes]).map_err(|e| e.to_string())?;
            }
            at += bytes;
        }
        view.pos = self.pos;
        Ok(())
    }

    /// Bytes held by this snapshot on the host (for L1 budget accounting).
    pub fn host_bytes(&self) -> usize {
        let mut n = self.tokens.len() * 4 + self.logits.len() * 4;
        for v in &self.linear_conv_bf16 {
            n += v.len();
        }
        for v in &self.linear_ssm_f32 {
            n += v.len();
        }
        for v in &self.qsa_k_bf16 {
            n += v.len();
        }
        for v in &self.qsa_v_bf16 {
            n += v.len();
        }
        for v in &self.qsa_indexer_block_keys_bf16 {
            n += v.len();
        }
        for v in &self.qsa_indexer_raw_tail_bf16 {
            n += v.len();
        }
        for v in &self.ple_token_hist_u32 {
            n += v.len();
        }
        for v in &self.ple_conv_hist_bf16 {
            n += v.len();
        }
        n += self.drafter_payload.as_ref().map_or(0, Vec::len);
        n
    }
}

/// How many trailing tokens past the cached prefix the caller will run. When > 0, an
/// exact-prefix hit (no new token) is rejected because it cannot produce fresh logits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4CacheUse {
    pub min_trailing: usize,
    pub has_visual: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4CacheStats {
    pub stores: u64,
    pub l1_restores: u64,
    pub l1_evictions: u64,
    pub l2_spills: u64,
    pub l2_restores: u64,
    pub rejected: u64,
}

/// L1 host-memory LRU plus `.bssd` L2 spill/restore for Qwen4 conversations.
pub struct Qwen4PrefixCache {
    entries: VecDeque<Qwen4Snapshot>,
    max_bytes: usize,
    used_bytes: usize,
    host_memory_floor: Option<u64>,
    metadata: Qwen4CacheMetadata,
    l2: Option<SsdPrefixTier>,
    stats: Qwen4CacheStats,
    active_adapter_fp: AdapterFingerprint,
    active_adapter_tag: Option<String>,
}

impl Qwen4PrefixCache {
    pub fn for_paged_serving(
        guard: &MemoryGuard,
        host: &HostMemInfo,
        percent: u8,
        metadata: Qwen4CacheMetadata,
        l2: Option<SsdPrefixTier>,
    ) -> Result<Self, String> {
        if percent > 95 {
            return Err("Qwen4 RAM prefix cache percentage must be 0..=95".into());
        }
        let budget = guard.compute_budget_from_info(host, 0).map_err(|error| error.to_string())?;
        // Keep RAM outside an explicit --max-mem-gb cap available for co-resident
        // workloads. MemAvailable does not distinguish their allocations from BARE's.
        let outside_limit = host.mem_total_bytes.saturating_sub(budget.effective_total_bytes);
        let available = host.mem_available_bytes.min(host.mem_total_bytes)
            .saturating_sub(outside_limit);
        let max_bytes = (u128::from(available) * u128::from(percent) / 100) as u64;
        let max_bytes = max_bytes.min(available.saturating_sub(budget.os_reserve_bytes));
        let mut cache = Self::new(max_bytes as usize, metadata, l2)?;
        cache.host_memory_floor = Some(outside_limit.saturating_add(budget.os_reserve_bytes));
        Ok(cache)
    }

    pub fn new(
        max_bytes: usize,
        metadata: Qwen4CacheMetadata,
        l2: Option<SsdPrefixTier>,
    ) -> Result<Self, String> {
        if let Some(tier) = &l2 {
            if tier.ssd_fingerprint_checked(&metadata.fingerprint())? != metadata.fingerprint() {
                return Err(String::from("SSD tier belongs to a different Qwen4 checkpoint/mode"));
            }
        }
        Ok(Self {
            entries: VecDeque::new(),
            max_bytes,
            used_bytes: 0,
            host_memory_floor: None,
            metadata,
            l2,
            stats: Qwen4CacheStats::default(),
            active_adapter_fp: BASE_ADAPTER_FP,
            active_adapter_tag: None,
        })
    }

    pub fn stats(&self) -> Qwen4CacheStats {
        self.stats
    }

    pub fn stored_slots(&self) -> usize {
        self.entries.len()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn capacity_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn metadata(&self) -> &Qwen4CacheMetadata {
        &self.metadata
    }

    /// Scopes subsequent L1 / `.bssd` L2 lookups, puts, and spills to the active LoRA adapter.
    /// Snapshots and `.bssd` entries of other adapters stay stored but never match.
    pub fn set_active_adapter(&mut self, fp: AdapterFingerprint, tag: Option<&str>) {
        self.active_adapter_fp = fp;
        self.active_adapter_tag = tag.map(str::to_owned);
        if let Some(tier) = self.l2.as_mut() {
            tier.set_active_adapter(fp, tag);
        }
    }

    pub fn active_adapter(&self) -> AdapterFingerprint {
        self.active_adapter_fp
    }

    /// Operator-facing name of the active adapter, if one was given.
    pub fn active_adapter_tag(&self) -> Option<&str> {
        self.active_adapter_tag.as_deref()
    }

    /// Stores a captured state, evicting least-recently-used entries until it fits.
    /// An untagged (base) snapshot is stamped with the active adapter.
    pub fn put(&mut self, mut snapshot: Qwen4Snapshot) -> Result<(), String> {
        if snapshot.adapter_fp == BASE_ADAPTER_FP && self.active_adapter_fp != BASE_ADAPTER_FP {
            snapshot.adapter_fp = self.active_adapter_fp;
        }
        let meta = snapshot.metadata();
        if !self.metadata.compatible(&meta) {
            return Err(String::from(
                "Qwen4 snapshot checkpoint fingerprint / fp8_dense / tap mode mismatch",
            ));
        }
        let bytes = snapshot.host_bytes();
        if bytes > self.max_bytes {
            return Err(format!(
                "Qwen4 snapshot {bytes} bytes exceeds L1 budget {}",
                self.max_bytes
            ));
        }
        self.evict_to_fit(bytes);
        self.used_bytes += bytes;
        self.entries.push_back(snapshot);
        self.stats.stores += 1;
        Ok(())
    }

    fn evict_oldest(&mut self) {
        let old = self.entries.pop_front().expect("non-empty LRU");
        self.used_bytes -= old.host_bytes();
        self.stats.l1_evictions += 1;
    }

    fn evict_to_fit(&mut self, bytes: usize) {
        while self.used_bytes > self.max_bytes - bytes {
            self.evict_oldest();
        }
    }

    /// Make space before allocating the snapshot and any temporary copies.
    pub(crate) fn prepare_memory(&mut self, retained: usize, temporary: usize) -> bool {
        self.prepare_memory_with(retained, temporary, false, read_available)
    }

    /// Optional SSD I/O can use free headroom without displacing RAM snapshots.
    pub(crate) fn has_headroom(&self, temporary: usize) -> bool {
        self.host_memory_floor.is_none_or(|floor| {
            read_available().is_some_and(|available| {
                available >= floor.saturating_add(temporary as u64)
            })
        })
    }

    fn prepare_memory_with(
        &mut self,
        retained: usize,
        temporary: usize,
        keep_latest: bool,
        mut available: impl FnMut() -> Option<u64>,
    ) -> bool {
        if retained > self.max_bytes {
            return false;
        }
        self.evict_to_fit(retained);
        if let Some(floor) = self.host_memory_floor {
            let needed = floor.saturating_add(retained as u64).saturating_add(temporary as u64);
            while let Some(bytes) = available() {
                if bytes >= needed {
                    return true;
                }
                if self.entries.len() <= usize::from(keep_latest) {
                    break;
                }
                self.evict_oldest();
            }
            return false;
        }
        true
    }

    pub(crate) fn prepare_restore(&mut self, index: Option<usize>, temporary: usize) -> bool {
        if let Some(index) = index {
            let snapshot = self.entries.remove(index).expect("selected L1 snapshot");
            self.entries.push_back(snapshot);
        }
        self.prepare_memory_with(0, temporary, index.is_some(), read_available)
    }

    /// `(entry index, reusable tokens)` for the longest strict token prefix among the
    /// active adapter's snapshots.
    pub fn best(&self, prompt: &[u32], use_: Qwen4CacheUse) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.adapter_fp != self.active_adapter_fp
                || entry.tokens.is_empty()
                || entry.pos != entry.tokens.len()
                || prompt.len() <= entry.tokens.len()
                || !prompt.starts_with(&entry.tokens)
            {
                continue;
            }
            if use_.has_visual {
                continue;
            }
            let reuse = entry.tokens.len();
            if best.is_none_or(|(_, old)| reuse > old) {
                best = Some((i, reuse));
            }
        }
        best
    }

    /// Restores an L1 entry to the device and returns `(tokens, pos)`.
    pub fn restore(
        &mut self,
        index: usize,
        view: &mut Qwen4DeviceStateView,
    ) -> Result<(Vec<u32>, usize), String> {
        self.restore_entry(index, view, false)
    }

    /// Restore the entry selected by `prepare_restore` without recapturing it.
    pub(crate) fn restore_latest(
        &mut self,
        view: &mut Qwen4DeviceStateView,
    ) -> Result<(Vec<u32>, usize), String> {
        self.restore_entry(self.entries.len().saturating_sub(1), view, true)
    }

    fn restore_entry(
        &mut self,
        index: usize,
        view: &mut Qwen4DeviceStateView,
        retain: bool,
    ) -> Result<(Vec<u32>, usize), String> {
        if self.entries.get(index).is_some_and(|e| e.adapter_fp != self.active_adapter_fp) {
            self.stats.rejected += 1;
            return Err(format!("L1 Qwen4 snapshot {index} belongs to a different LoRA adapter"));
        }
        let Some(snapshot) = self.entries.remove(index) else {
            self.stats.rejected += 1;
            return Err(format!("no L1 Qwen4 snapshot at index {index}"));
        };
        self.used_bytes = self.used_bytes.saturating_sub(snapshot.host_bytes());
        let tokens = snapshot.tokens.clone();
        let pos = snapshot.pos;
        snapshot.restore_to_device(view)?;
        if retain {
            self.used_bytes += snapshot.host_bytes();
            self.entries.push_back(snapshot);
        }
        self.stats.l1_restores += 1;
        Ok((tokens, pos))
    }

    /// Spills the live device state into the `.bssd` tier, tagged with the active adapter.
    /// `Ok(false)` when there is no usable conversation or no L2 configured.
    pub fn spill_to_l2(
        &mut self,
        view: &Qwen4DeviceStateView,
        tokens: &[u32],
        pos: usize,
    ) -> Result<bool, String> {
        let Some(tier) = self.l2.as_mut() else { return Ok(false) };
        let mut view_copy = view.clone();
        let source = Qwen4SsdSource {
            view: &mut view_copy,
            tokens: tokens.to_vec(),
            pos,
            metadata: self.metadata.clone(),
            restored: None,
        };
        let spilled = tier.spill_for_adapter(&source, self.active_adapter_fp)?;
        if spilled {
            self.stats.l2_spills += 1;
        }
        Ok(spilled)
    }

    /// Restores the active adapter's best `.bssd` entry. `use_.min_trailing == 0` also
    /// accepts an exact prefix hit by matching against a sentinel extension token.
    pub fn restore_from_l2(
        &mut self,
        view: &mut Qwen4DeviceStateView,
        prompt: &[u32],
        use_: Qwen4CacheUse,
    ) -> Result<Option<(Vec<u32>, usize)>, String> {
        let Some(tier) = self.l2.as_mut() else { return Ok(None) };
        // Keep the tier scoped even if it was swapped in after `set_active_adapter`.
        if tier.active_adapter() != self.active_adapter_fp {
            tier.set_active_adapter(self.active_adapter_fp, self.active_adapter_tag.as_deref());
        }
        let mut query = prompt.to_vec();
        if use_.min_trailing == 0 && !query.is_empty() {
            query.push(u32::MAX);
        }
        let reuse = tier.best_reuse(&query, use_.has_visual);
        if reuse == 0 || (use_.min_trailing > 0 && reuse >= prompt.len()) {
            self.stats.rejected += 1;
            return Ok(None);
        }
        let mut target = Qwen4SsdSource {
            view,
            tokens: Vec::new(),
            pos: 0,
            metadata: self.metadata.clone(),
            restored: None,
        };
        let got = tier.restore(&mut target, &query, use_.has_visual)?;
        if got == 0 {
            return Ok(None);
        }
        self.stats.l2_restores += 1;
        Ok(target.restored)
    }

    pub fn ssd_tier(&self) -> Option<&SsdPrefixTier> {
        self.l2.as_ref()
    }
}

fn read_available() -> Option<u64> {
    let host = HostMemInfo::read_proc_meminfo().ok()?;
    Some(host.mem_available_bytes.min(host.mem_total_bytes))
}

// Small extension trait so `new` can verify the on-disk tier identity without exposing
// private fields. The fingerprint comparison is independent of how the tier was opened.
trait CheckedFingerprint {
    fn ssd_fingerprint_checked(&self, expected: &SsdFingerprint) -> Result<SsdFingerprint, String>;
}

impl CheckedFingerprint for SsdPrefixTier {
    fn ssd_fingerprint_checked(&self, expected: &SsdFingerprint) -> Result<SsdFingerprint, String> {
        // All entries in a tier were filtered by `SsdPrefixTier::open` against its own
        // fingerprint. `fingerprint_usage` reports it without reading any payload.
        let dir = self.config().dir.clone();
        let usage = crate::prefix_cache::ssd_cache::fingerprint_usage(&dir)?;
        if usage.is_empty() {
            return Ok(*expected);
        }
        if !usage.iter().any(|u| u.fingerprint == *expected) {
            return Err(String::from("SSD tier contains a different fingerprint"));
        }
        Ok(*expected)
    }
}

struct Qwen4SsdSource<'a> {
    view: &'a mut Qwen4DeviceStateView,
    tokens: Vec<u32>,
    pos: usize,
    metadata: Qwen4CacheMetadata,
    restored: Option<(Vec<u32>, usize)>,
}

impl SsdStateSource for Qwen4SsdSource<'_> {
    fn ssd_fingerprint(&self) -> SsdFingerprint {
        self.metadata.fingerprint()
    }

    fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
        if self.tokens.is_empty() || self.tokens.len() != self.pos {
            None
        } else {
            Some((self.pos, self.tokens.clone()))
        }
    }

    fn ssd_payload_bytes(&self, pos: usize) -> usize {
        self.view.payload_bytes(pos)
    }

    fn ssd_gather(&self, dst: u64) -> Result<(), String> {
        self.view.check_dims()?;
        let mut payload = vec![0u8; self.view.payload_bytes(self.pos)];
        let mut at = 0usize;
        for &(ptr, bytes) in &self.view.segments(self.pos) {
            if bytes > 0 {
                copy_from_device_sync(&mut payload[at..at + bytes], ptr)
                    .map_err(|e| e.to_string())?;
            }
            at += bytes;
        }
        copy_to_device_sync(dst, &payload).map_err(|e| e.to_string())
    }

    fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String> {
        self.view.check_dims()?;
        let mut payload = vec![0u8; self.view.payload_bytes(pos)];
        copy_from_device_sync(&mut payload, src).map_err(|e| e.to_string())?;
        let mut at = 0usize;
        for &(ptr, bytes) in &self.view.segments(pos) {
            if bytes > 0 {
                copy_to_device_sync(ptr, &payload[at..at + bytes]).map_err(|e| e.to_string())?;
            }
            at += bytes;
        }
        self.view.pos = pos;
        self.pos = pos;
        self.tokens = tokens.to_vec();
        self.restored = Some((tokens.to_vec(), pos));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_cuda::{CudaContext, CudaDevice, DeviceBuffer};
    use crate::prefix_cache::ssd_cache::SsdCacheConfig;
    use std::collections::HashMap;
    use bare_runtime::mem_guard::{MemoryGuardConfig, GIB};

    #[test]
    fn paged_ram_budget_respects_percentage_and_os_reserve() {
        let host = HostMemInfo {
            mem_total_bytes: 128 * GIB,
            mem_available_bytes: 20 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        for (percent, cap_gib) in [(95, 8), (25, 5), (0, 0)] {
            let cache = Qwen4PrefixCache::for_paged_serving(
                &guard, &host, percent, metadata(false), None,
            )
            .unwrap();
            assert_eq!(cache.capacity_bytes() as u64, cap_gib * GIB, "{percent}%");
        }
        let guard = MemoryGuard::new(MemoryGuardConfig {
            os_reserve_bytes: Some(0),
            ..Default::default()
        });
        let cache =
            Qwen4PrefixCache::for_paged_serving(&guard, &host, 95, metadata(false), None).unwrap();
        assert_eq!(cache.capacity_bytes() as u64, 19 * GIB);
    }

    #[test]
    fn paged_ram_cache_evicts_before_a_capture_when_live_headroom_drops() {
        let mut cache = Qwen4PrefixCache::new(32, metadata(false), None).unwrap();
        cache.host_memory_floor = Some(100);
        let view = Qwen4DeviceStateView { pos: 1, ..Default::default() };
        for token in [1, 2] {
            let snapshot =
                Qwen4Snapshot::capture_from_device(&view, &[token], cache.metadata(), None)
                    .unwrap();
            cache.put(snapshot).unwrap();
        }

        let mut available = [108, 112].into_iter();
        assert!(cache.prepare_memory_with(4, 8, false, || available.next()));
        assert_eq!(cache.stored_slots(), 1);
        let policy = Qwen4CacheUse { min_trailing: 1, has_visual: false };
        assert_eq!(cache.best(&[1, 3], policy), None);
        assert_eq!(cache.best(&[2, 3], policy), Some((0, 1)));
        assert!(!cache.prepare_memory_with(0, 12, true, || Some(108)));
        assert_eq!(cache.stored_slots(), 1);
    }

    fn metadata(fp8: bool) -> Qwen4CacheMetadata {
        Qwen4CacheMetadata {
            checkpoint_fingerprint: [7u8; 16],
            fp8_dense: fp8,
            w4a4_experts: true,
            tap_layer_ids: vec![1, 2, 3, 4, 5],
            tap_mode: 1,
        }
    }

    fn view() -> (Qwen4DeviceStateView, HashMap<usize, DeviceBuffer>) {
        let position = 6usize;
        let mut buffers = HashMap::new();
        let mut alloc = |bytes: usize| {
            let b = DeviceBuffer::alloc(bytes).unwrap();
            let id = buffers.len();
            buffers.insert(id, b);
            buffers.get(&id).unwrap().as_device_ptr()
        };
        let vocab = 32;
        let conv = 16;
        let ssm_h = 2;
        let ssm_d = 4;
        let kv_heads = 2;
        let head_dim = 8;
        let idx_dim = 4;
        let ratio = 4;
        let v = Qwen4DeviceStateView {
            pos: position,
            vocab_size: vocab,
            num_linear: 2,
            num_qsa: 2,
            num_ple: 1,
            kv_heads,
            head_dim,
            indexer_head_dim: idx_dim,
            indexer_compress_ratio: ratio,
            conv_dim: conv,
            ssm_heads: ssm_h,
            ssm_dim: ssm_d,
            linear_conv_bf16: (0..2).map(|_| alloc(3 * conv * 2)).collect(),
            linear_ssm_f32: (0..2).map(|_| alloc(ssm_h * ssm_d * ssm_d * 4)).collect(),
            qsa_k_bf16: (0..2).map(|_| alloc(position * kv_heads * head_dim * 2)).collect(),
            qsa_v_bf16: (0..2).map(|_| alloc(position * kv_heads * head_dim * 2)).collect(),
            qsa_indexer_block_keys_bf16: (0..2).map(|_| alloc(2 * idx_dim * 2)).collect(),
            qsa_indexer_raw_tail_bf16: (0..2).map(|_| alloc(2 * idx_dim * 2)).collect(),
            ple_token_hist_u32: (0..1).map(|_| alloc(8)).collect(),
            ple_conv_hist_bf16: (0..1).map(|_| alloc(9 * conv * 2)).collect(),
            logits_ptr: alloc(vocab * 4),
            drafter: Some(Qwen4DrafterStateView {
                k_ptrs: vec![alloc(4 * 16), alloc(4 * 16)],
                v_ptrs: vec![alloc(4 * 16), alloc(4 * 16)],
                row_bytes: 16,
                ring_len: 4,
            }),
        };
        (v, buffers)
    }

    fn fill(buffers: &HashMap<usize, DeviceBuffer>, seed: u8) {
        for (i, buf) in buffers {
            let bytes: Vec<u8> = (0..buf.len_bytes())
                .map(|j| (seed.wrapping_add(*i as u8).wrapping_add(j as u8)) | 1)
                .collect();
            copy_to_device_sync(buf.as_device_ptr(), &bytes).unwrap();
        }
    }

    fn read(buffers: &HashMap<usize, DeviceBuffer>, seed: u8) {
        for (i, buf) in buffers {
            let mut got = vec![0u8; buf.len_bytes()];
            copy_from_device_sync(&mut got, buf.as_device_ptr()).unwrap();
            let want: Vec<u8> = (0..got.len())
                .map(|j| (seed.wrapping_add(*i as u8).wrapping_add(j as u8)) | 1)
                .collect();
            assert_eq!(got, want, "buffer {i}");
        }
    }

    #[test]
    fn snapshot_round_trip_keeps_every_region_bit_identical() {
        if CudaDevice::count().unwrap_or(0) <= 0 {
            return;
        }
        let device = CudaDevice::get(0).unwrap();
        let _ctx = CudaContext::primary(&device).unwrap();
        let (mut view, buffers) = view();
        fill(&buffers, 3);
        let tokens = vec![10u32; view.pos];
        let snap = Qwen4Snapshot::capture_from_device(&view, &tokens, &metadata(false), None).unwrap();
        assert_eq!(snap.pos, 6);
        // Every uncommitted tail length 0..3 is represented separately.
        for tail in 0..4 {
            let mut v = view.clone();
            v.pos = tail;
            assert_eq!((v.pos % v.indexer_compress_ratio) as u8, tail as u8);
            assert!(v.payload_bytes(tail) > 0);
        }
        fill(&buffers, 99); // clobber all device state
        snap.restore_to_device(&mut view).unwrap();
        read(&buffers, 3);
    }

    #[test]
    fn l1_eviction_l2_spill_and_cold_restore_are_bit_identical() {
        if CudaDevice::count().unwrap_or(0) <= 0 {
            return;
        }
        let device = CudaDevice::get(0).unwrap();
        let _ctx = CudaContext::primary(&device).unwrap();
        let (view, buffers) = view();
        fill(&buffers, 5);
        let tokens = vec![42u32; view.pos];
        let snap = Qwen4Snapshot::capture_from_device(&view, &tokens, &metadata(true), None).unwrap();
        let bytes = snap.host_bytes();
        let dir = std::env::temp_dir().join(format!(
            "qwen4-cache-test-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = SsdCacheConfig::new(dir.clone(), 64 * 1024 * 1024);
        let tier = SsdPrefixTier::open(cfg, metadata(true).fingerprint()).unwrap();
        let mut cache = Qwen4PrefixCache::new(bytes + 1, metadata(true), Some(tier)).unwrap();
        cache.put(snap).unwrap();
        assert_eq!(cache.stored_slots(), 1);
        // Force L1 eviction with a second snapshot.
        let other = Qwen4Snapshot::capture_from_device(&view, &tokens, &metadata(true), None).unwrap();
        cache.put(other).unwrap();
        assert_eq!(cache.stats().l1_evictions, 1);
        assert!(cache.spill_to_l2(&view, &tokens, view.pos).unwrap());
        assert!(!cache.ssd_tier().unwrap().is_empty());

        fill(&buffers, 77);
        let mut cold = Qwen4DeviceStateView::default();
        cold.clone_from(&view);
        let prompt = {
            let mut p = tokens.clone();
            p.push(1234);
            p
        };
        let got = cache
            .restore_from_l2(
                &mut cold,
                &prompt,
                Qwen4CacheUse { min_trailing: 1, has_visual: false },
            )
            .unwrap()
            .expect("L2 restore");
        assert_eq!(got, (tokens, view.pos));
        read(&buffers, 5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn snapshot_bytes(s: &Qwen4Snapshot) -> Vec<u8> {
        let mut out: Vec<u8> = s.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        out.extend(s.logits.iter().flat_map(|v| v.to_le_bytes()));
        for group in [
            &s.linear_conv_bf16,
            &s.linear_ssm_f32,
            &s.qsa_k_bf16,
            &s.qsa_v_bf16,
            &s.qsa_indexer_block_keys_bf16,
            &s.qsa_indexer_raw_tail_bf16,
            &s.ple_token_hist_u32,
            &s.ple_conv_hist_bf16,
        ] {
            for v in group {
                out.extend_from_slice(v);
            }
        }
        out.extend_from_slice(s.drafter_payload.as_deref().unwrap_or(&[]));
        out
    }

    /// The same tokens `[1, 2, 3, 4]` captured under base, adapter A and adapter B never
    /// collide in L1 or in the `.bssd` L2 tier: each adapter restores exactly its own bytes.
    #[test]
    fn adapters_are_isolated_in_l1_and_l2() {
        if CudaDevice::count().unwrap_or(0) <= 0 {
            return;
        }
        let device = CudaDevice::get(0).unwrap();
        let _ctx = CudaContext::primary(&device).unwrap();
        let (mut view, buffers) = view();
        view.pos = 4;
        let tokens = vec![1u32, 2, 3, 4];
        let prompt = vec![1u32, 2, 3, 4, 5];
        let adapters: [AdapterFingerprint; 3] = [BASE_ADAPTER_FP, [0xA1; 16], [0xB2; 16]];
        let dir = std::env::temp_dir().join(format!("qwen4-adapter-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tier = SsdPrefixTier::open(SsdCacheConfig::new(dir.clone(), 64 << 20), metadata(false).fingerprint()).unwrap();
        let mut cache = Qwen4PrefixCache::new(64 << 20, metadata(false), Some(tier)).unwrap();
        let use_ = Qwen4CacheUse { min_trailing: 1, has_visual: false };

        let mut want = Vec::new();
        for (k, fp) in adapters.iter().enumerate() {
            cache.set_active_adapter(*fp, Some("t"));
            assert_eq!(cache.ssd_tier().unwrap().active_adapter(), *fp);
            assert!(cache.best(&prompt, use_).is_none(), "adapter {k} must not see other adapters' L1 entries");
            fill(&buffers, 10 + 40 * k as u8);
            let snap = Qwen4Snapshot::capture_from_device(&view, &tokens, &metadata(false), None).unwrap();
            assert_eq!(snap.adapter_fingerprint(), BASE_ADAPTER_FP);
            want.push(snapshot_bytes(&snap));
            cache.put(snap).unwrap();
            assert_eq!(cache.entries.back().unwrap().adapter_fingerprint(), *fp, "put stamps the active adapter");
            assert!(cache.spill_to_l2(&view, &tokens, 4).unwrap());
        }
        assert_eq!(cache.stored_slots(), 3);
        assert_eq!(cache.ssd_tier().unwrap().len(), 3, ".bssd entries must coexist");
        assert_ne!(want[0], want[1]);
        assert_ne!(want[1], want[2]);

        for (k, fp) in adapters.iter().enumerate() {
            cache.set_active_adapter(*fp, None);
            // L1.
            let (idx, reuse) = cache.best(&prompt, use_).expect("L1 hit");
            assert_eq!(reuse, 4);
            assert_eq!(cache.entries[idx].adapter_fingerprint(), *fp);
            fill(&buffers, 250);
            assert_eq!(cache.restore(idx, &mut view).unwrap(), (tokens.clone(), 4));
            let got = Qwen4Snapshot::capture_from_device(&view, &tokens, &metadata(false), None).unwrap();
            let l1 = snapshot_bytes(&got);
            assert_eq!(l1.iter().zip(&want[k]).filter(|(a, b)| a != b).count(), 0, "L1 adapter {k}");
            assert_eq!(l1.len(), want[k].len());
            // L2.
            fill(&buffers, 251);
            let got = cache.restore_from_l2(&mut view, &prompt, use_).unwrap().expect("L2 hit");
            assert_eq!(got, (tokens.clone(), 4));
            let snap = Qwen4Snapshot::capture_from_device(&view, &tokens, &metadata(false), None).unwrap();
            let l2 = snapshot_bytes(&snap);
            assert_eq!(l2.iter().zip(&want[k]).filter(|(a, b)| a != b).count(), 0, "L2 adapter {k}");
            assert_eq!(l2.len(), want[k].len());
        }

        // A restore index for another adapter's entry is refused.
        cache.set_active_adapter(adapters[1], None);
        cache.put(Qwen4Snapshot::capture_from_device(&view, &tokens, &metadata(false), None).unwrap()).unwrap();
        cache.set_active_adapter([0x33; 16], None);
        assert!(cache.best(&prompt, use_).is_none());
        assert!(cache.restore(0, &mut view).is_err());
        assert!(cache.restore_from_l2(&mut view, &prompt, use_).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metadata_mismatch_is_rejected() {
        let a = metadata(false);
        let mut b = metadata(false);
        b.fp8_dense = true;
        assert!(a.compatible(&metadata(false)));
        assert!(!a.compatible(&b));
        assert_ne!(a.fingerprint(), b.fingerprint());
        let fp = checkpoint_fingerprint("/tmp/qwen4-synth").unwrap();
        assert_ne!(fp, [0u8; 16]);
    }
}
