//! NemoChonk L1 host-RAM prefix slots and optional `.bssd` v2 SSD restore.
//!
//! Each slot holds the token prefix, every live DSA KV/indexer row, GDP conv/SSM
//! snapshots, and optional MTP planes. Fingerprints cover geometry plus
//! `fp8_trunk`, `fp8_gdp` and MTP so a mode change cannot reuse foreign state.

use std::collections::VecDeque;

use sha2::{Digest, Sha256};

use crate::nemochonk_config::NemoChonkConfig;
use crate::nemochonk_kv::{NemoChonkGdpSnapshot, NemoChonkKvLayout};
use crate::nemochonk_v2::{HybridPageSource, NemoChonkHybridAdapter, NemoChonkStateDevice};
use crate::prefix_cache::ssd_cache::format::GuaranteeTier;
use crate::prefix_cache::ssd_cache::v2_store::{V2RestoreReport, V2SaveReport, V2Selector, V2Store};

const FINGERPRINT_DOMAIN: &[u8] = b"BARE-NEMOCHONK-CHECKPOINT-V1\0";

/// SHA-256 over model geometry and the numeric modes that change KV bytes.
///
/// `fp8_gdp` enters only when set, so every other mode keeps the fingerprint it had before that
/// mode existed.
pub fn checkpoint_fingerprint(
    cfg: &NemoChonkConfig,
    fp8_trunk: bool,
    fp8_gdp: bool,
    mtp_enabled: bool,
) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(FINGERPRINT_DOMAIN);
    for n in [
        cfg.dim,
        cfg.n_layers,
        cfg.head_dim,
        cfg.hidden_dim,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.vocab_size,
        cfg.max_position_embeddings,
        cfg.dsa.topk,
        cfg.dsa.n_heads,
        cfg.dsa.head_dim,
        cfg.gdp.n_qk_heads,
        cfg.gdp.n_v_heads,
        cfg.gdp.qk_head_dim,
        cfg.gdp.v_head_dim,
        cfg.gdp.conv_kernel_size,
        cfg.gdp.num_householder,
        cfg.residual.wide_residual.num_residuals,
        cfg.moe.num_experts,
        cfg.moe.num_experts_per_tok,
        cfg.blocks.len(),
    ] {
        hash.update((n as u64).to_le_bytes());
    }
    hash.update(cfg.hybrid_layer_pattern.as_bytes());
    hash.update([u8::from(cfg.dsa.fp8_kv_cache)]);
    hash.update([u8::from(cfg.dsa.fp8_indexer)]);
    hash.update([u8::from(fp8_trunk)]);
    hash.update([u8::from(mtp_enabled)]);
    if mtp_enabled {
        if let Some(mtp) = &cfg.mtp {
            hash.update((mtp.depth as u64).to_le_bytes());
            if let Some(dsa) = &mtp.dsa {
                hash.update([u8::from(dsa.fp8_kv_cache)]);
                hash.update([u8::from(dsa.fp8_indexer)]);
                hash.update((dsa.head_dim as u64).to_le_bytes());
            }
        }
    }
    if fp8_gdp {
        hash.update(b"fp8-gdp");
    }
    hash.finalize().into()
}

/// Host snapshot of one NemoChonk prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoChonkSnapshot {
    pub tokens: Vec<u32>,
    pub fingerprint: [u8; 32],
    pub kv_planes: Vec<Vec<u8>>,
    pub gdp: NemoChonkGdpSnapshot,
}

impl NemoChonkSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.tokens.len() * 4
            + self.kv_planes.iter().map(Vec::len).sum::<usize>()
            + self.gdp.host_bytes()
    }

    /// Captures `pos` tokens of every KV/indexer plane plus GDP state.
    pub fn capture<D: NemoChonkStateDevice>(
        device: &D,
        tokens: &[u32],
        fingerprint: [u8; 32],
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("NemoChonk snapshot is empty".into());
        }
        if device.fingerprint() != fingerprint {
            return Err("NemoChonk snapshot fingerprint mismatch".into());
        }
        let layout = device.layout();
        if tokens.len() > layout.max_seq_len {
            return Err("NemoChonk snapshot exceeds max_seq_len".into());
        }
        if device.mapped_tokens() < tokens.len() {
            return Err("NemoChonk snapshot reads unmapped KV rows".into());
        }
        let rows = layout.plane_row_bytes();
        let mut kv_planes = Vec::with_capacity(rows.len());
        for (plane, row) in rows.into_iter().enumerate() {
            let mut bytes = vec![0u8; tokens.len() * row];
            device.read_plane(plane, 0, tokens.len(), &mut bytes)?;
            kv_planes.push(bytes);
        }
        Ok(Self {
            tokens: tokens.to_vec(),
            fingerprint,
            kv_planes,
            gdp: device.snapshot_gdp()?,
        })
    }

    /// Writes the snapshot back after mapping the restored prefix.
    pub fn restore<D: NemoChonkStateDevice>(&self, device: &mut D) -> Result<(), String> {
        if self.fingerprint != device.fingerprint() {
            return Err("NemoChonk restore fingerprint mismatch".into());
        }
        let layout = device.layout().clone();
        if self.kv_planes.len() != layout.plane_count() {
            return Err("NemoChonk snapshot plane count mismatch".into());
        }
        device.commit_through(self.tokens.len())?;
        if device.mapped_tokens() < self.tokens.len() {
            return Err("NemoChonk restore commit_through did not map the prefix".into());
        }
        let rows = layout.plane_row_bytes();
        for (plane, (bytes, row)) in self.kv_planes.iter().zip(rows).enumerate() {
            if bytes.len() != self.tokens.len() * row {
                return Err(format!("NemoChonk snapshot plane {plane} has the wrong length"));
            }
            device.write_plane(plane, 0, self.tokens.len(), bytes)?;
        }
        device.restore_gdp(&self.gdp)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NemoChonkCacheStats {
    pub stores: u64,
    pub l1_restores: u64,
    pub l1_evictions: u64,
    pub l2_saves: u64,
    pub l2_restores: u64,
    pub rejected: u64,
}

/// L1 LRU prefix slots plus an optional `.bssd` v2 store.
pub struct NemoChonkPrefixCache {
    entries: VecDeque<NemoChonkSnapshot>,
    max_bytes: usize,
    used_bytes: usize,
    fingerprint: [u8; 32],
    l2: Option<V2Store>,
    stats: NemoChonkCacheStats,
}

impl NemoChonkPrefixCache {
    pub fn new(
        max_bytes: usize,
        fingerprint: [u8; 32],
        l2: Option<V2Store>,
    ) -> Result<Self, String> {
        Ok(Self {
            entries: VecDeque::new(),
            max_bytes,
            used_bytes: 0,
            fingerprint,
            l2,
            stats: NemoChonkCacheStats::default(),
        })
    }

    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    pub fn stats(&self) -> NemoChonkCacheStats {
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

    pub fn put(&mut self, snapshot: NemoChonkSnapshot) -> Result<(), String> {
        if snapshot.fingerprint != self.fingerprint {
            self.stats.rejected += 1;
            return Err("NemoChonk snapshot fingerprint mismatch".into());
        }
        if snapshot.tokens.is_empty() {
            self.stats.rejected += 1;
            return Err("NemoChonk snapshot is empty".into());
        }
        let bytes = snapshot.host_bytes();
        if bytes > self.max_bytes {
            self.stats.rejected += 1;
            return Err(format!(
                "NemoChonk snapshot {bytes} bytes exceeds L1 budget {}",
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

    /// Longest stored prefix that `prompt` strictly extends.
    pub fn best(&self, prompt: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.fingerprint != self.fingerprint
                || entry.tokens.is_empty()
                || prompt.len() <= entry.tokens.len()
                || !prompt.starts_with(&entry.tokens)
            {
                continue;
            }
            let reuse = entry.tokens.len();
            if best.is_none_or(|(_, old)| reuse > old) {
                best = Some((i, reuse));
            }
        }
        best
    }

    pub fn restore<D: NemoChonkStateDevice>(
        &mut self,
        index: usize,
        device: &mut D,
    ) -> Result<(Vec<u32>, usize), String> {
        let Some(snapshot) = self.entries.get(index).cloned() else {
            self.stats.rejected += 1;
            return Err(format!("no L1 NemoChonk snapshot at index {index}"));
        };
        if snapshot.fingerprint != self.fingerprint {
            self.stats.rejected += 1;
            return Err("L1 NemoChonk snapshot fingerprint mismatch".into());
        }
        snapshot.restore(device)?;
        if let Some(hit) = self.entries.remove(index) {
            self.used_bytes = self.used_bytes.saturating_sub(hit.host_bytes());
            self.used_bytes += hit.host_bytes();
            self.entries.push_back(hit);
        }
        self.stats.l1_restores += 1;
        Ok((snapshot.tokens.clone(), snapshot.tokens.len()))
    }

    pub fn save_l2<D: NemoChonkStateDevice>(
        &mut self,
        adapter: &mut NemoChonkHybridAdapter<D>,
        tag: Option<&str>,
    ) -> Result<Option<V2SaveReport>, String> {
        let Some(store) = self.l2.as_mut() else {
            return Ok(None);
        };
        if adapter.compat_spec().model_fingerprint != self.fingerprint[..16] {
            return Err("NemoChonk L2 save fingerprint mismatch".into());
        }
        let report = store
            .save(adapter, None, tag, GuaranteeTier::KvRestore)
            .map_err(|e| e.to_string())?;
        self.stats.l2_saves += 1;
        Ok(Some(report))
    }

    pub fn restore_l2<D: NemoChonkStateDevice>(
        &mut self,
        adapter: &mut NemoChonkHybridAdapter<D>,
        tag: &str,
    ) -> Result<V2RestoreReport, String> {
        let Some(store) = self.l2.as_ref() else {
            return Err("NemoChonk L2 store is not configured".into());
        };
        let report = store
            .restore_by_selector(
                V2Selector::Tag(tag),
                adapter,
                GuaranteeTier::KvRestore,
                false,
            )
            .map_err(|e| e.to_string())?;
        self.stats.l2_restores += 1;
        Ok(report)
    }

    pub fn l2(&self) -> Option<&V2Store> {
        self.l2.as_ref()
    }
}

/// Layout helper used by tests that size L1 budgets from geometry.
pub fn snapshot_bytes_for(layout: &NemoChonkKvLayout, tokens: usize) -> usize {
    tokens * 4 + tokens * layout.bytes_per_token() + layout.gdp_state_bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_kv::{tiny_nemochonk_json, NemoChonkKvLayout, NEMOCHONK_PAGE_TOKENS};
    use crate::nemochonk_v2::{CpuNemoChonkDevice, NemoChonkCompatIdentity, NemoChonkHybridAdapter};
    use crate::prefix_cache::ssd_cache::page_state::PageMetaTable;
    use crate::prefix_cache::ssd_cache::v2_store::V2StoreConfig;

    fn cfg() -> NemoChonkConfig {
        NemoChonkConfig::from_json(tiny_nemochonk_json()).unwrap()
    }

    fn layout() -> NemoChonkKvLayout {
        NemoChonkKvLayout::from_config(&cfg(), 256, true).unwrap()
    }

    fn device(fp: [u8; 32], tokens: usize, seed: u8) -> CpuNemoChonkDevice {
        let mut device = CpuNemoChonkDevice::new(layout(), fp, true);
        if tokens > 0 {
            device.fill_prefix(tokens, seed);
        }
        device
    }

    #[test]
    fn fingerprint_changes_with_fp8_trunk_and_mtp() {
        let cfg = cfg();
        let base = checkpoint_fingerprint(&cfg, false, false, false);
        assert_eq!(base, checkpoint_fingerprint(&cfg, false, false, false));
        assert_ne!(base, checkpoint_fingerprint(&cfg, true, false, false));
        assert_ne!(base, checkpoint_fingerprint(&cfg, false, false, true));
        assert_ne!(
            checkpoint_fingerprint(&cfg, true, false, false),
            checkpoint_fingerprint(&cfg, true, false, true)
        );
    }

    #[test]
    fn fingerprint_tells_every_fp8_mode_apart() {
        let cfg = cfg();
        let modes = [false, true].map(|trunk| {
            [false, true].map(|gdp| {
                [false, true].map(|mtp| checkpoint_fingerprint(&cfg, trunk, gdp, mtp))
            })
        });
        let all = modes.concat().concat();
        for (i, a) in all.iter().enumerate() {
            assert!(!all[..i].contains(a), "mode {i}");
        }
        // Checkpoints from before the FP8 modes (v0.14.0) stay valid.
        let hex: String = all[0].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "f0ff181e2cc7fd6eed61e5cec97f9fb063d51097341fb872f5eb57993b88f0fb");
        let hex: String = all[1].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "e98b28ffb8bf4f917947af6ff245253297232393db52cb38ff223f622ab85439");
    }

    #[test]
    fn l1_lru_eviction_and_longest_prefix() {
        let cfg = cfg();
        let fp = checkpoint_fingerprint(&cfg, false, false, true);
        let short_tokens: Vec<u32> = (1..=8).collect();
        let long_tokens: Vec<u32> = (1..=20).collect();
        let short = NemoChonkSnapshot::capture(&device(fp, 8, 1), &short_tokens, fp).unwrap();
        let long = NemoChonkSnapshot::capture(&device(fp, 20, 2), &long_tokens, fp).unwrap();
        let budget = short.host_bytes() + long.host_bytes();
        let mut cache = NemoChonkPrefixCache::new(budget, fp, None).unwrap();
        cache.put(short.clone()).unwrap();
        cache.put(long.clone()).unwrap();
        assert_eq!(cache.stored_slots(), 2);

        let mut prompt = long_tokens.clone();
        prompt.push(99);
        assert_eq!(cache.best(&prompt), Some((1, 20)));
        let mut shorter = short_tokens.clone();
        shorter.extend([50, 51]);
        assert_eq!(cache.best(&shorter), Some((0, 8)));
        assert_eq!(cache.best(&short_tokens), None);

        let extra = NemoChonkSnapshot::capture(&device(fp, 8, 3), &(10..18).collect::<Vec<_>>(), fp)
            .unwrap();
        cache.put(extra).unwrap();
        assert_eq!(cache.stats().l1_evictions, 1);
        assert_eq!(cache.stored_slots(), 2);
        assert!(cache.best(&prompt).is_some());
    }

    #[test]
    fn fingerprint_mismatch_is_rejected_and_l1_roundtrip_restores_bytes() {
        let cfg = cfg();
        let fp = checkpoint_fingerprint(&cfg, false, false, true);
        let other = checkpoint_fingerprint(&cfg, true, false, true);
        let tokens: Vec<u32> = (1..=12).collect();
        let source = device(fp, 12, 7);
        let snap = NemoChonkSnapshot::capture(&source, &tokens, fp).unwrap();
        let mut cache = NemoChonkPrefixCache::new(snap.host_bytes() + 8, fp, None).unwrap();
        cache.put(snap.clone()).unwrap();
        let foreign = NemoChonkSnapshot {
            fingerprint: other,
            ..snap.clone()
        };
        assert!(cache.put(foreign).is_err());

        let mut target = device(fp, 0, 0);
        target.commit_through(0).unwrap();
        let (restored_tokens, pos) = cache.restore(0, &mut target).unwrap();
        assert_eq!(restored_tokens, tokens);
        assert_eq!(pos, 12);
        assert_eq!(target.plane_bytes(0, 12), source.plane_bytes(0, 12));
        assert_eq!(target.snapshot_gdp().unwrap(), source.snapshot_gdp().unwrap());
        assert_eq!(cache.stored_slots(), 1);

        let mut mismatched = device(other, 0, 0);
        assert!(snap.restore(&mut mismatched).is_err());
    }

    #[test]
    fn l2_save_and_restore_roundtrip() {
        let cfg = cfg();
        let fp = checkpoint_fingerprint(&cfg, false, false, true);
        let dir = std::env::temp_dir().join(format!(
            "bare-nemochonk-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = V2Store::open_with_config(V2StoreConfig {
            dir: dir.clone(),
            ..Default::default()
        })
        .unwrap();
        let mut cache = NemoChonkPrefixCache::new(1 << 20, fp, Some(store)).unwrap();
        let tokens: Vec<u32> = (1..=70).collect();
        let layout = layout();
        let mut source = CpuNemoChonkDevice::new(layout.clone(), fp, true);
        source.fill_prefix(70, 9);
        let meta = PageMetaTable::new(layout.max_seq_len.div_ceil(NEMOCHONK_PAGE_TOKENS));
        let mut adapter = NemoChonkHybridAdapter::new(
            source,
            &cfg,
            &NemoChonkCompatIdentity::cpu_exact(false),
            tokens.clone(),
            meta,
        )
        .unwrap();
        cache.save_l2(&mut adapter, Some("slot")).unwrap().unwrap();

        let mut target_dev = CpuNemoChonkDevice::new(layout.clone(), fp, true);
        let meta = PageMetaTable::new(layout.max_seq_len.div_ceil(NEMOCHONK_PAGE_TOKENS));
        let mut target = NemoChonkHybridAdapter::new(
            target_dev,
            &cfg,
            &NemoChonkCompatIdentity::cpu_exact(false),
            Vec::new(),
            meta,
        )
        .unwrap();
        let report = cache.restore_l2(&mut target, "slot").unwrap();
        assert_eq!(report.restored_tokens, 70);
        target_dev = target.into_device();
        assert_eq!(
            target_dev.plane_bytes(0, 70),
            adapter.device().plane_bytes(0, 70)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
