//! Multi-slot LRU prefix KV cache.
//!
//! The live engine state is one conversation; `slots - 1` stored snapshots hold others.
//! A request runs on whichever conversation its prompt strictly extends (longest match,
//! newest on ties). Switching exchanges buffer contents between the live state and a
//! snapshot, so captured CUDA graphs keep pointing at valid live buffers and no temporary
//! copy is needed: the previous live conversation simply becomes the stored one.
//!
//! LoRA adapters: every conversation (live state, stored slot, prompt checkpoint, SSD
//! entry) is tagged with the fingerprint of the adapter it was computed under, and only
//! the active adapter's conversations are reused. When the active adapter changes, the
//! live state is evicted under its own (old) adapter's fingerprint by the next `prepare`.

use std::sync::atomic::{AtomicU64, Ordering};

use bare_cuda::ffi::memory::RegisteredStagingBuffer;
use bare_runtime::mem_guard::MemoryGuard;

#[path = "ssd_cache/mod.rs"]
pub mod ssd_cache;

use crate::dflash2::{SpecDrafter, SpecSnapshot};
use ssd_cache::{SsdCacheConfig, SsdPrefixTier, SsdStateSource};
use crate::engine::{EngineSnapshot, InklingEngine};
use crate::lora::{AdapterFingerprint, BASE_ADAPTER_FP};
use crate::qwen3_moe::{Qwen3MoeEngine, QwenSnapshot};

/// The state operations the LRU policy needs; implemented for the real engines and by a
/// host-only fake in the tests.
pub trait PrefixStore {
    /// Prompt tokens the live conversation can skip.
    fn live_reuse(&self, prompt: &[u32], has_visual: bool) -> usize;
    /// Whether the live conversation holds anything worth keeping.
    fn live_nonempty(&self) -> bool;
    /// Prompt tokens stored slot `i` can skip.
    fn slot_reuse(&self, i: usize, prompt: &[u32], has_visual: bool) -> usize;
    /// Exchanges the live conversation with stored slot `i`.
    fn swap(&mut self, i: usize) -> Result<(), String>;
    /// Clears the live conversation.
    fn reset_live(&mut self) -> Result<(), String>;
    fn checkpoint_reuse(&self, _prompt: &[u32], _has_visual: bool) -> usize {
        0
    }
    fn restore_checkpoint(&mut self) -> Result<(), String> {
        Err("no in-memory prefix checkpoint".into())
    }
    /// Writes the live conversation to the SSD tier (if any) before it is discarded.
    /// Best effort: returns whether it was stored.
    fn spill_live(&mut self) -> bool {
        false
    }
    /// Like `spill_live`, tagging the SSD entry with `adapter` (the LoRA adapter the live
    /// state was computed under). Stores without adapter support ignore the tag.
    fn spill_live_as(&mut self, _adapter: AdapterFingerprint) -> bool {
        self.spill_live()
    }
    /// Prompt tokens the best SSD-tier entry could skip.
    fn ssd_reuse(&self, _prompt: &[u32], _has_visual: bool) -> usize {
        0
    }
    /// Replaces the live conversation with the best SSD-tier entry for `prompt`; returns
    /// the reusable prompt length (0, live state untouched, if none was usable).
    fn ssd_restore(&mut self, _prompt: &[u32], _has_visual: bool) -> Result<usize, String> {
        Ok(0)
    }
}

/// Outcome of `PrefixLru::prepare`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixPick {
    /// Prompt tokens already resident in the live state after preparation.
    pub reuse: usize,
    /// Stored slot swapped in, if any.
    pub restored_slot: Option<usize>,
    /// Stored slot whose old content was evicted to make room, if any.
    pub evicted_slot: Option<usize>,
    /// The live state was restored from the SSD tier.
    pub ssd_restored: bool,
    /// A conversation leaving the GPU slots was written to the SSD tier.
    pub ssd_spilled: bool,
}

/// LRU bookkeeping over `n_slots` stored snapshots plus the live conversation.
#[derive(Debug, Clone)]
pub struct PrefixLru {
    enabled: bool,
    clock: u64,
    live_used: u64,
    slot_used: Vec<u64>,
}

impl PrefixLru {
    /// `total` retained conversations including the live one; 0 disables reuse entirely.
    pub fn new(total: usize) -> Self {
        Self {
            enabled: total > 0,
            clock: 0,
            live_used: 0,
            slot_used: vec![0; total.saturating_sub(1)],
        }
    }

    pub fn stored_slots(&self) -> usize {
        self.slot_used.len()
    }

    /// Makes the live state the best conversation for `prompt` and returns what it reuses.
    /// Conversations leaving the GPU slots go to the store's SSD tier (if any), and an
    /// SSD entry that beats every GPU candidate is restored into the live state.
    pub fn prepare(
        &mut self,
        store: &mut dyn PrefixStore,
        prompt: &[u32],
        has_visual: bool,
    ) -> Result<PrefixPick, String> {
        let pick = |reuse, restored_slot, evicted_slot, ssd_restored, ssd_spilled| PrefixPick {
            reuse,
            restored_slot,
            evicted_slot,
            ssd_restored,
            ssd_spilled,
        };
        if !self.enabled {
            store.reset_live()?;
            return Ok(pick(0, None, None, false, false));
        }
        self.clock += 1;
        let live = store.live_reuse(prompt, has_visual);
        let mut best: Option<(usize, usize)> = None;
        for i in 0..self.slot_used.len() {
            let r = store.slot_reuse(i, prompt, has_visual);
            let better = match best {
                None => r > 0,
                Some((bi, br)) => r > br || (r == br && self.slot_used[i] > self.slot_used[bi]),
            };
            if better {
                best = Some((i, r));
            }
        }
        let gpu_best = live.max(best.map_or(0, |(_, r)| r));
        let checkpoint = store.checkpoint_reuse(prompt, has_visual);
        let disk = store.ssd_reuse(prompt, has_visual);
        if checkpoint > gpu_best && checkpoint >= disk {
            let (evicted, spilled) = self.make_room(store)?;
            store.restore_checkpoint()?;
            self.live_used = self.clock;
            return Ok(pick(checkpoint, None, evicted, false, spilled));
        }
        if disk > gpu_best {
            // Keep the live conversation in the GPU slots (the LRU slot's old content goes
            // to SSD), or on SSD itself when there are no stored slots, then restore.
            let (evicted, spilled) = self.make_room(store)?;
            let reuse = store.ssd_restore(prompt, has_visual)?;
            self.live_used = self.clock;
            if reuse > 0 {
                return Ok(pick(reuse, None, evicted, true, spilled));
            }
            store.reset_live()?;
            return Ok(pick(0, None, evicted, false, spilled));
        }
        if let Some((i, r)) = best {
            if r > live {
                store.swap(i)?;
                self.slot_used[i] = self.live_used;
                self.live_used = self.clock;
                return Ok(pick(r, Some(i), None, false, false));
            }
        }
        if live > 0 {
            self.live_used = self.clock;
            return Ok(pick(live, None, None, false, false));
        }
        // No match anywhere: keep the live conversation by moving it into the least
        // recently used slot (whose old content goes to SSD, if any, then is discarded).
        let (evicted, spilled) = self.make_room(store)?;
        store.reset_live()?;
        self.live_used = self.clock;
        Ok(pick(0, None, evicted, false, spilled))
    }

    /// Moves a nonempty live conversation into the LRU stored slot and spills that slot's
    /// previous content (now live) to SSD; without stored slots the live conversation
    /// itself is spilled. The live state is to be overwritten afterwards.
    fn make_room(&mut self, store: &mut dyn PrefixStore) -> Result<(Option<usize>, bool), String> {
        if !store.live_nonempty() {
            return Ok((None, false));
        }
        let mut evicted = None;
        if !self.slot_used.is_empty() {
            let lru = (0..self.slot_used.len()).min_by_key(|&i| self.slot_used[i]).unwrap();
            store.swap(lru)?;
            self.slot_used[lru] = self.live_used;
            evicted = Some(lru);
        }
        Ok((evicted, store.spill_live()))
    }
}

/// An adapter fingerprint that can be updated through `&self` (for `restore_prompt`)
/// while keeping the caches `Send + Sync`.
#[derive(Debug)]
struct AdapterCell([AtomicU64; 2]);

impl AdapterCell {
    fn new(fp: AdapterFingerprint) -> Self {
        let cell = Self([AtomicU64::new(0), AtomicU64::new(0)]);
        cell.set(fp);
        cell
    }

    fn get(&self) -> AdapterFingerprint {
        let mut fp = [0u8; 16];
        fp[..8].copy_from_slice(&self.0[0].load(Ordering::Relaxed).to_le_bytes());
        fp[8..].copy_from_slice(&self.0[1].load(Ordering::Relaxed).to_le_bytes());
        fp
    }

    fn set(&self, fp: AdapterFingerprint) {
        self.0[0].store(u64::from_le_bytes(fp[..8].try_into().unwrap()), Ordering::Relaxed);
        self.0[1].store(u64::from_le_bytes(fp[8..].try_into().unwrap()), Ordering::Relaxed);
    }

    fn replace(&self, fp: AdapterFingerprint) -> AdapterFingerprint {
        let old = self.get();
        self.set(fp);
        old
    }
}

/// Scopes a `PrefixStore` to one LoRA adapter. Every conversation (live, stored slot,
/// prompt checkpoint) carries the fingerprint of the adapter it was computed under; only
/// those of the `active` adapter can be reused. Tags travel with the state on swaps, and
/// a conversation leaving for the SSD tier is written under its own tag, so switching
/// adapters evicts the old adapter's live state under the old adapter's fingerprint.
/// The store's SSD lookups must already be scoped to `active`.
struct AdapterScopedStore<'s> {
    inner: &'s mut dyn PrefixStore,
    active: AdapterFingerprint,
    live: &'s AdapterCell,
    slots: &'s mut [AdapterFingerprint],
    checkpoint: Option<AdapterFingerprint>,
}

impl PrefixStore for AdapterScopedStore<'_> {
    fn live_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        if self.live.get() == self.active {
            self.inner.live_reuse(prompt, has_visual)
        } else {
            0
        }
    }

    fn live_nonempty(&self) -> bool {
        self.inner.live_nonempty()
    }

    fn slot_reuse(&self, i: usize, prompt: &[u32], has_visual: bool) -> usize {
        if self.slots[i] == self.active {
            self.inner.slot_reuse(i, prompt, has_visual)
        } else {
            0
        }
    }

    fn swap(&mut self, i: usize) -> Result<(), String> {
        self.inner.swap(i)?;
        let live = self.live.replace(self.slots[i]);
        self.slots[i] = live;
        Ok(())
    }

    fn reset_live(&mut self) -> Result<(), String> {
        self.inner.reset_live()?;
        self.live.set(self.active);
        Ok(())
    }

    fn checkpoint_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        if self.checkpoint == Some(self.active) {
            self.inner.checkpoint_reuse(prompt, has_visual)
        } else {
            0
        }
    }

    fn restore_checkpoint(&mut self) -> Result<(), String> {
        self.inner.restore_checkpoint()?;
        self.live.set(self.active);
        Ok(())
    }

    fn spill_live(&mut self) -> bool {
        self.inner.spill_live_as(self.live.get())
    }

    fn spill_live_as(&mut self, adapter: AdapterFingerprint) -> bool {
        self.inner.spill_live_as(adapter)
    }

    fn ssd_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        self.inner.ssd_reuse(prompt, has_visual)
    }

    fn ssd_restore(&mut self, prompt: &[u32], has_visual: bool) -> Result<usize, String> {
        let reuse = self.inner.ssd_restore(prompt, has_visual)?;
        if reuse > 0 {
            self.live.set(self.active);
        }
        Ok(reuse)
    }
}

/// Runs `lru.prepare` with `store` scoped to `active`, keeping the live / slot adapter
/// tags in step with the swaps it performs. Afterwards the live state belongs to `active`.
#[allow(clippy::too_many_arguments)]
fn prepare_scoped(
    lru: &mut PrefixLru,
    store: &mut dyn PrefixStore,
    active: AdapterFingerprint,
    live: &AdapterCell,
    slots: &mut [AdapterFingerprint],
    checkpoint: Option<AdapterFingerprint>,
    prompt: &[u32],
    has_visual: bool,
) -> Result<PrefixPick, String> {
    let mut scoped = AdapterScopedStore { inner: store, active, live, slots, checkpoint };
    let pick = lru.prepare(&mut scoped, prompt, has_visual)?;
    debug_assert!(pick.reuse == 0 || live.get() == active);
    live.set(active);
    Ok(pick)
}

/// One request's reusable prompt state, stored in registered host memory. A
/// single retained buffer bounds the memory cost independently of LRU slots.
struct PromptCheckpoint {
    buffer: RegisteredStagingBuffer,
    tokens: Vec<u32>,
    visual: bool,
    /// LoRA adapter the checkpointed state was computed under.
    adapter_fp: AdapterFingerprint,
}

impl PromptCheckpoint {
    fn save(slot: &mut Option<Self>, src: &dyn SsdStateSource, adapter_fp: AdapterFingerprint) -> Result<(), String> {
        let Some((_, tokens)) = src.ssd_live() else { return Ok(()) };
        Self::save_state(slot, src, tokens, false, adapter_fp)
    }

    fn save_state(
        slot: &mut Option<Self>,
        src: &dyn SsdStateSource,
        tokens: Vec<u32>,
        visual: bool,
        adapter_fp: AdapterFingerprint,
    ) -> Result<(), String> {
        let bytes = src.ssd_payload_bytes(tokens.len());
        let existing = slot.take();
        let buffer = match existing {
            Some(previous) if previous.buffer.len() >= bytes => previous.buffer,
            _ => RegisteredStagingBuffer::new(bytes).map_err(|e| e.to_string())?,
        };
        src.ssd_gather(buffer.device_ptr())?;
        *slot = Some(Self { buffer, tokens, visual, adapter_fp });
        Ok(())
    }

    fn reuse(&self, prompt: &[u32]) -> usize {
        crate::tokenizer::strict_token_prefix(prompt, &self.tokens).unwrap_or(0)
    }

    fn restore(&self, dst: &mut dyn SsdStateSource) -> Result<(), String> {
        dst.ssd_scatter(self.buffer.device_ptr(), self.tokens.len(), &self.tokens)
    }
}

pub const SSD_LIMIT_FILE: &str = ".bare-ssd-cache-limit";

fn record_ssd_limit(config: &SsdCacheConfig) {
    let tmp = config.dir.join(format!("{SSD_LIMIT_FILE}.{}.tmp", std::process::id()));
    let result = std::fs::OpenOptions::new().create_new(true).write(true).open(&tmp)
        .and_then(|mut file| {
            use std::io::Write;
            writeln!(file, "{}", config.max_bytes)
                .and_then(|()| std::fs::rename(&tmp, config.dir.join(SSD_LIMIT_FILE)))
                .inspect_err(|_| { let _ = std::fs::remove_file(&tmp); })
        });
    if let Err(e) = result {
        eprintln!("[prefix-cache] could not record SSD capacity: {e}");
    }
}

fn on_disk(tier: &SsdPrefixTier, adapter: AdapterFingerprint, tokens: &[u32]) -> bool {
    // Disk lookup requires a strict extension. No stored history can extend
    // this probe, so a match of exactly this length proves the entry exists.
    let mut probe = tokens.to_vec();
    probe.push(u32::MAX);
    tier.best_reuse_for_adapter(adapter, &probe, false) == tokens.len()
}

fn checkpoint_to_disk(tier: Option<&mut SsdPrefixTier>, src: &dyn SsdStateSource, adapter: AdapterFingerprint) -> bool {
    let Some(tier) = tier else { return false };
    let Some((_, tokens)) = src.ssd_live() else { return false };
    if on_disk(tier, adapter, &tokens) { return false; }
    match tier.spill_for_adapter(src, adapter) {
        Ok(stored) => stored,
        Err(e) => {
            eprintln!("[prefix-cache] SSD checkpoint failed: {e}");
            false
        }
    }
}

struct Slot {
    eng: EngineSnapshot,
    ds: Option<SpecSnapshot>,
    /// LoRA adapter the stored conversation was computed under.
    adapter_fp: AdapterFingerprint,
}

/// GPU-backed prefix cache for an `InklingEngine` (+ optional drafter context KV), with
/// an optional NVMe tier below the GPU slots.
pub struct PrefixCache {
    lru: PrefixLru,
    slots: Vec<Slot>,
    drafter_ssd_geom: Option<String>,
    ssd: Option<SsdPrefixTier>,
    checkpoint: Option<PromptCheckpoint>,
    active_adapter_fp: AdapterFingerprint,
    active_adapter_tag: Option<String>,
    /// Adapter the live engine state was computed under (may lag `active_adapter_fp`
    /// until the next `prepare`, which evicts it under this fingerprint).
    live_adapter_fp: AdapterCell,
}

fn combined_inkling_fingerprint(engine: &InklingEngine, drafter_geom: Option<&str>) -> ssd_cache::SsdFingerprint {
    use ssd_cache::checksum;
    let mut fp = engine.ssd_fingerprint();
    if let Some(dg) = drafter_geom {
        let mut bytes = fp.geometry.to_le_bytes().to_vec();
        bytes.extend_from_slice(b" + ");
        bytes.extend_from_slice(dg.as_bytes());
        fp.geometry = checksum(&bytes);
    }
    fp
}

struct InklingDrafterSsdRef<'a> {
    engine: &'a InklingEngine,
    dspark: Option<&'a SpecDrafter>,
}

impl ssd_cache::SsdStateSource for InklingDrafterSsdRef<'_> {
    fn ssd_fingerprint(&self) -> ssd_cache::SsdFingerprint {
        let dg = self.dspark.map(|d| d.ssd_ctx_geom());
        combined_inkling_fingerprint(self.engine, dg.as_deref())
    }

    fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
        self.engine.ssd_live()
    }

    fn ssd_payload_bytes(&self, pos: usize) -> usize {
        let eng_bytes = self.engine.ssd_payload_bytes(pos);
        let ds_bytes: usize = self
            .dspark
            .map_or(0, |d| d.ssd_ctx_regions(self.engine.max_seq_len(), pos).iter().map(|r| r.1).sum());
        eng_bytes + ds_bytes
    }

    fn ssd_gather(&self, dst: u64) -> Result<(), String> {
        self.engine.ctx().set_current().map_err(|e| e.to_string())?;
        let mut off = 0u64;
        for (src, _, bytes) in self.engine.ssd_regions(self.engine.pos()) {
            bare_cuda::copy_device_async(dst + off, src, bytes, self.engine.stream())
                .map_err(|e| e.to_string())?;
            off += bytes as u64;
        }
        if let Some(d) = self.dspark {
            for (src, bytes) in d.ssd_ctx_regions(self.engine.max_seq_len(), self.engine.pos()) {
                bare_cuda::copy_device_async(dst + off, src, bytes, self.engine.stream())
                    .map_err(|e| e.to_string())?;
                off += bytes as u64;
            }
        }
        self.engine.stream().synchronize().map_err(|e| e.to_string())
    }

    fn ssd_scatter(&mut self, _src: u64, _pos: usize, _tokens: &[u32]) -> Result<(), String> {
        Err("immutable InklingDrafterSsdRef cannot scatter".into())
    }
}

struct InklingDrafterSsdMut<'a> {
    engine: &'a mut InklingEngine,
    dspark: Option<&'a SpecDrafter>,
}

impl ssd_cache::SsdStateSource for InklingDrafterSsdMut<'_> {
    fn ssd_fingerprint(&self) -> ssd_cache::SsdFingerprint {
        let dg = self.dspark.map(|d| d.ssd_ctx_geom());
        combined_inkling_fingerprint(self.engine, dg.as_deref())
    }

    fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
        self.engine.ssd_live()
    }

    fn ssd_payload_bytes(&self, pos: usize) -> usize {
        let eng_bytes = self.engine.ssd_payload_bytes(pos);
        let ds_bytes: usize = self
            .dspark
            .map_or(0, |d| d.ssd_ctx_regions(self.engine.max_seq_len(), pos).iter().map(|r| r.1).sum());
        eng_bytes + ds_bytes
    }

    fn ssd_gather(&self, dst: u64) -> Result<(), String> {
        InklingDrafterSsdRef { engine: self.engine, dspark: self.dspark }.ssd_gather(dst)
    }

    fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String> {
        let eng_bytes = self.engine.ssd_payload_bytes(pos);
        self.engine.ssd_scatter(src, pos, tokens)?;
        if let Some(d) = self.dspark {
            let mut off = eng_bytes as u64;
            for (dst, bytes) in d.ssd_ctx_regions(self.engine.max_seq_len(), pos) {
                bare_cuda::copy_device_async(dst, src + off, bytes, self.engine.stream())
                    .map_err(|e| e.to_string())?;
                off += bytes as u64;
            }
            self.engine.stream().synchronize().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

impl PrefixCache {
    /// Bytes each stored slot needs.
    pub fn slot_bytes(engine: &InklingEngine, dspark: Option<&SpecDrafter>) -> usize {
        engine.snapshot_bytes() + dspark.map_or(0, |d| d.ctx_snapshot_bytes(engine))
    }

    /// `total` retained conversations including the live one (0 = off, 1 = live only).
    /// With `BARE_SSD_CACHE_DIR` set (and reuse on), conversations leaving the GPU slots
    /// also go to an SSD tier there (`BARE_SSD_CACHE_GB`, default 32 GiB).
    pub fn new(
        total: usize,
        engine: &InklingEngine,
        dspark: Option<&SpecDrafter>,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        Self::new_with_ssd_config(total, engine, dspark, guard, None)
    }

    /// Creates a RAM-only prefix cache without reading `BARE_SSD_CACHE_DIR` or opening a
    /// legacy v1 SSD tier (used when the caller manages `.bssd` v2 persistence directly).
    pub fn new_ram_only(
        total: usize,
        engine: &InklingEngine,
        dspark: Option<&SpecDrafter>,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        let lru = PrefixLru::new(total);
        let mut slots = Vec::with_capacity(lru.stored_slots());
        for _ in 0..lru.stored_slots() {
            let eng = engine.alloc_snapshot(guard)?;
            let ds = match dspark {
                Some(d) => Some(d.alloc_ctx_snapshot(engine, guard)?),
                None => None,
            };
            slots.push(Slot { eng, ds, adapter_fp: BASE_ADAPTER_FP });
        }
        let drafter_ssd_geom = dspark.map(|d| d.ssd_ctx_geom());
        Ok(Self {
            lru,
            slots,
            drafter_ssd_geom,
            ssd: None,
            checkpoint: None,
            active_adapter_fp: BASE_ADAPTER_FP,
            active_adapter_tag: None,
            live_adapter_fp: AdapterCell::new(BASE_ADAPTER_FP),
        })
    }

    pub fn new_with_ssd_config(
        total: usize,
        engine: &InklingEngine,
        dspark: Option<&SpecDrafter>,
        guard: &MemoryGuard,
        explicit: Option<SsdCacheConfig>,
    ) -> Result<Self, String> {
        let mut cache = Self::new_ram_only(total, engine, dspark, guard)?;
        if let Some(cfg) = explicit {
            return if total > 0 { cache.with_ssd_tier(cfg, engine) } else { Ok(cache) };
        }
        if let Some(cfg) = SsdCacheConfig::from_env().filter(|_| total > 0) {
            if let Err(e) = cache.attach_ssd(cfg.clone(), engine) {
                eprintln!("[prefix-cache] SSD tier at {} disabled: {e}", cfg.dir.display());
            }
        }
        Ok(cache)
    }

    /// Adds an SSD tier below the GPU slots (opening / indexing `cfg.dir` for this
    /// engine's state fingerprint, including the attached drafter context KV if any).
    pub fn with_ssd_tier(mut self, cfg: SsdCacheConfig, engine: &InklingEngine) -> Result<Self, String> {
        self.attach_ssd(cfg, engine)?;
        Ok(self)
    }

    fn attach_ssd(&mut self, cfg: SsdCacheConfig, engine: &InklingEngine) -> Result<(), String> {
        engine.ctx().set_current().map_err(|e| e.to_string())?;
        let fp = combined_inkling_fingerprint(engine, self.drafter_ssd_geom.as_deref());
        let mut tier = SsdPrefixTier::open(cfg, fp)?;
        tier.set_active_adapter(self.active_adapter_fp, self.active_adapter_tag.as_deref());
        eprintln!(
            "[prefix-cache] SSD tier: {} ({} entries, {:.1} / {:.1} GiB)",
            tier.config().dir.display(),
            tier.len(),
            tier.used_bytes() as f64 / (1u64 << 30) as f64,
            tier.config().max_bytes as f64 / (1u64 << 30) as f64
        );
        record_ssd_limit(tier.config());
        self.ssd = Some(tier);
        Ok(())
    }

    pub fn ssd_tier(&self) -> Option<&SsdPrefixTier> {
        self.ssd.as_ref()
    }

    pub fn stored_slots(&self) -> usize {
        self.slots.len()
    }

    /// Scopes subsequent L1 / `.bssd` L2 lookups and checkpoints to the active LoRA adapter.
    /// The live engine state keeps its own tag until the next `prepare`, which evicts it
    /// (to a GPU slot or the SSD tier) under that tag instead of reusing it.
    pub fn set_active_adapter(&mut self, fp: AdapterFingerprint, tag: Option<&str>) {
        self.active_adapter_fp = fp;
        self.active_adapter_tag = tag.map(str::to_owned);
        if let Some(tier) = self.ssd.as_mut() {
            tier.set_active_adapter(fp, tag);
        }
    }

    pub fn active_adapter(&self) -> AdapterFingerprint {
        self.active_adapter_fp
    }

    pub fn needs_checkpoint(&self, tokens: &[u32]) -> bool {
        self.ssd.as_ref().is_some_and(|tier| !on_disk(tier, self.live_adapter_fp.get(), tokens))
    }

    pub fn checkpoint_prefix(&mut self, engine: &InklingEngine, drafter: Option<&SpecDrafter>) -> bool {
        checkpoint_to_disk(self.ssd.as_mut(), &InklingDrafterSsdRef { engine, dspark: drafter }, self.live_adapter_fp.get())
    }

    pub fn retains_prefixes(&self) -> bool {
        self.lru.enabled
    }

    pub fn save_prompt(
        &mut self, engine: &InklingEngine, drafter: Option<&SpecDrafter>, visual_tokens: Option<&[u32]>,
    ) -> Result<(), String> {
        let src = InklingDrafterSsdRef { engine, dspark: drafter };
        if let Some(tokens) = visual_tokens {
            if tokens.len() != engine.pos() {
                return Err("visual checkpoint does not match the committed position".into());
            }
            return PromptCheckpoint::save_state(&mut self.checkpoint, &src, tokens.to_vec(), true, self.live_adapter_fp.get());
        }
        PromptCheckpoint::save(&mut self.checkpoint, &src, self.live_adapter_fp.get())
    }

    /// A visual checkpoint may only be restored by a later choice of the same
    /// HTTP request, whose image bytes are identical.
    pub fn restore_prompt(
        &self, engine: &mut InklingEngine, drafter: Option<&SpecDrafter>, prompt: &[u32], visual: bool,
    ) -> Result<Option<usize>, String> {
        let Some(saved) = self
            .checkpoint
            .as_ref()
            .filter(|s| s.adapter_fp == self.active_adapter_fp && s.visual == visual && s.reuse(prompt) > 0)
        else {
            return Ok(None);
        };
        saved.restore(&mut InklingDrafterSsdMut { engine, dspark: drafter })?;
        self.live_adapter_fp.set(saved.adapter_fp);
        engine.record_committed_tokens(&[], visual);
        Ok(Some(saved.tokens.len()))
    }

    pub fn prepare(
        &mut self,
        engine: &mut InklingEngine,
        dspark: Option<&mut SpecDrafter>,
        prompt: &[u32],
        has_visual: bool,
    ) -> Result<PrefixPick, String> {
        if let Some(tier) = self.ssd.as_mut() {
            if tier.active_adapter() != self.active_adapter_fp {
                tier.set_active_adapter(self.active_adapter_fp, self.active_adapter_tag.as_deref());
            }
        }
        let checkpoint = self.checkpoint.as_ref().map(|c| c.adapter_fp);
        let mut slot_fps: Vec<AdapterFingerprint> = self.slots.iter().map(|s| s.adapter_fp).collect();
        let mut store = GpuStore { engine, dspark, slots: &mut self.slots, ssd: self.ssd.as_mut(), checkpoint: self.checkpoint.as_ref() };
        let pick = prepare_scoped(
            &mut self.lru,
            &mut store,
            self.active_adapter_fp,
            &self.live_adapter_fp,
            &mut slot_fps,
            checkpoint,
            prompt,
            has_visual,
        );
        for (slot, fp) in self.slots.iter_mut().zip(slot_fps) {
            slot.adapter_fp = fp;
        }
        pick
    }
}

struct GpuStore<'a> {
    engine: &'a mut InklingEngine,
    dspark: Option<&'a mut SpecDrafter>,
    slots: &'a mut Vec<Slot>,
    ssd: Option<&'a mut SsdPrefixTier>,
    checkpoint: Option<&'a PromptCheckpoint>,
}

impl PrefixStore for GpuStore<'_> {
    fn live_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        self.engine.prefix_reuse_len(prompt, has_visual)
    }

    fn live_nonempty(&self) -> bool {
        self.engine.pos() > 0
    }

    fn slot_reuse(&self, i: usize, prompt: &[u32], has_visual: bool) -> usize {
        self.slots[i].eng.prefix_reuse_len(prompt, has_visual)
    }

    fn swap(&mut self, i: usize) -> Result<(), String> {
        let slot = &mut self.slots[i];
        let rows = self.engine.pos().max(slot.eng.pos());
        if let (Some(d), Some(ds)) = (self.dspark.as_deref(), slot.ds.as_mut()) {
            d.swap_ctx(self.engine, ds, rows)?;
        }
        self.engine.swap_state(&mut slot.eng)
    }

    fn reset_live(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }

    fn checkpoint_reuse(&self, prompt: &[u32], visual: bool) -> usize {
        self.checkpoint
            .filter(|c| !visual && !c.visual)
            .map_or(0, |c| c.reuse(prompt))
    }

    fn restore_checkpoint(&mut self) -> Result<(), String> {
        self.checkpoint.ok_or("missing prompt checkpoint")?.restore(&mut InklingDrafterSsdMut { engine: self.engine, dspark: self.dspark.as_deref() })
    }

    fn spill_live(&mut self) -> bool {
        let adapter = self.ssd.as_deref().map_or(BASE_ADAPTER_FP, SsdPrefixTier::active_adapter);
        self.spill_live_as(adapter)
    }

    fn spill_live_as(&mut self, adapter: AdapterFingerprint) -> bool {
        let Some(tier) = self.ssd.as_deref_mut() else { return false };
        let src = InklingDrafterSsdRef {
            engine: &*self.engine,
            dspark: self.dspark.as_deref(),
        };
        match tier.spill_for_adapter(&src, adapter) {
            Ok(stored) => stored,
            Err(e) => {
                eprintln!("[prefix-cache] SSD spill failed: {e}");
                false
            }
        }
    }

    fn ssd_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        self.ssd.as_deref().map_or(0, |t| t.best_reuse(prompt, has_visual))
    }

    fn ssd_restore(&mut self, prompt: &[u32], has_visual: bool) -> Result<usize, String> {
        let Some(tier) = self.ssd.as_deref_mut() else {
            return Ok(0);
        };
        let mut dst = InklingDrafterSsdMut {
            engine: &mut *self.engine,
            dspark: self.dspark.as_deref(),
        };
        tier.restore(&mut dst, prompt, has_visual)
    }
}

/// GPU-backed prefix cache for a Qwen3-MoE engine, with an optional NVMe tier below the GPU slots.
pub struct QwenPrefixCache {
    lru: PrefixLru,
    slots: Vec<QwenSnapshot>,
    ssd: Option<SsdPrefixTier>,
    checkpoint: Option<PromptCheckpoint>,
    active_adapter_fp: AdapterFingerprint,
    active_adapter_tag: Option<String>,
    live_adapter_fp: AdapterCell,
    slot_adapter_fps: Vec<AdapterFingerprint>,
}

impl QwenPrefixCache {
    pub fn slot_bytes(engine: &Qwen3MoeEngine) -> usize {
        engine.snapshot_bytes()
    }

    /// `total` retained conversations including the live one (0 = off, 1 = live only).
    pub fn new(
        total: usize,
        engine: &Qwen3MoeEngine,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        Self::new_with_ssd_config(total, engine, guard, None)
    }

    pub fn new_with_ssd_config(
        total: usize,
        engine: &Qwen3MoeEngine,
        guard: &MemoryGuard,
        explicit: Option<SsdCacheConfig>,
    ) -> Result<Self, String> {
        let stored = total.saturating_sub(1);
        if stored > 0 {
            let slot_bytes = Self::slot_bytes(engine);
            if slot_bytes == 0 {
                return Err("Qwen stored prefixes require a nonempty KV cache".into());
            }
            let bytes = slot_bytes.checked_mul(stored).ok_or("Qwen prefix cache size overflow")?;
            guard.check_headroom(bytes as u64).map_err(|e| e.to_string())?;
        }
        let slots = (0..stored).map(|_| engine.alloc_snapshot(guard))
            .collect::<Result<Vec<_>, _>>()?;
        let slot_adapter_fps = vec![BASE_ADAPTER_FP; slots.len()];
        let mut cache = Self {
            lru: PrefixLru::new(total),
            slots,
            ssd: None,
            checkpoint: None,
            active_adapter_fp: BASE_ADAPTER_FP,
            active_adapter_tag: None,
            live_adapter_fp: AdapterCell::new(BASE_ADAPTER_FP),
            slot_adapter_fps,
        };
        if let Some(cfg) = explicit {
            return if total > 0 { cache.with_ssd_tier(cfg, engine) } else { Ok(cache) };
        }
        if let Some(cfg) = SsdCacheConfig::from_env().filter(|_| total > 0) {
            if let Err(e) = cache.attach_ssd(cfg.clone(), engine) {
                eprintln!("[prefix-cache] Qwen SSD tier at {} disabled: {e}", cfg.dir.display());
            }
        }
        Ok(cache)
    }

    /// Adds an SSD tier below the GPU slots for Qwen3-MoE conversations.
    pub fn with_ssd_tier(mut self, cfg: SsdCacheConfig, engine: &Qwen3MoeEngine) -> Result<Self, String> {
        self.attach_ssd(cfg, engine)?;
        Ok(self)
    }

    fn attach_ssd(&mut self, cfg: SsdCacheConfig, engine: &Qwen3MoeEngine) -> Result<(), String> {
        engine.ctx().set_current().map_err(|e| e.to_string())?;
        let mut tier = SsdPrefixTier::open(cfg, engine.ssd_fingerprint())?;
        tier.set_active_adapter(self.active_adapter_fp, self.active_adapter_tag.as_deref());
        eprintln!(
            "[prefix-cache] Qwen SSD tier: {} ({} entries, {:.1} / {:.1} GiB)",
            tier.config().dir.display(),
            tier.len(),
            tier.used_bytes() as f64 / (1u64 << 30) as f64,
            tier.config().max_bytes as f64 / (1u64 << 30) as f64
        );
        record_ssd_limit(tier.config());
        self.ssd = Some(tier);
        Ok(())
    }

    pub fn ssd_tier(&self) -> Option<&SsdPrefixTier> {
        self.ssd.as_ref()
    }

    pub fn stored_slots(&self) -> usize {
        self.slots.len()
    }

    /// Scopes subsequent L1 / `.bssd` L2 lookups and checkpoints to the active LoRA adapter.
    /// The live engine state keeps its own tag until the next `prepare`, which evicts it
    /// (to a GPU slot or the SSD tier) under that tag instead of reusing it.
    pub fn set_active_adapter(&mut self, fp: AdapterFingerprint, tag: Option<&str>) {
        self.active_adapter_fp = fp;
        self.active_adapter_tag = tag.map(str::to_owned);
        if let Some(tier) = self.ssd.as_mut() {
            tier.set_active_adapter(fp, tag);
        }
    }

    pub fn active_adapter(&self) -> AdapterFingerprint {
        self.active_adapter_fp
    }

    pub fn needs_checkpoint(&self, tokens: &[u32]) -> bool {
        self.ssd.as_ref().is_some_and(|tier| !on_disk(tier, self.live_adapter_fp.get(), tokens))
    }

    pub fn checkpoint_prefix(&mut self, engine: &Qwen3MoeEngine) -> bool {
        checkpoint_to_disk(self.ssd.as_mut(), engine, self.live_adapter_fp.get())
    }

    pub fn retains_prefixes(&self) -> bool {
        self.lru.enabled
    }

    pub fn save_prompt(&mut self, engine: &Qwen3MoeEngine) -> Result<(), String> {
        PromptCheckpoint::save(&mut self.checkpoint, engine, self.live_adapter_fp.get())
    }

    pub fn restore_prompt(&self, engine: &mut Qwen3MoeEngine, prompt: &[u32]) -> Result<Option<usize>, String> {
        let Some(saved) = self
            .checkpoint
            .as_ref()
            .filter(|s| s.adapter_fp == self.active_adapter_fp && s.reuse(prompt) > 0)
        else {
            return Ok(None);
        };
        saved.restore(engine)?;
        self.live_adapter_fp.set(saved.adapter_fp);
        Ok(Some(saved.tokens.len()))
    }

    pub fn prepare(
        &mut self,
        engine: &mut Qwen3MoeEngine,
        prompt: &[u32],
    ) -> Result<PrefixPick, String> {
        if let Some(tier) = self.ssd.as_mut() {
            if tier.active_adapter() != self.active_adapter_fp {
                tier.set_active_adapter(self.active_adapter_fp, self.active_adapter_tag.as_deref());
            }
        }
        let checkpoint = self.checkpoint.as_ref().map(|c| c.adapter_fp);
        let mut store = QwenStore { engine, slots: &mut self.slots, ssd: self.ssd.as_mut(), checkpoint: self.checkpoint.as_ref() };
        prepare_scoped(
            &mut self.lru,
            &mut store,
            self.active_adapter_fp,
            &self.live_adapter_fp,
            &mut self.slot_adapter_fps,
            checkpoint,
            prompt,
            false,
        )
    }
}

struct QwenStore<'a> {
    engine: &'a mut Qwen3MoeEngine,
    slots: &'a mut [QwenSnapshot],
    ssd: Option<&'a mut SsdPrefixTier>,
    checkpoint: Option<&'a PromptCheckpoint>,
}

impl PrefixStore for QwenStore<'_> {
    fn live_reuse(&self, prompt: &[u32], _: bool) -> usize {
        self.engine.prefix_reuse_len(prompt)
    }

    fn live_nonempty(&self) -> bool {
        self.engine.pos > 0
    }

    fn slot_reuse(&self, i: usize, prompt: &[u32], _: bool) -> usize {
        self.slots[i].prefix_reuse_len(prompt)
    }

    fn swap(&mut self, i: usize) -> Result<(), String> {
        self.engine.swap_state(&mut self.slots[i])
    }

    fn reset_live(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }

    fn checkpoint_reuse(&self, prompt: &[u32], visual: bool) -> usize {
        self.checkpoint
            .filter(|c| !visual && !c.visual)
            .map_or(0, |c| c.reuse(prompt))
    }

    fn restore_checkpoint(&mut self) -> Result<(), String> {
        self.checkpoint.ok_or("missing prompt checkpoint")?.restore(self.engine)
    }

    fn spill_live(&mut self) -> bool {
        let adapter = self.ssd.as_deref().map_or(BASE_ADAPTER_FP, SsdPrefixTier::active_adapter);
        self.spill_live_as(adapter)
    }

    fn spill_live_as(&mut self, adapter: AdapterFingerprint) -> bool {
        let Some(tier) = self.ssd.as_deref_mut() else { return false };
        match tier.spill_for_adapter(&*self.engine, adapter) {
            Ok(stored) => stored,
            Err(e) => {
                eprintln!("[prefix-cache] Qwen SSD spill failed: {e}");
                false
            }
        }
    }

    fn ssd_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        self.ssd.as_deref().map_or(0, |t| t.best_reuse(prompt, has_visual))
    }

    fn ssd_restore(&mut self, prompt: &[u32], has_visual: bool) -> Result<usize, String> {
        match self.ssd.as_deref_mut() {
            Some(tier) => tier.restore(&mut *self.engine, prompt, has_visual),
            None => Ok(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Host-only conversations: token histories, with the same strict-extension rule.
    #[derive(Default)]
    struct FakeStore {
        live: Vec<u32>,
        slots: Vec<Vec<u32>>,
        swaps: usize,
        checkpoint: Vec<u32>,
        /// `Some` = an SSD tier holding token histories.
        disk: Option<Vec<Vec<u32>>>,
    }

    fn reuse(resident: &[u32], prompt: &[u32]) -> usize {
        crate::engine::compute_prefix_reuse_len(resident, false, resident.len(), prompt, false)
    }

    impl PrefixStore for FakeStore {
        fn live_reuse(&self, prompt: &[u32], _: bool) -> usize {
            reuse(&self.live, prompt)
        }
        fn live_nonempty(&self) -> bool {
            !self.live.is_empty()
        }
        fn slot_reuse(&self, i: usize, prompt: &[u32], _: bool) -> usize {
            reuse(&self.slots[i], prompt)
        }
        fn swap(&mut self, i: usize) -> Result<(), String> {
            std::mem::swap(&mut self.live, &mut self.slots[i]);
            self.swaps += 1;
            Ok(())
        }
        fn reset_live(&mut self) -> Result<(), String> {
            self.live.clear();
            Ok(())
        }
        fn checkpoint_reuse(&self, prompt: &[u32], visual: bool) -> usize {
            if visual { 0 } else { reuse(&self.checkpoint, prompt) }
        }
        fn restore_checkpoint(&mut self) -> Result<(), String> {
            self.live.clone_from(&self.checkpoint);
            Ok(())
        }
        fn spill_live(&mut self) -> bool {
            match self.disk.as_mut() {
                Some(d) if !self.live.is_empty() => {
                    d.retain(|e| *e != self.live);
                    d.push(self.live.clone());
                    true
                }
                _ => false,
            }
        }
        fn ssd_reuse(&self, prompt: &[u32], _: bool) -> usize {
            self.disk.as_ref().map_or(0, |d| d.iter().map(|e| reuse(e, prompt)).max().unwrap_or(0))
        }
        fn ssd_restore(&mut self, prompt: &[u32], _: bool) -> Result<usize, String> {
            let Some(d) = self.disk.as_ref() else { return Ok(0) };
            let Some(best) = d.iter().max_by_key(|e| reuse(e, prompt)).cloned() else { return Ok(0) };
            let r = reuse(&best, prompt);
            if r > 0 {
                self.live = best;
            }
            Ok(r)
        }
    }

    /// Runs a request: prepare, then "prefill + decode" by making the live history the
    /// full prompt plus a generated reply.
    fn request(lru: &mut PrefixLru, store: &mut FakeStore, prompt: &[u32], reply: &[u32]) -> PrefixPick {
        let pick = lru.prepare(store, prompt, false).unwrap();
        store.live.truncate(pick.reuse);
        store.live.extend_from_slice(&prompt[pick.reuse..]);
        store.live.extend_from_slice(reply);
        pick
    }

    #[test]
    fn interleaved_conversations_hit_their_slots() {
        let mut lru = PrefixLru::new(2);
        let mut st = FakeStore { slots: vec![Vec::new()], ..Default::default() };
        let a1: Vec<u32> = vec![1, 2, 3];
        let b1: Vec<u32> = vec![9, 8];
        assert_eq!(request(&mut lru, &mut st, &a1, &[4]).reuse, 0);
        // B misses; A moves to the stored slot.
        let p = request(&mut lru, &mut st, &b1, &[7]);
        assert_eq!((p.reuse, p.evicted_slot), (0, Some(0)));
        assert_eq!(st.slots[0], vec![1, 2, 3, 4]);
        // A turn 2 extends A's history: restored from the slot, B becomes stored.
        let a2: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let p = request(&mut lru, &mut st, &a2, &[0]);
        assert_eq!((p.reuse, p.restored_slot), (4, Some(0)));
        assert_eq!(st.slots[0], vec![9, 8, 7]);
        // B turn 2 hits too.
        let b2: Vec<u32> = vec![9, 8, 7, 6];
        assert_eq!(request(&mut lru, &mut st, &b2, &[1]).reuse, 3);
    }

    #[test]
    fn retry_after_partial_decode_and_branch_use_committed_prompt_checkpoint() {
        let mut lru = PrefixLru::new(2);
        let mut store = FakeStore {
            live: vec![1, 2, 3, 4, 50, 51],
            checkpoint: vec![1, 2, 3],
            slots: vec![vec![10, 11]],
            ..Default::default()
        };
        let retry = lru.prepare(&mut store, &[1, 2, 3, 4], false).unwrap();
        assert_eq!(retry.reuse, 3);
        assert_eq!(store.live, [1, 2, 3]);
        assert_eq!(store.slots[0], [1, 2, 3, 4, 50, 51]);
        assert!(!retry.ssd_restored);
        let branch = request(&mut lru, &mut store, &[1, 2, 3, 9, 8], &[6]);
        assert_eq!(branch.reuse, 3);
        assert_eq!(store.live, [1, 2, 3, 9, 8, 6]);
    }

    #[test]
    fn restored_conversation_keeps_its_own_position_and_requires_an_extension() {
        let mut lru = PrefixLru::new(2);
        let mut st = FakeStore { slots: vec![Vec::new()], ..Default::default() };
        request(&mut lru, &mut st, &[101, 102], &[103, 104, 105]);
        request(&mut lru, &mut st, &[201], &[202]);
        // Qwen still needs at least one prompt token to produce fresh logits.
        assert_eq!(st.slot_reuse(0, &[101, 102, 103, 104, 105], false), 0);
        assert_eq!(st.slot_reuse(0, &[101, 102, 999, 104, 105, 106], false), 0);

        let pick = lru.prepare(&mut st, &[101, 102, 103, 104, 105, 106], false).unwrap();
        assert_eq!((pick.reuse, pick.restored_slot), (5, Some(0)));
        assert_eq!(st.live, [101, 102, 103, 104, 105]);
        assert_eq!(st.slots[0], [201, 202]);

        let pick = lru.prepare(&mut st, &[201, 202, 203], false).unwrap();
        assert_eq!((pick.reuse, pick.restored_slot), (2, Some(0)));
        assert_eq!(st.live, [201, 202]);
        assert_eq!(st.slots[0], [101, 102, 103, 104, 105]);
    }

    #[test]
    fn evicts_least_recently_used() {
        let mut lru = PrefixLru::new(3);
        let mut st = FakeStore { slots: vec![Vec::new(), Vec::new()], ..Default::default() };
        request(&mut lru, &mut st, &[1, 1], &[1]); // A live
        request(&mut lru, &mut st, &[2, 2], &[2]); // B live, A stored
        request(&mut lru, &mut st, &[3, 3], &[3]); // C live, A + B stored
        // Touch A so B becomes the LRU stored conversation.
        assert_eq!(request(&mut lru, &mut st, &[1, 1, 1, 5], &[5]).reuse, 3);
        // D misses: the live conversation (A) goes to the LRU slot, evicting B.
        request(&mut lru, &mut st, &[4, 4], &[4]);
        assert_eq!(request(&mut lru, &mut st, &[2, 2, 2, 9], &[]).reuse, 0, "B was evicted");
        assert!(st.slots.iter().any(|s| s.starts_with(&[1, 1, 1, 5])) || st.live.starts_with(&[1, 1, 1, 5]));
    }

    #[test]
    fn ssd_tier_restores_conversations_evicted_from_gpu_slots() {
        let mut lru = PrefixLru::new(2);
        let mut st = FakeStore { slots: vec![Vec::new()], disk: Some(Vec::new()), ..Default::default() };
        request(&mut lru, &mut st, &[1, 2, 3], &[4]); // A live
        let p = request(&mut lru, &mut st, &[9, 8], &[7]); // B live, A -> slot
        assert_eq!((p.evicted_slot, p.ssd_spilled), (Some(0), false));
        let p = request(&mut lru, &mut st, &[5, 5], &[6]); // C live, B -> slot, A -> SSD
        assert_eq!((p.evicted_slot, p.ssd_spilled), (Some(0), true));
        assert_eq!(st.disk.as_ref().unwrap(), &vec![vec![1, 2, 3, 4]]);
        // A turn 2: only the SSD tier has it. C goes to the slot, B (its old content) to SSD.
        let p = request(&mut lru, &mut st, &[1, 2, 3, 4, 10], &[11]);
        assert_eq!((p.reuse, p.ssd_restored, p.restored_slot, p.evicted_slot, p.ssd_spilled), (4, true, None, Some(0), true));
        assert_eq!(st.slots[0], vec![5, 5, 6]);
        assert!(st.disk.as_ref().unwrap().contains(&vec![9, 8, 7]));
        // A GPU slot beats an equal SSD entry; C turn 2 comes from the slot.
        let p = request(&mut lru, &mut st, &[5, 5, 6, 1], &[]);
        assert_eq!((p.reuse, p.restored_slot, p.ssd_restored), (3, Some(0), false));
    }

    #[test]
    fn ssd_tier_without_stored_slots_spills_the_live_conversation() {
        let mut lru = PrefixLru::new(1);
        let mut st = FakeStore { disk: Some(Vec::new()), ..Default::default() };
        request(&mut lru, &mut st, &[1, 2], &[3]);
        let p = request(&mut lru, &mut st, &[7, 7], &[8]);
        assert_eq!((p.reuse, p.ssd_spilled), (0, true));
        let p = request(&mut lru, &mut st, &[1, 2, 3, 4], &[]);
        assert_eq!((p.reuse, p.ssd_restored, p.ssd_spilled), (3, true, true));
        assert_eq!(st.disk.as_ref().unwrap().len(), 2);
        // Disabled reuse never touches the tier.
        let mut off = PrefixLru::new(0);
        let mut st = FakeStore { disk: Some(vec![vec![1, 2]]), ..Default::default() };
        assert_eq!(request(&mut off, &mut st, &[1, 2, 3], &[]).reuse, 0);
    }

    #[test]
    fn caches_stay_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AdapterCell>();
        let c = AdapterCell::new([7; 16]);
        assert_eq!(c.replace([9; 16]), [7; 16]);
        assert_eq!(c.get(), [9; 16]);
    }

    const ADAPTER_A: AdapterFingerprint = [0xA1; 16];
    const ADAPTER_B: AdapterFingerprint = [0xB2; 16];

    /// A conversation plus the adapter whose weights actually produced its state.
    #[derive(Clone, Debug, Default, PartialEq)]
    struct Conv {
        tokens: Vec<u32>,
        made_by: Option<AdapterFingerprint>,
    }

    /// Host-only store whose SSD tier is scoped to `active` like `SsdPrefixTier`.
    #[derive(Default)]
    struct AdapterFake {
        live: Conv,
        slots: Vec<Conv>,
        disk: Vec<(AdapterFingerprint, Conv)>,
        active: AdapterFingerprint,
    }

    impl PrefixStore for AdapterFake {
        fn live_reuse(&self, prompt: &[u32], _: bool) -> usize {
            reuse(&self.live.tokens, prompt)
        }
        fn live_nonempty(&self) -> bool {
            !self.live.tokens.is_empty()
        }
        fn slot_reuse(&self, i: usize, prompt: &[u32], _: bool) -> usize {
            reuse(&self.slots[i].tokens, prompt)
        }
        fn swap(&mut self, i: usize) -> Result<(), String> {
            std::mem::swap(&mut self.live, &mut self.slots[i]);
            Ok(())
        }
        fn reset_live(&mut self) -> Result<(), String> {
            self.live = Conv::default();
            Ok(())
        }
        fn spill_live(&mut self) -> bool {
            panic!("adapter-scoped stores must spill with an explicit adapter tag")
        }
        fn spill_live_as(&mut self, adapter: AdapterFingerprint) -> bool {
            if self.live.tokens.is_empty() {
                return false;
            }
            let live = self.live.clone();
            self.disk.retain(|(fp, c)| !(*fp == adapter && c.tokens == live.tokens));
            self.disk.push((adapter, live));
            true
        }
        fn ssd_reuse(&self, prompt: &[u32], _: bool) -> usize {
            self.disk.iter().filter(|(fp, _)| *fp == self.active).map(|(_, c)| reuse(&c.tokens, prompt)).max().unwrap_or(0)
        }
        fn ssd_restore(&mut self, prompt: &[u32], _: bool) -> Result<usize, String> {
            let best = self
                .disk
                .iter()
                .filter(|(fp, _)| *fp == self.active)
                .max_by_key(|(_, c)| reuse(&c.tokens, prompt))
                .map(|(_, c)| c.clone());
            let Some(best) = best else { return Ok(0) };
            let r = reuse(&best.tokens, prompt);
            if r > 0 {
                self.live = best;
            }
            Ok(r)
        }
    }

    /// Adapter bookkeeping as `PrefixCache` keeps it.
    struct Tags {
        live: AdapterCell,
        slots: Vec<AdapterFingerprint>,
    }

    /// One turn under `adapter`: prepare (through the same `prepare_scoped` the GPU caches
    /// use), check that any reused state really was produced by `adapter`, then "prefill +
    /// decode" under `adapter`.
    fn adapter_turn(
        lru: &mut PrefixLru,
        st: &mut AdapterFake,
        tags: &mut Tags,
        adapter: AdapterFingerprint,
        prompt: &[u32],
        reply: &[u32],
    ) -> PrefixPick {
        st.active = adapter; // set_active_adapter forwards to the SSD tier
        let pick = prepare_scoped(lru, st, adapter, &tags.live, &mut tags.slots, None, prompt, false).unwrap();
        if pick.reuse > 0 {
            assert_eq!(st.live.made_by, Some(adapter), "reused state computed under another adapter: {pick:?}");
        }
        assert_eq!(tags.live.get(), adapter);
        st.live.tokens.truncate(pick.reuse);
        st.live.tokens.extend_from_slice(&prompt[pick.reuse..]);
        st.live.tokens.extend_from_slice(reply);
        st.live.made_by = Some(adapter);
        // Stored tags always describe who produced the stored state.
        for (conv, tag) in st.slots.iter().zip(&tags.slots) {
            if let Some(made_by) = conv.made_by {
                assert_eq!(made_by, *tag, "slot tag disagrees with its content");
            }
        }
        for (tag, conv) in &st.disk {
            assert_eq!(Some(*tag), conv.made_by, "SSD entry tagged with the wrong adapter");
        }
        pick
    }

    /// Turn 1 (A) -> Turn 2 (B, same prefix) -> Turn 3 (A, extends turn 1): B runs cold,
    /// A's live state is evicted to a GPU slot under A's fingerprint and restored intact.
    #[test]
    fn adapter_switch_evicts_live_state_under_its_own_adapter_l1() {
        let mut lru = PrefixLru::new(2);
        let mut st = AdapterFake { slots: vec![Conv::default()], ..Default::default() };
        let mut tags = Tags { live: AdapterCell::new(BASE_ADAPTER_FP), slots: vec![BASE_ADAPTER_FP] };
        let p = adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_A, &[1, 2, 3, 4], &[5]);
        assert_eq!(p.reuse, 0);
        // Same prefix under B: live state is A's, so no reuse; A moves to the slot as A.
        let p = adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_B, &[1, 2, 3, 4, 5, 6], &[7]);
        assert_eq!((p.reuse, p.restored_slot, p.evicted_slot), (0, None, Some(0)));
        assert_eq!(tags.slots[0], ADAPTER_A);
        assert_eq!(st.slots[0], Conv { tokens: vec![1, 2, 3, 4, 5], made_by: Some(ADAPTER_A) });
        // Back to A, extending turn 1: restored from the slot; B's state is stored as B.
        let p = adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_A, &[1, 2, 3, 4, 5, 8], &[9]);
        assert_eq!((p.reuse, p.restored_slot), (5, Some(0)));
        assert_eq!(tags.slots[0], ADAPTER_B);
        assert_eq!(st.slots[0], Conv { tokens: vec![1, 2, 3, 4, 5, 6, 7], made_by: Some(ADAPTER_B) });
        // B again, extending turn 2: B's own slot entry, never A's live state.
        let p = adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_B, &[1, 2, 3, 4, 5, 6, 7, 1], &[]);
        assert_eq!((p.reuse, p.restored_slot), (7, Some(0)));
        // Base never reuses adapter state even for an identical prefix.
        let p = adapter_turn(&mut lru, &mut st, &mut tags, BASE_ADAPTER_FP, &[1, 2, 3, 4, 5, 8, 9, 1], &[]);
        assert_eq!(p.reuse, 0);
    }

    /// Same scenario with no stored GPU slots: the eviction goes to the SSD tier, which
    /// must tag A's state with A (not the newly active B) so turn 3 restores it from disk.
    #[test]
    fn adapter_switch_evicts_live_state_under_its_own_adapter_ssd() {
        let mut lru = PrefixLru::new(1);
        let mut st = AdapterFake::default();
        let mut tags = Tags { live: AdapterCell::new(BASE_ADAPTER_FP), slots: Vec::new() };
        adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_A, &[1, 2, 3, 4], &[5]);
        let p = adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_B, &[1, 2, 3, 4, 5, 6], &[7]);
        assert_eq!((p.reuse, p.ssd_spilled, p.ssd_restored), (0, true, false));
        assert_eq!(st.disk, vec![(ADAPTER_A, Conv { tokens: vec![1, 2, 3, 4, 5], made_by: Some(ADAPTER_A) })]);
        let p = adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_A, &[1, 2, 3, 4, 5, 8], &[9]);
        assert_eq!((p.reuse, p.ssd_restored, p.ssd_spilled), (5, true, true));
        assert!(st.disk.contains(&(ADAPTER_B, Conv { tokens: vec![1, 2, 3, 4, 5, 6, 7], made_by: Some(ADAPTER_B) })));
        let p = adapter_turn(&mut lru, &mut st, &mut tags, ADAPTER_B, &[1, 2, 3, 4, 5, 6, 7, 1], &[]);
        assert_eq!((p.reuse, p.ssd_restored), (7, true));
        // A's turn-3 state went to disk under A when B took over.
        assert!(st.disk.iter().any(|(fp, c)| *fp == ADAPTER_A && c.tokens == [1, 2, 3, 4, 5, 8, 9]));
    }

    #[test]
    fn single_slot_matches_legacy_behavior_and_zero_disables() {
        let mut lru = PrefixLru::new(1);
        let mut st = FakeStore::default();
        request(&mut lru, &mut st, &[1, 2], &[3]);
        assert_eq!(request(&mut lru, &mut st, &[1, 2, 3, 4], &[]).reuse, 3);
        assert_eq!(request(&mut lru, &mut st, &[7, 7], &[]).reuse, 0);
        assert_eq!(st.swaps, 0);

        let mut off = PrefixLru::new(0);
        let mut st = FakeStore::default();
        request(&mut off, &mut st, &[1, 2], &[3]);
        assert_eq!(request(&mut off, &mut st, &[1, 2, 3, 4], &[]).reuse, 0);
    }
}

#[cfg(test)]
mod gpu_ssd_tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    use bare_cuda::ffi::memory::RegisteredStagingBuffer;
    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::ssd_cache::{SsdCacheConfig, SsdStateSource};
    use super::PrefixCache;
    use crate::dflash2::{DFlash2Engine, SpecDrafter};
    use crate::engine::InklingEngine;
    use crate::{
        generate_speculative_with_lookup_history, BareTokenizer, InklingModelConfig, InklingTextWeights, QuantConfig,
        SafetensorsArchive, ShardConfig,
    };

    fn snapshot_dir(var: &str, repo: &str, file: &str) -> Option<PathBuf> {
        if let Ok(d) = std::env::var(var) {
            return Some(PathBuf::from(d));
        }
        let home = std::env::var("HOME").ok()?;
        let snaps = PathBuf::from(home).join(format!(".cache/huggingface/hub/models--{repo}/snapshots"));
        std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| p.join(file).exists())
    }

    /// Live engine + drafter context state bytes (the full SSD payload layout) for comparisons.
    fn live_state(e: &InklingEngine, d: &SpecDrafter) -> Vec<u8> {
        let src = super::InklingDrafterSsdRef { engine: e, dspark: Some(d) };
        let n = src.ssd_payload_bytes(e.pos());
        let buf = RegisteredStagingBuffer::new(n).unwrap();
        src.ssd_gather(buf.device_ptr()).unwrap();
        buf.as_slice()[..n].to_vec()
    }

    /// An Inkling + DFlash2 conversation evicted to the SSD tier and restored produces the
    /// same live state (byte for byte) and the same continuation tokens as the same
    /// conversation restored from a GPU (L1) slot; reports restore latency vs re-prefill.
    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini + DFlash2 weights"]
    fn ssd_restore_matches_l1_slot_hit() {
        let (Some(dir), Some(d2_dir)) = (
            snapshot_dir("BARE_MODEL_DIR", "thinkingmachines--Inkling-2-Mini", "model-00001-of-00001.safetensors"),
            snapshot_dir("BARE_DFLASH2_DIR", "incoai--Inkling-2-Mini-DFlash2", "model.safetensors"),
        ) else {
            eprintln!("skipping: model directories not found");
            return;
        };
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let max_seq = 4096;
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), max_seq).unwrap();
        let d2 = DFlash2Engine::load(&d2_dir, &eng, &guard, max_seq).unwrap();
        let mut drafter = SpecDrafter::Dflash2(Box::new(d2));

        let text = |seed: &str, n: usize| {
            let mut t = String::new();
            let mut i = 0;
            while tok.encode(&t, false).unwrap().len() < n {
                t.push_str(&format!("{seed} paragraph {i}: the cache keeps every conversation it can, and the rest goes to disk. "));
                i += 1;
            }
            tok.encode(&t, false).unwrap()
        };
        let a1 = text("Alpha", 1200);
        let b1 = text("Bravo", 300);
        let c1 = text("Charlie", 300);
        let gen_n = 48;

        // Runs one request; returns (pick, generated tokens, live state right after prepare).
        let request = |cache: &mut PrefixCache, eng: &mut InklingEngine, drafter: &mut SpecDrafter, prompt: &[u32]| {
            let pick = cache.prepare(eng, Some(drafter), prompt, false).unwrap();
            let state = live_state(eng, drafter);
            let out = generate_speculative_with_lookup_history(eng, drafter, &prompt[pick.reuse..], prompt, &[], gen_n, 7, &mut |_| true).unwrap();
            (pick, out.token_ids, state, out.accept_rate_pct)
        };

        // L1 reference: 2 stored slots, A stays on the GPU.
        let mut l1 = PrefixCache::new(3, &eng, Some(&drafter), &guard).unwrap();
        eng.reset_caches().unwrap();
        let (_, out_a1, _, _) = request(&mut l1, &mut eng, &mut drafter, &a1);
        let mut a2 = a1.clone();
        a2.extend_from_slice(&out_a1);
        a2.extend(text("Delta follow-up", 40));
        request(&mut l1, &mut eng, &mut drafter, &b1);
        let (p_l1, out_l1, state_l1, acc_l1) = request(&mut l1, &mut eng, &mut drafter, &a2);
        assert!(p_l1.restored_slot.is_some() && p_l1.reuse > 1000, "{p_l1:?}");
        drop(l1);

        // SSD: 1 stored slot; A is pushed out to disk by C, then restored for turn 2.
        let ssd_dir = std::env::temp_dir().join(format!("bare-ssd-gpu-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ssd_dir);
        let mut l2 = PrefixCache::new(2, &eng, Some(&drafter), &guard)
            .unwrap()
            .with_ssd_tier(SsdCacheConfig::new(&ssd_dir, 8 << 30), &eng)
            .unwrap();
        eng.reset_caches().unwrap();
        let (_, out_a1b, _, _) = request(&mut l2, &mut eng, &mut drafter, &a1);
        assert_eq!(out_a1b, out_a1);
        request(&mut l2, &mut eng, &mut drafter, &b1);
        let (p_c, _, _, _) = request(&mut l2, &mut eng, &mut drafter, &c1);
        assert!(p_c.ssd_spilled, "{p_c:?}");
        let (p_ssd, out_ssd, state_ssd, acc_ssd) = request(&mut l2, &mut eng, &mut drafter, &a2);
        assert!(p_ssd.ssd_restored, "{p_ssd:?}");
        assert_eq!(p_ssd.reuse, p_l1.reuse);
        let diff = state_ssd.iter().zip(&state_l1).filter(|(x, y)| x != y).count();
        assert_eq!(state_ssd.len(), state_l1.len());
        assert_eq!(diff, 0, "live state after SSD restore differs from the L1 restore in {diff} bytes");
        assert_eq!(out_ssd, out_l1, "continuation tokens differ");
        let stats = l2.ssd_tier().unwrap().stats();

        // Re-prefill of the same prefix for comparison.
        eng.reset_caches().unwrap();
        let t0 = Instant::now();
        eng.prefill_chunked(&a2[..p_ssd.reuse], &[], |e, base, taps, count| drafter.commit_context(e, taps, base, count)).unwrap();
        let reprefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "SSD restore: reuse={} tokens, state={:.1} MiB, spill {:.1} ms, restore {:.1} ms (O_DIRECT={}), re-prefill {:.1} ms ({:.1}x); \
             live-state diff 0 bytes, {} continuation tokens identical; draft acceptance L1 {:.1}% vs SSD {:.1}%",
            p_ssd.reuse,
            state_ssd.len() as f64 / (1 << 20) as f64,
            stats.last_spill_ms,
            stats.last_restore_ms,
            stats.direct_io,
            reprefill_ms,
            reprefill_ms / stats.last_restore_ms,
            out_ssd.len(),
            acc_l1,
            acc_ssd
        );
        let _ = std::fs::remove_dir_all(&ssd_dir);
    }

    #[test]
    #[ignore = "needs GPU + Qwen3-30B-A3B-NVFP4 weights"]
    fn qwen_ssd_restore_matches_l1_slot_hit() {
        let qwen_dir = std::env::var("BARE_QWEN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let home = std::env::var("HOME").unwrap_or_default();
                PathBuf::from(home).join(".cache/bare/models/nvidia--Qwen3-30B-A3B-NVFP4")
            });
        if !qwen_dir.join("config.json").exists() {
            eprintln!("skipping: Qwen directory not found at {}", qwen_dir.display());
            return;
        }
        let tok = BareTokenizer::from_dir(&qwen_dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let mut eng = crate::Qwen3MoeEngine::load(&qwen_dir, ctx, &guard, 2048).unwrap();

        let a1 = tok.encode("Explain how paged KV caching works in sparse MoE models, step by step:\n1.", false).unwrap();
        let b1 = tok.encode("Write a short haiku about unified memory.", false).unwrap();
        let c1 = tok.encode("List three properties of prime numbers.", false).unwrap();

        let qwen_live_state = |e: &crate::Qwen3MoeEngine| -> Vec<u8> {
            let n = e.ssd_payload_bytes(e.pos);
            let buf = RegisteredStagingBuffer::new(n).unwrap();
            e.ssd_gather(buf.device_ptr()).unwrap();
            buf.as_slice()[..n].to_vec()
        };
        let run_qwen = |cache: &mut super::QwenPrefixCache, eng: &mut crate::Qwen3MoeEngine, prompt: &[u32]| {
            let pick = cache.prepare(eng, prompt).unwrap();
            let state = qwen_live_state(eng);
            let mut gen = vec![eng.prefill(&prompt[pick.reuse..]).unwrap()];
            for _ in 1..24 {
                gen.push(eng.decode_step(*gen.last().unwrap()).unwrap());
            }
            (pick, gen, state)
        };

        let mut l1 = super::QwenPrefixCache::new(3, &eng, &guard).unwrap();
        eng.reset_caches().unwrap();
        let (_, out_a1, _) = run_qwen(&mut l1, &mut eng, &a1);
        let mut a2 = a1.clone();
        a2.extend_from_slice(&out_a1);
        a2.extend(tok.encode("\nNow summarize point 1 in one sentence:", false).unwrap());
        run_qwen(&mut l1, &mut eng, &b1);
        let (p_l1, out_l1, state_l1) = run_qwen(&mut l1, &mut eng, &a2);
        assert!(p_l1.restored_slot.is_some() && p_l1.reuse > 10, "{p_l1:?}");
        drop(l1);

        let ssd_dir = std::env::temp_dir().join(format!("bare-qwen-ssd-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ssd_dir);
        let mut l2 = super::QwenPrefixCache::new(2, &eng, &guard)
            .unwrap()
            .with_ssd_tier(SsdCacheConfig::new(&ssd_dir, 8 << 30), &eng)
            .unwrap();
        eng.reset_caches().unwrap();
        let (_, out_a1b, _) = run_qwen(&mut l2, &mut eng, &a1);
        assert_eq!(out_a1b, out_a1);
        run_qwen(&mut l2, &mut eng, &b1);
        let (p_c, _, _) = run_qwen(&mut l2, &mut eng, &c1);
        assert!(p_c.ssd_spilled, "{p_c:?}");
        let (p_ssd, out_ssd, state_ssd) = run_qwen(&mut l2, &mut eng, &a2);
        assert!(p_ssd.ssd_restored, "{p_ssd:?}");
        assert_eq!(p_ssd.reuse, p_l1.reuse);
        assert_eq!(state_ssd, state_l1, "Qwen KV state after SSD restore differs from L1");
        assert_eq!(out_ssd, out_l1, "Qwen continuation tokens differ");
        let stats = l2.ssd_tier().unwrap().stats();
        println!(
            "Qwen SSD restore: reuse={} tokens, state={:.1} MiB, spill {:.1} ms, restore {:.1} ms (O_DIRECT={}); 0 differing bytes, {} tokens identical",
            p_ssd.reuse,
            state_ssd.len() as f64 / (1 << 20) as f64,
            stats.last_spill_ms,
            stats.last_restore_ms,
            stats.direct_io,
            out_ssd.len()
        );
        let _ = std::fs::remove_dir_all(&ssd_dir);
    }
}
