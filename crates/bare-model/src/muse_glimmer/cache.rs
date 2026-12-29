//! Muse Glimmer L1 LRU prefix slots and compact `.bssd` NVMe snapshots.
//!
//! Swaps exchange buffer contents so captured CUDA graphs keep the live device
//! addresses. SSD payloads store only the active SWA window, global NoPE rows,
//! optional DFlash-2 rings, and the boundary logits.
//!
//! The live state can also be cut back to an earlier position, e.g. when a client
//! drops the reasoning of the last turn. Global rows are append-only, but the local
//! rings overwrite old tokens, so the cache keeps one copy of them from the end of
//! the last prompt.

use std::path::Path;

use bare_cuda::DeviceBuffer;
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

use super::engine::MuseGlimmerEngine;
pub use super::engine::gate::{LaneEngine, LaneGate, LaneModel, LaneRequest, Turn};
pub use super::engine::lanes::{LanePlan, LaneRounds, MuseLanes, MAX_LANES};
use super::{L, V};
use crate::exec_mode::ExecMode;
use crate::prefix_cache::ssd_cache::{
    checksum, SpillPages, SsdCacheConfig, SsdFingerprint, SsdPrefixTier, SsdRead, SsdStateSource,
};
use crate::prefix_cache::{PrefixLru, PrefixPick, PrefixStore};
use crate::qwen4_cache::checkpoint_fingerprint;
use crate::BareModelEngine;

/// Keep the legacy checkpoint identity verbatim for unedited targets.
pub(super) fn target_checkpoint(checkpoint: [u8; 16], adapter_id: Option<[u8; 32]>) -> [u8; 16] {
    use sha2::{Digest, Sha256};
    let Some(id) = adapter_id else {
        return checkpoint;
    };
    let hash = Sha256::new().chain_update(checkpoint).chain_update(id);
    hash.finalize()[..16].try_into().unwrap()
}

/// Geometry + checkpoint identity folded into every `.bssd` header.
#[derive(Debug, Clone)]
pub struct MuseCacheIdentity {
    pub checkpoint: [u8; 16],
    pub max_seq_len: usize,
    pub local_capacity: usize,
    pub exec_mode: ExecMode,
    pub nvfp4_kv: bool,
    pub drafter: Option<String>,
}

impl MuseCacheIdentity {
    pub fn from_engine(
        dir: &Path,
        engine: &MuseGlimmerEngine,
        exec_mode: ExecMode,
        nvfp4_kv: bool,
        drafter: Option<&Path>,
    ) -> Result<Self, String> {
        let layout = engine.kv_layout();
        let local_capacity = layout.iter().find(|l| !l.global).map_or(0, |l| l.rows);
        let drafter = match drafter {
            Some(path) => {
                let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
                let fp = checkpoint_fingerprint(&canon).unwrap_or([0; 16]);
                Some(format!("{}:{fp:?}", canon.display()))
            }
            None => None,
        };
        Ok(Self {
            checkpoint: target_checkpoint(checkpoint_fingerprint(dir)?, engine.adapter_id()),
            max_seq_len: engine.max_seq_len(),
            local_capacity,
            exec_mode,
            nvfp4_kv,
            drafter,
        })
    }

    pub fn fingerprint(&self) -> SsdFingerprint {
        let mut model = 0xcbf29ce484222325u64;
        for b in self.checkpoint {
            model = (model ^ b as u64).wrapping_mul(0x100000001b3);
        }
        let geometry = checksum(
            format!(
                "muse-glimmer-v2 max_seq={} local_cap={} layers={L}",
                self.max_seq_len, self.local_capacity
            )
            .as_bytes(),
        );
        let quant = checksum(
            format!(
                "mode={:?} nvfp4_kv={} drafter={}",
                self.exec_mode,
                self.nvfp4_kv,
                self.drafter.as_deref().unwrap_or("none")
            )
            .as_bytes(),
        );
        SsdFingerprint { model, geometry, quant }
    }
}

/// One K or V buffer of the target or the drafter.
struct Plane {
    ptr: u64,
    /// `(offset, bytes per row)` of the arrays that make up the plane.
    arrays: Vec<(usize, usize)>,
    rows: usize,
    global: bool,
}

impl Plane {
    /// `(offset, bytes)` regions that hold the state at `pos`.
    fn live(&self, pos: usize) -> impl Iterator<Item = (u64, usize)> + '_ {
        let rows = pos.min(self.rows);
        let regions = self.arrays.iter();
        regions.map(move |&(offset, row)| (offset as u64, row * rows)).filter(|r| r.1 > 0)
    }
    fn bytes(&self) -> usize {
        self.arrays.iter().map(|&(_, row)| row * self.rows).sum()
    }
}

/// Every plane in a fixed order. Planes have the geometry of the current KV format.
fn planes(engine: &MuseGlimmerEngine) -> Vec<Plane> {
    let mut out = Vec::new();
    for l in engine.kv_layout() {
        for ptr in [l.keys, l.values] {
            let (arrays, rows) = (l.parts(1), l.rows);
            out.push(Plane { ptr, arrays, rows, global: l.global });
        }
    }
    if let Some(d) = engine.draft_layout() {
        for (k, v) in d.rings {
            for ptr in [k, v] {
                out.push(Plane { ptr, arrays: vec![(0, d.row_bytes)], rows: d.rows, global: false });
            }
        }
    }
    out
}

/// Compact payload size at `pos`: logits + active KV windows + optional draft rings.
pub fn payload_bytes(engine: &MuseGlimmerEngine, pos: usize) -> usize {
    regions(engine, None, pos).iter().map(|&(_, n)| n).sum()
}

/// Device regions of the state at `pos`, taking the rings from `saved` if given.
fn regions(engine: &MuseGlimmerEngine, saved: Option<&RingCheckpoint>, pos: usize) -> Vec<(u64, usize)> {
    let mut out = vec![(engine.device_logits_ptr(), V * 4)];
    for (i, plane) in planes(engine).iter().enumerate() {
        let base = saved.map_or(0, |s| s.copies[i]);
        let base = if base == 0 { plane.ptr } else { base };
        out.extend(plane.live(pos).map(|(offset, n)| (base + offset, n)));
    }
    out
}

fn text(e: impl ToString) -> String {
    e.to_string()
}

/// Space for a copy of each plane `keep` selects. Other entries are zero.
fn alloc_copies(
    engine: &MuseGlimmerEngine,
    guard: &MemoryGuard,
    keep: impl Fn(&Plane) -> bool,
) -> Result<(UnifiedArena, Vec<u64>), String> {
    engine.ctx().set_current().map_err(text)?;
    let planes = planes(engine);
    let sizes: Vec<_> = planes.iter().map(|p| if keep(p) { p.bytes() } else { 0 }).collect();
    let total: usize = sizes.iter().map(|n| n.next_multiple_of(DEFAULT_ARENA_ALIGN)).sum();
    let mut arena = UnifiedArena::allocate_device(total, guard).map_err(text)?;
    let mut copies = Vec::with_capacity(sizes.len());
    for n in sizes {
        copies.push(if n == 0 {
            0
        } else {
            arena.alloc_aligned(n, DEFAULT_ARENA_ALIGN).map_err(text)?.device_ptr
        });
    }
    Ok((arena, copies))
}

/// The rings as they were after `tokens`.
struct RingCheckpoint {
    _arena: UnifiedArena,
    copies: Vec<u64>,
    tokens: Vec<u32>,
    /// Host logits after `tokens`.
    logits: Vec<f32>,
}

/// The state at the end of the last prompt, for a `.bssd` v2 spill. See
/// [`MusePrefixCache::prompt_boundary`].
pub struct PromptBoundary {
    pub(super) tokens: Vec<u32>,
    pub(super) logits: Vec<f32>,
    /// Device copy of each K and V plane, in the order of `planes`. Zero for global planes,
    /// whose live rows still hold the prompt.
    pub(super) copies: Vec<u64>,
}

impl PromptBoundary {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

impl RingCheckpoint {
    fn copy(&self, engine: &MuseGlimmerEngine, restore: bool) -> Result<(), String> {
        engine.ctx().set_current().map_err(text)?;
        for (plane, &copy) in planes(engine).iter().zip(&self.copies) {
            if copy == 0 {
                continue;
            }
            for (offset, n) in plane.live(self.tokens.len()) {
                let (live, saved) = (plane.ptr + offset, copy + offset);
                let (dst, src) = if restore { (live, saved) } else { (saved, live) };
                bare_cuda::copy_device_async(dst, src, n, engine.stream()).map_err(text)?;
            }
        }
        Ok(())
    }
    /// The live global rows still extend this checkpoint.
    fn valid(&self, engine: &MuseGlimmerEngine) -> bool {
        !self.tokens.is_empty() && engine.resident().starts_with(&self.tokens)
    }
}

/// Live Muse Glimmer conversation as an SSD / checkpoint source.
pub struct MuseSsdSource<'a> {
    engine: &'a mut MuseGlimmerEngine,
    identity: MuseCacheIdentity,
    saved: Option<&'a RingCheckpoint>,
}

impl<'a> MuseSsdSource<'a> {
    /// Settles a speculative tile that is still pending.
    pub fn new(engine: &'a mut MuseGlimmerEngine, identity: MuseCacheIdentity) -> Result<Self, String> {
        engine.ctx().set_current().map_err(text)?;
        engine.flush_pending_settle()?;
        Ok(Self { engine, identity, saved: None })
    }

    fn tokens(&self) -> &[u32] {
        self.saved.map_or(self.engine.resident(), |s| &s.tokens)
    }

    /// Refresh the device logits, then visit every region and its payload offset.
    fn each(&self, mut f: impl FnMut(usize, u64, usize) -> Result<(), String>) -> Result<(), String> {
        self.engine.ctx().set_current().map_err(text)?;
        // Queued work may still write the device logits.
        self.engine.stream().synchronize().map_err(text)?;
        let logits = self.engine.logits();
        // SAFETY: f32 has no padding and the slice covers the same memory.
        let bytes = unsafe { std::slice::from_raw_parts(logits.as_ptr().cast(), logits.len() * 4) };
        bare_cuda::copy_to_device_sync(self.engine.device_logits_ptr(), bytes).map_err(text)?;
        let mut at = 0;
        for (ptr, n) in regions(self.engine, self.saved, self.tokens().len()) {
            f(at, ptr, n)?;
            at += n;
        }
        Ok(())
    }

    /// Store this state in `tier`. The file is written in the background.
    fn enqueue(&self, tier: &mut SsdPrefixTier) -> Result<bool, String> {
        let Some((pos, tokens)) = self.ssd_live() else { return Ok(false) };
        if tier.holds(&tokens) {
            return Ok(false);
        }
        let payload = self.ssd_payload_bytes(pos);
        if tier.needs_direct_spill(pos, payload) {
            tier.finish_spill()?;
            return tier.spill(self);
        }
        tier.wait_for_room(pos, payload);
        let adapter = tier.active_adapter();
        tier.enqueue_spill(&tokens, payload, adapter, |host| {
            self.each(|at, ptr, n| bare_cuda::copy_from_device_sync(&mut host[at..at + n], ptr).map_err(text))
        })
    }
}

impl SsdStateSource for MuseSsdSource<'_> {
    fn ssd_fingerprint(&self) -> SsdFingerprint {
        self.identity.fingerprint()
    }

    fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
        let tokens = self.tokens();
        (!tokens.is_empty()).then(|| (tokens.len(), tokens.to_vec()))
    }

    fn ssd_payload_bytes(&self, pos: usize) -> usize {
        payload_bytes(self.engine, pos)
    }

    fn ssd_gather(&self, dst: u64) -> Result<(), String> {
        self.each(|at, ptr, n| {
            bare_cuda::copy_device_async(dst + at as u64, ptr, n, self.engine.stream()).map_err(text)
        })?;
        self.engine.stream().synchronize().map_err(text)
    }

    fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String> {
        if tokens.len() != pos || pos > self.engine.max_seq_len() {
            return Err(format!("muse ssd_scatter: {} tokens for pos {pos}", tokens.len()));
        }
        self.engine.ctx().set_current().map_err(text)?;
        self.engine.ensure_global_kv_committed(pos)?;
        let mut at = 0u64;
        for (dst, n) in regions(self.engine, None, pos) {
            bare_cuda::copy_device_async(dst, src + at, n, self.engine.stream()).map_err(text)?;
            at += n as u64;
        }
        self.engine.stream().synchronize().map_err(text)?;
        let mut logits = vec![0f32; V];
        // SAFETY: every bit pattern is a valid f32, and the slice covers the vector exactly.
        let host = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr().cast(), V * 4) };
        bare_cuda::copy_from_device_sync(host, self.engine.device_logits_ptr()).map_err(text)?;
        self.engine.restore_host_logits(&logits)?;
        self.engine.set_resident(tokens.to_vec());
        Ok(())
    }
}

/// One stored L1 conversation. Device addresses stay private; swaps copy bytes.
pub struct MuseSnapshot {
    _arena: UnifiedArena,
    copies: Vec<u64>,
    logits: Vec<f32>,
    resident: Vec<u32>,
}

impl MuseSnapshot {
    pub fn pos(&self) -> usize {
        self.resident.len()
    }

    pub fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        crate::engine::compute_prefix_reuse_len(&self.resident, false, self.pos(), prompt, false)
    }
}

fn alloc_snapshot(engine: &MuseGlimmerEngine, guard: &MemoryGuard) -> Result<MuseSnapshot, String> {
    let (arena, copies) = alloc_copies(engine, guard, |_| true)?;
    Ok(MuseSnapshot { _arena: arena, copies, logits: vec![0.; V], resident: Vec::new() })
}

/// Device bytes of one stored slot.
pub fn slot_bytes(engine: &MuseGlimmerEngine) -> usize {
    planes(engine).iter().map(|p| p.bytes().next_multiple_of(DEFAULT_ARENA_ALIGN)).sum()
}

/// Exchange live engine state with a stored slot without moving base pointers.
pub fn swap_state(
    engine: &mut MuseGlimmerEngine,
    snap: &mut MuseSnapshot,
    staging: &DeviceBuffer,
) -> Result<(), String> {
    engine.flush_pending_settle()?;
    engine.ctx().set_current().map_err(text)?;
    let live = planes(engine);
    if live.len() != snap.copies.len() {
        return Err("Muse snapshot layer count mismatch".into());
    }
    let (pos, tmp) = (engine.pos().max(snap.pos()), staging.as_device_ptr());
    // A reset may have released the rows that the stored conversation needs.
    engine.ensure_global_kv_committed(pos)?;
    for (plane, &stored) in live.iter().zip(&snap.copies) {
        for (offset, n) in plane.live(pos) {
            if n > staging.len_bytes() {
                return Err("Muse Glimmer swap staging is too small".into());
            }
            let (a, b) = (plane.ptr + offset, stored + offset);
            for (dst, src) in [(tmp, a), (a, b), (b, tmp)] {
                bare_cuda::copy_device_async(dst, src, n, engine.stream()).map_err(text)?;
            }
        }
    }
    engine.stream().synchronize().map_err(text)?;
    let logits = engine.logits().to_vec();
    engine.restore_host_logits(&std::mem::replace(&mut snap.logits, logits))?;
    let resident = engine.resident().to_vec();
    engine.set_resident(std::mem::replace(&mut snap.resident, resident));
    Ok(())
}

struct MuseStore<'a> {
    engine: &'a mut MuseGlimmerEngine,
    slots: &'a mut [MuseSnapshot],
    staging: &'a DeviceBuffer,
    ssd: Option<&'a mut SsdPrefixTier>,
    /// The only SSD entry that may be restored, as reading one takes long.
    read: Option<SsdRead>,
    identity: MuseCacheIdentity,
}

impl PrefixStore for MuseStore<'_> {
    fn live_reuse(&self, prompt: &[u32], _: bool) -> usize {
        self.engine.prefix_reuse_len(prompt)
    }
    fn live_nonempty(&self) -> bool {
        self.engine.pos() > 0
    }
    fn slot_reuse(&self, i: usize, prompt: &[u32], _: bool) -> usize {
        self.slots[i].prefix_reuse_len(prompt)
    }
    fn swap(&mut self, i: usize) -> Result<(), String> {
        swap_state(self.engine, &mut self.slots[i], self.staging)
    }
    fn reset_live(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
    fn spill_live(&mut self) -> bool {
        let Some(tier) = self.ssd.as_deref_mut() else { return false };
        let stored = MuseSsdSource::new(self.engine, self.identity.clone()).and_then(|src| src.enqueue(tier));
        stored.unwrap_or_else(|e| {
            eprintln!("[muse-prefix-cache] SSD spill failed: {e}");
            false
        })
    }
    fn ssd_reuse(&self, _: &[u32], _: bool) -> usize {
        self.read.as_ref().map_or(0, SsdRead::reuse)
    }
    fn ssd_restore(&mut self, _: &[u32], _: bool) -> Result<usize, String> {
        let (Some(tier), Some(read)) = (self.ssd.as_deref_mut(), self.read.take()) else { return Ok(0) };
        let mut dst = MuseSsdSource::new(self.engine, self.identity.clone())?;
        tier.finish_read(&mut dst, read)
    }
}

/// Snapshots that may wait for the disk: two per turn for two lanes.
const PENDING_SPILLS: usize = 4;

/// Outcome of [`MusePrefixCache::prepare_step`].
pub enum Prepared {
    Ready(PrefixPick),
    /// An SSD entry saves more than anything in memory. Load it and pass it to the next step.
    Read(SsdRead),
}

/// Outcome of [`MusePrefixCache::finish_step`].
pub enum Finished {
    /// Whether the turn is new on SSD.
    Stored(bool),
    /// The snapshots need larger buffers. Fault these in and pass them to the next step.
    Allocate(SpillPages),
}

/// Multi-slot L1 LRU plus optional `.bssd` tier for Muse Glimmer.
///
/// Prompts are compared by token. Callers give image rows IDs derived from the image
/// (see `vision::Patches::cache_ids`), so equal prompts always mean equal hidden states.
pub struct MusePrefixCache {
    enabled: bool,
    lru: PrefixLru,
    slots: Vec<MuseSnapshot>,
    staging: DeviceBuffer,
    ssd: Option<SsdPrefixTier>,
    identity: MuseCacheIdentity,
    rings: Option<RingCheckpoint>,
    guard: MemoryGuard,
}

impl MusePrefixCache {
    /// `total` counts the live conversation; zero disables reuse.
    pub fn new(
        total: usize,
        engine: &MuseGlimmerEngine,
        guard: &MemoryGuard,
        identity: MuseCacheIdentity,
        ssd: Option<SsdCacheConfig>,
    ) -> Result<Self, String> {
        engine.ctx().set_current().map_err(text)?;
        let lru = PrefixLru::new(total);
        let mut slots = Vec::with_capacity(lru.stored_slots());
        for _ in 0..lru.stored_slots() {
            slots.push(alloc_snapshot(engine, guard)?);
        }
        // Nothing is swapped without stored slots.
        let largest = planes(engine).iter().map(Plane::bytes).max().unwrap_or(0);
        let staging = if slots.is_empty() { 16 } else { largest.max(16) };
        let staging = DeviceBuffer::alloc(staging).map_err(text)?;
        let ssd = match ssd.filter(|_| total > 0) {
            Some(cfg) => {
                let mut tier = SsdPrefixTier::open(cfg, identity.fingerprint())?;
                tier.set_max_pending(PENDING_SPILLS);
                Some(tier)
            }
            None => None,
        };
        Ok(Self {
            enabled: total > 0,
            lru,
            slots,
            staging,
            ssd,
            identity,
            rings: None,
            guard: guard.clone(),
        })
    }

    pub fn stored_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn ssd_tier(&self) -> Option<&SsdPrefixTier> {
        self.ssd.as_ref()
    }

    pub fn identity(&self) -> &MuseCacheIdentity {
        &self.identity
    }

    /// Exchange the SSD tier, so that the caches of several lanes can take turns with one.
    pub fn swap_ssd(&mut self, ssd: &mut Option<SsdPrefixTier>) {
        std::mem::swap(&mut self.ssd, ssd);
    }

    /// Longest common prefix of `prompt` and a stored conversation.
    pub fn stored_prefix(&self, prompt: &[u32]) -> usize {
        let shared = |s: &MuseSnapshot| s.resident.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        self.slots.iter().map(shared).max().unwrap_or(0)
    }

    /// Make the live state the longest usable prefix of `prompt`. At least one prompt token
    /// always remains to run, which yields the logits for the first new token.
    pub fn prepare(&mut self, engine: &mut MuseGlimmerEngine, prompt: &[u32]) -> Result<PrefixPick, String> {
        let mut read = None;
        loop {
            match self.prepare_step(engine, prompt, read.take())? {
                Prepared::Ready(pick) => return Ok(pick),
                Prepared::Read(mut next) => {
                    next.load()?;
                    read = Some(next);
                }
            }
        }
    }

    /// `prepare` without disk reads, so that other lanes can go on during those. Changes
    /// nothing if it returns `Prepared::Read`. `read` is the loaded result of the last step.
    pub fn prepare_step(
        &mut self,
        engine: &mut MuseGlimmerEngine,
        prompt: &[u32],
        mut read: Option<SsdRead>,
    ) -> Result<Prepared, String> {
        engine.ctx().set_current().map_err(text)?;
        engine.flush_pending_settle()?;
        if self.enabled {
            let live = engine.prefix_reuse_len(prompt);
            let stored = self.slots.iter().map(|s| s.prefix_reuse_len(prompt)).max().unwrap_or(0);
            let mut disk = 0;
            if let Some(tier) = self.ssd.as_mut() {
                tier.poll_spill();
                if let Some(unusable) = read.take_if(|r| r.reuse() == 0) {
                    tier.release_read(unusable);
                }
                disk = tier.best_reuse(prompt, false).max(read.as_ref().map_or(0, SsdRead::reuse));
            }
            let cut = self.rewind_len(engine, prompt).filter(|c| c.0 > disk.max(stored));
            let memory = cut.map_or(live.max(stored), |c| c.0);
            if let Some(tier) = self.ssd.as_mut() {
                // Also finds a pending write, but only if nothing else is as good.
                let known = memory.max(read.as_ref().map_or(0, SsdRead::reuse));
                if let Some(better) = tier.pin_best(prompt, known) {
                    if let Some(read) = read {
                        tier.release_read(read);
                    }
                    return Ok(Prepared::Read(better));
                }
                if let Some(useless) = read.take_if(|r| r.reuse() <= memory) {
                    tier.release_read(useless);
                }
            }
            if let Some((len, restore)) = cut {
                if let (true, Some(saved)) = (restore, &self.rings) {
                    saved.copy(engine, true)?;
                }
                engine.set_resident(prompt[..len].to_vec());
            }
        }
        let mut store = MuseStore {
            engine,
            slots: &mut self.slots,
            staging: &self.staging,
            ssd: self.ssd.as_mut(),
            read,
            identity: self.identity.clone(),
        };
        self.lru.prepare(&mut store, prompt, false).map(Prepared::Ready)
    }

    /// Where the live conversation can be cut back to continue as `prompt`, and whether that
    /// takes the saved rings.
    fn rewind_len(&self, engine: &MuseGlimmerEngine, prompt: &[u32]) -> Option<(usize, bool)> {
        let resident = engine.resident();
        let same = resident.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let shared = same.min(prompt.len().saturating_sub(1));
        if shared == 0 || shared == resident.len() {
            return None;
        }
        let saved = self.rings.as_ref().filter(|s| s.valid(engine));
        let turn = saved.map_or(0, |s| s.tokens.len());
        let (len, restore) = if shared >= engine.first_rewind(engine.pos()) {
            (shared, false)
        } else if saved.is_some() && shared >= engine.first_rewind(turn) {
            (shared.min(turn), true)
        } else {
            return None;
        };
        // A prompt that only shares an earlier prefix is another conversation: move the live
        // one into a slot rather than cutting it short.
        let other = !self.slots.is_empty() && len + REWIND_MARGIN < turn;
        (!other && len > 0).then_some((len, restore))
    }

    /// Remember the rings at the end of a prompt, before generation overwrites them.
    pub fn checkpoint_prompt(&mut self, engine: &mut MuseGlimmerEngine) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        engine.ctx().set_current().map_err(text)?;
        engine.flush_pending_settle()?;
        if self.rings.is_none() {
            let (arena, copies) = alloc_copies(engine, &self.guard, |p| !p.global)?;
            self.rings = Some(RingCheckpoint { _arena: arena, copies, tokens: Vec::new(), logits: Vec::new() });
        }
        let Some(rings) = self.rings.as_mut() else { return Ok(()) };
        rings.tokens = engine.resident().to_vec();
        // The prompt's prefill has just read them.
        rings.logits.clear();
        rings.logits.extend_from_slice(engine.logits());
        rings.copy(engine, false)
    }

    /// The state that `checkpoint_prompt` saved, if the live conversation has grown beyond it
    /// but still starts with it. The addresses in it stay valid until this cache is dropped,
    /// their contents until the next `checkpoint_prompt`.
    pub fn prompt_boundary(&self, engine: &MuseGlimmerEngine) -> Option<PromptBoundary> {
        let saved = self.rings.as_ref()?;
        (saved.valid(engine) && saved.tokens.len() < engine.pos()).then(|| PromptBoundary {
            tokens: saved.tokens.clone(),
            logits: saved.logits.clone(),
            copies: saved.copies.clone(),
        })
    }

    /// Store the finished turn on SSD. With `reasoning`, also store the state before the
    /// reply: the next prompt need not repeat the reasoning.
    pub fn finish_turn(&mut self, engine: &mut MuseGlimmerEngine, reasoning: bool) -> Result<bool, String> {
        let Some(tier) = self.ssd.as_mut() else { return Ok(false) };
        let mut src = MuseSsdSource::new(engine, self.identity.clone())?;
        let mut stored = false;
        if let Some(saved) = self.rings.as_ref().filter(|s| reasoning && s.valid(src.engine)) {
            src.saved = Some(saved);
            stored |= src.enqueue(tier)?;
            src.saved = None;
        }
        stored |= src.enqueue(tier)?;
        Ok(stored)
    }

    /// `finish_turn` that asks for host memory instead of faulting it in, which can take
    /// longer than the copies. `pages` is the result of the last step.
    pub fn finish_step(
        &mut self,
        engine: &mut MuseGlimmerEngine,
        reasoning: bool,
        pages: Option<SpillPages>,
    ) -> Result<Finished, String> {
        if let Some(tier) = self.ssd.as_mut() {
            if let Some(pages) = pages {
                tier.give_pages(pages);
            } else {
                let turn = self.rings.as_ref().filter(|s| reasoning && s.valid(engine)).map(|s| &s.tokens[..]);
                let mut states: Vec<_> = turn.into_iter().chain([engine.resident()]).collect();
                states.dedup();
                states.retain(|tokens| !tokens.is_empty() && !tier.holds(tokens));
                let sizes: Vec<_> = states.iter().map(|t| (t.len(), payload_bytes(engine, t.len()))).collect();
                if let Some(pages) = tier.take_pages(&sizes) {
                    return Ok(Finished::Allocate(pages));
                }
            }
        }
        self.finish_turn(engine, reasoning).map(Finished::Stored)
    }

    pub fn spill_live(&mut self, engine: &mut MuseGlimmerEngine) -> Result<bool, String> {
        let Some(tier) = self.ssd.as_mut() else { return Ok(false) };
        engine.ctx().set_current().map_err(text)?;
        tier.finish_spill()?;
        tier.spill(&MuseSsdSource::new(engine, self.identity.clone())?)
    }

    pub fn restore_ssd(&mut self, engine: &mut MuseGlimmerEngine, prompt: &[u32]) -> Result<usize, String> {
        let Some(tier) = self.ssd.as_mut() else { return Ok(0) };
        engine.ctx().set_current().map_err(text)?;
        tier.finish_spill()?;
        let mut dst = MuseSsdSource::new(engine, self.identity.clone())?;
        tier.restore(&mut dst, prompt, false)
    }
}

/// Tokens of the generation header that a client may render differently.
const REWIND_MARGIN: usize = 8;

/// Checkpoint helpers for serve/chat: prompt end, and the token before `to=self`.
pub fn checkpoint_boundaries(ids: &[u32], decode: impl Fn(&[u32]) -> String) -> (Option<usize>, Option<usize>) {
    (
        super::protocol::prompt_end_checkpoint(ids),
        super::protocol::reasoning_block_start(ids, decode),
    )
}
