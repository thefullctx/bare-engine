//! NVMe SSD tier below the GPU prefix-cache slots.
//!
//! A conversation evicted from the last GPU slot is written to disk; a later prompt that
//! strictly extends it (same rule as the GPU slots) restores it instead of re-prefilling.
//! Synchronous transfers go through one `RegisteredStagingBuffer`: on GB10 its host pages and its
//! device pointer alias the same unified LPDDR5X, so a spill is device copies into the
//! staging pointer followed by a file write of the very same bytes, and a restore is a
//! file read followed by device copies straight out of the staging pointer (no separate
//! host-to-device transfer).
//!
//! File layout (little endian), page aligned so it can use O_DIRECT:
//!
//! ```text
//! [0, H)      header: magic "BARESSD1", version, header_len, fingerprint (model,
//!             geometry, quant), pos, n_tokens, payload_bytes, payload checksum,
//!             token checksum, header checksum, then the token ids; zero padded to H
//!             (a multiple of 4096)
//! [H, H + P)  payload: the state regions in the engine's canonical order, zero padded
//!             to a multiple of 4096
//! ```
//!
//! LoRA adapters: bytes `[88, 96)` of the fixed header were always zero in v0.5. An entry
//! produced under a non-base LoRA adapter stores the marker `ADP1` at `[88, 92)`, a 32-bit
//! checksum of its 16-byte adapter fingerprint at `[92, 96)`, and the fingerprint itself
//! right after the token ids (the header block grows by 16 bytes before page alignment).
//! Its on-disk `quant` fingerprint is additionally mixed with the adapter so that v0.5
//! readers see it as a foreign model and never restore it as base state. Every v0.5 file
//! therefore decodes as `BASE_ADAPTER_FP` unchanged, and base / adapter entries for the
//! same tokens coexist in one directory (the adapter is folded into the file name too).
//!
//! Entries whose header, fingerprint, length or checksums do not match are ignored and
//! deleted (at startup and when a restore detects them). Disk usage is capped by evicting
//! the least recently used entries.

pub mod crc;
pub mod lock;
pub mod page_state;
pub mod format;
pub mod index;
pub mod direct_io;
pub mod inspect_v2;
pub mod v2_store;
pub mod sampler_bridge;
#[cfg(test)]
mod v2_tests;

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use bare_cuda::ffi::memory::{RegisteredStagingBuffer, STAGING_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

use crate::lora::{AdapterFingerprint, BASE_ADAPTER_FP};

const MAGIC: &[u8; 8] = b"BARESSD1";
const VERSION: u32 = 1;
/// Fixed header fields before the token ids.
const FIXED_HEADER: usize = 96;
const FILE_EXT: &str = "bssd";
const DEFAULT_GB: f64 = 32.0;
/// Marker at header bytes `[88, 92)` of entries produced under a non-base LoRA adapter.
const ADAPTER_MARKER: &[u8; 4] = b"ADP1";
const ADAPTER_BYTES: usize = 16;

/// Value folded into the on-disk `quant` fingerprint and the file-name prefix of an
/// adapter entry (0 for the base model, so v0.5 entries are unchanged).
fn adapter_mix(adapter: &AdapterFingerprint) -> u64 {
    if *adapter == BASE_ADAPTER_FP {
        0
    } else {
        checksum(adapter) | 1
    }
}

/// Bytes of the page-aligned header block for `n_tokens` tokens under `adapter`.
fn header_block_bytes(n_tokens: usize, adapter: &AdapterFingerprint) -> usize {
    let extra = if *adapter == BASE_ADAPTER_FP { 0 } else { ADAPTER_BYTES };
    align_up(FIXED_HEADER + 4 * n_tokens + extra, STAGING_ALIGN)
}

/// Lowercase 32-hex-character form of an adapter fingerprint (all zeros = base model).
pub fn adapter_fingerprint_hex(adapter: &AdapterFingerprint) -> String {
    adapter.iter().map(|b| format!("{b:02x}")).collect()
}

/// Where and how much: `BARE_SSD_CACHE_DIR` / `BARE_SSD_CACHE_GB` (default 32 GiB).
#[derive(Debug, Clone, PartialEq)]
pub struct SsdCacheConfig {
    pub dir: PathBuf,
    pub max_bytes: u64,
}

impl SsdCacheConfig {
    pub fn new(dir: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self { dir: dir.into(), max_bytes }
    }

    /// `Some` when `BARE_SSD_CACHE_DIR` is set (and non-empty).
    pub fn from_env() -> Option<Self> {
        let dir = std::env::var("BARE_SSD_CACHE_DIR").ok().filter(|d| !d.trim().is_empty())?;
        let gb = std::env::var("BARE_SSD_CACHE_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|g| *g > 0.0);
        let max_bytes = (gb.unwrap_or(DEFAULT_GB) * (1u64 << 30) as f64) as u64;
        Some(Self { dir: PathBuf::from(dir), max_bytes })
    }
}

/// Identity of the state an entry holds. `model`: weights / config identity; `geometry`:
/// the state layout (region sizes per position); `quant`: numerics that produced the
/// state (dense / prefill kernel modes). Any mismatch makes an entry unusable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SsdFingerprint {
    pub model: u64,
    pub geometry: u64,
    pub quant: u64,
}

/// The live conversation state an SSD tier spills and restores. Regions are device
/// address ranges in a fixed canonical order for a given `pos`.
pub trait SsdStateSource {
    fn ssd_fingerprint(&self) -> SsdFingerprint;
    /// Committed positions and token history of the live conversation, or `None` when it
    /// cannot be stored (empty, multimodal, or inconsistent).
    fn ssd_live(&self) -> Option<(usize, Vec<u32>)>;
    /// Total payload bytes of a state with `pos` committed positions.
    fn ssd_payload_bytes(&self, pos: usize) -> usize;
    /// Copies the live state (for its current position) into `dst` (device address,
    /// `ssd_payload_bytes(pos)` bytes) and waits for completion.
    fn ssd_gather(&self, dst: u64) -> Result<(), String>;
    /// Replaces the live state with the payload at `src` (device address) for `pos`
    /// committed positions and `tokens`, and waits for completion.
    fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String>;
}

#[derive(Debug, Clone)]
struct Entry {
    path: PathBuf,
    file_bytes: u64,
    header_bytes: usize,
    payload_bytes: u64,
    payload_sum: u64,
    pos: usize,
    tokens: Vec<u32>,
    last_used: u64,
    adapter_fp: AdapterFingerprint,
    /// Shared with every `SsdRead` of this entry, which keeps it from being evicted.
    pin: Arc<()>,
}

/// Counters for logging and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SsdStats {
    pub spills: u64,
    pub restores: u64,
    pub evictions: u64,
    pub rejected: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub last_spill_ms: f64,
    pub last_restore_ms: f64,
    pub direct_io: bool,
}

/// Largest snapshot that is written in the background.
const MAX_SPILL_BYTES: usize = 2 << 30;
/// Most idle write buffers a tier keeps.
const MAX_SPARES: usize = 2;
/// Payload checksum, direct I/O, time since the capture and the buffer.
type SpillResult = Result<(u64, bool, Duration, Vec<u8>), String>;

/// A captured snapshot that a background thread writes. Threads write in queue order.
struct PendingSpill {
    entry: Entry,
    /// Evicted before it was written. The spill that needs the space unlinks the file.
    dropped: bool,
    /// Set once the thread is done, whether it succeeded or not.
    ended: Arc<OnceLock<()>>,
    thread: JoinHandle<SpillResult>,
}

/// Sets the flag when dropped, so that a panic cannot leave anyone waiting.
struct SetOnDrop(Arc<OnceLock<()>>);

impl Drop for SetOnDrop {
    fn drop(&mut self) {
        let _ = self.0.set(());
    }
}

/// Host pages for the next spills, to be faulted in without holding up the engine.
pub struct SpillPages(Vec<(Vec<u8>, usize)>);

impl SpillPages {
    /// Grow the buffers to the sizes asked for, unless memory is short.
    pub fn fault_in(&mut self) {
        for (buffer, bytes) in &mut self.0 {
            // Some slack, as conversations grow by a little every turn.
            let bytes = bytes.next_multiple_of(32 << 20);
            let growth = bytes.saturating_sub(buffer.len());
            if growth == 0 || MemoryGuard::new(Default::default()).check_headroom(growth as u64).is_err() {
                continue;
            }
            *buffer = Vec::new();
            if buffer.try_reserve_exact(bytes).is_ok() {
                buffer.resize(bytes, 0);
            }
        }
    }
}

/// An entry to restore. It stays on disk until this is dropped, so `load` needs no access
/// to the tier.
pub struct SsdRead {
    entry: Entry,
    fp: SsdFingerprint,
    reuse: usize,
    /// The write to wait for if the entry was still pending.
    ended: Option<Arc<OnceLock<()>>>,
    staging: Option<RegisteredStagingBuffer>,
    valid: bool,
    elapsed: Duration,
}

impl SsdRead {
    /// Prompt tokens that the entry saves, or 0 if `load` found it unusable.
    pub fn reuse(&self) -> usize {
        if self.valid { self.reuse } else { 0 }
    }

    /// Read the file into host memory and check it. Needs a current CUDA context, but does
    /// no device work.
    pub fn load(&mut self) -> Result<(), String> {
        let start = Instant::now();
        self.wait_written();
        let bytes = self.entry.file_bytes as usize;
        if self.staging.as_ref().is_none_or(|s| s.len() < bytes) {
            self.staging = None; // release before allocating the larger one
            // Registering memory is slow while the GPU is busy, so leave room for the next turns.
            let bytes = bytes.next_multiple_of(64 << 20);
            self.staging = Some(RegisteredStagingBuffer::new(bytes).map_err(|e| e.to_string())?);
        }
        let buf = self.staging.as_mut().unwrap().as_mut_slice();
        self.valid = self.entry.read(self.fp, &mut buf[..bytes]);
        self.elapsed = start.elapsed();
        Ok(())
    }

    fn wait_written(&mut self) {
        if let Some(ended) = self.ended.take() {
            ended.wait();
        }
    }
}

/// LRU-capped directory of spilled conversation states for one fingerprint.
pub struct SsdPrefixTier {
    cfg: SsdCacheConfig,
    fp: SsdFingerprint,
    entries: Vec<Entry>,
    clock: u64,
    staging: Option<RegisteredStagingBuffer>,
    // Retain a lazily acquired primary context until after staging is dropped.
    worker_context: Option<bare_cuda::CudaContext>,
    /// Background writes, oldest first.
    pending: Vec<PendingSpill>,
    max_pending: usize,
    /// Owned host pages recycled between spills so a large checkpoint never pays a
    /// synchronous zero-fill of its multi-GB payload on the request path.
    spares: Vec<Vec<u8>>,
    #[cfg(test)]
    before_publish: Option<std::sync::mpsc::SyncSender<()>>,
    stats: SsdStats,
    active_adapter_fp: AdapterFingerprint,
    active_adapter_tag: Option<String>,
}

impl SsdPrefixTier {
    /// Opens (creating) `cfg.dir`, indexes the entries matching `fp` and deletes the ones
    /// with a bad header, length or checksum; entries of other fingerprints are left
    /// alone (another model may own them) but do not count toward this tier's budget.
    /// Entries of every LoRA adapter of this model are indexed and share the budget;
    /// lookups only see the active adapter's entries (base by default).
    pub fn open(cfg: SsdCacheConfig, fp: SsdFingerprint) -> Result<Self, String> {
        fs::create_dir_all(&cfg.dir).map_err(|e| format!("ssd cache dir {}: {e}", cfg.dir.display()))?;
        let mut found: Vec<(SystemTime, Entry)> = Vec::new();
        let mut rejected = 0u64;
        for de in fs::read_dir(&cfg.dir).map_err(|e| e.to_string())?.flatten() {
            let path = de.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.ends_with(".tmp") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXT) {
                continue;
            }
            match read_header(&path) {
                Ok((efp, entry)) if efp == fp => {
                    let mtime = de.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
                    found.push((mtime, entry));
                }
                Ok(_) => {}
                Err(_) => {
                    rejected += 1;
                    let _ = fs::remove_file(&path);
                }
            }
        }
        found.sort_by_key(|(t, _)| *t);
        let mut entries = Vec::with_capacity(found.len());
        for (i, (_, mut e)) in found.into_iter().enumerate() {
            e.last_used = i as u64 + 1;
            entries.push(e);
        }
        let clock = entries.len() as u64;
        let mut tier = Self {
            cfg,
            fp,
            entries,
            clock,
            staging: None,
            worker_context: None,
            pending: Vec::new(),
            max_pending: 1,
            spares: Vec::new(),
            #[cfg(test)]
            before_publish: None,
            stats: SsdStats { rejected, ..Default::default() },
            active_adapter_fp: BASE_ADAPTER_FP,
            active_adapter_tag: None,
        };
        let mut paths = Vec::new();
        tier.evict_over_budget(0, &mut paths);
        for path in paths {
            let _ = fs::remove_file(path);
        }
        Ok(tier)
    }

    pub fn config(&self) -> &SsdCacheConfig {
        &self.cfg
    }

    pub(crate) fn fingerprint(&self) -> SsdFingerprint {
        self.fp
    }

    pub fn stats(&self) -> SsdStats {
        self.stats
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Let up to `n` spills wait for the disk. Each owns a host copy of its snapshot. The
    /// default is one.
    pub(crate) fn set_max_pending(&mut self, n: usize) {
        self.max_pending = n.max(1);
    }

    /// Bytes on disk held by this tier's entries, without pending spills.
    pub fn used_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.file_bytes).sum()
    }

    /// Scopes subsequent `.bssd` lookups and spills to the active LoRA adapter fingerprint.
    pub fn set_active_adapter(&mut self, fp: AdapterFingerprint, tag: Option<&str>) {
        self.active_adapter_fp = fp;
        self.active_adapter_tag = tag.map(str::to_owned);
    }

    pub fn active_adapter(&self) -> AdapterFingerprint {
        self.active_adapter_fp
    }

    /// Operator-facing name of the active adapter (`None` for base or when untagged).
    pub fn active_adapter_tag(&self) -> Option<&str> {
        self.active_adapter_tag.as_deref()
    }

    /// Token histories of the active adapter's stored entries, least recently used first.
    pub fn entry_tokens(&self) -> Vec<Vec<u32>> {
        let mut v: Vec<&Entry> = self.entries.iter().filter(|e| e.adapter_fp == self.active_adapter_fp).collect();
        v.sort_by_key(|e| e.last_used);
        v.into_iter().map(|e| e.tokens.clone()).collect()
    }

    /// Whether the active adapter's state after `tokens` is stored or about to be.
    pub(crate) fn holds(&self, tokens: &[u32]) -> bool {
        let pending = self.pending.iter().filter(|p| !p.dropped).map(|p| &p.entry);
        self.entries.iter().chain(pending).any(|e| e.adapter_fp == self.active_adapter_fp && e.tokens == tokens)
    }

    /// Adapter fingerprints of every indexed entry (all adapters), least recently used first.
    pub fn entry_adapter_fingerprints(&self) -> Vec<AdapterFingerprint> {
        let mut v: Vec<&Entry> = self.entries.iter().collect();
        v.sort_by_key(|e| e.last_used);
        v.into_iter().map(|e| e.adapter_fp).collect()
    }

    /// Prompt tokens the best stored entry of the active adapter could skip (0 if none).
    pub fn best_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        self.best_reuse_for_adapter(self.active_adapter_fp, prompt, has_visual)
    }

    /// Prompt tokens the best stored entry of `adapter` could skip (0 if none).
    pub fn best_reuse_for_adapter(&self, adapter: AdapterFingerprint, prompt: &[u32], has_visual: bool) -> usize {
        self.best_for(adapter, prompt, has_visual).map_or(0, |(_, r)| r)
    }

    fn best(&self, prompt: &[u32], has_visual: bool) -> Option<(usize, usize)> {
        self.best_for(self.active_adapter_fp, prompt, has_visual)
    }

    fn best_for(&self, adapter: AdapterFingerprint, prompt: &[u32], has_visual: bool) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.adapter_fp != adapter {
                continue;
            }
            let r = crate::engine::compute_prefix_reuse_len(&e.tokens, false, e.pos, prompt, has_visual);
            let better = match best {
                None => r > 0,
                Some((bi, br)) => r > br || (r == br && e.last_used > self.entries[bi].last_used),
            };
            if better {
                best = Some((i, r));
            }
        }
        best
    }

    /// The pending spill that saves most of `prompt`, and how many tokens.
    fn best_pending(&self, prompt: &[u32]) -> Option<(usize, usize)> {
        let reuse = |p: &PendingSpill| {
            if p.dropped || p.entry.adapter_fp != self.active_adapter_fp {
                return 0;
            }
            crate::engine::compute_prefix_reuse_len(&p.entry.tokens, false, p.entry.pos, prompt, false)
        };
        let all = self.pending.iter().enumerate().map(|(i, p)| (i, reuse(p)));
        all.filter(|p| p.1 > 0).max_by_key(|p| p.1)
    }

    /// Pin the entry that saves most of `prompt`, if that is more than `above` tokens.
    /// Includes spills that are not on disk yet.
    pub(crate) fn pin_best(&mut self, prompt: &[u32], above: usize) -> Option<SsdRead> {
        let stored = self.best(prompt, false).map(|(i, reuse)| (&self.entries[i], reuse, None));
        let pending = self.best_pending(prompt).map(|(i, reuse)| {
            let p = &self.pending[i];
            (&p.entry, reuse, Some(p.ended.clone()))
        });
        // The last maximum wins, so an entry on disk goes before an equal one in the queue.
        let best = pending.into_iter().chain(stored).max_by_key(|c| c.1);
        let (entry, reuse, ended) = best.filter(|c| c.1 > above)?;
        let entry = entry.clone();
        Some(SsdRead {
            entry,
            fp: self.fp,
            reuse,
            ended,
            staging: self.staging.take(),
            valid: false,
            elapsed: Duration::ZERO,
        })
    }

    /// Replace the live state of `dst` with a loaded entry. Returns the prompt tokens it
    /// saves, or 0 with the live state untouched if it does not fit `dst`.
    pub(crate) fn finish_read(&mut self, dst: &mut dyn SsdStateSource, mut read: SsdRead) -> Result<usize, String> {
        let start = Instant::now();
        read.valid &= dst.ssd_payload_bytes(read.entry.pos) as u64 == read.entry.payload_bytes;
        let Some(staging) = read.staging.as_ref().filter(|_| read.valid) else {
            self.release_read(read);
            return Ok(0);
        };
        let src = staging.device_ptr() + read.entry.header_bytes as u64;
        let restored = dst.ssd_scatter(src, read.entry.pos, &read.entry.tokens);
        if restored.is_ok() {
            self.record_restore(&read.entry, read.elapsed + start.elapsed());
        }
        let reuse = read.reuse;
        self.release_read(read);
        restored.map(|()| reuse)
    }

    /// Take back the memory of a loaded entry, and delete the entry if it is unusable.
    pub(crate) fn release_read(&mut self, mut read: SsdRead) {
        if let Some(staging) = read.staging.take() {
            if self.staging.as_ref().is_none_or(|s| s.len() < staging.len()) {
                self.staging = Some(staging);
            }
        }
        if read.valid {
            return;
        }
        if let Some(i) = self.entries.iter().position(|e| e.path == read.entry.path) {
            self.stats.rejected += 1;
            self.drop_entry(i);
        } else if let Some(p) = self.pending.iter_mut().find(|p| p.entry.path == read.entry.path) {
            p.dropped = true;
        }
    }

    fn staging(&mut self, bytes: usize) -> Result<&mut RegisteredStagingBuffer, String> {
        // The driver binding is thread-local. Model scatter/gather runs too
        // late to bind it for cuMemHostRegister, and a reused buffer still
        // needs it for copies. Preserve the engine's binding when present.
        if bare_cuda::current_context_raw()
            .map_err(|e| e.to_string())?
            .is_null()
        {
            if let Some(ctx) = &self.worker_context {
                ctx.set_current().map_err(|e| e.to_string())?;
            } else {
                // GB10 has one visible device. Do not guess on a multi-GPU host.
                if bare_cuda::CudaDevice::count().map_err(|e| e.to_string())? != 1 {
                    return Err(
                        "SSD staging requires a current CUDA context on multi-GPU hosts".into(),
                    );
                }
                let device = bare_cuda::CudaDevice::get(0).map_err(|e| e.to_string())?;
                self.worker_context =
                    Some(bare_cuda::CudaContext::primary(&device).map_err(|e| e.to_string())?);
            }
        }
        if self.staging.as_ref().is_none_or(|s| s.len() < bytes) {
            self.staging = None; // release before allocating the larger one
            self.staging = Some(RegisteredStagingBuffer::new(bytes).map_err(|e| e.to_string())?);
        }
        Ok(self.staging.as_mut().unwrap())
    }

    fn staging_growth(&self, bytes: usize) -> usize {
        // A larger transfer releases the existing buffer before allocating its replacement.
        bytes.saturating_sub(self.staging.as_ref().map_or(0, RegisteredStagingBuffer::len))
    }

    fn spill_file_size(
        &self,
        tokens: usize,
        payload: usize,
        adapter: AdapterFingerprint,
    ) -> Option<(usize, usize)> {
        let header = header_block_bytes(tokens, &adapter);
        let file_bytes = header + align_up(payload, STAGING_ALIGN);
        (tokens > 0 && file_bytes as u64 <= self.cfg.max_bytes).then_some((header, file_bytes))
    }

    /// Total owned host storage, including alignment slack and the token copy.
    pub(crate) fn spill_memory(&self, tokens: usize, payload: usize, adapter: AdapterFingerprint) -> Option<usize> {
        if self.pending.len() >= self.max_pending {
            return None;
        }
        self.queued_bytes(tokens, payload, adapter)
    }

    /// `spill_memory` once the queue has room. `None` if the snapshot can never be queued.
    fn queued_bytes(&self, tokens: usize, payload: usize, adapter: AdapterFingerprint) -> Option<usize> {
        if payload > MAX_SPILL_BYTES || tokens > MAX_SPILL_BYTES / 4 {
            return None;
        }
        let (_, bytes) = self.spill_file_size(tokens, payload, adapter)?;
        let total = bytes + STAGING_ALIGN - 1 + tokens * size_of::<u32>();
        (total <= MAX_SPILL_BYTES).then_some(total)
    }

    /// Whether a snapshot fits the disk but not the queue, so that only `spill` can store it.
    pub(crate) fn needs_direct_spill(&self, tokens: usize, payload: usize) -> bool {
        let adapter = self.active_adapter_fp;
        self.spill_file_size(tokens, payload, adapter).is_some()
            && self.queued_bytes(tokens, payload, adapter).is_none()
    }

    /// Wait until the queue has room, and until writes return their buffers if there is no
    /// memory for another one.
    pub(crate) fn wait_for_room(&mut self, tokens: usize, payload: usize) {
        self.poll_spill();
        while self.pending.len() >= self.max_pending {
            log_spill_error(self.finish_oldest());
        }
        let bytes = self.queued_bytes(tokens, payload, self.active_adapter_fp).unwrap_or(0);
        while !self.pending.is_empty()
            && self.spares.iter().all(|s| s.len() < bytes)
            && MemoryGuard::new(Default::default()).check_headroom(bytes as u64).is_err()
        {
            log_spill_error(self.finish_oldest());
        }
    }

    /// The idle buffers if they are too small for spills of these `(tokens, payload)` sizes.
    /// Fault them in and pass them to `give_pages`.
    pub(crate) fn take_pages(&mut self, spills: &[(usize, usize)]) -> Option<SpillPages> {
        self.poll_spill();
        let adapter = self.active_adapter_fp;
        let mut sizes: Vec<usize> =
            spills.iter().filter_map(|&(tokens, payload)| self.queued_bytes(tokens, payload, adapter)).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        self.spares.sort_unstable_by_key(|s| std::cmp::Reverse(s.len()));
        if sizes.iter().enumerate().all(|(i, &n)| self.spares.get(i).is_some_and(|s| s.len() >= n)) {
            return None;
        }
        let mut spares = std::mem::take(&mut self.spares).into_iter();
        let pages = sizes.into_iter().map(|n| (spares.next().unwrap_or_default(), n)).collect();
        self.spares = spares.collect();
        Some(SpillPages(pages))
    }

    pub(crate) fn give_pages(&mut self, pages: SpillPages) {
        self.spares.extend(pages.0.into_iter().map(|p| p.0).filter(|b| !b.is_empty()));
    }

    /// The smallest idle buffer of at least `bytes`, else the largest one.
    fn take_spare(&mut self, bytes: usize) -> Vec<u8> {
        let fit = |s: &Vec<u8>| if s.len() >= bytes { (0, s.len()) } else { (1, usize::MAX - s.len()) };
        let best = (0..self.spares.len()).min_by_key(|&i| fit(&self.spares[i]));
        best.map_or_else(Vec::new, |i| self.spares.swap_remove(i))
    }

    /// Capture directly into owned host pages. Only the capture callback can touch
    /// device state. The worker owns immutable history and never locks the engine.
    pub(crate) fn enqueue_spill(
        &mut self,
        tokens: &[u32],
        payload: usize,
        adapter: AdapterFingerprint,
        capture: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<bool, String> {
        self.poll_spill();
        if self.spill_memory(tokens.len(), payload, adapter).is_none() || !self.can_make_room(tokens, payload, adapter) {
            return Ok(false);
        }
        let start = Instant::now();
        let header = header_block_bytes(tokens.len(), &adapter);
        let len = header + align_up(payload, STAGING_ALIGN);
        // Reuse the pages returned by the previous writer. A fresh buffer is zeroed once;
        // every later spill only overwrites its payload and alignment tail. This removes
        // the synchronous multi-GB `resize(..., 0)` from the request path.
        let mut storage = self.take_spare(len + STAGING_ALIGN - 1);
        if storage.len() < len + STAGING_ALIGN - 1 {
            if storage.try_reserve_exact(len + STAGING_ALIGN - 1 - storage.len()).is_err() {
                self.spares.push(storage);
                return Ok(false);
            }
            storage.resize(len + STAGING_ALIGN - 1, 0);
        }
        let offset = storage.as_ptr().align_offset(STAGING_ALIGN);
        // `capture` fills every payload byte on success and `write_header` clears the
        // entire header block, so only the alignment padding tail needs zeroing now.
        storage[offset + header + payload..offset + len].fill(0);
        if let Err(error) = capture(&mut storage[offset + header..offset + header + payload]) {
            self.spares.push(storage);
            return Err(error);
        }

        let entry = self.new_entry(tokens.to_vec(), adapter, header, payload);
        let evicted = self.make_room(&entry);
        let fp = self.fp;
        #[cfg(test)]
        let pause = self.before_publish.take();
        let previous = self.pending.last().map(|p| p.ended.clone());
        let ended = Arc::new(OnceLock::new());
        let guard = SetOnDrop(ended.clone());
        // Its own pin: a write does not keep the entry from being evicted.
        let mut written = Entry { pin: Arc::default(), ..entry.clone() };
        let thread = std::thread::Builder::new().name("bssd".into()).spawn(move || {
            let _guard = guard;
            // One write at a time. `evicted` may contain the file of an earlier one.
            if let Some(previous) = previous {
                previous.wait();
            }
            for path in evicted {
                let _ = fs::remove_file(path);
            }
            let bytes = &mut storage[offset..offset + len];
            written.payload_sum = checksum(&bytes[header..header + payload]);
            written.encode_header(bytes, fp);
            #[cfg(test)]
            if let Some(sender) = pause {
                let _ = sender.send(());
            }
            let direct = publish(&written.path, bytes)?;
            Ok((written.payload_sum, direct, start.elapsed(), storage))
        }).map_err(|e| e.to_string())?;
        self.pending.push(PendingSpill { entry, dropped: false, ended, thread });
        Ok(true)
    }

    /// Index the spills that are on disk by now. Never waits for I/O.
    pub(crate) fn poll_spill(&mut self) {
        while self.pending.first().is_some_and(|p| p.thread.is_finished()) {
            log_spill_error(self.finish_oldest());
        }
    }

    /// Wait for all pending spills. Returns the first error.
    pub(crate) fn finish_spill(&mut self) -> Result<(), String> {
        let mut result = Ok(());
        while !self.pending.is_empty() {
            result = result.and(self.finish_oldest());
        }
        result
    }

    fn finish_oldest(&mut self) -> Result<(), String> {
        let PendingSpill { mut entry, dropped, thread, .. } = self.pending.remove(0);
        let (sum, direct, elapsed, storage) = thread.join().map_err(|_| "SSD writer panicked")??;
        entry.payload_sum = sum;
        // Hand the initialized pages back to the next spills. Only keep the largest
        // buffers seen so a smaller checkpoint does not pin an oversized allocation.
        self.spares.push(storage);
        while self.spares.len() > self.max_pending.min(MAX_SPARES) {
            let smallest = (0..self.spares.len()).min_by_key(|&i| self.spares[i].len()).unwrap();
            self.spares.swap_remove(smallest);
        }
        let path = dropped.then(|| entry.path.clone());
        self.record_spill(entry, direct, elapsed);
        if let Some(path) = path {
            self.entries.pop();
            let _ = fs::remove_file(path);
        }
        Ok(())
    }

    /// Reused tokens and additional registered memory for the best disk hit.
    pub(crate) fn restore_staging_growth(&self, prompt: &[u32], has_visual: bool) -> Option<(usize, usize)> {
        let (index, rows) = self.best(prompt, has_visual)?;
        Some((rows, self.staging_growth(self.entries[index].file_bytes as usize)))
    }

    /// Writes the live conversation of `src` to disk under the active adapter (replacing
    /// an entry of that adapter with the same token history). Returns `Ok(false)` when
    /// there is nothing storable or it does not fit the budget.
    pub fn spill(&mut self, src: &dyn SsdStateSource) -> Result<bool, String> {
        self.spill_for_adapter(src, self.active_adapter_fp)
    }

    /// Like `spill`, but tags the entry with `adapter`: the adapter the live state was
    /// actually computed under, which may differ from the active one while switching.
    pub fn spill_for_adapter(&mut self, src: &dyn SsdStateSource, adapter: AdapterFingerprint) -> Result<bool, String> {
        let t0 = Instant::now();
        let Some((pos, tokens)) = src.ssd_live() else { return Ok(false) };
        if pos == 0 || tokens.len() != pos {
            return Ok(false);
        }
        let payload = src.ssd_payload_bytes(pos);
        let Some((header, file_bytes)) = self.spill_file_size(tokens.len(), payload, adapter)
        else {
            return Ok(false);
        };
        self.poll_spill();
        if !self.pending.is_empty() || !self.can_make_room(&tokens, payload, adapter) {
            return Ok(false);
        }
        let mut entry = self.new_entry(tokens, adapter, header, payload);
        let fp = self.fp;
        let buf = self.staging(file_bytes)?;
        src.ssd_gather(buf.device_ptr() + header as u64)?;
        let bytes = buf.as_mut_slice();
        bytes[header + payload..file_bytes].fill(0);
        entry.payload_sum = checksum(&bytes[header..header + payload]);
        entry.encode_header(bytes, fp);
        for path in self.make_room(&entry) {
            let _ = fs::remove_file(path);
        }
        let data = &self.staging.as_ref().unwrap().as_slice()[..file_bytes];
        let direct = publish(&entry.path, data)?;
        self.record_spill(entry, direct, t0.elapsed());
        Ok(true)
    }

    fn new_entry(&self, tokens: Vec<u32>, adapter: AdapterFingerprint, header: usize, payload: usize) -> Entry {
        let pos = tokens.len();
        let name = format!(
            "{:016x}-{:08x}-{}.{FILE_EXT}",
            checksum_u32s(&tokens) ^ adapter_mix(&adapter),
            pos,
            unique_suffix()
        );
        Entry {
            path: self.cfg.dir.join(name),
            file_bytes: (header + align_up(payload, STAGING_ALIGN)) as u64,
            header_bytes: header,
            payload_bytes: payload as u64,
            payload_sum: 0,
            pos,
            tokens,
            last_used: 0,
            adapter_fp: adapter,
            pin: Arc::default(),
        }
    }

    /// Whether `make_room` can stay within the budget without touching an entry that is
    /// being read. Pins are only added through `&mut self`, so the answer remains true.
    fn can_make_room(&self, tokens: &[u32], payload: usize, adapter: AdapterFingerprint) -> bool {
        let Some((_, need)) = self.spill_file_size(tokens.len(), payload, adapter) else { return false };
        let pending = self.pending.iter().filter(|p| !p.dropped).map(|p| &p.entry);
        let mut pinned = self.entries.iter().chain(pending).filter(|e| e.pinned());
        let kept = pinned.try_fold(0, |sum, e| {
            (e.adapter_fp != adapter || e.tokens != tokens).then_some(sum + e.file_bytes)
        });
        kept.is_some_and(|kept| kept + need as u64 <= self.cfg.max_bytes)
    }

    // Remove victims from the index immediately. Unlink on the writing thread.
    fn make_room(&mut self, incoming: &Entry) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        let same = |e: &Entry| e.adapter_fp == incoming.adapter_fp && e.tokens == incoming.tokens;
        if let Some(i) = self.entries.iter().position(same) {
            paths.push(self.entries.swap_remove(i).path);
        }
        for p in self.pending.iter_mut().filter(|p| !p.dropped && same(&p.entry)) {
            p.dropped = true;
            paths.push(p.entry.path.clone());
        }
        self.evict_over_budget(incoming.file_bytes, &mut paths);
        paths
    }

    fn record_spill(&mut self, mut entry: Entry, direct: bool, elapsed: Duration) {
        self.clock += 1;
        entry.last_used = self.clock;
        self.stats.spills += 1;
        self.stats.bytes_written += entry.file_bytes;
        self.stats.direct_io = direct;
        self.stats.last_spill_ms = elapsed.as_secs_f64() * 1e3;
        self.entries.push(entry);
    }

    /// Restores the active adapter's best entry for `prompt` into `dst`'s live state. Returns the reusable
    /// prompt length (0 when nothing matched or the entry was corrupt, in which case it is
    /// deleted and the live state is left untouched).
    pub fn restore(&mut self, dst: &mut dyn SsdStateSource, prompt: &[u32], has_visual: bool) -> Result<usize, String> {
        let t0 = Instant::now();
        let Some((i, reuse)) = self.best(prompt, has_visual) else { return Ok(0) };
        let e = self.entries[i].clone();
        if dst.ssd_payload_bytes(e.pos) as u64 != e.payload_bytes {
            self.drop_entry(i);
            return Ok(0);
        }
        let fp = self.fp;
        let buf = self.staging(e.file_bytes as usize)?;
        let dev = buf.device_ptr();
        let bytes = buf.as_mut_slice();
        let ok = e.read(fp, &mut bytes[..e.file_bytes as usize]);
        if !ok {
            self.stats.rejected += 1;
            self.drop_entry(i);
            return Ok(0);
        }
        dst.ssd_scatter(dev + e.header_bytes as u64, e.pos, &e.tokens)?;
        self.record_restore(&e, t0.elapsed());
        Ok(reuse)
    }

    fn record_restore(&mut self, entry: &Entry, elapsed: Duration) {
        self.clock += 1;
        if let Some(e) = self.entries.iter_mut().find(|e| e.path == entry.path) {
            e.last_used = self.clock;
        }
        let _ = File::options().write(true).open(&entry.path).and_then(|f| f.set_modified(SystemTime::now()));
        self.stats.restores += 1;
        self.stats.bytes_read += entry.file_bytes;
        self.stats.last_restore_ms = elapsed.as_secs_f64() * 1e3;
    }

    fn drop_entry(&mut self, i: usize) {
        let e = self.entries.swap_remove(i);
        let _ = fs::remove_file(&e.path);
    }

    /// Evicts least recently used entries until `need` more bytes fit the cap next to all
    /// pending spills. Pending ones are the newest, so they go last. Skips pinned entries.
    fn evict_over_budget(&mut self, need: u64, paths: &mut Vec<PathBuf>) {
        while self.used_bytes() + self.pending_bytes() + need > self.cfg.max_bytes {
            let unpinned = (0..self.entries.len()).filter(|&i| !self.entries[i].pinned());
            if let Some(lru) = unpinned.min_by_key(|&i| self.entries[i].last_used) {
                paths.push(self.entries.swap_remove(lru).path);
            } else if let Some(p) = self.pending.iter_mut().find(|p| !p.dropped && !p.entry.pinned()) {
                p.dropped = true;
                paths.push(p.entry.path.clone());
            } else {
                break;
            }
            self.stats.evictions += 1;
        }
    }

    /// Disk space that pending spills will take.
    fn pending_bytes(&self) -> u64 {
        self.pending.iter().filter(|p| !p.dropped).map(|p| p.entry.file_bytes).sum()
    }
}

fn log_spill_error(result: Result<(), String>) {
    if let Err(error) = result {
        eprintln!("SSD spill failed: {error}");
    }
}

impl Drop for SsdPrefixTier {
    fn drop(&mut self) {
        while !self.pending.is_empty() {
            log_spill_error(self.finish_oldest());
        }
    }
}

impl Entry {
    fn pinned(&self) -> bool {
        Arc::strong_count(&self.pin) > 1
    }

    /// Fill `buf` with the file. Returns whether it holds this entry and is intact.
    fn read(&self, fp: SsdFingerprint, buf: &mut [u8]) -> bool {
        if read_file(&self.path, buf).is_err() {
            return false;
        }
        let (header, payload) = buf.split_at(self.header_bytes);
        parse_header(header).is_some_and(|(hfp, adapter, h)| {
            hfp == fp
                && adapter == self.adapter_fp
                && h.pos == self.pos
                && h.tokens == self.tokens
                && h.payload_bytes == self.payload_bytes
                && checksum(&payload[..self.payload_bytes as usize]) == h.payload_sum
        })
    }

    fn encode_header(&self, bytes: &mut [u8], fp: SsdFingerprint) {
        write_header(&mut bytes[..self.header_bytes], fp, &self.adapter_fp, self.pos,
                     &self.tokens, self.payload_bytes, self.payload_sum);
    }
}

fn publish(path: &Path, bytes: &[u8]) -> Result<bool, String> {
    let tmp = path.with_extension("bssd.tmp");
    let result = write_file(&tmp, bytes).and_then(|direct| {
        fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(direct)
    });
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

fn unique_suffix() -> String {
    let ns = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{:x}{:x}", std::process::id(), ns & 0xFFFF_FFFF_FFFF)
}

/// Fast 64-bit checksum (4 independent multiply-rotate lanes over 32-byte blocks).
///
/// The arithmetic is intentionally identical to the original lane loop: the four lanes
/// stay unrolled so `.bssd` payload sums remain bit-for-bit compatible with every file
/// already on disk.
#[inline]
pub fn checksum(data: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    let mut a0 = P1 ^ data.len() as u64;
    let mut a1 = P2;
    let mut a2 = P1.rotate_left(17);
    let mut a3 = P2.rotate_left(31);
    let (chunks, remainder) = data.as_chunks::<32>();
    for c in chunks {
        let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        a0 = (a0 ^ w0.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        a1 = (a1 ^ w1.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
        a2 = (a2 ^ w2.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
        a3 = (a3 ^ w3.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    }
    let mut h = a0.rotate_left(1) ^ a1.rotate_left(7) ^ a2.rotate_left(12) ^ a3.rotate_left(18);
    for &b in remainder {
        h = (h ^ b as u64).wrapping_mul(P1).rotate_left(11);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^ (h >> 29)
}

/// Original lane-loop form, kept only so tests can prove the optimized `checksum`
/// returns the exact same bits for every input length and alignment.
#[cfg(test)]
fn checksum_reference(data: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    let mut acc = [P1 ^ data.len() as u64, P2, P1.rotate_left(17), P2.rotate_left(31)];
    let (chunks, remainder) = data.as_chunks::<32>();
    for c in chunks {
        for (l, a) in acc.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[8 * l..8 * l + 8].try_into().unwrap());
            *a = (*a ^ w.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        }
    }
    let mut h = acc[0].rotate_left(1) ^ acc[1].rotate_left(7) ^ acc[2].rotate_left(12) ^ acc[3].rotate_left(18);
    for &b in remainder {
        h = (h ^ b as u64).wrapping_mul(P1).rotate_left(11);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^ (h >> 29)
}

fn checksum_u32s(v: &[u32]) -> u64 {
    let bytes: Vec<u8> = v.iter().flat_map(|t| t.to_le_bytes()).collect();
    checksum(&bytes)
}

struct Header {
    pos: usize,
    tokens: Vec<u32>,
    payload_bytes: u64,
    payload_sum: u64,
}

fn write_header(
    h: &mut [u8],
    fp: SsdFingerprint,
    adapter: &AdapterFingerprint,
    pos: usize,
    tokens: &[u32],
    payload_bytes: u64,
    payload_sum: u64,
) {
    h.fill(0);
    let header_len = FIXED_HEADER + 4 * tokens.len();
    h[0..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&(header_len as u32).to_le_bytes());
    h[16..24].copy_from_slice(&fp.model.to_le_bytes());
    h[24..32].copy_from_slice(&fp.geometry.to_le_bytes());
    h[32..40].copy_from_slice(&(fp.quant ^ adapter_mix(adapter)).to_le_bytes());
    h[40..48].copy_from_slice(&(pos as u64).to_le_bytes());
    h[48..56].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
    h[56..64].copy_from_slice(&payload_bytes.to_le_bytes());
    h[64..72].copy_from_slice(&payload_sum.to_le_bytes());
    for (i, t) in tokens.iter().enumerate() {
        h[FIXED_HEADER + 4 * i..FIXED_HEADER + 4 * i + 4].copy_from_slice(&t.to_le_bytes());
    }
    let tok_sum = checksum(&h[FIXED_HEADER..header_len]);
    h[72..80].copy_from_slice(&tok_sum.to_le_bytes());
    let hdr_sum = checksum(&h[0..80]);
    h[80..88].copy_from_slice(&hdr_sum.to_le_bytes());
    if *adapter != BASE_ADAPTER_FP {
        h[88..92].copy_from_slice(ADAPTER_MARKER);
        h[92..96].copy_from_slice(&(checksum(adapter) as u32).to_le_bytes());
        h[header_len..header_len + ADAPTER_BYTES].copy_from_slice(adapter);
    }
}

fn rd64(h: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(h[o..o + 8].try_into().unwrap())
}

/// Parses a header block into (model fingerprint, adapter fingerprint, header); `None` on
/// any inconsistency.
fn parse_header(h: &[u8]) -> Option<(SsdFingerprint, AdapterFingerprint, Header)> {
    if h.len() < FIXED_HEADER || &h[0..8] != MAGIC {
        return None;
    }
    if u32::from_le_bytes(h[8..12].try_into().unwrap()) != VERSION {
        return None;
    }
    if checksum(&h[0..80]) != rd64(h, 80) {
        return None;
    }
    let header_len = u32::from_le_bytes(h[12..16].try_into().unwrap()) as usize;
    let n_tokens = rd64(h, 48) as usize;
    if header_len != FIXED_HEADER + 4 * n_tokens || header_len > h.len() {
        return None;
    }
    if checksum(&h[FIXED_HEADER..header_len]) != rd64(h, 72) {
        return None;
    }
    let adapter = if &h[88..92] == ADAPTER_MARKER {
        if header_len + ADAPTER_BYTES > h.len() {
            return None;
        }
        let adapter: AdapterFingerprint = h[header_len..header_len + ADAPTER_BYTES].try_into().unwrap();
        if adapter == BASE_ADAPTER_FP || u32::from_le_bytes(h[92..96].try_into().unwrap()) != checksum(&adapter) as u32 {
            return None;
        }
        adapter
    } else if h[88..96].iter().any(|&b| b != 0) {
        return None;
    } else {
        BASE_ADAPTER_FP
    };
    let fp = SsdFingerprint { model: rd64(h, 16), geometry: rd64(h, 24), quant: rd64(h, 32) ^ adapter_mix(&adapter) };
    let tokens = (0..n_tokens)
        .map(|i| u32::from_le_bytes(h[FIXED_HEADER + 4 * i..FIXED_HEADER + 4 * i + 4].try_into().unwrap()))
        .collect();
    Some((fp, adapter, Header { pos: rd64(h, 40) as usize, tokens, payload_bytes: rd64(h, 56), payload_sum: rd64(h, 64) }))
}

/// Reads and validates an entry's header and file length (payload checked on restore).
fn read_header(path: &Path) -> Result<(SsdFingerprint, Entry), String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let file_bytes = f.metadata().map_err(|e| e.to_string())?.len();
    let mut first = vec![0u8; FIXED_HEADER.min(file_bytes as usize)];
    f.read_exact(&mut first).map_err(|e| e.to_string())?;
    if first.len() < FIXED_HEADER || &first[0..8] != MAGIC {
        return Err(String::from("bad magic"));
    }
    let header_len = u32::from_le_bytes(first[12..16].try_into().unwrap()) as usize;
    let extra = if &first[88..92] == ADAPTER_MARKER { ADAPTER_BYTES } else { 0 };
    let header = align_up(header_len.max(FIXED_HEADER) + extra, STAGING_ALIGN);
    if header as u64 > file_bytes {
        return Err(String::from("truncated header"));
    }
    let mut h = vec![0u8; header];
    h[..FIXED_HEADER].copy_from_slice(&first);
    f.read_exact(&mut h[FIXED_HEADER..]).map_err(|e| e.to_string())?;
    let (fp, adapter_fp, hd) = parse_header(&h).ok_or("bad header")?;
    if hd.tokens.len() != hd.pos || file_bytes != (header + align_up(hd.payload_bytes as usize, STAGING_ALIGN)) as u64 {
        return Err(String::from("length mismatch"));
    }
    Ok((
        fp,
        Entry {
            path: path.to_path_buf(),
            file_bytes,
            header_bytes: header,
            payload_bytes: hd.payload_bytes,
            payload_sum: hd.payload_sum,
            pos: hd.pos,
            tokens: hd.tokens,
            last_used: 0,
            adapter_fp,
            pin: Arc::default(),
        },
    ))
}

/// Header metadata of one `.bssd` file, validated without reading its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsdEntryHeader {
    pub fingerprint: SsdFingerprint,
    pub pos: usize,
    pub n_tokens: u32,
    pub payload_bytes: u64,
    pub file_bytes: u64,
}

/// Validates a `.bssd` file's `BARESSD1` v1 header and returns its fingerprint metadata.
/// Only the header is read; the payload is checked when the engine restores an entry.
pub fn inspect_entry(path: &Path) -> Result<SsdEntryHeader, String> {
    let (fingerprint, entry) = read_header(path)?;
    Ok(SsdEntryHeader {
        fingerprint,
        pos: entry.pos,
        n_tokens: entry.tokens.len() as u32,
        payload_bytes: entry.payload_bytes,
        file_bytes: entry.file_bytes,
    })
}

/// LoRA adapter fingerprint a valid `.bssd` entry was produced under (`BASE_ADAPTER_FP`
/// for base-model and all v0.5 entries).
pub fn inspect_entry_adapter(path: &Path) -> Result<AdapterFingerprint, String> {
    read_header(path).map(|(_, e)| e.adapter_fp)
}

/// True when `path` is a structurally valid `.bssd` entry (header checksums and length).
pub fn is_valid_entry(path: &Path) -> bool {
    inspect_entry(path).is_ok()
}

/// Stable 32-hex-character operator-facing id for a fingerprint.
///
/// The full fingerprint is 3 x `u64`; the id folds it into 128 bits so it is easy to copy
/// into `bare cache prune --keep-fingerprint`. Equality of ids is what prune compares.
pub fn fingerprint_hex(fp: SsdFingerprint) -> String {
    let lo = fp.model
        ^ fp.quant.rotate_left(32)
        ^ fp.geometry.rotate_left(17)
        ^ fp.model.wrapping_mul(0x9E37_79B1_85EB_CA87);
    let hi = fp.geometry
        ^ fp.model.rotate_left(23)
        ^ fp.quant.rotate_left(41)
        ^ fp.quant.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    format!("{hi:016x}{lo:016x}")
}

/// Normalizes a `--keep-fingerprint` argument to its canonical lowercase 32-hex form.
pub fn normalize_fingerprint_hex(hex: &str) -> Result<String, String> {
    let trimmed = hex.trim();
    if trimmed.len() != 32 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "fingerprint must be 32 hexadecimal characters, got {trimmed:?}"
        ));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Aggregate cache usage for one fingerprint (for `bare cache status`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsdFingerprintUsage {
    pub fingerprint: SsdFingerprint,
    pub hex: String,
    pub entries: u64,
    pub bytes: u64,
    pub tokens: u64,
}

/// Best-effort per-fingerprint usage report over the valid `.bssd` entries in `dir`.
/// Missing directories yield an empty report. Non-`.bssd` files are never touched.
pub fn fingerprint_usage(dir: &Path) -> Result<Vec<SsdFingerprintUsage>, String> {
    let mut usage: Vec<SsdFingerprintUsage> = Vec::new();
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(usage),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    for de in entries.flatten() {
        let path = de.path();
        if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXT) {
            continue;
        }
        if !de.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let Ok(header) = inspect_entry(&path) else {
            continue;
        };
        let hex = fingerprint_hex(header.fingerprint);
        match usage.iter_mut().find(|u| u.hex == hex) {
            Some(u) => {
                u.entries += 1;
                u.bytes += header.file_bytes;
                u.tokens += header.n_tokens as u64;
            }
            None => usage.push(SsdFingerprintUsage {
                fingerprint: header.fingerprint,
                hex,
                entries: 1,
                bytes: header.file_bytes,
                tokens: header.n_tokens as u64,
            }),
        }
    }
    usage.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.hex.cmp(&b.hex)));
    Ok(usage)
}

/// What `prune` removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SsdPruneReport {
    pub removed_invalid: u64,
    pub removed_foreign: u64,
    pub valid_kept: u64,
    pub bytes_freed: u64,
}

/// Removes corrupt/invalid `.bssd` entries from `dir`, and (when `keep_hex` is set) every
/// valid entry whose fingerprint id differs. Non-`.bssd` files and `.bssd.tmp` scratch
/// files are never touched.
pub fn prune_dir(dir: &Path, keep_hex: Option<&str>) -> Result<SsdPruneReport, String> {
    let keep = keep_hex.map(normalize_fingerprint_hex).transpose()?;
    let mut report = SsdPruneReport::default();
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for de in entries.flatten() {
        let path = de.path();
        if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXT) {
            continue;
        }
        if !de.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let remove = |report: &mut SsdPruneReport, file_bytes: u64| -> Result<(), String> {
            fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            report.bytes_freed += file_bytes;
            Ok(())
        };
        let file_bytes = de.metadata().map(|m| m.len()).unwrap_or(0);
        match inspect_entry(&path) {
            Err(_) => {
                remove(&mut report, file_bytes)?;
                report.removed_invalid += 1;
            }
            Ok(header) => {
                let foreign = keep
                    .as_ref()
                    .is_some_and(|keep| fingerprint_hex(header.fingerprint) != *keep);
                if foreign {
                    remove(&mut report, file_bytes)?;
                    report.removed_foreign += 1;
                } else {
                    report.valid_kept += 1;
                }
            }
        }
    }
    Ok(report)
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o200000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const O_DIRECT: i32 = 0o40000;

/// Opens with O_DIRECT where the platform and filesystem allow it.
fn open_direct(path: &Path, write: bool) -> Option<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut o = OpenOptions::new();
        if write {
            o.write(true).create(true).truncate(true);
        } else {
            o.read(true);
        }
        o.custom_flags(O_DIRECT).open(path).ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (path, write);
        None
    }
}

/// Writes `data` (page aligned, page-multiple length) to `path`; O_DIRECT when supported,
/// buffered otherwise. Returns whether O_DIRECT was used.
fn write_file(path: &Path, data: &[u8]) -> Result<bool, String> {
    if let Some(mut f) = open_direct(path, true) {
        if f.write_all(data).is_ok() {
            return Ok(true);
        }
    }
    let mut f = OpenOptions::new().write(true).create(true).truncate(true).open(path).map_err(|e| e.to_string())?;
    f.write_all(data).map_err(|e| e.to_string())?;
    Ok(false)
}

/// Fills `buf` (page aligned, page-multiple length) with the file's bytes.
fn read_file(path: &Path, buf: &mut [u8]) -> Result<(), String> {
    if let Some(mut f) = open_direct(path, false) {
        if f.read_exact(buf).is_ok() {
            return Ok(());
        }
    }
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    f.read_exact(buf).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host-memory "engine": its state is a byte vector moved through the staging
    /// buffer's device address with driver copies, like a real engine's device copies.
    struct FakeSource {
        pos: usize,
        tokens: Vec<u32>,
        state: Vec<u8>,
        fp: SsdFingerprint,
        row: usize,
    }

    impl FakeSource {
        fn new(tokens: Vec<u32>, row: usize) -> Self {
            let pos = tokens.len();
            let state: Vec<u8> = (0..pos * row).map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[1] ^ tokens[i / row] as u8).collect();
            Self { pos, tokens, state, fp: SsdFingerprint { model: 1, geometry: row as u64, quant: 7 }, row }
        }
    }

    impl SsdStateSource for FakeSource {
        fn ssd_fingerprint(&self) -> SsdFingerprint {
            self.fp
        }
        fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
            (self.pos > 0).then(|| (self.pos, self.tokens.clone()))
        }
        fn ssd_payload_bytes(&self, pos: usize) -> usize {
            pos * self.row
        }
        fn ssd_gather(&self, dst: u64) -> Result<(), String> {
            bare_cuda::copy_to_device_sync(dst, &self.state).map_err(|e| e.to_string())
        }
        fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String> {
            self.state = vec![0; pos * self.row];
            bare_cuda::copy_from_device_sync(&mut self.state, src).map_err(|e| e.to_string())?;
            self.pos = pos;
            self.tokens = tokens.to_vec();
            Ok(())
        }
    }

    fn cuda() -> Option<bare_cuda::CudaContext> {
        let dev = bare_cuda::CudaDevice::get(0).ok()?;
        let ctx = bare_cuda::CudaContext::primary(&dev).ok()?;
        ctx.set_current().ok()?;
        Some(ctx)
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bare-ssd-test-{tag}-{}", unique_suffix()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn spill_preflight_rejects_an_entry_larger_than_the_disk_cap() {
        let dir = tmpdir("spill-preflight");
        let src = FakeSource::new(vec![1], 4096);
        let tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, 8192), src.fp).unwrap();
        assert_eq!(tier.spill_memory(1, 4096, BASE_ADAPTER_FP), Some(8192 + STAGING_ALIGN - 1 + 4));
        assert_eq!(tier.spill_memory(1, 4097, BASE_ADAPTER_FP), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn in_flight_lookup_misses_and_shutdown_publishes_exact_bytes() {
        let dir = tmpdir("in-flight");
        let src = FakeSource::new(vec![10, 11, 12], 1517);
        let cfg = SsdCacheConfig::new(&dir, u64::MAX);
        let mut tier = SsdPrefixTier::open(cfg.clone(), src.fp).unwrap();
        let (pause, resume) = std::sync::mpsc::sync_channel(0);
        tier.before_publish = Some(pause);
        assert!(!tier.enqueue_spill(&src.tokens, MAX_SPILL_BYTES, BASE_ADAPTER_FP, |_| panic!("over cap")).unwrap());
        assert!(tier.enqueue_spill(&src.tokens, src.state.len(), BASE_ADAPTER_FP, |bytes| {
            bytes.copy_from_slice(&src.state);
            Ok(())
        }).unwrap());
        let prompt = [10, 11, 12, 13];
        let mut dst = FakeSource::new(vec![99], src.row);
        let original = dst.state.clone();
        tier.poll_spill();
        assert_eq!(tier.restore(&mut dst, &prompt, false).unwrap(), 0);
        assert_eq!(dst.state, original);
        assert!(!tier.enqueue_spill(&[1], 128, BASE_ADAPTER_FP, |_| panic!("busy")).unwrap());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        resume.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        drop(tier);

        let reopened = SsdPrefixTier::open(cfg, src.fp).unwrap();
        assert_eq!(reopened.best_reuse(&prompt, false), src.pos);
        let entry = &reopened.entries[0];
        let bytes = fs::read(&entry.path).unwrap();
        assert_eq!(&bytes[entry.header_bytes..entry.header_bytes + src.state.len()], &src.state);
        assert_eq!(entry.payload_sum, checksum(&src.state));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_publish_removes_temp_file_and_releases_slot() {
        let dir = tmpdir("publish-error");
        let src = FakeSource::new(vec![1], 8);
        let mut tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, 8192), src.fp).unwrap();
        let blocked = dir.join("existing.bssd");
        fs::create_dir(&blocked).unwrap();
        assert!(publish(&blocked, &[0; 4096]).is_err());
        assert!(!blocked.with_extension("bssd.tmp").exists());
        fs::remove_dir_all(&dir).unwrap();
        assert!(tier.enqueue_spill(&[1], 8, BASE_ADAPTER_FP, |_| Ok(())).unwrap());
        assert!(tier.finish_spill().is_err());
        assert!(tier.is_empty());
        fs::create_dir(&dir).unwrap();
        assert!(tier.enqueue_spill(&[1], 8, BASE_ADAPTER_FP, |_| Ok(())).unwrap());
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while tier.is_empty() {
            assert!(Instant::now() < deadline, "completed spill never became visible");
            std::thread::yield_now();
            tier.poll_spill();
        }
        assert_eq!(tier.best_reuse(&[1, 2], false), 1);
        assert_eq!(tier.stats().spills, 1);
        fs::remove_dir_all(dir).unwrap();
    }

    /// The writer hands its pages back so the next spill never re-zeroes a multi-GB
    /// payload. Verify both the recycling and that the second file is still exact.
    #[test]
    fn spill_storage_is_recycled_between_writes() {
        let dir = tmpdir("recycle");
        let src = FakeSource::new(vec![1], 8);
        let mut tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, 8192), src.fp).unwrap();
        assert!(tier.spares.is_empty());
        assert!(tier.enqueue_spill(&[1], 8, BASE_ADAPTER_FP, |_| Ok(())).unwrap());
        assert!(tier.finish_spill().is_ok());
        let recycled = tier.spares[0].as_ptr();
        let want_len = header_block_bytes(1, &BASE_ADAPTER_FP) + 8 + STAGING_ALIGN - 1;
        assert!(tier.spares[0].len() >= want_len);
        assert!(tier.enqueue_spill(&[2], 8, BASE_ADAPTER_FP, |_| Ok(())).unwrap());
        // The recycled buffer was taken by the second spill, not reallocated.
        assert!(tier.spares.is_empty());
        assert!(tier.finish_spill().is_ok());
        assert_eq!(tier.spares[0].as_ptr(), recycled);
        for entry in &tier.entries {
            let bytes = fs::read(&entry.path).unwrap();
            assert_eq!(bytes.len(), entry.file_bytes as usize);
            assert_eq!(entry.payload_sum, checksum(&bytes[entry.header_bytes..entry.header_bytes + 8]));
            let tail = &bytes[entry.header_bytes + 8..];
            assert!(tail.iter().all(|&b| b == 0), "alignment tail must stay zeroed");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    const ROW: usize = 1000;
    /// File size of `queue` below: one header page and one payload page.
    const FILE: u64 = 2 * STAGING_ALIGN as u64;

    fn queue(tier: &mut SsdPrefixTier, tokens: &[u32]) -> bool {
        let fill = |bytes: &mut [u8]| {
            bytes.fill(tokens[0] as u8);
            Ok(())
        };
        tier.enqueue_spill(tokens, ROW, BASE_ADAPTER_FP, fill).unwrap()
    }

    fn queued_tier(dir: &Path, files: u64) -> SsdPrefixTier {
        let fp = SsdFingerprint { model: 1, geometry: 2, quant: 3 };
        let mut tier = SsdPrefixTier::open(SsdCacheConfig::new(dir, files * FILE), fp).unwrap();
        tier.set_max_pending(4);
        tier
    }

    /// Stop the next spill before it writes its file. It goes on after one `recv`.
    fn hold(tier: &mut SsdPrefixTier) -> std::sync::mpsc::Receiver<()> {
        let (pause, resume) = std::sync::mpsc::sync_channel(0);
        tier.before_publish = Some(pause);
        resume
    }

    fn files(dir: &Path) -> usize {
        fs::read_dir(dir).unwrap().count()
    }

    /// Would hang if a spill waited for the one before it.
    #[test]
    fn queued_spills_do_not_wait_and_drop_writes_all_of_them() {
        let dir = tmpdir("queue");
        let mut tier = queued_tier(&dir, 100);
        let resume = hold(&mut tier);
        for tokens in [[1, 1], [2, 2], [3, 3], [4, 4]] {
            assert!(!tier.holds(&tokens));
            assert!(queue(&mut tier, &tokens));
            assert!(tier.holds(&tokens));
        }
        assert!(!queue(&mut tier, &[5]), "the queue is bounded");
        tier.poll_spill();
        assert_eq!((tier.pending.len(), tier.len(), files(&dir)), (4, 0, 0));
        assert_eq!((tier.pending_bytes(), tier.used_bytes()), (4 * FILE, 0));
        assert_eq!(tier.best_pending(&[3, 3, 9]), Some((2, 2)));
        assert_eq!(tier.best_reuse(&[3, 3, 9], false), 0);
        resume.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(tier);

        let tier = queued_tier(&dir, 100);
        assert_eq!((tier.len(), tier.used_bytes(), files(&dir)), (4, 4 * FILE, 4));
        for e in &tier.entries {
            let mut bytes = AlignedBytes::new(e.file_bytes as usize);
            assert!(e.read(tier.fp, bytes.get()));
            assert!(bytes.get()[e.header_bytes..][..ROW].iter().all(|&b| b == e.tokens[0] as u8));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// Page-aligned memory for `read_file`.
    struct AlignedBytes(Vec<u8>, usize);
    impl AlignedBytes {
        fn new(len: usize) -> Self {
            Self(vec![0; len + STAGING_ALIGN], len)
        }
        fn get(&mut self) -> &mut [u8] {
            let at = self.0.as_ptr().align_offset(STAGING_ALIGN);
            &mut self.0[at..at + self.1]
        }
    }

    #[test]
    fn pending_spills_count_toward_the_disk_budget() {
        let dir = tmpdir("budget");
        let mut tier = queued_tier(&dir, 2);
        assert!(queue(&mut tier, &[1]) && queue(&mut tier, &[2]));
        tier.finish_spill().unwrap();
        let resume = hold(&mut tier);
        // Each new one takes the place of the oldest one, first of those on disk.
        assert!(queue(&mut tier, &[3]));
        assert_eq!((tier.entry_tokens(), tier.pending_bytes()), (vec![vec![2]], FILE));
        assert!(queue(&mut tier, &[4]));
        assert_eq!((tier.len(), tier.pending_bytes()), (0, 2 * FILE));
        // Then those in the queue.
        assert!(queue(&mut tier, &[5]));
        assert_eq!((tier.pending_bytes(), tier.holds(&[3]), tier.holds(&[4])), (2 * FILE, false, true));
        assert_eq!(tier.stats().evictions, 3);
        // A repeated history replaces the pending one.
        assert!(queue(&mut tier, &[4]));
        assert_eq!((tier.pending_bytes(), tier.stats().evictions), (2 * FILE, 3));
        resume.recv_timeout(Duration::from_secs(5)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !tier.pending.is_empty() {
            assert!(Instant::now() < deadline);
            assert!(files(&dir) <= 2, "over the cap");
            tier.poll_spill();
        }
        assert_eq!((tier.entry_tokens(), files(&dir)), (vec![vec![5], vec![4]], 2));
        assert_eq!(tier.used_bytes(), 2 * FILE);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn entries_that_are_being_read_are_not_evicted() {
        let dir = tmpdir("pin");
        let mut tier = queued_tier(&dir, 2);
        assert!(queue(&mut tier, &[1]) && queue(&mut tier, &[2]));
        tier.finish_spill().unwrap();
        assert!(tier.pin_best(&[1, 9], 1).is_none());
        let read = tier.pin_best(&[1, 9], 0).unwrap();
        // 1 is the oldest entry, but 2 has to go.
        assert!(queue(&mut tier, &[3]));
        tier.finish_spill().unwrap();
        assert_eq!(tier.entry_tokens(), [[1], [3]]);
        let other = tier.pin_best(&[3, 9], 0).unwrap();
        assert!(!queue(&mut tier, &[4]), "no room next to the pinned entries");
        assert!(!queue(&mut tier, &[1]), "would replace a pinned entry");
        assert_eq!((tier.len(), files(&dir)), (2, 2));
        let mut bytes = AlignedBytes::new(FILE as usize);
        assert!(read.entry.read(tier.fp, bytes.get()));
        // A request that fails drops its pin, even by a panic.
        let lost = std::thread::spawn(move || {
            let _read = read;
            panic!("lane");
        });
        assert!(lost.join().is_err());
        assert!(queue(&mut tier, &[4]));
        tier.finish_spill().unwrap();
        assert_eq!(tier.entry_tokens(), [[3], [4]]);
        drop(other);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_pending_spill_can_be_pinned_and_read_once_written() {
        let dir = tmpdir("pin-pending");
        let mut tier = queued_tier(&dir, 2);
        let resume = hold(&mut tier);
        assert!(queue(&mut tier, &[1]) && queue(&mut tier, &[2]));
        let mut read = tier.pin_best(&[1, 9], 0).unwrap();
        assert!(queue(&mut tier, &[3]));
        assert_eq!((tier.holds(&[1]), tier.holds(&[2])), (true, false));
        resume.recv_timeout(Duration::from_secs(5)).unwrap();
        read.wait_written();
        let mut bytes = AlignedBytes::new(FILE as usize);
        assert!(read.entry.read(tier.fp, bytes.get()));
        tier.finish_spill().unwrap();
        assert_eq!(tier.entry_tokens(), [[1], [3]]);
        // Unusable after all, so the tier forgets it.
        assert_eq!(read.reuse(), 0);
        tier.release_read(read);
        assert_eq!((tier.entry_tokens(), files(&dir), tier.stats().rejected), (vec![vec![3]], 1, 1));

        // The same if the write fails.
        fs::remove_dir_all(&dir).unwrap();
        assert!(queue(&mut tier, &[7]));
        let mut read = tier.pin_best(&[7, 9], 0).unwrap();
        read.wait_written();
        assert!(!read.entry.read(tier.fp, bytes.get()));
        tier.release_read(read);
        assert!(tier.pin_best(&[7, 9], 0).is_none());
        assert!(tier.finish_spill().is_err());
    }

    #[test]
    fn buffers_are_faulted_in_before_the_spill() {
        let dir = tmpdir("pages");
        let mut tier = queued_tier(&dir, 100_000);
        let spills = [(1, ROW), (2, ROW)];
        let mut pages = tier.take_pages(&spills).unwrap();
        pages.fault_in();
        tier.give_pages(pages);
        assert!(tier.take_pages(&spills).is_none());
        let resume = hold(&mut tier);
        assert!(queue(&mut tier, &[1]) && queue(&mut tier, &[2, 2]));
        assert!(tier.spares.is_empty());
        resume.recv_timeout(Duration::from_secs(5)).unwrap();
        tier.finish_spill().unwrap();
        assert!(tier.take_pages(&spills).is_none());
        // One of them is too small now.
        let mut pages = tier.take_pages(&[(1, 40 << 20), (1, ROW)]).unwrap();
        pages.fault_in();
        tier.give_pages(pages);
        assert_eq!(tier.spares.iter().map(|s| s.len() >> 20).collect::<Vec<_>>(), [64, 32]);
        assert_eq!(tier.take_spare(ROW).len() >> 20, 32);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "needs a CUDA device (registered host memory)"]
    fn pinned_read_restores_like_a_direct_one() {
        let _ctx = cuda().expect("GB10 context");
        let dir = tmpdir("pinned-read");
        let src = FakeSource::new((1..=40).collect(), 1024);
        let mut tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, 1 << 20), src.fp).unwrap();
        let fill = |bytes: &mut [u8]| {
            bytes.copy_from_slice(&src.state);
            Ok(())
        };
        let prompt: Vec<_> = (1..=41).collect();
        // Once while the write is pending, then from the index.
        assert!(tier.enqueue_spill(&src.tokens, src.state.len(), BASE_ADAPTER_FP, fill).unwrap());
        for restores in 1..=2 {
            let mut dst = FakeSource::new(vec![0], src.row);
            let mut read = tier.pin_best(&prompt, 0).unwrap();
            read.load().unwrap();
            assert_eq!(read.reuse(), 40);
            assert_eq!(tier.finish_read(&mut dst, read).unwrap(), 40);
            assert_eq!((&dst.tokens, &dst.state), (&src.tokens, &src.state));
            assert_eq!(tier.stats().restores, restores);
            assert!(tier.staging.is_some());
            tier.finish_spill().unwrap();
        }
        // A corrupt file leaves the live state alone.
        let path = tier.entries[0].path.clone();
        let mut bytes = fs::read(&path).unwrap();
        bytes[5000] ^= 1;
        fs::write(&path, bytes).unwrap();
        let mut dst = FakeSource::new(vec![0], src.row);
        let mut read = tier.pin_best(&prompt, 0).unwrap();
        read.load().unwrap();
        assert_eq!(tier.finish_read(&mut dst, read).unwrap(), 0);
        assert_eq!((dst.tokens, tier.len(), path.exists()), (vec![0], 0, false));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checksum_detects_changes_and_lengths() {
        let a = vec![7u8; 1000];
        let mut b = a.clone();
        b[999] ^= 1;
        assert_ne!(checksum(&a), checksum(&b));
        assert_ne!(checksum(&a[..999]), checksum(&a));
        assert_eq!(checksum(&a), checksum(&a.clone()));
    }

    /// The unrolled checksum must be bit-identical to the original for every size and
    /// alignment so existing `.bssd` files keep validating byte-for-byte.
    #[test]
    fn checksum_is_bit_identical_across_sizes_and_alignments() {
        let mut seed = 0x243F_6A88_85A3_08D3u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        let mut buf = vec![0u8; 4096 + 64];
        for byte in &mut buf {
            *byte = next();
        }
        for len in 0..=1024 {
            for shift in 0..32 {
                let slice = &buf[shift..shift + len];
                assert_eq!(
                    checksum(slice),
                    checksum_reference(slice),
                    "len={len} shift={shift}"
                );
            }
        }
        for len in [2048, 4095, 4096, 8192, 1 << 20] {
            assert_eq!(checksum(&buf[..len.min(buf.len())]), checksum_reference(&buf[..len.min(buf.len())]));
        }
    }

    #[test]
    fn from_env_defaults() {
        // Not set in the test environment unless a developer exported it.
        if std::env::var("BARE_SSD_CACHE_DIR").is_err() {
            assert!(SsdCacheConfig::from_env().is_none());
        }
    }

    #[test]
    #[ignore = "requires GB10 and registered host memory"]
    fn ssd_staging_binds_fresh_workers_before_registration_and_reuse() {
        let _ctx = cuda().expect("GB10 context");
        let dir = tmpdir("fresh-worker");
        let src = FakeSource::new((1..=40).collect(), 1024);
        let cfg = SsdCacheConfig::new(&dir, 1 << 20);
        let mut writer = SsdPrefixTier::open(cfg.clone(), src.fp).unwrap();
        assert!(writer.spill(&src).unwrap());
        drop(writer);
        let mut tier = SsdPrefixTier::open(cfg, src.fp).unwrap();
        for _ in 0..2 {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        assert!(bare_cuda::current_context_raw().unwrap().is_null());
                        let mut dst = FakeSource::new(vec![0], src.row);
                        let prompt: Vec<_> = (1..=41).collect();
                        assert_eq!(tier.restore(&mut dst, &prompt, false).unwrap(), 40);
                        assert_eq!(dst.state, src.state);
                    })
                    .join()
                    .unwrap();
            });
        }
        drop(tier);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Spill + restore round trip, LRU byte cap, header / payload corruption and
    /// fingerprint isolation (needs the CUDA driver for the registered staging buffer).
    #[test]
    #[ignore = "needs a CUDA device (registered host memory)"]
    fn spill_restore_lru_and_corruption() {
        let Some(_ctx) = cuda() else { return };
        let dir = tmpdir("lru");
        let row = 10_000usize;
        let a = FakeSource::new((1..=40).collect(), row);
        let b = FakeSource::new((100..=170).collect(), row);
        let c = FakeSource::new((200..=230).collect(), row);
        let one = |s: &FakeSource| (align_up(FIXED_HEADER + 4 * s.pos, 4096) + align_up(s.pos * row, 4096)) as u64;
        // Room for A + B only.
        let cap = one(&a) + one(&b) + 4096;
        let fp = a.fp;
        let mut tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, cap), fp).unwrap();
        assert!(tier.spill(&a).unwrap());
        assert!(tier.spill(&b).unwrap());
        assert_eq!(tier.len(), 2);
        // Restore A into a blank source: identical bytes, history and position.
        let mut blank = FakeSource::new(vec![9], row);
        let mut prompt: Vec<u32> = (1..=40).collect();
        prompt.push(41);
        assert_eq!(tier.restore_staging_growth(&prompt, false), Some((40, 0)));
        // Touch A so B becomes least recently used.
        assert_eq!(tier.restore(&mut blank, &prompt, false).unwrap(), 40);
        assert_eq!((blank.pos, &blank.tokens, &blank.state), (a.pos, &a.tokens, &a.state));
        // C evicts B (LRU), not A.
        assert!(tier.spill(&c).unwrap());
        assert!(tier.used_bytes() <= cap);
        let hist = tier.entry_tokens();
        assert!(hist.contains(&a.tokens) && hist.contains(&c.tokens) && !hist.contains(&b.tokens));
        assert_eq!(tier.stats().evictions, 1);
        // A prompt equal to a stored history is not a strict extension: no reuse.
        assert_eq!(tier.best_reuse(&a.tokens, false), 0);

        // Corrupt C's payload: restore rejects and deletes it, leaving the target as is.
        let c_path = tier.entries.iter().find(|e| e.tokens == c.tokens).unwrap().path.clone();
        let mut bytes = fs::read(&c_path).unwrap();
        let mid = bytes.len() - 5000;
        bytes[mid] ^= 0x40;
        fs::write(&c_path, &bytes).unwrap();
        let before = blank.state.clone();
        let mut pc = c.tokens.clone();
        pc.push(1);
        assert_eq!(tier.restore(&mut blank, &pc, false).unwrap(), 0);
        assert_eq!(blank.state, before);
        assert!(!c_path.exists());
        assert_eq!(tier.stats().rejected, 1);

        // Corrupt A's header on disk: a fresh open prunes it; a foreign fingerprint's file
        // is ignored but kept.
        let a_path = tier.entries.iter().find(|e| e.tokens == a.tokens).unwrap().path.clone();
        let mut other = SsdPrefixTier::open(SsdCacheConfig::new(&dir, cap * 4), SsdFingerprint { model: 2, ..fp }).unwrap();
        assert!(other.spill(&FakeSource { fp: SsdFingerprint { model: 2, ..fp }, ..FakeSource::new(vec![5, 6, 7], row) }).unwrap());
        drop(tier);
        let mut hb = fs::read(&a_path).unwrap();
        hb[20] ^= 1;
        fs::write(&a_path, &hb).unwrap();
        let tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, cap), fp).unwrap();
        assert_eq!(tier.len(), 0);
        assert!(!a_path.exists());
        assert_eq!(tier.stats().rejected, 1);
        let other = SsdPrefixTier::open(SsdCacheConfig::new(&dir, cap * 4), SsdFingerprint { model: 2, ..fp }).unwrap();
        assert_eq!(other.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
    fn write_synthetic_entry(path: &Path, fp: SsdFingerprint, tokens: &[u32], payload: usize) {
        let header = align_up(FIXED_HEADER + 4 * tokens.len(), STAGING_ALIGN);
        let file_bytes = header + align_up(payload, STAGING_ALIGN);
        let mut bytes = vec![0u8; file_bytes];
        let payload_sum = checksum(&bytes[header..header + payload]);
        write_header(
            &mut bytes[..header],
            fp,
            &BASE_ADAPTER_FP,
            tokens.len(),
            tokens,
            payload as u64,
            payload_sum,
        );
        fs::write(path, &bytes).unwrap();
    }

    #[test]
    fn fingerprint_inspection_and_prune_scope_entries() {
        let dir = tmpdir("prune");
        fs::create_dir_all(&dir).unwrap();
        let fp_a = SsdFingerprint {
            model: 1,
            geometry: 2,
            quant: 3,
        };
        let fp_b = SsdFingerprint {
            model: 4,
            geometry: 5,
            quant: 6,
        };
        write_synthetic_entry(&dir.join("a.bssd"), fp_a, &[1, 2, 3], 4096);
        write_synthetic_entry(&dir.join("b.bssd"), fp_b, &[4, 5], 4096);
        fs::write(dir.join("bad.bssd"), b"garbage").unwrap();
        fs::write(dir.join("notes.txt"), b"not a cache").unwrap();
        fs::write(dir.join("scratch.bssd.tmp"), b"temporary").unwrap();

        let header = inspect_entry(&dir.join("a.bssd")).unwrap();
        assert_eq!(header.fingerprint, fp_a);
        assert_eq!(header.n_tokens, 3);
        assert!(is_valid_entry(&dir.join("a.bssd")));
        assert!(!is_valid_entry(&dir.join("bad.bssd")));

        let hex_a = fingerprint_hex(fp_a);
        assert_eq!(hex_a.len(), 32);
        assert_eq!(
            normalize_fingerprint_hex(&hex_a.to_uppercase()).unwrap(),
            hex_a
        );
        assert!(normalize_fingerprint_hex("not-hex").is_err());
        assert!(normalize_fingerprint_hex("0011").is_err());

        let usage = fingerprint_usage(&dir).unwrap();
        assert_eq!(usage.len(), 2);
        assert!(usage
            .iter()
            .any(|u| u.hex == hex_a && u.entries == 1 && u.tokens == 3));

        // Without a keep fingerprint, only the corrupt entry is removed.
        let report = prune_dir(&dir, None).unwrap();
        assert_eq!(
            (
                report.removed_invalid,
                report.removed_foreign,
                report.valid_kept
            ),
            (1, 0, 2)
        );
        assert!(!dir.join("bad.bssd").exists());
        assert!(dir.join("a.bssd").exists() && dir.join("b.bssd").exists());

        // Keeping A's fingerprint removes the foreign B entry and nothing else.
        let report = prune_dir(&dir, Some(&hex_a)).unwrap();
        assert_eq!(
            (
                report.removed_invalid,
                report.removed_foreign,
                report.valid_kept
            ),
            (0, 1, 1)
        );
        assert!(dir.join("a.bssd").exists());
        assert!(!dir.join("b.bssd").exists());
        assert!(dir.join("notes.txt").exists() && dir.join("scratch.bssd.tmp").exists());
        let _ = fs::remove_dir_all(&dir);
    }
    const ADAPTER_A_FP: AdapterFingerprint = [0xA1; 16];
    const ADAPTER_B_FP: AdapterFingerprint = [
        0xB2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x01,
    ];

    /// Verbatim copy of the v0.5 header writer: the on-disk format base entries must keep.
    fn legacy_v05_write_header(h: &mut [u8], fp: SsdFingerprint, pos: usize, tokens: &[u32], payload_bytes: u64, payload_sum: u64) {
        h.fill(0);
        let header_len = FIXED_HEADER + 4 * tokens.len();
        h[0..8].copy_from_slice(MAGIC);
        h[8..12].copy_from_slice(&VERSION.to_le_bytes());
        h[12..16].copy_from_slice(&(header_len as u32).to_le_bytes());
        h[16..24].copy_from_slice(&fp.model.to_le_bytes());
        h[24..32].copy_from_slice(&fp.geometry.to_le_bytes());
        h[32..40].copy_from_slice(&fp.quant.to_le_bytes());
        h[40..48].copy_from_slice(&(pos as u64).to_le_bytes());
        h[48..56].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
        h[56..64].copy_from_slice(&payload_bytes.to_le_bytes());
        h[64..72].copy_from_slice(&payload_sum.to_le_bytes());
        for (i, t) in tokens.iter().enumerate() {
            h[FIXED_HEADER + 4 * i..FIXED_HEADER + 4 * i + 4].copy_from_slice(&t.to_le_bytes());
        }
        let tok_sum = checksum(&h[FIXED_HEADER..header_len]);
        h[72..80].copy_from_slice(&tok_sum.to_le_bytes());
        let hdr_sum = checksum(&h[0..80]);
        h[80..88].copy_from_slice(&hdr_sum.to_le_bytes());
    }

    /// v0.5 parse rule for the model fingerprint (no adapter awareness).
    fn legacy_v05_fingerprint(h: &[u8]) -> SsdFingerprint {
        SsdFingerprint { model: rd64(h, 16), geometry: rd64(h, 24), quant: rd64(h, 32) }
    }

    #[test]
    fn base_adapter_header_is_byte_identical_to_v05() {
        let fp = SsdFingerprint { model: 11, geometry: 22, quant: 33 };
        let tokens = [1u32, 2, 3, 4];
        let header = header_block_bytes(tokens.len(), &BASE_ADAPTER_FP);
        assert_eq!(header, align_up(FIXED_HEADER + 4 * tokens.len(), STAGING_ALIGN));
        let mut legacy = vec![0u8; header];
        legacy_v05_write_header(&mut legacy, fp, 4, &tokens, 8192, 77);
        let mut ours = vec![0xEEu8; header];
        write_header(&mut ours, fp, &BASE_ADAPTER_FP, 4, &tokens, 8192, 77);
        assert_eq!(legacy, ours, "base header bytes changed vs v0.5");
        let (pfp, adapter, h) = parse_header(&legacy).unwrap();
        assert_eq!((pfp, adapter, h.pos, h.tokens), (fp, BASE_ADAPTER_FP, 4, tokens.to_vec()));

        // A v0.5 file on disk decodes as base.
        let dir = tmpdir("v05");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("legacy.bssd");
        let payload = 4096usize;
        let mut bytes = vec![0u8; header + payload];
        for (i, b) in bytes[header..].iter_mut().enumerate() {
            *b = (i * 7) as u8;
        }
        let sum = checksum(&bytes[header..]);
        legacy_v05_write_header(&mut bytes[..header], fp, 4, &tokens, payload as u64, sum);
        fs::write(&path, &bytes).unwrap();
        assert_eq!(inspect_entry(&path).unwrap().fingerprint, fp);
        assert_eq!(inspect_entry_adapter(&path).unwrap(), BASE_ADAPTER_FP);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn adapter_header_round_trips_and_is_foreign_to_v05_readers() {
        let fp = SsdFingerprint { model: 11, geometry: 22, quant: 33 };
        let tokens = [1u32, 2, 3, 4];
        for adapter in [ADAPTER_A_FP, ADAPTER_B_FP] {
            let header = header_block_bytes(tokens.len(), &adapter);
            let mut h = vec![0u8; header];
            write_header(&mut h, fp, &adapter, 4, &tokens, 4096, 5);
            let (pfp, padapter, ph) = parse_header(&h).unwrap();
            assert_eq!((pfp, padapter, ph.tokens), (fp, adapter, tokens.to_vec()));
            // The v0.5 header checksum still validates, but the fingerprint looks foreign,
            // so an old binary ignores (and keeps) the entry instead of restoring it as base.
            assert_eq!(checksum(&h[0..80]), rd64(&h, 80));
            assert_ne!(legacy_v05_fingerprint(&h), fp);
            // A flipped adapter byte is detected.
            let mut bad = h.clone();
            bad[FIXED_HEADER + 4 * tokens.len()] ^= 0x10;
            assert!(parse_header(&bad).is_none());
        }
        // Unknown data in the reserved bytes is rejected.
        let mut h = vec![0u8; header_block_bytes(4, &BASE_ADAPTER_FP)];
        write_header(&mut h, fp, &BASE_ADAPTER_FP, 4, &tokens, 4096, 5);
        h[90] = 1;
        assert!(parse_header(&h).is_none());
        // Header growth crossing a page boundary is accounted for.
        let n = (STAGING_ALIGN - FIXED_HEADER) / 4;
        assert_eq!(header_block_bytes(n, &BASE_ADAPTER_FP), STAGING_ALIGN);
        assert_eq!(header_block_bytes(n, &ADAPTER_A_FP), 2 * STAGING_ALIGN);
        assert_eq!(adapter_fingerprint_hex(&ADAPTER_A_FP), "a1".repeat(16));
    }

    /// The same tokens spilled under base, adapter A and adapter B coexist in one
    /// directory, survive a reopen, and each restores only its own payload bytes.
    #[test]
    fn adapters_coexist_and_restore_their_own_payloads() {
        let Some(_ctx) = cuda() else { return };
        let dir = tmpdir("adapters");
        let row = 5000usize;
        let tokens: Vec<u32> = vec![1, 2, 3, 4];
        let mut prompt = tokens.clone();
        prompt.push(5);
        let adapters = [BASE_ADAPTER_FP, ADAPTER_A_FP, ADAPTER_B_FP];
        let sources: Vec<FakeSource> = adapters
            .iter()
            .enumerate()
            .map(|(k, _)| {
                let mut s = FakeSource::new(tokens.clone(), row);
                for (i, b) in s.state.iter_mut().enumerate() {
                    *b = (i as u8).wrapping_mul(31).wrapping_add(17 * k as u8 + 3);
                }
                s
            })
            .collect();
        let fp = sources[0].fp;
        let mut tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, 1 << 30), fp).unwrap();
        for (a, s) in adapters.iter().zip(&sources) {
            tier.set_active_adapter(*a, Some("t"));
            assert_eq!(tier.best_reuse(&prompt, false), 0, "no cross-adapter hit before spill");
            assert!(tier.spill(s).unwrap());
            assert_eq!(tier.best_reuse(&prompt, false), 4);
        }
        assert_eq!(tier.len(), 3);
        let files = fs::read_dir(&dir).unwrap().flatten().filter(|d| d.path().extension().is_some_and(|e| e == FILE_EXT)).count();
        assert_eq!(files, 3, "spills under different adapters must not overwrite each other");
        drop(tier);

        let mut tier = SsdPrefixTier::open(SsdCacheConfig::new(&dir, 1 << 30), fp).unwrap();
        assert_eq!(tier.len(), 3);
        let mut seen = tier.entry_adapter_fingerprints();
        seen.sort();
        let mut want = adapters.to_vec();
        want.sort();
        assert_eq!(seen, want);
        for (a, s) in adapters.iter().zip(&sources) {
            tier.set_active_adapter(*a, None);
            assert_eq!(tier.entry_tokens(), vec![tokens.clone()]);
            let mut blank = FakeSource::new(vec![9], row);
            assert_eq!(tier.restore(&mut blank, &prompt, false).unwrap(), 4);
            let diff = blank.state.iter().zip(&s.state).filter(|(x, y)| x != y).count();
            assert_eq!((blank.state.len(), diff), (s.state.len(), 0), "adapter {a:?}");
        }
        // Re-spilling under A replaces only A's entry.
        tier.set_active_adapter(ADAPTER_A_FP, None);
        assert!(tier.spill(&sources[1]).unwrap());
        assert_eq!(tier.len(), 3);
        // An unknown adapter sees nothing.
        tier.set_active_adapter([0x77; 16], None);
        assert_eq!(tier.best_reuse(&prompt, false), 0);
        let mut blank = FakeSource::new(vec![9], row);
        assert_eq!(tier.restore(&mut blank, &prompt, false).unwrap(), 0);
        // spill_for_adapter tags with the given adapter, not the active one.
        let mut other = FakeSource::new(vec![50, 51], row);
        other.state.fill(0x5A);
        assert!(tier.spill_for_adapter(&other, ADAPTER_B_FP).unwrap());
        assert_eq!(tier.best_reuse(&[50, 51, 52], false), 0);
        assert_eq!(tier.best_reuse_for_adapter(ADAPTER_B_FP, &[50, 51, 52], false), 2);
        let _ = fs::remove_dir_all(&dir);
    }
}
