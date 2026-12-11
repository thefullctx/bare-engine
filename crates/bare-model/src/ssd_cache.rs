//! NVMe SSD tier below the GPU prefix-cache slots.
//!
//! A conversation evicted from the last GPU slot is written to disk; a later prompt that
//! strictly extends it (same rule as the GPU slots) restores it instead of re-prefilling.
//! Transfers go through one `RegisteredStagingBuffer`: on GB10 its host pages and its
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

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use bare_cuda::ffi::memory::{RegisteredStagingBuffer, STAGING_ALIGN};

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

/// LRU-capped directory of spilled conversation states for one fingerprint.
pub struct SsdPrefixTier {
    cfg: SsdCacheConfig,
    fp: SsdFingerprint,
    entries: Vec<Entry>,
    clock: u64,
    staging: Option<RegisteredStagingBuffer>,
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
            stats: SsdStats { rejected, ..Default::default() },
            active_adapter_fp: BASE_ADAPTER_FP,
            active_adapter_tag: None,
        };
        tier.enforce_budget(None);
        Ok(tier)
    }

    pub fn config(&self) -> &SsdCacheConfig {
        &self.cfg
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

    /// Bytes on disk held by this tier's entries.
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

    fn staging(&mut self, bytes: usize) -> Result<&mut RegisteredStagingBuffer, String> {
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

    /// Additional registered memory for an eligible spill.
    pub(crate) fn spill_staging_growth(
        &self,
        tokens: usize,
        payload: usize,
        adapter: AdapterFingerprint,
    ) -> Option<usize> {
        let (_, file_bytes) = self.spill_file_size(tokens, payload, adapter)?;
        Some(self.staging_growth(file_bytes))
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
        let file_bytes = file_bytes as u64;
        let fp = self.fp;
        let buf = self.staging(file_bytes as usize)?;
        let dev = buf.device_ptr();
        src.ssd_gather(dev + header as u64)?;
        let bytes = buf.as_mut_slice();
        bytes[header + payload..file_bytes as usize].fill(0);
        let payload_sum = checksum(&bytes[header..header + payload]);
        write_header(&mut bytes[..header], fp, &adapter, pos, &tokens, payload as u64, payload_sum);

        // Same history already stored under the same adapter: replace it.
        if let Some(i) = self.entries.iter().position(|e| e.adapter_fp == adapter && e.tokens == tokens) {
            let old = self.entries.swap_remove(i);
            let _ = fs::remove_file(&old.path);
        }
        // Make room first so the cap holds while the new file is written.
        self.enforce_budget(Some(file_bytes));
        let name = format!(
            "{:016x}-{:08x}-{}.{FILE_EXT}",
            checksum_u32s(&tokens) ^ adapter_mix(&adapter),
            pos,
            unique_suffix()
        );
        let path = self.cfg.dir.join(&name);
        let tmp = self.cfg.dir.join(format!("{name}.tmp"));
        let data = &self.staging.as_ref().unwrap().as_slice()[..file_bytes as usize];
        let direct = write_file(&tmp, data)?;
        fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
        self.clock += 1;
        self.entries.push(Entry {
            path,
            file_bytes,
            header_bytes: header,
            payload_bytes: payload as u64,
            payload_sum,
            pos,
            tokens,
            last_used: self.clock,
            adapter_fp: adapter,
        });
        self.stats.spills += 1;
        self.stats.bytes_written += file_bytes;
        self.stats.direct_io = direct;
        self.stats.last_spill_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(true)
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
        let ok = read_file(&e.path, &mut bytes[..e.file_bytes as usize]).is_ok()
            && parse_header(&bytes[..e.header_bytes]).is_some_and(|(hfp, hadapter, h)| {
                hfp == fp && hadapter == e.adapter_fp && h.pos == e.pos && h.tokens == e.tokens && h.payload_bytes == e.payload_bytes
            })
            && checksum(&bytes[e.header_bytes..e.header_bytes + e.payload_bytes as usize]) == e.payload_sum;
        if !ok {
            self.stats.rejected += 1;
            self.drop_entry(i);
            return Ok(0);
        }
        dst.ssd_scatter(dev + e.header_bytes as u64, e.pos, &e.tokens)?;
        self.clock += 1;
        self.entries[i].last_used = self.clock;
        let _ = File::options().write(true).open(&e.path).and_then(|f| f.set_modified(SystemTime::now()));
        self.stats.restores += 1;
        self.stats.bytes_read += e.file_bytes;
        self.stats.last_restore_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(reuse)
    }

    fn drop_entry(&mut self, i: usize) {
        let e = self.entries.swap_remove(i);
        let _ = fs::remove_file(&e.path);
    }

    /// Evicts least recently used entries until `incoming` more bytes fit the cap.
    fn enforce_budget(&mut self, incoming: Option<u64>) {
        let need = incoming.unwrap_or(0);
        while !self.entries.is_empty() && self.used_bytes() + need > self.cfg.max_bytes {
            let lru = (0..self.entries.len()).min_by_key(|&i| self.entries[i].last_used).unwrap();
            self.drop_entry(lru);
            self.stats.evictions += 1;
        }
    }
}

fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

fn unique_suffix() -> String {
    let ns = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{:x}{:x}", std::process::id(), ns & 0xFFFF_FFFF_FFFF)
}

/// Fast 64-bit checksum (4 independent multiply-rotate lanes over 32-byte blocks).
pub fn checksum(data: &[u8]) -> u64 {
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
        assert_eq!(tier.spill_staging_growth(1, 4096, BASE_ADAPTER_FP), Some(8192));
        assert_eq!(tier.spill_staging_growth(1, 4097, BASE_ADAPTER_FP), None);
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

    #[test]
    fn from_env_defaults() {
        // Not set in the test environment unless a developer exported it.
        if std::env::var("BARE_SSD_CACHE_DIR").is_err() {
            assert!(SsdCacheConfig::from_env().is_none());
        }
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
