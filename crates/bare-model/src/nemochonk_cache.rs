//! NemoChonk L1 host-RAM prefix slots, the `.bssd` v2 SSD tier behind them, and prompt boundaries.
//!
//! Each slot holds the token prefix, every live DSA KV/indexer row, GDP conv/SSM
//! snapshots, and optional MTP planes. Fingerprints cover geometry plus
//! `fp8_trunk`, `fp8_gdp`, `fast_indexer` and MTP so a mode change cannot reuse foreign state.
//!
//! A [`NemoChonkPromptBoundary`] is what it takes to return a live sequence to the end of its last
//! prompt. Attention rows are append-only, so the recurrent state is enough for the model. DFlash-2
//! keeps its context in a ring that decoding overwrites, so a [`NemoChonkDflash2Ring`] goes along if
//! it is loaded. Clients that leave the reasoning out of the next prompt continue from there.
//!
//! A host snapshot can carry such a ring too. Checkpoints on disk do not.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::ops::Range;

use sha2::{Digest, Sha256};

use crate::nemochonk_config::NemoChonkConfig;
use crate::nemochonk_kv::{NemoChonkGdpSnapshot, NemoChonkKvLayout, NEMOCHONK_PAGE_TOKENS};
use crate::nemochonk_v2::{HybridPageSource, NemoChonkHybridAdapter, NemoChonkStateDevice};
use crate::prefix_cache::ssd_cache::format::{BareCompatSpec, CkptId, GuaranteeTier, SamplerWire};
use crate::prefix_cache::ssd_cache::page_state::{PageBackingState, PageMetaTable, ScopedPageId};
use crate::prefix_cache::ssd_cache::v2_store::{
    V2RestoreReport, V2SaveReport, V2Selector, V2Store,
};

const FINGERPRINT_DOMAIN: &[u8] = b"BARE-NEMOCHONK-CHECKPOINT-V1\0";

/// SHA-256 over model geometry and the numeric modes that change KV bytes.
///
/// `fp8_gdp` and `fast_indexer` enter only when set, so every other mode keeps the fingerprint it
/// had before they existed.
pub fn checkpoint_fingerprint(
    cfg: &NemoChonkConfig,
    fp8_trunk: bool,
    fp8_gdp: bool,
    fast_indexer: bool,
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
    if fast_indexer {
        hash.update(b"fast-indexer-w6");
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
    /// The context of DFlash-2 after `tokens`, if it followed the sequence up to there.
    pub dflash2: Option<NemoChonkDflash2Ring>,
}

impl NemoChonkSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.tokens.len() * 4
            + self.kv_planes.iter().map(Vec::len).sum::<usize>()
            + self.gdp.host_bytes()
            + self.dflash2.as_ref().map_or(0, NemoChonkDflash2Ring::host_bytes)
    }

    /// Captures `pos` tokens of every KV/indexer plane plus GDP state, and keeps `dflash2`, the
    /// context that DFlash-2 has after them.
    pub fn capture<D: NemoChonkStateDevice>(
        device: &D,
        tokens: &[u32],
        fingerprint: [u8; 32],
        dflash2: Option<NemoChonkDflash2Ring>,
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
            dflash2,
        })
    }

    /// Writes the snapshot back after mapping the restored prefix. Returns the context of
    /// DFlash-2, which is not part of `device`, for the drafter to take back.
    pub fn restore<D: NemoChonkStateDevice>(
        &self,
        device: &mut D,
    ) -> Result<Option<&NemoChonkDflash2Ring>, String> {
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
        device.restore_gdp(&self.gdp)?;
        Ok(self.dflash2.as_ref())
    }
}

/// Host copy of the context ring of DFlash-2.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NemoChonkDflash2Ring {
    /// Positions of the sequence that the ring had context for.
    context: Range<usize>,
    planes: Vec<Vec<u8>>,
}

impl NemoChonkDflash2Ring {
    pub fn host_bytes(&self) -> usize {
        self.planes.iter().map(Vec::len).sum()
    }

    /// Reads `regions`, the address and size of each plane, with `read`. Takes the memory of
    /// `reuse`, an older copy that is not needed any more.
    pub fn capture(
        context: Range<usize>,
        regions: &[(u64, usize)],
        reuse: Option<Self>,
        mut read: impl FnMut(&mut [u8], u64) -> Result<(), String>,
    ) -> Result<Self, String> {
        let mut planes = reuse.map_or_else(Vec::new, |ring| ring.planes);
        planes.resize_with(regions.len(), Vec::new);
        for (plane, &(ptr, bytes)) in planes.iter_mut().zip(regions) {
            plane.resize(bytes, 0);
            read(plane, ptr)?;
        }
        Ok(Self { context, planes })
    }

    /// Writes the planes back with `write` and returns the positions they have context for.
    /// `regions` must be those of [`Self::capture`].
    pub fn restore(
        &self,
        regions: &[(u64, usize)],
        mut write: impl FnMut(u64, &[u8]) -> Result<(), String>,
    ) -> Result<Range<usize>, String> {
        let sizes = regions.iter().map(|&(_, bytes)| bytes);
        if !sizes.eq(self.planes.iter().map(Vec::len)) {
            return Err("the DFlash-2 ring has another shape than its snapshot".into());
        }
        for (plane, &(ptr, _)) in self.planes.iter().zip(regions) {
            write(ptr, plane)?;
        }
        Ok(self.context.clone())
    }
}

/// The end of the last prompt of a live sequence, before decoding moved the recurrent state on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoChonkPromptBoundary {
    pub tokens: Vec<u32>,
    pub gdp: NemoChonkGdpSnapshot,
    /// The context of DFlash-2 at the boundary, if it followed the sequence.
    pub dflash2: Option<NemoChonkDflash2Ring>,
}

impl NemoChonkPromptBoundary {
    /// Copies the recurrent state of `device`, which holds exactly `tokens`.
    pub fn capture<D: NemoChonkStateDevice>(device: &D, tokens: &[u32]) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("a NemoChonk prompt boundary needs at least one token".into());
        }
        Ok(Self {
            tokens: tokens.to_vec(),
            gdp: device.snapshot_gdp()?,
            dflash2: None,
        })
    }

    /// Whether `prompt` strictly extends the boundary, and `resident`, the live sequence, still
    /// has its rows.
    pub fn continues(&self, prompt: &[u32], resident: &[u32]) -> bool {
        self.tokens.len() < prompt.len()
            && prompt.starts_with(&self.tokens)
            && resident.starts_with(&self.tokens)
    }

    /// Returns `device` to the boundary and gives its position. Copies no attention rows: those
    /// before it are still in place, and later ones are overwritten as the sequence grows again.
    pub fn rewind<D: NemoChonkStateDevice>(&self, device: &mut D) -> Result<usize, String> {
        device.commit_through(self.tokens.len())?;
        device.restore_gdp(&self.gdp)?;
        Ok(self.tokens.len())
    }
}

/// A live sequence as it was at its prompt boundary, for saving only: the attention rows of
/// `device`, which has moved on, with the recurrent state of `boundary`.
pub struct PromptBoundaryDevice<'a, D> {
    device: D,
    boundary: &'a NemoChonkPromptBoundary,
}

impl<'a, D: NemoChonkStateDevice> PromptBoundaryDevice<'a, D> {
    pub fn new(device: D, boundary: &'a NemoChonkPromptBoundary) -> Result<Self, String> {
        if device.mapped_tokens() < boundary.tokens.len() {
            return Err("the NemoChonk prompt boundary has unmapped KV rows".into());
        }
        Ok(Self { device, boundary })
    }
}

const BOUNDARY_READ_ONLY: &str = "a NemoChonk prompt boundary can only be saved";

impl<D: NemoChonkStateDevice> NemoChonkStateDevice for PromptBoundaryDevice<'_, D> {
    fn layout(&self) -> &NemoChonkKvLayout {
        self.device.layout()
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.device.fingerprint()
    }

    fn commit_through(&mut self, _: usize) -> Result<(), String> {
        Err(BOUNDARY_READ_ONLY.into())
    }

    fn mapped_tokens(&self) -> usize {
        self.boundary.tokens.len()
    }

    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let (end, last) = (start_token + tokens, self.boundary.tokens.len() - 1);
        if end > last + 1 {
            return Err(format!(
                "NemoChonk row {end} is past the prompt boundary at {}",
                last + 1
            ));
        }
        self.device.read_plane(plane, start_token, tokens, dst)?;
        // Row `i` of an MTP plane needs token `i + 1`. The last one was made from a token after
        // the boundary, so a placeholder takes its place, as in any other snapshot.
        if plane >= 2 * self.layout().num_dsa && start_token <= last && last < end {
            let row = dst.len() / tokens;
            dst[(last - start_token) * row..].fill(0);
        }
        Ok(())
    }

    fn write_plane(&mut self, _: usize, _: usize, _: usize, _: &[u8]) -> Result<(), String> {
        Err(BOUNDARY_READ_ONLY.into())
    }

    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String> {
        Ok(self.boundary.gdp.clone())
    }

    fn restore_gdp(&mut self, _: &NemoChonkGdpSnapshot) -> Result<(), String> {
        Err(BOUNDARY_READ_ONLY.into())
    }
}

/// A checkpoint of the SSD store that a prompt extends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkL2Hit {
    pub tokens: usize,
    pub ckpt_id: Option<CkptId>,
    pub lru_id: Option<u64>,
}

/// Where the resident part of a prompt can come from. On a tie the earlier one is cheaper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkPrefixSource {
    /// The live sequence as it is.
    Resident,
    /// The live sequence, returned to its prompt boundary.
    Boundary,
    /// A host snapshot, by its index in the [`NemoChonkPrefixCache`].
    L1(usize),
    L2(NemoChonkL2Hit),
}

/// Sorts `(tokens, source)` by length, longest first, and drops the empty ones. Sources of the
/// same length keep their order.
pub fn longest_first<S>(mut candidates: Vec<(usize, S)>) -> Vec<(usize, S)> {
    candidates.retain(|&(tokens, _)| tokens > 0);
    candidates.sort_by_key(|&(tokens, _)| Reverse(tokens));
    candidates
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

struct L1Entry {
    snapshot: NemoChonkSnapshot,
    /// Where the SSD store had the full pages, from the first on, when this was taken. The store
    /// checks each before it relies on it, so an outdated one costs a rewrite and nothing else.
    pages: Vec<PageBackingState>,
}

/// A spill that the store's writer has not reported back yet.
struct PendingSpill {
    compat: BareCompatSpec,
    tokens: Vec<u32>,
}

/// The page table of a sequence, for the store to mark what it wrote. The sequence itself need not
/// be at hand: nothing can be read from here, nor restored to it.
struct PageMarks<'a> {
    compat: BareCompatSpec,
    pages: &'a mut PageMetaTable,
}

const ONLY_MARKS: &str = "only the page table of the NemoChonk sequence is here";

impl HybridPageSource for PageMarks<'_> {
    fn compat_spec(&self) -> BareCompatSpec {
        self.compat.clone()
    }

    fn committed_tokens(&self) -> &[u32] {
        &[]
    }

    fn full_page_count(&self) -> usize {
        0
    }

    fn tail_kv_tokens(&self) -> u16 {
        0
    }

    fn scoped_page_id(&self, _: usize) -> Result<ScopedPageId, String> {
        Err(ONLY_MARKS.into())
    }

    fn page_meta_table(&self) -> &PageMetaTable {
        self.pages
    }

    fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
        self.pages
    }

    fn gather_full_page(&self, _: usize, _: ScopedPageId, _: &mut [u8]) -> Result<(), String> {
        Err(ONLY_MARKS.into())
    }

    fn mutable_state_bytes(&self) -> usize {
        0
    }

    fn gather_mutable_state(&self, _: &mut [u8]) -> Result<(), String> {
        Err(ONLY_MARKS.into())
    }

    fn begin_restore(
        &mut self,
        _: &[u32],
        _: usize,
        _: u16,
        _: Option<&SamplerWire>,
    ) -> Result<Vec<ScopedPageId>, String> {
        Err(ONLY_MARKS.into())
    }

    fn scatter_full_page(&mut self, _: usize, _: ScopedPageId, _: &[u8]) -> Result<(), String> {
        Err(ONLY_MARKS.into())
    }

    fn scatter_mutable_state(&mut self, _: &[u8]) -> Result<(), String> {
        Err(ONLY_MARKS.into())
    }

    fn finish_restore(&mut self) -> Result<(), String> {
        Err(ONLY_MARKS.into())
    }

    fn abort_and_invalidate(&mut self) {}
}

/// Where the store has each full page of the first `tokens` tokens, by the table of the sequence.
pub(crate) fn stored_pages(pages: &PageMetaTable, tokens: usize) -> Vec<PageBackingState> {
    let backing = |slot| pages.backing(pages.current_id(slot as u32)?);
    (0..tokens / NEMOCHONK_PAGE_TOKENS)
        .map(|slot| backing(slot).unwrap_or(PageBackingState::Unbacked))
        .collect()
}

/// L1 LRU prefix slots plus an optional `.bssd` v2 store.
pub struct NemoChonkPrefixCache {
    entries: VecDeque<L1Entry>,
    max_bytes: usize,
    used_bytes: usize,
    fingerprint: [u8; 32],
    l2: Option<V2Store>,
    /// At most one, since only the table of its own sequence may be given to the store.
    pending: Option<PendingSpill>,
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
            pending: None,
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

    /// Whether a snapshot of `tokens` tokens fits at all.
    pub(crate) fn has_room(&self, layout: &NemoChonkKvLayout, tokens: usize) -> bool {
        snapshot_bytes_for(layout, tokens) <= self.max_bytes
    }

    /// Keeps `snapshot`, in place of one of the same tokens if there is one. Leaves the context of
    /// DFlash-2 out if it only fits without.
    pub fn put(&mut self, snapshot: NemoChonkSnapshot) -> Result<(), String> {
        self.put_with_pages(snapshot, Vec::new())
    }

    /// [`Self::put`] with what [`Self::pages`] shall return.
    pub(crate) fn put_with_pages(
        &mut self,
        mut snapshot: NemoChonkSnapshot,
        pages: Vec<PageBackingState>,
    ) -> Result<(), String> {
        if snapshot.fingerprint != self.fingerprint {
            self.stats.rejected += 1;
            return Err("NemoChonk snapshot fingerprint mismatch".into());
        }
        if snapshot.tokens.is_empty() {
            self.stats.rejected += 1;
            return Err("NemoChonk snapshot is empty".into());
        }
        if snapshot.host_bytes() > self.max_bytes {
            snapshot.dflash2 = None;
        }
        let bytes = snapshot.host_bytes();
        if bytes > self.max_bytes {
            self.stats.rejected += 1;
            return Err(format!(
                "NemoChonk snapshot {bytes} bytes exceeds L1 budget {}",
                self.max_bytes
            ));
        }
        let same = |e: &L1Entry| e.snapshot.tokens == snapshot.tokens;
        if let Some(old) = self.entries.iter().position(same) {
            let old = self.entries.remove(old).expect("just found");
            self.used_bytes -= old.snapshot.host_bytes();
        }
        self.evict_to_fit(bytes);
        self.used_bytes += bytes;
        self.entries.push_back(L1Entry { snapshot, pages });
        self.stats.stores += 1;
        Ok(())
    }

    fn evict_oldest(&mut self) {
        let old = self.entries.pop_front().expect("non-empty LRU");
        self.used_bytes -= old.snapshot.host_bytes();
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
        for (
            i,
            L1Entry {
                snapshot: entry, ..
            },
        ) in self.entries.iter().enumerate()
        {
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
        let Some(entry) = self.entries.get(index) else {
            self.stats.rejected += 1;
            return Err(format!("no L1 NemoChonk snapshot at index {index}"));
        };
        if entry.snapshot.fingerprint != self.fingerprint {
            self.stats.rejected += 1;
            return Err("L1 NemoChonk snapshot fingerprint mismatch".into());
        }
        entry.snapshot.restore(device)?;
        let tokens = entry.snapshot.tokens.clone();
        if let Some(hit) = self.entries.remove(index) {
            self.entries.push_back(hit);
        }
        self.stats.l1_restores += 1;
        let restored = tokens.len();
        Ok((tokens, restored))
    }

    /// The context of DFlash-2 in the snapshot that was stored or restored last.
    pub(crate) fn latest_dflash2(&self) -> Option<&NemoChonkDflash2Ring> {
        self.entries.back()?.snapshot.dflash2.as_ref()
    }

    /// Where the SSD store had the full pages of the snapshot at `index`.
    pub(crate) fn pages(&self, index: usize) -> &[PageBackingState] {
        self.entries.get(index).map_or(&[], |entry| &entry.pages)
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

    /// The longest stored checkpoint that `prompt` strictly extends and that restores into state
    /// described by `compat`.
    pub fn best_l2_match(&self, prompt: &[u32], compat: &BareCompatSpec) -> Option<NemoChonkL2Hit> {
        let store = self.l2.as_ref()?;
        let hit = store.best_prefix_match(prompt, compat, GuaranteeTier::KvRestore, false)?;
        Some(NemoChonkL2Hit {
            tokens: hit.matched_tokens,
            ckpt_id: hit.ckpt_id,
            lru_id: hit.lru_id,
        })
    }

    /// Every stored prefix that `prompt` strictly extends, the best of each tier.
    pub fn stored_prefixes(
        &self,
        prompt: &[u32],
        compat: &BareCompatSpec,
    ) -> Vec<(usize, NemoChonkPrefixSource)> {
        let l1 = self.best(prompt);
        let l1 = l1.map(|(index, tokens)| (tokens, NemoChonkPrefixSource::L1(index)));
        let l2 = self.best_l2_match(prompt, compat);
        let l2 = l2.map(|hit| (hit.tokens, NemoChonkPrefixSource::L2(hit)));
        l1.into_iter().chain(l2).collect()
    }

    /// Restores what [`Self::best_l2_match`] found.
    pub fn restore_l2_hit<D: NemoChonkStateDevice>(
        &mut self,
        adapter: &mut NemoChonkHybridAdapter<D>,
        hit: NemoChonkL2Hit,
    ) -> Result<V2RestoreReport, String> {
        let store = self.l2.as_ref();
        let store = store.ok_or("NemoChonk L2 store is not configured")?;
        let tier = GuaranteeTier::KvRestore;
        let report = match (hit.lru_id, hit.ckpt_id) {
            (Some(id), _) => store.restore_lru(id, adapter, tier, false),
            (None, Some(id)) => store.restore_by_selector(V2Selector::Id(id), adapter, tier, false),
            (None, None) => return Err("the NemoChonk L2 hit names no checkpoint".into()),
        };
        let report = report.map_err(|e| e.to_string())?;
        self.stats.l2_restores += 1;
        Ok(report)
    }

    /// Writes the state of `adapter` to the evictable part of the store, except for the pages it
    /// already has, and waits until it is on disk. Returns whether anything was written: not
    /// without a store, nor if it has this very prefix, nor if the state is too large for it.
    pub fn spill_l2<D: NemoChonkStateDevice>(
        &mut self,
        adapter: &mut NemoChonkHybridAdapter<D>,
    ) -> Result<bool, String> {
        if !self.spill_l2_async(adapter)? {
            return Ok(false);
        }
        self.finish_spill(adapter.page_meta_table_mut())?;
        Ok(true)
    }

    /// [`Self::spill_l2`] that copies the state to the host, leaves the writing to the store's
    /// thread, and returns whether there is something to write. Until [`Self::poll_spill`] or
    /// [`Self::finish_spill`] saw the end of it, the prefix cannot be found, the pages do not count
    /// as stored, and no other spill can start.
    pub fn spill_l2_async<D: NemoChonkStateDevice>(
        &mut self,
        adapter: &NemoChonkHybridAdapter<D>,
    ) -> Result<bool, String> {
        if self.pending.is_some() {
            return Err("another NemoChonk L2 spill is not finished".into());
        }
        let compat = adapter.compat_spec();
        if compat.model_fingerprint != self.fingerprint[..16] {
            return Err("NemoChonk L2 spill fingerprint mismatch".into());
        }
        // A match is always shorter than the prompt, so ask for one token more.
        let tokens = adapter.committed_tokens();
        let longer = [tokens, &[0]].concat();
        let held = self.best_l2_match(&longer, &compat);
        if held.is_some_and(|hit| hit.tokens == tokens.len()) {
            return Ok(false);
        }
        let Some(store) = self.l2.as_mut() else {
            return Ok(false);
        };
        if !store
            .enqueue_lru_spill(adapter)
            .map_err(|e| e.to_string())?
        {
            return Ok(false);
        }
        let tokens = tokens.to_vec();
        self.pending = Some(PendingSpill { compat, tokens });
        Ok(true)
    }

    /// Whether a spill has not been seen to end.
    pub fn spill_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Whether no spill is pending any more, without waiting for it. `pages` has to be the table
    /// of the sequence that was spilled, as the store marks the written pages there.
    ///
    /// Looks through the files of the store, so do not call it all the time.
    pub fn poll_spill(&mut self, pages: &mut PageMetaTable) -> Result<bool, String> {
        self.drain_spill(pages, false)
    }

    /// [`Self::poll_spill`] that waits for the end. Then no spill is pending, even if it failed.
    pub fn finish_spill(&mut self, pages: &mut PageMetaTable) -> Result<(), String> {
        self.drain_spill(pages, true).map(|_| ())
    }

    fn drain_spill(&mut self, pages: &mut PageMetaTable, wait: bool) -> Result<bool, String> {
        let (Some(pending), Some(store)) = (self.pending.take(), self.l2.as_mut()) else {
            return Ok(true);
        };
        let mut marks = PageMarks {
            compat: pending.compat.clone(),
            pages,
        };
        let drained = if wait {
            store.finish_lru_spills(&mut marks)
        } else {
            store.poll_lru_spills(&mut marks)
        };
        match drained {
            Ok(0) if !wait => {
                self.pending = Some(pending);
                Ok(false)
            }
            Ok(_) => {
                self.stats.l2_saves += 1;
                // A snapshot taken meanwhile does not know yet where its pages are.
                let same = |e: &&mut L1Entry| e.snapshot.tokens == pending.tokens;
                if let Some(entry) = self.entries.iter_mut().find(same) {
                    entry.pages = stored_pages(pages, pending.tokens.len());
                }
                Ok(true)
            }
            Err(e) => {
                // The error need not be of the spill, which may still go on.
                if !wait && store.stats().pending_spill_bytes > 0 {
                    self.pending = Some(pending);
                }
                Err(e.to_string())
            }
        }
    }

    pub fn l2(&self) -> Option<&V2Store> {
        self.l2.as_ref()
    }

    pub(crate) fn l2_slot(&mut self) -> &mut Option<V2Store> {
        &mut self.l2
    }
}

/// Host memory of a snapshot of `tokens` tokens.
pub fn snapshot_bytes_for(layout: &NemoChonkKvLayout, tokens: usize) -> usize {
    tokens * 4 + tokens * layout.bytes_per_token() + layout.gdp_state_bytes
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::nemochonk_kv::{tiny_nemochonk_json, NemoChonkKvLayout, NEMOCHONK_PAGE_TOKENS};
    use crate::nemochonk_v2::{
        CpuDeviceEvent, CpuNemoChonkDevice, NemoChonkCompatIdentity, NemoChonkHybridAdapter,
    };
    use crate::prefix_cache::ssd_cache::page_state::PageMetaTable;
    use crate::prefix_cache::ssd_cache::v2_store::V2StoreConfig;

    fn cfg() -> NemoChonkConfig {
        NemoChonkConfig::from_json(tiny_nemochonk_json()).unwrap()
    }

    fn layout() -> NemoChonkKvLayout {
        NemoChonkKvLayout::from_config(&cfg(), 256, true).unwrap()
    }

    pub(crate) fn device(fp: [u8; 32], tokens: usize, seed: u8) -> CpuNemoChonkDevice {
        let mut device = CpuNemoChonkDevice::new(layout(), fp, true);
        if tokens > 0 {
            device.fill_prefix(tokens, seed);
        }
        device
    }

    #[test]
    fn fingerprint_changes_with_fp8_trunk_and_mtp() {
        let cfg = cfg();
        let base = checkpoint_fingerprint(&cfg, false, false, false, false);
        assert_eq!(base, checkpoint_fingerprint(&cfg, false, false, false, false));
        assert_ne!(base, checkpoint_fingerprint(&cfg, true, false, false, false));
        assert_ne!(base, checkpoint_fingerprint(&cfg, false, false, false, true));
        assert_ne!(
            checkpoint_fingerprint(&cfg, true, false, false, false),
            checkpoint_fingerprint(&cfg, true, false, false, true)
        );
    }

    #[test]
    fn fingerprint_tells_every_fp8_mode_apart() {
        let cfg = cfg();
        let modes = [false, true].map(|trunk| {
            [false, true].map(|gdp| {
                [false, true].map(|mtp| checkpoint_fingerprint(&cfg, trunk, gdp, false, mtp))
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

    /// By `fp8_trunk`, `fp8_gdp` and MTP, the last changing fastest. Printed by commit 40f8d4c,
    /// which had no fast indexer.
    const EXACT_AT_40F8D4C: [&str; 8] = [
        "f0ff181e2cc7fd6eed61e5cec97f9fb063d51097341fb872f5eb57993b88f0fb",
        "e98b28ffb8bf4f917947af6ff245253297232393db52cb38ff223f622ab85439",
        "e25362af5fc041960036f30d8193e6d4d6f3b0dbafdf90724d39596c0f9afeeb",
        "f8e186a44c3e2e5d407308e2358d1565d846ccc8027df3b3f30eaf8dab47cbf5",
        "c7d3ab6b721a327023c5ce040a79b0ae12ca9adcaf9354b63cfef311b810b65b",
        "97b54f7727d94ee449ca6a2d39861365cff502a13c55eb01abbaeb86d1edaf70",
        "10f854350c11cd98a1f4678697171ae9542f2012e6cbb76b87759eae1b296c5d",
        "c244e4c33c85a4950a5955b2dd08c9c8c90fdbee3e3d751b64ecf347ceeb7a38",
    ];

    #[test]
    fn fingerprint_tells_the_fast_indexer_apart_and_keeps_exact() {
        let cfg = cfg();
        let hex = |fp: [u8; 32]| fp.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let modes = |fast| {
            [false, true].map(|trunk| {
                [false, true].map(|gdp| {
                    [false, true].map(|mtp| checkpoint_fingerprint(&cfg, trunk, gdp, fast, mtp))
                })
            })
        };
        let (exact, fast) = (modes(false).concat().concat(), modes(true).concat().concat());
        for (got, want) in exact.iter().zip(EXACT_AT_40F8D4C) {
            assert_eq!(hex(*got), want);
        }
        let all = [exact, fast].concat();
        for (i, a) in all.iter().enumerate() {
            assert!(!all[..i].contains(a), "mode {i}");
        }
    }

    #[test]
    fn a_fast_snapshot_does_not_enter_an_exact_cache() {
        let [exact, fast] =
            [false, true].map(|fast| checkpoint_fingerprint(&cfg(), false, false, fast, true));
        for (own, other) in [(exact, fast), (fast, exact)] {
            let mut cache = NemoChonkPrefixCache::new(1 << 24, own, None).unwrap();
            let tokens: Vec<u32> = (1..=8).collect();
            let foreign = NemoChonkSnapshot::capture(&device(other, 8, 3), &tokens, other, None).unwrap();
            assert!(cache.put(foreign).is_err());
        }
    }

    #[test]
    fn l1_lru_eviction_and_longest_prefix() {
        let cfg = cfg();
        let fp = checkpoint_fingerprint(&cfg, false, false, false, true);
        let short_tokens: Vec<u32> = (1..=8).collect();
        let long_tokens: Vec<u32> = (1..=20).collect();
        let short = NemoChonkSnapshot::capture(&device(fp, 8, 1), &short_tokens, fp, None).unwrap();
        let long = NemoChonkSnapshot::capture(&device(fp, 20, 2), &long_tokens, fp, None).unwrap();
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

        let extra = NemoChonkSnapshot::capture(&device(fp, 8, 3), &(10..18).collect::<Vec<_>>(), fp, None)
            .unwrap();
        cache.put(extra).unwrap();
        assert_eq!(cache.stats().l1_evictions, 1);
        assert_eq!(cache.stored_slots(), 2);
        assert!(cache.best(&prompt).is_some());
    }

    #[test]
    fn fingerprint_mismatch_is_rejected_and_l1_roundtrip_restores_bytes() {
        let cfg = cfg();
        let fp = checkpoint_fingerprint(&cfg, false, false, false, true);
        let other = checkpoint_fingerprint(&cfg, true, false, false, true);
        let tokens: Vec<u32> = (1..=12).collect();
        let source = device(fp, 12, 7);
        let snap = NemoChonkSnapshot::capture(&source, &tokens, fp, None).unwrap();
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
        let fp = checkpoint_fingerprint(&cfg, false, false, false, true);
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

    pub(crate) struct TempStore(pub(crate) std::path::PathBuf);

    impl TempStore {
        pub(crate) fn new(name: &str) -> Self {
            let pid = std::process::id();
            let dir = std::env::temp_dir().join(format!("bare-nemochonk-{name}-{pid}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        pub(crate) fn open(&self) -> V2Store {
            V2Store::open(&self.0).unwrap()
        }
    }

    impl Drop for TempStore {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) fn pages() -> PageMetaTable {
        PageMetaTable::new(layout().max_seq_len.div_ceil(NEMOCHONK_PAGE_TOKENS))
    }

    pub(crate) fn adapter<D: NemoChonkStateDevice>(
        device: D,
        tokens: &[u32],
        pages: PageMetaTable,
    ) -> NemoChonkHybridAdapter<D> {
        let identity = NemoChonkCompatIdentity::cpu_exact(false);
        NemoChonkHybridAdapter::new(device, &cfg(), &identity, tokens.to_vec(), pages).unwrap()
    }

    /// Moves `device` from `from` to `to` tokens as decoding does: new rows, and another
    /// recurrent state.
    pub(crate) fn decode(device: &mut CpuNemoChonkDevice, from: usize, to: usize) {
        device.commit_through(to).unwrap();
        for (plane, row) in layout().plane_row_bytes().into_iter().enumerate() {
            let rows = vec![0xd0 + plane as u8; (to - from) * row];
            device.write_plane(plane, from, to - from, &rows).unwrap();
        }
        let mut gdp = device.snapshot_gdp().unwrap();
        for state in gdp.conv.iter_mut().chain(&mut gdp.ssm) {
            state.iter_mut().for_each(|b| *b = b.wrapping_mul(3) ^ 0x55);
        }
        device.restore_gdp(&gdp).unwrap();
        device.log.clear();
    }

    pub(crate) fn fp() -> [u8; 32] {
        checkpoint_fingerprint(&cfg(), false, false, false, true)
    }

    #[test]
    fn nemochonk_boundary_rewind_restores_the_state_without_copying_rows() {
        let tokens: Vec<u32> = (1..=150).collect();
        let (at_prompt, prompt) = (device(fp(), 100, 5), &tokens[..100]);
        let mut live = device(fp(), 100, 5);
        let boundary = NemoChonkPromptBoundary::capture(&live, prompt).unwrap();
        // The recurrent state is all it holds.
        assert_eq!(boundary.gdp.host_bytes(), layout().gdp_state_bytes);
        decode(&mut live, 100, 150);
        assert_ne!(live.snapshot_gdp().unwrap(), boundary.gdp);

        assert_eq!(boundary.rewind(&mut live).unwrap(), 100);
        assert_eq!(
            live.log,
            [CpuDeviceEvent::Commit(100)],
            "no row was written"
        );
        assert_eq!(live.snapshot_gdp(), at_prompt.snapshot_gdp());
        for plane in 0..layout().plane_count() {
            assert_eq!(
                live.plane_bytes(plane, 100),
                at_prompt.plane_bytes(plane, 100)
            );
        }
        assert!(NemoChonkPromptBoundary::capture(&live, &[]).is_err());
    }

    /// A ring of `RING` one-byte rows per plane, in which position `p` has slot `p % RING`.
    #[test]
    fn nemochonk_dflash2_ring_returns_to_the_boundary_after_it_wrapped() {
        const RING: usize = 8;
        for prompt in [3, 8, 21] {
            let regions = [(0u64, prompt.min(RING)), (100, prompt.min(RING))];
            let mut memory = vec![0u8; 100 + RING];
            let fill = |memory: &mut Vec<u8>, positions: Range<usize>| {
                for p in positions {
                    memory[p % RING] = p as u8 + 1;
                    memory[100 + p % RING] = p as u8 + 101;
                }
            };
            fill(&mut memory, 0..prompt);
            let want = memory.clone();
            // The memory of an older copy, of whatever size, leaves nothing behind.
            let old = NemoChonkDflash2Ring {
                context: 0..1,
                planes: vec![vec![9; 20]],
            };
            let ring = NemoChonkDflash2Ring::capture(0..prompt, &regions, Some(old), |dst, src| {
                let src = src as usize;
                dst.copy_from_slice(&memory[src..src + dst.len()]);
                Ok(())
            })
            .unwrap();

            fill(&mut memory, prompt..prompt + 30);
            assert_ne!(memory, want);
            let context = ring.restore(&regions, |dst, src| {
                memory[dst as usize..][..src.len()].copy_from_slice(src);
                Ok(())
            });
            assert_eq!(context, Ok(0..prompt));
            for p in prompt.saturating_sub(RING)..prompt {
                let slots = [p % RING, 100 + p % RING];
                assert_eq!(slots.map(|s| memory[s]), slots.map(|s| want[s]), "{p}");
            }
            assert!(ring.restore(&regions[..1], |_, _| Ok(())).is_err());
        }
    }

    #[test]
    fn nemochonk_boundary_continues_only_prompts_that_extend_it() {
        let boundary = NemoChonkPromptBoundary {
            tokens: vec![1, 2, 3],
            gdp: NemoChonkGdpSnapshot::zeroed(&layout()),
            dflash2: None,
        };
        // The answer was a thought, 7 and 8, then 9. The next prompt has the 9 only.
        let resident = [1, 2, 3, 7, 8, 9];
        assert!(boundary.continues(&[1, 2, 3, 9, 4], &resident));
        assert!(boundary.continues(&[1, 2, 3, 9], &resident[..3]));
        assert!(
            !boundary.continues(&[1, 2, 3], &resident),
            "nothing left to run"
        );
        assert!(!boundary.continues(&[1, 2], &resident));
        assert!(!boundary.continues(&[1, 2, 4, 9], &resident));
        assert!(
            !boundary.continues(&[1, 2, 3, 9], &[1, 2, 4, 9]),
            "rows are gone"
        );
        assert!(!boundary.continues(&[1, 2, 3, 9], &[]));
    }

    /// The prompt is saved from the live sequence, reuses its pages, and comes back as it was.
    #[test]
    fn nemochonk_boundary_spill_writes_no_page_twice() {
        let dir = TempStore::new("boundary-spill");
        let tokens: Vec<u32> = (1..=200).collect();
        let prompt = &tokens[..150];
        let mut live = device(fp(), 150, 5);
        let boundary = NemoChonkPromptBoundary::capture(&live, prompt).unwrap();
        decode(&mut live, 150, 200);

        let mut cache = NemoChonkPrefixCache::new(1 << 24, fp(), Some(dir.open())).unwrap();
        let segments = || std::fs::read_dir(dir.0.join("lru/seg")).unwrap().count();
        let mut turn = adapter(live, &tokens, pages());
        assert!(cache.spill_l2(&mut turn).unwrap());
        let written = segments();
        assert!(written > 0);
        assert!(!cache.spill_l2(&mut turn).unwrap(), "it is there already");
        let table = turn.page_meta_table().clone();
        let live = turn.into_device();

        let end = PromptBoundaryDevice::new(live, &boundary).unwrap();
        let snapshot = NemoChonkSnapshot::capture(&end, prompt, fp(), None).unwrap();
        let mut end = adapter(end, prompt, table);
        assert!(cache.spill_l2(&mut end).unwrap());
        assert_eq!(segments(), written, "the pages of the prompt were on disk");
        assert_eq!(cache.stats().l2_saves, 2);
        drop(cache);

        // As after a restart.
        let mut cache = NemoChonkPrefixCache::new(1 << 24, fp(), Some(dir.open())).unwrap();
        let mut restored = adapter(device(fp(), 0, 0), &[], pages());
        let stripped = [prompt, &[7, 7]].concat();
        let hit = cache.best_l2_match(&stripped, &restored.compat_spec());
        let hit = hit.unwrap();
        assert_eq!(hit.tokens, 150);
        let report = cache.restore_l2_hit(&mut restored, hit).unwrap();
        assert_eq!(report.committed_tokens, prompt);
        assert_eq!(cache.stats().l2_restores, 1);
        let from_disk = restored.into_device();
        let mut from_ram = device(fp(), 0, 0);
        snapshot.restore(&mut from_ram).unwrap();
        let want = device(fp(), 150, 5);
        for got in [&from_disk, &from_ram] {
            assert_eq!(got.snapshot_gdp(), want.snapshot_gdp());
            for (plane, row) in layout().plane_row_bytes().into_iter().enumerate() {
                let mut rows = want.plane_bytes(plane, 150);
                if plane >= 2 * layout().num_dsa {
                    // The last MTP row waits for the token after the prompt.
                    rows[149 * row..].fill(0);
                }
                assert_eq!(got.plane_bytes(plane, 150), rows, "plane {plane}");
            }
        }
    }

    #[test]
    fn nemochonk_boundary_device_is_read_only_and_ends_at_the_prompt() {
        let live = device(fp(), 20, 5);
        let boundary = NemoChonkPromptBoundary::capture(&live, &[1; 10]).unwrap();
        let mut end = PromptBoundaryDevice::new(live, &boundary).unwrap();
        let row = layout().plane_row_bytes()[0];
        assert!(end.read_plane(0, 0, 10, &mut vec![0; 10 * row]).is_ok());
        assert!(end.read_plane(0, 5, 6, &mut vec![0; 6 * row]).is_err());
        assert!(end.write_plane(0, 0, 1, &vec![0; row]).is_err());
        assert!(end.commit_through(5).is_err());
        assert!(end.restore_gdp(&boundary.gdp).is_err());
        let short = NemoChonkPromptBoundary {
            tokens: vec![1; 30],
            ..boundary.clone()
        };
        assert!(PromptBoundaryDevice::new(device(fp(), 20, 5), &short).is_err());
    }

    #[test]
    fn nemochonk_longest_prefix_wins_across_live_state_and_tiers() {
        use NemoChonkPrefixSource::{Boundary, Resident, L1};
        let dir = TempStore::new("arbitration");
        let tokens: Vec<u32> = (1..=100).collect();
        let mut cache = NemoChonkPrefixCache::new(1 << 24, fp(), Some(dir.open())).unwrap();
        let in_ram = |cache: &mut NemoChonkPrefixCache, n: usize| {
            let snap = NemoChonkSnapshot::capture(&device(fp(), n, 1), &tokens[..n], fp(), None);
            cache.put(snap.unwrap()).unwrap();
        };
        let on_disk = |cache: &mut NemoChonkPrefixCache, n: usize| {
            let mut state = adapter(device(fp(), n, 1), &tokens[..n], pages());
            assert!(cache.spill_l2(&mut state).unwrap());
        };
        let compat = adapter(device(fp(), 0, 0), &[], pages()).compat_spec();
        let first = |cache: &NemoChonkPrefixCache, resident, boundary, prompt: &[u32]| {
            let mut all = vec![(resident, Resident), (boundary, Boundary)];
            all.extend(cache.stored_prefixes(prompt, &compat));
            longest_first(all).first().copied()
        };
        assert_eq!(first(&cache, 0, 0, &tokens), None);
        in_ram(&mut cache, 40);
        on_disk(&mut cache, 70);
        assert_eq!(first(&cache, 80, 30, &tokens), Some((80, Resident)));
        assert_eq!(first(&cache, 0, 75, &tokens), Some((75, Boundary)));
        let (n, source) = first(&cache, 0, 60, &tokens).unwrap();
        assert!(n == 70 && matches!(source, NemoChonkPrefixSource::L2(hit) if hit.tokens == 70));
        in_ram(&mut cache, 90);
        assert_eq!(first(&cache, 80, 30, &tokens), Some((90, L1(1))));
        // Equal lengths go to the cheaper source.
        in_ram(&mut cache, 70);
        assert_eq!(first(&cache, 0, 0, &tokens[..80]), Some((70, L1(2))));
        assert_eq!(first(&cache, 0, 70, &tokens[..80]), Some((70, Boundary)));
        assert_eq!(first(&cache, 70, 70, &tokens[..80]), Some((70, Resident)));
        // A stored prefix must leave a token to run, and must match.
        assert_eq!(first(&cache, 0, 0, &tokens[..70]), Some((40, L1(0))));
        assert_eq!(first(&cache, 0, 0, &[9; 80]), None);
        // Another mode sees none of it on disk.
        let identity = NemoChonkCompatIdentity::cpu_exact(true);
        let other = crate::nemochonk_v2::nemochonk_compat_spec(&cfg(), &layout(), &identity);
        assert_eq!(cache.best_l2_match(&tokens, &other.unwrap()), None);
    }

    #[test]
    fn nemochonk_l1_keeps_one_snapshot_per_prefix_and_its_pages() {
        let tokens: Vec<u32> = (1..=8).collect();
        let snap = |seed| NemoChonkSnapshot::capture(&device(fp(), 8, seed), &tokens, fp(), None);
        let bytes = snap(1).unwrap().host_bytes();
        let mut cache = NemoChonkPrefixCache::new(2 * bytes, fp(), None).unwrap();
        assert!(cache.has_room(&layout(), 8));
        assert!(!cache.has_room(&layout(), 200));
        let page = PageBackingState::Backed {
            seg_uid: 3,
            slot_idx: 1,
            page_crc32c: 9,
        };
        cache.put(snap(1).unwrap()).unwrap();
        cache.put_with_pages(snap(2).unwrap(), vec![page]).unwrap();
        assert_eq!((cache.stored_slots(), cache.used_bytes()), (1, bytes));
        assert_eq!(cache.stats().l1_evictions, 0);
        assert_eq!(cache.pages(0), [page]);
        assert!(cache.pages(1).is_empty());
        let mut target = device(fp(), 0, 0);
        cache.restore(0, &mut target).unwrap();
        assert_eq!(target.snapshot_gdp(), device(fp(), 8, 2).snapshot_gdp());
        assert_eq!(cache.used_bytes(), bytes);
    }

    fn ring(byte: u8, bytes: usize) -> NemoChonkDflash2Ring {
        NemoChonkDflash2Ring {
            context: 2..12,
            planes: vec![vec![byte; bytes], vec![byte + 1; bytes]],
        }
    }

    /// A snapshot gives back the DFlash-2 ring it was made with, and none without one.
    #[test]
    fn nemochonk_snapshot_carries_the_dflash2_ring() {
        let tokens: Vec<u32> = (1..=12).collect();
        let source = device(fp(), 12, 7);
        let snap = |ring| NemoChonkSnapshot::capture(&source, &tokens, fp(), ring).unwrap();
        let (bare, full) = (snap(None), snap(Some(ring(3, 40))));
        assert_eq!(full.host_bytes(), bare.host_bytes() + 80);
        assert_ne!(full, bare);
        let mut target = device(fp(), 0, 0);
        assert_eq!(bare.restore(&mut target), Ok(None));
        assert_eq!(full.restore(&mut target), Ok(Some(&ring(3, 40))));
        assert_eq!(target.plane_bytes(0, 12), source.plane_bytes(0, 12));

        // Restored from the cache, it is the latest one, wherever it was.
        let mut cache = NemoChonkPrefixCache::new(1 << 20, fp(), None).unwrap();
        cache.put(full.clone()).unwrap();
        let other = NemoChonkSnapshot::capture(&device(fp(), 8, 1), &tokens[..8], fp(), None);
        let other = other.unwrap();
        let bytes = full.host_bytes() + other.host_bytes();
        cache.put(other).unwrap();
        assert_eq!(cache.latest_dflash2(), None);
        assert_eq!(cache.used_bytes(), bytes);
        cache.restore(0, &mut target).unwrap();
        assert_eq!(cache.latest_dflash2(), Some(&ring(3, 40)));
        cache.restore(0, &mut target).unwrap();
        assert_eq!(cache.latest_dflash2(), None);
    }

    /// A ring takes its part of the budget, but never costs the snapshot its place.
    #[test]
    fn nemochonk_l1_leaves_out_a_ring_that_does_not_fit() {
        let tokens: Vec<u32> = (1..=8).collect();
        let snap = |bytes| {
            let ring = Some(ring(1, bytes));
            NemoChonkSnapshot::capture(&device(fp(), 8, 1), &tokens, fp(), ring).unwrap()
        };
        let bare = snap(0).host_bytes();
        let mut cache = NemoChonkPrefixCache::new(bare + 100, fp(), None).unwrap();
        cache.put(snap(50)).unwrap();
        assert_eq!(cache.used_bytes(), bare + 100);
        assert!(cache.latest_dflash2().is_some());
        cache.put(snap(51)).unwrap();
        assert_eq!((cache.stored_slots(), cache.used_bytes()), (1, bare));
        assert_eq!(cache.latest_dflash2(), None);
        assert_eq!(cache.stats().rejected, 0);
    }

    #[test]
    fn nemochonk_async_spill_counts_once_its_end_was_seen() {
        let dir = TempStore::new("async-spill");
        let tokens: Vec<u32> = (1..=200).collect();
        let longer = [&tokens[..], &[7]].concat();
        let mut cache = NemoChonkPrefixCache::new(1 << 24, fp(), Some(dir.open())).unwrap();
        let mut turn = adapter(device(fp(), 200, 5), &tokens, pages());
        let compat = turn.compat_spec();
        assert!(!cache.spill_pending());
        assert!(cache.spill_l2_async(&turn).unwrap());

        // However fast the disk is, nothing shows before somebody looks.
        assert!(cache.spill_pending());
        assert_eq!(cache.best_l2_match(&longer, &compat), None);
        assert_eq!(cache.stats().l2_saves, 0);
        let unknown = stored_pages(turn.page_meta_table(), 200);
        assert_eq!(unknown.len(), 200 / NEMOCHONK_PAGE_TOKENS);
        assert!(unknown.iter().all(|p| *p == PageBackingState::Unbacked));
        let other = adapter(device(fp(), 100, 1), &[9; 100], pages());
        assert!(cache.spill_l2_async(&other).is_err(), "one at a time");
        let snapshot = NemoChonkSnapshot::capture(turn.device(), &tokens, fp(), None).unwrap();
        cache.put_with_pages(snapshot, unknown).unwrap();

        while !cache.poll_spill(turn.page_meta_table_mut()).unwrap() {
            assert!(cache.spill_pending());
            std::thread::yield_now();
        }
        assert!(!cache.spill_pending());
        assert_eq!(cache.best_l2_match(&longer, &compat).unwrap().tokens, 200);
        assert_eq!(cache.stats().l2_saves, 1);
        let known = stored_pages(turn.page_meta_table(), 200);
        assert!(known.iter().all(|p| *p != PageBackingState::Unbacked));
        assert_eq!(cache.pages(0), known, "the snapshot in RAM learns it too");
        assert!(!cache.spill_l2_async(&turn).unwrap(), "it is there already");
        assert!(!cache.spill_pending());
    }
}
