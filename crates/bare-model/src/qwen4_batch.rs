//! Qwen4 serving lanes, paged QSA storage, and turn-boundary checkpoints.

mod schedule;
pub use schedule::dispatch as dispatch_qwen4;

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bare_cuda::ffi::memory::STAGING_ALIGN;
use bare_cuda::qwen4_kernels::QsaCache;
use bare_cuda::vmm::{
    current_device_ordinal, VmmBackingMode, VmmSlab, VmmSlabConfig, VmmSlabGroup, VmmSlabStats,
};
use bare_cuda::{copy_device_async, CudaDevice, CudaStream, DeviceBuffer};
use bare_runtime::mem_guard::MemoryGuardConfig;
use bare_runtime::vmm_budget::{
    VmmBudgetPolicy, VmmBudgetTracker, VmmCommitGuard, VmmReservationHandle,
};
use serde_json::Value;

use self::schedule::{LaneSchedule, LaneWork, ScheduledLane};
use crate::prefix_cache::ssd_cache::page_state::{PageMetaTable, PageStateError, ScopedPageId};
use crate::prefix_cache::ssd_cache::{
    format::{CkptId, GuaranteeTier, SamplerWire},
    index::{Checkpoint, IndexError},
    sampler_bridge::{sampler_from_wire, sampler_to_wire, RestoredSampler},
    v2_store::{StoreError, StoreResult, V2RestoreReport, V2SaveReport, V2Selector, V2Store, V2VerifyReport},
};
use crate::qwen4_v2::{HybridPageSource, Qwen4CompatIdentity, Qwen4HybridAdapter};
use crate::qwen4_cache::{
    checkpoint_transfer, Qwen4CacheMetadata, Qwen4CacheUse, Qwen4DeviceStateView, Qwen4DrafterStateView,
    Qwen4PrefixCache, Qwen4Snapshot,
};
use crate::qwen4_protocol::{
    ChatOptions, ChatValue, Qwen4ChatEncoder, Qwen4ReasoningCounter, Qwen4StreamEvent, Qwen4StreamParser,
    Qwen4Tokenizer,
};
use crate::sampling::{sample_from_probs, sample_residual, Rng, SamplingParams, TokenHistory};
use crate::structured::{Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use crate::xray::{Proposal, Source};
use crate::{
    BareModelEngine, DFlash2Engine, DraftShortlist, Qwen4Config, SpecTargetEngine, SuffixLookup,
};

/// Host allocations during capture include both packed and unpacked copies.
pub fn snapshot_peak_bytes(view: &Qwen4DeviceStateView) -> usize {
    2 * view.payload_bytes(view.pos) + view.pos * size_of::<u32>() + view.vocab_size * size_of::<f32>()
}

/// Reserve the final vectors and the packed capture buffer before a snapshot.
pub fn prepare_snapshot(cache: &mut Qwen4PrefixCache, view: &Qwen4DeviceStateView) -> Result<(), String> {
    let payload = view.payload_bytes(view.pos);
    let retained = payload + view.pos * size_of::<u32>();
    if cache.prepare_memory(retained, snapshot_peak_bytes(view) - retained) {
        Ok(())
    } else {
        Err(format!("{} tokens need {retained} bytes plus capture scratch, budget {} bytes or insufficient free memory", view.pos, cache.capacity_bytes()))
    }
}

pub const MAX_QWEN4_LANES: usize = 16;

pub fn validate_paged_lanes(lanes: usize) -> Result<(), String> {
    if !(1..=MAX_QWEN4_LANES).contains(&lanes) {
        return Err(format!(
            "Qwen4 paged lanes must be 1..={MAX_QWEN4_LANES}, got {lanes}"
        ));
    }
    Ok(())
}
pub const DEFAULT_QWEN4_CONTEXT: usize = 262_144;
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
const KV_ROW_BYTES: usize = 2 * 256 * 2;
const VERIFY_ROWS: usize = 8;
const _: () = assert!(VERIFY_ROWS - 1 <= crate::qwen4_spec::DRAFT_POSITIONS);

fn cuda_error(error: bare_cuda::CudaError) -> String {
    error.to_string()
}

fn buffer(bytes: usize) -> Result<DeviceBuffer, String> {
    DeviceBuffer::alloc(bytes).map_err(cuda_error)
}

fn checked_size(factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |size, &n| size.checked_mul(n))
        .ok_or_else(|| "Qwen4 buffer size overflow".into())
}

/// Contiguous staging for one layer's K and V rows.
struct KvPair {
    k: DeviceBuffer,
    v: DeviceBuffer,
}

impl KvPair {
    fn new(bytes: usize) -> Result<Self, String> {
        Ok(Self {
            k: buffer(bytes)?,
            v: buffer(bytes)?,
        })
    }
}

/// Physical bytes charged to a budget, returned to it on drop.
struct CommitCharge {
    tracker: Arc<VmmBudgetTracker>,
    bytes: u64,
}

impl CommitCharge {
    fn release(&mut self, bytes: u64) {
        let freed = bytes.min(self.bytes);
        self.tracker.record_decommit(freed);
        self.bytes -= freed;
    }
}

impl Drop for CommitCharge {
    fn drop(&mut self) {
        self.release(self.bytes);
    }
}

/// Demand-paged KV slabs together with the budget that admits their growth.
///
/// Without VMM the slabs are allocated in full here, and are not charged: the startup
/// headroom check already covered them. Drop only after all GPU work on them finished.
pub(crate) struct BudgetedKvSlabs {
    // Dropped in this order, so the budget sees the memory go only once it is released.
    slabs: VmmSlabGroup,
    charge: CommitCharge,
    _reservation: Option<VmmReservationHandle>,
    max_bytes: Vec<usize>,
}

impl BudgetedKvSlabs {
    /// One slab per entry of `max_bytes`, on the current context's device.
    pub(crate) fn new(
        max_bytes: Vec<usize>,
        tracker: Arc<VmmBudgetTracker>,
    ) -> Result<Self, String> {
        let device_ordinal = current_device_ordinal().map_err(cuda_error)?;
        let device = CudaDevice::get(device_ordinal).map_err(cuda_error)?;
        let slabs = max_bytes
            .iter()
            .map(|&max_bytes| {
                let config = VmmSlabConfig {
                    device_ordinal,
                    max_bytes,
                    initial_bytes: 0,
                    granularity_bytes: None,
                    zero_on_commit: true,
                    allow_fallback: true,
                };
                VmmSlab::new(&device, config, None).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut this = Self {
            slabs: VmmSlabGroup::new(slabs),
            charge: CommitCharge { tracker, bytes: 0 },
            _reservation: None,
            max_bytes,
        };
        if this.mode() == VmmBackingMode::Vmm {
            let reserved = this.stats().reserved_bytes as u64;
            let handle = this.charge.tracker.register_reservation(reserved);
            this._reservation = Some(handle.map_err(|e| e.to_string())?);
        }
        Ok(this)
    }

    /// Commits denied by the budget these slabs are charged to.
    pub(crate) fn denied_total(&self) -> u64 {
        crate::kv_slab::vmm_denied_count(Some(self.charge.tracker.as_ref()))
    }

    /// Commits `needed[i]` bytes of slab `i`, for every slab or for none. New memory is
    /// zeroed on `stream`, so other users must wait for it.
    pub(crate) fn ensure_each(
        &mut self,
        needed: &[usize],
        stream: &CudaStream,
    ) -> Result<usize, String> {
        let tracker = &self.charge.tracker;
        let grown = self
            .slabs
            .ensure_each_committed_guarded(
                needed,
                Some(stream),
                |delta| tracker.try_reserve_commit(delta as u64),
                VmmCommitGuard::confirm,
            )
            .map_err(|e| e.to_string())?;
        self.charge.bytes += grown as u64;
        Ok(grown)
    }

    pub(crate) fn ensure_all(&mut self, needed: usize, stream: &CudaStream) -> Result<usize, String> {
        let tracker = &self.charge.tracker;
        let grown = self
            .slabs
            .ensure_all_committed_guarded(
                needed,
                Some(stream),
                |delta| tracker.try_reserve_commit(delta as u64),
                VmmCommitGuard::confirm,
            )
            .map_err(|e| e.to_string())?;
        self.charge.bytes += grown as u64;
        Ok(grown)
    }

    /// Releases memory above `keep[i]` bytes of slab `i`. `stream` must be the only one
    /// with work on the slabs.
    pub(crate) fn shrink_each(
        &mut self,
        keep: &[usize],
        stream: &CudaStream,
    ) -> Result<usize, String> {
        stream.synchronize().map_err(cuda_error)?;
        let before = self.stats().committed_bytes;
        let result = self.slabs.shrink_each_to(keep);
        // A failed shrink can still have released some slabs.
        self.charge.release((before - self.stats().committed_bytes) as u64);
        result.map_err(|e| e.to_string())
    }

    /// The most bytes that may be requested of each slab, without granule padding.
    pub(crate) fn max_bytes(&self) -> &[usize] {
        &self.max_bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.slabs.len()
    }

    /// Fixed device address of slab `i`.
    pub(crate) fn ptr(&self, i: usize) -> Option<u64> {
        self.slabs.slab(i).map(VmmSlab::device_ptr)
    }

    pub(crate) fn committed(&self, i: usize) -> usize {
        self.slabs.slab(i).map_or(0, VmmSlab::committed_bytes)
    }

    pub(crate) fn granularity(&self) -> Option<usize> {
        self.slabs.slab(0).map(VmmSlab::granularity_bytes)
    }

    pub(crate) fn stats(&self) -> VmmSlabStats {
        self.slabs.stats()
    }

    pub(crate) fn mode(&self) -> VmmBackingMode {
        self.slabs
            .slab(0)
            .map_or(VmmBackingMode::EagerFallbackUnsupported, VmmSlab::mode)
    }
}

/// Physical pages that must be committed once a lane owns `new_pages`.
fn pages_to_commit(high_water: usize, new_pages: &[i32]) -> usize {
    new_pages
        .iter()
        .fold(high_water, |pages, &phys| pages.max(phys as usize + 1))
}

/// Assigns pages to `lane` and has `commit` back every physical page below the new
/// high-water mark. If that fails, the lane and the mark are as before.
fn reserve_committed(
    slots: &mut PageSlots,
    high_water: &mut usize,
    lane: usize,
    needed: usize,
    commit: impl FnOnce(usize) -> Result<(), String>,
) -> Result<usize, String> {
    let old = slots.reserve(lane, needed)?;
    if needed > old {
        let pages = pages_to_commit(*high_water, &slots.lanes[lane][old..]);
        if let Err(error) = commit(pages) {
            slots.truncate(lane, old);
            return Err(error);
        }
        *high_water = pages;
    }
    Ok(old)
}

pub(crate) struct PageSlots {
    free: Vec<i32>,
    pub(crate) lanes: Vec<Vec<i32>>,
    max_per_lane: usize,
    /// Generation and SSD backing of each physical page. A page changes
    /// generation whenever it changes hands.
    pub(crate) meta: PageMetaTable,
}

impl PageSlots {
    pub(crate) fn new(pages: i32, lanes: usize, max_per_lane: usize) -> Self {
        Self {
            free: (0..pages).rev().collect(),
            lanes: vec![Vec::new(); lanes],
            max_per_lane,
            meta: PageMetaTable::new(pages as usize),
        }
    }

    pub(crate) fn reserve(&mut self, lane: usize, needed: usize) -> Result<usize, String> {
        let pages = self.lanes.get_mut(lane).ok_or("invalid Qwen4 lane index")?;
        let old = pages.len();
        let missing = needed.saturating_sub(old);
        if needed > self.max_per_lane {
            return Err("Qwen4 context capacity exceeded".into());
        }
        if missing > self.free.len() {
            return Err("Qwen4 KV page pool exhausted".into());
        }
        let first = self.free.len() - missing;
        // Check every slot before changing anything, so a failure is atomic.
        for &phys in &self.free[first..] {
            self.meta.current_id(phys as u32).map_err(|e| e.to_string())?;
        }
        for &phys in &self.free[first..] {
            self.meta.bump_slot(phys as u32).map_err(|e| e.to_string())?;
        }
        pages.extend(self.free.drain(first..).rev());
        Ok(old)
    }

    pub(crate) fn truncate(&mut self, lane: usize, remaining: usize) {
        let pages = &mut self.lanes[lane];
        if remaining < pages.len() {
            for &phys in &pages[remaining..] {
                let bumped = self.meta.bump_slot(phys as u32);
                debug_assert!(bumped.is_ok(), "assigned page has no metadata");
            }
            self.free.extend(pages.drain(remaining..).rev());
        }
    }

    /// Keep `rows` rows. A page cut in the middle stays assigned, but its later
    /// rows will be rewritten, so ids and backing for its old contents expire.
    pub(crate) fn truncate_rows(&mut self, lane: usize, rows: usize, page_size: usize) {
        self.truncate(lane, rows.div_ceil(page_size));
        if !rows.is_multiple_of(page_size) {
            if let Some(&phys) = self.lanes[lane].get(rows / page_size) {
                let bumped = self.meta.bump_slot(phys as u32);
                debug_assert!(bumped.is_ok(), "assigned page has no metadata");
            }
        }
    }
}

fn checkpoint_page_runs(
    pages: &[i32],
    rows: usize,
    page_size: usize,
) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    pages
        .chunk_by(|a, b| *b == a + 1)
        .scan(0, move |logical_row, run| {
            let rows_in_run = (rows - *logical_row).min(run.len() * page_size);
            let copy = (
                run[0] as usize * page_size * KV_ROW_BYTES,
                *logical_row * KV_ROW_BYTES,
                rows_in_run * KV_ROW_BYTES,
            );
            *logical_row += rows_in_run;
            Some(copy)
        })
}

/// One physical page rectangle per QSA layer. Each token consumes one row in
/// the lane's persistent table. Unassigned logical context consumes no pages.
/// Construct and operate this pool under the adapter's current CUDA context.
///
/// Slab `2 * l` holds the K pages of layer `l`, slab `2 * l + 1` its V pages. Only
/// physical pages below `high_water_pages` are backed by memory; [`Self::reserve`]
/// raises the mark before any block table names a new page.
pub struct Qwen4PagedKvPool {
    // Serialize peak scratch allocations without blocking cache hits or lane growth.
    capture: Arc<Mutex<()>>,
    kv_slabs: BudgetedKvSlabs,
    high_water_pages: usize,
    slots: PageSlots,
    d_block_tables: Vec<DeviceBuffer>,
    page_size: usize,
    max_seq_len: usize,
}

impl Qwen4PagedKvPool {
    /// A pool under the default memory limits; see [`Self::new_with_budget`].
    pub fn new(
        qsa_layers: usize,
        num_pages: usize,
        page_size: usize,
        lanes: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        let policy = VmmBudgetPolicy::from_guard_config(&MemoryGuardConfig::default(), 0);
        let budget = VmmBudgetTracker::new(policy).map_err(|e| e.to_string())?;
        Self::new_with_budget(
            qsa_layers,
            num_pages,
            page_size,
            lanes,
            max_seq_len,
            Arc::new(budget),
        )
    }

    /// A pool whose physical memory is admitted by `budget` as lanes grow.
    pub fn new_with_budget(
        qsa_layers: usize,
        num_pages: usize,
        page_size: usize,
        lanes: usize,
        max_seq_len: usize,
        budget: Arc<VmmBudgetTracker>,
    ) -> Result<Self, String> {
        if !matches!(page_size, 64 | 256)
            || !(1..=MAX_QWEN4_LANES).contains(&lanes)
            || !(1..=MAX_QWEN4_CONTEXT).contains(&max_seq_len)
            || qsa_layers == 0
            || num_pages == 0
        {
            return Err("invalid Qwen4 KV pool geometry".into());
        }
        let count = i32::try_from(num_pages).map_err(|_| "too many Qwen4 KV pages")?;
        let per_lane = max_seq_len.div_ceil(page_size);
        let bytes = checked_size(&[num_pages, page_size, KV_ROW_BYTES])?;
        let kv_slabs = BudgetedKvSlabs::new(vec![bytes; checked_size(&[2, qsa_layers])?], budget)?;
        let d_block_tables = (0..lanes)
            .map(|_| buffer(per_lane * 4))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            capture: Arc::default(),
            kv_slabs,
            high_water_pages: 0,
            slots: PageSlots::new(count, lanes, per_lane),
            d_block_tables,
            page_size,
            max_seq_len,
        })
    }

    pub fn free_pages(&self) -> usize {
        self.slots.free.len()
    }

    /// Ensure capacity before forwarding prefill, decode, or tentative verify
    /// rows. Upload completes before the block table can be consumed. The new pages
    /// are backed by memory first, or the lane keeps exactly the pages it had.
    pub fn reserve(&mut self, lane: usize, rows: usize, stream: &CudaStream) -> Result<(), String> {
        if rows > self.max_seq_len {
            return Err("Qwen4 context capacity exceeded".into());
        }
        let needed = rows.div_ceil(self.page_size);
        let page_bytes = self.page_size * KV_ROW_BYTES;
        let old = reserve_committed(
            &mut self.slots,
            &mut self.high_water_pages,
            lane,
            needed,
            |pages| self.kv_slabs.ensure_all(pages * page_bytes, stream).map(|_| ()),
        )?;
        if needed <= old {
            return Ok(());
        }
        let table = &self.slots.lanes[lane];
        let bytes: Vec<_> = table.iter().flat_map(|page| page.to_ne_bytes()).collect();
        let copy = self.d_block_tables[lane].copy_from_host(&bytes, stream);
        // This also waits for the zeroing of new granules, whose other pages may go to
        // lanes on other streams.
        let synced = stream.synchronize();
        if let Err(error) = copy.and(synced) {
            self.slots.truncate(lane, old);
            return Err(cuda_error(error));
        }
        Ok(())
    }

    /// Reclaim pages after cancellation, a rejected suffix, or lane release.
    /// The stream must be the one that last used this lane.
    pub fn truncate(
        &mut self,
        lane: usize,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if lane >= self.d_block_tables.len() {
            return Err("invalid Qwen4 lane index".into());
        }
        stream.synchronize().map_err(cuda_error)?;
        self.slots.truncate_rows(lane, rows, self.page_size);
        Ok(())
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn num_layers(&self) -> usize {
        self.kv_slabs.len() / 2
    }

    /// Reserved and committed bytes of the K and V slabs.
    pub fn vmm_stats(&self) -> VmmSlabStats {
        self.kv_slabs.stats()
    }

    /// Denied VMM commits for the K and V slabs.
    pub fn vmm_denied_total(&self) -> u64 {
        self.kv_slabs.denied_total()
    }

    pub fn backing_mode(&self) -> VmmBackingMode {
        self.kv_slabs.mode()
    }

    /// Bytes of one token's K row (or V row) in one QSA layer.
    pub fn kv_row_bytes(&self) -> usize {
        KV_ROW_BYTES
    }

    /// Physical pages of `lane` in logical order.
    pub fn lane_pages(&self, lane: usize) -> Option<&[i32]> {
        self.slots.lanes.get(lane).map(Vec::as_slice)
    }

    /// The current id of physical page `slot`.
    pub fn scoped_page_id(&self, slot: u32) -> Result<ScopedPageId, PageStateError> {
        self.slots.meta.current_id(slot)
    }

    pub fn page_meta_table(&self) -> &PageMetaTable {
        &self.slots.meta
    }

    pub fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
        &mut self.slots.meta
    }

    /// Forget that any page is backed by `seg_uid`; returns how many were.
    pub fn invalidate_segment(&mut self, seg_uid: u128) -> usize {
        self.slots.meta.invalidate_segment(seg_uid)
    }

    /// Device base addresses of the K and V page arrays of one QSA layer.
    pub fn layer_kv_ptrs(&self, layer: usize) -> Option<(u64, u64)> {
        Some((self.kv_slabs.ptr(2 * layer)?, self.kv_slabs.ptr(2 * layer + 1)?))
    }

    pub fn qsa_cache(&self, lane: usize, layer: usize) -> Option<QsaCache> {
        let (k, v) = self.layer_kv_ptrs(layer)?;
        let table = self.d_block_tables.get(lane)?;
        Some(QsaCache {
            k,
            v,
            block_table: table.as_device_ptr(),
            page_size: self.page_size as i32,
        })
    }

    fn capture_paged(
        &self,
        lane: usize,
        stream: &CudaStream,
        view: &Qwen4DeviceStateView,
        tokens: &[u32],
        metadata: &Qwen4CacheMetadata,
    ) -> Result<Qwen4Snapshot, String> {
        let rows = view.pos;
        let pages = self.slots.lanes.get(lane).ok_or("invalid Qwen4 lane index")?;
        let count = rows.div_ceil(self.page_size);
        if count > pages.len() || view.num_qsa != self.num_layers() {
            return Err("invalid Qwen4 checkpoint page geometry".into());
        }
        let pages = &pages[..count];
        let kv: Vec<_> = (0..self.num_layers()).filter_map(|l| self.layer_kv_ptrs(l)).collect();
        Qwen4Snapshot::capture_paged_on_stream(view, tokens, metadata, stream, |layer, value| {
            let (k, v) = kv[layer];
            let ptr = if value { v } else { k };
            checkpoint_page_runs(pages, rows, self.page_size)
                .map(move |(physical, logical, bytes)| (ptr + physical as u64, logical, bytes))
        })
    }

    fn transfer(
        &self,
        lane: usize,
        linear: &[KvPair],
        rows: usize,
        stream: &CudaStream,
        restore: bool,
    ) -> Result<(), String> {
        let pages = self
            .slots
            .lanes
            .get(lane)
            .ok_or("invalid Qwen4 lane index")?;
        let page_count = rows.div_ceil(self.page_size);
        if page_count > pages.len() || self.num_layers() != linear.len() {
            return Err("invalid Qwen4 checkpoint page geometry".into());
        }
        let queued = (|| {
            for (layer, contiguous) in linear.iter().enumerate() {
                let (k, v) = self.layer_kv_ptrs(layer).ok_or("invalid Qwen4 QSA layer")?;
                for (physical_offset, logical_offset, bytes) in
                    checkpoint_page_runs(&pages[..page_count], rows, self.page_size)
                {
                    for (gpu, stage) in [(k, &contiguous.k), (v, &contiguous.v)] {
                        let physical = gpu + physical_offset as u64;
                        let logical = stage.as_device_ptr() + logical_offset as u64;
                        let (dst, src) = if restore {
                            (physical, logical)
                        } else {
                            (logical, physical)
                        };
                        copy_device_async(dst, src, bytes, stream).map_err(cuda_error)?;
                    }
                }
            }
            Ok(())
        })();
        let synced = stream.synchronize().map_err(cuda_error);
        queued.and(synced)
    }
}

/// Device-owned recurrent and indexer state for one lane. The GPU backend uses
/// the addresses returned by the state view and the pool's QsaCache handles.
pub struct Qwen4LaneState {
    linear_conv: Vec<DeviceBuffer>,
    linear_ssm: Vec<DeviceBuffer>,
    ple_tokens: Vec<DeviceBuffer>,
    ple_conv: Vec<DeviceBuffer>,
    indexer_blocks: Vec<DeviceBuffer>,
    indexer_tail: Vec<DeviceBuffer>,
    logits: DeviceBuffer,
    config: Qwen4Config,
    max_seq_len: usize,
    restore_uploads: RestoreUploads,
}

#[derive(Default)]
struct RestoreUploads(AtomicBool);

impl RestoreUploads {
    fn check_idle(&self) -> Result<(), String> {
        if self.0.load(Ordering::Relaxed) {
            return Err("Qwen4 lane has unconfirmed checkpoint uploads".into());
        }
        Ok(())
    }

    fn run<T, R>(
        &self,
        staging: T,
        restore: impl FnOnce() -> Result<R, String>,
        drain: impl FnOnce() -> Result<(), String>,
    ) -> Result<(T, R), String> {
        // The codecs stage pageable uploads on the default stream. Keep the
        // destinations alive and block cold reset until these writes complete.
        self.0.store(true, Ordering::Relaxed);
        checkpoint_transfer(
            staging,
            |_| restore(),
            || {
                drain()?;
                self.0.store(false, Ordering::Relaxed);
                Ok(())
            },
        )
    }
}

impl Qwen4LaneState {
    pub fn new(config: &Qwen4Config, max_seq_len: usize) -> Result<Self, String> {
        if max_seq_len == 0
            || max_seq_len > MAX_QWEN4_CONTEXT
            || max_seq_len > config.max_position_embeddings
            || config.indexer_compress_ratio == 0
            || config.num_key_value_heads != 2
            || config.head_dim != 256
            || config.linear_key_head_dim != config.linear_value_head_dim
        {
            return Err("invalid Qwen4 lane context size".into());
        }
        let linear = config.linear_attention_layers().len();
        let qsa = config.full_attention_layers().len();
        let ple = config.ple_layer_ids.len();
        let conv = checked_size(&[config.hc_count, config.hidden_size])?;
        let alloc = |count, size| {
            (0..count)
                .map(|_| buffer(size))
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(Self {
            linear_conv: alloc(linear, checked_size(&[3, conv, 2])?)?,
            linear_ssm: alloc(
                linear,
                checked_size(&[
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                    4,
                ])?,
            )?,
            ple_tokens: alloc(ple, 2 * 4)?,
            ple_conv: alloc(ple, checked_size(&[9, conv, 2])?)?,
            indexer_blocks: alloc(
                qsa,
                checked_size(&[
                    max_seq_len.div_ceil(config.indexer_compress_ratio),
                    config.indexer_head_dim,
                    2,
                ])?,
            )?,
            indexer_tail: alloc(qsa, checked_size(&[16, config.indexer_head_dim, 2])?)?,
            logits: buffer(checked_size(&[config.vocab_size, 4])?)?,
            config: config.clone(),
            max_seq_len,
            restore_uploads: RestoreUploads::default(),
        })
    }

    pub(crate) fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Fails while earlier checkpoint uploads are not known to have completed.
    pub(crate) fn check_uploads_idle(&self) -> Result<(), String> {
        self.restore_uploads.check_idle()
    }

    /// Run default-stream uploads and wait for them. If the wait fails, the lane
    /// refuses reset and restore, because the writes may still be in flight.
    pub(crate) fn upload_checkpoint(
        &self,
        upload: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let drain = || CudaStream::synchronize_default().map_err(cuda_error);
        self.restore_uploads.run((), upload, drain).map(|_| ())
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.restore_uploads.check_idle()?;
        for slot in self
            .linear_conv
            .iter_mut()
            .chain(&mut self.linear_ssm)
            .chain(&mut self.ple_conv)
            .chain(&mut self.indexer_blocks)
            .chain(&mut self.indexer_tail)
            .chain(std::iter::once(&mut self.logits))
        {
            slot.memset_zero(stream).map_err(cuda_error)?;
        }
        stream.synchronize().map_err(cuda_error)?;
        for slot in &self.ple_tokens {
            let hist: Vec<_> = [self.config.ple_eos_token_id; 2]
                .iter()
                .flat_map(|id| id.to_ne_bytes())
                .collect();
            bare_cuda::copy_to_device_sync(slot.as_device_ptr(), &hist).map_err(cuda_error)?;
        }
        stream.synchronize().map_err(cuda_error)
    }

    /// Fixed-state addresses. K/V are described separately by the paged pool.
    /// Use the checkpoint methods to supply contiguous K/V to the cache codec.
    pub fn view(&self, pos: usize, drafter: Option<Qwen4DrafterStateView>) -> Qwen4DeviceStateView {
        let c = &self.config;
        let pointers =
            |buffers: &[DeviceBuffer]| buffers.iter().map(DeviceBuffer::as_device_ptr).collect();
        Qwen4DeviceStateView {
            pos,
            vocab_size: c.vocab_size,
            num_linear: self.linear_conv.len(),
            num_qsa: self.indexer_blocks.len(),
            num_ple: self.ple_tokens.len(),
            kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            indexer_head_dim: c.indexer_head_dim,
            indexer_compress_ratio: c.indexer_compress_ratio,
            conv_dim: c.hidden_size * c.hc_count,
            ssm_heads: c.linear_num_value_heads,
            ssm_dim: c.linear_key_head_dim,
            linear_conv_bf16: pointers(&self.linear_conv),
            linear_ssm_f32: pointers(&self.linear_ssm),
            qsa_indexer_block_keys_bf16: pointers(&self.indexer_blocks),
            qsa_indexer_raw_tail_bf16: pointers(&self.indexer_tail),
            ple_token_hist_u32: pointers(&self.ple_tokens),
            ple_conv_hist_bf16: pointers(&self.ple_conv),
            logits_ptr: self.logits.as_device_ptr(),
            drafter,
            ..Default::default()
        }
    }

    fn staging(
        &self,
        mut view: Qwen4DeviceStateView,
    ) -> Result<(Vec<KvPair>, Qwen4DeviceStateView), String> {
        if view.pos > self.max_seq_len {
            return Err("checkpoint exceeds lane context".into());
        }
        let bytes = view.pos * KV_ROW_BYTES;
        let staging: Vec<_> = (0..view.num_qsa)
            .map(|_| KvPair::new(bytes))
            .collect::<Result<_, _>>()?;
        view.qsa_k_bf16 = staging.iter().map(|p| p.k.as_device_ptr()).collect();
        view.qsa_v_bf16 = staging.iter().map(|p| p.v.as_device_ptr()).collect();
        Ok((staging, view))
    }

    pub fn store(
        &self,
        pool: &Qwen4PagedKvPool,
        lane: usize,
        stream: &CudaStream,
        cache: &mut Qwen4PrefixCache,
        tokens: &[u32],
        drafter: Option<Qwen4DrafterStateView>,
    ) -> Result<bool, String> {
        self.store_view(
            pool,
            lane,
            stream,
            cache,
            tokens,
            self.view(tokens.len(), drafter),
        )
    }

    fn store_view(
        &self,
        pool: &Qwen4PagedKvPool,
        lane: usize,
        stream: &CudaStream,
        cache: &mut Qwen4PrefixCache,
        tokens: &[u32],
        view: Qwen4DeviceStateView,
    ) -> Result<bool, String> {
        let payload = view.payload_bytes(view.pos);
        let snapshot_bytes = payload + std::mem::size_of_val(tokens);
        let staging_bytes = 2 * view.num_qsa * view.pos * KV_ROW_BYTES;
        // Capture holds one page-aligned packed payload and separate logits scratch.
        let capture_bytes = payload.next_multiple_of(STAGING_ALIGN) + view.vocab_size * size_of::<f32>();
        cache.poll_l2();
        let spill_growth = cache
            .ssd_tier()
            .and_then(|tier| tier.spill_memory(tokens.len(), payload, cache.active_adapter()));
        let ram_scratch = capture_bytes + spill_growth.map_or(0, |_| staging_bytes);
        let save_in_ram = cache.prepare_memory(snapshot_bytes, ram_scratch);
        let spill = spill_growth.is_some_and(|bytes| cache.has_headroom(staging_bytes + bytes));
        if !spill {
            if save_in_ram {
                let snapshot = pool.capture_paged(lane, stream, &view, tokens, cache.metadata())?;
                cache.put(snapshot)?;
            }
            return Ok(false);
        }

        let (staging, view) = self.staging(view)?;
        pool.transfer(lane, &staging, tokens.len(), stream, false)?;
        let spilled = cache.enqueue_l2(&view, tokens, tokens.len())?;
        // L2 may still own the snapshot, so recheck host headroom.
        if save_in_ram && cache.prepare_memory(snapshot_bytes, capture_bytes) {
            let snapshot = Qwen4Snapshot::capture_from_device(&view, tokens, cache.metadata(), None)?;
            cache.put(snapshot)?;
        }
        Ok(spilled)
    }

    pub fn restore(
        &self,
        pool: &mut Qwen4PagedKvPool,
        lane: usize,
        stream: &CudaStream,
        cache: &mut Qwen4PrefixCache,
        prompt: &[u32],
        drafter: Option<Qwen4DrafterStateView>,
    ) -> Result<Option<CacheReuse>, String> {
        self.restore_uploads.check_idle()?;
        let use_ = Qwen4CacheUse {
            min_trailing: 1,
            has_visual: false,
        };
        let l1 = cache.best(prompt, use_);
        let ram_rows = l1.map_or(0, |(_, rows)| rows);
        cache.poll_l2();
        let disk = cache
            .ssd_tier()
            .and_then(|tier| tier.restore_staging_growth(prompt, false))
            .filter(|&(rows, _)| rows > ram_rows && rows < prompt.len());
        let disk = disk.map(|(rows, growth)| (rows, Some(growth)));
        let ram = l1.map(|(_, rows)| (rows, None));
        for (rows, disk_growth) in disk.into_iter().chain(ram) {
            let view = self.view(rows, drafter.clone());
            let payload = view.payload_bytes(rows);
            let staging_bytes = 2 * view.num_qsa * rows * KV_ROW_BYTES;
            let fits = match disk_growth {
                Some(growth) => cache.has_headroom(
                    staging_bytes + growth + payload + (prompt.len() + 3 * rows) * size_of::<u32>(),
                ),
                None => {
                    let scratch = payload + view.vocab_size * size_of::<f32>() + rows * size_of::<u32>();
                    cache.prepare_restore(l1.map(|(index, _)| index), staging_bytes + scratch)
                }
            };
            if !fits {
                continue;
            }
            let (staging, mut view) = self.staging(view)?;
            pool.reserve(lane, rows, stream)?;
            let from_ssd = disk_growth.is_some();
            let (staging, restored) = self.restore_uploads.run(
                staging,
                || {
                    if from_ssd {
                        cache.restore_indexed_l2(&mut view, prompt, use_)
                    } else {
                        cache.restore_latest(&mut view).map(Some)
                    }
                },
                || CudaStream::synchronize_default().map_err(cuda_error),
            )?;
            let Some((tokens, got)) = restored else {
                return Ok(None);
            };
            if rows != got || tokens.as_slice() != &prompt[..rows] {
                return Err("cache restored an unexpected Qwen4 prefix".into());
            }
            pool.transfer(lane, &staging, rows, stream, true)?;
            return Ok(Some(CacheReuse {
                tokens: rows,
                from_ssd,
            }));
        }
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheReuse {
    pub tokens: usize,
    pub from_ssd: bool,
}

/// Resume only an explicit restore with the same sampling controls. Ordinary
/// prefix hits and requests changing the sampling policy start a new RNG.
pub fn resume_sampler(
    mut state: RestoredSampler,
    params: &SamplingParams,
    suffix: &[u32],
) -> Option<RestoredSampler> {
    let saved = &state.params;
    if saved.temperature != params.temperature
        || saved.top_p != params.top_p
        || saved.top_k != params.top_k
        || saved.seed != params.seed
        || saved.presence_penalty != params.presence_penalty
        || saved.repetition_penalty != params.repetition_penalty
    {
        return None;
    }
    state.history.extend(suffix);
    Some(state)
}

/// Checkpoint metadata follows the lane, never the current request's batch index.
pub struct LaneCheckpoint {
    pub identity: Qwen4CompatIdentity,
    pub tokens: Vec<u32>,
    pub sampler: Option<SamplerWire>,
    resume: bool,
}

// The CUDA adapter forwards this operation to the underlying paged lane.
// Boundary visits must happen before acquiring the V2 page-pool lock.
pub enum LaneOperation<'a> {
    V2(&'a mut dyn FnMut(&mut dyn HybridPageSource) -> StoreResult<()>),
    Boundary(&'a mut dyn FnMut(&dyn Qwen4ServingLane)),
}

fn visit_boundary<T>(
    lane: &mut dyn Qwen4ServingLane,
    context: Option<&LaneCheckpoint>,
    visit: impl FnOnce(&dyn Qwen4ServingLane) -> Result<T, String>,
) -> Result<T, String> {
    let Some(context) = context else {
        return visit(lane);
    };
    let mut visit = Some(visit);
    let mut result = None;
    lane.with_checkpoint(
        context,
        &mut LaneOperation::Boundary(&mut |inner| {
            result = Some(visit.take().expect("single boundary visit")(inner));
        }),
    )
    .map_err(|e| e.to_string())?;
    result.ok_or("missing Qwen4 boundary visit")?
}

impl LaneCheckpoint {
    fn clear(&mut self) {
        self.tokens.clear();
        self.resume = false;
        self.sampler = None;
    }

    fn publish(&mut self, lane: &mut dyn Qwen4ServingLane, report: &V2RestoreReport) -> StoreResult<()> {
        let tokens = &report.committed_tokens;
        if tokens.len() > lane.max_seq_len() {
            return Err(StoreError::Source("checkpoint exceeds lane context".into()));
        }
        if report.achieved_tier == GuaranteeTier::ContextOnly {
            lane.start().map_err(StoreError::Source)?;
            lane.prefill(tokens).map_err(StoreError::Source)?;
        } else {
            lane.publish_checkpoint(tokens).map_err(StoreError::Source)?;
        }
        self.tokens.clone_from(tokens);
        self.sampler = report
            .sampler
            .as_ref()
            .map(|wire| {
                let state = sampler_from_wire(wire)?;
                sampler_to_wire(
                    &state.params,
                    state.rng.as_ref(),
                    &state.history,
                    state.prompt_len,
                )
            })
            .transpose()
            .map_err(StoreError::Source)?;
        Ok(())
    }

    fn restore(
        &mut self,
        lane: &mut dyn Qwen4ServingLane,
        read: impl FnOnce(&mut dyn HybridPageSource) -> StoreResult<V2RestoreReport>,
    ) -> StoreResult<V2RestoreReport> {
        let mut read = Some(read);
        let mut restored = None;
        let mut overwritten = false;
        let result = lane
            .with_checkpoint(
                self,
                &mut LaneOperation::V2(&mut |source| {
                    let result = read.take().expect("single adapter visit")(source);
                    overwritten = result.is_ok() || source.committed_tokens().is_empty();
                    restored = Some(result?);
                    Ok(())
                }),
            )
            .and_then(|()| {
                let report = restored.ok_or(StoreError::Invalid("missing restore report"))?;
                self.publish(lane, &report)?;
                Ok(report)
            });
        if result.is_err() && overwritten {
            self.clear();
            let _ = lane.start();
        }
        result
    }

    fn spill(&self, lane: &mut dyn Qwen4ServingLane, store: &mut V2Store) -> StoreResult<bool> {
        let mut queued = false;
        lane.with_checkpoint(
            self,
            &mut LaneOperation::V2(&mut |source| {
                store.poll_lru_spills(source)?;
                queued = store.enqueue_lru_spill(source)?;
                Ok(())
            }),
        )?;
        Ok(queued)
    }
}

type LaneCache<'a> = (&'a Mutex<V2Store>, &'a mut LaneCheckpoint);

/// Model-side interface for a server adapter. CUDA adapters bind the paged
/// pool and fixed state at lane creation, then implement snapshot/restore
/// hooks that also publish the restored position to their engine.
pub trait Qwen4ServingLane: BareModelEngine + Send {
    fn with_checkpoint(&mut self, _: &LaneCheckpoint, _: &mut LaneOperation<'_>) -> StoreResult<()> {
        Err(StoreError::Invalid("checkpoint adapter unsupported"))
    }
    fn publish_checkpoint(&mut self, _: &[u32]) -> Result<(), String> {
        Err("checkpoint restore unsupported".into())
    }

    /// An observer error stops prefill before another chunk is computed.
    fn prefill_observed(
        &mut self,
        tokens: &[u32],
        _on_chunk: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<u32, String> {
        self.prefill(tokens)
    }

    fn bind_thread(&self) -> Result<(), String> {
        Ok(())
    }
    fn start(&mut self) -> Result<(), String> {
        self.reset_caches()
    }
    fn release(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn eos_ids(&self) -> &[u32];
    fn select_lora(
        &mut self,
        name: Option<&str>,
    ) -> Result<crate::lora::AdapterFingerprint, String> {
        match name {
            None => Ok(crate::lora::BASE_ADAPTER_FP),
            Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
        }
    }
    fn restore_turn(
        &mut self,
        _cache: &mut Qwen4PrefixCache,
        _prompt: &[u32],
    ) -> Result<Option<CacheReuse>, String> {
        Ok(None)
    }
    /// Paged lanes freeze mutable regions and defer append-only rows. Other
    /// engines may require a synchronous snapshot at this exact position.
    fn stage_boundary(
        &self,
        _cache: &Mutex<Qwen4PrefixCache>,
        _tokens: &[u32],
    ) -> Result<Option<PendingBoundary>, String> {
        Ok(None)
    }

    fn persist_boundary(
        &self,
        _cache: &Mutex<Qwen4PrefixCache>,
        _boundary: PendingBoundary,
        _adapter: crate::lora::AdapterFingerprint,
        _name: Option<&str>,
    ) -> Result<bool, String> {
        Err("deferred boundary unsupported".into())
    }

    fn store_turn(
        &mut self,
        _cache: &mut Qwen4PrefixCache,
        _tokens: &[u32],
    ) -> Result<bool, String> {
        Ok(false)
    }
    fn supports_suffix_lookup(&self) -> bool {
        false
    }
    fn draft_limit(&self) -> usize {
        0
    }
    fn draft(
        &mut self,
        _anchor: u32,
        _count: usize,
        _sampling: &SamplingParams,
        _rng: &mut Rng,
    ) -> Result<ServingDraft, String> {
        Ok(ServingDraft {
            tokens: Vec::new(),
            probabilities: Vec::new(),
        })
    }
    fn verify(&mut self, _tokens: &[u32]) -> Result<(), String> {
        Err("this Qwen4 lane does not expose speculative verification".into())
    }
    fn commit(&mut self, _count: usize) -> Result<(), String> {
        Err("this Qwen4 lane does not expose speculative commit".into())
    }
    fn vmm_stats(&self) -> Option<VmmSlabStats> {
        None
    }
    fn vmm_denied_total(&self) -> u64 {
        0
    }
}

pub struct ServingDraft {
    /// Proposals only, in target vocabulary order of generation. Excludes the anchor.
    pub tokens: Vec<u32>,
    /// The distribution actually used to propose each token during sampled decoding.
    pub probabilities: Vec<Vec<f32>>,
}

/// Adapter for engines whose verify logits expose all contiguous rows. The
/// paged backend may embed and use this with its own turn-state hooks.
pub struct Qwen4SpecLane<E> {
    pub engine: E,
    pub drafter: Option<DFlash2Engine>,
    pending_taps: u64,
}

impl<E: SpecTargetEngine> Qwen4SpecLane<E> {
    pub fn new(
        engine: E,
        mut drafter: Option<DFlash2Engine>,
        shortlist: Option<&DraftShortlist>,
    ) -> Result<Self, String> {
        if let (Some(draft), Some(shortlist)) = (&mut drafter, shortlist) {
            draft.attach_shortlist(&engine, shortlist)?;
        }
        Ok(Self {
            engine,
            drafter,
            pending_taps: 0,
        })
    }

    fn prefill_tapped(
        &mut self,
        tokens: &[u32],
        on_chunk: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<u32, String> {
        let drafter = &mut self.drafter;
        self.engine.prefill_with_taps(tokens, &mut |target, start, taps, count| {
            if let Some(drafter) = drafter {
                drafter.commit_context(target, taps, start, count)?;
            }
            on_chunk(count)
        })
    }
}

impl<E: SpecTargetEngine> BareModelEngine for Qwen4SpecLane<E> {
    fn model_type(&self) -> &'static str {
        self.engine.model_type()
    }
    fn eos_token_id(&self) -> u32 {
        self.engine.eos_token_id()
    }
    fn vocab_size(&self) -> usize {
        self.engine.vocab_size()
    }
    fn max_seq_len(&self) -> usize {
        self.engine.max_seq_len()
    }
    fn pos(&self) -> usize {
        self.engine.pos()
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        self.engine.prefix_reuse_len(prompt)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if self.drafter.is_some() {
            self.prefill_tapped(tokens, &mut |_| Ok(()))
        } else {
            self.engine.prefill(tokens)
        }
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.prefill(&[token])
    }
    fn logits(&self) -> &[f32] {
        self.engine.logits()
    }
}

impl<E: SpecTargetEngine + Send> Qwen4ServingLane for Qwen4SpecLane<E> {
    fn bind_thread(&self) -> Result<(), String> {
        self.engine.ctx().set_current().map_err(cuda_error)
    }
    fn prefill_observed(
        &mut self,
        tokens: &[u32],
        on_chunk: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<u32, String> {
        self.prefill_tapped(tokens, on_chunk)
    }

    fn start(&mut self) -> Result<(), String> {
        self.engine.ctx().set_current().map_err(cuda_error)?;
        self.reset_caches()
    }

    fn eos_ids(&self) -> &[u32] {
        self.engine.eos_token_ids()
    }

    fn supports_suffix_lookup(&self) -> bool {
        true
    }

    fn draft_limit(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(0, |draft| draft.cfg.block_size.saturating_sub(1))
    }

    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<ServingDraft, String> {
        let draft = self
            .drafter
            .as_mut()
            .ok_or("DFlash2 is unavailable for this lane")?;
        let pos = self.engine.pos();
        let (tokens, probabilities) = if sampling.is_greedy() {
            (
                draft.draft_block(&self.engine, anchor, pos, count)?,
                Vec::new(),
            )
        } else {
            draft.draft_block_sampled(&self.engine, anchor, pos, count, sampling, rng)?
        };
        if tokens.first() != Some(&anchor) {
            return Err("DFlash2 draft omitted its input anchor".into());
        }
        Ok(ServingDraft {
            tokens: tokens.into_iter().skip(1).collect(),
            probabilities,
        })
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<(), String> {
        let (_, taps) = self.engine.verify_block_argmax(tokens)?;
        self.pending_taps = taps;
        Ok(())
    }

    fn commit(&mut self, count: usize) -> Result<(), String> {
        let start = self.engine.pos();
        self.engine.commit_verified(count)?;
        if let Some(draft) = &mut self.drafter {
            draft.commit_context(&self.engine, self.pending_taps, start, count)?;
        }
        Ok(())
    }
}

/// Ordered JSON strings can be passed directly from the server's WireChat.
pub struct Qwen4ServeRequest<'a> {
    pub id: &'a str,
    pub messages_json: &'a str,
    pub tools_json: Option<&'a str>,
    pub tool_choice: Option<&'a Value>,
    pub effort: &'a str,
    pub schema: Option<&'a Schema>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub draft_steps: usize,
    pub suffix_lookup: bool,
    pub requested_adapter: Option<&'a str>,
}

#[derive(Debug)]
pub enum Qwen4ServingEvent {
    Start {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    OutputTokens(usize),
    PrefillTokens(usize),
    /// Cumulative generated tokens inside the `<think>` block, sent before the
    /// text they decode to whenever the count advances.
    ReasoningTokens(usize),
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
    /// The rows of the next target pass, before its verdict. Only for watchers of `bare xray`.
    Proposal(Proposal),
    /// A generated token, after its text. Only for watchers of `bare xray`.
    Token {
        id: u32,
        in_tool: bool,
    },
    /// The reply is complete. Only for watchers of `bare xray`.
    Finished,
}

type Emit<'a> = dyn FnMut(Qwen4ServingEvent) -> bool + Send + 'a;

pub struct Qwen4ServeJob<'a> {
    pub request: Qwen4ServeRequest<'a>,
    /// Return false to stop receiving events.
    pub on_event: &'a mut Emit<'a>,
}

#[derive(Debug, Default)]
pub struct Qwen4ServingStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub ssd_spilled: bool,
    pub ssd_restored: bool,
    pub completion_tokens: usize,
    pub token_ids: Vec<u32>,
    pub finish_reason: &'static str,
    pub stop_sequence: Option<String>,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub accept_rate_pct: Option<f64>,
    pub mean_k: Option<f64>,
    /// Mean accepted tokens per neural draft round, counted like `mean_k`.
    pub accepted_per_round: Option<f64>,
    /// Per-position acceptance over every verified proposal, lookup included.
    pub positions: crate::qwen4_spec::PositionAcceptance,
    /// Per-position acceptance over the rows the neural drafter proposed.
    pub drafter_positions: crate::qwen4_spec::PositionAcceptance,
    /// Exact generated tokens inside the `<think>` block (control tags included).
    pub reasoning_tokens: Option<usize>,
}

#[derive(Default)]
struct Resident {
    tokens: Vec<u32>,
    adapter: Option<String>,
}

struct Slot {
    lane: Box<dyn Qwen4ServingLane>,
    session: Option<LaneCheckpoint>,
    resident: Resident,
}

impl Slot {
    fn history(&self) -> &[u32] {
        self.session.as_ref().map_or(&self.resident.tokens, |s| &s.tokens)
    }
}

pub struct Qwen4ServingBackend {
    checkpoints: Option<Mutex<V2Store>>,
    boundary_context: Option<LaneCheckpoint>,
    lanes: Vec<Mutex<Slot>>,
    schedule: Option<LaneSchedule>,
    tokenizer: Arc<Qwen4Tokenizer>,
    token_bytes: RawTokenBytes,
    vocabulary: TokenVocabulary,
    cache: Option<Mutex<Qwen4PrefixCache>>,
    watchers: Arc<AtomicUsize>,
}

impl Qwen4ServingBackend {
    /// The HTTP protocol has no lane selector. Lane zero owns the primary
    /// conversation. Every lane still participates in automatic prefix caching.
    pub fn enable_checkpoints(&mut self, store: V2Store, identity: Qwen4CompatIdentity) {
        self.checkpoints = Some(Mutex::new(store));
        for slot in &mut self.lanes {
            slot.get_mut().unwrap().session = Some(LaneCheckpoint {
                identity: identity.clone(),
                tokens: Vec::new(),
                sampler: None,
                resume: false,
            });
        }
    }

    /// Enable paged boundary visits through the CUDA wrapper even without SSD.
    pub fn enable_paged_boundaries(&mut self, identity: Qwen4CompatIdentity) {
        self.boundary_context = Some(LaneCheckpoint {
            identity,
            tokens: Vec::new(),
            sampler: None,
            resume: false,
        });
    }

    pub fn checkpoint_store(&self) -> Option<&Mutex<V2Store>> {
        self.checkpoints.as_ref()
    }

    pub fn save_checkpoint(&mut self, tag: Option<&str>, tier: GuaranteeTier) -> StoreResult<V2SaveReport> {
        let store = self
            .checkpoints
            .as_mut()
            .ok_or(StoreError::Invalid("SSD disabled"))?
            .get_mut()
            .map_err(|_| StoreError::Invalid("checkpoint store unavailable"))?;
        let slot = self.lanes[0].get_mut().unwrap();
        let session = slot.session.as_ref().ok_or(StoreError::Invalid("SSD disabled"))?;
        if session.tokens.is_empty() {
            return Err(IndexError::CheckpointNotFound.into());
        }
        let mut saved = None;
        slot.lane.with_checkpoint(
            session,
            &mut LaneOperation::V2(&mut |source| {
                store.poll_lru_spills(source)?;
                saved = Some(store.save_pinned(source, None, tag, tier)?);
                Ok(())
            }),
        )?;
        saved.ok_or(StoreError::Invalid("missing save report"))
    }

    pub fn restore_checkpoint(
        &mut self,
        selector: V2Selector<'_>,
        tier: GuaranteeTier,
        fallback: bool,
    ) -> StoreResult<V2RestoreReport> {
        let store = self
            .checkpoints
            .as_mut()
            .ok_or(StoreError::Invalid("SSD disabled"))?
            .get_mut()
            .map_err(|_| StoreError::Invalid("checkpoint store unavailable"))?;
        let slot = self.lanes[0].get_mut().unwrap();
        let session = slot.session.as_mut().ok_or(StoreError::Invalid("SSD disabled"))?;
        let report = session.restore(slot.lane.as_mut(), |source| {
            store.restore_by_selector(selector, source, tier, fallback)
        })?;
        session.resume = report.achieved_tier == GuaranteeTier::BitwiseContinuation;
        Ok(report)
    }

    pub fn list_checkpoints(&self) -> StoreResult<Vec<Checkpoint>> {
        self.checkpoints
            .as_ref()
            .ok_or(StoreError::Invalid("SSD disabled"))?
            .lock()
            .map_err(|_| StoreError::Invalid("checkpoint store unavailable"))?
            .list_checkpoints()
    }

    pub fn verify_checkpoint(&self, selector: V2Selector<'_>) -> StoreResult<V2VerifyReport> {
        self.checkpoints
            .as_ref()
            .ok_or(StoreError::Invalid("SSD disabled"))?
            .lock()
            .map_err(|_| StoreError::Invalid("checkpoint store unavailable"))?
            .verify(selector)
    }

    pub fn unpin_checkpoint(&mut self, id: CkptId) -> StoreResult<()> {
        self.checkpoints
            .as_mut()
            .ok_or(StoreError::Invalid("SSD disabled"))?
            .get_mut()
            .map_err(|_| StoreError::Invalid("checkpoint store unavailable"))?
            .unpin_checkpoint(id)
    }

    /// Sends `Proposal` and `Token` events while the counter is above zero.
    pub fn set_xray_active(&mut self, watchers: Arc<AtomicUsize>) {
        self.watchers = watchers;
    }

    pub fn from_factory(
        model_dir: &Path,
        lanes: usize,
        cache: Option<Qwen4PrefixCache>,
        factory: impl FnMut(usize) -> Result<Box<dyn Qwen4ServingLane>, String>,
    ) -> Result<Self, String> {
        if !(1..=MAX_QWEN4_LANES).contains(&lanes) {
            return Err(format!("Qwen4 requires 1..={MAX_QWEN4_LANES} lanes"));
        }
        let tokenizer = Arc::new(Qwen4Tokenizer::from_dir(model_dir)?);
        let vocabulary = TokenVocabulary::from_dir(model_dir)?;
        let token_bytes = RawTokenBytes::from_dir(model_dir)?;
        let schedule = (lanes > 1 && std::env::var("BARE_QWEN4_PREFILL_SCHEDULE").as_deref() != Ok("0"))
            .then(|| LaneSchedule::new(lanes));
        let lanes = (0..lanes)
            .map(factory)
            .map(|result| {
                result.map(|lane| {
                    Mutex::new(Slot {
                        lane,
                        session: None,
                        resident: Resident::default(),
                    })
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            checkpoints: None,
            boundary_context: None,
            schedule,
            lanes,
            tokenizer,
            token_bytes,
            vocabulary,
            cache: cache.map(Mutex::new),
            watchers: Arc::default(),
        })
    }

    /// Called from a dependency-free server worker's startup hook.
    pub fn pin_worker_to_performance_cores() {
        let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
    }

    pub fn tokenizer(&self) -> Arc<Qwen4Tokenizer> {
        self.tokenizer.clone()
    }

    /// Shared paged-pool VMM accounting. Every lane holds the same
    /// `Arc<Mutex<Qwen4PagedKvPool>>`, so lane 0 is sufficient.
    pub fn vmm_stats(&self) -> Option<VmmSlabStats> {
        self.lanes
            .iter()
            .find_map(|l| l.try_lock().ok()?.lane.vmm_stats())
    }

    /// Denied VMM commits of the pool that [`Self::vmm_stats`] reports.
    pub fn vmm_denied_total(&self) -> u64 {
        self.lanes
            .iter()
            .find_map(|l| {
                let slot = l.try_lock().ok()?;
                slot.lane.vmm_stats().map(|_| slot.lane.vmm_denied_total())
            })
            .unwrap_or(0)
    }

    pub fn count_tokens(&self, request: &Qwen4ServeRequest<'_>) -> Result<usize, String> {
        Ok(prompt_plan(&self.tokenizer, request)?.tokens.len())
    }

    /// Each worker owns one target lane for the duration of its request.
    /// Event callbacks can end their lane without signalling any other worker.
    pub fn serve_batch(
        &mut self,
        jobs: Vec<Qwen4ServeJob<'_>>,
    ) -> Result<Vec<Result<Qwen4ServingStats, String>>, String> {
        self.serve_batch_with_completion(jobs, |_, result| result)
    }

    /// Runs `on_complete` on each lane's worker after the lane finishes, and
    /// returns the callback results in job order once the batch has joined.
    pub fn serve_batch_with_completion<T: Send>(
        &mut self,
        jobs: Vec<Qwen4ServeJob<'_>>,
        on_complete: impl Fn(usize, Result<Qwen4ServingStats, String>) -> T + Sync,
    ) -> Result<Vec<T>, String> {
        self.serve_batch_inner(jobs, false, |_| false, on_complete)
    }

    /// Runs a batch with coordinated GPU steps and cancellation checks at step
    /// boundaries. Event callbacks must return promptly without waiting on
    /// other lanes. Use `serve_batch_with_completion` for independent workers.
    pub fn serve_batch_with_cancellation<T: Send>(
        &mut self,
        jobs: Vec<Qwen4ServeJob<'_>>,
        is_cancelled: impl Fn(usize) -> bool + Sync,
        on_complete: impl Fn(usize, Result<Qwen4ServingStats, String>) -> T + Sync,
    ) -> Result<Vec<T>, String> {
        let coordinated = std::env::var("BARE_QWEN4_PREFILL_SCHEDULE").as_deref() != Ok("0");
        self.serve_batch_inner(jobs, coordinated, is_cancelled, on_complete)
    }

    fn serve_batch_inner<T: Send>(
        &mut self,
        jobs: Vec<Qwen4ServeJob<'_>>,
        coordinated: bool,
        is_cancelled: impl Fn(usize) -> bool + Sync,
        on_complete: impl Fn(usize, Result<Qwen4ServingStats, String>) -> T + Sync,
    ) -> Result<Vec<T>, String> {
        if jobs.len() > self.lanes.len() {
            return Err("Qwen4 batch exceeds configured lanes".into());
        }
        let backend = &*self;
        let on_complete = &on_complete;
        let is_cancelled = &is_cancelled;
        let mut idle: Vec<_> = (0..self.lanes.len()).collect();
        Ok(std::thread::scope(|scope| {
            let workers: Vec<_> = jobs
                .into_iter()
                .enumerate()
                .map(|(index, job)| {
                    let plan = backend.prepare(&job.request);
                    let lane = plan.as_ref().ok().map(|plan| {
                        let id = backend.preferred_lane(&idle, plan, job.request.requested_adapter);
                        idle.retain(|&other| other != id);
                        id
                    });
                    scope.spawn(move || {
                        let result = plan.and_then(|plan| {
                            backend.serve_prepared(lane.unwrap(), job, plan, coordinated, &|| {
                                is_cancelled(index)
                            })
                        });
                        on_complete(index, result)
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect()
        }))
    }

    pub fn prepare(&self, request: &Qwen4ServeRequest<'_>) -> Result<PromptPlan, String> {
        prompt_plan(&self.tokenizer, request)
    }

    pub fn preferred_lane(&self, idle: &[usize], plan: &PromptPlan, adapter: Option<&str>) -> usize {
        use std::cmp::Reverse;
        idle.iter()
            .copied()
            .max_by_key(|&id| {
                let slot = self.lanes[id].lock().unwrap_or_else(|e| e.into_inner());
                let history = slot.history();
                let shared = if slot.resident.adapter.as_deref() == adapter {
                    history
                        .iter()
                        .zip(&plan.tokens)
                        .take_while(|(a, b)| a == b)
                        .count()
                } else {
                    0
                };
                // The first boundary is the automatic effort/tools header. A
                // common chat template alone should not displace a conversation.
                let shared =
                    if shared < history.len() && !plan.boundaries.iter().skip(1).any(|&n| n <= shared) {
                        0
                    } else {
                        shared
                    };
                (
                    shared,
                    Reverse(if shared == 0 { history.len() } else { 0 }),
                    Reverse(id),
                )
            })
            .expect("at least one idle Qwen4 lane")
    }

    pub fn serve_prepared(
        &self,
        id: usize,
        job: Qwen4ServeJob<'_>,
        plan: PromptPlan,
        coordinated: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Qwen4ServingStats, String> {
        let mut slot = self.lanes[id].lock().unwrap_or_else(|e| e.into_inner());
        let Slot {
            lane,
            session,
            resident,
        } = &mut *slot;
        let run = || {
            Self::pin_worker_to_performance_cores();
            let started = Instant::now();
            let tokenizer = &self.tokenizer;
            let vocabulary = &self.vocabulary;
            let token_bytes = &self.token_bytes;
            let cache = self.cache.as_ref();
            let store = self.checkpoints.as_ref();
            let watchers = &*self.watchers;
            let turn = self
                .schedule
                .as_ref()
                .filter(|_| coordinated)
                .map(|s| s.lane(id, cancelled));
            let mut sampler = job
                .request
                .schema
                .map(|schema| {
                    StructuredSampler::for_qwen4(
                        schema,
                        vocabulary,
                        job.request.effort,
                        job.request.sampling.seed,
                    )
                })
                .transpose()?;
            let mut stops = ContentStops::default();
            let mut invalid_call = None;
            let mut output = |event| {
                if let Qwen4ServingEvent::ToolCall { ref name, .. } = event {
                    if !allows_call(job.request.tool_choice, &plan.tools, name) {
                        invalid_call = Some(format!("Qwen4 tool_choice disallows {name}"));
                        return false;
                    }
                }
                stops.emit(event, &job.request.sampling.stop, job.on_event)
            };
            let mut writer = StreamWriter::new(
                tokenizer,
                token_bytes,
                &plan.tools,
                job.request.id,
                job.request.effort != "off",
            );
            let mut decode_error = None;
            let mut reasoning = Qwen4ReasoningCounter::new(job.request.effort != "off");
            let mut emit = |delta| {
                let advanced = match &delta {
                    TokenEvent::Structured(StructuredEvent::Reasoning(_) | StructuredEvent::Boundary) => {
                        reasoning.push_reasoning();
                        true
                    }
                    TokenEvent::Token(id) => reasoning.push(*id),
                    _ => false,
                };
                if advanced && !output(Qwen4ServingEvent::ReasoningTokens(reasoning.count())) {
                    return false;
                }
                match delta {
                    TokenEvent::Start {
                        prompt_tokens,
                        cached_tokens,
                    } => output(Qwen4ServingEvent::Start {
                        prompt_tokens,
                        cached_tokens,
                    }),
                    TokenEvent::Output => output(Qwen4ServingEvent::OutputTokens(1)),
                    TokenEvent::Prefill(count) => output(Qwen4ServingEvent::PrefillTokens(count)),
                    TokenEvent::Proposal(proposal) => output(Qwen4ServingEvent::Proposal(proposal)),
                    TokenEvent::Produced(id) => {
                        let in_tool = writer.parser.in_tool_call();
                        output(Qwen4ServingEvent::Token { id, in_tool })
                    }
                    TokenEvent::Structured(event) => match event {
                        StructuredEvent::Reasoning(text) if !text.is_empty() => {
                            output(Qwen4ServingEvent::Reasoning(text))
                        }
                        StructuredEvent::Content(text) if !text.is_empty() => {
                            output(Qwen4ServingEvent::Content(text))
                        }
                        _ => true,
                    },
                    TokenEvent::Token(id) => match writer.token(id, &mut output) {
                        Ok(accepted) => accepted,
                        Err(error) => {
                            decode_error = Some(error);
                            false
                        }
                    },
                }
            };
            let mut result = run_lane(
                lane.as_mut(),
                resident,
                self.boundary_context.as_ref(),
                store.zip(session.as_mut()),
                &plan,
                &job.request,
                cache,
                sampler.as_mut(),
                started,
                turn.as_ref(),
                cancelled,
                watchers,
                &mut emit,
            )?;
            if let Some(error) = decode_error {
                return Err(error);
            }
            if watchers.load(Ordering::Relaxed) > 0 {
                output(Qwen4ServingEvent::Finished);
            }
            result.reasoning_tokens = Some(reasoning.count());
            if result.finish_reason != "cancelled" {
                writer.finish(&mut output)?;
            }
            if let Some(stop) = stops.matched {
                result.finish_reason = "stop";
                result.stop_sequence = Some(stop);
            } else if result.finish_reason != "cancelled"
                && !stops.pending.is_empty()
                && !(job.on_event)(Qwen4ServingEvent::Content(stops.pending))
            {
                result.finish_reason = "cancelled";
            }
            if let Some(error) = invalid_call {
                return Err(error);
            }
            if writer.has_tools && result.finish_reason != "cancelled" {
                result.finish_reason = "tool_calls";
            } else if plan.tools_required && result.finish_reason != "cancelled" {
                return Err("Qwen4 finished without the requested tool call".into());
            }
            Ok(result)
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .unwrap_or_else(|_| Err("Qwen4 lane panicked".into()))
    }
}

pub fn allows_call(choice: Option<&Value>, tools: &[Value], name: &str) -> bool {
    match choice {
        Some(c) if c == "none" => false,
        Some(c) if c.is_object() || c == "required" => {
            tools.iter().any(|tool| tool["function"]["name"] == name)
        }
        _ => true,
    }
}

// Model callers do not depend on bare-cli. Hold only the longest UTF-8 suffix
// that could become a delimiter on a subsequent visible content event.
#[derive(Default)]
struct ContentStops {
    pending: String,
    matched: Option<String>,
}

impl ContentStops {
    fn emit(&mut self, event: Qwen4ServingEvent, stops: &[String], send: &mut Emit<'_>) -> bool {
        if self.matched.is_some() {
            return matches!(event, Qwen4ServingEvent::Finished) && send(event);
        }
        if stops.is_empty() {
            return send(event);
        }
        let Qwen4ServingEvent::Content(text) = event else {
            return send(event);
        };
        self.pending.push_str(&text);
        let hit = stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.pending.find(s).map(|pos| (pos, s)))
            .min_by_key(|&(pos, _)| pos);
        let cut = if let Some((pos, stop)) = hit {
            self.matched = Some(stop.clone());
            pos
        } else {
            let max = stops.iter().map(String::len).max().unwrap_or_default();
            self.pending
                .char_indices()
                .rev()
                .take_while(|(i, _)| self.pending.len() - i < max)
                .filter(|(i, _)| stops.iter().any(|s| s.starts_with(&self.pending[*i..])))
                .last()
                .map_or(self.pending.len(), |(i, _)| i)
        };
        if cut > 0 && !send(Qwen4ServingEvent::Content(self.pending.drain(..cut).collect())) {
            self.matched = None;
            return false;
        }
        self.matched.is_none()
    }
}

pub struct PromptPlan {
    pub tokens: Vec<u32>,
    boundaries: Vec<usize>,
    pub tools: Vec<Value>,
    pub tools_required: bool,
}

pub fn prompt_plan(
    tokenizer: &Qwen4Tokenizer,
    request: &Qwen4ServeRequest<'_>,
) -> Result<PromptPlan, String> {
    let messages: Vec<ChatValue> =
        serde_json::from_str(request.messages_json).map_err(|e| e.to_string())?;
    let (mut ordered, mut tools) = if let Some(raw) = request.tools_json {
        let parsed: Vec<ChatValue> = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let schemas: Vec<Value> = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        (parsed, schemas)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut tools_required = false;
    match request.tool_choice {
        Some(choice) if choice == "none" => {
            ordered.clear();
            tools.clear();
        }
        Some(choice) if choice == "required" => {
            tools_required = true;
        }
        Some(choice) if choice.is_object() => {
            let name = choice["function"]["name"]
                .as_str()
                .ok_or("missing chosen tool name")?;
            let index = tools
                .iter()
                .position(|tool| tool["function"]["name"] == name)
                .ok_or("tool_choice names an undeclared tool")?;
            let selected = ordered.swap_remove(index);
            let schema = tools.swap_remove(index);
            ordered = vec![selected];
            tools = vec![schema];
            tools_required = true;
        }
        _ => {}
    }
    if tools_required && tools.is_empty() {
        return Err("required tool_choice needs tools".into());
    }
    let options = ChatOptions {
        add_generation_prompt: true,
        reasoning_effort: Some(request.effort),
        ..Default::default()
    };
    let encoder = Qwen4ChatEncoder::new(tokenizer);
    let (history, boundaries) =
        encoder.render_history_tokens(&messages, Some(&ordered), options)?;
    let tokens = encoder.render_tokens(&messages, Some(&ordered), options)?;
    if !tokens.starts_with(&history) {
        return Err("Qwen4 chat history is not a prompt prefix".into());
    }
    Ok(PromptPlan {
        tokens,
        boundaries,
        tools,
        tools_required,
    })
}

struct RawTokenBytes(Vec<Vec<u8>>);

impl RawTokenBytes {
    fn from_dir(dir: &Path) -> Result<Self, String> {
        use tokenizers::Model;
        let compat = dir.join("tokenizer-compat/tokenizer.json");
        let path = if compat.is_file() {
            compat
        } else {
            dir.join("tokenizer.json")
        };
        if !path.is_file() && dir.join("tiktoken.model").is_file() {
            return crate::qwen4_shortlist::tiktoken_pieces(dir).map(Self);
        }
        let tokenizer =
            tokenizers::Tokenizer::from_file(path).map_err(|error| error.to_string())?;
        let alphabet = crate::tokenizer::byte_level_alphabet();
        let mut bytes = vec![Vec::new(); 248_044];
        for (piece, id) in tokenizer.get_model().get_vocab() {
            if let Some(row) = bytes.get_mut(id as usize) {
                for c in piece.chars() {
                    row.push(
                        *alphabet
                            .get(&c)
                            .ok_or("invalid Qwen4 ByteLevel vocabulary")?,
                    );
                }
            }
        }
        Ok(Self(bytes))
    }
}

struct StreamWriter<'a> {
    tokenizer: &'a Qwen4Tokenizer,
    raw: &'a RawTokenBytes,
    parser: Qwen4StreamParser<'a>,
    pending: Vec<u8>,
    has_tools: bool,
}

impl<'a> StreamWriter<'a> {
    fn new(
        tokenizer: &'a Qwen4Tokenizer,
        raw: &'a RawTokenBytes,
        tools: &'a [Value],
        id: &str,
        thinking: bool,
    ) -> Self {
        Self {
            tokenizer,
            raw,
            parser: Qwen4StreamParser::new(tools, format!("call_{id}"), thinking),
            pending: Vec::new(),
            has_tools: false,
        }
    }

    fn token(&mut self, token: u32, emit: &mut Emit<'_>) -> Result<bool, String> {
        let text = if let Some(raw) = self.raw.0.get(token as usize) {
            self.pending.extend_from_slice(raw);
            let mut bytes = self.pending.as_slice();
            let mut text = String::new();
            loop {
                match std::str::from_utf8(bytes) {
                    Ok(valid) => {
                        text.push_str(valid);
                        self.pending.clear();
                        break;
                    }
                    Err(error) => {
                        let valid = error.valid_up_to();
                        text.push_str(
                            std::str::from_utf8(&bytes[..valid]).map_err(|e| e.to_string())?,
                        );
                        bytes = &bytes[valid..];
                        if let Some(invalid) = error.error_len() {
                            text.push('\u{fffd}');
                            bytes = &bytes[invalid..];
                        } else {
                            self.pending = bytes.to_vec();
                            break;
                        }
                    }
                }
            }
            text
        } else {
            let mut text = String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned();
            text.push_str(&self.tokenizer.decode(&[token])?);
            text
        };
        let events = self.parser.push(&text);
        Ok(self.events(events, emit))
    }

    fn finish(&mut self, emit: &mut Emit<'_>) -> Result<(), String> {
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            let events = self.parser.push(&String::from_utf8_lossy(&tail));
            if !self.events(events, emit) {
                return Ok(());
            }
        }
        let events = self.parser.finish();
        self.events(events, emit);
        Ok(())
    }

    fn events(&mut self, events: Vec<Qwen4StreamEvent>, emit: &mut Emit<'_>) -> bool {
        for event in events {
            let event = match event {
                Qwen4StreamEvent::Reasoning(text) => Qwen4ServingEvent::Reasoning(text),
                Qwen4StreamEvent::Content(text) => Qwen4ServingEvent::Content(text),
                Qwen4StreamEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => {
                    self.has_tools = true;
                    Qwen4ServingEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    }
                }
            };
            if !emit(event) {
                return false;
            }
        }
        true
    }
}

enum TokenEvent {
    Start {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Output,
    Prefill(usize),
    Structured(StructuredEvent),
    Token(u32),
    /// The rows of the next target pass.
    Proposal(Proposal),
    /// Follows the other events of a token.
    Produced(u32),
}

fn restore_best(
    lane: &mut dyn Qwen4ServingLane,
    session: &mut LaneCheckpoint,
    store: &Mutex<V2Store>,
    cache: Option<&Mutex<Qwen4PrefixCache>>,
    prompt: &[u32],
    name: Option<&str>,
) -> Result<Option<CacheReuse>, String> {
    let live = if lane.pos() == session.tokens.len()
        && prompt.starts_with(&session.tokens)
        && session.tokens.len() < prompt.len()
    {
        session.tokens.len()
    } else {
        0
    };
    let l1 = if let Some(cache) = cache {
        let mut cache = cache.lock().map_err(|_| "prefix cache unavailable")?;
        cache.set_active_adapter(session.identity.adapter_fp, name);
        cache
            .best(
                prompt,
                Qwen4CacheUse {
                    min_trailing: 1,
                    has_visual: false,
                },
            )
            .map_or(0, |h| h.1)
    } else {
        0
    };
    let mut store = store.lock().map_err(|_| "checkpoint store unavailable")?;
    let mut hit = None;
    lane.with_checkpoint(
        session,
        &mut LaneOperation::V2(&mut |source| {
            store.poll_lru_spills(source)?;
            hit = store.best_prefix_match(prompt, &source.compat_spec(), GuaranteeTier::KvRestore, false);
            Ok(())
        }),
    )
    .map_err(|e| e.to_string())?;
    if let Some(hit) = hit.filter(|h| h.matched_tokens > live.max(l1)) {
        let report = session
            .restore(lane, |source| {
                if let Some(id) = hit.ckpt_id {
                    store.restore_by_selector(V2Selector::Id(id), source, GuaranteeTier::KvRestore, false)
                } else {
                    store.restore_lru(
                        hit.lru_id.ok_or(StoreError::Invalid("missing LRU id"))?,
                        source,
                        GuaranteeTier::KvRestore,
                        false,
                    )
                }
            })
            .map_err(|e| e.to_string())?;
        return Ok(Some(CacheReuse {
            tokens: report.restored_tokens,
            from_ssd: true,
        }));
    }
    Ok((live > 0 && live >= l1).then_some(CacheReuse {
        tokens: live,
        from_ssd: false,
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_lane(
    lane: &mut dyn Qwen4ServingLane,
    resident: &mut Resident,
    boundary_context: Option<&LaneCheckpoint>,
    mut checkpoint: Option<LaneCache<'_>>,
    plan: &PromptPlan,
    request: &Qwen4ServeRequest<'_>,
    cache: Option<&Mutex<Qwen4PrefixCache>>,
    sampler: Option<&mut StructuredSampler<'_>>,
    started: Instant,
    turn: Option<&ScheduledLane<'_>>,
    is_cancelled: &dyn Fn() -> bool,
    watchers: &AtomicUsize,
    emit: &mut dyn FnMut(TokenEvent) -> bool,
) -> Result<Qwen4ServingStats, String> {
    if is_cancelled() {
        return Ok(Qwen4ServingStats {
            prompt_tokens: plan.tokens.len(),
            finish_reason: "cancelled",
            ..Default::default()
        });
    }
    if plan.tokens.is_empty() || plan.tokens.len() > lane.max_seq_len() {
        return Err("Qwen4 prompt exceeds lane context or is empty".into());
    }
    // Activate this request's adapter on its own lane before any state is restored or
    // computed; an unknown adapter fails the request without touching the lane.
    lane.bind_thread()?;
    let adapter = lane.select_lora(request.requested_adapter)?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut reuse = None;
        let mut resume = None;
        if let Some((store, session)) = &mut checkpoint {
            if session.identity.adapter_fp != adapter {
                session.clear();
                session.identity.adapter_fp = adapter;
            }
            if std::mem::take(&mut session.resume) && sampler.is_none() {
                if let (Some(wire), Some(suffix)) = (
                    &session.sampler,
                    plan.tokens.strip_prefix(session.tokens.as_slice()),
                ) {
                    resume = resume_sampler(sampler_from_wire(wire)?, &request.sampling, suffix);
                }
            }
            match restore_best(
                lane,
                session,
                store,
                cache,
                &plan.tokens,
                request.requested_adapter,
            ) {
                Ok(hit) => reuse = hit,
                Err(error) => eprintln!("Qwen4 v2 prefix restore failed: {error}"),
            }
        }
        if checkpoint.is_none() && resident.adapter.as_deref() == request.requested_adapter {
            let n = lane.prefix_reuse_len(&plan.tokens);
            if n > 0
                && n == lane.pos()
                && n == resident.tokens.len()
                && plan.tokens.starts_with(&resident.tokens)
            {
                let longer = if let Some(cache) = cache {
                    let mut cache = cache.lock().map_err(|_| "prefix cache unavailable")?;
                    cache.set_active_adapter(adapter, request.requested_adapter);
                    cache
                        .best(
                            &plan.tokens,
                            Qwen4CacheUse {
                                min_trailing: 1,
                                has_visual: false,
                            },
                        )
                        .is_some_and(|(_, len)| len > n)
                } else {
                    false
                };
                if !longer {
                    reuse = Some(CacheReuse {
                        tokens: n,
                        from_ssd: false,
                    });
                }
            }
        }
        if reuse.is_none() {
            lane.start()?;
        }
        let mut wire = None;
        let mut stats = run_active_lane(
            lane,
            boundary_context,
            plan,
            request,
            adapter,
            cache,
            reuse,
            resume,
            checkpoint.is_some().then_some(&mut wire),
            sampler,
            started,
            turn,
            is_cancelled,
            watchers,
            emit,
        )?;
        resident.adapter = request.requested_adapter.map(str::to_owned);
        let cancelled = stats.finish_reason == "cancelled";
        let mut tokens = plan.tokens.clone();
        tokens.extend_from_slice(&stats.token_ids);
        // Only a completed checkpoint needs the last sampled token fed back.
        if checkpoint.is_some() && !cancelled && lane.pos() + 1 == tokens.len() {
            lane.decode_step(tokens[lane.pos()])?;
        }
        if lane.pos() > tokens.len() || (checkpoint.is_some() && !cancelled && lane.pos() != tokens.len()) {
            return Err("Qwen4 committed position mismatch".to_owned());
        }
        tokens.truncate(lane.pos());
        if let Some((store, session)) = &mut checkpoint {
            session.tokens = tokens;
            session.sampler = if cancelled { None } else { wire };
            if !cancelled {
                let mut store = store.lock().map_err(|_| "checkpoint store unavailable")?;
                match session.spill(lane, &mut store) {
                    Ok(queued) => stats.ssd_spilled |= queued,
                    Err(error) => eprintln!("Qwen4 v2 spill failed: {error}"),
                }
            }
        } else {
            resident.tokens = tokens;
        }
        Ok(stats)
    }));
    if let Some(turn) = turn {
        turn.finish_prefill();
    }
    let release = if matches!(&result, Ok(Ok(_))) {
        Ok(())
    } else {
        *resident = Resident::default();
        if let Some((_, session)) = checkpoint {
            session.clear();
        }
        lane.release()
    };
    let result = result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    match (result, release) {
        (Ok(stats), Ok(())) => Ok(stats),
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}

struct Selection<'a, 'schema> {
    sampler: Option<&'a mut StructuredSampler<'schema>>,
    sampling: &'a SamplingParams,
    rng: Rng,
    eos: Vec<u32>,
    /// Penalty context for unstructured sampling; structured samplers keep their own.
    history: TokenHistory,
}

impl Selection<'_, '_> {
    fn select(
        &mut self,
        logits: &[f32],
        vocab: usize,
        proposal: Option<(u32, Option<&[f32]>)>,
    ) -> Result<u32, String> {
        if logits.len() != vocab {
            return Err("Qwen4 lane returned invalid logit width".into());
        }
        if self.sampling.is_greedy() {
            return match &mut self.sampler {
                Some(sampler) => sampler.next(logits, vocab, self.sampling),
                None => Ok(crate::engine::argmax_f32(logits) as u32),
            };
        }
        let p = match &mut self.sampler {
            Some(sampler) => sampler.probabilities(logits, vocab, self.sampling)?,
            None => self.sampling.probs(logits, vocab, &self.history, &[]),
        };
        Ok(match proposal {
            Some((candidate, None)) => {
                if candidate as usize >= p.len() {
                    return Err("lookup token outside Qwen4 vocabulary".into());
                }
                crate::sampling::sample_fixed_proposal(&p, candidate, &mut self.rng)
            }
            Some((candidate, Some(q))) => {
                let index = candidate as usize;
                if q.len() != p.len() || index >= q.len() || q[index] <= 0.0 {
                    return Err("Qwen4 drafter returned an invalid proposal distribution".into());
                }
                if self.rng.next_f32() * q[index] < p[index] {
                    candidate
                } else {
                    sample_residual(&p, q, &mut self.rng)
                }
            }
            None => sample_from_probs(&p, &mut self.rng),
        })
    }

    fn event(&mut self, token: u32) -> Result<Option<TokenEvent>, String> {
        if let Some(sampler) = &mut self.sampler {
            return Ok(Some(TokenEvent::Structured(sampler.accept(token)?)));
        }
        self.history.push(token);
        Ok((!self.eos.contains(&token)).then_some(TokenEvent::Token(token)))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_active_lane(
    lane: &mut dyn Qwen4ServingLane,
    boundary_context: Option<&LaneCheckpoint>,
    plan: &PromptPlan,
    request: &Qwen4ServeRequest<'_>,
    adapter: crate::lora::AdapterFingerprint,
    cache: Option<&Mutex<Qwen4PrefixCache>>,
    resident: Option<CacheReuse>,
    resume: Option<RestoredSampler>,
    save_sampler: Option<&mut Option<SamplerWire>>,
    sampler: Option<&mut StructuredSampler<'_>>,
    started: Instant,
    turn: Option<&ScheduledLane<'_>>,
    is_cancelled: &dyn Fn() -> bool,
    watchers: &AtomicUsize,
    emit: &mut dyn FnMut(TokenEvent) -> bool,
) -> Result<Qwen4ServingStats, String> {
    let prompt = &plan.tokens;
    let mut stats = Qwen4ServingStats {
        prompt_tokens: prompt.len(),
        finish_reason: "length",
        ..Default::default()
    };
    let reuse = if resident.is_some() { resident } else if let Some(cache) = cache {
        let mut cache = cache
            .lock()
            .map_err(|_| "Qwen4 prefix cache is unavailable")?;
        // Lanes running other adapters share this cache: scope it to this lane's adapter
        // inside the same critical section as the lookup.
        cache.set_active_adapter(adapter, request.requested_adapter);
        match lane.restore_turn(&mut cache, prompt) {
            Ok(reuse) => reuse,
            Err(error) => {
                eprintln!("Qwen4 prefix restore failed: {error}");
                lane.start()?;
                None
            }
        }
    } else {
        None
    };
    if let Some(reuse) = reuse {
        if reuse.tokens >= prompt.len() || lane.pos() != reuse.tokens {
            return Err("Qwen4 cache restore did not leave a trailing token".into());
        }
        stats.cached_tokens = reuse.tokens;
        stats.ssd_restored = reuse.from_ssd;
    }
    if !emit(TokenEvent::Start {
        prompt_tokens: prompt.len(),
        cached_tokens: stats.cached_tokens,
    }) {
        stats.finish_reason = "cancelled";
        return Ok(stats);
    }
    let prefill_work = if prompt.len() - stats.cached_tokens > crate::engine::MAX_PREFILL_B {
        LaneWork::HeavyPrefill
    } else {
        LaneWork::Interactive
    };
    let mut prefill = |lane: &mut dyn Qwen4ServingLane, tokens: &[u32]| -> Result<bool, String> {
        if is_cancelled() {
            return Ok(false);
        }
        let mut observe = |count| {
            if emit(TokenEvent::Prefill(count)) && !is_cancelled() {
                Ok(())
            } else {
                Err("Qwen4 prefill cancelled".into())
            }
        };
        let result = if let Some(turn) = turn {
            tokens.chunks(crate::engine::MAX_PREFILL_B).try_for_each(|chunk| {
                let Some(_permit) = turn.acquire(prefill_work) else {
                    return Err("Qwen4 prefill cancelled".into());
                };
                if is_cancelled() {
                    return Err("Qwen4 prefill cancelled".into());
                }
                lane.prefill_observed(chunk, &mut observe).map(|_| ())
            })
        } else {
            lane.prefill_observed(tokens, &mut observe).map(|_| ())
        };
        if (result.is_ok() && is_cancelled()) || matches!(&result, Err(e) if e == "Qwen4 prefill cancelled") {
            return Ok(false);
        }
        result.map(|()| true)
    };
    let mut start = stats.cached_tokens;
    let mut pending = None;
    if let Some((cache, &boundary)) = cache
        .zip(plan.boundaries.last())
        .filter(|(_, end)| **end > start && **end < prompt.len())
    {
        if !prefill(lane, &prompt[start..boundary])? {
            stats.finish_reason = "cancelled";
            return Ok(stats);
        }
        if is_cancelled() {
            stats.finish_reason = "cancelled";
            return Ok(stats);
        }
        match visit_boundary(lane, boundary_context, |inner| {
            inner.stage_boundary(cache, &prompt[..boundary])
        }) {
            Ok(Some(snapshot)) => pending = Some((cache, snapshot)),
            Ok(None) => {
                let mut cache = cache.lock().map_err(|_| "Qwen4 prefix cache is unavailable")?;
                cache.set_active_adapter(adapter, request.requested_adapter);
                match lane.store_turn(&mut cache, &prompt[..boundary]) {
                    Ok(spilled) => stats.ssd_spilled = spilled,
                    Err(error) => eprintln!("Qwen4 prefix store failed: {error}"),
                }
            }
            Err(error) => eprintln!("Qwen4 boundary skipped: {error}"),
        }
        start = boundary;
    }
    if !prefill(lane, &prompt[start..])? {
        stats.finish_reason = "cancelled";
        return Ok(stats);
    }

    let limit = request
        .max_new_tokens
        .min(lane.max_seq_len() - prompt.len());
    if limit == 0 {
        return Ok(stats);
    }
    let vocab = lane.vocab_size();
    let mut selection = Selection {
        sampler,
        sampling: &request.sampling,
        rng: Rng::from_seed(request.sampling.seed),
        eos: lane.eos_ids().to_vec(),
        history: TokenHistory::default(),
    };
    if request.sampling.has_penalties() {
        match &mut selection.sampler {
            Some(sampler) => sampler.set_history(request.sampling.history(prompt)),
            None => selection.history = request.sampling.history(prompt),
        }
    }
    let mut prompt_len = prompt.len() as u32;
    if let Some(state) = resume {
        selection.history = state.history;
        prompt_len = state.prompt_len;
        if let Some(rng) = state.rng {
            selection.rng = rng;
        }
    }
    let mut rng = Rng::from_seed(request.sampling.seed.map(|seed| seed ^ 0x9e3779b97f4a7c15));
    let mut lookup =
        (request.suffix_lookup && lane.supports_suffix_lookup())
            .then(|| SuffixLookup::new(prompt));
    let mut controller = crate::dspark::DraftLenController::new(request.draft_steps);
    let mut examined = 0;
    let mut accepted = 0;
    let mut proposed = 0;
    let mut spec_steps = 0;
    let first = selection.select(lane.logits(), vocab, None)?;
    let first_at = Instant::now();
    stats.ttft_ms = Some(first_at.duration_since(started).as_secs_f64() * 1_000.);
    let mut anchor = first;

    let watched = || watchers.load(Ordering::Relaxed) > 0;
    let emit_token = |emit: &mut dyn FnMut(TokenEvent) -> bool,
                      selection: &mut Selection<'_, '_>,
                      stats: &mut Qwen4ServingStats,
                      id|
     -> Result<bool, String> {
        stats.completion_tokens += 1;
        stats.token_ids.push(id);
        if !emit(TokenEvent::Output) {
            stats.finish_reason = "cancelled";
            return Ok(false);
        }
        if let Some(event) = selection.event(id)? {
            if !emit(event) {
                stats.finish_reason = "cancelled";
                return Ok(false);
            }
        }
        if watched() {
            emit(TokenEvent::Produced(id));
        }
        if selection.eos.contains(&id) {
            stats.finish_reason = "stop";
            return Ok(false);
        }
        Ok(stats.completion_tokens < limit)
    };
    if let Some(turn) = turn {
        turn.finish_prefill();
    }
    let mut running = emit_token(emit, &mut selection, &mut stats, first)?;
    if let Some(lookup) = &mut lookup {
        lookup.push_tokens(&[first]);
    }
    while running {
        let permit = turn.and_then(|turn| turn.acquire(LaneWork::Interactive));
        if is_cancelled() || (turn.is_some() && permit.is_none()) {
            stats.finish_reason = "cancelled";
            break;
        }
        let remaining = limit - stats.completion_tokens;
        let max_draft = (VERIFY_ROWS - 1).min(remaining - 1);
        let wanted = controller.current().min(lane.draft_limit()).min(max_draft);
        let local = if max_draft == 0 {
            None
        } else {
            lookup
                .as_ref()
                .and_then(|index| {
                    index
                        .propose_skip_drafter(max_draft)
                        .or_else(|| index.propose(max_draft))
                })
                .filter(|proposal| proposal.len() > wanted
                    || (!request.sampling.is_greedy() && proposal.len() == wanted))
        };
        let from_lookup = local.is_some();
        let draft = if let Some(tokens) = local {
            ServingDraft {
                tokens: tokens.to_vec(),
                probabilities: Vec::new(),
            }
        } else if wanted > 0 {
            lane.draft(anchor, wanted, &request.sampling, &mut rng)?
        } else {
            ServingDraft {
                tokens: Vec::new(),
                probabilities: Vec::new(),
            }
        };
        if draft.tokens.is_empty() {
            if watched() {
                emit(TokenEvent::Proposal(Proposal::plain(anchor)));
            }
            lane.decode_step(anchor)?;
            anchor = selection.select(lane.logits(), vocab, None)?;
            drop(permit);
            running = emit_token(emit, &mut selection, &mut stats, anchor)?;
            if let Some(lookup) = &mut lookup {
                lookup.push_tokens(&[anchor]);
            }
            continue;
        }
        if draft.tokens.len() > max_draft
            || (!from_lookup && !request.sampling.is_greedy() && draft.probabilities.len() != draft.tokens.len())
        {
            return Err(
                "Qwen4 drafter exceeded the verify budget or omitted proposal probabilities".into(),
            );
        }
        let inputs: Vec<_> = std::iter::once(anchor)
            .chain(draft.tokens.iter().copied())
            .collect();
        if watched() {
            let source = if from_lookup { Source::Lookup } else { Source::Dflash2 };
            emit(TokenEvent::Proposal(Proposal::chain(&inputs, source)));
        }
        lane.verify(&inputs)?;
        let logits = lane.logits();
        if logits.len() != inputs.len() * vocab {
            return Err(
                "Qwen4 verify logits must contain one full target distribution per row".into(),
            );
        }
        let mut produced = Vec::with_capacity(inputs.len());
        let mut matched = 0;
        let mut tested = 0;
        for (row, values) in logits.chunks_exact(vocab).enumerate() {
            let candidate = draft.tokens.get(row).copied();
            let proposal = if from_lookup {
                candidate.map(|id| (id, None))
            } else {
                candidate.zip(draft.probabilities.get(row).map(|v| Some(v.as_slice())))
            };
            let id = selection.select(values, vocab, proposal)?;
            if candidate.is_some() {
                tested += 1;
            }
            if candidate == Some(id) {
                matched += 1;
            }
            produced.push(id);
            running = emit_token(emit, &mut selection, &mut stats, id)?;
            if !running || candidate != Some(id) {
                break;
            }
        }
        lane.commit(produced.len())?;
        drop(permit);
        stats.positions.record(draft.tokens.len(), matched, tested);
        if let Some(lookup) = &mut lookup {
            lookup.push_tokens(&produced);
            if from_lookup {
                lookup.observe(matched, tested);
            }
        }
        if !from_lookup {
            stats
                .drafter_positions
                .record(draft.tokens.len(), matched, tested);
            proposed += draft.tokens.len();
            spec_steps += 1;
            examined += tested;
            accepted += matched;
            controller.observe(matched, tested);
        }
        anchor = *produced.last().ok_or("Qwen4 verify produced no tokens")?;
    }
    if let Some(wire) = save_sampler {
        if selection.sampler.is_none() {
            *wire = Some(sampler_to_wire(
                selection.sampling,
                (!selection.sampling.is_greedy()).then_some(&selection.rng),
                &selection.history,
                prompt_len,
            )?);
        }
    }
    let decode = first_at.elapsed().as_secs_f64();
    if stats.completion_tokens > 1 && decode > 0.0 {
        stats.decode_tok_s = Some((stats.completion_tokens - 1) as f64 / decode);
    }
    if examined > 0 {
        stats.accept_rate_pct = Some(100.0 * accepted as f64 / examined as f64);
    }
    if spec_steps > 0 {
        stats.mean_k = Some(proposed as f64 / spec_steps as f64);
        stats.accepted_per_round = Some(accepted as f64 / spec_steps as f64);
    }
    if let Some((cache, snapshot)) = pending {
        match visit_boundary(lane, boundary_context, |inner| {
            inner.persist_boundary(cache, snapshot, adapter, request.requested_adapter)
        }) {
            Ok(spilled) => stats.ssd_spilled = spilled,
            Err(error) => eprintln!("Qwen4 deferred prefix store failed: {error}"),
        }
    }
    Ok(stats)
}

/// Binding contract for the CUDA backend. The physical page table and fixed
/// allocations stay at the same addresses until the lane is dropped.
pub trait Qwen4PagedEngine: SpecTargetEngine + Send {
    fn bind_serving_state(
        &mut self,
        state: Qwen4DeviceStateView,
        qsa: Vec<QsaCache>,
    ) -> Result<(), String>;
    fn publish_restored_prefix(&mut self, tokens: &[u32]) -> Result<(), String>;
    /// Activates a loaded LoRA adapter for this lane's engine (`None` = base model).
    fn select_lora(&mut self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        match name {
            None => Ok(crate::lora::BASE_ADAPTER_FP),
            Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
        }
    }
}

/// The view owns copies of all mutable regions. Its K/V pointers stay empty
/// until the lane gathers its still-assigned, append-only pages after decode.
pub struct PendingBoundary {
    tokens: Vec<u32>,
    view: Qwen4DeviceStateView,
    _storage: DeviceBuffer,
}

fn boundary_bytes(view: &Qwen4DeviceStateView) -> usize {
    view.payload_bytes(view.pos) - 2 * view.num_qsa * view.pos * view.kv_heads * view.head_dim * 2
}

fn freeze_boundary(
    mut view: Qwen4DeviceStateView,
    tokens: &[u32],
    stream: &CudaStream,
) -> Result<PendingBoundary, String> {
    let size = boundary_bytes(&view);
    let (storage, ()) = checkpoint_transfer(
        buffer(size)?,
        |storage| {
            let mut offset = 0;
            let mut save = |ptr: &mut u64, bytes: usize| -> Result<(), String> {
                if bytes == 0 {
                    return Ok(());
                }
                if bytes > size - offset {
                    return Err("Qwen4 boundary size mismatch".into());
                }
                let dst = storage.as_device_ptr() + offset as u64;
                copy_device_async(dst, *ptr, bytes, stream).map_err(cuda_error)?;
                *ptr = dst;
                offset += bytes;
                Ok(())
            };
            save(&mut view.logits_ptr, view.vocab_size * 4)?;
            let ratio = view.indexer_compress_ratio.max(1);
            for (ptrs, bytes) in [
                (&mut view.linear_conv_bf16, 3 * view.conv_dim * 2),
                (
                    &mut view.linear_ssm_f32,
                    view.ssm_heads * view.ssm_dim * view.ssm_dim * 4,
                ),
                (
                    &mut view.qsa_indexer_block_keys_bf16,
                    view.pos.div_ceil(ratio) * view.indexer_head_dim * 2,
                ),
                (
                    &mut view.qsa_indexer_raw_tail_bf16,
                    (view.pos % ratio) * view.indexer_head_dim * 2,
                ),
                (&mut view.ple_token_hist_u32, 8),
                (&mut view.ple_conv_hist_bf16, 9 * view.conv_dim * 2),
            ] {
                for ptr in ptrs {
                    save(ptr, bytes)?;
                }
            }
            if let Some(d) = &mut view.drafter {
                for ptr in d.k_ptrs.iter_mut().chain(&mut d.v_ptrs) {
                    save(ptr, d.ring_len * d.row_bytes)?;
                }
            }
            if offset != size {
                return Err("Qwen4 incomplete boundary".into());
            }
            Ok(())
        },
        || stream.synchronize().map_err(cuda_error),
    )?;
    Ok(PendingBoundary {
        tokens: tokens.to_vec(),
        view,
        _storage: storage,
    })
}

/// Wires reservation, rollback, snapshots, and draft-ring persistence around
/// one engine. All instances in a serving pool share the same physical pages.
pub struct Qwen4PagedLane<E> {
    inner: Qwen4SpecLane<E>,
    state: Qwen4LaneState,
    pool: std::sync::Arc<Mutex<Qwen4PagedKvPool>>,
    slot: usize,
}

impl<E: Qwen4PagedEngine> Qwen4PagedLane<E> {
    pub fn new(
        mut inner: Qwen4SpecLane<E>,
        config: &Qwen4Config,
        pool: std::sync::Arc<Mutex<Qwen4PagedKvPool>>,
        slot: usize,
    ) -> Result<Self, String> {
        inner.engine.ctx().set_current().map_err(cuda_error)?;
        let capacity = inner.max_seq_len();
        let state = Qwen4LaneState::new(config, capacity)?;
        let qsa = {
            let pool = pool.lock().map_err(|_| "Qwen4 KV pool is unavailable")?;
            if capacity > pool.max_seq_len
                || pool.num_layers() != config.full_attention_layers().len()
            {
                return Err("Qwen4 lane differs from its KV pool".into());
            }
            (0..pool.num_layers())
                .map(|layer| {
                    pool.qsa_cache(slot, layer)
                        .ok_or_else(|| "invalid Qwen4 KV slot".to_owned())
                })
                .collect::<Result<_, _>>()?
        };
        inner.engine.bind_serving_state(state.view(0, None), qsa)?;
        Ok(Self {
            inner,
            state,
            pool,
            slot,
        })
    }

    fn reserve(&self, rows: usize) -> Result<(), String> {
        self.pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?
            .reserve(self.slot, rows, self.inner.engine.stream())
    }

    fn trim(&self, rows: usize) -> Result<(), String> {
        self.pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?
            .truncate(self.slot, rows, self.inner.engine.stream())
    }

    fn ring_view(&self) -> Option<Qwen4DrafterStateView> {
        let draft = self.inner.drafter.as_ref()?;
        let ring_len = draft.ctx_ring_len();
        let (mut k_ptrs, mut v_ptrs) = (Vec::new(), Vec::new());
        for &[(k, _), (v, _)] in draft.ssd_ctx_regions(ring_len, ring_len).as_chunks::<2>().0 {
            k_ptrs.push(k);
            v_ptrs.push(v);
        }
        Some(Qwen4DrafterStateView {
            k_ptrs,
            v_ptrs,
            ring_len,
            row_bytes: draft.cfg.num_key_value_heads * draft.cfg.head_dim * 2,
        })
    }
}

impl<E: Qwen4PagedEngine> BareModelEngine for Qwen4PagedLane<E> {
    fn model_type(&self) -> &'static str {
        self.inner.model_type()
    }
    fn eos_token_id(&self) -> u32 {
        self.inner.eos_token_id()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn pos(&self) -> usize {
        self.inner.pos()
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.inner.engine.ctx().set_current().map_err(cuda_error)?;
        self.state.restore_uploads.check_idle()?;
        self.inner.reset_caches()?;
        self.trim(0)?;
        self.state.reset(self.inner.engine.stream())?;
        if let Some(ring) = self.ring_view() {
            let zeroes = vec![0; ring.ring_len * ring.row_bytes];
            for pointer in ring.k_ptrs.into_iter().chain(ring.v_ptrs) {
                bare_cuda::copy_to_device_sync(pointer, &zeroes).map_err(cuda_error)?;
            }
        }
        Ok(())
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        self.inner.prefix_reuse_len(prompt)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.prefill_observed(tokens, &mut |_| Ok(()))
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.reserve(self.pos() + 1)?;
        self.inner.decode_step(token)
    }
    fn logits(&self) -> &[f32] {
        self.inner.logits()
    }
}

impl<E: Qwen4PagedEngine> Qwen4ServingLane for Qwen4PagedLane<E> {
    fn bind_thread(&self) -> Result<(), String> {
        self.inner.bind_thread()
    }
    fn with_checkpoint(&mut self, session: &LaneCheckpoint, op: &mut LaneOperation<'_>) -> StoreResult<()> {
        self.inner
            .engine
            .ctx()
            .set_current()
            .map_err(cuda_error)
            .map_err(StoreError::Source)?;
        let op = match op {
            LaneOperation::V2(op) => op,
            LaneOperation::Boundary(visit) => {
                visit(self);
                return Ok(());
            }
        };
        let ring = self.ring_view();
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| StoreError::Invalid("KV pool unavailable"))?;
        let mut source = Qwen4HybridAdapter::new(
            &mut pool,
            &mut self.state,
            self.slot,
            self.inner.engine.stream(),
            ring,
            &session.identity,
            session.tokens.clone(),
        )
        .map_err(StoreError::Source)?;
        source.set_sampler(session.sampler.clone());
        op(&mut source)
    }

    fn publish_checkpoint(&mut self, tokens: &[u32]) -> Result<(), String> {
        // The adapter restored the full ring through ring_view, including wraparound.
        self.inner.pending_taps = 0;
        self.inner.engine.publish_restored_prefix(tokens)
    }

    fn prefill_observed(
        &mut self,
        tokens: &[u32],
        on_chunk: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<u32, String> {
        // Allocate only the next tile. Oversized prefill slices can be many
        // QSA pages and would otherwise hold them before the backend uses them.
        let mut last = None;
        for chunk in tokens.chunks(crate::engine::MAX_PREFILL_B) {
            self.reserve(self.pos() + chunk.len())?;
            last = Some(self.inner.prefill_observed(chunk, on_chunk)?);
        }
        last.ok_or_else(|| "Qwen4 prefill requires a nonempty suffix".into())
    }
    fn release(&mut self) -> Result<(), String> {
        self.trim(0)
    }
    fn eos_ids(&self) -> &[u32] {
        self.inner.eos_ids()
    }
    fn select_lora(&mut self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        Qwen4PagedEngine::select_lora(&mut self.inner.engine, name)
    }

    fn restore_turn(
        &mut self,
        cache: &mut Qwen4PrefixCache,
        prompt: &[u32],
    ) -> Result<Option<CacheReuse>, String> {
        let drafter = self.ring_view();
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?;
        let restored = self.state.restore(
            &mut pool,
            self.slot,
            self.inner.engine.stream(),
            cache,
            prompt,
            drafter,
        )?;
        if let Some(hit) = restored {
            self.inner
                .engine
                .publish_restored_prefix(&prompt[..hit.tokens])?;
        }
        Ok(restored)
    }

    fn stage_boundary(
        &self,
        cache: &Mutex<Qwen4PrefixCache>,
        tokens: &[u32],
    ) -> Result<Option<PendingBoundary>, String> {
        let view = self.state.view(tokens.len(), self.ring_view());
        {
            let cache = cache.lock().map_err(|_| "prefix cache unavailable")?;
            if cache.ssd_tier().is_none()
                && view.payload_bytes(view.pos) + std::mem::size_of_val(tokens) > cache.capacity_bytes()
            {
                return Err("snapshot exceeds L1 budget".into());
            }
            if !cache.has_headroom(boundary_bytes(&view)) {
                return Err("insufficient boundary headroom".into());
            }
        }
        freeze_boundary(view, tokens, self.inner.engine.stream()).map(Some)
    }

    fn persist_boundary(
        &self,
        cache: &Mutex<Qwen4PrefixCache>,
        boundary: PendingBoundary,
        adapter: crate::lora::AdapterFingerprint,
        name: Option<&str>,
    ) -> Result<bool, String> {
        let PendingBoundary {
            tokens,
            view,
            _storage,
        } = boundary;
        let gate = self
            .pool
            .lock()
            .map_err(|_| "KV pool unavailable")?
            .capture
            .clone();
        let _capture = gate.lock().map_err(|_| "boundary capture unavailable")?;
        let stream = self.inner.engine.stream();
        let meta = {
            let mut cache = cache.lock().map_err(|_| "prefix cache unavailable")?;
            cache.set_active_adapter(adapter, name);
            // The legacy SSD tier owns its enqueue buffers and adapter selection.
            // HTTP serving uses the separate V2 store and takes the unlocked path.
            if cache.ssd_tier().is_some() {
                let pool = self.pool.lock().map_err(|_| "KV pool unavailable")?;
                return self
                    .state
                    .store_view(&pool, self.slot, stream, &mut cache, &tokens, view);
            }
            prepare_snapshot(&mut cache, &view)?;
            cache.metadata().clone()
        };
        // No other worker can trim or rewrite this slot until we return.
        // VMM growth preserves base addresses and assigned physical pages.
        let (pages, page_size, kv) = {
            let pool = self.pool.lock().map_err(|_| "KV pool unavailable")?;
            let n = view.pos.div_ceil(pool.page_size);
            let pages = pool
                .lane_pages(self.slot)
                .and_then(|p| p.get(..n))
                .ok_or("lost boundary pages")?;
            let kv = (0..view.num_qsa)
                .map(|i| pool.layer_kv_ptrs(i).ok_or("missing KV layer"))
                .collect::<Result<Vec<_>, _>>()?;
            (pages.to_vec(), pool.page_size, kv)
        };
        let snapshot =
            Qwen4Snapshot::capture_paged_on_stream(&view, &tokens, &meta, stream, |layer, value| {
                let (k, v) = kv[layer];
                let base = if value { v } else { k };
                checkpoint_page_runs(&pages, view.pos, page_size)
                    .map(move |(physical, logical, bytes)| (base + physical as u64, logical, bytes))
            })?;
        let mut cache = cache.lock().map_err(|_| "prefix cache unavailable")?;
        cache.set_active_adapter(adapter, name);
        cache.put(snapshot)?;
        Ok(false)
    }

    fn store_turn(&mut self, cache: &mut Qwen4PrefixCache, tokens: &[u32]) -> Result<bool, String> {
        let pool = self
            .pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?;
        self.state.store(
            &pool,
            self.slot,
            self.inner.engine.stream(),
            cache,
            tokens,
            self.ring_view(),
        )
    }

    fn supports_suffix_lookup(&self) -> bool {
        true
    }

    fn draft_limit(&self) -> usize {
        self.inner.draft_limit()
    }

    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<ServingDraft, String> {
        self.inner.draft(anchor, count, sampling, rng)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.reserve(self.pos() + tokens.len())?;
        self.inner.verify(tokens)
    }

    fn commit(&mut self, count: usize) -> Result<(), String> {
        self.inner.commit(count)?;
        self.trim(self.pos())
    }

    fn vmm_stats(&self) -> Option<VmmSlabStats> {
        self.pool.lock().ok().map(|p| p.vmm_stats())
    }

    fn vmm_denied_total(&self) -> u64 {
        self.pool.lock().map_or(0, |p| p.vmm_denied_total())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::ssd_cache::{SsdCacheConfig, SsdPrefixTier};
    use crate::qwen4_protocol::{EOS_TOKEN_IDS, THINK_CLOSE_ID};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let path = std::env::temp_dir().join(format!(
                    "bare-qwen4-batch-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(e) => panic!("{e}"),
                }
            }
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn cache_metadata() -> Qwen4CacheMetadata {
        Qwen4CacheMetadata {
            checkpoint_fingerprint: [17; 16],
            fp8_dense: false,
            w4a4_experts: false,
            tap_layer_ids: vec![1],
            tap_mode: 0,
        }
    }

    #[test]
    fn boundary_excludes_append_only_kv_but_keeps_indexer_tail_and_ring() {
        let mut view = Qwen4DeviceStateView {
            pos: 100_003,
            num_qsa: 1,
            kv_heads: 2,
            head_dim: 256,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            vocab_size: 10,
            qsa_indexer_block_keys_bf16: vec![0],
            qsa_indexer_raw_tail_bf16: vec![0],
            drafter: Some(Qwen4DrafterStateView {
                ring_len: 32,
                row_bytes: 16,
                k_ptrs: vec![0],
                v_ptrs: vec![0],
            }),
            ..Default::default()
        };
        assert_eq!(boundary_bytes(&view), 40 + (25_001 + 3) * 256 + 1024);
        assert_eq!(
            view.payload_bytes(view.pos) - boundary_bytes(&view),
            2048 * view.pos
        );
        view.pos = 4;
        let mut cache = Qwen4PrefixCache::new(100, cache_metadata(), None).unwrap();
        assert!(prepare_snapshot(&mut cache, &view)
            .unwrap_err()
            .contains("budget"));
    }

    #[test]
    fn qwen4_batch_slots_are_atomic_and_reused_without_aliasing() {
        let mut slots = PageSlots::new(6, 4, 4);
        assert_eq!(slots.free.len(), 6);
        slots.reserve(0, 3).unwrap();
        slots.reserve(1, 1).unwrap();
        assert!(slots.reserve(2, 3).is_err());
        assert!(slots.lanes[2].is_empty());
        assert!(slots.reserve(0, 5).is_err());
        slots.truncate(0, 1);
        slots.reserve(2, 4).unwrap();
        assert_eq!(slots.free.len(), 0);
        let mut allocated: Vec<_> = slots.lanes.into_iter().flatten().collect();
        allocated.sort_unstable();
        assert_eq!(allocated, [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn qwen4_pool_commits_up_to_the_highest_assigned_page() {
        assert_eq!(pages_to_commit(0, &[]), 0);
        assert_eq!(pages_to_commit(0, &[0]), 1);
        assert_eq!(pages_to_commit(3, &[1, 0]), 3);
        assert_eq!(pages_to_commit(3, &[2, 7, 4]), 8);

        let mut slots = PageSlots::new(6, 2, 4);
        let mut high = 0;
        let mut asked = Vec::new();
        let mut reserve = |slots: &mut PageSlots, high: &mut usize, lane, needed| {
            reserve_committed(slots, high, lane, needed, |pages| {
                asked.push(pages);
                Ok(())
            })
            .unwrap()
        };
        assert_eq!(reserve(&mut slots, &mut high, 0, 2), 0);
        assert_eq!(reserve(&mut slots, &mut high, 1, 1), 0);
        // Nothing new to back.
        assert_eq!(reserve(&mut slots, &mut high, 0, 1), 2);
        slots.truncate(0, 0);
        // Freed pages are reused before the mark rises again.
        assert_eq!(reserve(&mut slots, &mut high, 1, 3), 1);
        assert_eq!(reserve(&mut slots, &mut high, 1, 4), 3);
        assert_eq!(high, 4);
        assert_eq!(asked, [2, 3, 3, 4]);
    }

    #[test]
    fn qwen4_pool_commit_failure_restores_the_lane() {
        let mut slots = PageSlots::new(6, 2, 4);
        let mut high = 0;
        reserve_committed(&mut slots, &mut high, 0, 1, |_| Ok(())).unwrap();
        let (free, lanes) = (slots.free.clone(), slots.lanes.clone());
        let kept = slots.meta.current_id(lanes[0][0] as u32).unwrap();

        let denied = reserve_committed(&mut slots, &mut high, 0, 4, |pages| {
            assert_eq!(pages, 4);
            Err("denied".into())
        });
        assert_eq!(denied.unwrap_err(), "denied");
        assert_eq!((&slots.free, &slots.lanes, high), (&free, &lanes, 1));
        assert_eq!(slots.meta.current_id(kept.slot).unwrap(), kept);

        // Running out of pages is found before any memory is requested.
        assert!(reserve_committed(&mut slots, &mut high, 0, 5, |_| panic!("commit")).is_err());
        assert_eq!(reserve_committed(&mut slots, &mut high, 0, 4, |_| Ok(())).unwrap(), 1);
        assert_eq!(high, 4);
    }

    #[test]
    fn qwen4_commit_charge_returns_exactly_what_it_took() {
        let policy = VmmBudgetPolicy {
            max_mem_bytes: None,
            os_reserve_bytes: Some(0),
            fixed_resident_bytes: 0,
            max_virtual_bytes: None,
            check_live_meminfo: false,
        };
        let tracker = Arc::new(VmmBudgetTracker::new(policy).unwrap());
        // Another owner's commit must survive this one's drop.
        tracker.try_reserve_commit(10).unwrap().confirm();
        tracker.try_reserve_commit(70).unwrap().confirm();
        let mut charge = CommitCharge { tracker: Arc::clone(&tracker), bytes: 70 };
        charge.release(30);
        assert_eq!(tracker.snapshot().committed_physical_bytes, 50);
        drop(charge);
        assert_eq!(tracker.snapshot().committed_physical_bytes, 10);
    }

    #[test]
    fn qwen4_checkpoint_transfer_coalesces_adjacent_pages_in_logical_order() {
        let runs: Vec<_> = checkpoint_page_runs(&[20, 21, 22, 7, 8, 44], 357, 64).collect();
        assert_eq!(
            runs,
            vec![
                (20 * 64 * KV_ROW_BYTES, 0, 192 * KV_ROW_BYTES),
                (7 * 64 * KV_ROW_BYTES, 192 * KV_ROW_BYTES, 128 * KV_ROW_BYTES),
                (44 * 64 * KV_ROW_BYTES, 320 * KV_ROW_BYTES, 37 * KV_ROW_BYTES),
            ]
        );
    }

    #[test]
    fn qwen4_restore_waits_for_uploads_after_partial_failure() {
        use std::cell::Cell;

        let uploads = RestoreUploads::default();
        let queued = Cell::new(false);
        let drained = Cell::new(false);
        let result = uploads.run(
            (),
            || -> Result<(), String> {
                queued.set(true);
                Err("second upload failed".into())
            },
            || {
                assert!(queued.get());
                drained.set(true);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(drained.get(), "partial restore may race a cold reset");
        assert!(uploads.check_idle().is_ok());
    }

    #[test]
    fn qwen4_restore_failed_drain_blocks_cold_reset() {
        let uploads = RestoreUploads::default();
        let result = uploads.run((), || Ok(()), || Err("upload stream failed".into()));
        assert!(result.is_err());
        assert!(uploads.check_idle().is_err(), "lane could reuse unrestored state");
    }

    #[test]
    #[ignore = "requires GB10 and /tmp/qwen4-synth"]
    fn qwen4_deferred_boundary_matches_immediate_after_lane_advances() {
        let device = bare_cuda::CudaDevice::get(0).unwrap();
        let _ctx = bare_cuda::CudaContext::primary(&device).unwrap();
        let stream = CudaStream::new_non_blocking().unwrap();
        let cfg = Qwen4Config::from_dir(Path::new("/tmp/qwen4-synth")).unwrap();
        let mut pool = Qwen4PagedKvPool::new(cfg.full_attention_layers().len(), 4, 64, 2, 192).unwrap();
        pool.reserve(0, 64, &stream).unwrap();
        pool.reserve(1, 64, &stream).unwrap();
        pool.reserve(0, 65, &stream).unwrap();
        let mut state = Qwen4LaneState::new(&cfg, 192).unwrap();
        state.reset(&stream).unwrap();
        let ring = buffer(1024).unwrap();
        bare_cuda::copy_to_device_sync(ring.as_device_ptr(), &[7; 1024]).unwrap();
        let view = state.view(
            65,
            Some(Qwen4DrafterStateView {
                ring_len: 32,
                row_bytes: 16,
                k_ptrs: vec![ring.as_device_ptr()],
                v_ptrs: vec![ring.as_device_ptr() + 512],
            }),
        );
        let meta = cache_metadata();
        let tokens: Vec<_> = (0..65).collect();
        let before = pool.capture_paged(0, &stream, &view, &tokens, &meta).unwrap();
        let pending = freeze_boundary(view, &tokens, &stream).unwrap();
        pool.reserve(0, 130, &stream).unwrap();
        bare_cuda::copy_to_device_sync(ring.as_device_ptr(), &[9; 1024]).unwrap();
        bare_cuda::copy_to_device_sync(state.logits.as_device_ptr(), &[1; 4]).unwrap();
        let after = pool
            .capture_paged(0, &stream, &pending.view, &tokens, &meta)
            .unwrap();
        assert_eq!(snapshot_bytes(&before), snapshot_bytes(&after));
        assert_eq!(before.drafter_payload, after.drafter_payload);
    }

    #[test]
    fn qwen4_batch_gpu_reuses_pages_and_restores_l1_and_cold_l2() {
        let Ok(device) = bare_cuda::CudaDevice::get(0) else {
            return;
        };
        let _ctx = bare_cuda::CudaContext::primary(&device).unwrap();
        let stream = CudaStream::new_non_blocking().unwrap();
        let model_dir = Path::new("/tmp/qwen4-synth");
        if !model_dir.join("config.json").is_file() {
            return;
        }
        let config = Qwen4Config::from_dir(model_dir).unwrap();
        let layers = config.full_attention_layers().len();
        let mut pp = Qwen4PagedKvPool::new(layers, 4, 64, 2, 192).unwrap();
        assert_eq!(pp.free_pages(), 4);
        if pp.backing_mode() == VmmBackingMode::Vmm {
            assert_eq!(pp.vmm_stats().committed_bytes, 0);
        }
        pp.reserve(0, 64, &stream).unwrap();
        pp.reserve(1, 64, &stream).unwrap();
        pp.reserve(0, 65, &stream).unwrap();
        assert_eq!(pp.free_pages(), 1);
        for slot in 0..2 {
            let qsa = pp.qsa_cache(slot, 0).unwrap();
            assert_eq!(qsa.page_size, 64);
            let mut physical = [0u8; 4];
            bare_cuda::copy_from_device_sync(&mut physical, qsa.block_table).unwrap();
            assert_eq!(i32::from_ne_bytes(physical), slot as i32);
        }
        let mut state = Qwen4LaneState::new(&config, 192).unwrap();
        state.reset(&stream).unwrap();
        let (logical, contiguous) = state.staging(state.view(65, None)).unwrap();
        let wanted: Vec<_> = (0..65 * KV_ROW_BYTES)
            .map(|i| (i / 35 % 251) as u8)
            .collect();
        for layer in &logical {
            bare_cuda::copy_to_device_sync(layer.k.as_device_ptr(), &wanted).unwrap();
            bare_cuda::copy_to_device_sync(layer.v.as_device_ptr(), &wanted).unwrap();
        }
        CudaStream::synchronize_default().unwrap();
        pp.transfer(0, &logical, 65, &stream, true).unwrap();
        let dir = Scratch::new();
        let metadata = cache_metadata();
        let prefix: Vec<_> = (0..65).collect();
        let reference = Qwen4Snapshot::capture_from_device(&contiguous, &prefix, &metadata, None)
            .unwrap();
        let paged = pp.capture_paged(0, &stream, &state.view(65, None), &prefix, &metadata)
            .unwrap();
        assert_eq!(snapshot_bytes(&reference), snapshot_bytes(&paged));
        let l2_config = SsdCacheConfig::new(&dir.0, 64 << 20);
        let mut cache = Qwen4PrefixCache::new(
            64 << 20,
            metadata.clone(),
            Some(SsdPrefixTier::open(l2_config.clone(), metadata.fingerprint()).unwrap()),
        )
        .unwrap();
        assert!(state
            .store(&pp, 0, &stream, &mut cache, &prefix, None)
            .unwrap());
        pp.truncate(0, 0, &stream).unwrap();
        let mut other = Qwen4LaneState::new(&config, 192).unwrap();
        other.reset(&stream).unwrap();
        assert!(other
            .restore(&mut pp, 1, &stream, &mut cache, &prefix, None)
            .unwrap()
            .is_none());
        let mut prompt = prefix;
        prompt.push(70);
        let from_l1 = other
            .restore(&mut pp, 1, &stream, &mut cache, &prompt, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            from_l1,
            CacheReuse {
                tokens: 65,
                from_ssd: false
            }
        );
        drop(cache); // Drain the background spill before reopening the directory.
        let mut cold = Qwen4PrefixCache::new(
            0,
            metadata.clone(),
            Some(SsdPrefixTier::open(l2_config, metadata.fingerprint()).unwrap()),
        )
        .unwrap();
        pp.truncate(1, 0, &stream).unwrap();
        let from_l2 = other
            .restore(&mut pp, 0, &stream, &mut cold, &prompt, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            from_l2,
            CacheReuse {
                tokens: 65,
                from_ssd: true
            }
        );
        let (buffers, _) = other.staging(other.view(65, None)).unwrap();
        pp.transfer(0, &buffers, 65, &stream, false).unwrap();
        for layer in &buffers {
            for pointer in [&layer.k, &layer.v] {
                let mut got = vec![0; wanted.len()];
                bare_cuda::copy_from_device_sync(&mut got, pointer.as_device_ptr()).unwrap();
                assert_eq!(got, wanted);
            }
        }
        pp.truncate(0, 0, &stream).unwrap();
        assert_eq!(pp.free_pages(), 4);
    }

    /// A local ByteLevel fixture with the same ID ranges and control tokens as
    /// Qwen4. It exercises the serving tokenizer without accessing weights.
    fn tokenizer_fixture(dir: &Path) {
        use serde_json::json;
        let mut vocab = serde_json::Map::new();
        for (&character, &byte) in crate::tokenizer::byte_level_alphabet() {
            vocab.insert(character.to_string(), json!(byte));
        }
        for id in 256..248_044 {
            vocab.insert(format!("unused{id:06}"), json!(id));
        }
        let controls = [
            (248044, "<|endoftext|>"),
            (248045, "<|im_start|>"),
            (248046, "<|im_end|>"),
            (248058, "<tool_call>"),
            (248059, "</tool_call>"),
            (248068, "<think>"),
            (248069, "</think>"),
        ];
        let named: std::collections::HashMap<_, _> = controls.into_iter().collect();
        let added: Vec<_> = (248044..=248069)
            .map(|id| json!({"id":id, "content":named.get(&id).map_or_else(|| format!("<|reserved_token_{id}|>"), |name| (*name).into()),
                "special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}))
            .collect();
        let json = json!({
            "added_tokens":added,"model":{"type":"BPE","vocab":vocab,"merges":[],"ignore_merges":true},
            "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
        });
        serde_json::to_writer(
            std::fs::File::create(dir.join("tokenizer.json")).unwrap(),
            &json,
        )
        .unwrap();
    }

    struct ScriptLane {
        pos: usize,
        input_len: usize,
        generated: Vec<u32>,
        logits: Vec<f32>,
        previous: std::sync::Arc<Mutex<Vec<u32>>>,
    }

    impl BareModelEngine for ScriptLane {
        fn model_type(&self) -> &'static str {
            "qwen4_moe"
        }
        fn eos_token_id(&self) -> u32 {
            EOS_TOKEN_IDS[0]
        }
        fn vocab_size(&self) -> usize {
            248_320
        }
        fn max_seq_len(&self) -> usize {
            8192
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset_caches(&mut self) -> Result<(), String> {
            self.pos = 0;
            Ok(())
        }
        fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
            if self.pos < prompt.len() {
                self.pos
            } else {
                0
            }
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
            self.pos += tokens.len();
            let index = self.pos.saturating_sub(self.input_len);
            let token = self
                .generated
                .get(index)
                .copied()
                .unwrap_or(EOS_TOKEN_IDS[0]);
            self.logits.fill(f32::NEG_INFINITY);
            self.logits[token as usize] = 1.;
            Ok(token)
        }
        fn decode_step(&mut self, token: u32) -> Result<u32, String> {
            self.prefill(&[token])
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
    }

    impl Qwen4ServingLane for ScriptLane {
        fn prefill_observed(
            &mut self,
            tokens: &[u32],
            on_chunk: &mut dyn FnMut(usize) -> Result<(), String>,
        ) -> Result<u32, String> {
            let mut next = self.prefill(&tokens[..1])?;
            on_chunk(1)?;
            if tokens.len() > 1 {
                next = self.prefill(&tokens[1..])?;
                on_chunk(tokens.len() - 1)?;
            }
            Ok(next)
        }

        fn eos_ids(&self) -> &[u32] {
            &EOS_TOKEN_IDS
        }
        fn restore_turn(
            &mut self,
            _: &mut Qwen4PrefixCache,
            prompt: &[u32],
        ) -> Result<Option<CacheReuse>, String> {
            let previous = self.previous.lock().unwrap();
            if previous.is_empty()
                || previous.len() >= prompt.len()
                || !prompt.starts_with(&previous)
            {
                return Ok(None);
            }
            self.pos = previous.len();
            Ok(Some(CacheReuse {
                tokens: self.pos,
                from_ssd: false,
            }))
        }
        fn store_turn(&mut self, _: &mut Qwen4PrefixCache, prompt: &[u32]) -> Result<bool, String> {
            *self.previous.lock().unwrap() = prompt.to_vec();
            Ok(false)
        }
    }

    /// Greedy target whose argmax after consuming `p` tokens is `1000 + p`,
    /// with a drafter that is right on its first two positions and wrong after.
    struct SpecScriptLane {
        pos: usize,
        rows: usize,
        logits: Vec<f32>,
    }

    impl SpecScriptLane {
        const VOCAB: usize = 4096;
        fn next(pos: usize) -> u32 {
            1000 + pos as u32
        }
        fn fill(&mut self, rows: usize) {
            self.rows = rows;
            self.logits.clear();
            self.logits.resize(rows * Self::VOCAB, f32::NEG_INFINITY);
            for row in 0..rows {
                self.logits[row * Self::VOCAB + Self::next(self.pos + row + 1) as usize] = 1.;
            }
        }
    }

    impl BareModelEngine for SpecScriptLane {
        fn model_type(&self) -> &'static str {
            "qwen4_moe"
        }
        fn eos_token_id(&self) -> u32 {
            EOS_TOKEN_IDS[0]
        }
        fn vocab_size(&self) -> usize {
            Self::VOCAB
        }
        fn max_seq_len(&self) -> usize {
            8192
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset_caches(&mut self) -> Result<(), String> {
            self.pos = 0;
            Ok(())
        }
        fn prefix_reuse_len(&self, _: &[u32]) -> usize {
            0
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
            self.pos += tokens.len() - 1;
            self.fill(1);
            self.pos += 1;
            Ok(Self::next(self.pos))
        }
        fn decode_step(&mut self, token: u32) -> Result<u32, String> {
            self.prefill(&[token])
        }
        fn logits(&self) -> &[f32] {
            &self.logits[..self.rows * Self::VOCAB]
        }
    }

    impl Qwen4ServingLane for SpecScriptLane {
        fn with_checkpoint(
            &mut self,
            session: &LaneCheckpoint,
            op: &mut LaneOperation<'_>,
        ) -> StoreResult<()> {
            let op = match op {
                LaneOperation::V2(op) => op,
                LaneOperation::Boundary(visit) => {
                    visit(self);
                    return Ok(());
                }
            };
            let mut source = crate::qwen4_v2::tests::cpu_adapter(session);
            op(&mut source)
        }
        fn publish_checkpoint(&mut self, tokens: &[u32]) -> Result<(), String> {
            self.pos = tokens.len();
            Ok(())
        }

        fn eos_ids(&self) -> &[u32] {
            &EOS_TOKEN_IDS
        }
        fn draft_limit(&self) -> usize {
            VERIFY_ROWS - 1
        }
        fn draft(
            &mut self,
            _anchor: u32,
            count: usize,
            _sampling: &SamplingParams,
            _rng: &mut Rng,
        ) -> Result<ServingDraft, String> {
            let tokens = (0..count)
                .map(|i| if i < 2 { Self::next(self.pos + 1 + i) } else { 7 })
                .collect();
            Ok(ServingDraft { tokens, probabilities: Vec::new() })
        }
        fn verify(&mut self, tokens: &[u32]) -> Result<(), String> {
            self.fill(tokens.len());
            Ok(())
        }
        fn commit(&mut self, count: usize) -> Result<(), String> {
            self.pos += count;
            Ok(())
        }
    }

    #[test]
    fn restored_sampler_keeps_cursor_only_for_matching_controls() {
        let mut params = SamplingParams {
            temperature: 0.7,
            seed: Some(5),
            presence_penalty: 0.5,
            ..Default::default()
        };
        let mut rng = Rng::from_seed(params.seed);
        rng.next_u64();
        let mut history = params.history(&[7]);
        history.push(9);
        let wire = sampler_to_wire(&params, Some(&rng), &history, 1).unwrap();
        let saved = sampler_from_wire(&wire).unwrap();
        let resumed = resume_sampler(saved.clone(), &params, &[11]).unwrap();
        assert_eq!(resumed.rng.unwrap().next_u64(), rng.next_u64());
        history.push(11);
        assert_eq!(resumed.history.snapshot_tokens(), history.snapshot_tokens());
        params.temperature = 0.8;
        assert!(resume_sampler(saved, &params, &[]).is_none());
    }

    #[test]
    fn checkpoint_lifecycle_with_cpu_lanes() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let mut backend = Qwen4ServingBackend::from_factory(&dir.0, 2, None, |_| {
            Ok(Box::new(SpecScriptLane {
                pos: 0,
                rows: 0,
                logits: Vec::new(),
            }))
        })
        .unwrap();
        let store = V2Store::open(dir.0.join("ssd")).unwrap();
        backend.enable_checkpoints(store, crate::qwen4_v2::tests::identity());
        let tier = GuaranteeTier::BitwiseContinuation;
        assert!(matches!(
            backend.save_checkpoint(None, tier),
            Err(StoreError::Index(IndexError::CheckpointNotFound))
        ));
        let result = backend.serve_batch(vec![Qwen4ServeJob {
            request: Qwen4ServeRequest {
                id: "cpu-v2", messages_json: r#"[{"role":"user","content":"Test the CPU checkpoint lifecycle across more than sixty four tokens. Another full page follows with a test request."}]"#,
                tools_json: None, tool_choice: None, effort: "off", schema: None,
                max_new_tokens: 4, sampling: SamplingParams::default(), draft_steps: 4,
                suffix_lookup: false, requested_adapter: None,
            },
            on_event: &mut |_| true,
        }]).unwrap().pop().unwrap().unwrap();
        assert!(result.ssd_spilled);
        let session = backend.lanes[0].get_mut().unwrap().session.as_ref().unwrap();
        let tokens = session.tokens.clone();
        let sampler = session.sampler.clone();
        assert!(tokens.len() >= 64 && sampler.is_some());
        let saved = backend.save_checkpoint(Some("snap"), tier).unwrap();
        assert_eq!(backend.list_checkpoints().unwrap()[0].ckpt_id, saved.ckpt_id.0);
        let verified = backend.verify_checkpoint(V2Selector::Tag("snap")).unwrap();
        assert_eq!(verified.verified_pages, tokens.len() / 64);
        backend.lanes[0]
            .get_mut()
            .unwrap()
            .session
            .as_mut()
            .unwrap()
            .clear();
        backend.lanes[0].get_mut().unwrap().lane.start().unwrap();
        let restored = backend
            .restore_checkpoint(V2Selector::Id(saved.ckpt_id), tier, false)
            .unwrap();
        assert_eq!(restored.committed_tokens, tokens);
        assert_eq!(backend.lanes[0].get_mut().unwrap().lane.pos(), tokens.len());
        assert_eq!(
            backend.lanes[0]
                .get_mut()
                .unwrap()
                .session
                .as_ref()
                .unwrap()
                .sampler,
            sampler
        );
        assert_eq!(backend.lanes[1].get_mut().unwrap().lane.pos(), 0);
        backend.lanes[0]
            .get_mut()
            .unwrap()
            .session
            .as_mut()
            .unwrap()
            .identity
            .adapter_fp = [9; 16];
        let context = backend
            .restore_checkpoint(V2Selector::Tag("snap"), GuaranteeTier::KvRestore, true)
            .unwrap();
        assert_eq!(context.achieved_tier, GuaranteeTier::ContextOnly);
        assert_eq!(context.restored_tokens, 0);
        assert_eq!(backend.lanes[0].get_mut().unwrap().lane.pos(), tokens.len());
        backend.unpin_checkpoint(saved.ckpt_id).unwrap();
        assert!(backend.list_checkpoints().unwrap().is_empty());
    }
    #[test]
    fn qwen4_batch_reports_provenance_only_while_watched() {
        use crate::xray::{Report, Tap, Tracker};
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let mut backend = Qwen4ServingBackend::from_factory(&dir.0, 1, None, |_| {
            Ok(Box::new(SpecScriptLane { pos: 0, rows: 0, logits: Vec::new() }))
        })
        .unwrap();
        for watched in [false, true] {
            let watchers = Arc::new(AtomicUsize::new(usize::from(watched)));
            backend.set_xray_active(watchers.clone());
            let tap = Tap::new(watchers);
            let mut tracker = Tracker::new(tap.clone());
            let mut events = 0;
            let mut rounds = Vec::new();
            let mut report = |report| {
                if let Report::Round { tokens, proposed, rejected, .. } = report {
                    rounds.push((tokens, proposed, rejected));
                }
            };
            let stats = backend
                .serve_batch(vec![Qwen4ServeJob {
                    request: Qwen4ServeRequest {
                        id: "xray",
                        messages_json: r#"[{"role":"user","content":"Count."}]"#,
                        tools_json: None,
                        tool_choice: None,
                        effort: "off",
                        schema: None,
                        max_new_tokens: 9,
                        sampling: SamplingParams::default(),
                        draft_steps: 4,
                        suffix_lookup: false,
                        requested_adapter: None,
                    },
                    on_event: &mut |event| {
                        match event {
                            Qwen4ServingEvent::Proposal(proposal) => tap.publish(|| proposal),
                            Qwen4ServingEvent::Token { id, .. } => tracker.token(id, id, &mut report),
                            Qwen4ServingEvent::Finished => tracker.finish(&mut report),
                            _ => return true,
                        }
                        events += 1;
                        true
                    },
                }])
                .unwrap()
                .pop()
                .unwrap()
                .unwrap();
            assert_eq!(events > 0, watched);
            if !watched {
                continue;
            }
            let first = stats.token_ids[0];
            let hit = |i| (first + i, Source::Dflash2);
            let miss = |i| (first + i, Source::Target);
            assert_eq!(
                rounds,
                [
                    (vec![miss(0)], 0, None),
                    (vec![hit(1), hit(2), miss(3)], 4, Some(7)),
                    (vec![hit(4), hit(5), miss(6)], 4, Some(7)),
                    // The token budget leaves one proposal, and ends the reply after it.
                    (vec![hit(7), miss(8)], 1, None),
                ]
            );
            let accepted = rounds.iter().flat_map(|r| &r.0).filter(|t| t.1 != Source::Target).count();
            assert_eq!(accepted, stats.positions.accepted());
        }
    }

    #[test]
    fn qwen4_batch_records_per_position_acceptance() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let mut backend = Qwen4ServingBackend::from_factory(&dir.0, 1, None, |_| {
            Ok(Box::new(SpecScriptLane { pos: 0, rows: 0, logits: Vec::new() }))
        })
        .unwrap();
        let mut results = backend
            .serve_batch(vec![Qwen4ServeJob {
                request: Qwen4ServeRequest {
                    id: "positions",
                    messages_json: r#"[{"role":"user","content":"Count."}]"#,
                    tools_json: None,
                    tool_choice: None,
                    effort: "off",
                    schema: None,
                    max_new_tokens: 10,
                    sampling: SamplingParams::default(),
                    draft_steps: 4,
                    suffix_lookup: false,
                    requested_adapter: None,
                },
                on_event: &mut |_| true,
            }])
            .unwrap();
        let stats = results.pop().unwrap().unwrap();
        // 1 prefill token, then 4-token drafts accepted to depth 2 (3 tokens a
        // step) twice, then a 2-token draft capped by the remaining budget.
        assert_eq!(stats.completion_tokens, 10);
        assert_eq!(stats.finish_reason, "length");
        let first = stats.token_ids[0];
        let expected: Vec<u32> = (0..10).map(|i| first + i).collect();
        assert_eq!(stats.token_ids, expected);
        assert_eq!(stats.positions.proposed_by_pos, [3, 3, 2, 2, 0, 0, 0]);
        assert_eq!(stats.positions.accepted_by_pos, [3, 3, 0, 0, 0, 0, 0]);
        assert_eq!(stats.drafter_positions, stats.positions);
        // 6 accepted of 8 examined, the existing aggregate.
        assert_eq!(stats.positions.accepted(), 6);
        assert_eq!(stats.accept_rate_pct, Some(75.0));
        // The same 6 tokens over 3 rounds.
        assert_eq!(stats.accepted_per_round, Some(2.0));
        assert_eq!(stats.positions.rate(1), Some(1.0));
        assert_eq!(stats.positions.rate(2), Some(0.0));
    }

    #[test]
    fn qwen4_checkpoint_cancel_tracks_only_committed_tokens_and_drops_sampler() {
        let dir = Scratch::new();
        let store = Mutex::new(V2Store::open(dir.0.join("ssd")).unwrap());
        let mut session = LaneCheckpoint {
            identity: crate::qwen4_v2::tests::identity(),
            tokens: vec![],
            sampler: None,
            resume: false,
        };
        let mut lane = SpecScriptLane {
            pos: 0,
            rows: 0,
            logits: vec![],
        };
        let mut resident = Resident::default();
        let request = Qwen4ServeRequest {
            id: "cancel",
            messages_json: "[]",
            tools_json: None,
            tool_choice: None,
            effort: "off",
            schema: None,
            max_new_tokens: 4,
            sampling: SamplingParams::default(),
            draft_steps: 0,
            suffix_lookup: false,
            requested_adapter: None,
        };
        let mut plan = PromptPlan {
            tokens: vec![1, 2, 3],
            boundaries: vec![],
            tools: vec![],
            tools_required: false,
        };
        for cached in [0, 3] {
            let stats = run_lane(
                &mut lane,
                &mut resident,
                None,
                Some((&store, &mut session)),
                &plan,
                &request,
                None,
                None,
                Instant::now(),
                None,
                &|| false,
                &AtomicUsize::new(0),
                &mut |event| !matches!(event, TokenEvent::Output),
            )
            .unwrap();
            assert_eq!(stats.finish_reason, "cancelled");
            assert_eq!(stats.cached_tokens, cached);
            assert_eq!(session.tokens, plan.tokens);
            assert!(session.sampler.is_none());
            assert_eq!(lane.pos(), session.tokens.len());
            plan.tokens.push(4);
        }
        let pos = visit_boundary(&mut lane, Some(&session), |inner| Ok(inner.pos())).unwrap();
        assert_eq!(pos, 4);
    }

    #[test]
    fn qwen4_multilane_stop_reports_match_and_flushes_partial_at_eos() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let tok = Qwen4Tokenizer::from_dir(&dir.0).unwrap();
        let request = || Qwen4ServeRequest {
            id: "stop",
            messages_json: r#"[{"role":"user","content":"hi"}]"#,
            tools_json: None,
            tool_choice: None,
            effort: "off",
            schema: None,
            max_new_tokens: 32,
            sampling: SamplingParams {
                stop: vec!["STOP".into()],
                ..Default::default()
            },
            draft_steps: 0,
            suffix_lookup: false,
            requested_adapter: None,
        };
        let n = prompt_plan(&tok, &request()).unwrap().tokens.len();
        let mut backend = Qwen4ServingBackend::from_factory(&dir.0, 2, None, |i| {
            let generated = tok.tokenize_segment(["okSTOPafter", "okST"][i], false)?;
            Ok(Box::new(ScriptLane {
                pos: 0,
                input_len: n,
                generated,
                logits: vec![f32::NEG_INFINITY; 248_320],
                previous: Default::default(),
            }))
        })
        .unwrap();
        let mut texts = [String::new(), String::new()];
        let mut emitters: Vec<_> = texts
            .iter_mut()
            .map(|text| {
                move |ev| {
                    if let Qwen4ServingEvent::Content(delta) = ev {
                        text.push_str(&delta);
                    }
                    true
                }
            })
            .collect();
        let results = backend
            .serve_batch(
                emitters
                    .iter_mut()
                    .map(|emit| Qwen4ServeJob {
                        request: request(),
                        on_event: emit,
                    })
                    .collect(),
            )
            .unwrap();
        drop(emitters);
        assert_eq!(texts, ["ok", "okST"]);
        for (i, stats) in results.into_iter().enumerate() {
            let stats = stats.unwrap();
            assert_eq!(stats.finish_reason, "stop");
            assert_eq!(stats.stop_sequence.as_deref(), (i == 0).then_some("STOP"));
        }
    }

    #[test]
    fn qwen4_affinity_reuses_cancelled_prefix_and_preserves_alternating_chats() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let mut backend = Qwen4ServingBackend::from_factory(&dir.0, 2, None, |_| {
            Ok(Box::new(ScriptLane {
                pos: 0,
                input_len: 0,
                generated: vec![],
                logits: vec![f32::NEG_INFINITY; 248_320],
                previous: Default::default(),
            }))
        })
        .unwrap();
        let request = |messages_json| Qwen4ServeRequest {
            id: "test",
            messages_json,
            tools_json: None,
            tool_choice: None,
            effort: "off",
            schema: None,
            max_new_tokens: 1,
            sampling: SamplingParams::default(),
            draft_steps: 0,
            suffix_lookup: false,
            requested_adapter: None,
        };
        let a = r#"[{"role":"user","content":"A"}]"#;
        let b = r#"[{"role":"user","content":"B"}]"#;
        for (lane, msg) in [a, b].into_iter().enumerate() {
            let plan = backend.prepare(&request(msg)).unwrap();
            assert_eq!(backend.preferred_lane(&[1, 0], &plan, None), lane);
            let result = backend
                .serve_batch(vec![Qwen4ServeJob {
                    request: request(msg),
                    on_event: &mut |ev| !matches!(ev, Qwen4ServingEvent::OutputTokens(_)),
                }])
                .unwrap()
                .pop()
                .unwrap()
                .unwrap();
            assert_eq!(result.finish_reason, "cancelled");
            assert_eq!(backend.lanes[lane].lock().unwrap().history(), plan.tokens);
        }
        for (lane, msg) in [a, b].into_iter().enumerate() {
            let mut plan = backend.prepare(&request(msg)).unwrap();
            let n = plan.tokens.len();
            plan.tokens.push(33);
            assert_eq!(backend.preferred_lane(&[1, 0], &plan, None), lane);
            let stats = backend
                .serve_prepared(
                    lane,
                    Qwen4ServeJob {
                        request: request(msg),
                        on_event: &mut |_| true,
                    },
                    plan,
                    false,
                    &|| false,
                )
                .unwrap();
            assert_eq!(stats.cached_tokens, n);
            assert_eq!(backend.lanes[lane].lock().unwrap().history().len(), n + 1);
        }
    }

    #[test]
    fn qwen4_count_and_generation_share_selected_tools_and_effort() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let backend = Qwen4ServingBackend::from_factory(&dir.0, 1, None, |_| {
            Ok(Box::new(SpecScriptLane {
                pos: 0,
                rows: 0,
                logits: vec![],
            }))
        })
        .unwrap();
        let tools = r#"[{"type":"function","function":{"name":"first","parameters":{}}},{"type":"function","function":{"name":"other","parameters":{}}}]"#;
        let mut counts = Vec::new();
        for choice in [
            serde_json::json!("none"),
            serde_json::json!("auto"),
            serde_json::json!("required"),
            serde_json::json!({"function":{"name":"other"}}),
        ] {
            let req = Qwen4ServeRequest {
                id: "test",
                messages_json: r#"[{"role":"user","content":"hi"}]"#,
                tools_json: Some(tools),
                tool_choice: Some(&choice),
                effort: "high",
                schema: None,
                max_new_tokens: 1,
                sampling: SamplingParams::default(),
                draft_steps: 0,
                suffix_lookup: false,
                requested_adapter: None,
            };
            let plan = backend.prepare(&req).unwrap();
            let count = backend.count_tokens(&req).unwrap();
            assert_eq!(count, plan.tokens.len());
            assert!(count > *plan.boundaries.last().unwrap());
            assert_eq!(plan.tools_required, choice == "required" || choice.is_object());
            assert_eq!(
                allows_call(Some(&choice), &plan.tools, "first"),
                choice == "auto" || choice == "required"
            );
            assert!(backend
                .tokenizer
                .decode(&plan.tokens)
                .unwrap()
                .contains("effort is set to high"));
            counts.push(count);
        }
        assert!(counts[0] < counts[3] && counts[3] < counts[1]);
        assert_eq!(counts[1], counts[2]);
    }

    #[test]
    fn qwen4_multi_stop_mid_delta_and_reasoning_isolation() {
        let mut out = Vec::new();
        let mut send = |ev| {
            out.push(ev);
            true
        };
        let mut state = ContentStops::default();
        let stops = ["🛑end".to_owned()];
        assert!(state.emit(Qwen4ServingEvent::Reasoning("🛑end".into()), &stops, &mut send));
        assert!(state.emit(Qwen4ServingEvent::Content("ok🛑e".into()), &stops, &mut send));
        assert!(!state.emit(Qwen4ServingEvent::Content("ndafter".into()), &stops, &mut send));
        assert_eq!(state.matched.as_deref(), Some("🛑end"));
        assert!(
            matches!(&out[..], [Qwen4ServingEvent::Reasoning(_), Qwen4ServingEvent::Content(s)] if s == "ok")
        );
    }

    #[test]
    fn qwen4_batch_stops_emitting_after_start_or_prefill_is_rejected() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let mut backend = Qwen4ServingBackend::from_factory(&dir.0, 1, None, |_| {
            Ok(Box::new(ScriptLane {
                pos: 0,
                input_len: 0,
                generated: vec![],
                logits: vec![f32::NEG_INFINITY; 248_320],
                previous: Default::default(),
            }))
        })
        .unwrap();

        for stop_on_prefill in [true, false] {
            let mut events = Vec::new();
            let mut on_event = |event| {
                let accepted = stop_on_prefill && matches!(event, Qwen4ServingEvent::Start { .. });
                events.push(event);
                accepted
            };
            let mut results = backend
                .serve_batch(vec![Qwen4ServeJob {
                    request: Qwen4ServeRequest {
                        id: "cancel",
                        messages_json: r#"[{"role":"user","content":"Stop early."}]"#,
                        tools_json: None,
                        tool_choice: None,
                        effort: "off",
                        schema: None,
                        max_new_tokens: 4,
                        sampling: SamplingParams::default(),
                        draft_steps: 0,
                        suffix_lookup: false,
                        requested_adapter: None,
                    },
                    on_event: &mut on_event,
                }])
                .unwrap();

            if stop_on_prefill {
                assert!(
                    matches!(
                        events.as_slice(),
                        [
                            Qwen4ServingEvent::Start { .. },
                            Qwen4ServingEvent::PrefillTokens(1)
                        ]
                    ),
                    "{events:?}"
                );
            } else {
                assert!(
                    matches!(events.as_slice(), [Qwen4ServingEvent::Start { .. }]),
                    "{events:?}"
                );
            }
            let stats = results.pop().unwrap().unwrap();
            assert_eq!(stats.finish_reason, "cancelled");
            assert_eq!(stats.completion_tokens, 0);
        }
    }

    #[test]
    fn qwen4_batch_cancel_waiting_lane_keeps_peers_running() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let messages = serde_json::json!([{"role":"user","content":"a".repeat(4200)}]).to_string();
        let request = || Qwen4ServeRequest {
            id: "cancel",
            messages_json: &messages,
            tools_json: None,
            tool_choice: None,
            effort: "off",
            schema: None,
            max_new_tokens: 1,
            sampling: SamplingParams::default(),
            draft_steps: 0,
            suffix_lookup: false,
            requested_adapter: None,
        };
        let mut backend = Qwen4ServingBackend::from_factory(&dir.0, 2, None, |_| {
            Ok(Box::new(ScriptLane {
                pos: 0,
                input_len: 0,
                generated: vec![],
                logits: vec![f32::NEG_INFINITY; 248_320],
                previous: Default::default(),
            }))
        })
        .unwrap();
        let cancelled = AtomicBool::new(false);
        let checks = AtomicUsize::new(0);
        let (ready, wait_for_enqueue) = mpsc::channel();
        let (peer_done, wait_for_peer) = mpsc::channel();
        let wait_for_peer = Mutex::new(wait_for_peer);
        let (first, wait_for_prefill) = mpsc::channel();
        let mut first = Some(first);
        let mut worker = move |event| {
            if matches!(event, Qwen4ServingEvent::PrefillTokens(1)) {
                if let Some(signal) = first.take() {
                    signal.send(()).unwrap();
                    wait_for_enqueue.recv_timeout(Duration::from_secs(3)).unwrap();
                }
            }
            true
        };
        let mut rejected = false;
        let rejected_ref = &mut rejected;
        let mut waiter = move |event| {
            if matches!(event, Qwen4ServingEvent::Start { .. }) {
                wait_for_prefill.recv_timeout(Duration::from_secs(3)).unwrap();
            } else {
                *rejected_ref = true;
            }
            true
        };
        let results = backend.serve_batch_with_cancellation(
            vec![
                Qwen4ServeJob { request: request(), on_event: &mut worker },
                Qwen4ServeJob { request: request(), on_event: &mut waiter },
            ],
            |index| {
                if index != 1 {
                    return false;
                }
                let observed = cancelled.load(Ordering::Relaxed);
                // The first checks precede lane startup and prefill. Pause the
                // first check after enqueue, while it still sees a live client.
                if checks.fetch_add(1, Ordering::Relaxed) == 2 {
                    ready.send(()).unwrap();
                    wait_for_peer.lock().unwrap().recv_timeout(Duration::from_secs(3)).unwrap();
                    cancelled.store(true, Ordering::Relaxed);
                }
                observed
            },
            |index, result| {
                if index == 0 {
                    peer_done.send(()).unwrap();
                }
                result.unwrap()
            },
        ).unwrap();
        assert_eq!(results[0].completion_tokens, 1);
        assert_eq!(results[1].finish_reason, "cancelled");
        assert!(!rejected, "cancelled lane computed prompt tokens");
        let single = backend.serve_batch_with_cancellation(
            vec![Qwen4ServeJob { request: request(), on_event: &mut |_| true }],
            |_| true,
            |_, result| result.unwrap(),
        ).unwrap();
        assert_eq!(single[0].finish_reason, "cancelled");
        assert_eq!(single[0].completion_tokens, 0);
        let followup = backend.serve_batch_inner(vec![
            Qwen4ServeJob { request: request(), on_event: &mut |_| true },
            Qwen4ServeJob { request: request(), on_event: &mut |_| true },
        ], true, |_| false, |_, result| result).unwrap();
        assert!(followup.into_iter().all(|result| result.unwrap().completion_tokens == 1));
    }

    #[test]
    fn qwen4_batch_multi_lane_matches_solo_and_streams_typed_tools() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let tok = Qwen4Tokenizer::from_dir(&dir.0).unwrap();
        let schema = Schema::compile(&serde_json::json!({
            "type":"object","required":["ok"],"properties":{"ok":{"const":true}},"additionalProperties":false
        })).unwrap();
        let tools = r#"[{"type":"function","function":{"name":"write","parameters":{"properties":{"n":{"type":"integer"},"text":{"type":"string"}}}}}]"#;
        let request = |index: usize| Qwen4ServeRequest {
            id: "test",
            messages_json: r#"[{"role":"user","content":"Check it."}]"#,
            tools_json: (index == 0).then_some(tools),
            tool_choice: None,
            effort: if index < 2 { "high" } else { "off" },
            schema: (index == 1).then_some(&schema),
            max_new_tokens: 512,
            sampling: if index == 2 {
                SamplingParams {
                    temperature: 0.7,
                    seed: Some(11),
                    ..Default::default()
                }
            } else {
                SamplingParams::default()
            },
            draft_steps: 0,
            suffix_lookup: true,
            requested_adapter: None,
        };
        let script = |index| {
            let text = match index {
                0 => concat!(
                    "check</think>🔧<tool_call>\n<function=write>\n<parameter=n>\n42\n</parameter>\n",
                    "<parameter=text>\n42\n</parameter>\n</function>\n</tool_call>",
                    "<tool_call>\n<function=write>\n<parameter=n>\n3\n</parameter>\n",
                    "<parameter=text>\nfalse\n</parameter>\n</function>\n</tool_call>",
                ),
                1 => "verify</think>\n\n{\"ok\":true}",
                2 => "a",
                _ => "cancel me",
            };
            let mut tokens = if let Some((reasoning, body)) = text.split_once("</think>") {
                let mut ids = tok.tokenize_segment(reasoning, false).unwrap();
                ids.push(THINK_CLOSE_ID);
                // Exercise XML delimiters streamed one ordinary byte at a time.
                ids.extend(tok.tokenize_segment(body, false).unwrap());
                ids
            } else {
                tok.tokenize_segment(text, false).unwrap()
            };
            tokens.push(EOS_TOKEN_IDS[index % 2]);
            if index == 1 {
                let boundary = tokens.iter().position(|&id| id == THINK_CLOSE_ID).unwrap();
                assert!(boundary > 0);
            }
            tokens
        };
        let prior = std::sync::Arc::new(Mutex::new({
            let plan = prompt_plan(&tok, &request(2)).unwrap();
            plan.tokens[..*plan.boundaries.last().unwrap()].to_vec()
        }));
        let make = |index| -> Result<Box<dyn Qwen4ServingLane>, String> {
            Ok(Box::new(ScriptLane {
                pos: 0,
                input_len: prompt_plan(&tok, &request(index))?.tokens.len(),
                generated: script(index),
                logits: vec![f32::NEG_INFINITY; 248_320],
                previous: if index == 2 {
                    prior.clone()
                } else {
                    Default::default()
                },
            }))
        };
        let backend_cache = Qwen4PrefixCache::new(0, cache_metadata(), None).unwrap();
        let mut backend =
            Qwen4ServingBackend::from_factory(&dir.0, 4, Some(backend_cache), make).unwrap();
        let mut output = std::array::from_fn::<_, 4, _>(|_| Vec::new());
        let barrier = std::sync::Barrier::new(4);
        let barrier = &barrier;
        let (completed, completion) = std::sync::mpsc::sync_channel(1);
        let completion = Mutex::new(completion);
        let completion = &completion;
        let completed_while_peer_running = Mutex::new(None);
        let completed_while_peer_running = &completed_while_peer_running;
        let mut callbacks: Vec<_> = output
            .iter_mut()
            .enumerate()
            .map(|(index, events)| {
                move |event| {
                    if matches!(&event, Qwen4ServingEvent::Start { .. }) {
                        barrier.wait();
                        // Keep the first lane busy: completion must not wait for an earlier join.
                        if index == 0 {
                            *completed_while_peer_running.lock().unwrap() = completion
                                .lock()
                                .unwrap()
                                .recv_timeout(std::time::Duration::from_secs(2))
                                .ok();
                        }
                    }
                    let end = index == 3 && matches!(&event, Qwen4ServingEvent::Content(_));
                    events.push(event);
                    !end
                }
            })
            .collect();
        let jobs = callbacks
            .iter_mut()
            .enumerate()
            .map(|(index, emit)| Qwen4ServeJob {
                request: request(index),
                on_event: emit,
            })
            .collect();
        let stats: Vec<_> = backend
            .serve_batch_inner(jobs, true, |_| false, |index, result| {
                if index == 2 {
                    completed.send(result.as_ref().unwrap().completion_tokens).unwrap();
                }
                result
            })
            .unwrap()
            .into_iter()
            .map(Result::unwrap)
            .collect();
        drop(callbacks);
        assert_eq!(stats[0].finish_reason, "tool_calls");
        assert_eq!(stats[1].finish_reason, "stop");
        assert_eq!(stats[2].finish_reason, "stop");
        assert!(stats[2].cached_tokens > 0);
        assert_eq!(*completed_while_peer_running.lock().unwrap(), Some(2));
        assert_eq!(stats[3].finish_reason, "cancelled");
        // Prefilled `<think>`: every generated token through `</think>` is reasoning,
        // on both the token-ID (lane 0) and structured-sampler (lane 1) paths.
        for (index, reasoning) in [(0, "check"), (1, "verify")] {
            let exact = tok.tokenize_segment(reasoning, false).unwrap().len() + 1;
            assert_eq!(stats[index].reasoning_tokens, Some(exact));
            let counts: Vec<usize> = output[index]
                .iter()
                .filter_map(|event| match event {
                    Qwen4ServingEvent::ReasoningTokens(count) => Some(*count),
                    _ => None,
                })
                .collect();
            assert_eq!(counts, (1..=exact).collect::<Vec<_>>());
            // The final count is reported before any answer content.
            let last_count = output[index]
                .iter()
                .rposition(|event| matches!(event, Qwen4ServingEvent::ReasoningTokens(_)))
                .unwrap();
            let first_content = output[index]
                .iter()
                .position(|event| {
                    matches!(event, Qwen4ServingEvent::Content(_) | Qwen4ServingEvent::ToolCall { .. })
                })
                .unwrap();
            assert!(last_count < first_content);
        }
        // effort=off: no thinking block, an exact zero.
        assert_eq!(stats[2].reasoning_tokens, Some(0));
        assert!(!output[2].iter().any(|event| matches!(event, Qwen4ServingEvent::ReasoningTokens(_))));
        let output_text = |events: &[Qwen4ServingEvent]| {
            events
                .iter()
                .filter_map(|event| {
                    if let Qwen4ServingEvent::Content(text) = event {
                        Some(text.as_str())
                    } else {
                        None
                    }
                })
                .collect::<String>()
        };
        assert_eq!(output_text(&output[0]), "🔧");
        assert_eq!(output_text(&output[1]), "\n\n{\"ok\":true}");
        let arguments: Vec<Value> = output[0]
            .iter()
            .filter_map(|event| {
                if let Qwen4ServingEvent::ToolCall { arguments, .. } = event {
                    Some(serde_json::from_str(arguments).unwrap())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            arguments,
            [
                serde_json::json!({"n":42,"text":"42"}),
                serde_json::json!({"n":3,"text":"false"}),
            ]
        );
        for (index, batched) in stats.iter().enumerate().take(3) {
            let mut solo = make(index).unwrap();
            let request = request(index);
            let plan = prompt_plan(&tok, &request).unwrap();
            let mut sampler = request.schema.map(|schema| {
                StructuredSampler::for_qwen4(schema, &backend.vocabulary, request.effort, None)
                    .unwrap()
            });
            let mut ids = Vec::new();
            let stats = run_lane(
                solo.as_mut(),
                &mut Resident::default(),
                None,
                None,
                &plan,
                &request,
                None,
                sampler.as_mut(),
                Instant::now(),
                None,
                &|| false,
                &AtomicUsize::new(0),
                &mut |event| {
                    if let TokenEvent::Token(id) = event {
                        ids.push(id);
                    }
                    true
                },
            )
            .unwrap();
            assert_eq!(stats.completion_tokens, script(index).len());
            assert_eq!(stats.token_ids, batched.token_ids);
            if index != 1 {
                assert_eq!(ids, script(index)[..script(index).len() - 1]);
            }
        }
    }
    fn script_adapter(name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        match name {
            None => Ok(crate::lora::BASE_ADAPTER_FP),
            Some("a") => Ok([0xA1; 16]),
            Some("b") => Ok([0xB2; 16]),
            Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
        }
    }

    /// Writes bytes into every state buffer that identify (adapter, token history).
    fn paint(buffers: &[DeviceBuffer], fp: &crate::lora::AdapterFingerprint, tokens: &[u32]) {
        let mut seed = 0xcbf2_9ce4_8422_2325u64;
        for b in fp.iter().copied().chain(tokens.iter().flat_map(|t| t.to_le_bytes())) {
            seed = (seed ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        for (i, buf) in buffers.iter().enumerate() {
            let s = seed ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let bytes: Vec<u8> = (0..buf.len_bytes())
                .map(|j| (s.wrapping_add(j as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8)
                .collect();
            bare_cuda::copy_to_device_sync(buf.as_device_ptr(), &bytes).unwrap();
        }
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
        out
    }

    /// A scripted lane with real (tiny) device state that goes through the shared
    /// `Qwen4PrefixCache` L1 and `.bssd` L2. Every restore is checked against the bytes
    /// this lane's adapter would have produced for the restored tokens.
    struct AdapterLane {
        pos: usize,
        input_len: usize,
        generated: Vec<u32>,
        logits: Vec<f32>,
        fp: crate::lora::AdapterFingerprint,
        view: Qwen4DeviceStateView,
        buffers: Vec<DeviceBuffer>,
        ctx: std::sync::Arc<bare_cuda::CudaContext>,
        contamination: std::sync::Arc<Mutex<Vec<String>>>,
        before_start: Option<std::sync::mpsc::Receiver<()>>,
    }

    impl AdapterLane {
        fn new(
            ctx: std::sync::Arc<bare_cuda::CudaContext>,
            input_len: usize,
            generated: Vec<u32>,
            contamination: std::sync::Arc<Mutex<Vec<String>>>,
        ) -> Self {
            ctx.set_current().unwrap();
            let cap = 512usize;
            let (conv, ssm_h, ssm_d, kv_heads, head_dim, idx_dim, ratio, vocab) = (4, 1, 2, 1, 4, 4, 4, 8);
            let mut buffers = Vec::new();
            let mut alloc = |bytes: usize| {
                let b = DeviceBuffer::alloc(bytes).unwrap();
                let ptr = b.as_device_ptr();
                buffers.push(b);
                ptr
            };
            let view = Qwen4DeviceStateView {
                pos: 0,
                vocab_size: vocab,
                num_linear: 1,
                num_qsa: 1,
                num_ple: 1,
                kv_heads,
                head_dim,
                indexer_head_dim: idx_dim,
                indexer_compress_ratio: ratio,
                conv_dim: conv,
                ssm_heads: ssm_h,
                ssm_dim: ssm_d,
                linear_conv_bf16: vec![alloc(3 * conv * 2)],
                linear_ssm_f32: vec![alloc(ssm_h * ssm_d * ssm_d * 4)],
                qsa_k_bf16: vec![alloc(cap * kv_heads * head_dim * 2)],
                qsa_v_bf16: vec![alloc(cap * kv_heads * head_dim * 2)],
                qsa_indexer_block_keys_bf16: vec![alloc(cap.div_ceil(ratio) * idx_dim * 2)],
                qsa_indexer_raw_tail_bf16: vec![alloc(ratio * idx_dim * 2)],
                ple_token_hist_u32: vec![alloc(8)],
                ple_conv_hist_bf16: vec![alloc(9 * conv * 2)],
                logits_ptr: alloc(vocab * 4),
                drafter: None,
            };
            Self {
                pos: 0,
                input_len,
                generated,
                logits: vec![f32::NEG_INFINITY; 248_320],
                fp: crate::lora::BASE_ADAPTER_FP,
                view,
                buffers,
                ctx,
                contamination,
                before_start: None,
            }
        }
    }

    impl BareModelEngine for AdapterLane {
        fn model_type(&self) -> &'static str {
            "qwen4_moe"
        }
        fn eos_token_id(&self) -> u32 {
            EOS_TOKEN_IDS[0]
        }
        fn vocab_size(&self) -> usize {
            248_320
        }
        fn max_seq_len(&self) -> usize {
            512
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset_caches(&mut self) -> Result<(), String> {
            self.pos = 0;
            Ok(())
        }
        fn prefix_reuse_len(&self, _: &[u32]) -> usize {
            0
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
            self.pos += tokens.len();
            let token = self
                .generated
                .get(self.pos.saturating_sub(self.input_len))
                .copied()
                .unwrap_or(EOS_TOKEN_IDS[0]);
            self.logits.fill(f32::NEG_INFINITY);
            self.logits[token as usize] = 1.;
            Ok(token)
        }
        fn decode_step(&mut self, token: u32) -> Result<u32, String> {
            self.prefill(&[token])
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
    }

    impl Qwen4ServingLane for AdapterLane {
        fn start(&mut self) -> Result<(), String> {
            if let Some(ready) = self.before_start.take() {
                ready.recv_timeout(std::time::Duration::from_secs(3))
                    .map_err(|error| error.to_string())?;
            }
            self.reset_caches()
        }

        fn eos_ids(&self) -> &[u32] {
            &EOS_TOKEN_IDS
        }
        fn select_lora(&mut self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
            self.fp = script_adapter(name)?;
            Ok(self.fp)
        }
        fn restore_turn(
            &mut self,
            cache: &mut Qwen4PrefixCache,
            prompt: &[u32],
        ) -> Result<Option<CacheReuse>, String> {
            self.ctx.set_current().map_err(cuda_error)?;
            let use_ = Qwen4CacheUse { min_trailing: 1, has_visual: false };
            let l1 = cache.best(prompt, use_);
            let l2 = cache.ssd_tier().map_or(0, |t| t.best_reuse(prompt, false));
            let from_ssd = l2 > l1.map_or(0, |(_, rows)| rows);
            let restored = if from_ssd {
                cache.restore_from_l2(&mut self.view, prompt, use_)?
            } else if let Some((index, _)) = l1 {
                Some(cache.restore(index, &mut self.view)?)
            } else {
                None
            };
            let Some((tokens, pos)) = restored else { return Ok(None) };
            let got = Qwen4Snapshot::capture_from_device(&self.view, &tokens, cache.metadata(), None)?;
            paint(&self.buffers, &self.fp, &tokens);
            let want = Qwen4Snapshot::capture_from_device(&self.view, &tokens, cache.metadata(), None)?;
            if snapshot_bytes(&got) != snapshot_bytes(&want) {
                let msg = format!("adapter {:02x} restored another adapter's state ({pos} tokens)", self.fp[0]);
                self.contamination.lock().unwrap().push(msg.clone());
                return Err(msg);
            }
            if !from_ssd {
                // Restoring consumes the L1 entry; keep a copy for same-adapter lanes.
                cache.put(want)?;
            }
            self.pos = pos;
            Ok(Some(CacheReuse { tokens: pos, from_ssd }))
        }
        fn store_turn(&mut self, cache: &mut Qwen4PrefixCache, tokens: &[u32]) -> Result<bool, String> {
            self.ctx.set_current().map_err(cuda_error)?;
            paint(&self.buffers, &self.fp, tokens);
            self.view.pos = tokens.len();
            let spilled = cache.spill_to_l2(&self.view, tokens, tokens.len())?;
            let snapshot = Qwen4Snapshot::capture_from_device(&self.view, tokens, cache.metadata(), None)?;
            match cache.put(snapshot) {
                Ok(()) => Ok(spilled),
                Err(_) if spilled => Ok(true),
                Err(error) => Err(error),
            }
        }
    }

    /// Four concurrent lanes on adapters `a`, `b`, base and `a` share one prefix cache and
    /// `.bssd` tier while sending the very same prompt. Turn 1 stores each adapter's state;
    /// turn 2 hits L1 and a cold cache over the same directory hits L2, every lane getting
    /// its own adapter's bytes back.
    #[test]
    fn qwen4_batch_mixed_adapters_share_cache_without_contamination() {
        let Ok(device) = bare_cuda::CudaDevice::get(0) else { return };
        let ctx = std::sync::Arc::new(bare_cuda::CudaContext::primary(&device).unwrap());
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let tok = Qwen4Tokenizer::from_dir(&dir.0).unwrap();
        let adapters = [Some("a"), Some("b"), None, Some("a")];
        let request = |adapter: Option<&'static str>| Qwen4ServeRequest {
            id: "adapter-test",
            messages_json: r#"[{"role":"user","content":"Same question for everyone."}]"#,
            tools_json: None,
            tool_choice: None,
            effort: "off",
            schema: None,
            max_new_tokens: 8,
            sampling: SamplingParams::default(),
            draft_steps: 0,
            suffix_lookup: false,
            requested_adapter: adapter,
        };
        let plan = prompt_plan(&tok, &request(None)).unwrap();
        let boundary = *plan.boundaries.last().unwrap();
        assert!(boundary > 0 && boundary < plan.tokens.len());
        let mut reply = tok.tokenize_segment("ok", false).unwrap();
        reply.push(EOS_TOKEN_IDS[0]);
        let contamination = std::sync::Arc::new(Mutex::new(Vec::new()));
        let metadata = cache_metadata();
        let l2 = SsdCacheConfig::new(dir.0.join("ssd"), 64 << 20);
        let make_backend = |l1_bytes: usize| {
            let tier = SsdPrefixTier::open(l2.clone(), metadata.fingerprint()).unwrap();
            let cache = Qwen4PrefixCache::new(l1_bytes, metadata.clone(), Some(tier)).unwrap();
            Qwen4ServingBackend::from_factory(&dir.0, 4, Some(cache), |_| {
                Ok(Box::new(AdapterLane::new(ctx.clone(), plan.tokens.len(), reply.clone(), contamination.clone())))
            })
            .unwrap()
        };
        // One concurrent turn; the barrier holds every lane at `Start` (after its restore,
        // before its store) so turn-1 lookups cannot see same-turn stores.
        let turn = |backend: &mut Qwen4ServingBackend| -> Vec<Qwen4ServingStats> {
            let barrier = std::sync::Barrier::new(4);
            let barrier = &barrier;
            let mut callbacks: Vec<_> = (0..4)
                .map(|_| {
                    move |event: Qwen4ServingEvent| {
                        if matches!(event, Qwen4ServingEvent::Start { .. }) {
                            barrier.wait();
                        }
                        true
                    }
                })
                .collect();
            let jobs = callbacks
                .iter_mut()
                .zip(adapters)
                .map(|(emit, adapter)| Qwen4ServeJob { request: request(adapter), on_event: emit })
                .collect();
            backend.serve_batch(jobs).unwrap().into_iter().map(Result::unwrap).collect()
        };

        let mut backend = make_backend(64 << 20);
        let first = turn(&mut backend);
        assert!(first.iter().all(|s| s.cached_tokens == 0 && s.finish_reason == "stop"), "{first:?}");
        {
            let cache = backend.cache.as_ref().unwrap().lock().unwrap();
            assert_eq!(cache.stored_slots(), 4);
            // `a` was spilled twice for the same tokens (deduplicated); `b` and base once.
            assert_eq!(cache.ssd_tier().unwrap().len(), 3);
        }
        let second = turn(&mut backend);
        for (stats, adapter) in second.iter().zip(adapters) {
            assert_eq!((stats.cached_tokens, stats.ssd_restored), (boundary, false), "{adapter:?}: {stats:?}");
        }
        drop(backend);

        // Cold L1 over the same `.bssd` directory: every adapter restores from disk.
        let mut cold = make_backend(0);
        let third = turn(&mut cold);
        for (stats, adapter) in third.iter().zip(adapters) {
            assert_eq!((stats.cached_tokens, stats.ssd_restored), (boundary, true), "{adapter:?}: {stats:?}");
        }
        assert!(contamination.lock().unwrap().is_empty(), "{:?}", contamination.lock().unwrap());

        // A later restore in the same batch can see a checkpoint published
        // before the writer starts decoding, scoped to the writer's adapter.
        let mut published = Vec::new();
        let mut overlapping = Qwen4ServingBackend::from_factory(
            &dir.0,
            3,
            Some(Qwen4PrefixCache::new(64 << 20, metadata, None).unwrap()),
            |index| {
                let mut lane = AdapterLane::new(
                    ctx.clone(), plan.tokens.len(), reply.clone(), contamination.clone(),
                );
                if index != 0 {
                    let (notify, ready) = std::sync::mpsc::channel();
                    published.push(notify);
                    lane.before_start = Some(ready);
                }
                Ok(Box::new(lane))
            },
        ).unwrap();
        let mut writer = |event| {
            if matches!(event, Qwen4ServingEvent::OutputTokens(_)) {
                for notify in published.drain(..) {
                    notify.send(()).unwrap();
                }
            }
            true
        };
        let stats = overlapping.serve_batch_inner(vec![
            Qwen4ServeJob { request: request(Some("a")), on_event: &mut writer },
            Qwen4ServeJob { request: request(Some("a")), on_event: &mut |_| true },
            Qwen4ServeJob { request: request(Some("b")), on_event: &mut |_| true },
        ], true, |_| false, |_, result| result).unwrap().into_iter().map(Result::unwrap).collect::<Vec<_>>();
        assert_eq!(
            stats.iter().map(|stats| stats.cached_tokens).collect::<Vec<_>>(),
            [0, boundary, 0],
        );
        assert!(contamination.lock().unwrap().is_empty());

        // An adapter no lane has loaded fails its own request only.
        let mut emit = |_: Qwen4ServingEvent| true;
        let job = Qwen4ServeJob { request: request(Some("ghost")), on_event: &mut emit };
        let err = cold.serve_batch(vec![job]).unwrap().remove(0).unwrap_err();
        assert!(err.starts_with("model_not_found:"), "{err}");
    }

    struct VmmStatsLane {
        denied: u64,
        stats: VmmSlabStats,
        logits: Vec<f32>,
    }

    impl BareModelEngine for VmmStatsLane {
        fn model_type(&self) -> &'static str {
            "qwen4_moe"
        }
        fn eos_token_id(&self) -> u32 {
            EOS_TOKEN_IDS[0]
        }
        fn vocab_size(&self) -> usize {
            248_320
        }
        fn max_seq_len(&self) -> usize {
            8192
        }
        fn pos(&self) -> usize {
            0
        }
        fn reset_caches(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn prefix_reuse_len(&self, _: &[u32]) -> usize {
            0
        }
        fn prefill(&mut self, _: &[u32]) -> Result<u32, String> {
            Ok(EOS_TOKEN_IDS[0])
        }
        fn decode_step(&mut self, token: u32) -> Result<u32, String> {
            self.prefill(&[token])
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
    }

    impl Qwen4ServingLane for VmmStatsLane {
        fn eos_ids(&self) -> &[u32] {
            &EOS_TOKEN_IDS
        }
        fn vmm_stats(&self) -> Option<VmmSlabStats> {
            Some(self.stats)
        }
        fn vmm_denied_total(&self) -> u64 {
            self.denied
        }
    }

    #[test]
    fn qwen4_serving_backend_vmm_stats_surfaces_lane_zero() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let lane0 = VmmSlabStats {
            reserved_bytes: 8 * 1024 * 1024,
            committed_bytes: 2 * 1024 * 1024,
            peak_committed_bytes: 4 * 1024 * 1024,
            ..Default::default()
        };
        let lane1 = VmmSlabStats {
            reserved_bytes: 1,
            committed_bytes: 1,
            peak_committed_bytes: 1,
            ..Default::default()
        };
        let backend = Qwen4ServingBackend::from_factory(&dir.0, 2, None, |index| {
            Ok(Box::new(VmmStatsLane {
                stats: if index == 0 { lane0 } else { lane1 },
                denied: if index == 0 { 3 } else { 9 },
                logits: vec![f32::NEG_INFINITY; 248_320],
            }))
        })
        .unwrap();
        assert_eq!(backend.vmm_stats(), Some(lane0));
        assert_eq!(backend.vmm_denied_total(), 3);
    }
}
