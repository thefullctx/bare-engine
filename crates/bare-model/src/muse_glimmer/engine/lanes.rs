//! Several independent sequences on one set of weights.
//!
//! Each lane owns its KV planes, assistant rings, pending tile and proposal state. A lane
//! alone runs on the engine itself. Rounds of two or more lanes put the rows of all their
//! tiles through each matrix together, so that the weights are read from memory once, and
//! only attention and the KV updates run per lane. A row has the same bits at every width,
//! so a lane's output does not depend on its neighbors.
//!
//! A prompt chunk of another lane can join a round as further rows of the same pass. That pass
//! uses the kernels of wide prompt tiles, so in FAST mode its tiles may differ in the last
//! bits from those of other rounds. In EXACT mode they do not.
use super::gate::{LaneEngine, LaneRequest};
use super::*;
use crate::muse_glimmer::cache::{MuseCacheIdentity, MusePrefixCache};
use crate::muse_glimmer::v2_adapter::{invalidate_page_meta_from_pos, MUSE_V2_PAGE_TOKENS};
use crate::prefix_cache::ssd_cache::page_state::PageMetaTable;
use crate::prefix_cache::ssd_cache::{SsdCacheConfig, SsdPrefixTier};
use std::collections::HashMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

pub const MAX_LANES: usize = 8;

/// Shared graphs to keep. Every set of active lanes needs its own.
const SHARED_GRAPHS: usize = 64;
/// Cold shared graphs dropped together once the cache is full.
const SHARED_GRAPH_EVICT: usize = SHARED_GRAPHS / 4;

/// Least-recently-used keys, oldest first, up to `count`.
fn cold_shared_graph_keys<K>(
    entries: impl IntoIterator<Item = (K, u64)>,
    count: usize,
) -> Vec<K> {
    let mut ranked: Vec<(K, u64)> = entries.into_iter().collect();
    ranked.sort_by_key(|&(_, used)| used);
    ranked.into_iter().take(count).map(|(key, _)| key).collect()
}

/// The state of a sequence while the engine works on another one.
pub(super) struct Lane {
    graphs: Graphs,
    tile: Option<Tile>,
    lookup: Option<SuffixLookup>,
    codrafter: Option<Codrafter>,
    codrafted: CodrafterCounts,
    proposed: usize,
    accepted: usize,
    draft_rounds: usize,
    tap: Tap,
    pub(super) step: u64,
    rings: u64,
    /// Target features of one verification tile.
    pub(super) taps: u64,
    kv: Vec<[u64; 2]>,
    pub(super) draft_kv: Vec<[u64; 2]>,
    logits: Vec<f32>,
    resident: Vec<u32>,
    visual: Vec<VisualRows>,
    global_kv: prefill::GlobalKvStorage,
    _arena: UnifiedArena,
    /// Which full pages of the global KV are on disk. No page past `resident` counts as backed.
    page_meta: PageMetaTable,
    /// `MuseLanes::clock` when the lane last ran. Zero if it never did.
    last_used: u64,
}

/// The most recently used lane that holds tokens. Takes `(tokens, last_used)` in lane order.
fn newest_lane(lanes: impl Iterator<Item = (usize, u64)>) -> Option<usize> {
    let held = lanes.enumerate().filter(|(_, (tokens, _))| *tokens > 0);
    held.max_by_key(|&(i, (_, used))| (used, std::cmp::Reverse(i)))
        .map(|(i, _)| i)
}

/// The first empty lane, else the least recently used one.
fn oldest_lane(lanes: impl Iterator<Item = (usize, u64)>) -> usize {
    let used = lanes.map(|(tokens, used)| (tokens > 0).then_some(used));
    used.enumerate()
        .min_by_key(|&(i, used)| (used, i))
        .map_or(0, |(i, _)| i)
}

fn taps_bytes() -> usize {
    aligned(VERIFY_B * TAPS.len() * H * 2)
}

/// Bytes of the KV planes that rings use: the local layers, then the assistant.
fn ring_bytes(max_seq_len: usize, drafted: bool) -> usize {
    let local = 2 * (L - L / 4) * aligned(2 * KV * capacity(max_seq_len, 1.));
    let (layers, ring) = Draft::RINGS;
    local
        + if drafted {
            2 * layers * aligned(ring)
        } else {
            0
        }
}

fn lane_bytes(max_seq_len: usize, drafted: bool) -> usize {
    ring_bytes(max_seq_len, drafted)
        + if drafted { taps_bytes() } else { 0 }
        + aligned(std::mem::size_of::<Step>())
        + aligned(std::mem::size_of::<Ring>() * L)
}

/// What a set of lanes has to fit in memory.
#[derive(Clone, Copy, Debug)]
pub struct LanePlan {
    pub lanes: usize,
    pub max_seq_len: usize,
    pub nvfp4_kv: bool,
    pub drafted: bool,
    /// Conversations each lane keeps, with the live one.
    pub prefix_slots: usize,
}

impl LanePlan {
    /// Bytes that each lane adds: KV, the copy of its rings from the end of the prompt, and
    /// stored conversations.
    pub fn bytes_per_lane(&self) -> usize {
        let format = if self.nvfp4_kv {
            KvFormat::Nvfp4
        } else {
            KvFormat::Bf16
        };
        let global = prefill::global_kv_bytes(format, capacity(self.max_seq_len, 0.));
        let rings = ring_bytes(self.max_seq_len, self.drafted);
        let stored = self.prefix_slots.saturating_sub(1) * (global + rings);
        global + lane_bytes(self.max_seq_len, self.drafted) + rings + stored
    }

    /// Bytes shared by all lanes: weights and scratch.
    pub fn shared_bytes(&self, cfg: &MuseGlimmerConfig) -> Result<usize, String> {
        let kv = prefill::global_kv_bytes(KvFormat::Bf16, capacity(self.max_seq_len, 0.))
            + ring_bytes(self.max_seq_len, false);
        let (layers, ring) = Draft::RINGS;
        let draft = Draft::arena_bytes() - 2 * layers * aligned(ring);
        Ok(cfg.arena_bytes(self.max_seq_len)? - kv + if self.drafted { draft } else { 0 })
    }

    /// Reject more lanes than `budget` bytes hold.
    pub fn check(&self, cfg: &MuseGlimmerConfig, budget: u64) -> Result<(), String> {
        if !(1..=MAX_LANES).contains(&self.lanes) {
            return Err(format!(
                "--batch-lanes must be 1..={MAX_LANES} for Muse Glimmer"
            ));
        }
        let (shared, lane) = (self.shared_bytes(cfg)? as u64, self.bytes_per_lane() as u64);
        let total = shared + lane * self.lanes as u64;
        if total <= budget {
            return Ok(());
        }
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let fit = budget.saturating_sub(shared) / lane;
        Err(format!(
            "--batch-lanes {} needs {:.2} GiB ({:.2} GiB of weights and scratch, {:.2} GiB per lane \
             at --max-seq-len {}), but the memory budget is {:.2} GiB, enough for {fit} lanes; \
             lower --batch-lanes, --max-seq-len or --prefix-slots",
            self.lanes,
            gib(total),
            gib(shared),
            gib(lane),
            self.max_seq_len,
            gib(budget),
        ))
    }
}

/// Rounds since the lanes were created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneRounds {
    /// Rounds of one lane, on the single-sequence path.
    pub solo: usize,
    /// Rounds of several lanes in one pass over the weights.
    pub shared: usize,
    /// Tiles verified by shared rounds.
    pub tiles: usize,
    /// Rounds that also ran a prompt chunk.
    pub fused: usize,
    /// Prompt tokens of those rounds.
    pub fused_prompt: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Work {
    Settle,
    Draft,
    Verify,
}

/// Prompt tokens of `lane` that join a round. `predict` asks for the logits of the last one.
struct Chunk<'a> {
    lane: usize,
    tokens: &'a [u32],
    predict: bool,
}

/// Offset in `device_logits` of a prompt's raw head row in a fused round. `read_logits` only
/// uses the FP32 row before it.
const PROMPT_HEAD: usize = 4 * V;
const _: () = assert!(PROMPT_HEAD + 2 * V <= 4 * DRAFT_B * V && PROMPT_HEAD.is_multiple_of(256));

/// Lanes with a prefix cache each, on one engine.
pub struct MuseLanes {
    lanes: Vec<Lane>,
    caches: Vec<MusePrefixCache>,
    /// Lent to the cache of the lane in use.
    ssd: Option<SsdPrefixTier>,
    /// Captured work for a set of lanes and a number of rows per lane, with last-use stamps.
    shared: HashMap<(Work, u32, usize), (CudaGraphExec, u64)>,
    /// Target features of a prompt tile, and the start of each lane's own. A round first uses
    /// the former to settle, then for the prompt chunk that it runs.
    prompt_taps: u64,
    lane_taps: Vec<u64>,
    rounds: LaneRounds,
    /// Counts uses of lanes.
    clock: u64,
    /// Counts uses of shared graphs.
    graph_clock: u64,
    engine: MuseGlimmerEngine,
}

/// Rows of each tile when `lanes` of them share a pass, given the width of a lone tile.
fn shared_width(full: usize, lanes: usize) -> usize {
    full.min(match lanes {
        0 | 1 => 64,
        2 => 32,
        3 | 4 => 16,
        _ => 8,
    })
}

/// Rows per tile that hold chains of up to `longest` tokens, at most `width`.
fn chain_width(longest: usize, width: usize) -> usize {
    match longest {
        0..=1 => 1,
        _ => longest.next_multiple_of(width.min(DRAFT_B)),
    }
}

/// Rows to compute for `rows` used ones. The wide EXACT kernels take whole blocks.
fn padded(mode: ExecMode, rows: usize) -> usize {
    match mode {
        ExecMode::Exact if rows > DRAFT_B => rows.next_multiple_of(32),
        _ => rows,
    }
}

impl MuseLanes {
    /// Rows of the widest pass over the weights, for tiles and a prompt chunk together.
    pub const PASS_ROWS: usize = PREFILL;

    /// Split a configured engine into `lanes` lanes. Clears its KV cache.
    pub fn new(
        mut engine: MuseGlimmerEngine,
        lanes: usize,
        guard: &MemoryGuard,
        identity: MuseCacheIdentity,
        prefix_slots: usize,
        ssd: Option<SsdCacheConfig>,
    ) -> Result<Self, String> {
        if !(1..=MAX_LANES).contains(&lanes) {
            return Err(format!(
                "Muse Glimmer supports 1..={MAX_LANES} lanes, got {lanes}"
            ));
        }
        let text = |e: CudaError| e.to_string();
        engine.reset_caches()?;
        // Graphs hold the address of the target features.
        engine.drop_graphs()?;
        let drafted = engine.draft.is_some();
        let format = engine.prefill.format();
        let prompt_taps = engine.draft.as_ref().map_or(0, |d| d.taps);
        let cap = capacity(engine.max_seq_len, 0.);
        let budget = engine.prefill.global_kv.budget().clone();
        let cuda_device = bare_cuda::CudaDevice::get(engine.prefill.device_ordinal())
            .map_err(|e| e.to_string())?;
        let mut parked = Vec::with_capacity(lanes);
        let mut lane_taps = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let device = |bytes: usize| {
                UnifiedArena::allocate_device(bytes, guard)
                    .map_err(|e| format!("Muse Glimmer lane {}: {e}", i + 1))
            };
            // The first lane takes the engine's own planes and leaves it without any.
            let first = i == 0;
            let bytes = match first {
                true => taps_bytes(),
                false => lane_bytes(engine.max_seq_len, drafted),
            };
            let mut arena = device(bytes)?;
            let global_kv = match first {
                true => prefill::GlobalKvStorage::empty(format, cap, budget.clone()),
                false => prefill::GlobalKvStorage::allocate(
                    &cuda_device,
                    format,
                    cap,
                    budget.clone(),
                    Some(&engine.stream),
                )
                .map_err(|e| format!("Muse Glimmer lane {}: {e}", i + 1))?,
            };
            let alloc = |arena: &mut UnifiedArena, bytes: usize| {
                let slice = arena.alloc_aligned(bytes, DEFAULT_ARENA_ALIGN);
                slice.map(|s| s.device_ptr).map_err(|e| e.to_string())
            };
            let taps = if drafted {
                alloc(&mut arena, taps_bytes())?
            } else {
                0
            };
            let mut kv = vec![[0; 2]; L];
            let mut draft_kv = vec![[0; 2]; if drafted { Draft::RINGS.0 } else { 0 }];
            let (mut step, mut rings) = (0, 0);
            if !first {
                let global_ptrs = global_kv.plane_ptrs();
                let mut global_planes = global_ptrs.into_iter();
                for (planes, l) in kv.iter_mut().zip(&engine.layers) {
                    *planes = if l.theta == 0. {
                        global_planes
                            .next()
                            .ok_or("Muse Glimmer global KV is missing a plane")?
                    } else {
                        let rows = 2 * KV * l.capacity as usize;
                        [alloc(&mut arena, rows)?, alloc(&mut arena, rows)?]
                    };
                }
                if global_planes.next().is_some() {
                    return Err("Muse Glimmer global KV has extra planes".into());
                }
                for planes in &mut draft_kv {
                    let ring = Draft::RINGS.1;
                    *planes = [alloc(&mut arena, ring)?, alloc(&mut arena, ring)?];
                }
                step = alloc(&mut arena, std::mem::size_of::<Step>())?;
                rings = alloc(&mut arena, std::mem::size_of::<Ring>() * L)?;
            }
            let mut lane = Lane {
                graphs: Graphs::default(),
                tile: None,
                lookup: None,
                codrafter: None,
                codrafted: CodrafterCounts::default(),
                proposed: 0,
                accepted: 0,
                draft_rounds: 0,
                tap: Tap::default(),
                step,
                rings,
                taps,
                kv,
                draft_kv,
                logits: vec![0.; V],
                resident: Vec::new(),
                visual: Vec::new(),
                global_kv,
                _arena: arena,
                page_meta: PageMetaTable::new(engine.max_seq_len.div_ceil(MUSE_V2_PAGE_TOKENS)),
                last_used: 0,
            };
            if first {
                engine.exchange(&mut lane);
                lane.taps = taps;
                if let Some(d) = &mut engine.draft {
                    d.taps = 0;
                }
            } else {
                let lead: &Lane = &parked[0];
                let lookup = lead.lookup.is_some();
                let calib = lead.codrafter.as_ref().map(Codrafter::calibrates);
                engine.exchange(&mut lane);
                engine.configure_lookup(lookup);
                engine.configure_codrafter(calib.is_some(), calib.unwrap_or(false));
                let table = ring_table(&engine.layers, format);
                let written = bare_cuda::copy_to_device_sync(engine.rings, &table);
                engine.exchange(&mut lane);
                written.map_err(text)?;
            }
            lane_taps.push(taps);
            parked.push(lane);
        }
        let mut lanes = Self {
            lanes: parked,
            caches: Vec::new(),
            ssd: None,
            shared: HashMap::new(),
            prompt_taps,
            lane_taps,
            rounds: LaneRounds::default(),
            clock: 0,
            graph_clock: 0,
            engine,
        };
        let mut ssd = ssd;
        for i in 0..lanes.lanes.len() {
            let (identity, disk) = (identity.clone(), ssd.take());
            let cache = lanes.enter(i, |e| {
                MusePrefixCache::new(prefix_slots, e, guard, identity, disk)
            })?;
            lanes.caches.push(cache);
        }
        lanes.caches[0].swap_ssd(&mut lanes.ssd);
        Ok(lanes)
    }

    /// Run `f` with the state of lane `i` in the engine.
    fn enter<R>(&mut self, i: usize, f: impl FnOnce(&mut MuseGlimmerEngine) -> R) -> R {
        self.enter_beside(i, |e, _| f(e))
    }

    /// `enter` with a view of the lanes, of which only lane `i` is not in place.
    fn enter_beside<R>(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut MuseGlimmerEngine, &[Lane]) -> R,
    ) -> R {
        let (engine, lanes) = (&mut self.engine, &mut self.lanes);
        let held = lanes[i].resident.len();
        engine.exchange(&mut lanes[i]);
        let result = catch_unwind(AssertUnwindSafe(|| f(engine, lanes)));
        engine.exchange(&mut lanes[i]);
        // Failed work resets the lane. `with_lane` also finds tokens that were replaced.
        let left = if result.is_ok() {
            lanes[i].resident.len()
        } else {
            0
        };
        if left < held {
            invalidate_page_meta_from_pos(&mut lanes[i].page_meta, left);
        }
        result.unwrap_or_else(|panic| resume_unwind(panic))
    }

    fn touch(&mut self, i: usize) {
        self.clock += 1;
        self.lanes[i].last_used = self.clock;
    }

    /// Run prompt or cache work on lane `i`. `f` may prefill but not decode.
    pub fn with_lane<R>(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut MuseGlimmerEngine, &mut MusePrefixCache) -> Result<R, String>,
    ) -> Result<R, String> {
        self.engine.ctx.set_current().map_err(|e| e.to_string())?;
        // The pending tile reads the lane's own features. Prompt tiles need more room.
        self.enter(i, MuseGlimmerEngine::flush_pending_settle)?;
        self.touch(i);
        let held = self.lanes[i].resident.clone();
        self.lanes[i].taps = self.prompt_taps;
        let mut cache = self.caches.swap_remove(i);
        cache.swap_ssd(&mut self.ssd);
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.enter(i, |e| {
                e.ensure_global_kv_committed(e.pos())?;
                f(e, &mut cache)
            })
        }));
        cache.swap_ssd(&mut self.ssd);
        self.caches.push(cache);
        let last = self.caches.len() - 1;
        self.caches.swap(i, last);
        let lane = &mut self.lanes[i];
        lane.taps = self.lane_taps[i];
        let kept = held
            .iter()
            .zip(&lane.resident)
            .take_while(|(a, b)| a == b)
            .count();
        if kept < held.len() {
            invalidate_page_meta_from_pos(&mut lane.page_meta, kept);
        }
        result.unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// Run `.bssd` v2 work on lane `i`. `f` may prefill but not decode, and has to keep the page
    /// table in step with what it does to the engine, as `MuseHybridAdapter` does.
    ///
    /// `with_lane` tells conversations apart by their tokens. If it swaps in a stored one, the
    /// shared pages were computed separately, so expire them here if that matters.
    pub fn with_lane_v2<R>(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut MuseGlimmerEngine, &mut PageMetaTable) -> Result<R, String>,
    ) -> Result<R, String> {
        self.engine.ctx.set_current().map_err(|e| e.to_string())?;
        self.enter(i, MuseGlimmerEngine::flush_pending_settle)?;
        self.touch(i);
        self.lanes[i].taps = self.prompt_taps;
        let mut meta = std::mem::replace(&mut self.lanes[i].page_meta, PageMetaTable::new(0));
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.enter(i, |e| {
                e.ensure_global_kv_committed(e.pos())?;
                f(e, &mut meta)
            })
        }));
        if result.is_err() {
            meta.reset_all();
        }
        let lane = &mut self.lanes[i];
        lane.page_meta = meta;
        lane.taps = self.lane_taps[i];
        result.unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// The lane whose conversation a checkpoint saves: the last one in use that holds any.
    pub fn best_save_lane(&self) -> Option<usize> {
        newest_lane(self.lanes.iter().map(|l| (l.resident.len(), l.last_used)))
    }

    /// The lane that a checkpoint replaces: an empty one, else the one unused for longest.
    pub fn restore_target_lane(&self) -> usize {
        oldest_lane(self.lanes.iter().map(|l| (l.resident.len(), l.last_used)))
    }

    /// Tokens of `prompt` that lane `i` already holds, live or stored.
    pub fn affinity(&self, i: usize, prompt: &[u32]) -> usize {
        let live = self.lanes[i]
            .resident
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b);
        live.count().max(self.caches[i].stored_prefix(prompt))
    }

    /// Proposed and accepted tokens and rounds with proposals of lane `i`, as
    /// `MuseGlimmerEngine::dflash2_counts` and `dflash2_rounds`.
    pub fn draft_counts(&self, i: usize) -> (usize, usize, usize) {
        let l = &self.lanes[i];
        (l.proposed, l.accepted, l.draft_rounds)
    }

    /// Each lane leaves its verified tiles in its own tap. Returns them in lane order.
    pub fn set_xray(&mut self, watchers: &Arc<AtomicUsize>) -> Vec<Tap> {
        for lane in &mut self.lanes {
            lane.tap = Tap::new(watchers.clone());
        }
        self.lanes.iter().map(|lane| lane.tap.clone()).collect()
    }

    pub fn rounds(&self) -> LaneRounds {
        self.rounds
    }

    pub fn ctx(&self) -> &CudaContext {
        &self.engine.ctx
    }

    /// Reserved and committed global-KV bytes across the engine and every lane.
    ///
    /// `exchange()` moves a lane's slabs onto the engine and leaves the empty
    /// placeholder on the other side, so summing both sides never double-counts.
    pub fn vmm_stats(&self) -> bare_cuda::vmm::VmmSlabStats {
        let mut total = self.engine.vmm_stats();
        for lane in &self.lanes {
            let stats = lane.global_kv.stats();
            total.reserved_bytes = total.reserved_bytes.saturating_add(stats.reserved_bytes);
            total.committed_bytes = total.committed_bytes.saturating_add(stats.committed_bytes);
            total.peak_committed_bytes =
                total.peak_committed_bytes.saturating_add(stats.peak_committed_bytes);
            total.commit_calls = total.commit_calls.saturating_add(stats.commit_calls);
            total.shrink_calls = total.shrink_calls.saturating_add(stats.shrink_calls);
            total.granules_committed =
                total.granules_committed.saturating_add(stats.granules_committed);
            total.granules_released =
                total.granules_released.saturating_add(stats.granules_released);
        }
        total
    }

    /// Denied VMM commits. Every lane shares one `Arc<VmmBudgetTracker>`, so `max`
    /// reports the shared counter without multiplying it by the lane count.
    pub fn vmm_denied_total(&self) -> u64 {
        self.lanes
            .iter()
            .map(|lane| lane.global_kv.budget().snapshot().denied_count)
            .max()
            .unwrap_or(0)
    }

    pub fn adapter_id(&self) -> Option<[u8; 32]> {
        self.engine.adapter_id()
    }

    /// Launch the captured `work` of `lanes`, capturing it first if needed.
    fn replay(&mut self, work: Work, lanes: &[usize], rows: usize) -> Result<(), CudaError> {
        let mask = lanes.iter().fold(0, |mask, lane| mask | 1 << lane);
        let key = (work, mask, rows);
        let e = &self.engine;
        if let Some((_, used)) = self.shared.get_mut(&key) {
            self.graph_clock = self.graph_clock.saturating_add(1);
            *used = self.graph_clock;
        } else {
            if self.shared.len() >= SHARED_GRAPHS {
                // A queued launch may still run.
                e.stream.synchronize()?;
                let victims = cold_shared_graph_keys(
                    self.shared.iter().map(|(&key, &(_, used))| (key, used)),
                    SHARED_GRAPH_EVICT,
                );
                for victim in victims {
                    self.shared.remove(&victim);
                }
            }
            let views: Vec<&Lane> = lanes.iter().map(|&i| &self.lanes[i]).collect();
            let graph = CudaGraphExec::capture(&e.stream, || match work {
                Work::Settle => e.settle_lanes(&views, self.prompt_taps, rows),
                Work::Draft => {
                    let draft = e.draft.as_ref().unwrap();
                    let mut groups = views.chunks(VERIFY_B / DRAFT_B);
                    groups.try_for_each(|group| draft.propose_lanes(e, group, rows))
                }
                Work::Verify => e.verify_lanes(&views, rows),
            })?;
            self.graph_clock = self.graph_clock.saturating_add(1);
            self.shared.insert(key, (graph, self.graph_clock));
        }
        self.shared[&key].0.launch(&e.stream)
    }

    /// One tile per request in a single pass over the weights, which also runs `chunk`.
    fn verify_shared(
        &mut self,
        requests: &[LaneRequest],
        chunk: Option<Chunk>,
    ) -> Result<Vec<u32>, CudaError> {
        let width = shared_width(self.engine.verify_width(), requests.len());
        let plans: Vec<_> = requests
            .iter()
            .map(|r| {
                self.enter(r.lane, |e| {
                    let (ids, draft, lookup) = e.plan(r.token, r.cap, width);
                    (ids, draft && e.draft.is_some(), lookup)
                })
            })
            .collect();
        let active: Vec<usize> = requests.iter().map(|r| r.lane).collect();
        let drafting: Vec<usize> = requests
            .iter()
            .zip(&plans)
            .filter(|(_, p)| p.1)
            .map(|(r, _)| r.lane)
            .collect();
        let longest = plans.iter().map(|p| p.0.len()).max().unwrap_or(1);
        let rows = if drafting.is_empty() {
            chain_width(longest, width)
        } else {
            width
        };
        for r in requests {
            self.enter(r.lane, |e| {
                let needed = e.resident.len().saturating_sub(1).saturating_add(rows);
                e.ensure_global_kv_committed(needed)
            })
            .map_err(MuseGlimmerEngine::vmm_commit_error)?;
        }
        if let Some(chunk) = &chunk {
            self.enter(chunk.lane, |e| {
                e.ensure_global_kv_committed(e.resident.len() + chunk.tokens.len())
            })
            .map_err(MuseGlimmerEngine::vmm_commit_error)?;
        }
        let (mut settling, mut settled) = (Vec::new(), 0);
        for (r, (ids, ..)) in requests.iter().zip(&plans) {
            let used = self.enter(r.lane, |e| e.begin(e.resident.len() - 1, ids))?;
            if used > 0 {
                settling.push(r.lane);
                settled = settled.max(used);
            }
        }
        if !settling.is_empty() {
            self.replay(Work::Settle, &settling, settled)?;
        }
        let mut grafts = vec![0; requests.len()];
        if !drafting.is_empty() {
            self.replay(Work::Draft, &drafting, rows)?;
            for (r, grafts) in requests.iter().zip(&mut grafts) {
                if drafting.contains(&r.lane) {
                    *grafts = self.enter(r.lane, |e| e.graft(rows))?;
                }
            }
        }
        match chunk {
            Some(chunk) => self.verify_fused(&active, rows, chunk)?,
            None => self.replay(Work::Verify, &active, rows)?,
        }
        let mut next = Vec::with_capacity(requests.len());
        for (i, (r, (_, draft, lookup))) in requests.iter().zip(&plans).enumerate() {
            let step = Step::read(self.lanes[r.lane].step, &self.engine.stream)?;
            let (grafts, offset) = (grafts[i], i * rows);
            next.push(self.enter(r.lane, |e| e.hold(step, *draft, *lookup, grafts, offset)));
        }
        Ok(next)
    }

    /// Run the tiles of `active` and a prompt chunk of another lane. Not captured, as the
    /// chunk's position, length and images change every time.
    fn verify_fused(
        &mut self,
        active: &[usize],
        rows: usize,
        chunk: Chunk,
    ) -> Result<(), CudaError> {
        let Chunk {
            lane,
            tokens,
            predict,
        } = chunk;
        for &i in active {
            self.enter(i, |e| {
                let needed = e.resident.len().saturating_sub(1).saturating_add(rows);
                e.ensure_global_kv_committed(needed)
            })
            .map_err(MuseGlimmerEngine::vmm_commit_error)?;
        }
        self.enter(lane, |e| {
            e.ensure_global_kv_committed(e.resident.len() + tokens.len())
        })
        .map_err(MuseGlimmerEngine::vmm_commit_error)?;
        self.lanes[lane].taps = self.prompt_taps;
        let result = self.enter_beside(lane, |e, lanes| {
            let views: Vec<&Lane> = active.iter().map(|&i| &lanes[i]).collect();
            let pos = e.pos();
            e.fused_lanes(&views, rows, tokens, pos as u32, predict)?;
            // The next round overwrites these features.
            if let Some(d) = &e.draft {
                d.context(e, Some(pos), tokens.len())?;
            }
            if predict {
                // The head rows of the tiles stay in place for lanes that sample.
                e.read_logits_at(e.device_logits + PROMPT_HEAD as u64)?;
            }
            e.hold_prompt(tokens);
            Ok(())
        });
        self.lanes[lane].taps = self.lane_taps[lane];
        result
    }

    /// Rows that `lanes` tiles can take up in one pass.
    fn tile_rows(&self, lanes: usize) -> usize {
        lanes * shared_width(self.engine.verify_width(), lanes)
    }
}

impl LaneEngine for MuseLanes {
    fn lanes(&self) -> usize {
        self.lanes.len()
    }
    fn vocab_size(&self) -> usize {
        V
    }
    fn max_seq_len(&self) -> usize {
        self.engine.max_seq_len
    }
    fn pos(&self, lane: usize) -> usize {
        self.lanes[lane].resident.len()
    }
    fn is_stop_token(&self, token: u32) -> bool {
        self.engine.is_stop_token(token)
    }
    fn follow(&mut self, lane: usize, token: u32) -> Option<u32> {
        self.enter(lane, |e| e.follow(token))
    }
    fn verify(&mut self, requests: &[LaneRequest]) -> Result<Vec<u32>, String> {
        for r in requests {
            self.touch(r.lane);
        }
        let result = match requests {
            [r] => {
                self.rounds.solo += 1;
                self.enter(r.lane, |e| {
                    let needed = e
                        .resident
                        .len()
                        .saturating_sub(1)
                        .saturating_add(e.verify_width());
                    e.ensure_global_kv_committed(needed)
                        .map_err(MuseGlimmerEngine::vmm_commit_error)?;
                    e.verify(r.token, r.cap)
                })
                .map(|next| vec![next])
            }
            _ => {
                self.rounds.shared += 1;
                self.rounds.tiles += requests.len();
                let current = self.engine.ctx.set_current();
                current.and_then(|()| self.verify_shared(requests, None))
            }
        };
        if result.is_err() {
            for r in requests {
                self.enter(r.lane, |e| e.reset_caches())?;
            }
        }
        result.map_err(|e| e.to_string())
    }
    fn prompt_room(
        &mut self,
        lane: usize,
        tokens: &[u32],
        decoding: usize,
    ) -> Result<usize, String> {
        self.enter(lane, |e| e.check_prompt(tokens))?;
        Ok(PREFILL - self.tile_rows(decoding))
    }
    fn verify_with_prompt(
        &mut self,
        requests: &[LaneRequest],
        lane: usize,
        tokens: &[u32],
        predict: bool,
    ) -> Result<Vec<u32>, String> {
        assert!(!requests.is_empty() && requests.iter().all(|r| r.lane != lane));
        assert!((1..=PREFILL - self.tile_rows(requests.len())).contains(&tokens.len()));
        self.rounds.fused += 1;
        self.rounds.fused_prompt += tokens.len();
        self.engine.ctx.set_current().map_err(|e| e.to_string())?;
        // Reads the lane's own features and shares scratch with the round.
        let result = self
            .enter(lane, |e| {
                e.ensure_global_kv_committed(e.pos() + tokens.len())?;
                e.flush_pending_settle()
            })
            .and_then(|()| {
                let chunk = Chunk {
                    lane,
                    tokens,
                    predict,
                };
                self.verify_shared(requests, Some(chunk))
                    .map_err(|e| e.to_string())
            });
        if result.is_err() {
            for i in requests.iter().map(|r| r.lane).chain([lane]) {
                self.enter(i, |e| e.reset_caches())?;
            }
        }
        result
    }
    fn read_logits(&mut self, lane: usize, out: &mut [f32]) -> Result<(), String> {
        self.engine.ctx.set_current().map_err(|e| e.to_string())?;
        self.enter(lane, |e| {
            e.sync_logits()?;
            out.copy_from_slice(e.logits());
            Ok(())
        })
    }
    fn recover(&mut self) {
        let _ = self.engine.ctx.set_current();
        let _ = self.engine.stream.synchronize();
        self.shared.clear();
        for i in 0..self.lanes.len() {
            self.lanes[i].taps = self.lane_taps[i];
            let _ = self.enter(i, |e| {
                e.visual.clear();
                e.reset_caches()
            });
        }
    }
}

impl Drop for MuseLanes {
    fn drop(&mut self) {
        let _ = self.engine.ctx.set_current();
        let _ = self.engine.stream.synchronize();
    }
}

/// Address of BF16 row `i` of `width` values.
fn row(p: u64, width: usize, i: usize) -> u64 {
    p + (i * width * 2) as u64
}

impl MuseGlimmerEngine {
    /// Swap the live sequence with a parked one.
    fn exchange(&mut self, lane: &mut Lane) {
        use std::mem::swap;
        swap(&mut self.graphs, &mut lane.graphs);
        swap(&mut self.tile, &mut lane.tile);
        swap(&mut self.lookup, &mut lane.lookup);
        swap(&mut self.codrafter, &mut lane.codrafter);
        swap(&mut self.codrafted, &mut lane.codrafted);
        swap(&mut self.proposed, &mut lane.proposed);
        swap(&mut self.accepted, &mut lane.accepted);
        swap(&mut self.draft_rounds, &mut lane.draft_rounds);
        swap(&mut self.tap, &mut lane.tap);
        swap(&mut self.step, &mut lane.step);
        swap(&mut self.rings, &mut lane.rings);
        swap(&mut self.logits, &mut lane.logits);
        swap(&mut self.resident, &mut lane.resident);
        swap(&mut self.visual, &mut lane.visual);
        swap(&mut self.prefill.global_kv, &mut lane.global_kv);
        for (l, [keys, values]) in self.layers.iter_mut().zip(&mut lane.kv) {
            swap(&mut l.keys, keys);
            swap(&mut l.values, values);
        }
        if let Some(d) = &mut self.draft {
            swap(&mut d.taps, &mut lane.taps);
            d.swap_rings(&mut lane.draft_kv);
        }
    }

    /// `settle` for lanes whose paths fit in `rows` rows.
    fn settle_lanes(&self, lanes: &[&Lane], taps: u64, rows: usize) -> Result<(), CudaError> {
        for lane in lanes {
            self.mg
                .commit(&self.stream, lane.step, lane.rings, L as i32, lane.taps)?;
        }
        match &self.draft {
            Some(d) => d.context_lanes(self, lanes, taps, rows),
            None => Ok(()),
        }
    }

    /// `forward` and `output` for the tiles of all lanes, `rows` rows each, in lane order.
    fn verify_lanes(&self, lanes: &[&Lane], rows: usize) -> Result<(), CudaError> {
        let (s, mg) = (&self.stream, &self.mg);
        let [x, norm, tmp, q, k, v, gate, attn, ff, up, quant, head] = self.scratch;
        let mode = self.prefill.mode;
        let used = lanes.len() * rows;
        let all = padded(mode, used) as u32;
        assert!(all as usize <= VERIFY_B);
        // Padding rows hold leftovers and nothing reads their results.
        let blocks = mode == ExecMode::Exact && prefill::is_wide(all);
        let one = rows as u32;
        let pre = |w: u64, out: u64, centered: f32, tap: u64| NormOut {
            w,
            out,
            tap,
            centered,
            ..Default::default()
        };
        let first = self.layers[0].norms[0];
        let e = &self.embed;
        for (i, lane) in lanes.iter().enumerate() {
            let [x, norm] = [x, norm].map(|p| row(p, H, i * rows));
            let ids = lane.step + Step::IDS;
            mg.embed_norm(
                s,
                ids,
                [0; 32],
                e.w,
                e.sc,
                e.g,
                x,
                pre(first, norm, 1., 0),
                one,
            )?;
        }
        for (index, l) in self.layers.iter().enumerate() {
            let p = &l.proj;
            if blocks {
                let outs = [(&p[0], q), (&p[1], k), (&p[2], v), (&p[3], gate)];
                self.wide_linears(norm, &outs, all)?;
            } else {
                self.fuse(segments(&p[..4], &[q, k, v, gate]), H as i32, norm, all)?;
            }
            for (i, lane) in lanes.iter().enumerate() {
                let io = [(q, Q), (k, KV), (v, KV), (gate, Q), (attn, Q)];
                let io = io.map(|(p, width)| row(p, width, i * rows));
                self.attend_to(l, lane.kv[index], lane.step, io, None, one)?;
            }
            if blocks {
                self.wide_linear(&p[4], attn, tmp, all)?;
                self.residual_norm(l, Branch::Attn, x, pre(l.norms[2], norm, 1., 0), all)?;
                self.exact_wide_mlp(l, [norm, quant, ff, up, tmp], all)?;
            } else {
                self.linear(&p[4], attn, tmp, all)?;
                self.residual_norm(l, Branch::Attn, x, self.mlp_input(l), all)?;
                self.mlp(l, all)?;
            }
            let (next, centered) = match self.layers.get(index + 1) {
                Some(l) => (l.norms[0], 1.),
                None => (self.norm, 0.),
            };
            let tap = self
                .draft
                .as_ref()
                .and(TAPS.iter().position(|&i| i == index));
            let Some(tap) = tap else {
                self.residual_norm(l, Branch::Mlp, x, pre(next, norm, centered, 0), all)?;
                continue;
            };
            for (i, lane) in lanes.iter().enumerate() {
                let [tmp, x, norm] = [tmp, x, norm].map(|p| row(p, H, i * rows));
                let out = pre(next, norm, centered, row(lane.taps, H, tap));
                self.residual_norm_from(l, Branch::Mlp, tmp, x, out, one)?;
            }
        }
        if blocks {
            self.wide_linear(&self.head, norm, head, all)?;
        } else {
            self.linear(&self.head, norm, head, all)?;
        }
        for (i, lane) in lanes.iter().enumerate() {
            let (head, preds) = (row(head, V, i * rows), lane.step + Step::PREDS);
            mg.winners(s, head, preds, V as u32, one)?;
        }
        Ok(())
    }

    /// `verify_lanes` with `tokens` of the live sequence, from `pos`, as further rows of the
    /// pass. Leaves their features in the live `taps`. With `predict`, the raw head row of the
    /// last one goes to `PROMPT_HEAD`.
    fn fused_lanes(
        &self,
        lanes: &[&Lane],
        rows: usize,
        tokens: &[u32],
        pos: u32,
        predict: bool,
    ) -> Result<(), CudaError> {
        let (s, mg) = (&self.stream, &self.mg);
        let [x, norm, tmp, q, k, v, gate, attn, ff, up, quant, head] = self.scratch;
        let exact = self.prefill.mode == ExecMode::Exact;
        // The tiles, then the prompt, then leftovers that complete an EXACT block.
        let (one, used, prompt) = (rows as u32, lanes.len() * rows, tokens.len());
        let total = used + prompt;
        let all = if exact {
            total.next_multiple_of(32)
        } else {
            total
        } as u32;
        assert!(used <= VERIFY_B && all as usize <= PREFILL);
        let pre = |w: u64, out: u64, centered: f32, tap: u64| NormOut {
            w,
            out,
            tap,
            centered,
            ..Default::default()
        };
        let io_at = |i: usize| {
            [(q, Q), (k, KV), (v, KV), (gate, Q), (attn, Q)].map(|(p, width)| row(p, width, i))
        };
        let steps = || {
            (0..prompt)
                .step_by(RING_ROWS)
                .map(|i| (i, (prompt - i).min(RING_ROWS) as u32))
        };
        let first = self.layers[0].norms[0];
        let e = &self.embed;
        for (i, lane) in lanes.iter().enumerate() {
            let [x, norm] = [x, norm].map(|p| row(p, H, i * rows));
            let ids = lane.step + Step::IDS;
            mg.embed_norm(
                s,
                ids,
                [0; 32],
                e.w,
                e.sc,
                e.g,
                x,
                pre(first, norm, 1., 0),
                one,
            )?;
        }
        self.embed_prompt(tokens, pos, row(x, H, used), row(norm, H, used))?;
        let (last, shared) = self.layers.split_last().unwrap();
        for (index, l) in shared.iter().enumerate() {
            let p = &l.proj;
            let outs = [(&p[0], q), (&p[1], k), (&p[2], v), (&p[3], gate)];
            self.wide_linears(norm, &outs, all)?;
            for (i, lane) in lanes.iter().enumerate() {
                self.attend_to(l, lane.kv[index], lane.step, io_at(i * rows), None, one)?;
            }
            for (i, n) in steps() {
                self.attend(l, io_at(used + i), Some(pos + i as u32), n)?;
            }
            self.wide_linear(&p[4], attn, tmp, all)?;
            self.residual_norm(l, Branch::Attn, x, pre(l.norms[2], norm, 1., 0), all)?;
            let io = [norm, quant, ff, up, tmp];
            if exact {
                self.exact_wide_mlp(l, io, all)?;
            } else {
                self.nvfp4_mlp(l, io, all)?;
            }
            let next = self.layers[index + 1].norms[0];
            let draft = self.draft.as_ref();
            let Some((d, tap)) = draft.zip(TAPS.iter().position(|&i| i == index)) else {
                self.residual_norm(l, Branch::Mlp, x, pre(next, norm, 1., 0), all)?;
                continue;
            };
            let tiles = lanes
                .iter()
                .enumerate()
                .map(|(i, lane)| (i * rows, lane.taps, rows));
            for (at, taps, n) in tiles.chain([(used, d.taps, prompt)]) {
                let [tmp, x, norm] = [tmp, x, norm].map(|p| row(p, H, at));
                let out = pre(next, norm, 1., row(taps, H, tap));
                self.residual_norm_from(l, Branch::Mlp, tmp, x, out, n as u32)?;
            }
        }
        // Nothing reads what the last layer makes of the prompt except the prediction, so the
        // other prompt rows stop at their K and V.
        let p = &last.proj;
        self.wide_linears(norm, &[(&p[1], k), (&p[2], v)], all)?;
        for (i, n) in steps() {
            let kv = [last.keys, last.values];
            self.append_kv(last, kv, 0, io_at(used + i), Some(pos + i as u32), n)?;
        }
        let (tiles, blocks) = (used as u32, padded(self.prefill.mode, used) as u32);
        self.linear(&p[0], norm, q, blocks)?;
        self.linear(&p[3], norm, gate, blocks)?;
        for (i, lane) in lanes.iter().enumerate() {
            self.attend_to(last, lane.kv[L - 1], lane.step, io_at(i * rows), None, one)?;
        }
        self.linear(&p[4], attn, tmp, blocks)?;
        // From here on, `x` and `norm` rows past the tiles belong to the prompt. Only
        // projections may cover them, as those write elsewhere.
        if exact && prefill::is_wide(blocks) {
            self.residual_norm(
                last,
                Branch::Attn,
                x,
                pre(last.norms[2], norm, 1., 0),
                tiles,
            )?;
            self.exact_wide_mlp(last, [norm, quant, ff, up, tmp], blocks)?;
        } else {
            self.residual_norm(last, Branch::Attn, x, self.mlp_input(last), tiles)?;
            self.mlp(last, tiles)?;
        }
        self.residual_norm(last, Branch::Mlp, x, pre(self.norm, norm, 0., 0), tiles)?;
        self.linear(&self.head, norm, head, blocks)?;
        for (i, lane) in lanes.iter().enumerate() {
            let (head, preds) = (row(head, V, i * rows), lane.step + Step::PREDS);
            mg.winners(s, head, preds, V as u32, one)?;
        }
        if predict {
            self.last_layer_row(pos + prompt as u32 - 1, total as u32 - 1)?;
            let out = self.device_logits + PROMPT_HEAD as u64;
            self.linear(&self.head, row(norm, H, total - 1), out, 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_tiles_fill_one_pass() {
        for full in [16, 32, 48, 64] {
            assert_eq!(shared_width(full, 1), full);
            for lanes in 2..=MAX_LANES {
                let width = shared_width(full, lanes);
                assert!(width <= full && lanes * width <= VERIFY_B, "{full} {lanes}");
                for mode in [ExecMode::Exact, ExecMode::Fast] {
                    assert!(padded(mode, lanes * width) <= VERIFY_B);
                }
                for longest in 1..=width {
                    let rows = chain_width(longest, width);
                    assert!((longest..=width).contains(&rows), "{longest} {width}");
                }
            }
        }
        assert_eq!(
            [2, 3, 4, 5, 8].map(|n| shared_width(64, n)),
            [32, 16, 16, 8, 8]
        );
        // Plain decoding stays on the narrow EXACT kernels.
        assert_eq!((chain_width(1, 16), padded(ExecMode::Exact, 8)), (1, 8));
        assert_eq!(padded(ExecMode::Exact, 48), 64);
    }

    #[test]
    fn checkpoints_pick_lanes_by_use() {
        let newest = |lanes: &[(usize, u64)]| newest_lane(lanes.iter().copied());
        let oldest = |lanes: &[(usize, u64)]| oldest_lane(lanes.iter().copied());
        assert_eq!((newest(&[]), oldest(&[])), (None, 0));
        assert_eq!(
            (newest(&[(0, 0), (0, 9)]), oldest(&[(0, 9), (0, 3)])),
            (None, 0)
        );
        // The lane used last is empty again.
        let lanes = [(10, 4), (20, 7), (0, 9)];
        assert_eq!((newest(&lanes), oldest(&lanes)), (Some(1), 2));
        let lanes = [(10, 4), (20, 7), (5, 2)];
        assert_eq!((newest(&lanes), oldest(&lanes)), (Some(1), 2));
    }

    #[test]
    fn lane_budgets_count_every_buffer() {
        let cfg = MuseGlimmerConfig::default();
        let plan = |lanes, max_seq_len, nvfp4_kv, prefix_slots| LanePlan {
            lanes,
            max_seq_len,
            nvfp4_kv,
            drafted: true,
            prefix_slots,
        };
        let p = plan(4, 65536, false, 1);
        let gib = |n: u64| n << 30;
        // The engine's own arenas are the shared part and one lane, less the lane's extras.
        let engine = cfg.arena_bytes(65536).unwrap() + Draft::arena_bytes();
        assert!(p.shared_bytes(&cfg).unwrap() + p.bytes_per_lane() >= engine);
        assert!(plan(4, 65536, true, 1).bytes_per_lane() < p.bytes_per_lane() / 2);
        assert!(plan(4, 65536, false, 3).bytes_per_lane() > 2 * p.bytes_per_lane());
        p.check(&cfg, gib(64)).unwrap();
        let error = plan(8, 1 << 20, false, 1).check(&cfg, gib(64)).unwrap_err();
        assert!(
            error.contains("--batch-lanes 8 needs") && error.contains("enough for 3 lanes"),
            "{error}"
        );
        assert!(p.check(&cfg, 1).unwrap_err().contains("enough for 0 lanes"));
        for lanes in [0, MAX_LANES + 1] {
            assert!(plan(lanes, 4096, false, 1).check(&cfg, u64::MAX).is_err());
        }
    }

    fn touch_graph(cache: &mut HashMap<u32, u64>, clock: &mut u64, key: u32) {
        *clock += 1;
        cache.insert(key, *clock);
    }

    fn insert_graph(cache: &mut HashMap<u32, u64>, clock: &mut u64, key: u32) {
        if cache.contains_key(&key) {
            touch_graph(cache, clock, key);
            return;
        }
        if cache.len() >= SHARED_GRAPHS {
            for victim in cold_shared_graph_keys(
                cache.iter().map(|(&key, &used)| (key, used)),
                SHARED_GRAPH_EVICT,
            ) {
                cache.remove(&victim);
            }
        }
        touch_graph(cache, clock, key);
    }

    #[test]
    fn shared_graph_lru_evicts_oldest_first() {
        let mut cache = HashMap::new();
        let mut clock = 0u64;
        for key in 0..SHARED_GRAPHS as u32 {
            insert_graph(&mut cache, &mut clock, key);
        }
        insert_graph(&mut cache, &mut clock, SHARED_GRAPHS as u32);
        let mut remaining: Vec<_> = cache.keys().copied().collect();
        remaining.sort_unstable();
        let expected: Vec<_> = (SHARED_GRAPH_EVICT as u32..=SHARED_GRAPHS as u32).collect();
        assert_eq!(remaining, expected);
        assert_eq!(
            cold_shared_graph_keys([(10, 3), (11, 1), (12, 2)], 2),
            vec![11, 12]
        );
    }

    #[test]
    fn shared_graph_lru_keeps_hot_entries_past_capacity() {
        let mut cache = HashMap::new();
        let mut clock = 0u64;
        for key in 0..SHARED_GRAPHS as u32 {
            insert_graph(&mut cache, &mut clock, key);
        }
        let hot = [0u32, 1, 2, 3];
        for extra in 0..SHARED_GRAPHS as u32 {
            for &key in &hot {
                assert!(cache.contains_key(&key));
                touch_graph(&mut cache, &mut clock, key);
            }
            insert_graph(&mut cache, &mut clock, SHARED_GRAPHS as u32 + extra);
        }
        for &key in &hot {
            assert!(cache.contains_key(&key), "hot key {key} was evicted");
        }
        assert!(cache.len() <= SHARED_GRAPHS);
    }

    #[test]
    fn shared_graph_full_clear_drops_every_entry() {
        let mut cache = HashMap::new();
        let mut clock = 0u64;
        for key in 0..SHARED_GRAPHS as u32 {
            insert_graph(&mut cache, &mut clock, key);
        }
        cache.clear();
        assert!(cache.is_empty());
        insert_graph(&mut cache, &mut clock, 0);
        assert_eq!(cache.len(), 1);
    }
}
