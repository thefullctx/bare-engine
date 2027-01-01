//! Up to [`MAX_LANES`] NemoChonk sequences on one set of weights.
//!
//! Every lane has its own recurrent state, attention caches, and position; weights, activations
//! and drafters exist once. The engine inside is the single-sequence [`NemoChonkEngine`], which
//! is turned from lane to lane by exchanging host-side handles, so prompts, single-lane steps
//! and speculation run the very code that serves one sequence. Only
//! [`NemoChonkMultiLaneEngine::decode_lanes_batch`] is new: it feeds a token to several lanes in
//! one pass, reading the weights once, and gives each lane the bits it would get alone.
//!
//! The MTP and DFlash-2 drafters follow one sequence, that of the *drafter owner*. A lane
//! becomes it when its first prompt chunk runs while there is no owner, and stops being it when
//! it is reset, a step of it fails, or a batch decodes it together with others. After that only
//! the co-drafter, which each lane has on the host, drafts for it until its next reset. Steps of
//! other lanes alone leave an idle owner, and what the drafters know of it, as they are.
//!
//! What the drafters know of an owner that a batch took from them stays valid up to that batch,
//! until they follow another sequence. If the lane returns to a prompt boundary before it, it is
//! the owner again. So it is if it decodes alone within [`MAX_RESYNC_TOKENS`] of it: the MTP drafter
//! then gets rows for the tokens in between, without the hidden states, which batches do not keep.
//! DFlash-2 cannot do that and rests until it has seen its window again.
//!
//! The recurrent state only moves forward. A lane can return to the end of its last prompt, whose
//! recurrent state it keeps on the host; to any other point only a reset or a restore leads.
//!
//! All lanes share one prefix cache, so what one lane saved can be restored into any other. A lane
//! that owns the drafters is saved with the rows of the MTP drafter, and its restore can make the
//! new lane their owner. Others are saved, and continue, without.
//!
//! [`NemoChonkMultiLaneEngine::persist_lane_async`] saves a lane while others go on. The store marks
//! what it wrote in the page table of the lane it is given, so only one lane is saved at a time, its
//! end is looked for with its own table, and it is waited for before that lane changes.

use std::path::Path;
use std::time::{Duration, Instant};

use bare_cuda::vmm::VmmSlabStats;
use bare_cuda::DeviceBuffer;

use crate::model_engine::BareModelEngine;
use crate::nemochonk_batch_sched::LaneSpecStep;
use crate::nemochonk_cache::{NemoChonkCacheStats, NemoChonkPrefixCache, NemoChonkPrefixSource};
use crate::nemochonk_config::NemoChonkConfig;
use crate::nemochonk_cuda::{GraphSlot, LanePtrs};
use crate::nemochonk_engine::{
    add_stats, Drafters, EngineLane, NemoChonkEngine, NemoChonkEngineOptions,
};
use crate::nemochonk_mtp::verify_row;
use crate::qwen4_shortlist::DraftShortlist;
use crate::sampling::{Rng, SamplingParams, SamplingScratch, TokenHistory};
use crate::tekken::TekkenTokenizer;

/// Most lanes of one engine.
pub const MAX_LANES: usize = 4;
/// Captured batch graphs kept at once. The least recently used one makes room for a new one.
const MAX_BATCH_GRAPHS: usize = 32;

/// Shortest time between two looks for the end of a spill, each of which goes through the files of
/// the store. Whoever needs the end waits for it instead.
const SPILL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Most tokens that the MTP drafter may have missed in batches and still go on with the lane. Rows
/// without hidden states draft worse, and nothing mends them.
const MAX_RESYNC_TOKENS: usize = 64;

/// Most tokens of a lane that the MTP drafter reads from the start to join it halfway. More would
/// hold up its answer for too long.
const MAX_COLD_CATCH_UP_TOKENS: usize = 32_768;

/// A lane with fewer tokens does not join halfway if that costs another lane at least this many
/// rows, which that one could still return to.
const LONG_DETACHED_ROWS: usize = 2048;

pub struct NemoChonkMultiLaneOptions {
    /// `cuda.max_seq_len` holds for each lane. The lanes share the prefix cache and its store.
    pub engine: NemoChonkEngineOptions,
    /// `1..=4`.
    pub num_lanes: usize,
}

/// Why a batched decode did not happen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkBatchError {
    /// The lane that alone is to blame. Nothing ran, so the others can go on without it.
    pub lane: Option<usize>,
    pub message: String,
}

impl NemoChonkBatchError {
    fn of_lane(lane: usize, error: String) -> Self {
        Self {
            lane: Some(lane),
            message: format!("NemoChonk lane {lane}: {error}"),
        }
    }
}

impl std::fmt::Display for NemoChonkBatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NemoChonkBatchError {}

impl From<String> for NemoChonkBatchError {
    fn from(message: String) -> Self {
        Self {
            lane: None,
            message,
        }
    }
}

impl From<NemoChonkBatchError> for String {
    fn from(error: NemoChonkBatchError) -> Self {
        error.message
    }
}

fn check_num_lanes(num_lanes: usize) -> Result<(), String> {
    if (1..=MAX_LANES).contains(&num_lanes) {
        Ok(())
    } else {
        Err(format!(
            "NemoChonk num_lanes {num_lanes} is outside 1..={MAX_LANES}"
        ))
    }
}

/// Checks the shape of a batched decode request.
fn check_batch(lanes: &[usize], tokens: usize, num_lanes: usize) -> Result<(), String> {
    if lanes.is_empty() || lanes.len() > num_lanes {
        return Err(format!(
            "a NemoChonk batch has 1..={num_lanes} lanes, not {}",
            lanes.len()
        ));
    }
    if lanes.len() != tokens {
        return Err(format!(
            "a NemoChonk batch of {} lanes got {tokens} tokens",
            lanes.len()
        ));
    }
    if !lanes.is_sorted_by(|a, b| a < b) {
        return Err(format!("NemoChonk batch lanes {lanes:?} must ascend"));
    }
    // The last is the largest.
    check_lane(lanes[lanes.len() - 1], num_lanes)
}

fn check_lane(lane: usize, num_lanes: usize) -> Result<(), String> {
    if lane < num_lanes {
        Ok(())
    } else {
        Err(format!(
            "NemoChonk lane {lane} is out of range for {num_lanes} lanes"
        ))
    }
}

/// The drafter owner after `lanes` were decoded: the drafters miss the tokens of their owner if it
/// is decoded with others. An owner that is not among `lanes` got no token they could miss.
fn owner_after_decode(owner: Option<usize>, lanes: &[usize]) -> Option<usize> {
    owner.filter(|owner| lanes == [*owner] || !lanes.contains(owner))
}

/// Which lane the drafters still have rows of though they do not follow it, and of how many tokens,
/// after a batch of `lanes` that were at `positions`. `owner` and `detached` are from before it.
fn detached_after_batch(
    owner: Option<usize>,
    detached: Option<(usize, usize)>,
    lanes: &[usize],
    positions: &[usize],
) -> Option<(usize, usize)> {
    if lanes.len() < 2 {
        return detached;
    }
    let mut batch = lanes.iter().zip(positions);
    let left = batch.find(|&(&lane, _)| owner == Some(lane));
    left.map(|(&lane, &pos)| (lane, pos)).or(detached)
}

/// How many tokens of `lane` the drafters, which follow no lane, still know, if that covers the
/// `boundary` tokens of its prompt boundary.
fn detached_rows(
    owner: Option<usize>,
    detached: Option<(usize, usize)>,
    lane: usize,
    boundary: Option<usize>,
) -> Option<usize> {
    let (of, synced) = detached.filter(|_| owner.is_none())?;
    let covered = boundary.is_some_and(|tokens| (1..=synced).contains(&tokens));
    (of == lane && covered).then_some(synced)
}

/// How many tokens the drafters, which follow no lane, know of `lanes`, if that is one lane with
/// `pos` tokens, decoded alone, of which they missed few enough to catch up.
fn resync_from(
    owner: Option<usize>,
    detached: Option<(usize, usize)>,
    lanes: &[usize],
    pos: usize,
) -> Option<usize> {
    let (of, synced) = detached.filter(|_| owner.is_none())?;
    let missed = pos.checked_sub(synced)?;
    (lanes == [of] && synced > 0 && (1..=MAX_RESYNC_TOKENS).contains(&missed)).then_some(synced)
}

/// Whether the MTP drafter may leave what it knows and read all `pos` tokens of `lane`, which
/// decodes while every other lane is idle. Not if it has rows of `lane`: those have hidden states,
/// and [`resync_from`] or the prompt boundary brings them back.
fn catches_up_cold(
    owner: Option<usize>,
    detached: Option<(usize, usize)>,
    lane: usize,
    pos: usize,
) -> bool {
    let free = match (owner, detached) {
        (Some(owner), _) => owner != lane,
        (None, Some((of, synced))) => {
            of != lane && (pos >= LONG_DETACHED_ROWS || synced < LONG_DETACHED_ROWS)
        }
        (None, None) => true,
    };
    free && (1..=MAX_COLD_CATCH_UP_TOKENS).contains(&pos)
}

/// Whether a prompt chunk of `lane`, which holds `pos` tokens, goes to the drafters too.
fn drafters_follow(owner: Option<usize>, lane: usize, pos: usize) -> bool {
    match owner {
        Some(owner) => owner == lane,
        None => pos == 0,
    }
}

/// How many tokens a speculative step may return. The last one is not fed yet and still needs
/// a position, except that a lane with a single position left predicts one last token.
fn step_limit(max_steps: usize, pos: usize, max_seq_len: usize) -> usize {
    max_steps.min(max_seq_len.saturating_sub(pos + 1)).max(1)
}

/// The lane that the store is writing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaneSpill {
    lane: usize,
    /// Its prompt boundary is to be written next.
    boundary_due: bool,
}

/// The parts of an engine that [`drain_lane_spill`] works with.
trait SpillLanes {
    /// Gives the store the page table of `lane`, which is being written, and returns whether no
    /// spill is pending any more. Waits until then if `wait`.
    fn drain(&mut self, lane: usize, wait: bool) -> Result<bool, String>;
    fn spill_pending(&self) -> bool;
    /// Starts to write the prompt boundary of `lane`, and returns whether there is something to
    /// write.
    fn start_boundary(&mut self, lane: usize) -> Result<bool, String>;
}

/// Takes `spill` as far as it goes without waiting, or to its end if `wait`. Returns what is left.
/// Failures are reported, and cost no more than what they kept from being saved.
fn drain_lane_spill(
    lanes: &mut impl SpillLanes,
    mut spill: LaneSpill,
    wait: bool,
) -> Option<LaneSpill> {
    let lane = spill.lane;
    let failed = |e: String| eprintln!("NemoChonk lane {lane}: SSD spill failed: {e}");
    loop {
        match lanes.drain(lane, wait) {
            Ok(true) => {}
            Ok(false) => return Some(spill),
            Err(e) => {
                failed(e);
                if lanes.spill_pending() {
                    return Some(spill);
                }
            }
        }
        if !std::mem::take(&mut spill.boundary_due) {
            return None;
        }
        let started = lanes.start_boundary(lane).unwrap_or_else(|e| {
            failed(e);
            false
        });
        if !started {
            return None;
        }
        if !wait {
            return Some(spill);
        }
    }
}

/// Captures bind lane addresses and each lane’s attention regime and score grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GraphKey {
    lane_mask: u8,
    sparse_mask: u8,
    keys: [usize; MAX_LANES],
}

impl GraphKey {
    fn new(lanes: impl IntoIterator<Item = (usize, bool, usize)>) -> Self {
        let mut key = Self {
            lane_mask: 0,
            sparse_mask: 0,
            keys: [0; MAX_LANES],
        };
        for (lane, sparse, keys) in lanes {
            key.keys[lane] = keys;
            key.lane_mask |= 1 << lane;
            key.sparse_mask |= u8::from(sparse) << lane;
        }
        key
    }
}

/// Values by [`GraphKey`], least recently used first.
struct GraphCache<T> {
    slots: Vec<(GraphKey, T)>,
}

impl<T> GraphCache<T> {
    fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// The value of `key`, made by `empty` if there is none.
    fn slot(&mut self, key: GraphKey, empty: impl FnOnce() -> T) -> &mut T {
        let entry = match self.slots.iter().position(|(k, _)| *k == key) {
            Some(at) => self.slots.remove(at),
            None => {
                if self.slots.len() == MAX_BATCH_GRAPHS {
                    self.slots.remove(0);
                }
                (key, empty())
            }
        };
        self.slots.push(entry);
        &mut self.slots.last_mut().expect("just pushed").1
    }
}

/// `1..=4` NemoChonk sequences that share weights. See the [module documentation](self).
pub struct NemoChonkMultiLaneEngine {
    // Fields drop in this order: what lives in the engine's context goes before the engine.
    graphs: GraphCache<GraphSlot>,
    /// Every lane but the active one, whose place is empty.
    parked: Vec<Option<EngineLane>>,
    /// The drafters, or the empty place they left while the engine has them.
    drafters: Drafters,
    /// `[num_lanes, vocab]` FP32: the logits of a batched step.
    logits: DeviceBuffer,
    /// Turned to lane `active`. Has the drafters if `attached`.
    engine: NemoChonkEngine,
    active: usize,
    attached: bool,
    /// The lane whose sequence the drafters have followed without a gap.
    drafter_owner: Option<usize>,
    /// While there is no owner: the lane that a batch took the drafters from, and how many of its
    /// tokens they had seen. Their rows of those are still in place.
    detached_owner: Option<(usize, usize)>,
    /// What [`Self::persist_lane_async`] started and nobody saw the end of.
    pending_spill: Option<LaneSpill>,
    last_spill_poll: Option<Instant>,
    /// State addresses of every lane.
    states: Vec<LanePtrs>,
}

impl NemoChonkMultiLaneEngine {
    /// Loads the weights once and `num_lanes` empty lanes. The startup budget covers the fixed
    /// state of every lane, the first cache pages of each, and the drafters, before anything is
    /// allocated.
    pub fn load(model_dir: &Path, opts: NemoChonkMultiLaneOptions) -> Result<Self, String> {
        check_num_lanes(opts.num_lanes)?;
        Self::load_with_tokenizer(model_dir, TekkenTokenizer::from_dir(model_dir)?, opts)
    }

    /// [`Self::load`] with a tokenizer that does not come from `model_dir`.
    pub fn load_with_tokenizer(
        model_dir: &Path,
        tokenizer: TekkenTokenizer,
        opts: NemoChonkMultiLaneOptions,
    ) -> Result<Self, String> {
        check_num_lanes(opts.num_lanes)?;
        let (mut engine, others, logits) =
            NemoChonkEngine::load_lanes(model_dir, tokenizer, opts.engine, opts.num_lanes)?;
        let mut states = vec![engine.target().lane_ptrs()];
        states.extend(others.iter().map(EngineLane::ptrs));
        let mut drafters = Drafters::default();
        engine.swap_drafters(&mut drafters);
        Ok(Self {
            graphs: GraphCache::new(),
            parked: std::iter::once(None)
                .chain(others.into_iter().map(Some))
                .collect(),
            drafters,
            logits,
            engine,
            active: 0,
            attached: false,
            drafter_owner: None,
            detached_owner: None,
            pending_spill: None,
            last_spill_poll: None,
            states,
        })
    }

    pub fn num_lanes(&self) -> usize {
        self.states.len()
    }

    /// Most tokens per lane.
    pub fn max_seq_len(&self) -> usize {
        self.engine.max_seq_len()
    }

    pub fn vocab_size(&self) -> usize {
        self.engine.vocab_size()
    }

    pub fn eos_token_id(&self) -> u32 {
        self.engine.eos_token_id()
    }

    /// Attention cache memory of all lanes and the MTP drafter.
    pub fn vmm_stats(&self) -> VmmSlabStats {
        let parked = self.parked.iter().flatten().map(EngineLane::vmm_stats);
        let engine = add_stats(self.engine.vmm_stats(), self.drafters.vmm_stats());
        parked.fold(engine, add_stats)
    }

    /// Cache growth that the memory budget, which all lanes share, denied so far.
    pub fn vmm_denied_total(&self) -> u64 {
        self.engine.vmm_denied_total()
    }

    pub fn tokenizer(&self) -> &TekkenTokenizer {
        self.engine.tokenizer()
    }

    pub fn config(&self) -> &NemoChonkConfig {
        self.engine.config()
    }

    /// Whether the MTP drafter is loaded.
    pub fn has_mtp(&self) -> bool {
        self.engine.has_mtp() || self.drafters.has_mtp()
    }

    /// Whether the DFlash-2 drafter is loaded.
    pub fn has_dflash2(&self) -> bool {
        self.engine.has_dflash2() || self.drafters.has_dflash2()
    }

    /// The lane that the MTP and DFlash-2 drafters follow, if any.
    pub fn drafter_owner(&self) -> Option<usize> {
        self.drafter_owner
    }

    /// Whether the drafters follow `lane` once it is at its prompt boundary: they follow it now,
    /// or a batch took them from it after the boundary and they still have its rows.
    pub fn boundary_reclaims_drafters(&self, lane: usize) -> bool {
        self.drafter_owner == Some(lane) || self.detached_rows(lane).is_some()
    }

    fn detached_rows(&self, lane: usize) -> Option<usize> {
        let boundary = self.lane_prompt_boundary_tokens(lane).map(<[u32]>::len);
        detached_rows(self.drafter_owner, self.detached_owner, lane, boundary)
    }

    /// Whether the suffix co-drafter is on. Every lane has its own.
    pub fn has_codrafter(&self) -> bool {
        self.engine.has_codrafter()
    }

    pub fn fp8_trunk(&self) -> bool {
        self.engine.fp8_trunk()
    }

    pub fn fp8_gdp(&self) -> bool {
        self.engine.fp8_gdp()
    }

    /// Whether prefill runs the BARE FAST kernels and chunks.
    pub fn fast_prefill(&self) -> bool {
        self.engine.target().fast_prefill()
    }

    /// Most tokens per prefill pass: more in BARE FAST than in BARE EXACT.
    pub fn prefill_rows(&self) -> usize {
        self.engine.prefill_rows()
    }

    /// [`NemoChonkEngine::set_shortlist`]. Never changes the output.
    pub fn set_shortlist(&mut self, shortlist: Option<DraftShortlist>) -> Result<(), String> {
        let ids = shortlist.as_ref().map(DraftShortlist::token_ids);
        self.with_drafters(|engine| engine.set_shortlist(ids))
    }

    /// [`NemoChonkEngine::set_q4_draft_head`]. Never changes the output.
    pub fn set_q4_draft_head(&mut self, enabled: bool) -> Result<(), String> {
        self.with_drafters(|engine| engine.set_q4_draft_head(enabled))
    }

    /// Tokens `lane` holds; none if there is no such lane.
    pub fn lane_resident_tokens(&self, lane: usize) -> &[u32] {
        match self.parked.get(lane) {
            Some(Some(parked)) => parked.resident_tokens(),
            Some(None) => self.engine.resident_tokens(),
            None => &[],
        }
    }

    /// Whether `lane` can go on, or be reused, without a reset.
    pub fn lane_is_valid(&self, lane: usize) -> bool {
        match self.parked.get(lane) {
            Some(Some(parked)) => parked.is_valid(),
            Some(None) => self.engine.is_valid(),
            None => false,
        }
    }

    /// Logits after the last token of `lane`. Empty for an empty lane, after a prompt chunk
    /// without `predict`, and if there is no such lane.
    ///
    /// # Panics
    /// If a copy from the device fails, which means that the device is lost.
    pub fn lane_logits(&self, lane: usize) -> &[f32] {
        match self.parked.get(lane) {
            Some(Some(parked)) => parked.logits(),
            Some(None) => self.engine.logits(),
            None => &[],
        }
    }

    // ------------------------------------------------------------------------ lanes

    /// Turns the engine to `lane`, with the drafters if they follow it.
    fn activate(&mut self, lane: usize) -> Result<(), String> {
        if let Some(mut next) = self.parked[lane].take() {
            let swapped = self.engine.swap_lane(&mut next);
            // Without the swap, `next` still is `lane`.
            let place = if swapped.is_ok() { self.active } else { lane };
            self.parked[place] = Some(next);
            swapped?;
            self.active = lane;
        }
        self.attach_drafters(self.drafter_owner == Some(lane));
        Ok(())
    }

    fn attach_drafters(&mut self, attached: bool) {
        if self.attached != attached {
            self.engine.swap_drafters(&mut self.drafters);
            self.attached = attached;
        }
    }

    /// Runs `f`, which does not step the engine, while the engine has the drafters.
    fn with_drafters<T>(&mut self, f: impl FnOnce(&mut NemoChonkEngine) -> T) -> T {
        let attached = self.attached;
        self.attach_drafters(true);
        let result = f(&mut self.engine);
        self.attach_drafters(attached);
        result
    }

    /// Turns the engine to `lane` and checks that it can take `tokens`.
    fn activate_for(&mut self, lane: usize, tokens: &[u32]) -> Result<(), String> {
        self.activate(lane)?;
        self.engine
            .check(tokens)
            .map_err(|e| format!("NemoChonk lane {lane}: {e}"))
    }

    /// Runs `f`, a step of the active lane. The drafters are not in step with a lane that failed.
    fn step<T>(
        &mut self,
        f: impl FnOnce(&mut NemoChonkEngine) -> Result<T, String>,
    ) -> Result<T, String> {
        let result = f(&mut self.engine);
        if result.is_err() {
            self.drafters_lose(self.active);
        }
        result
    }

    /// Gives the drafters back to `lane`, which is active and about to decode alone, if it lost
    /// them to a batch only [`MAX_RESYNC_TOKENS`] ago. Returns whether it did. Then the lane has to
    /// take a plain step before it drafts: a batch leaves no hidden state to draft from.
    fn resync_drafters(&mut self, lane: usize) -> bool {
        let (owner, detached) = (self.drafter_owner, self.detached_owner);
        let synced = resync_from(owner, detached, &[lane], self.engine.pos());
        let Some(synced) = synced.filter(|_| self.has_mtp()) else {
            return false;
        };
        self.detached_owner = None;
        self.attach_drafters(true);
        let resynced = self.engine.resync_mtp(synced);
        if let Err(e) = &resynced {
            // The lane itself is fine, and goes on without them.
            eprintln!("NemoChonk lane {lane}: the drafters cannot catch up: {e}");
            self.attach_drafters(false);
            if let Err(e) = self.reset_drafters() {
                eprintln!("NemoChonk: the drafters cannot be reset: {e}");
            }
            return false;
        }
        self.drafter_owner = Some(lane);
        true
    }

    /// Gives the MTP drafter to `lane`, which has tokens that it did not see, also if it follows
    /// another lane. Every other lane must be idle. Returns whether it did; then the next step of
    /// the lane has to be [`Self::decode_lanes_batch`] of it alone, since a batch leaves no hidden
    /// state to draft from.
    ///
    /// It does not for a lane that is too long, or that can have its own rows back, nor while a
    /// turn is being saved, perhaps with the rows that this would replace. After an error the
    /// drafters follow no lane. No lane changes in any case.
    pub fn catch_up_drafters(&mut self, lane: usize) -> Result<bool, String> {
        check_lane(lane, self.num_lanes())?;
        let pos = self.lane_resident_tokens(lane).len();
        if !self.has_mtp()
            || !self.lane_is_valid(lane)
            || self.pending_spill.is_some()
            || !catches_up_cold(self.drafter_owner, self.detached_owner, lane, pos)
        {
            return Ok(false);
        }
        self.release_drafters();
        self.activate(lane)?;
        self.reset_drafters()?;
        self.attach_drafters(true);
        let synced = self.engine.sync_mtp_cold();
        if let Err(e) = synced {
            self.attach_drafters(false);
            let reset = self.reset_drafters();
            return Err(match reset {
                Ok(()) => e,
                Err(reset) => format!("{e}; no reset either: {reset}"),
            });
        }
        self.drafter_owner = Some(lane);
        Ok(true)
    }

    /// Notes that the sequence of `lane` ends or changes, if it is one that the drafters know.
    fn drafters_lose(&mut self, lane: usize) {
        self.drafter_owner = self.drafter_owner.filter(|&owner| owner != lane);
        self.detached_owner = self.detached_owner.filter(|&(owner, _)| owner != lane);
    }

    /// Makes the drafters, which the engine does not have, forget every sequence.
    fn reset_drafters(&mut self) -> Result<(), String> {
        self.detached_owner = None;
        self.drafters.reset()
    }

    /// Empties `lane`: zeroes its recurrent state, forgets its tokens and logits, returns its
    /// cache pages if shrinking is on, and frees the drafters if they followed it. The other
    /// lanes keep their state.
    pub fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        check_lane(lane, self.num_lanes())?;
        self.finish_spill_of(&[lane]);
        let owned = self.drafter_owner == Some(lane);
        self.drafters_lose(lane);
        self.activate(lane)?;
        self.engine.reset_caches()?;
        if owned {
            self.reset_drafters()?;
        }
        Ok(())
    }

    /// Detaches the drafters from whichever idle lane last owned them without resetting any
    /// lane's target KV cache, so the next lane starting at position 0 can claim MTP / DFlash-2.
    pub fn release_drafters(&mut self) {
        // A lane is saved with the rows of the drafter as long as it has them.
        self.flush_pending_spills();
        self.drafter_owner = None;
        self.attach_drafters(false);
    }

    // ----------------------------------------------------------------- prefix reuse

    /// Remembers the state of `lane` as the end of its prompt. Call it after the last prompt
    /// chunk and before the first decode step.
    pub fn capture_lane_prompt_boundary(&mut self, lane: usize) -> Result<(), String> {
        check_lane(lane, self.num_lanes())?;
        self.finish_spill_of(&[lane]);
        self.activate(lane)?;
        self.engine.capture_prompt_boundary()
    }

    /// The last prompt of `lane`, if the lane can return to its end.
    pub fn lane_prompt_boundary_tokens(&self, lane: usize) -> Option<&[u32]> {
        match self.parked.get(lane)? {
            Some(parked) => parked.prompt_boundary_tokens(),
            None => self.engine.prompt_boundary_tokens(),
        }
    }

    /// [`NemoChonkEngine::rewind_to_prompt_boundary`] for `lane`. The drafters stay with it if
    /// they followed it, and return to it if [`Self::boundary_reclaims_drafters`].
    pub fn rewind_lane_to_prompt_boundary(
        &mut self,
        lane: usize,
        prompt: &[u32],
    ) -> Result<Option<usize>, String> {
        check_lane(lane, self.num_lanes())?;
        self.finish_spill_of(&[lane]);
        self.activate(lane)?;
        let detached = self.detached_rows(lane);
        if detached.is_some() {
            // The rewind has to take them back to the boundary too.
            self.detached_owner = None;
            self.drafter_owner = Some(lane);
            self.attach_drafters(true);
        }
        let rewound = self.step(|engine| engine.rewind_to_prompt_boundary(prompt));
        if let (Some(synced), Ok(None) | Err(_)) = (detached, &rewound) {
            self.drafter_owner = None;
            self.attach_drafters(false);
            // Without a rewind, the lane and the rows are as before.
            self.detached_owner = rewound.is_ok().then_some((lane, synced));
        }
        rewound
    }

    /// What the prefix cache and its store have of `prompt`, for [`Self::restore_lane`]. Each
    /// comes with its length, which is less than that of `prompt`. Waits for a pending spill, whose
    /// prefix may be the best one.
    pub fn stored_prefixes(&mut self, prompt: &[u32]) -> Vec<(usize, NemoChonkPrefixSource)> {
        self.flush_pending_spills();
        self.engine.stored_prefixes(prompt)
    }

    /// Replaces the state of `lane` with a stored one and returns its length. The lane becomes
    /// the drafter owner if there is no other and the stored state has the drafter's rows. If
    /// this fails, the lane is empty.
    pub fn restore_lane(
        &mut self,
        lane: usize,
        source: NemoChonkPrefixSource,
    ) -> Result<usize, String> {
        check_lane(lane, self.num_lanes())?;
        self.flush_pending_spills();
        self.drafters_lose(lane);
        self.activate(lane)?;
        let claim = self.drafter_owner.is_none() && (self.has_mtp() || self.has_dflash2());
        if claim {
            self.reset_drafters()?;
            self.attach_drafters(true);
        }
        let restored = self.engine.restore_stored(source);
        if claim {
            if restored.is_ok() && self.engine.restored_drafter_state() {
                self.drafter_owner = Some(lane);
            } else {
                self.attach_drafters(false);
            }
        }
        restored
    }

    /// [`NemoChonkEngine::persist_prefix`] for `lane`. All is on disk when this returns.
    pub fn persist_lane(&mut self, lane: usize, boundary: bool) -> Result<bool, String> {
        check_lane(lane, self.num_lanes())?;
        self.flush_pending_spills();
        self.activate(lane)?;
        self.engine.persist_prefix(boundary)
    }

    /// [`Self::persist_lane`] that only copies the lane to the host and returns whether the store
    /// has something to write, which its own thread does while other lanes decode. Call
    /// [`Self::poll_pending_spills`] between steps, and [`Self::flush_pending_spills`] when there
    /// are none. Waits for the lane that was saved before this one, if that is not finished.
    pub fn persist_lane_async(&mut self, lane: usize, boundary: bool) -> Result<bool, String> {
        check_lane(lane, self.num_lanes())?;
        self.flush_pending_spills();
        self.activate(lane)?;
        let saved = self.engine.persist_prefix_async(boundary)?;
        self.pending_spill = saved.spilled.then_some(LaneSpill {
            lane,
            boundary_due: saved.boundary_due,
        });
        self.last_spill_poll = Some(Instant::now());
        Ok(saved.spilled)
    }

    /// The lane that [`Self::persist_lane_async`] is not known to have finished.
    pub fn pending_spill_lane(&self) -> Option<usize> {
        self.pending_spill.map(|spill| spill.lane)
    }

    /// Goes on with what [`Self::persist_lane_async`] started, without waiting for the disk. Cheap
    /// enough to call after every step.
    pub fn poll_pending_spills(&mut self) {
        let recent = |at: Instant| at.elapsed() < SPILL_POLL_INTERVAL;
        if self.pending_spill.is_none() || self.last_spill_poll.is_some_and(recent) {
            return;
        }
        self.drain_pending_spill(false);
        self.last_spill_poll = Some(Instant::now());
    }

    /// Waits until everything that [`Self::persist_lane_async`] started is on disk.
    pub fn flush_pending_spills(&mut self) {
        self.drain_pending_spill(true);
    }

    fn drain_pending_spill(&mut self, wait: bool) {
        if let Some(spill) = self.pending_spill.take() {
            self.pending_spill = drain_lane_spill(self, spill, wait);
        }
    }

    /// Waits for the pending spill if it is of one of `lanes`, which are about to change.
    fn finish_spill_of(&mut self, lanes: &[usize]) {
        let pending = self.pending_spill_lane();
        if pending.is_some_and(|lane| lanes.contains(&lane)) {
            self.flush_pending_spills();
        }
    }

    /// All zero without a prefix cache.
    pub fn prefix_cache_stats(&self) -> NemoChonkCacheStats {
        let cache = self.engine.prefix_cache();
        cache.map_or_else(Default::default, NemoChonkPrefixCache::stats)
    }

    // ------------------------------------------------------------------------ steps

    /// Appends prompt tokens to `lane`, in passes of up to [`Self::prefill_rows`].
    /// [`Self::lane_logits`] then
    /// describes the last one if `predict`, and is empty otherwise.
    ///
    /// The first chunk of a lane makes it the drafter owner if there is none.
    pub fn prefill_lane_chunk(
        &mut self,
        lane: usize,
        tokens: &[u32],
        predict: bool,
    ) -> Result<(), String> {
        check_lane(lane, self.num_lanes())?;
        if tokens.is_empty() {
            return Err("a NemoChonk prompt chunk needs at least one token".into());
        }
        self.finish_spill_of(&[lane]);
        self.activate_for(lane, tokens)?;
        // Without memory for the cache rows, the lane stays as it is.
        self.engine.target_mut().begin(tokens)?;
        let pos = self.engine.pos();
        let drafters = self.has_mtp() || self.has_dflash2();
        if drafters && drafters_follow(self.drafter_owner, lane, pos) {
            if pos == 0 {
                self.drafter_owner = None;
                self.attach_drafters(false);
                self.reset_drafters()?;
            }
            self.drafter_owner = Some(lane);
            self.attach_drafters(true);
        }
        self.step(|engine| engine.prefill_tokens(tokens, predict))?;
        Ok(())
    }

    /// Feeds `tokens[i]` to `lanes[i]`, in one pass over the weights, and returns the logits
    /// after each. They equal those of decoding each lane alone bit for bit. Lanes must ascend.
    ///
    /// A request that is refused, or for which cache memory runs out, changes no lane, and the
    /// error names the lane if it is only one's fault. If the pass itself fails, all of `lanes`
    /// need a reset.
    ///
    /// The drafters stop following their owner if it is decoded together with other lanes. If it is
    /// soon decoded alone again, they catch up.
    pub fn decode_lanes_batch(
        &mut self,
        lanes: &[usize],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, NemoChonkBatchError> {
        check_batch(lanes, tokens.len(), self.num_lanes())?;
        self.finish_spill_of(lanes);
        for (&lane, token) in lanes.iter().zip(tokens) {
            self.activate(lane)?;
            let checked = self.engine.check(std::slice::from_ref(token));
            checked.map_err(|e| NemoChonkBatchError::of_lane(lane, e))?;
        }
        // Backing the cache rows can fail, but advances nothing.
        let mut positions = Vec::with_capacity(lanes.len());
        for (&lane, token) in lanes.iter().zip(tokens) {
            self.activate(lane)?;
            positions.push(self.engine.pos());
            let target = self.engine.target_mut();
            let begun = target.begin(std::slice::from_ref(token));
            begun.map_err(|e| NemoChonkBatchError::of_lane(lane, e))?;
        }
        let drafters = self.has_mtp() || self.has_dflash2();
        let detached = (self.drafter_owner, self.detached_owner);
        let detached = detached_after_batch(detached.0, detached.1, lanes, &positions);
        self.drafter_owner = owner_after_decode(self.drafter_owner, lanes);
        if let (&[lane], &[token]) = (lanes, tokens) {
            // The lane's own decode graph, which also shows the token to the drafters.
            self.activate(lane)?;
            self.resync_drafters(lane);
            self.step(|engine| engine.plain_step(token))?;
            return Ok(vec![self.engine.logits().to_vec()]);
        }

        // Until the pass is known to have succeeded.
        self.detached_owner = None;
        for &lane in lanes {
            match &mut self.parked[lane] {
                Some(parked) => parked.invalidate(),
                None => self.engine.invalidate(),
            }
        }
        let target = self.engine.target_mut();
        let rows: Vec<_> = lanes
            .iter()
            .zip(&positions)
            .map(|(&lane, &pos)| target.lane_row(&self.states[lane], pos))
            .collect();
        let slot = target.uses_graphs().then(|| {
            let key = GraphKey::new(lanes.iter().zip(&rows).map(|(&id, row)| (id, row.sparse, row.keys)));
            self.graphs.slot(key, || GraphSlot::Empty)
        });
        let logits = target.run_lanes(&rows, (tokens, &positions), &self.logits, slot)?;
        for ((&lane, &token), logits) in lanes.iter().zip(tokens).zip(&logits) {
            self.activate(lane)?;
            self.engine.record_lane_step(token, logits.clone());
        }
        self.detached_owner = detached.filter(|_| drafters);
        Ok(logits)
    }

    /// Continues `lane` alone after `anchor`, the token chosen last and not fed yet, and returns
    /// `1..=max_steps` tokens that follow it.
    ///
    /// Of `anchor` and the returned tokens, the lane then holds all but the last returned one,
    /// which is the caller's next `anchor`; this is also so if that token is `</s>` or the
    /// `max_steps`th. A step ends early at `</s>`, where the drafts end or are rejected, and at
    /// the context limit.
    ///
    /// If the drafters follow this lane, it runs one speculative round of the co-drafter,
    /// DFlash-2, or the MTP drafter, whichever is ready first in this order. Otherwise only the
    /// co-drafter drafts. Without a draft, and when the drafters just caught up with the lane after
    /// a batch, it decodes one token, as [`Self::decode_lanes_batch`] does. Greedy output is that of plain decoding, and sampled
    /// tokens follow the target's distribution exactly.
    ///
    /// `history` must hold the prompt and every token chosen so far, `anchor` included. This
    /// call pushes the tokens it returns, so the caller must not.
    pub fn single_lane_spec_step(
        &mut self,
        lane: usize,
        anchor: u32,
        max_steps: usize,
        sampling: &SamplingParams,
        history: &mut TokenHistory,
        rng: &mut Rng,
    ) -> Result<LaneSpecStep, String> {
        check_lane(lane, self.num_lanes())?;
        if max_steps == 0 {
            return Err("a NemoChonk speculative step needs max_steps of at least 1".into());
        }
        self.finish_spill_of(&[lane]);
        self.activate_for(lane, &[anchor])?;
        let most = step_limit(max_steps, self.engine.pos(), self.max_seq_len());
        let round = match self.resync_drafters(lane) {
            true => None,
            false => self.step(|e| e.spec_round(anchor, most, sampling, history, rng))?,
        };
        if let Some(round) = round {
            self.drafter_owner = owner_after_decode(self.drafter_owner, &[lane]);
            return Ok(round);
        }
        let rows = self.decode_lanes_batch(&[lane], &[anchor])?;
        let mut scratch = SamplingScratch::default();
        let probs = scratch.target_probs(sampling, &rows[0], self.vocab_size(), history, &[]);
        let next = verify_row(probs, None, rng);
        history.push(next);
        Ok(LaneSpecStep {
            tokens: vec![next],
            ..Default::default()
        })
    }
}

impl SpillLanes for NemoChonkMultiLaneEngine {
    fn drain(&mut self, lane: usize, wait: bool) -> Result<bool, String> {
        self.engine.drain_spill(self.parked[lane].as_mut(), wait)
    }

    fn spill_pending(&self) -> bool {
        self.engine.spill_pending()
    }

    fn start_boundary(&mut self, lane: usize) -> Result<bool, String> {
        self.activate(lane)?;
        self.engine.spill_boundary_async()
    }
}

impl Drop for NemoChonkMultiLaneEngine {
    fn drop(&mut self) {
        // The fields free device memory, so finish its users first. Nothing to do on failure.
        let _ = self.engine.target().ctx().set_current();
        self.flush_pending_spills();
        let _ = self.engine.target().stream().synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_cache::tests::{adapter, decode, device, fp, pages, TempStore};
    use crate::nemochonk_cache::{stored_pages, NemoChonkPromptBoundary, PromptBoundaryDevice};
    use crate::nemochonk_codrafter::NemoChonkCoDrafterConfig;
    use crate::nemochonk_cuda::tests::{argmax, full_params, realdims_dir};
    use crate::nemochonk_cuda::{Config, NemoChonkCudaEngine, NemoChonkCudaOptions};
    use crate::nemochonk_engine::tests::synth_tokenizer;
    use crate::nemochonk_kv::NEMOCHONK_PAGE_TOKENS;
    use crate::nemochonk_v2::HybridPageSource;
    use crate::prefix_cache::ssd_cache::page_state::{PageBackingState, PageMetaTable};
    use crate::prefix_cache::ssd_cache::v2_store::V2Store;
    use std::collections::HashSet;

    #[test]
    fn nemochonk_lanes_are_one_to_four() {
        for lanes in 1..=MAX_LANES {
            assert!(check_num_lanes(lanes).is_ok());
        }
        for num_lanes in [0, 5] {
            let opts = NemoChonkMultiLaneOptions {
                engine: NemoChonkEngineOptions::default(),
                num_lanes,
            };
            // Refused before the directory is looked at.
            let error = NemoChonkMultiLaneEngine::load(Path::new("/nonexistent"), opts).err();
            assert!(error.unwrap().contains("num_lanes"), "{num_lanes}");
        }
    }

    /// The startup budget grows by exactly one lane's state, logits row and first cache pages.
    #[test]
    fn nemochonk_lane_budget_is_linear_in_the_lanes() {
        const GRANULE: usize = 2 << 20;
        let cfg = Config::parse(&full_params()).unwrap();
        let budget = |lanes| cfg.lane_budget(lanes, 32768, GRANULE).unwrap();
        // 32 recurrent layers: BF16 `[16896, 3]` and FP32 `[24, 64, 128]`.
        let recurrent: u64 = 32 * (16896 * 3 * 2 + 24 * 64 * 128 * 4);
        let (hidden, pos, logits) = (3072 * 2, 4, 262144 * 4);
        // 8 attention layers with rows of 528 and 132 bytes.
        let (planes, full) = (16, 8 * (528 + 132) * 32768);
        // The engine itself counts the first lane's state.
        assert_eq!(budget(1).fixed, logits);
        for lanes in 1..=MAX_LANES as u64 {
            let now = budget(lanes as usize);
            assert_eq!(now.initial_kv, lanes * planes * GRANULE as u64);
            assert_eq!(now.max_kv, lanes * full);
            if lanes > 1 {
                let delta = now.fixed - budget(lanes as usize - 1).fixed;
                assert_eq!(delta, recurrent + hidden + pos + logits);
            }
        }
        // Without demand paging nothing is committed later.
        assert_eq!(cfg.lane_budget(4, 32768, 0).unwrap().initial_kv, 0);
    }

    fn all_keys() -> Vec<GraphKey> {
        let mut keys = Vec::new();
        for lanes in 1u8..1 << MAX_LANES {
            for sparse in (0..=lanes).filter(|sparse| sparse & !lanes == 0) {
                let set = (0..MAX_LANES).filter(|l| lanes >> l & 1 == 1);
                keys.push(GraphKey::new(set.map(|l| (l, sparse >> l & 1 == 1, 4096))));
                let want = GraphKey {
                    lane_mask: lanes,
                    sparse_mask: sparse,
                    keys: std::array::from_fn(|l| if lanes >> l & 1 == 1 { 4096 } else { 0 }),
                };
                assert_eq!(keys.last(), Some(&want));
            }
        }
        keys
    }

    #[test]
    fn nemochonk_batch_graph_keys_include_each_grid() {
        let key = |a, b| GraphKey::new([(0, true, a), (2, true, b)]);
        assert_ne!(key(4096, 8192), key(8192, 4096));
        assert_ne!(key(4096, 8192), key(4096, 16384));
    }

    #[test]
    fn nemochonk_batch_graph_keys_tell_every_regime_apart() {
        let keys = all_keys();
        // Every lane is absent, dense or sparse, but not all are absent.
        assert_eq!(keys.len(), 3usize.pow(MAX_LANES as u32) - 1);
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn nemochonk_batch_graph_cache_keeps_the_32_latest() {
        let keys = all_keys();
        assert!(keys.len() > MAX_BATCH_GRAPHS + 1);
        let mut cache = GraphCache::new();
        for (i, &key) in keys[..MAX_BATCH_GRAPHS].iter().enumerate() {
            assert_eq!(*cache.slot(key, || i), i);
        }
        // Using the oldest one keeps it; the next oldest goes.
        assert_eq!(*cache.slot(keys[0], || 99), 0);
        cache.slot(keys[MAX_BATCH_GRAPHS], || 100);
        assert_eq!(cache.slots.len(), MAX_BATCH_GRAPHS);
        assert_eq!(*cache.slot(keys[0], || 99), 0);
        assert_eq!(*cache.slot(keys[2], || 99), 2);
        assert_eq!(*cache.slot(keys[1], || 99), 99);
        for &key in &keys {
            cache.slot(key, || 0);
            assert!(cache.slots.len() <= MAX_BATCH_GRAPHS);
        }
    }

    #[test]
    fn nemochonk_batch_requests_are_checked() {
        for lanes in [&[0][..], &[3], &[0, 2], &[0, 1, 2, 3]] {
            assert!(check_batch(lanes, lanes.len(), 4).is_ok(), "{lanes:?}");
        }
        for (lanes, tokens, num_lanes) in [
            (&[][..], 0, 4),
            (&[0, 1], 1, 4),
            (&[0], 2, 4),
            (&[1, 0], 2, 4),
            (&[1, 1], 2, 4),
            (&[4], 1, 4),
            (&[0, 2], 2, 2),
            (&[0, 1, 2], 3, 2),
        ] {
            assert!(check_batch(lanes, tokens, num_lanes).is_err(), "{lanes:?}");
        }
    }

    #[test]
    fn nemochonk_batch_errors_name_the_lane_at_fault() {
        let error = NemoChonkBatchError::of_lane(2, "no memory".into());
        assert_eq!(error.lane, Some(2));
        assert_eq!(String::from(error), "NemoChonk lane 2: no memory");
        assert_eq!(NemoChonkBatchError::from("lost".to_string()).lane, None);
    }

    #[test]
    fn nemochonk_drafters_follow_one_lane_without_gaps() {
        // Free drafters go to a lane that starts, never to one that they have not seen start.
        assert!(drafters_follow(None, 2, 0));
        assert!(!drafters_follow(None, 2, 7));
        assert!(drafters_follow(Some(2), 2, 7));
        assert!(!drafters_follow(Some(1), 2, 0));
        // They stay in step while the owner is decoded alone, or not at all.
        for lanes in [&[1][..], &[0], &[2, 3]] {
            assert_eq!(owner_after_decode(Some(1), lanes), Some(1), "{lanes:?}");
        }
        for lanes in [&[0, 1][..], &[1, 2], &[0, 1, 2, 3]] {
            assert_eq!(owner_after_decode(Some(1), lanes), None, "{lanes:?}");
        }
        for lanes in [&[1][..], &[0, 1]] {
            assert_eq!(owner_after_decode(None, lanes), None, "{lanes:?}");
        }
    }

    /// A short request in another lane, from its first chunk to its last token, leaves an idle
    /// owner alone.
    #[test]
    fn nemochonk_drafters_stay_with_an_idle_owner() {
        let owner = Some(0);
        assert!(!drafters_follow(owner, 1, 0));
        let owner = owner_after_decode(owner, &[1]);
        assert_eq!(owner, Some(0));
        assert!(drafters_follow(owner, 0, 15_000));
        // A batch with the owner ends it, and lane 0 cannot claim them back halfway.
        let owner = owner_after_decode(owner, &[0, 1]);
        assert_eq!(owner, None);
        assert!(!drafters_follow(owner, 0, 15_000));
    }

    /// The rows of an owner that joins a batch count up to that batch, for a boundary before it.
    #[test]
    fn nemochonk_detached_drafters_keep_the_rows_from_before_the_batch() {
        // The first batch with the owner decides; later ones and other lanes change nothing.
        let detached = detached_after_batch(Some(2), None, &[0, 2], &[70, 900]);
        assert_eq!(detached, Some((2, 900)));
        for (lanes, positions) in [(&[0, 2][..], &[71, 901][..]), (&[0, 1], &[72, 5])] {
            assert_eq!(
                detached_after_batch(None, detached, lanes, positions),
                detached
            );
        }
        assert_eq!(detached_after_batch(None, detached, &[2], &[902]), detached);
        // An owner that is alone, or not in the batch, is not detached.
        assert_eq!(detached_after_batch(Some(2), None, &[2], &[900]), None);
        assert_eq!(detached_after_batch(Some(2), None, &[0, 1], &[70, 5]), None);

        for (boundary, want) in [
            (None, None),
            (Some(0), None),
            (Some(1), Some(900)),
            (Some(900), Some(900)),
            (Some(901), None),
        ] {
            let rows = detached_rows(None, detached, 2, boundary);
            assert_eq!(rows, want, "{boundary:?}");
        }
        assert_eq!(detached_rows(None, detached, 0, Some(1)), None);
        assert_eq!(detached_rows(None, None, 2, Some(1)), None);
        // They follow another lane now.
        assert_eq!(detached_rows(Some(0), detached, 2, Some(1)), None);
    }

    /// A lane that decodes alone soon after a batch took its drafters gets them back.
    #[test]
    fn nemochonk_drafters_catch_up_with_a_lane_after_a_short_batch() {
        // Lane 1 drafts alone up to 900 tokens, then lane 0 joins for `steps` batches.
        for (steps, want) in [(1, Some(900)), (63, Some(900)), (64, Some(900)), (65, None)] {
            let (mut owner, mut detached) = (Some(1), None);
            for step in 0..steps {
                let (lanes, positions) = ([0, 1], [20 + step, 900 + step]);
                detached = detached_after_batch(owner, detached, &lanes, &positions);
                owner = owner_after_decode(owner, &lanes);
                // Nobody catches up while the batch goes on.
                assert_eq!(resync_from(owner, detached, &lanes, 901 + step), None);
            }
            assert_eq!((owner, detached), (None, Some((1, 900))));
            let pos = 900 + steps;
            assert_eq!(resync_from(owner, detached, &[1], pos), want, "{steps}");
            // The drafters do not know the other lane.
            assert_eq!(resync_from(owner, detached, &[0], pos), None);
            if want.is_some() {
                // The lane owns them as before, and can lose them again at its new position.
                let owner = Some(1);
                assert_eq!(owner_after_decode(owner, &[1]), owner);
                assert_eq!(resync_from(owner, None, &[1], pos + 1), None);
                let again = detached_after_batch(owner, None, &[0, 1], &[90, pos + 1]);
                assert_eq!(again, Some((1, pos + 1)));
                assert_eq!(resync_from(None, again, &[1], pos + 2), Some(pos + 1));
            }
        }
        // Not once they follow another lane, know nothing, or the lane is not past their rows.
        assert_eq!(resync_from(Some(0), Some((1, 900)), &[1], 901), None);
        assert_eq!(resync_from(None, None, &[1], 901), None);
        assert_eq!(resync_from(None, Some((1, 0)), &[1], 1), None);
        for pos in [0, 899, 900] {
            assert_eq!(resync_from(None, Some((1, 900)), &[1], pos), None, "{pos}");
        }
    }

    /// A lane that the drafters never saw gets them halfway, if it is worth it.
    #[test]
    fn nemochonk_drafters_join_a_lane_halfway() {
        for (pos, want) in [(0, false), (1, true), (32_768, true), (32_769, false)] {
            // Free drafters, and those of an idle lane.
            for owner in [None, Some(0)] {
                let joins = catches_up_cold(owner, None, 1, pos);
                assert_eq!(joins, want, "{owner:?} {pos}");
            }
            assert!(!catches_up_cold(Some(1), None, 1, pos), "has them already");
        }
        // After a batch they still know the other lane. Only a short lane leaves long rows alone.
        for (synced, pos, want) in [
            (110_000, 14_000, true),
            (110_000, 2048, true),
            (110_000, 2047, false),
            (2048, 400, false),
            (2047, 400, true),
        ] {
            let detached = detached_after_batch(Some(0), None, &[0, 1], &[synced, pos - 1]);
            let owner = owner_after_decode(Some(0), &[0, 1]);
            let joins = catches_up_cold(owner, detached, 1, pos);
            assert_eq!(joins, want, "{synced} {pos}");
            // Nothing that they could resume.
            assert_eq!(resync_from(owner, detached, &[1], pos), None);
        }
        // Their own rows of a lane are better, after a gap of any length.
        for pos in [901, 964, 965, 5000] {
            let short = (pos <= 964).then_some(900);
            assert_eq!(resync_from(None, Some((1, 900)), &[1], pos), short);
            assert!(!catches_up_cold(None, Some((1, 900)), 1, pos), "{pos}");
        }
    }

    /// Steps of any length bring a lane to its limit, with one unfed token at any time.
    #[test]
    fn nemochonk_spec_steps_leave_one_pending_token() {
        const MAX: usize = 40;
        for max_steps in 1..12 {
            let (mut pos, mut emitted) = (5, 0);
            while pos < MAX {
                let limit = step_limit(max_steps, pos, MAX);
                assert!((1..=max_steps).contains(&limit));
                // The anchor and all returned tokens but the last are fed.
                pos += limit;
                emitted += limit;
                assert!(pos <= MAX);
                // The pending token has a position, unless the lane is full.
                assert!(pos < MAX || limit == 1);
            }
            // As many as decoding token by token gives.
            assert_eq!(emitted, MAX - 5);
        }
    }

    /// Two lanes with `TURN` tokens each on the CPU, and a real store.
    struct CpuLanes {
        cache: NemoChonkPrefixCache,
        pages: [PageMetaTable; 2],
        boundaries_started: usize,
        fail_boundary: bool,
    }

    const TURN: usize = 200;
    const PROMPT: usize = 150;

    impl CpuLanes {
        fn new(dir: &TempStore) -> Self {
            Self {
                cache: NemoChonkPrefixCache::new(1 << 24, fp(), Some(dir.open())).unwrap(),
                pages: [pages(), pages()],
                boundaries_started: 0,
                fail_boundary: false,
            }
        }

        fn tokens(lane: usize) -> Vec<u32> {
            (0..TURN).map(|i| (1000 * lane + i) as u32).collect()
        }

        fn start(&mut self, lane: usize, boundary_due: bool) -> LaneSpill {
            let mut live = device(fp(), PROMPT, lane as u8 + 1);
            decode(&mut live, PROMPT, TURN);
            let table = std::mem::replace(&mut self.pages[lane], pages());
            let turn = adapter(live, &Self::tokens(lane), table);
            assert!(self.cache.spill_l2_async(&turn).unwrap());
            self.pages[lane] = turn.into_page_meta();
            LaneSpill { lane, boundary_due }
        }

        fn stored(&self, lane: usize) -> usize {
            let pages = stored_pages(&self.pages[lane], TURN);
            let stored = |page: &&PageBackingState| **page != PageBackingState::Unbacked;
            pages.iter().filter(stored).count()
        }

        /// The length of the longest prefix on disk that `lane` continues with another answer
        /// after its first `shared` tokens.
        fn found(&self, lane: usize, shared: usize) -> Option<usize> {
            let compat = adapter(device(fp(), 0, 0), &[], pages()).compat_spec();
            let prompt = [&Self::tokens(lane)[..shared], &[9, 9]].concat();
            let hit = self.cache.best_l2_match(&prompt, &compat);
            hit.map(|hit| hit.tokens)
        }
    }

    impl SpillLanes for CpuLanes {
        fn drain(&mut self, lane: usize, wait: bool) -> Result<bool, String> {
            let pages = &mut self.pages[lane];
            if wait {
                self.cache.finish_spill(pages).map(|()| true)
            } else {
                self.cache.poll_spill(pages)
            }
        }

        fn spill_pending(&self) -> bool {
            self.cache.spill_pending()
        }

        fn start_boundary(&mut self, lane: usize) -> Result<bool, String> {
            self.boundaries_started += 1;
            if self.fail_boundary {
                return Err("no boundary".into());
            }
            assert_eq!(self.stored(lane), TURN / NEMOCHONK_PAGE_TOKENS);
            let prompt = &Self::tokens(lane)[..PROMPT];
            let mut live = device(fp(), PROMPT, lane as u8 + 1);
            let boundary = NemoChonkPromptBoundary::capture(&live, prompt).unwrap();
            decode(&mut live, PROMPT, TURN);
            let end = PromptBoundaryDevice::new(live, &boundary).unwrap();
            let table = std::mem::replace(&mut self.pages[lane], pages());
            let end = adapter(end, prompt, table);
            let started = self.cache.spill_l2_async(&end);
            self.pages[lane] = end.into_page_meta();
            started
        }
    }

    #[test]
    fn nemochonk_async_spill_marks_the_pages_of_its_own_lane() {
        let dir = TempStore::new("lane-spill");
        let mut lanes = CpuLanes::new(&dir);
        let segments = || std::fs::read_dir(dir.0.join("lru/seg")).unwrap().count();
        // The second lane is saved, whatever else runs, and polled to the end.
        let mut spill = Some(lanes.start(1, true));
        assert_eq!((lanes.stored(1), lanes.found(1, TURN)), (0, None));
        let mut written = 0;
        while let Some(pending) = spill {
            assert_eq!(pending.lane, 1);
            spill = drain_lane_spill(&mut lanes, pending, false);
            if lanes.stored(1) > 0 && written == 0 {
                written = segments();
            }
            std::thread::yield_now();
        }
        assert!(!lanes.spill_pending());
        assert_eq!(lanes.stored(1), TURN / NEMOCHONK_PAGE_TOKENS);
        assert_eq!(lanes.stored(0), 0, "the pages of the other lane are not");
        assert_eq!(lanes.found(1, TURN), Some(TURN));
        assert_eq!(lanes.found(1, PROMPT), Some(PROMPT));
        assert_eq!(lanes.boundaries_started, 1);
        assert!(written > 0);
        assert_eq!(segments(), written, "the pages of the prompt were on disk");
    }

    #[test]
    fn nemochonk_flushed_spill_is_complete_and_makes_room_for_the_next_lane() {
        let dir = TempStore::new("lane-flush");
        let mut lanes = CpuLanes::new(&dir);
        for lane in [0, 1] {
            let spill = lanes.start(lane, true);
            assert_eq!(drain_lane_spill(&mut lanes, spill, true), None);
            assert!(!lanes.spill_pending());
            assert_eq!(lanes.found(lane, TURN), Some(TURN));
            assert_eq!(lanes.found(lane, PROMPT), Some(PROMPT));
        }
        assert_eq!(lanes.stored(0), TURN / NEMOCHONK_PAGE_TOKENS);

        // Without a boundary there is one step. A boundary that fails ends it too.
        for (due, wait) in [(false, true), (true, true), (true, false)] {
            let dir = TempStore::new("lane-flush-more");
            let mut lanes = CpuLanes::new(&dir);
            lanes.fail_boundary = true;
            let mut spill = Some(lanes.start(0, due));
            while let Some(pending) = spill {
                spill = drain_lane_spill(&mut lanes, pending, wait);
            }
            assert_eq!(lanes.boundaries_started, usize::from(due));
            assert_eq!(lanes.found(0, TURN), Some(TURN));
            assert_eq!(lanes.found(0, PROMPT), None);
        }
    }

    // --- GPU ---

    enum Op {
        Reset(usize),
        /// Appends a prompt of this many tokens, and whether to predict after it.
        Prefill(usize, usize, bool),
        /// Greedy steps of these lanes together.
        Decode(&'static [usize], usize),
    }

    /// What one lane was fed and gave: `None` for a reset, otherwise the tokens, whether they
    /// were a prompt, and the logits after them.
    type Step = Option<(Vec<u32>, bool, Vec<f32>)>;

    fn prompt(n: usize, seed: usize) -> Vec<u32> {
        (0..n).map(|i| ((i * 37 + seed) % 512) as u32).collect()
    }

    fn load(cuda: NemoChonkCudaOptions, load_mtp: bool, codraft: bool) -> NemoChonkMultiLaneEngine {
        let dir = realdims_dir();
        let engine = NemoChonkEngineOptions {
            cuda,
            load_mtp,
            codrafter: codraft.then(|| NemoChonkCoDrafterConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let opts = NemoChonkMultiLaneOptions {
            engine,
            num_lanes: MAX_LANES,
        };
        NemoChonkMultiLaneEngine::load_with_tokenizer(&dir, synth_tokenizer(&dir), opts).unwrap()
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_batch_matches_single_lane_bitwise_realdims() {
        // The attention top-k is 8 here. Lanes cross it at different steps of the same batch.
        let ops = [
            Op::Prefill(0, 3, true),
            Op::Prefill(1, 6, true),
            Op::Decode(&[0, 1], 1),
            Op::Prefill(2, 9, false),
            Op::Prefill(3, 1, true),
            Op::Prefill(2, 20, true),
            Op::Decode(&[0, 1, 2, 3], 9),
            Op::Decode(&[0, 2, 3], 3),
            Op::Decode(&[1], 2),
            Op::Decode(&[1, 3], 3),
            Op::Reset(2),
            Op::Decode(&[0, 1, 3], 2),
            Op::Prefill(2, 5, true),
            Op::Decode(&[0, 1, 2, 3], 6),
            Op::Prefill(0, 40, true),
            Op::Reset(3),
            Op::Prefill(3, 130, true),
            Op::Decode(&[0, 3], 2),
            Op::Decode(&[3], 2),
            Op::Decode(&[0, 1, 2, 3], 4),
        ];
        for fp8 in [false, true] {
            for use_cuda_graph in [false, true] {
                let mode = format!("fp8={fp8} graph={use_cuda_graph}");
                let cuda = NemoChonkCudaOptions {
                    max_seq_len: 1024,
                    use_cuda_graph,
                    fp8_trunk: fp8,
                    fp8_gdp: fp8,
                    ..Default::default()
                };
                let mut batch = load(cuda.clone(), false, false);
                let mut steps: Vec<Vec<Step>> = (0..MAX_LANES).map(|_| Vec::new()).collect();
                for (i, op) in ops.iter().enumerate() {
                    match *op {
                        Op::Reset(lane) => {
                            batch.reset_lane(lane).unwrap();
                            assert!(batch.lane_resident_tokens(lane).is_empty());
                            assert!(batch.lane_logits(lane).is_empty());
                            steps[lane].push(None);
                        }
                        Op::Prefill(lane, n, predict) => {
                            let tokens = prompt(n, 100 * lane + i);
                            batch.prefill_lane_chunk(lane, &tokens, predict).unwrap();
                            let logits = batch.lane_logits(lane).to_vec();
                            assert_eq!(logits.is_empty(), !predict);
                            steps[lane].push(Some((tokens, true, logits)));
                        }
                        Op::Decode(lanes, n) => {
                            for _ in 0..n {
                                let next = |&l: &usize| argmax(batch.lane_logits(l));
                                let tokens: Vec<u32> = lanes.iter().map(next).collect();
                                let rows = batch.decode_lanes_batch(lanes, &tokens).unwrap();
                                for ((&lane, &token), row) in lanes.iter().zip(&tokens).zip(rows) {
                                    assert!(batch.lane_logits(lane) == row, "{mode}");
                                    steps[lane].push(Some((vec![token], false, row)));
                                }
                            }
                        }
                    }
                }
                if use_cuda_graph {
                    let ready = |(_, g): &(GraphKey, GraphSlot)| matches!(g, GraphSlot::Ready(_));
                    assert!(
                        batch.graphs.slots.iter().all(ready),
                        "{mode}: graph fallback"
                    );
                }

                let mut single = NemoChonkCudaEngine::load(&realdims_dir(), cuda).unwrap();
                for (lane, steps) in steps.iter().enumerate() {
                    single.reset_caches().unwrap();
                    let mut resident: Vec<u32> = Vec::new();
                    for (i, step) in steps.iter().enumerate() {
                        let label = format!("{mode} lane {lane} step {i}");
                        let Some((tokens, prefill, got)) = step else {
                            single.reset_caches().unwrap();
                            resident.clear();
                            continue;
                        };
                        let next = if *prefill {
                            single.prefill(tokens)
                        } else {
                            single.decode_step(tokens[0])
                        };
                        resident.extend(tokens);
                        if !got.is_empty() {
                            assert!(single.logits() == got, "{label}: logits");
                            assert_eq!(next.unwrap(), argmax(got), "{label}: greedy token");
                        }
                    }
                    assert_eq!(
                        batch.lane_resident_tokens(lane),
                        resident,
                        "{mode} lane {lane}"
                    );
                }
            }
        }
    }

    /// Speculative steps give the tokens of plain decoding, with the drafters in step, after a
    /// batch took them away, and after a reset brought them back.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_batch_spec_steps_are_lossless_realdims() {
        const NEW: usize = 40;
        let cuda = NemoChonkCudaOptions {
            max_seq_len: 256,
            ..Default::default()
        };
        let mut single = NemoChonkCudaEngine::load(&realdims_dir(), cuda.clone()).unwrap();
        let mut plain = |prompt: &[u32]| {
            single.reset_caches().unwrap();
            let mut out = vec![single.prefill(prompt).unwrap()];
            while out.len() < NEW {
                out.push(single.decode_step(out[out.len() - 1]).unwrap());
            }
            out
        };
        let greedy = SamplingParams::default();
        let top1 = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            seed: Some(3),
            ..Default::default()
        };
        for codraft in [false, true] {
            let mut lanes = load(cuda.clone(), true, codraft);
            assert!(lanes.has_mtp() && lanes.has_codrafter() == codraft);
            for sampling in [&greedy, &top1] {
                let prompts = [prompt(12, 5), prompt(30, 9)];
                let want = prompts.each_ref().map(|p| plain(p));
                for lane in 0..MAX_LANES {
                    lanes.reset_lane(lane).unwrap();
                }
                for (lane, prompt) in prompts.iter().enumerate() {
                    lanes.prefill_lane_chunk(lane, prompt, true).unwrap();
                }
                assert_eq!(lanes.drafter_owner, Some(0));
                let mut out = [0, 1].map(|lane| vec![argmax(lanes.lane_logits(lane))]);
                let mut rng = Rng::from_seed(Some(1));
                let mut rounds = 0;
                let mut advance = |lanes: &mut NemoChonkMultiLaneEngine,
                                   lane: usize,
                                   out: &mut Vec<u32>,
                                   until: usize| {
                    let mut history = sampling.history(&prompts[lane]);
                    while out.len() < until {
                        let (anchor, most) = (out[out.len() - 1], until - out.len());
                        let step = lanes
                            .single_lane_spec_step(
                                lane,
                                anchor,
                                most,
                                sampling,
                                &mut history,
                                &mut rng,
                            )
                            .unwrap();
                        assert!((1..=most).contains(&step.tokens.len()));
                        rounds += step.rounds;
                        out.extend(step.tokens);
                        let fed = [&prompts[lane][..], &out[..out.len() - 1]].concat();
                        assert_eq!(lanes.lane_resident_tokens(lane), fed);
                        assert_eq!(argmax(lanes.lane_logits(lane)), out[out.len() - 1]);
                    }
                };
                advance(&mut lanes, 0, &mut out[0], 16);
                assert_eq!(lanes.drafter_owner, Some(0));
                let anchors = [0, 1].map(|lane| out[lane][out[lane].len() - 1]);
                lanes.decode_lanes_batch(&[0, 1], &anchors).unwrap();
                assert_eq!(lanes.drafter_owner, None);
                for lane in [0, 1] {
                    out[lane].push(argmax(lanes.lane_logits(lane)));
                    advance(&mut lanes, lane, &mut out[lane], NEW);
                }
                assert!(rounds > 0, "nothing was drafted");
                assert_eq!(out, want, "codraft={codraft}");
            }
        }
    }

    /// After up to 64 batched steps a lane that goes on alone has its drafters back and drafts at
    /// once, after more it has not. Its tokens are those of plain decoding in any case.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mtp_resync_after_a_batch_is_lossless_realdims() {
        let cuda = NemoChonkCudaOptions {
            max_seq_len: 256,
            ..Default::default()
        };
        let mut single = NemoChonkCudaEngine::load(&realdims_dir(), cuda.clone()).unwrap();
        let mut lanes = load(cuda, true, false);
        let (long, short) = (prompt(30, 5), prompt(12, 9));
        let greedy = SamplingParams::default();
        for (steps, resyncs) in [(1, true), (5, true), (64, true), (65, false)] {
            for by_batch in [false, true] {
                let label = format!("{steps} steps, by_batch={by_batch}");
                for lane in 0..2 {
                    lanes.reset_lane(lane).unwrap();
                }
                lanes.prefill_lane_chunk(0, &long, true).unwrap();
                lanes.prefill_lane_chunk(1, &short, true).unwrap();
                assert_eq!(lanes.drafter_owner(), Some(0));
                let mut out = vec![argmax(lanes.lane_logits(0))];
                for _ in 0..steps {
                    let tokens = [0, 1].map(|lane| argmax(lanes.lane_logits(lane)));
                    lanes.decode_lanes_batch(&[0, 1], &tokens).unwrap();
                    out.push(argmax(lanes.lane_logits(0)));
                }
                assert_eq!(lanes.detached_owner, Some((0, long.len())), "{label}");
                if by_batch {
                    lanes
                        .decode_lanes_batch(&[0], &out[out.len() - 1..])
                        .unwrap();
                    out.push(argmax(lanes.lane_logits(0)));
                    assert_eq!(lanes.drafter_owner(), resyncs.then_some(0), "{label}");
                }
                let mut history = greedy.history(&long);
                let (mut rng, mut rounds) = (Rng::from_seed(Some(1)), 0);
                let until = out.len() + 24;
                while out.len() < until {
                    let (anchor, most) = (out[out.len() - 1], until - out.len());
                    let step = lanes
                        .single_lane_spec_step(0, anchor, most, &greedy, &mut history, &mut rng)
                        .unwrap();
                    rounds += step.rounds;
                    out.extend(step.tokens);
                }
                assert_eq!(lanes.drafter_owner(), resyncs.then_some(0), "{label}");
                assert_eq!(rounds > 0, resyncs, "{label}: {rounds} rounds");

                single.reset_caches().unwrap();
                let mut want = vec![single.prefill(&long).unwrap()];
                while want.len() < out.len() {
                    want.push(single.decode_step(want[want.len() - 1]).unwrap());
                }
                assert_eq!(out, want, "{label}");
            }
        }
    }

    /// A lane whose prompt the drafters never saw gets them in the middle of its answer, from an
    /// idle owner or after a batch with it, and drafts after one plain step. Its logits and tokens
    /// are those of plain decoding.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_cold_mtp_catchup_is_lossless_realdims() {
        let cuda = NemoChonkCudaOptions {
            max_seq_len: 2304,
            ..Default::default()
        };
        let mut single = NemoChonkCudaEngine::load(&realdims_dir(), cuda.clone()).unwrap();
        let mut lanes = load(cuda, true, false);
        let (first, greedy) = (prompt(12, 9), SamplingParams::default());
        // One token makes no row, and the last takes more than one pass of the drafter.
        for (n, batches) in [(1, 0), (30, 0), (30, 5), (30, 70), (2100, 5)] {
            let label = format!("{n} tokens, {batches} batches");
            let chat = prompt(n, 5);
            for lane in 0..2 {
                lanes.reset_lane(lane).unwrap();
            }
            lanes.prefill_lane_chunk(0, &first, true).unwrap();
            lanes.prefill_lane_chunk(1, &chat, true).unwrap();
            let mut out = vec![argmax(lanes.lane_logits(1))];
            for _ in 0..batches {
                let tokens = [0, 1].map(|lane| argmax(lanes.lane_logits(lane)));
                lanes.decode_lanes_batch(&[0, 1], &tokens).unwrap();
                out.push(argmax(lanes.lane_logits(1)));
            }
            assert_eq!(lanes.drafter_owner(), (batches == 0).then_some(0));
            let idle = lanes.lane_resident_tokens(0).to_vec();

            assert_eq!(lanes.catch_up_drafters(1), Ok(true), "{label}");
            assert_eq!(lanes.drafter_owner(), Some(1), "{label}");
            assert_eq!(lanes.detached_owner, None, "{label}");
            assert_eq!(lanes.catch_up_drafters(1), Ok(false), "{label}: again");
            let anchor = out[out.len() - 1];
            let logits = lanes.decode_lanes_batch(&[1], &[anchor]).unwrap();
            out.push(argmax(&logits[0]));
            let plain = out.len();

            let mut history = greedy.history(&chat);
            let (mut rng, mut rounds) = (Rng::from_seed(Some(1)), 0);
            while out.len() < plain + 24 {
                let (anchor, most) = (out[out.len() - 1], plain + 24 - out.len());
                let step = lanes
                    .single_lane_spec_step(1, anchor, most, &greedy, &mut history, &mut rng)
                    .unwrap();
                rounds += step.rounds;
                out.extend(step.tokens);
            }
            assert!(rounds > 0, "{label}: nothing was drafted");
            assert_eq!(lanes.drafter_owner(), Some(1), "{label}");
            assert_eq!(lanes.lane_resident_tokens(0), idle, "{label}");

            single.reset_caches().unwrap();
            let mut want = vec![single.prefill(&chat).unwrap()];
            while want.len() < out.len() {
                want.push(single.decode_step(want[want.len() - 1]).unwrap());
                if want.len() == plain {
                    assert!(single.logits() == logits[0], "{label}: logits");
                }
            }
            assert_eq!(out, want, "{label}");
        }
    }

    /// `drafter_owner` through every way to gain and lose the drafters. An owner that idled while
    /// another lane worked still drafts losslessly.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_drafter_owner_is_tracked_realdims() {
        let dir = std::env::temp_dir().join(format!("nemochonk-owner-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = realdims_dir();
        let opts = NemoChonkMultiLaneOptions {
            engine: NemoChonkEngineOptions {
                cuda: NemoChonkCudaOptions {
                    max_seq_len: 512,
                    ..Default::default()
                },
                load_mtp: true,
                prefix_store: Some(V2Store::open(&dir).unwrap()),
                ..Default::default()
            },
            num_lanes: 2,
        };
        let mut lanes =
            NemoChonkMultiLaneEngine::load_with_tokenizer(&model, synth_tokenizer(&model), opts)
                .unwrap();
        let (long, short) = (prompt(130, 5), prompt(12, 9));
        let sampling = SamplingParams::default();
        // Greedy tokens of `lane` after `prompt`, and the rounds that drafted.
        let run = |lanes: &mut NemoChonkMultiLaneEngine, lane: usize, prompt: &[u32]| {
            let mut history = sampling.history(prompt);
            let mut rng = Rng::from_seed(None);
            let (mut out, mut rounds) = (vec![argmax(lanes.lane_logits(lane))], 0);
            while out.len() < 16 {
                let (anchor, most) = (out[out.len() - 1], 16 - out.len());
                let step = lanes
                    .single_lane_spec_step(lane, anchor, most, &sampling, &mut history, &mut rng)
                    .unwrap();
                rounds += step.rounds;
                out.extend(step.tokens);
            }
            (out, rounds)
        };
        assert_eq!(lanes.drafter_owner(), None);

        lanes.prefill_lane_chunk(0, &long, true).unwrap();
        assert_eq!(lanes.drafter_owner(), Some(0));
        lanes.capture_lane_prompt_boundary(0).unwrap();
        let (want, _) = run(&mut lanes, 0, &long);
        assert!(lanes.persist_lane(0, true).unwrap());

        // A short request in the other lane.
        lanes.reset_lane(1).unwrap();
        lanes.prefill_lane_chunk(1, &short, true).unwrap();
        assert_eq!(run(&mut lanes, 1, &short).1, 0, "lane 1 has no drafter");
        lanes.persist_lane(1, false).unwrap();
        assert_eq!(lanes.drafter_owner(), Some(0));

        let next = [&long[..], &want[..1]].concat();
        let rewound = lanes.rewind_lane_to_prompt_boundary(0, &next).unwrap();
        assert_eq!(rewound, Some(long.len()));
        assert_eq!(lanes.drafter_owner(), Some(0));
        lanes.prefill_lane_chunk(0, &want[..1], true).unwrap();
        let (out, rounds) = run(&mut lanes, 0, &next);
        assert_eq!(out[..15], want[1..]);
        assert!(rounds > 0, "nothing was drafted");

        let batch = |lanes: &mut NemoChonkMultiLaneEngine| {
            let anchors = [0, 1].map(|lane| argmax(lanes.lane_logits(lane)));
            lanes.decode_lanes_batch(&[0, 1], &anchors).unwrap();
        };
        let synced = lanes.lane_resident_tokens(0).len();
        batch(&mut lanes);
        assert_eq!(lanes.drafter_owner(), None);
        assert_eq!(lanes.detached_owner, Some((0, synced)));
        // Later steps of either lane do not touch the rows, nor does a rewind that does not apply.
        batch(&mut lanes);
        lanes.decode_lanes_batch(&[1], &[7]).unwrap();
        assert!(!lanes.boundary_reclaims_drafters(1));
        assert_eq!(
            lanes.rewind_lane_to_prompt_boundary(0, &short).unwrap(),
            None
        );
        assert_eq!(lanes.drafter_owner(), None);
        assert_eq!(lanes.detached_owner, Some((0, synced)));
        // The boundary brings the drafters back, in step.
        assert!(lanes.boundary_reclaims_drafters(0));
        let rewound = lanes.rewind_lane_to_prompt_boundary(0, &next).unwrap();
        assert_eq!(rewound, Some(long.len()));
        assert_eq!(lanes.drafter_owner(), Some(0));
        assert_eq!(lanes.detached_owner, None);
        lanes.prefill_lane_chunk(0, &want[..1], true).unwrap();
        let (out, rounds) = run(&mut lanes, 0, &next);
        assert_eq!(out[..15], want[1..]);
        assert!(rounds > 0, "nothing was drafted after the batch");

        // So does decoding alone, soon after a batch: the drafters catch up.
        batch(&mut lanes);
        batch(&mut lanes);
        assert_eq!(lanes.drafter_owner(), None);
        lanes.decode_lanes_batch(&[0], &[7]).unwrap();
        assert_eq!(lanes.drafter_owner(), Some(0));
        assert_eq!(lanes.detached_owner, None);

        // Not once they follow another lane.
        batch(&mut lanes);
        assert!(lanes.boundary_reclaims_drafters(0));
        lanes.reset_lane(1).unwrap();
        assert!(lanes.boundary_reclaims_drafters(0));
        lanes.prefill_lane_chunk(1, &short, true).unwrap();
        assert_eq!(lanes.drafter_owner(), Some(1));
        assert_eq!(lanes.detached_owner, None);
        assert!(!lanes.boundary_reclaims_drafters(0));
        lanes.rewind_lane_to_prompt_boundary(0, &next).unwrap();
        assert_eq!(lanes.drafter_owner(), Some(1));
        lanes.release_drafters();

        // The prompt was saved with the rows of the drafter.
        let stored = lanes.stored_prefixes(&next);
        let &(tokens, source) = stored.first().unwrap();
        assert_eq!(tokens, long.len());
        assert_eq!(lanes.restore_lane(0, source).unwrap(), tokens);
        assert_eq!(lanes.drafter_owner(), Some(0));

        lanes.release_drafters();
        assert_eq!(lanes.drafter_owner(), None);
        lanes.reset_lane(1).unwrap();
        lanes.prefill_lane_chunk(1, &short, true).unwrap();
        assert_eq!(lanes.drafter_owner(), Some(1));
        lanes.decode_lanes_batch(&[0, 1], &[7, 8]).unwrap();
        assert_eq!(lanes.detached_owner, Some((1, short.len())));
        lanes.reset_lane(1).unwrap();
        assert_eq!(lanes.detached_owner, None);
        lanes.prefill_lane_chunk(1, &short, true).unwrap();
        lanes.reset_lane(0).unwrap();
        assert_eq!(lanes.drafter_owner(), Some(1));
        lanes.reset_lane(1).unwrap();
        assert_eq!(lanes.drafter_owner(), None);
        drop(lanes);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Lanes that decoded an answer, one alone with the drafters and one in a batch, continue
    /// their prompts as lanes that did not: rewound, and restored into the other lane.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_lane_prompt_boundary_rewind_is_bitexact_realdims() {
        let dir = std::env::temp_dir().join(format!("nemochonk-lanes-v2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let load = |store: bool| {
            let model = realdims_dir();
            let engine = NemoChonkEngineOptions {
                cuda: NemoChonkCudaOptions {
                    max_seq_len: 512,
                    ..Default::default()
                },
                prefix_store: store.then(|| V2Store::open(&dir).unwrap()),
                ..Default::default()
            };
            let opts = NemoChonkMultiLaneOptions {
                engine,
                num_lanes: 2,
            };
            let tokenizer = synth_tokenizer(&model);
            NemoChonkMultiLaneEngine::load_with_tokenizer(&model, tokenizer, opts).unwrap()
        };
        let more = [11, 12, 13];
        let prompts = [prompt(70, 5), prompt(130, 9)];
        let next = prompts.each_ref().map(|p| [&p[..], &more].concat());
        let run = |lanes: &mut NemoChonkMultiLaneEngine, lane: usize| {
            lanes.prefill_lane_chunk(lane, &more, true).unwrap();
            let mut out = vec![lanes.lane_logits(lane).to_vec()];
            for _ in 0..8 {
                let token = argmax(&out[out.len() - 1]);
                out.extend(lanes.decode_lanes_batch(&[lane], &[token]).unwrap());
            }
            out
        };
        let mut cold = load(false);
        let want = [0, 1].map(|lane| {
            cold.prefill_lane_chunk(lane, &prompts[lane], true).unwrap();
            run(&mut cold, lane)
        });
        drop(cold);

        let mut warm = load(true);
        for lane in [0, 1] {
            let prompt = &prompts[lane];
            warm.prefill_lane_chunk(lane, prompt, true).unwrap();
            warm.capture_lane_prompt_boundary(lane).unwrap();
        }
        let (sampling, mut rng) = (SamplingParams::default(), Rng::from_seed(None));
        let mut history = sampling.history(&prompts[0]);
        let mut token = argmax(warm.lane_logits(0));
        for _ in 0..4 {
            let step = warm.single_lane_spec_step(0, token, 8, &sampling, &mut history, &mut rng);
            token = *step.unwrap().tokens.last().unwrap();
        }
        // The first is saved with the rows of the drafter, the second without.
        assert_eq!(warm.drafter_owner, Some(0));
        assert!(warm.persist_lane(0, true).unwrap());
        assert_eq!(
            warm.rewind_lane_to_prompt_boundary(0, &next[0]).unwrap(),
            Some(70)
        );
        assert_eq!(warm.drafter_owner, Some(0));
        assert!(run(&mut warm, 0) == want[0], "rewind of the owner");
        for _ in 0..5 {
            let tokens = [0, 1].map(|lane| argmax(warm.lane_logits(lane)));
            warm.decode_lanes_batch(&[0, 1], &tokens).unwrap();
        }
        assert!(warm.persist_lane(1, true).unwrap());
        assert_eq!(
            warm.rewind_lane_to_prompt_boundary(1, &next[1]).unwrap(),
            Some(130)
        );
        assert!(run(&mut warm, 1) == want[1], "rewind after a batch");
        warm.reset_lane(1).unwrap();
        assert_eq!(warm.lane_prompt_boundary_tokens(1), None);
        assert!(warm.lane_prompt_boundary_tokens(0).is_some());
        drop(warm);

        let mut restarted = load(true);
        for (lane, from) in [(1, 0), (0, 1)] {
            let stored = restarted.stored_prefixes(&next[from]);
            let &[(tokens, source)] = &stored[..] else {
                panic!("{stored:?}");
            };
            assert_eq!(tokens, prompts[from].len());
            assert_eq!(restarted.restore_lane(lane, source).unwrap(), tokens);
            // Only the first was saved with the rows of the drafter.
            assert_eq!(restarted.drafter_owner, (from == 0).then_some(lane));
            assert!(run(&mut restarted, lane) == want[from], "restore of {from}");
            restarted.release_drafters();
        }
        assert_eq!(restarted.prefix_cache_stats().l2_restores, 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A lane that is saved while the other decodes disturbs neither, and what it saved is found
    /// at once by whoever asks, after a restart, and after the engine was dropped without a flush.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_async_spill_beside_a_decoding_lane_is_bitexact_realdims() {
        let dir = TempStore::new("lanes-async");
        let load = |store: bool| {
            let model = realdims_dir();
            let engine = NemoChonkEngineOptions {
                cuda: NemoChonkCudaOptions {
                    max_seq_len: 512,
                    ..Default::default()
                },
                prefix_store: store.then(|| dir.open()),
                ..Default::default()
            };
            let opts = NemoChonkMultiLaneOptions {
                engine,
                num_lanes: 2,
            };
            let tokenizer = synth_tokenizer(&model);
            NemoChonkMultiLaneEngine::load_with_tokenizer(&model, tokenizer, opts).unwrap()
        };
        let decode = |lanes: &mut NemoChonkMultiLaneEngine, lane: usize, steps: usize| {
            let mut out = Vec::new();
            for _ in 0..steps {
                let token = argmax(lanes.lane_logits(lane));
                out.extend(lanes.decode_lanes_batch(&[lane], &[token]).unwrap());
            }
            out
        };
        let prompts = [prompt(130, 5), prompt(70, 9)];
        let next = [&prompts[0][..], &[11, 12, 13]].concat();
        let mut cold = load(false);
        cold.prefill_lane_chunk(1, &prompts[1], true).unwrap();
        let busy = decode(&mut cold, 1, 60);
        cold.prefill_lane_chunk(0, &prompts[0], true).unwrap();
        cold.prefill_lane_chunk(0, &next[130..], true).unwrap();
        let want = decode(&mut cold, 0, 8);
        drop(cold);

        let start = |lanes: &mut NemoChonkMultiLaneEngine| {
            for lane in [0, 1] {
                lanes
                    .prefill_lane_chunk(lane, &prompts[lane], true)
                    .unwrap();
                lanes.capture_lane_prompt_boundary(lane).unwrap();
            }
            decode(lanes, 0, 70);
            assert!(lanes.persist_lane_async(0, true).unwrap());
            assert_eq!(lanes.pending_spill_lane(), Some(0));
        };
        let resume = |lanes: &mut NemoChonkMultiLaneEngine, lane: usize| {
            let stored = lanes.stored_prefixes(&next);
            assert_eq!(lanes.pending_spill_lane(), None);
            let &[(130, source)] = &stored[..] else {
                panic!("{stored:?}");
            };
            assert_eq!(lanes.restore_lane(lane, source).unwrap(), 130);
            lanes.prefill_lane_chunk(lane, &next[130..], true).unwrap();
            assert!(decode(lanes, lane, 8) == want, "restore into {lane}");
        };
        let mut warm = load(true);
        start(&mut warm);
        let mut got = Vec::new();
        for _ in 0..60 {
            got.extend(decode(&mut warm, 1, 1));
            warm.poll_pending_spills();
        }
        assert!(got == busy, "the busy lane");
        resume(&mut warm, 1);
        assert_eq!(warm.prefix_cache_stats().l2_saves, 2);
        drop(warm);
        resume(&mut load(true), 0);

        // Nobody polls: the next change of the lane waits, and so does the end of the engine.
        std::fs::remove_dir_all(&dir.0).unwrap();
        std::fs::create_dir_all(&dir.0).unwrap();
        let mut warm = load(true);
        start(&mut warm);
        warm.reset_lane(0).unwrap();
        assert_eq!(warm.pending_spill_lane(), None);
        assert_eq!(warm.prefix_cache_stats().l2_saves, 2);
        drop(warm);
        std::fs::remove_dir_all(&dir.0).unwrap();
        std::fs::create_dir_all(&dir.0).unwrap();
        let mut warm = load(true);
        start(&mut warm);
        drop(warm);
        resume(&mut load(true), 1);
    }
}
