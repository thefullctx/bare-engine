//! NemoChonk for the model-agnostic drivers: the target engine, its MTP drafter, the tokenizer,
//! prefix snapshots, and `.bssd` v2 checkpoints behind one [`BareModelEngine`].
//!
//! With the drafter loaded, [`BareModelEngine::greedy_step`] runs a round of drafts and one
//! verify pass, then answers the following steps from it for as long as they feed back the
//! predicted tokens. The verify pass is committed only as far as it was consumed, so the engine
//! can stop or change course after any token. The output is that of plain decoding, bit for bit.
//!
//! Up to three drafters share that round, in this order:
//!
//! 1. the suffix co-drafter, on the host, if the text so far suggests a continuation;
//! 2. DFlash-2, if it is loaded and has seen the target's features for its whole window;
//! 3. the MTP drafter.
//!
//! The target verifies every draft the same way, so none of them can change what greedy decoding
//! or sampling yields. Rounds of up to [`EXACT_VERIFY_ROWS`] tokens reproduce decoding bit for
//! bit. A DFlash-2 block of more verifies on the prefill kernels instead: each token is still the
//! target's own choice, but from logits that round like a prefill's, so near-ties may resolve
//! differently than in plain decoding.
//!
//! DFlash-2 keeps the last rows of its context by position. Every prefill, plain step and
//! committed round extends it with the target's features, and host snapshots bring it back. A
//! restore from a checkpoint cannot, because those do not hold it; DFlash-2 then rests, and the MTP
//! drafter or plain decoding takes over, until its window has filled again or the state is reset.
//!
//! The recurrent state at the end of the last prompt stays on the host, and so does the context of
//! DFlash-2 there. A prompt that extends the last one but not the answer, as when the client strips
//! the reasoning, continues from there with all drafters ready.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bare_cuda::vmm::{vmm_disabled_by_env, VmmSlabStats};
use bare_cuda::fp8_kernels::Fp8DenseKernels;
use bare_cuda::kernels::InklingKernels;
use bare_cuda::nemochonk_kernels::{
    SurvivorRule, MAX_SURVIVOR_LOGITS, MAX_SURVIVOR_TOPK, SURVIVOR_ROW_BYTES,
    SURVIVOR_ROW_SCRATCH_BYTES,
};
use bare_cuda::{
    copy_from_device_on_stream, copy_to_device_sync, CudaContext, CudaStream, DeviceBuffer,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use bare_runtime::vmm_budget::VmmBudgetTracker;

use crate::codrafter::WorkspaceSuffixIndex;
use crate::dflash2::{DFlash2Config, DFlash2Engine};
use crate::engine::{AcceptOutcome, GenOutput};
use crate::model_engine::{
    generate_stream_after, BareModelEngine, SpecTargetEngine, SpecTargetHead, TapSink,
};
use crate::nemochonk_batch_sched::LaneSpecStep;
use crate::nemochonk_cache::{
    checkpoint_fingerprint, longest_first, stored_pages, NemoChonkDflash2Ring, NemoChonkPrefixCache, NemoChonkPrefixSource,
    NemoChonkPromptBoundary, NemoChonkSnapshot, PromptBoundaryDevice,
};
use crate::nemochonk_codrafter::{
    NemoChonkCoDrafter, NemoChonkCoDrafterConfig, NemoChonkCoDrafterStats,
};
use crate::nemochonk_config::NemoChonkConfig;
use crate::nemochonk_cuda::{
    CudaLane, ExtraLanes, LanePtrs, NemoChonkCudaEngine, NemoChonkCudaOptions, EXACT_VERIFY_ROWS,
};
use crate::nemochonk_kv::{NemoChonkGdpSnapshot, NemoChonkKvLayout, NEMOCHONK_PAGE_TOKENS};
use crate::nemochonk_mtp::{
    accepted_drafts, verify_row, DraftHeadRef, NemoChonkMtpDrafter, Proposal, Q4DraftHead,
    MAX_DRAFT_DEPTH,
};
use crate::nemochonk_v2::{
    nemochonk_compat_spec, NemoChonkCompatIdentity, NemoChonkHybridAdapter, NemoChonkStateDevice,
};
use crate::prefix_cache::ssd_cache::format::{CkptId, ExecModeWire, GuaranteeTier, SamplerWire};
use crate::prefix_cache::ssd_cache::page_state::{PageBackingState, PageMetaTable};
use crate::prefix_cache::ssd_cache::sampler_bridge::runtime_build_sha256;
use crate::prefix_cache::ssd_cache::v2_store::{
    V2RestoreReport, V2SaveReport, V2Selector, V2Store,
};
use crate::sampling::{Rng, SamplingParams, SamplingScratch, TargetProbs, TokenHistory};
use crate::tekken::TekkenTokenizer;

/// `</s>`.
const EOS_TOKEN_ID: u32 = 2;
const MODEL_TYPE: &str = "mistral_large5";
/// The kernels are built for sm_121a.
const SM_ARCH_CODE: u32 = 1210;
/// Context tokens per suffix query, the longest match the indexes know.
const SUFFIX_CONTEXT: usize = 16;
/// DFlash-2 rows per round, the anchor included, unless the caller picks another number: the
/// most that verify bit for bit.
const DFLASH2_BLOCK: usize = EXACT_VERIFY_ROWS;
/// Most MTP drafts of a lane that shares its verify pass with others.
const SHARED_DRAFT_DEPTH: usize = 3;

/// A drafter that can turn from one sequence to another by exchanging host-side handles.
pub(crate) trait SequenceSwap: Sized {
    /// What belongs to one sequence.
    type Sequence;

    /// Device memory of a [`Self::new_sequence`], without the cache rows that come later if
    /// `paged`. Does not touch the device.
    fn sequence_bytes(model_dir: &Path, max_seq_len: usize, paged: bool) -> Result<u64, String>;
    /// An empty sequence. `tracker` is that of the target, and `None` without demand paging.
    fn new_sequence(
        &self,
        tracker: Option<Arc<VmmBudgetTracker>>,
    ) -> Result<Self::Sequence, String>;
    /// Exchanges the current sequence with `other`.
    fn swap_sequence(&mut self, other: &mut Self::Sequence);
    fn sequence_stats(sequence: &Self::Sequence) -> VmmSlabStats;
}

/// What the MTP drafter has of a lane that the engine is not turned to.
pub(crate) type MtpLane = <NemoChonkMtpDrafter as SequenceSwap>::Sequence;

pub struct NemoChonkEngineOptions {
    /// `verify_rows`, `extra_resident_bytes` and `tap_layers` are set for the drafters.
    pub cuda: NemoChonkCudaOptions,
    /// Load the MTP drafter if the checkpoint has one.
    pub load_mtp: bool,
    /// Tokens per draft, up to [`MAX_DRAFT_DEPTH`]; by default what the checkpoint was trained
    /// for.
    pub draft_depth: Option<usize>,
    /// Host memory for prefix snapshots; 0 keeps none.
    pub prefix_cache_bytes: usize,
    /// Checkpoint store behind the prefix snapshots.
    pub prefix_store: Option<V2Store>,
    /// Draft from repeated text before asking the MTP drafter, or without one. Its
    /// `max_draft_len` raises the rows per verify pass, whose memory is allocated at load.
    pub codrafter: Option<NemoChonkCoDrafterConfig>,
    /// Directory of a DFlash-2 drafter to load, with `config.json` and `model.safetensors`. It
    /// drafts ahead of the MTP drafter, which may be loaded too.
    pub dflash2_dir: Option<PathBuf>,
    /// Tokens per DFlash-2 round, the anchor included; 8 by default. Up to
    /// [`EXACT_VERIFY_ROWS`] verify bit for bit like decoding; up to 16 are possible.
    pub dflash2_active_block_size: Option<usize>,
}

impl Default for NemoChonkEngineOptions {
    fn default() -> Self {
        Self {
            cuda: NemoChonkCudaOptions::default(),
            load_mtp: true,
            draft_depth: None,
            prefix_cache_bytes: 0,
            prefix_store: None,
            codrafter: None,
            dflash2_dir: None,
            dflash2_active_block_size: None,
        }
    }
}

/// Tokens a verify pass must take: the anchor and the longest draft of any drafter, or none
/// without a drafter. `mtp_depth` is 0 without the MTP drafter, and `dflash2_block`, which counts
/// the anchor, without DFlash-2. Only the latter may exceed [`EXACT_VERIFY_ROWS`].
fn planned_verify_rows(
    mtp_depth: usize,
    codrafter: Option<&NemoChonkCoDrafterConfig>,
    dflash2_block: usize,
) -> usize {
    let suffix = codrafter.filter(|c| c.enabled).map_or(0, |c| c.max_draft_len);
    let rows = match mtp_depth.max(suffix) {
        0 => 0,
        drafts => drafts.saturating_add(1).min(EXACT_VERIFY_ROWS),
    };
    rows.max(dflash2_block)
}

/// Rows of a verify pass that `lanes` lanes share, each with its anchor and as many MTP drafts as it
/// may have: as many as they want, but no more than verify bit for bit. None for a single lane, or
/// without the drafter.
fn planned_shared_rows(lanes: usize, mtp_depth: usize) -> usize {
    if lanes < 2 || mtp_depth == 0 {
        return 0;
    }
    (lanes * (1 + mtp_depth.min(SHARED_DRAFT_DEPTH))).min(EXACT_VERIFY_ROWS)
}

/// `anchor`, which follows `prefix`, and up to `max_drafts` tokens that may come next. `None` if
/// the co-drafter knows none. `vocab` guards against an index made with another tokenizer.
fn suffix_draft(
    codrafter: &mut NemoChonkCoDrafter,
    prefix: &[u32],
    anchor: u32,
    max_drafts: usize,
    vocab: usize,
) -> Option<Vec<u32>> {
    let mut context = [anchor; SUFFIX_CONTEXT];
    let tail = &prefix[prefix.len().saturating_sub(SUFFIX_CONTEXT - 1)..];
    context[..tail.len()].copy_from_slice(tail);
    let drafts = codrafter.propose(&context[..tail.len() + 1], max_drafts)?;
    let valid = drafts.iter().take_while(|&&t| (t as usize) < vocab);
    let tokens: Vec<u32> = std::iter::once(anchor).chain(valid.copied()).collect();
    (tokens.len() > 1).then_some(tokens)
}

/// The LM head that the MTP drafter uses.
fn draft_head<'a>(
    q4_head: &'a Option<Q4DraftHead>,
    shortlist: &'a Option<DeviceBuffer>,
) -> DraftHeadRef<'a> {
    match (q4_head, shortlist) {
        (Some(head), _) => DraftHeadRef::Q4(head),
        (None, Some(ids)) => DraftHeadRef::Shortlist(ids),
        (None, None) => DraftHeadRef::Full,
    }
}

/// Where the drafts of a round come from.
enum Draft {
    /// The anchor and the co-drafter's tokens.
    Suffix(Vec<u32>),
    /// Up to this many tokens of DFlash-2, which has not run yet.
    Dflash2(usize),
    /// This many tokens of the MTP drafter, which has not run yet.
    Mtp(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftSource {
    Suffix,
    Dflash2,
    Mtp,
}

/// The anchor and the drafts to verify after it.
pub(crate) struct Drafted {
    pub(crate) tokens: Vec<u32>,
    source: DraftSource,
    /// The distribution each draft was sampled from. Empty if they were chosen, not sampled.
    proposals: Vec<Proposal>,
}

impl Drafted {
    /// Only the anchor.
    pub(crate) fn nothing(anchor: u32) -> Self {
        Self {
            tokens: vec![anchor],
            source: DraftSource::Mtp,
            proposals: Vec::new(),
        }
    }

    /// As many drafts as before, but those of `oracle`, which nobody sampled.
    #[cfg(test)]
    pub(crate) fn replace(&mut self, oracle: &[u32]) {
        self.tokens[1..].copy_from_slice(oracle);
        self.proposals.clear();
    }
}

/// What sampled drafts are drawn with.
pub(crate) struct DraftSampling<'a> {
    pub(crate) params: &'a SamplingParams,
    pub(crate) history: &'a TokenHistory,
    pub(crate) rng: &'a mut Rng,
}

impl DraftSampling<'_> {
    /// What MTP proposals are drawn with: `params` at the cooled draft temperature. The target
    /// verifies with `params` itself, so its distribution stays exact.
    fn proposal_params(&self) -> SamplingParams {
        self.params.draft_proposal_params()
    }
}

/// The token after one verified row, distributed exactly as the target's `p`, given a `draft`
/// that was sampled from `q`: speculative rejection sampling, as in [`verify_row`] for a `q` with
/// all its mass on one token.
///
/// `q` lists distinct tokens and must be the distribution that `draft` was really drawn from; it
/// need not resemble `p`. Tokens that `p` rules out, or that a sparse `p` does not list, are never
/// accepted, and their share of `q` goes to the tokens that `q` leaves short. If rounding leaves
/// no such token after a rejection, `p` and `q` are equal but for that rounding, and `p` itself is
/// sampled.
pub(crate) fn verify_sampled(
    p: TargetProbs<'_>,
    draft: u32,
    q: &[(u32, f32)],
    rng: &mut Rng,
) -> u32 {
    let proposed = |token: u32| q.iter().find(|e| e.0 == token).map_or(0.0, |e| e.1);
    let mass = proposed(draft);
    if mass > 0.0 && rng.next_f32() * mass < p.prob(draft) {
        return draft;
    }
    // The part of `p` that `q` does not cover.
    let mut left: Vec<(u32, f32)> = match p {
        TargetProbs::Dense(p) => (0..).zip(p.iter().copied()).collect(),
        TargetProbs::Sparse { entries, .. } => entries.to_vec(),
    };
    for (token, prob) in &mut left {
        // Most of a dense `p` is not in `q`, whose entries are few.
        if *prob > 0.0 {
            *prob = (*prob - proposed(*token)).max(0.0);
        }
    }
    let sum: f64 = left.iter().map(|e| f64::from(e.1)).sum();
    if sum <= 1e-12 {
        return p.sample(rng);
    }
    let target = f64::from(rng.next_f32()) * sum;
    let (mut covered, mut last) = (0.0, draft);
    for (token, prob) in left.into_iter().filter(|e| e.1 > 0.0) {
        covered += f64::from(prob);
        last = token;
        if target < covered {
            break;
        }
    }
    last
}

/// Which logits of a row the device has to report so that [`survivor_probs`] gives the target's
/// distribution under `params`. `None` if that takes the whole row.
fn survivor_rule(params: &SamplingParams) -> Option<SurvivorRule> {
    let (temperature, min_p) = (params.temperature, params.min_p);
    let finite = temperature.is_finite() && min_p.is_finite();
    if temperature <= 0.0 || !finite || params.has_penalties() {
        return None;
    }
    // `min_p` cuts what `top_k` leaves, so this is enough with both.
    if (1..=MAX_SURVIVOR_TOPK).contains(&params.top_k) {
        return Some(SurvivorRule::TopK(params.top_k));
    }
    // `p >= min_p * max_p` is `max - v <= -ln(min_p) * temperature`. The exact comparison, of
    // rounded probabilities, follows on the host; the margin is far above their error.
    let cut = -f64::from(min_p).ln() * (1.0 + 1e-5) + 1e-5;
    let span = (cut * f64::from(temperature.max(1e-6))) as f32;
    (min_p > 0.0 && min_p <= 1.0 && span.is_finite()).then_some(SurvivorRule::Near(span))
}

/// The target's distribution over `vocab` tokens from the `survivors` of a row, by token, that
/// [`survivor_rule`] asked for: `params` applied to them as to a vocabulary of their own. No other
/// token has a chance, so the two are equal: bit for bit after a top-k, and otherwise up to the
/// rounding of the softmax, whose sum lacks the tokens that `min_p` drops anyway.
fn survivor_probs<'s>(
    params: &SamplingParams,
    vocab: usize,
    survivors: &[(u32, f32)],
    scratch: &mut SamplingScratch,
    entries: &'s mut Vec<(u32, f32)>,
) -> TargetProbs<'s> {
    entries.clear();
    if survivors.iter().any(|e| e.1.is_finite()) {
        let logits: Vec<f32> = survivors.iter().map(|e| e.1).collect();
        let history = TokenHistory::default();
        let probs = scratch.target_probs(params, &logits, logits.len(), &history, &[]);
        let all = (0..).zip(survivors).map(|(i, e)| (e.0, probs.prob(i)));
        entries.extend(all.filter(|e| e.1 > 0.0));
    } else {
        // As in `SamplingParams::probs` without a finite logit.
        entries.push((0, 1.0));
    }
    TargetProbs::Sparse { n: vocab, entries }
}

/// Device memory for the survivors of every row of a verify pass.
struct SurvivorBuffers {
    scratch: DeviceBuffer,
    out: DeviceBuffer,
}

impl SurvivorBuffers {
    /// `None` if there are no verify passes, or the kernels do not take the vocabulary.
    fn alloc(target: &NemoChonkCudaEngine, rows: usize) -> Result<Option<Self>, String> {
        if rows == 0 || target.vocab_size() > MAX_SURVIVOR_LOGITS {
            return Ok(None);
        }
        target.ctx().set_current().map_err(|e| e.to_string())?;
        let alloc = |bytes| DeviceBuffer::alloc(rows * bytes).map_err(|e| e.to_string());
        Ok(Some(Self {
            scratch: alloc(SURVIVOR_ROW_SCRATCH_BYTES)?,
            out: alloc(SURVIVOR_ROW_BYTES)?,
        }))
    }
}

/// What the host has of the logits of a verify pass.
enum VerifiedRows {
    Full(Vec<Vec<f32>>),
    /// What sampling needs of each row, or `None` for a row that has to be copied whole.
    Survivors(Vec<Option<Vec<(u32, f32)>>>),
}

/// Samples what follows `drafted`, whose logits after each token are `rows`, until a draft is
/// rejected or `emit`, which gets every chosen token, returns `false`. `history` gets them too.
/// `whole_row` copies the logits of a row that has too many survivors. Returns how many of
/// `drafted` were consumed, the anchor included, and how many drafts were chosen.
fn sample_rows(
    drafted: &Drafted,
    rows: &VerifiedRows,
    (sampling, vocab): (&SamplingParams, usize),
    (history, rng, scratch): (&mut TokenHistory, &mut Rng, &mut SamplingScratch),
    whole_row: &mut dyn FnMut(usize) -> Result<Vec<f32>, String>,
    emit: &mut dyn FnMut(u32) -> bool,
) -> Result<(usize, usize), String> {
    let tokens = &drafted.tokens;
    let (mut used, mut accepted) = (0, 0);
    let mut entries = Vec::new();
    for row in 0..tokens.len() {
        used += 1;
        let draft = tokens.get(used).copied();
        let overflowed;
        let logits = match rows {
            VerifiedRows::Full(rows) => Ok(&rows[row]),
            VerifiedRows::Survivors(rows) => match &rows[row] {
                Some(survivors) => Err(survivors),
                None => {
                    overflowed = whole_row(row)?;
                    Ok(&overflowed)
                }
            },
        };
        let probs = match logits {
            Ok(logits) => scratch.target_probs(sampling, logits, vocab, history, &[]),
            Err(survivors) => survivor_probs(sampling, vocab, survivors, scratch, &mut entries),
        };
        let next = match (draft, drafted.proposals.get(used - 1)) {
            (Some(draft), Some(q)) => verify_sampled(probs, draft, q, rng),
            (draft, _) => verify_row(probs, draft, rng),
        };
        accepted += usize::from(draft == Some(next));
        history.push(next);
        if !emit(next) || draft != Some(next) {
            break;
        }
    }
    Ok((used, accepted))
}

/// The target as DFlash-2 sees it: weights, kernels and a stream. DFlash-2 never steps it.
struct NemoChonkDflashTarget<'a>(&'a NemoChonkCudaEngine);

/// [`NemoChonkEngine`] runs the target itself.
fn read_only<T>() -> Result<T, String> {
    Err("DFlash-2 cannot step the NemoChonk target".into())
}

impl BareModelEngine for NemoChonkDflashTarget<'_> {
    fn model_type(&self) -> &'static str {
        MODEL_TYPE
    }

    fn eos_token_id(&self) -> u32 {
        EOS_TOKEN_ID
    }

    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    fn max_seq_len(&self) -> usize {
        self.0.max_seq_len()
    }

    fn pos(&self) -> usize {
        self.0.pos()
    }

    fn reset_caches(&mut self) -> Result<(), String> {
        read_only()
    }

    fn prefix_reuse_len(&self, _: &[u32]) -> usize {
        0
    }

    fn prefill(&mut self, _: &[u32]) -> Result<u32, String> {
        read_only()
    }

    fn decode_step(&mut self, _: u32) -> Result<u32, String> {
        read_only()
    }

    fn logits(&self) -> &[f32] {
        self.0.logits()
    }
}

impl SpecTargetEngine for NemoChonkDflashTarget<'_> {
    fn eos_token_ids(&self) -> &[u32] {
        &[EOS_TOKEN_ID]
    }

    fn hidden_size(&self) -> usize {
        self.0.dim()
    }

    fn num_tap_layers(&self) -> usize {
        self.0.num_taps()
    }

    fn target_head(&self) -> SpecTargetHead<'_> {
        SpecTargetHead::new(self.ctx(), self.stream(), self.unembed_ptr(), None, None)
    }

    fn ctx(&self) -> &CudaContext {
        self.0.ctx()
    }

    fn stream(&self) -> &CudaStream {
        self.0.stream()
    }

    fn common_kernels(&self) -> &InklingKernels {
        self.0.common_kernels()
    }

    fn fp8_kernels(&self) -> Option<&Fp8DenseKernels> {
        None
    }

    fn embed_ptr(&self) -> u64 {
        self.0.embed_ptr()
    }

    fn embed_norm_ptr(&self) -> Option<(u64, f32)> {
        None
    }

    fn unembed_ptr(&self) -> u64 {
        self.0.unembed_ptr()
    }

    /// The head stays BF16 in every mode, so DFlash-2 needs no copy of its own.
    fn fp8_unembed(&self) -> Option<(u64, u64)> {
        None
    }

    fn prewarm_verify_graphs(&mut self, _: &[usize]) -> Result<(), String> {
        read_only()
    }

    fn prewarm_accept_graphs(&mut self, _: &[(usize, bool)]) -> Result<(), String> {
        read_only()
    }

    fn verify_block_argmax(&mut self, _: &[u32]) -> Result<(Vec<u32>, u64), String> {
        read_only()
    }

    fn commit_verified(&mut self, _: usize) -> Result<(), String> {
        read_only()
    }

    fn verify_accept_commit(
        &mut self,
        _: &[u32],
        _: Option<&[i32]>,
        _: usize,
    ) -> Result<AcceptOutcome, String> {
        read_only()
    }

    fn prefill_with_taps(&mut self, _: &[u32], _: &mut TapSink<'_>) -> Result<u32, String> {
        read_only()
    }
}

/// Which positions of the sequence DFlash-2 has context for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SyncedContext(Range<usize>);

impl SyncedContext {
    /// Rows `start .. start + count` were just written.
    fn extend(&mut self, start: usize, count: usize) {
        if self.0.end != start || self.0.is_empty() {
            self.0.start = start;
        }
        self.0.end = start + count;
    }

    /// Whether there is context right up to `pos`.
    fn ends_at(&self, pos: usize) -> bool {
        !self.0.is_empty() && self.0.end == pos
    }

    /// Whether a draft at `pos` finds every row it attends, of at most `window`.
    fn covers(&self, pos: usize, window: usize) -> bool {
        pos > 0 && self.0.end == pos && self.0.start <= pos.saturating_sub(window)
    }
}

/// DFlash-2 bound to the target, and how far its context follows.
struct DflashDrafter {
    engine: DFlash2Engine,
    context: SyncedContext,
}

impl DflashDrafter {
    fn load(
        dir: &Path,
        target: &NemoChonkCudaEngine,
        block: usize,
        max_mem_gb: Option<f64>,
    ) -> Result<Self, String> {
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: max_mem_gb.map(|gb| (gb * (1u64 << 30) as f64) as u64),
            os_reserve_bytes: None,
        });
        let view = NemoChonkDflashTarget(target);
        let mut engine = DFlash2Engine::load(dir, &view, &guard, target.max_seq_len())?;
        engine.set_active_block_size(block)?;
        engine.prewarm_draft_graphs(&view, [engine.draft_len()])?;
        Ok(Self {
            engine,
            context: SyncedContext::default(),
        })
    }

    /// Shows it the first `count` tokens of the target's last pass, which starts at `start`.
    fn sync(
        &mut self,
        target: &NemoChonkCudaEngine,
        start: usize,
        count: usize,
    ) -> Result<(), String> {
        let (view, taps) = (NemoChonkDflashTarget(target), target.taps_device_ptr());
        self.engine.commit_context(&view, taps, start, count)?;
        self.context.extend(start, count);
        Ok(())
    }

    fn ready(&self, pos: usize) -> bool {
        self.context.covers(pos, self.engine.ctx_ring_len())
    }

    /// Copies the context of the `pos` tokens that `target` holds to the host. `None` if it does
    /// not end there. `reuse` is an older copy whose memory may be taken.
    fn snapshot(
        &self,
        target: &NemoChonkCudaEngine,
        pos: usize,
        reuse: Option<NemoChonkDflash2Ring>,
    ) -> Result<Option<NemoChonkDflash2Ring>, String> {
        if !self.context.ends_at(pos) {
            return Ok(None);
        }
        target.ctx().set_current().map_err(|e| e.to_string())?;
        let regions = self.engine.ssd_ctx_regions(target.max_seq_len(), pos);
        let read = |dst: &mut [u8], src| {
            copy_from_device_on_stream(dst, src, target.stream()).map_err(|e| e.to_string())
        };
        NemoChonkDflash2Ring::capture(self.context.0.clone(), &regions, reuse, read).map(Some)
    }

    /// Returns to `ring`, a [`Self::snapshot`] at `pos`. If this fails, there is no context.
    fn restore(
        &mut self,
        target: &NemoChonkCudaEngine,
        pos: usize,
        ring: &NemoChonkDflash2Ring,
    ) -> Result<(), String> {
        self.context = SyncedContext::default();
        target.ctx().set_current().map_err(|e| e.to_string())?;
        // Nothing may still read or write the ring.
        target.stream().synchronize().map_err(|e| e.to_string())?;
        let regions = self.engine.ssd_ctx_regions(target.max_seq_len(), pos);
        let write = |dst, src: &[u8]| copy_to_device_sync(dst, src).map_err(|e| e.to_string());
        self.context = SyncedContext(ring.restore(&regions, write)?);
        Ok(())
    }

    /// `anchor`, at the target's position, and up to `most` drafts, with their distributions if
    /// they are sampled. Always drafts whole blocks, so that one captured graph serves them all.
    fn draft(
        &mut self,
        target: &NemoChonkCudaEngine,
        anchor: u32,
        most: usize,
        sampling: Option<DraftSampling<'_>>,
    ) -> Result<Drafted, String> {
        let (view, pos, len) = (
            NemoChonkDflashTarget(target),
            target.pos(),
            self.engine.draft_len(),
        );
        let (mut tokens, mut proposals) = match sampling {
            None => (self.engine.draft_block(&view, anchor, pos, len)?, Vec::new()),
            Some(s) => self.engine.draft_block_sampled_candidates(
                &view, anchor, pos, len, s.params, s.history, s.rng,
            )?,
        };
        tokens.truncate(most + 1);
        proposals.truncate(most);
        Ok(Drafted {
            tokens,
            source: DraftSource::Dflash2,
            proposals,
        })
    }
}

/// Totals of the DFlash-2 drafter, in the MTP drafter's terms.
pub type NemoChonkSpecStats = NemoChonkMtpStats;

/// Drafting totals of one drafter since the engine was loaded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NemoChonkMtpStats {
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub rounds: u64,
}

impl NemoChonkMtpStats {
    /// Accepted drafts per round. Each round yields one more token, the target's own.
    pub fn mean_accepted_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.rounds as f64
        }
    }

    fn record(&mut self, drafted: usize, accepted: usize) {
        self.drafted_tokens += drafted as u64;
        self.accepted_tokens += accepted as u64;
        self.rounds += 1;
    }
}

/// A verified greedy draft that the caller consumes one token at a time.
#[derive(Debug)]
struct Round {
    /// The anchor and the drafts the target agrees with.
    tokens: Vec<u32>,
    /// The target's choice after each of `tokens`.
    next: Vec<u32>,
    /// How many of `tokens` were consumed.
    used: usize,
}

impl Round {
    /// The first token of `tokens` is consumed by the step that starts the round.
    fn new(anchor: u32, drafts: &[u32], mut greedy: Vec<u32>) -> Self {
        let accepted = accepted_drafts(drafts, &greedy);
        greedy.truncate(accepted + 1);
        let mut tokens = vec![anchor];
        tokens.extend(&drafts[..accepted]);
        Self {
            tokens,
            next: greedy,
            used: 1,
        }
    }

    /// Consumes `token` if it is the next one of the round.
    fn advance(&mut self, token: u32) -> Option<u32> {
        if self.tokens.get(self.used) != Some(&token) {
            return None;
        }
        self.used += 1;
        Some(self.next[self.used - 1])
    }
}

/// The tokens a greedy round emits, up to and including the first `</s>`, and how many of them
/// were drafted. As many of the round's own tokens are consumed as are emitted.
fn emitted_by(round: Round) -> (Vec<u32>, usize) {
    let mut next = round.next;
    if let Some(eos) = next.iter().position(|&t| t == EOS_TOKEN_ID) {
        next.truncate(eos + 1);
    }
    let accepted = next.len().min(round.tokens.len() - 1);
    (next, accepted)
}

/// What [`NemoChonkEngine::persist_prefix_async`] did.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Persisted {
    /// Whether the store wrote something, or does so now.
    pub(crate) spilled: bool,
    /// The prompt boundary is still to be spilled. It waits until the pages of the turn, which has
    /// its own, count as stored, so that they are not written twice.
    pub(crate) boundary_due: bool,
}

/// The sequence of a [`NemoChonkEngine`] while the engine works on another one.
pub(crate) struct EngineLane {
    target: CudaLane,
    codrafter: Option<NemoChonkCoDrafter>,
    prefix: Vec<u32>,
    boundary: Option<NemoChonkPromptBoundary>,
    pages: PageMetaTable,
    broken: bool,
}

impl EngineLane {
    pub(crate) fn ptrs(&self) -> LanePtrs {
        self.target.ptrs()
    }

    pub(crate) fn logits(&self) -> &[f32] {
        self.target.logits()
    }

    pub(crate) fn resident_tokens(&self) -> &[u32] {
        &self.prefix
    }

    pub(crate) fn prompt_boundary_tokens(&self) -> Option<&[u32]> {
        self.boundary.as_ref().map(|b| &b.tokens[..])
    }

    pub(crate) fn vmm_stats(&self) -> VmmSlabStats {
        self.target.vmm_stats()
    }

    /// Whether the lane can go on without a reset.
    pub(crate) fn is_valid(&self) -> bool {
        !self.broken
    }

    /// [`NemoChonkEngine::has_prediction`] for this lane.
    pub(crate) fn has_prediction(&self) -> bool {
        self.target.has_prediction()
    }

    /// Refuses steps until the lane is reset.
    pub(crate) fn invalidate(&mut self) {
        self.broken = true;
    }
}

/// The drafters that hold device state of a sequence. An engine without them still drafts
/// with the co-drafter, and is otherwise the same. The MTP drafter can turn from one sequence to
/// another ([`Self::swap_mtp_lane`]); DFlash-2 cannot.
#[derive(Default)]
pub(crate) struct Drafters {
    dflash2: Option<DflashDrafter>,
    mtp: Option<NemoChonkMtpDrafter>,
}

impl Drafters {
    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub(crate) fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// DFlash-2 forgets the sequence it followed.
    pub(crate) fn reset_dflash2(&mut self) {
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.context = SyncedContext::default();
        }
    }

    /// The MTP drafter forgets its current sequence.
    pub(crate) fn reset_mtp(&mut self) -> Result<(), String> {
        self.mtp.as_mut().map_or(Ok(()), NemoChonkMtpDrafter::reset)
    }

    /// Exchanges the current sequence of the MTP drafter with `lane`.
    pub(crate) fn swap_mtp_lane(&mut self, lane: &mut MtpLane) {
        if let Some(mtp) = &mut self.mtp {
            mtp.swap_sequence(lane);
        }
    }

    pub(crate) fn vmm_stats(&self) -> VmmSlabStats {
        self.mtp
            .as_ref()
            .map_or_else(VmmSlabStats::default, NemoChonkMtpDrafter::vmm_stats)
    }
}

/// Single-sequence NemoChonk engine with speculative decoding and checkpoints.
pub struct NemoChonkEngine {
    /// First, because its graphs and buffers live in the target's context.
    dflash2: Option<DflashDrafter>,
    survivors: Option<SurvivorBuffers>,
    target: NemoChonkCudaEngine,
    drafter: Option<NemoChonkMtpDrafter>,
    tokenizer: TekkenTokenizer,
    depth: usize,
    /// Most tokens per verify pass.
    verify_rows: usize,
    /// Only present while enabled. Its session index holds the tokens of `prefix`.
    codrafter: Option<NemoChonkCoDrafter>,
    /// Kept here too, so that it outlives changes of the co-drafter.
    workspace: Option<Arc<WorkspaceSuffixIndex>>,
    /// At most one of `shortlist` and `q4_head` is set.
    shortlist: Option<DeviceBuffer>,
    q4_head: Option<Q4DraftHead>,
    layout: NemoChonkKvLayout,
    fingerprint: [u8; 32],
    cache: Option<NemoChonkPrefixCache>,
    /// Which pages of the sequence a checkpoint store already holds.
    pages: PageMetaTable,
    /// Consumed input tokens.
    prefix: Vec<u32>,
    /// The end of the last prompt, which `prefix` starts with.
    boundary: Option<NemoChonkPromptBoundary>,
    /// Whether the last restore brought cache rows of the MTP drafter. A lane saved without the
    /// drafter has zeros in their place.
    restored_mtp_rows: bool,
    round: Option<Round>,
    /// Logits after the round's last consumed token, once someone asked for them.
    round_logits: OnceLock<Vec<f32>>,
    stats: NemoChonkMtpStats,
    dflash2_stats: NemoChonkSpecStats,
    /// A step failed, so target, drafter and prefix may disagree.
    broken: bool,
}

impl NemoChonkEngine {
    pub fn load(model_dir: &Path, opts: NemoChonkEngineOptions) -> Result<Self, String> {
        Self::load_with_tokenizer(model_dir, TekkenTokenizer::from_dir(model_dir)?, opts)
    }

    /// [`Self::load`] with a tokenizer that does not come from `model_dir`.
    pub fn load_with_tokenizer(
        model_dir: &Path,
        tokenizer: TekkenTokenizer,
        opts: NemoChonkEngineOptions,
    ) -> Result<Self, String> {
        Self::load_with(tokenizer, model_dir, opts, 1, |cuda| {
            Ok((NemoChonkCudaEngine::load(model_dir, cuda)?, ()))
        })
        .map(|(engine, ())| engine)
    }

    /// [`Self::load_with_tokenizer`] with `lanes` sequences. The engine starts on the first;
    /// the others, what the MTP drafter, if there is one, keeps of each of those, and the device's
    /// `[lanes, vocab]` FP32 logits rows, are returned.
    #[allow(clippy::type_complexity)]
    pub(crate) fn load_lanes(
        model_dir: &Path,
        tokenizer: TekkenTokenizer,
        opts: NemoChonkEngineOptions,
        lanes: usize,
    ) -> Result<(Self, Vec<EngineLane>, Vec<MtpLane>, DeviceBuffer), String> {
        let codrafter = opts.codrafter.filter(|c| c.enabled);
        let max_seq_len = opts.cuda.max_seq_len;
        let (engine, extra) = Self::load_with(tokenizer, model_dir, opts, lanes, |cuda| {
            NemoChonkCudaEngine::load_lanes(model_dir, cuda, lanes)
        })?;
        let mtp_lanes = match &engine.drafter {
            Some(drafter) => {
                let lane = |_| drafter.new_sequence(engine.target.share().tracker);
                (1..lanes).map(lane).collect::<Result<_, _>>()?
            }
            None => Vec::new(),
        };
        let ExtraLanes { lanes, logits } = extra;
        let lane = |target| EngineLane {
            target,
            codrafter: codrafter.map(NemoChonkCoDrafter::new),
            prefix: Vec::new(),
            boundary: None,
            pages: page_table(max_seq_len),
            broken: false,
        };
        let lanes = lanes.into_iter().map(lane).collect();
        Ok((engine, lanes, mtp_lanes, logits))
    }

    fn load_with<T>(
        tokenizer: TekkenTokenizer,
        model_dir: &Path,
        opts: NemoChonkEngineOptions,
        lanes: usize,
        load_target: impl FnOnce(NemoChonkCudaOptions) -> Result<(NemoChonkCudaEngine, T), String>,
    ) -> Result<(Self, T), String> {
        let config = NemoChonkConfig::from_dir(model_dir)?;
        let trained = config.mtp.as_ref().filter(|_| opts.load_mtp);
        let depth = match (trained, opts.draft_depth) {
            (None, _) => 0,
            (Some(_), Some(depth)) if (1..=MAX_DRAFT_DEPTH).contains(&depth) => depth,
            (Some(_), Some(depth)) => {
                return Err(format!(
                    "NemoChonk draft depth {depth} is outside 1..={MAX_DRAFT_DEPTH}"
                ))
            }
            (Some(mtp), None) => mtp.depth.clamp(1, MAX_DRAFT_DEPTH),
        };
        let with_mtp = depth > 0;
        let max_seq_len = opts.cuda.max_seq_len;
        let mut cuda = opts.cuda;
        let (fp8_trunk, fp8_gdp, max_mem_gb) = (cuda.fp8_trunk, cuda.fp8_gdp, cuda.max_mem_gb);
        let fast_indexer = cuda.fast_indexer;
        let dflash2 = opts.dflash2_dir.as_deref();
        let block = match (dflash2, opts.dflash2_active_block_size) {
            (None, None) => 0,
            (None, Some(_)) => return Err("a DFlash-2 block size needs its drafter".into()),
            (Some(dir), block) => {
                let config = DFlash2Config::from_dir(dir)?;
                let block = block.unwrap_or(DFLASH2_BLOCK.min(config.block_size));
                if !(2..=config.block_size).contains(&block) {
                    return Err(format!(
                        "NemoChonk DFlash-2 block of {block} rows is outside 2..={}",
                        config.block_size
                    ));
                }
                let bytes =
                    config.qwen4_device_bytes(dir, max_seq_len, config.vocab_size, false, 0)?;
                cuda.extra_resident_bytes += bytes as u64;
                cuda.tap_layers = config.target_layer_ids;
                block
            }
        };
        let verify_rows = planned_verify_rows(depth, opts.codrafter.as_ref(), block);
        // Lanes that share a pass may take more of them than one alone.
        let pass_rows = verify_rows.max(planned_shared_rows(lanes, depth));
        cuda.verify_rows = pass_rows;
        if with_mtp {
            let paged = cuda.use_vmm_kv && !vmm_disabled_by_env();
            let others = lanes.saturating_sub(1) as u64;
            cuda.extra_resident_bytes +=
                NemoChonkMtpDrafter::planned_bytes(model_dir, max_seq_len, paged, fp8_trunk)?
                    + others * NemoChonkMtpDrafter::sequence_bytes(model_dir, max_seq_len, paged)?;
        }
        let (target, extra) = load_target(cuda)?;
        let drafter = with_mtp
            .then(|| NemoChonkMtpDrafter::load(model_dir, &target))
            .transpose()?;
        let dflash2 = dflash2
            .map(|dir| DflashDrafter::load(dir, &target, block, max_mem_gb))
            .transpose()?;
        let fingerprint =
            checkpoint_fingerprint(&config, fp8_trunk, fp8_gdp, fast_indexer, with_mtp);
        let (bytes, store) = (opts.prefix_cache_bytes, opts.prefix_store);
        let cache = (bytes > 0 || store.is_some())
            .then(|| NemoChonkPrefixCache::new(bytes, fingerprint, store))
            .transpose()?;
        let engine = Self {
            layout: NemoChonkKvLayout::from_config(&config, max_seq_len, with_mtp)?,
            dflash2,
            survivors: SurvivorBuffers::alloc(&target, pass_rows)?,
            target,
            drafter,
            tokenizer,
            depth,
            verify_rows,
            codrafter: opts
                .codrafter
                .filter(|c| c.enabled)
                .map(NemoChonkCoDrafter::new),
            workspace: None,
            shortlist: None,
            q4_head: None,
            fingerprint,
            cache,
            pages: page_table(max_seq_len),
            prefix: Vec::new(),
            boundary: None,
            restored_mtp_rows: false,
            round: None,
            round_logits: OnceLock::new(),
            stats: NemoChonkMtpStats::default(),
            dflash2_stats: NemoChonkSpecStats::default(),
            broken: false,
        };
        Ok((engine, extra))
    }

    /// Exchanges the current sequence with `lane`. Only for engines that are driven without
    /// [`BareModelEngine::greedy_step`], whose open round belongs to the current sequence. The
    /// drafters stay: see [`Self::swap_mtp`] and [`Self::swap_dflash2`].
    pub(crate) fn swap_lane(&mut self, lane: &mut EngineLane) -> Result<(), String> {
        self.settle()?;
        if !self.broken {
            self.target.keep_logits()?;
        }
        self.target.swap_lane(&mut lane.target);
        std::mem::swap(&mut self.codrafter, &mut lane.codrafter);
        std::mem::swap(&mut self.prefix, &mut lane.prefix);
        std::mem::swap(&mut self.boundary, &mut lane.boundary);
        std::mem::swap(&mut self.pages, &mut lane.pages);
        std::mem::swap(&mut self.broken, &mut lane.broken);
        Ok(())
    }

    pub(crate) fn swap_dflash2(&mut self, drafters: &mut Drafters) {
        std::mem::swap(&mut self.dflash2, &mut drafters.dflash2);
    }

    pub(crate) fn swap_mtp(&mut self, drafters: &mut Drafters) {
        std::mem::swap(&mut self.drafter, &mut drafters.mtp);
    }

    pub(crate) fn target(&self) -> &NemoChonkCudaEngine {
        &self.target
    }

    pub(crate) fn target_mut(&mut self) -> &mut NemoChonkCudaEngine {
        &mut self.target
    }

    /// Evaluates teacher-forced prefill NLL and greedy top-1 predictions over `tokens`.
    pub fn eval_prefill_nll(
        &mut self,
        tokens: &[u32],
    ) -> Result<crate::nemochonk_cuda::PrefillNllStats, String> {
        self.settle()?;
        self.prefix.clear();
        self.boundary = None;
        self.pages.reset_all();
        self.target.eval_prefill_nll(tokens)
    }

    /// Whether `tokens` can be appended now, without changing anything.
    pub(crate) fn check(&self, tokens: &[u32]) -> Result<(), String> {
        if self.broken {
            return Err("NemoChonk state is invalid after a failed step; reset first".into());
        }
        self.target.check(tokens).map(|_| ())
    }

    /// Whether the current sequence can go on without a reset.
    pub(crate) fn is_valid(&self) -> bool {
        !self.broken
    }

    /// Whether logits and hidden state of the last token are there, so that the MTP drafter can
    /// draft if it follows the sequence.
    pub(crate) fn has_prediction(&self) -> bool {
        self.target.has_prediction()
    }

    /// Refuses steps until the current sequence is reset.
    pub(crate) fn invalidate(&mut self) {
        self.broken = true;
    }

    /// The current sequence took `token` in a batched step that gave `logits`, which makes it
    /// valid again if it was invalidated for the time of the step.
    pub(crate) fn record_lane_step(&mut self, token: u32, logits: Vec<f32>) {
        self.target.record_lane_step(logits);
        self.extend_prefix(&[token]);
        self.broken = false;
    }

    pub fn config(&self) -> &NemoChonkConfig {
        self.target.config()
    }

    pub fn tokenizer(&self) -> &TekkenTokenizer {
        &self.tokenizer
    }

    /// Whether the MTP drafter is loaded.
    pub fn has_mtp(&self) -> bool {
        self.drafter.is_some()
    }

    /// Tokens per draft; 0 without a drafter.
    pub fn draft_depth(&self) -> usize {
        self.depth
    }

    pub fn mtp_stats(&self) -> NemoChonkMtpStats {
        self.stats
    }

    /// Whether the DFlash-2 drafter is loaded.
    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Tokens per DFlash-2 draft; 0 without it.
    pub fn dflash2_draft_len(&self) -> usize {
        self.dflash2.as_ref().map_or(0, |d| d.engine.draft_len())
    }

    pub fn dflash2_stats(&self) -> NemoChonkSpecStats {
        self.dflash2_stats
    }

    pub fn fp8_trunk(&self) -> bool {
        self.target.fp8_trunk()
    }

    pub fn fp8_gdp(&self) -> bool {
        self.target.fp8_gdp()
    }

    /// Whether the target LM head runs from an MXFP8 copy of `output.weight`.
    pub fn fp8_lm_head(&self) -> bool {
        self.target.fp8_lm_head()
    }

    /// Whether prefill scores the DSA indexer on tensor cores (BARE FAST).
    pub fn fast_indexer(&self) -> bool {
        self.target.fast_indexer()
    }

    /// Most tokens per prefill pass: more in BARE FAST than in BARE EXACT.
    pub fn prefill_rows(&self) -> usize {
        self.target.prefill_rows()
    }

    /// Whether the suffix co-drafter is on.
    pub(crate) fn has_codrafter(&self) -> bool {
        self.codrafter.is_some()
    }

    /// Turns the suffix co-drafter on, with fresh stats, or off. The output of greedy decoding
    /// does not depend on it. Drafts are limited to the verify rows allocated at load, so an
    /// engine loaded without any drafter cannot draft; see [`NemoChonkEngineOptions::codrafter`].
    pub fn set_codrafter(&mut self, cfg: Option<NemoChonkCoDrafterConfig>) {
        self.codrafter = cfg.filter(|c| c.enabled).map(|cfg| {
            let mut codrafter = NemoChonkCoDrafter::new(cfg);
            codrafter.set_workspace(self.workspace.clone());
            codrafter.observe_tokens(&self.prefix);
            codrafter
        });
    }

    /// Lets the co-drafter, now or once it is turned on, also draft from workspace files.
    pub fn set_workspace_suffix_index(&mut self, ws: Option<Arc<WorkspaceSuffixIndex>>) {
        if let Some(codrafter) = &mut self.codrafter {
            codrafter.set_workspace(ws.clone());
        }
        self.workspace = ws;
    }

    /// All zero while the co-drafter is off.
    pub fn codrafter_stats(&self) -> NemoChonkCoDrafterStats {
        let codrafter = self.codrafter.as_ref();
        codrafter.map_or_else(Default::default, NemoChonkCoDrafter::stats)
    }

    /// Attention cache memory of the target and the drafter.
    pub fn vmm_stats(&self) -> VmmSlabStats {
        let target = self.target.vmm_stats();
        match &self.drafter {
            Some(drafter) => add_stats(target, drafter.vmm_stats()),
            None => target,
        }
    }

    /// Cache growth that the memory budget denied so far.
    pub fn vmm_denied_total(&self) -> u64 {
        self.target.vmm_denied_total()
    }

    /// Identifies the state layout that snapshots and checkpoints of this engine have.
    pub fn checkpoint_fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Tokens the state holds.
    pub fn resident_tokens(&self) -> &[u32] {
        &self.prefix
    }

    /// Limits drafts to `token_ids` (ascending), which makes the drafter's LM head cheaper.
    /// `None` drafts from the whole vocabulary. The output does not depend on it: the target
    /// always verifies over the whole vocabulary. A shortlist replaces the Q4 draft head.
    pub fn set_shortlist(&mut self, token_ids: Option<&[u32]>) -> Result<(), String> {
        let drafter = self.drafter.as_ref();
        self.shortlist = match token_ids {
            None => None,
            Some(ids) => {
                let drafter = drafter.ok_or("a draft shortlist needs the MTP drafter")?;
                let ids = drafter.upload_shortlist(ids)?;
                self.q4_head = None;
                Some(ids)
            }
        };
        Ok(())
    }

    /// Drafts with a Q4 copy of the LM head over the whole vocabulary, quantized here on the
    /// GPU, or stops doing so. It replaces a shortlist. The output does not depend on it: the
    /// target always verifies with its own LM head (BF16 by default, MXFP8 with `fp8_lm_head`).
    pub fn set_q4_draft_head(&mut self, enabled: bool) -> Result<(), String> {
        if !enabled {
            self.q4_head = None;
            return Ok(());
        }
        // The head depends on the weights alone, so one that exists is still right.
        if self.q4_head.is_none() {
            let drafter = self.drafter.as_ref();
            let drafter = drafter.ok_or("a Q4 draft head needs the MTP drafter")?;
            self.q4_head = Some(drafter.build_q4_head()?);
        }
        self.shortlist = None;
        Ok(())
    }

    /// Whether drafts come from the Q4 head.
    pub fn has_q4_draft_head(&self) -> bool {
        self.q4_head.is_some()
    }

    // ------------------------------------------------------------------------ steps

    /// Runs `f`, which changes the state, and refuses further steps if it fails.
    fn guarded<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        if self.broken {
            return Err("NemoChonk state is invalid after a failed step; reset first".into());
        }
        let result = f(self);
        self.broken = result.is_err();
        result
    }

    /// Commits what was consumed of the current round and drops the rest.
    fn settle(&mut self) -> Result<(), String> {
        self.round_logits.take();
        let Some(round) = self.round.take() else {
            return Ok(());
        };
        self.guarded(|e| e.commit(&round.tokens[..round.used]))
    }

    /// Commits `tokens`, the start of the last verify pass, in the target and the drafters.
    fn commit(&mut self, tokens: &[u32]) -> Result<(), String> {
        let start = self.target.pos();
        self.target.commit_verified(tokens.len())?;
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.sync(&self.target, start, tokens.len())?;
        }
        match &mut self.drafter {
            Some(drafter) => drafter.prefill_sync(tokens, self.target.hiddens_device_ptr()),
            None => Ok(()),
        }
    }

    /// Whether a verify pass can hold a draft of the co-drafter.
    fn can_codraft(&self) -> bool {
        self.codrafter.is_some() && self.verify_rows >= 2
    }

    /// Appends consumed tokens to the sequence.
    fn extend_prefix(&mut self, tokens: &[u32]) {
        self.prefix.extend(tokens);
        if let Some(codrafter) = &mut self.codrafter {
            codrafter.observe_tokens(tokens);
        }
    }

    /// DFlash-2 does not draft from what it has seen so far.
    fn forget_dflash2_context(&mut self) {
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.context = SyncedContext::default();
        }
    }

    /// Forgets the tokens of the sequence.
    fn clear_prefix(&mut self) {
        self.prefix.clear();
        if let Some(codrafter) = &mut self.codrafter {
            codrafter.reset_session();
        }
    }

    /// How to draft after `anchor` when at most `outputs` more predictions are useful, or `None`
    /// to decode plainly. Expects a settled state.
    fn plan_draft(&mut self, anchor: u32, outputs: usize) -> Option<Draft> {
        // The anchor takes a row of the cache too.
        let room = self.target.max_seq_len() - self.prefix.len();
        let most = outputs.min(room).saturating_sub(1);
        let (rows, vocab) = (self.verify_rows, self.target.vocab_size());
        if let Some(codrafter) = self.codrafter.as_mut().filter(|_| rows >= 2) {
            let most = most.min(rows.min(EXACT_VERIFY_ROWS) - 1);
            if let Some(tokens) = suffix_draft(codrafter, &self.prefix, anchor, most, vocab) {
                return Some(Draft::Suffix(tokens));
            }
        }
        let dflash2 = self.dflash2.as_ref();
        if let Some(dflash2) = dflash2.filter(|d| most > 0 && d.ready(self.target.pos())) {
            return Some(Draft::Dflash2(most.min(dflash2.engine.draft_len())));
        }
        // The first token of a sequence, or after a restore, has no hidden state to draft from.
        let depth = self.depth.min(most);
        let ready = self.drafter.is_some() && self.target.has_prediction();
        (ready && depth > 0).then_some(Draft::Mtp(depth))
    }

    /// Runs the drafter that `draft` names. DFlash-2 and the MTP drafter sample their drafts if
    /// `sampling` is given; otherwise, and from the co-drafter, they are chosen.
    fn draft_tokens(
        &mut self,
        anchor: u32,
        draft: Draft,
        sampling: Option<DraftSampling<'_>>,
    ) -> Result<Drafted, String> {
        match draft {
            Draft::Suffix(tokens) => Ok(Drafted {
                tokens,
                source: DraftSource::Suffix,
                proposals: Vec::new(),
            }),
            Draft::Dflash2(most) => {
                let dflash2 = self.dflash2.as_mut().ok_or("no DFlash-2 drafter")?;
                dflash2.draft(&self.target, anchor, most, sampling)
            }
            Draft::Mtp(depth) => {
                let (drafts, proposals) = match sampling {
                    None => (self.draft(anchor, depth)?, Vec::new()),
                    Some(s) => self.draft_sampled(anchor, depth, s)?,
                };
                let mut tokens = vec![anchor];
                tokens.extend(drafts);
                Ok(Drafted {
                    tokens,
                    source: DraftSource::Mtp,
                    proposals,
                })
            }
        }
    }

    /// Counts a round for the drafter it came from.
    fn record_round(&mut self, source: DraftSource, drafted: usize, accepted: usize) {
        match source {
            DraftSource::Suffix => {
                // It counted its drafted tokens itself.
                if let Some(codrafter) = &mut self.codrafter {
                    codrafter.record_accepted(accepted);
                }
            }
            DraftSource::Dflash2 => self.dflash2_stats.record(drafted, accepted),
            DraftSource::Mtp => self.stats.record(drafted, accepted),
        }
    }

    fn draft(&mut self, anchor: u32, depth: usize) -> Result<Vec<u32>, String> {
        let drafter = self.drafter.as_mut().ok_or("no MTP drafter")?;
        let hidden = self.target.last_hidden_device_ptr();
        let head = draft_head(&self.q4_head, &self.shortlist);
        drafter.draft_chain_with_head(anchor, hidden, depth, head)
    }

    /// [`Self::draft`] with sampled drafts, and the distribution each was drawn from.
    fn draft_sampled(
        &mut self,
        anchor: u32,
        depth: usize,
        s: DraftSampling<'_>,
    ) -> Result<(Vec<u32>, Vec<Proposal>), String> {
        let drafter = self.drafter.as_mut().ok_or("no MTP drafter")?;
        let hidden = self.target.last_hidden_device_ptr();
        let head = draft_head(&self.q4_head, &self.shortlist);
        let params = s.proposal_params();
        drafter
            .draft_chain_sampled_with_head(anchor, hidden, depth, head, &params, s.history, s.rng)
    }

    /// Makes the MTP drafter, whatever it followed before, follow this sequence from its first
    /// token on, though the hidden states of its tokens are gone. Expects a settled state.
    pub(crate) fn sync_mtp_cold(&mut self) -> Result<(), String> {
        let drafter = self.drafter.as_mut().ok_or("no MTP drafter")?;
        drafter.reset()?;
        // All tokens, though the first gets no row: the drafter leaves it out itself.
        drafter.sync_without_hiddens(&self.prefix)?;
        let (rows, pos) = (drafter.synced_pos(), self.target.pos());
        if rows + 1 != pos {
            return Err(format!("the MTP drafter has {rows} rows for {pos} tokens"));
        }
        Ok(())
    }

    /// Feeds one token without drafting. Expects a settled state.
    pub(crate) fn plain_step(&mut self, token: u32) -> Result<u32, String> {
        self.target.check(&[token])?;
        self.guarded(|e| {
            let start = e.target.pos();
            let next = e.target.decode_step(token)?;
            if let Some(dflash2) = &mut e.dflash2 {
                dflash2.sync(&e.target, start, 1)?;
            }
            if let Some(drafter) = &mut e.drafter {
                drafter.prefill_sync(&[token], e.target.last_hidden_device_ptr())?;
            }
            e.extend_prefix(&[token]);
            Ok(next)
        })
    }

    /// [`BareModelEngine::prefill`] that computes the greedy next token and its logits only if
    /// `predict`.
    pub(crate) fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        predict: bool,
    ) -> Result<Option<u32>, String> {
        if tokens.is_empty() {
            return Err("prefill needs at least one token".into());
        }
        self.settle()?;
        self.target.check(tokens)?;
        self.guarded(|e| {
            let mut next = None;
            let rows = e.target.prefill_rows();
            let chunks = tokens.len().div_ceil(rows);
            for (i, chunk) in tokens.chunks(rows).enumerate() {
                let start = e.target.pos();
                next = e.target.prefill_chunk(chunk, predict && i + 1 == chunks)?;
                if let Some(dflash2) = &mut e.dflash2 {
                    dflash2.sync(&e.target, start, chunk.len())?;
                }
                if let Some(drafter) = &mut e.drafter {
                    drafter.prefill_sync(chunk, e.target.hiddens_device_ptr())?;
                }
                e.extend_prefix(chunk);
            }
            Ok(next)
        })
    }

    /// Runs all of `tokens` but the last pass, in passes of up to [`Self::prefill_rows`], and predicts
    /// nothing. `on_pass` gets the length of each and may return `false` to stop after it. Returns
    /// how many tokens ran, which the engine then holds.
    ///
    /// [`Self::generate_speculative`] of the whole prompt continues from there, and cuts it into
    /// the same passes as without this call.
    pub fn prefill_ahead(
        &mut self,
        tokens: &[u32],
        on_pass: &mut dyn FnMut(usize) -> bool,
    ) -> Result<usize, String> {
        let rows = self.prefill_rows();
        let mut done = 0;
        while tokens.len() - done > rows {
            self.prefill_tokens(&tokens[done..done + rows], false)?;
            done += rows;
            if !on_pass(rows) {
                break;
            }
        }
        Ok(done)
    }

    // ------------------------------------------------------------------- generation

    /// Makes the longest available prefix of `prompt` resident and returns its length: the current
    /// state, its prompt boundary, a host snapshot, or a checkpoint of the store behind the prefix
    /// cache. At least one prompt token is left to run. A source that fails is passed over.
    pub fn prepare_prompt(&mut self, prompt: &[u32]) -> Result<usize, String> {
        use NemoChonkPrefixSource::{Boundary, Resident};
        let boundary = self.boundary.as_ref().filter(|_| !self.broken);
        let boundary = boundary.filter(|b| b.continues(prompt, &self.prefix));
        let mut candidates = vec![
            (self.prefix_reuse_len(prompt), Resident),
            (boundary.map_or(0, |b| b.tokens.len()), Boundary),
        ];
        candidates.extend(self.stored_prefixes(prompt));
        for (tokens, source) in longest_first(candidates) {
            let ready = match source {
                // A restore that failed has reset the state.
                Resident => Ok((self.prefix_reuse_len(prompt) == tokens).then_some(tokens)),
                Boundary => self.rewind_to_prompt_boundary(prompt),
                stored => self.restore_stored(stored).map(Some),
            };
            match ready {
                Ok(Some(tokens)) => return Ok(tokens),
                Ok(None) => {}
                Err(e) => eprintln!("NemoChonk: cannot reuse {tokens} tokens: {e}"),
            }
        }
        self.reset_caches()?;
        Ok(0)
    }

    /// Generates up to `max_new_tokens` after `prompt`, reusing what [`Self::prepare_prompt`]
    /// finds, and speculating if there is a drafter. `on_tokens` may return `false` to stop.
    ///
    /// Greedy output equals plain decoding token for token. Sampled tokens follow the target's
    /// distribution exactly, penalties and truncations included, but a seed draws other tokens
    /// than it would without the drafters.
    pub fn generate_speculative(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingParams,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<GenOutput, String> {
        if prompt.is_empty() {
            return Err("prompt cannot be empty".into());
        }
        let started = Instant::now();
        let (resident, rest) = prompt.split_at(self.prepare_prompt(prompt)?);
        let drafts = self.drafter.is_some() || self.dflash2.is_some() || self.can_codraft();
        if sampling.is_greedy() || !drafts {
            return generate_stream_after(
                self,
                resident,
                rest,
                max_new_tokens,
                sampling,
                on_tokens,
            );
        }
        self.prefill(rest)?;
        self.sample_speculative(prompt, max_new_tokens, sampling, on_tokens, started)
    }

    /// The sampled decode loop after the prompt.
    fn sample_speculative(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingParams,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
        started: Instant,
    ) -> Result<GenOutput, String> {
        let vocab = self.vocab_size();
        let limit = max_new_tokens.min(self.remaining_output_tokens());
        let mut rng = Rng::from_seed(sampling.seed);
        let mut history = sampling.history(prompt);
        let mut scratch = SamplingScratch::default();
        let logits = self.target.logits();
        let probs = scratch.target_probs(sampling, logits, vocab, &history, &[]);
        let mut next = verify_row(probs, None, &mut rng);
        let prefill_ms = started.elapsed().as_secs_f64() * 1000.0;

        let decode = Instant::now();
        let mut generated: Vec<u32> = Vec::new();
        // `next` is chosen but neither reported nor fed back yet.
        let mut open = limit > 0;
        if open {
            history.push(next);
            generated.push(next);
            open = on_tokens(&[next]) && next != EOS_TOKEN_ID && limit > 1;
        }
        while open && self.prefix.len() < self.target.max_seq_len() {
            let Some(draft) = self.plan_draft(next, limit - generated.len()) else {
                self.plain_step(next)?;
                let logits = self.target.logits();
                let probs = scratch.target_probs(sampling, logits, vocab, &history, &[]);
                next = verify_row(probs, None, &mut rng);
                history.push(next);
                generated.push(next);
                open = on_tokens(&[next]) && next != EOS_TOKEN_ID && generated.len() < limit;
                continue;
            };
            self.sampled_round(
                next,
                draft,
                sampling,
                (&mut history, &mut rng, &mut scratch),
                &mut |token| {
                    next = token;
                    generated.push(token);
                    open = on_tokens(&[token]) && token != EOS_TOKEN_ID && generated.len() < limit;
                    open
                },
            )?;
        }
        let decode_ms = decode.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if generated.len() > 1 && decode_ms > 0.0 {
            (generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        Ok(GenOutput {
            token_ids: generated,
            prefill_ms,
            decode_ms,
            decode_tok_s,
        })
    }

    /// Drafts after `anchor`, verifies, and samples what follows until a draft is rejected or
    /// `emit`, which gets every chosen token, returns `false`. Commits the consumed tokens: the
    /// anchor and all chosen ones but the last. `history` gets the chosen ones. Returns how many
    /// tokens were drafted and how many of them chosen.
    fn sampled_round(
        &mut self,
        anchor: u32,
        draft: Draft,
        sampling: &SamplingParams,
        (history, rng, scratch): (&mut TokenHistory, &mut Rng, &mut SamplingScratch),
        emit: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(usize, usize), String> {
        let vocab = self.target.vocab_size();
        let rule = survivor_rule(sampling);
        let (drafted, rows) = self.guarded(|e| {
            let with = DraftSampling {
                params: sampling,
                history,
                rng,
            };
            let drafted = e.draft_tokens(anchor, draft, Some(with))?;
            let rows = match (rule, &e.survivors) {
                (Some(rule), Some(SurvivorBuffers { scratch, out })) => {
                    let tokens = &drafted.tokens;
                    let rows = e.target.forward_verify_sparse(tokens, rule, (scratch, out))?;
                    VerifiedRows::Survivors(rows)
                }
                _ => VerifiedRows::Full(e.target.forward_verify_batch(&drafted.tokens)?),
            };
            Ok((drafted, rows))
        })?;
        let (used, accepted) = sample_rows(
            &drafted,
            &rows,
            (sampling, vocab),
            (history, rng, scratch),
            &mut |row| self.guarded(|e| e.target.verify_logits(row)),
            emit,
        )?;
        let tokens = &drafted.tokens;
        self.guarded(|e| e.commit(&tokens[..used]))?;
        self.extend_prefix(&tokens[..used]);
        self.record_round(drafted.source, tokens.len() - 1, accepted);
        Ok((tokens.len() - 1, accepted))
    }

    /// Feeds `anchor`, the last chosen token, and returns `1..=most` tokens that follow it, of
    /// which it feeds all but the last. Ends early at `</s>` or where the drafts do. One round
    /// of whichever drafter is ready, or `None`, with nothing changed, if none is; then
    /// [`Self::plain_step`] is due.
    ///
    /// Greedy tokens are the device's argmax, as in [`BareModelEngine::greedy_step`]; others are
    /// chosen as in [`Self::generate_speculative`]. `history` must hold `anchor` already and
    /// gets the returned tokens.
    pub(crate) fn spec_round(
        &mut self,
        anchor: u32,
        most: usize,
        sampling: &SamplingParams,
        history: &mut TokenHistory,
        rng: &mut Rng,
    ) -> Result<Option<LaneSpecStep>, String> {
        self.settle()?;
        self.check(&[anchor])?;
        let Some(draft) = self.plan_draft(anchor, most) else {
            return Ok(None);
        };
        let mut tokens = Vec::new();
        let (drafted, accepted) = if sampling.is_greedy() {
            let drafted = self.guarded(|e| {
                let drafted = e.draft_tokens(anchor, draft, None)?;
                let greedy = e.target.forward_verify_greedy(&drafted.tokens)?;
                let accepted;
                (tokens, accepted) = emitted_by(Round::new(anchor, &drafted.tokens[1..], greedy));
                e.commit(&drafted.tokens[..tokens.len()])?;
                Ok((drafted, accepted))
            });
            let (drafted, accepted) = drafted?;
            self.extend_prefix(&drafted.tokens[..tokens.len()]);
            self.record_round(drafted.source, drafted.tokens.len() - 1, accepted);
            history.extend(&tokens);
            (drafted.tokens.len() - 1, accepted)
        } else {
            let mut scratch = SamplingScratch::default();
            let with = (history, rng, &mut scratch);
            self.sampled_round(anchor, draft, sampling, with, &mut |token| {
                tokens.push(token);
                token != EOS_TOKEN_ID && tokens.len() < most
            })?
        };
        Ok(Some(LaneSpecStep {
            tokens,
            drafted: drafted as u64,
            accepted: accepted as u64,
            rounds: 1,
        }))
    }

    // --------------------------------------------------------- shared verify passes

    /// How many MTP drafts the current lane can use in a pass it shares with others, if at most
    /// `outputs` more predictions are useful. 0 if it has to feed its anchor alone.
    pub(crate) fn shared_draft_depth(&self, outputs: usize) -> usize {
        if self.drafter.is_none() || !self.has_prediction() {
            return 0;
        }
        // The anchor takes a row of the cache too.
        let room = self.target.max_seq_len() - self.prefix.len();
        let most = outputs.min(room).saturating_sub(1);
        self.depth.min(SHARED_DRAFT_DEPTH).min(most)
    }

    /// `depth` MTP drafts of the current lane after `anchor`, sampled if `sampling` is given.
    /// Changes nothing but the drafter's own rows, which [`Self::sync_mtp`] replaces. If this
    /// fails, the drafter needs a reset, and the lane is as before.
    pub(crate) fn draft_shared(
        &mut self,
        anchor: u32,
        depth: usize,
        sampling: Option<DraftSampling<'_>>,
    ) -> Result<Drafted, String> {
        if let Some(drafter) = &mut self.drafter {
            // Drafts of a pass that did not run.
            drafter.rewind(drafter.synced_pos())?;
        }
        self.draft_tokens(anchor, Draft::Mtp(depth), sampling)
    }

    /// The tokens that follow the anchor of `drafted`, at most `most`, after a shared pass in which
    /// its rows start at `first`. `greedy` is the target's own choice after each row, which decides
    /// if `sampling` is greedy; otherwise they are sampled as in a round of one lane. `history`
    /// gets them. Returns them and how many were drafted. As many of the rows are consumed.
    pub(crate) fn choose_shared(
        &self,
        first: usize,
        drafted: &Drafted,
        greedy: &[u32],
        most: usize,
        s: (&SamplingParams, &mut TokenHistory, &mut Rng),
    ) -> Result<(Vec<u32>, usize), String> {
        let (sampling, history, rng) = s;
        let count = drafted.tokens.len();
        if sampling.is_greedy() {
            let round = Round::new(drafted.tokens[0], &drafted.tokens[1..], greedy.to_vec());
            let (tokens, accepted) = emitted_by(round);
            history.extend(&tokens);
            return Ok((tokens, accepted));
        }
        let rows = match (survivor_rule(sampling), &self.survivors) {
            (Some(rule), Some(SurvivorBuffers { scratch, out })) => {
                let rows = self
                    .target
                    .lanes_survivors((first, count), rule, (scratch, out))?;
                VerifiedRows::Survivors(rows)
            }
            _ => {
                let rows = (first..first + count).map(|row| self.target.lanes_logits(row));
                VerifiedRows::Full(rows.collect::<Result<_, _>>()?)
            }
        };
        let (mut tokens, mut scratch) = (Vec::new(), SamplingScratch::default());
        let (_, accepted) = sample_rows(
            drafted,
            &rows,
            (sampling, self.target.vocab_size()),
            (history, rng, &mut scratch),
            &mut |row| self.target.lanes_logits(first + row),
            &mut |token| {
                tokens.push(token);
                token != EOS_TOKEN_ID && tokens.len() < most
            },
        )?;
        Ok((tokens, accepted))
    }

    /// Appends the first `consumed` tokens of `drafted` to the current lane, whose rows of the last
    /// shared pass start at `first`, and makes it valid again. `accepted` is for the statistics.
    pub(crate) fn commit_shared(
        &mut self,
        first: usize,
        drafted: &Drafted,
        (consumed, accepted): (usize, usize),
    ) -> Result<(), String> {
        let rows = drafted.tokens.len();
        self.target.commit_lane_rows((first, rows), consumed)?;
        self.extend_prefix(&drafted.tokens[..consumed]);
        self.broken = false;
        if rows > 1 {
            self.record_round(drafted.source, rows - 1, accepted);
        }
        Ok(())
    }

    /// Shows the MTP drafter, if the engine has it, `tokens` that the current lane was just fed,
    /// whose hidden states are those of the last shared pass from `row` on.
    pub(crate) fn sync_mtp(&mut self, tokens: &[u32], row: usize) -> Result<(), String> {
        let Some(drafter) = &mut self.drafter else {
            return Ok(());
        };
        drafter.prefill_sync(tokens, self.target.lanes_hidden_ptr(row))?;
        let (rows, held) = (drafter.synced_pos(), self.prefix.len());
        if rows + 1 != held {
            return Err(format!("the MTP drafter has {rows} rows for {held} tokens"));
        }
        Ok(())
    }

    // ------------------------------------------------------------- prompt boundary

    /// Remembers the current state as the end of a prompt, for
    /// [`Self::rewind_to_prompt_boundary`]. Call it after the prefill and before decoding;
    /// [`BareModelEngine::prefill`] does so itself. Copies the recurrent state, and the context of
    /// DFlash-2 if it follows the sequence.
    pub fn capture_prompt_boundary(&mut self) -> Result<(), String> {
        let old = self.boundary.take().and_then(|b| b.dflash2);
        self.settle_for_reading()?;
        let mut boundary = NemoChonkPromptBoundary::capture(&self.target, &self.prefix)?;
        boundary.dflash2 = self.dflash2_ring(old);
        // The host copy must be complete before a step changes the state.
        let settled = self.target.stream().synchronize();
        settled.map_err(|e| e.to_string())?;
        self.boundary = Some(boundary);
        Ok(())
    }

    /// Copies the context of DFlash-2, if it follows the sequence, for a return to this state.
    /// Without it, DFlash-2 only has to see its window again then. `reuse` is an older copy.
    fn dflash2_ring(&self, reuse: Option<NemoChonkDflash2Ring>) -> Option<NemoChonkDflash2Ring> {
        let dflash2 = self.dflash2.as_ref()?;
        let ring = dflash2.snapshot(&self.target, self.prefix.len(), reuse);
        ring.unwrap_or_else(|e| {
            eprintln!("NemoChonk: no copy of the DFlash-2 context: {e}");
            None
        })
    }

    /// The tokens of the last prompt whose end can be returned to.
    pub fn prompt_boundary_tokens(&self) -> Option<&[u32]> {
        self.boundary.as_ref().map(|b| &b.tokens[..])
    }

    /// Drops everything after the last prompt if `prompt` strictly extends that one, and returns
    /// its length. `None`, with nothing changed, if it does not. Copies the recurrent state and the
    /// context of DFlash-2 back, but no attention rows. If this fails, the engine is reset.
    pub fn rewind_to_prompt_boundary(&mut self, prompt: &[u32]) -> Result<Option<usize>, String> {
        if self.broken {
            return Ok(None);
        }
        let applies = |b: &mut NemoChonkPromptBoundary| b.continues(prompt, &self.prefix);
        let Some(boundary) = self.boundary.take_if(applies) else {
            return Ok(None);
        };
        // What an open round has not committed is dropped anyway.
        self.round = None;
        self.round_logits.take();
        self.forget_dflash2_context();
        self.broken = true;
        let rewound = boundary.rewind(&mut self.target).and_then(|tokens| {
            if let Some(drafter) = &mut self.drafter {
                // Its rows pair each token with the one before, so there is one less.
                drafter.rewind(tokens - 1)?;
            }
            if let (Some(dflash2), Some(ring)) = (&mut self.dflash2, &boundary.dflash2) {
                dflash2.restore(&self.target, tokens, ring)?;
            }
            Ok(tokens)
        });
        let tokens = match rewound {
            Ok(tokens) => tokens,
            Err(e) => return Err(self.reset_after(e)),
        };
        // Stored copies of later pages, and of the one cut in two, are of other tokens now.
        for slot in tokens / NEMOCHONK_PAGE_TOKENS..self.pages.len() {
            self.pages
                .bump_slot(slot as u32)
                .map_err(|e| e.to_string())?;
        }
        self.clear_prefix();
        self.extend_prefix(&boundary.tokens);
        self.boundary = Some(boundary);
        self.broken = false;
        Ok(Some(tokens))
    }

    /// Resets the engine because of `error`, and returns that.
    fn reset_after(&mut self, error: String) -> String {
        match self.reset_caches() {
            Ok(()) => error,
            Err(reset) => format!("{error}; then the reset failed: {reset}"),
        }
    }

    // ------------------------------------------------------ snapshots and checkpoints

    pub fn prefix_cache(&self) -> Option<&NemoChonkPrefixCache> {
        self.cache.as_ref()
    }

    /// Runs `f` with the store behind the prefix cache, which the engine does without meanwhile.
    /// `None` if there is no store.
    pub fn with_prefix_store<T>(
        &mut self,
        f: impl FnOnce(&mut Self, &mut V2Store) -> T,
    ) -> Option<T> {
        let mut store = self.cache.as_mut()?.l2_slot().take()?;
        let result = f(self, &mut store);
        if let Some(cache) = &mut self.cache {
            *cache.l2_slot() = Some(store);
        }
        Some(result)
    }

    /// Host snapshots and checkpoints that `prompt` strictly extends, with their lengths.
    pub(crate) fn stored_prefixes(&self, prompt: &[u32]) -> Vec<(usize, NemoChonkPrefixSource)> {
        let Some(cache) = &self.cache else {
            return Vec::new();
        };
        let identity = self.compat_identity();
        match nemochonk_compat_spec(self.target.config(), &self.layout, &identity) {
            Ok(compat) => cache.stored_prefixes(prompt, &compat),
            Err(_) => Vec::new(),
        }
    }

    /// Replaces the current state with one that [`Self::stored_prefixes`] found, and returns its
    /// length. If this fails, the engine is reset.
    pub(crate) fn restore_stored(
        &mut self,
        source: NemoChonkPrefixSource,
    ) -> Result<usize, String> {
        match source {
            NemoChonkPrefixSource::L1(index) => self.restore_snapshot(index)?,
            NemoChonkPrefixSource::L2(hit) => {
                self.restore_with(|adapter, cache| {
                    let cache = cache.ok_or("the NemoChonk prefix cache is off")?;
                    cache.restore_l2_hit(adapter, hit)
                })?;
            }
            NemoChonkPrefixSource::Resident | NemoChonkPrefixSource::Boundary => {
                return Err("a live NemoChonk state is not a stored one".into())
            }
        }
        Ok(self.prefix.len())
    }

    /// Whether the MTP drafter, if there is one, has the cache rows of the restored sequence.
    pub(crate) fn restored_drafter_state(&self) -> bool {
        self.drafter.is_none() || self.restored_mtp_rows
    }

    /// Saves the current state, and with `boundary` also that at the end of the last prompt, to
    /// the store and the host snapshots, as far as there are any. Returns whether the store wrote
    /// something. A tier that fails is reported and leaves out nothing else.
    pub fn persist_prefix(&mut self, boundary: bool) -> Result<bool, String> {
        self.persist(boundary, true).map(|saved| saved.spilled)
    }

    /// [`Self::persist_prefix`] that leaves the writing to the store's thread. No other spill may
    /// be pending. If one is afterwards, [`Self::drain_spill`] has to see the end of it, and
    /// `boundary_due` tells to call [`Self::spill_boundary_async`] then.
    pub(crate) fn persist_prefix_async(&mut self, boundary: bool) -> Result<Persisted, String> {
        self.persist(boundary, false)
    }

    fn persist(&mut self, boundary: bool, wait: bool) -> Result<Persisted, String> {
        let mut saved = Persisted::default();
        if self.cache.is_none() {
            return Ok(saved);
        }
        self.settle_for_reading()?;
        let failed = |what: &str, e: String| eprintln!("NemoChonk: {what} failed: {e}");
        // The store comes first, so that the snapshots know which pages it has.
        saved.spilled = self.spill_prefix(wait).unwrap_or_else(|e| {
            failed("SSD spill", e);
            false
        });
        self.store_prefix()
            .unwrap_or_else(|e| failed("prefix snapshot", e));
        let shorter = |b: &mut NemoChonkPromptBoundary| b.tokens.len() < self.prefix.len();
        if let Some(b) = self.boundary.take_if(|b| boundary && shorter(b)) {
            // After the whole turn, whose spill has the pages of the prompt.
            saved.boundary_due = saved.spilled && !wait;
            if !saved.boundary_due {
                saved.spilled |= self.spill_boundary(&b, wait).unwrap_or_else(|e| {
                    failed("SSD spill of the prompt", e);
                    false
                });
            }
            self.store_boundary(&b)
                .unwrap_or_else(|e| failed("prefix snapshot of the prompt", e));
            self.boundary = Some(b);
        }
        Ok(saved)
    }

    fn spill_prefix(&mut self, wait: bool) -> Result<bool, String> {
        self.with_adapter(None, |adapter, cache| spill(cache, adapter, wait))
    }

    /// Starts to write the state at the prompt boundary to the store, and returns whether there
    /// is something to write. No other spill may be pending.
    pub(crate) fn spill_boundary_async(&mut self) -> Result<bool, String> {
        self.settle_for_reading()?;
        let Some(boundary) = self.boundary.take() else {
            return Ok(false);
        };
        let spilled = self.spill_boundary(&boundary, false);
        self.boundary = Some(boundary);
        spilled
    }

    /// Whether a spill has not been seen to end.
    pub(crate) fn spill_pending(&self) -> bool {
        let cache = self.cache.as_ref();
        cache.is_some_and(NemoChonkPrefixCache::spill_pending)
    }

    /// Looks for the end of the pending spill, or waits for it, and returns whether there is none
    /// any more. `parked` is the lane that was spilled, unless that is the current sequence.
    pub(crate) fn drain_spill(
        &mut self,
        parked: Option<&mut EngineLane>,
        wait: bool,
    ) -> Result<bool, String> {
        let Some(cache) = &mut self.cache else {
            return Ok(true);
        };
        let pages = parked.map_or(&mut self.pages, |lane| &mut lane.pages);
        if wait {
            cache.finish_spill(pages).map(|()| true)
        } else {
            cache.poll_spill(pages)
        }
    }

    fn spill_boundary(
        &mut self,
        boundary: &NemoChonkPromptBoundary,
        wait: bool,
    ) -> Result<bool, String> {
        let identity = self.compat_identity();
        let config = self.target.config().clone();
        let pages = std::mem::replace(&mut self.pages, page_table(self.layout.max_seq_len));
        let (device, cache, _) = self.device();
        let device = PromptBoundaryDevice::new(device, boundary)?;
        let tokens = boundary.tokens.clone();
        let mut adapter = NemoChonkHybridAdapter::new(device, &config, &identity, tokens, pages)?;
        let result = spill(cache, &mut adapter, wait);
        self.pages = adapter.into_page_meta();
        result
    }

    fn store_boundary(&mut self, boundary: &NemoChonkPromptBoundary) -> Result<(), String> {
        let pages = stored_pages(&self.pages, boundary.tokens.len());
        let (device, cache, _) = self.device();
        let Some(cache) = cache.filter(|c| c.has_room(device.layout, boundary.tokens.len())) else {
            return Ok(());
        };
        let fingerprint = device.fingerprint;
        let device = PromptBoundaryDevice::new(device, boundary)?;
        let (tokens, ring) = (&boundary.tokens, boundary.dflash2.clone());
        let snapshot = NemoChonkSnapshot::capture(&device, tokens, fingerprint, ring)?;
        cache.put_with_pages(snapshot, pages)
    }

    /// Keeps a host snapshot of the current state for later prompts that extend it, unless it is
    /// larger than all the memory for them.
    pub fn store_prefix(&mut self) -> Result<(), String> {
        self.settle_for_reading()?;
        const OFF: &str = "the NemoChonk prefix cache is off";
        let cache = self.cache.as_ref().ok_or(OFF)?;
        if !cache.has_room(&self.layout, self.prefix.len()) {
            return Ok(());
        }
        let ring = self.dflash2_ring(None);
        let pages = stored_pages(&self.pages, self.prefix.len());
        let (mut device, cache, prefix) = self.device();
        let cache = cache.ok_or(OFF)?;
        let fingerprint = device.fingerprint;
        device.prepare_save(prefix.len())?;
        let snapshot = NemoChonkSnapshot::capture(&device, prefix, fingerprint, ring)?;
        cache.put_with_pages(snapshot, pages)
    }

    fn restore_snapshot(&mut self, index: usize) -> Result<(), String> {
        let pages = self.cache.as_ref().map(|cache| cache.pages(index).to_vec());
        self.begin_restore();
        let (mut device, cache, _) = self.device();
        let restored = cache
            .ok_or_else(|| "the NemoChonk prefix cache is off".to_string())
            .and_then(|cache| cache.restore(index, &mut device));
        let restored = restored.map(|(tokens, _)| tokens);
        self.end_restore(restored)?;
        let ring = self.cache.as_ref().and_then(|cache| cache.latest_dflash2());
        if let (Some(dflash2), Some(ring)) = (&mut self.dflash2, ring) {
            // If this fails, DFlash-2 rests as after any other restore.
            dflash2
                .restore(&self.target, self.prefix.len(), ring)
                .unwrap_or_else(|e| eprintln!("NemoChonk: DFlash-2 context not restored: {e}"));
        }
        // The store may still have the pages, which then need not be written again.
        for (slot, page) in (0..).zip(pages.unwrap_or_default()) {
            if let PageBackingState::Backed {
                seg_uid,
                slot_idx,
                page_crc32c,
            } = page
            {
                let full = NEMOCHONK_PAGE_TOKENS as u16;
                self.pages
                    .current_id(slot)
                    .and_then(|id| {
                        let table = &mut self.pages;
                        table.mark_backed(id, full, full, seg_uid, slot_idx, page_crc32c)
                    })
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Saves the current state to `store` as a `.bssd` v2 checkpoint. Pages that an earlier
    /// save of the same sequence wrote are reused.
    pub fn save_v2_checkpoint(
        &mut self,
        store: &mut V2Store,
        parent: Option<CkptId>,
        tag: Option<&str>,
        sampler: Option<SamplerWire>,
        tier: GuaranteeTier,
    ) -> Result<V2SaveReport, String> {
        self.settle_for_reading()?;
        self.with_adapter(sampler, |adapter, _| {
            store
                .save(adapter, parent, tag, tier)
                .map_err(|e| e.to_string())
        })
    }

    /// Replaces the current state with a checkpoint of `store`. The checkpoint holds no logits,
    /// so feed at least one more token. If this fails, the engine is reset.
    pub fn restore_v2_checkpoint(
        &mut self,
        store: &V2Store,
        selector: V2Selector<'_>,
        min_tier: GuaranteeTier,
    ) -> Result<V2RestoreReport, String> {
        self.restore_with(|adapter, _| {
            store
                .restore_by_selector(selector, adapter, min_tier, false)
                .map_err(|e| e.to_string())
        })
    }

    /// [`Self::save_v2_checkpoint`] to the store behind the prefix cache; `None` without one.
    pub fn save_prefix_checkpoint(&mut self, tag: &str) -> Result<Option<V2SaveReport>, String> {
        self.settle_for_reading()?;
        self.with_adapter(None, |adapter, cache| {
            cache.map_or(Ok(None), |cache| cache.save_l2(adapter, Some(tag)))
        })
    }

    /// [`Self::restore_v2_checkpoint`] from the store behind the prefix cache.
    pub fn restore_prefix_checkpoint(&mut self, tag: &str) -> Result<V2RestoreReport, String> {
        self.restore_with(|adapter, cache| {
            let cache = cache.ok_or("the NemoChonk prefix cache is off")?;
            cache.restore_l2(adapter, tag)
        })
    }

    fn settle_for_reading(&mut self) -> Result<(), String> {
        self.settle()?;
        if self.broken {
            return Err("NemoChonk state is invalid after a failed step; reset first".into());
        }
        if self.prefix.is_empty() {
            return Err("there is no NemoChonk state to save".into());
        }
        Ok(())
    }

    /// The state of both models as one device, and the parts that go with it.
    fn device(&mut self) -> (EngineState<'_>, Option<&mut NemoChonkPrefixCache>, &[u32]) {
        let device = EngineState {
            target: &mut self.target,
            drafter: self.drafter.as_mut(),
            layout: &self.layout,
            fingerprint: self.fingerprint,
            restored_mtp_rows: &mut self.restored_mtp_rows,
        };
        (device, self.cache.as_mut(), &self.prefix)
    }

    /// What checkpoints of this engine depend on besides the model and its layout.
    fn compat_identity(&self) -> NemoChonkCompatIdentity {
        NemoChonkCompatIdentity {
            exec_mode: if self.target.fast_indexer() {
                ExecModeWire::Fast
            } else {
                ExecModeWire::Exact
            },
            fp8_trunk: self.target.fp8_trunk(),
            fp8_gdp: self.target.fp8_gdp(),
            sm_arch_code: SM_ARCH_CODE,
            adapter_fp: [0; 16],
            runtime_build_sha256: runtime_build_sha256(),
        }
    }

    fn with_adapter<T>(
        &mut self,
        sampler: Option<SamplerWire>,
        f: impl FnOnce(
            &mut NemoChonkHybridAdapter<EngineState<'_>>,
            Option<&mut NemoChonkPrefixCache>,
        ) -> Result<T, String>,
    ) -> Result<T, String> {
        let identity = self.compat_identity();
        let config = self.target.config().clone();
        // Until the adapter gives them back, no page counts as stored.
        let pages = std::mem::replace(&mut self.pages, page_table(self.layout.max_seq_len));
        let (mut device, cache, prefix) = self.device();
        device.prepare_save(prefix.len())?;
        let prefix = prefix.to_vec();
        let mut adapter = NemoChonkHybridAdapter::new(device, &config, &identity, prefix, pages)?;
        adapter.set_sampler(sampler);
        let result = f(&mut adapter, cache);
        self.pages = adapter.into_page_meta();
        result
    }

    fn restore_with(
        &mut self,
        f: impl FnOnce(
            &mut NemoChonkHybridAdapter<EngineState<'_>>,
            Option<&mut NemoChonkPrefixCache>,
        ) -> Result<V2RestoreReport, String>,
    ) -> Result<V2RestoreReport, String> {
        self.begin_restore();
        let report = self.with_adapter(None, f);
        let tokens = match &report {
            Ok(report) => Ok(report.committed_tokens.clone()),
            Err(e) => Err(e.clone()),
        };
        self.end_restore(tokens)?;
        report
    }

    /// Forgets the current sequence, whose state a restore overwrites.
    fn begin_restore(&mut self) {
        self.forget_dflash2_context();
        self.round = None;
        self.round_logits.take();
        self.clear_prefix();
        self.boundary = None;
        self.restored_mtp_rows = false;
        self.pages.reset_all();
        self.broken = true;
    }

    /// Adopts the restored sequence, or resets the engine if there is none.
    fn end_restore(&mut self, tokens: Result<Vec<u32>, String>) -> Result<(), String> {
        let adopted = tokens.and_then(|tokens| {
            if self.target.pos() != tokens.len() {
                return Err("the restored NemoChonk state is incomplete".into());
            }
            if let Some(drafter) = &mut self.drafter {
                drafter.resume(tokens.len())?;
            }
            Ok(tokens)
        });
        match adopted {
            Ok(tokens) => {
                self.clear_prefix();
                self.extend_prefix(&tokens);
                self.broken = false;
                Ok(())
            }
            Err(e) => Err(self.reset_after(e)),
        }
    }
}

/// Saves the state of `adapter` to the store of `cache`, if there is one, and with `wait` sees it
/// written. Returns whether there is something to write.
fn spill<D: NemoChonkStateDevice>(
    cache: Option<&mut NemoChonkPrefixCache>,
    adapter: &mut NemoChonkHybridAdapter<D>,
    wait: bool,
) -> Result<bool, String> {
    match cache {
        Some(cache) if wait => cache.spill_l2(adapter),
        Some(cache) => cache.spill_l2_async(adapter),
        None => Ok(false),
    }
}

fn page_table(max_seq_len: usize) -> PageMetaTable {
    PageMetaTable::new(max_seq_len.div_ceil(NEMOCHONK_PAGE_TOKENS))
}

pub(crate) fn add_stats(a: VmmSlabStats, b: VmmSlabStats) -> VmmSlabStats {
    VmmSlabStats {
        reserved_bytes: a.reserved_bytes + b.reserved_bytes,
        committed_bytes: a.committed_bytes + b.committed_bytes,
        peak_committed_bytes: a.peak_committed_bytes + b.peak_committed_bytes,
        commit_calls: a.commit_calls + b.commit_calls,
        shrink_calls: a.shrink_calls + b.shrink_calls,
        granules_committed: a.granules_committed + b.granules_committed,
        granules_released: a.granules_released + b.granules_released,
    }
}

impl BareModelEngine for NemoChonkEngine {
    fn model_type(&self) -> &'static str {
        MODEL_TYPE
    }

    fn eos_token_id(&self) -> u32 {
        EOS_TOKEN_ID
    }

    fn vocab_size(&self) -> usize {
        self.target.vocab_size()
    }

    fn max_seq_len(&self) -> usize {
        self.target.max_seq_len()
    }

    fn pos(&self) -> usize {
        self.prefix.len()
    }

    fn reset_caches(&mut self) -> Result<(), String> {
        self.broken = true;
        self.round = None;
        self.round_logits.take();
        self.clear_prefix();
        self.boundary = None;
        self.pages.reset_all();
        self.forget_dflash2_context();
        self.target.reset_caches()?;
        if let Some(drafter) = &mut self.drafter {
            drafter.reset()?;
        }
        self.broken = false;
        Ok(())
    }

    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        let extends = prompt.len() > self.prefix.len() && prompt.starts_with(&self.prefix);
        if extends && !self.broken {
            self.prefix.len()
        } else {
            0
        }
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        let next = self.prefill_tokens(tokens, true)?;
        // Without it, the next prompt only has less to reuse.
        if let Err(e) = self.capture_prompt_boundary() {
            eprintln!("NemoChonk: no prompt boundary: {e}");
        }
        next.ok_or_else(|| "prefill made no prediction".into())
    }

    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.settle()?;
        self.plain_step(token)
    }

    fn greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        if let Some(next) = self.round.as_mut().and_then(|round| round.advance(token)) {
            self.round_logits.take();
            self.extend_prefix(&[token]);
            return Ok(next);
        }
        self.settle()?;
        self.target.check(&[token])?;
        let Some(draft) = self.plan_draft(token, remaining) else {
            return self.plain_step(token);
        };
        self.guarded(|e| {
            let Drafted { tokens, source, .. } = e.draft_tokens(token, draft, None)?;
            let greedy = e.target.forward_verify_greedy(&tokens)?;
            let round = Round::new(token, &tokens[1..], greedy);
            e.record_round(source, tokens.len() - 1, round.tokens.len() - 1);
            let next = round.next[0];
            e.round = Some(round);
            e.extend_prefix(&[token]);
            Ok(next)
        })
    }

    fn sync_logits(&mut self) -> Result<(), String> {
        if let Some(round) = &self.round {
            if self.round_logits.get().is_none() {
                self.round_logits = OnceLock::from(self.target.verify_logits(round.used - 1)?);
            }
        }
        Ok(())
    }

    /// # Panics
    /// If the copy from the device fails, which means that the device is lost.
    fn logits(&self) -> &[f32] {
        match &self.round {
            Some(round) => self.round_logits.get_or_init(|| {
                self.target
                    .verify_logits(round.used - 1)
                    .expect("NemoChonk logits copy failed")
            }),
            None => self.target.logits(),
        }
    }

    fn logits_mut(&mut self) -> Option<&mut [f32]> {
        self.logits();
        match &self.round {
            Some(_) => self.round_logits.get_mut().map(Vec::as_mut_slice),
            None => Some(self.target.logits_mut()),
        }
    }
}

/// The checkpointed state of the target and the drafter. The drafter's planes come last, as in
/// [`NemoChonkKvLayout`]; its cache has one row less than the target's, so the last row saved is
/// a placeholder. Without the drafter, which may be with another lane, its planes read as zeros and
/// what is written to them is dropped.
struct EngineState<'a> {
    target: &'a mut NemoChonkCudaEngine,
    drafter: Option<&'a mut NemoChonkMtpDrafter>,
    layout: &'a NemoChonkKvLayout,
    fingerprint: [u8; 32],
    /// Set once rows that are not all zeros are written to the drafter's planes.
    restored_mtp_rows: &'a mut bool,
}

impl EngineState<'_> {
    /// Makes the drafter's planes readable for all `tokens` the target holds.
    fn prepare_save(&mut self, tokens: usize) -> Result<(), String> {
        match &mut self.drafter {
            Some(drafter) => drafter.prepare_save(tokens),
            None => Ok(()),
        }
    }

    /// Which of the drafter's planes `plane` is, if it is one.
    fn drafter_plane(&self, plane: usize) -> Option<usize> {
        let plane = plane.checked_sub(2 * self.layout.num_dsa)?;
        self.layout.include_mtp.then_some(plane)
    }
}

impl NemoChonkStateDevice for EngineState<'_> {
    fn layout(&self) -> &NemoChonkKvLayout {
        self.layout
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    fn commit_through(&mut self, token_count: usize) -> Result<(), String> {
        if let Some(drafter) = &mut self.drafter {
            drafter.map_rows(token_count)?;
        }
        self.target.commit_through(token_count)
    }

    fn mapped_tokens(&self) -> usize {
        let target = self.target.mapped_tokens();
        let drafter = self.drafter.as_ref().map(|d| d.mapped_rows());
        drafter.map_or(target, |rows| rows.min(target))
    }

    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        match (self.drafter_plane(plane), &self.drafter) {
            (Some(plane), Some(drafter)) => drafter.read_plane(plane, (start_token, tokens), dst),
            (Some(_), None) => {
                dst.fill(0);
                Ok(())
            }
            (None, _) => self.target.read_plane(plane, start_token, tokens, dst),
        }
    }

    fn write_plane(
        &mut self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        src: &[u8],
    ) -> Result<(), String> {
        match (self.drafter_plane(plane), &mut self.drafter) {
            (Some(plane), Some(drafter)) => {
                *self.restored_mtp_rows |= src.iter().any(|&b| b != 0);
                drafter.write_plane(plane, (start_token, tokens), src)
            }
            (Some(_), None) => Ok(()),
            (None, _) => self.target.write_plane(plane, start_token, tokens, src),
        }
    }

    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String> {
        self.target.snapshot_gdp()
    }

    fn restore_gdp(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String> {
        self.target.restore_gdp(snap)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::nemochonk_cuda::tests::realdims_dir;
    use crate::nemochonk_cuda::MAX_VERIFY_ROWS;
    use crate::prefix_cache::ssd_cache::v2_store::V2StoreConfig;

    /// The tokenizer of a synthetic checkpoint. The generator names the fields of the special
    /// tokens, and counts the vocabulary, differently from the published `tekken.json`.
    pub(crate) fn synth_tokenizer(dir: &Path) -> TekkenTokenizer {
        let mut file = crate::nemochonk_cuda::read_json(&dir.join("tekken.json")).unwrap();
        for special in file["special_tokens"].as_array_mut().unwrap() {
            let special = special.as_object_mut().unwrap();
            for (from, to) in [("id", "rank"), ("token", "token_str")] {
                if let Some(value) = special.remove(from) {
                    special.insert(to.into(), value);
                }
            }
        }
        let specials = file["special_tokens"].as_array().unwrap().len();
        let regular = file["vocab"].as_array().unwrap().len();
        file["config"]["num_vocab_tokens"] = (specials + regular).into();
        TekkenTokenizer::from_json(&file.to_string()).unwrap()
    }

    /// Only the proposals are cooled, and only for unseeded sampling.
    #[test]
    fn nemochonk_mtp_proposals_cool_but_the_target_does_not() {
        use crate::sampling::{draft_temp_scale_test_lock, DraftTempScaleEnvGuard};
        let _lock = draft_temp_scale_test_lock();
        let history = TokenHistory::default();
        let proposal = |params: &SamplingParams| {
            let before = params.temperature;
            let mut rng = Rng::from_seed(Some(1));
            let with = DraftSampling {
                params,
                history: &history,
                rng: &mut rng,
            };
            let cooled = with.proposal_params();
            assert_eq!(with.params.temperature, before, "the target was cooled");
            assert_eq!((cooled.top_p, cooled.top_k), (params.top_p, params.top_k));
            assert_eq!((cooled.min_p, cooled.seed), (params.min_p, params.seed));
            cooled.temperature
        };
        let params = |temperature, seed| SamplingParams {
            temperature,
            seed,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.05,
            ..Default::default()
        };
        let _env = DraftTempScaleEnvGuard::set(None);
        assert!((proposal(&params(0.8, None)) - 0.8 * 0.85).abs() < 1e-6);
        assert_eq!(proposal(&params(0.8, Some(7))), 0.8);
        assert_eq!(proposal(&params(0.0, None)), 0.0);
        assert_eq!(proposal(&params(0.0, Some(7))), 0.0);
        let _env = DraftTempScaleEnvGuard::set(Some("0.5"));
        assert!((proposal(&params(0.8, None)) - 0.4).abs() < 1e-6);
        assert_eq!(proposal(&params(0.0, None)), 0.0);
    }

    #[test]
    fn nemochonk_shared_rows_stay_bit_exact() {
        // One lane has verify passes of its own, and without the drafter nobody drafts.
        assert_eq!(planned_shared_rows(1, 3), 0);
        assert_eq!(planned_shared_rows(4, 0), 0);
        assert_eq!(planned_shared_rows(2, 1), 4);
        for lanes in 2..=4 {
            for depth in 1..=MAX_DRAFT_DEPTH {
                let rows = planned_shared_rows(lanes, depth);
                // Each lane can draft, whatever the others do.
                assert!(rows >= 2 * lanes, "{lanes} lanes, depth {depth}");
                assert!(rows <= EXACT_VERIFY_ROWS.min(MAX_VERIFY_ROWS));
            }
        }
    }

    /// The tokens of a round with two sampled drafts follow the target's distribution, after any
    /// prefix of them: the first is distributed as row 0, and the second, if the first draft was
    /// taken, as row 1.
    #[test]
    fn nemochonk_shared_rows_sample_the_target() {
        const RUNS: usize = 60_000;
        let sampling = SamplingParams {
            temperature: 1.0,
            ..Default::default()
        };
        let rows = [
            vec![1.0f32, 0.2, -0.5, 0.4],
            vec![-1.0, 0.9, 0.3, 0.0],
            vec![0.0; 4],
        ];
        let want = rows.each_ref().map(|logits| {
            let p = sampling.probs(logits, 4, &TokenHistory::default(), &[]);
            p.into_iter().map(f64::from).collect::<Vec<_>>()
        });
        // The drafter prefers what the target does not.
        let proposals = [
            vec![(2u32, 0.5f32), (0, 0.3), (1, 0.2)],
            vec![(3, 0.6), (1, 0.4)],
        ];
        let verified = VerifiedRows::Full(rows.to_vec());
        let mut rng = Rng::from_seed(Some(11));
        let mut scratch = SamplingScratch::default();
        let (mut first, mut second, mut taken) = ([0usize; 4], [0usize; 4], 0);
        for _ in 0..RUNS {
            let mut draw = |q: &[(u32, f32)]| {
                let mut left = rng.next_f32();
                let drawn = q.iter().find(|e| {
                    left -= e.1;
                    left < 0.0
                });
                drawn.unwrap_or(&q[0]).0
            };
            let drafts = proposals.each_ref().map(|q| draw(q));
            let drafted = Drafted {
                tokens: vec![3, drafts[0], drafts[1]],
                source: DraftSource::Mtp,
                proposals: proposals.to_vec(),
            };
            let (mut out, mut history) = (Vec::new(), TokenHistory::default());
            let (used, accepted) = sample_rows(
                &drafted,
                &verified,
                (&sampling, 4),
                (&mut history, &mut rng, &mut scratch),
                &mut |_| Err("no row overflows".into()),
                &mut |token| {
                    out.push(token);
                    true
                },
            )
            .unwrap();
            // The anchor and every draft that was taken are consumed.
            assert_eq!(used, out.len());
            assert!(out[..accepted] == drafts[..accepted] && used == accepted + 1);
            first[out[0] as usize] += 1;
            if accepted > 0 {
                taken += 1;
                second[out[1] as usize] += 1;
            }
        }
        for (counts, runs, want) in [(first, RUNS, &want[0]), (second, taken, &want[1])] {
            for (&count, &want) in counts.iter().zip(want) {
                let (got, sigma) = (
                    count as f64 / runs as f64,
                    (want * (1.0 - want) / runs as f64).sqrt(),
                );
                assert!((got - want).abs() < 5.0 * sigma, "{got} for {want}");
            }
        }
    }

    #[test]
    fn nemochonk_round_answers_only_the_predicted_tokens() {
        // The target agrees with 6 and 7, then wants 9 instead of 8.
        let mut round = Round::new(5, &[6, 7, 8], vec![6, 7, 9, 1]);
        assert_eq!(round.tokens, [5, 6, 7]);
        assert_eq!((round.next[0], round.used), (6, 1));
        assert_eq!(round.advance(6), Some(7));
        assert_eq!(round.advance(7), Some(9));
        // The target's own token is not verified yet.
        assert_eq!(round.advance(9), None);
        assert_eq!(round.used, 3);
    }

    #[test]
    fn nemochonk_round_keeps_what_was_consumed_when_the_caller_diverges() {
        let mut round = Round::new(5, &[6, 7], vec![6, 7, 8]);
        assert_eq!(round.advance(6), Some(7));
        assert_eq!(round.advance(4), None);
        assert_eq!(&round.tokens[..round.used], [5, 6]);
    }

    /// What a lane emits is what it feeds, shifted by one: the anchor goes in, the last emitted
    /// token stays pending.
    #[test]
    fn nemochonk_round_emits_one_pending_token_and_stops_at_eos() {
        let emitted = |drafts: &[u32], greedy: &[u32]| {
            let fed = [&[5], drafts].concat();
            let (tokens, accepted) = emitted_by(Round::new(5, drafts, greedy.to_vec()));
            assert_eq!(fed[1..tokens.len()], tokens[..tokens.len() - 1]);
            (tokens, accepted)
        };
        assert_eq!(emitted(&[6, 7], &[6, 7, 8]), (vec![6, 7, 8], 2));
        assert_eq!(emitted(&[6, 7], &[6, 9, 8]), (vec![6, 9], 1));
        assert_eq!(emitted(&[6, 7], &[4, 9, 8]), (vec![4], 0));
        // `</s>` drafted and accepted, or the target's own; nothing follows it.
        let eos = EOS_TOKEN_ID;
        assert_eq!(emitted(&[6, eos, 7], &[6, eos, 7, 8]), (vec![6, eos], 2));
        assert_eq!(emitted(&[6, 7], &[6, eos, 8]), (vec![6, eos], 1));
    }

    #[test]
    fn nemochonk_mtp_stats_average_over_rounds() {
        let mut stats = NemoChonkMtpStats::default();
        assert_eq!(stats.mean_accepted_per_round(), 0.0);
        stats.record(3, 3);
        stats.record(3, 0);
        assert_eq!((stats.drafted_tokens, stats.accepted_tokens), (6, 3));
        assert_eq!(stats.mean_accepted_per_round(), 1.5);
    }

    fn suffix_config(max_draft_len: usize) -> NemoChonkCoDrafterConfig {
        NemoChonkCoDrafterConfig {
            enabled: true,
            max_draft_len,
            ..Default::default()
        }
    }

    #[test]
    fn nemochonk_verify_rows_fit_the_longest_draft() {
        let off = NemoChonkCoDrafterConfig::default();
        assert!(NemoChonkEngineOptions::default().codrafter.is_none());
        assert_eq!(planned_verify_rows(0, None, 0), 0);
        assert_eq!(planned_verify_rows(0, Some(&off), 0), 0);
        for depth in 1..=MAX_DRAFT_DEPTH {
            assert_eq!(planned_verify_rows(depth, None, 0), depth + 1);
            assert_eq!(planned_verify_rows(depth, Some(&off), 0), depth + 1);
        }
        assert_eq!(planned_verify_rows(0, Some(&suffix_config(2)), 0), 3);
        assert_eq!(planned_verify_rows(3, Some(&suffix_config(2)), 0), 4);
        assert_eq!(planned_verify_rows(3, Some(&suffix_config(5)), 0), 6);
        // Suffix drafts stay on the kernels that equal decoding, whatever their length.
        for long in [MAX_DRAFT_DEPTH, 16, usize::MAX] {
            let rows = planned_verify_rows(3, Some(&suffix_config(long)), 0);
            assert_eq!(rows, EXACT_VERIFY_ROWS);
        }
        // DFlash-2 with 7 and with 15 drafts, alone and with the others.
        for block in [8, 16] {
            assert_eq!(planned_verify_rows(0, None, block), block);
            let rows = planned_verify_rows(3, Some(&suffix_config(usize::MAX)), block);
            assert_eq!(rows, block);
        }
        assert_eq!(planned_verify_rows(3, None, 2), 4);
        const { assert!(MAX_VERIFY_ROWS == 16) };
    }

    #[test]
    fn nemochonk_dflash2_drafts_only_from_a_complete_context() {
        let window = 100;
        let mut context = SyncedContext::default();
        assert!(!context.covers(0, window));
        context.extend(0, 5);
        context.extend(5, 1);
        assert!(context.covers(6, window) && !context.covers(5, window));
        context.extend(6, 200);
        assert!(context.covers(206, window));
        // A restore to 206 tokens leaves it nothing until the window has filled again.
        context = SyncedContext::default();
        assert!(!context.covers(206, window));
        context.extend(206, 99);
        assert!(!context.covers(305, window));
        context.extend(305, 1);
        assert!(context.covers(306, window));
        // Neither does a gap.
        context.extend(400, 10);
        assert!(!context.covers(410, window));
        // What there is can be kept for a rewind, but only right where it ends.
        assert!(context.ends_at(410) && !context.ends_at(409));
        assert!(!SyncedContext::default().ends_at(0));
    }

    /// Whatever drafts are sampled from, the outcome follows the target.
    #[test]
    fn nemochonk_sampled_drafts_follow_the_target() {
        const RUNS: usize = 200_000;
        let p = [0.5f32, 0.0, 0.2, 0.3];
        let sparse: Vec<(u32, f32)> = (0..).zip(p).filter(|e| e.1 > 0.0).collect();
        let entries = &sparse[..];
        for p_form in [TargetProbs::Dense(&p), TargetProbs::Sparse { n: 4, entries }] {
            for q in [
                &[(0, 0.5f32), (1, 0.25), (3, 0.25)][..],
                &[(3, 0.9), (2, 0.1)],
                &[(1, 1.0)],
                &[(0, 0.5), (2, 0.2), (3, 0.3)],
            ] {
                let mut rng = Rng::from_seed(Some(5));
                let mut counts = [0u32; 4];
                for _ in 0..RUNS {
                    let (mut left, mut draft) = (rng.next_f32(), q[0].0);
                    for &(token, prob) in q {
                        draft = token;
                        if left < prob {
                            break;
                        }
                        left -= prob;
                    }
                    counts[verify_sampled(p_form, draft, q, &mut rng) as usize] += 1;
                }
                for (count, want) in counts.iter().zip(p) {
                    let got = *count as f32 / RUNS as f32;
                    assert!((got - want).abs() < 0.006, "{q:?}: {got} for {want}");
                }
            }
        }
    }

    /// A draft that the target rules out never comes through, also if a sparse `p` does not list
    /// it, if it is past the vocabulary, or if nothing else was proposed.
    /// What the device reports for `rule`, by its definition.
    fn survivors(logits: &[f32], rule: SurvivorRule) -> Vec<(u32, f32)> {
        let mut all: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).collect();
        match rule {
            SurvivorRule::TopK(k) => {
                let rank = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v + 0.0 };
                all.iter_mut().for_each(|e| e.1 = rank(e.1));
                all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                all.truncate(k);
                all.sort_by_key(|e| e.0);
            }
            SurvivorRule::Near(span) => {
                let finite = logits.iter().copied().filter(|v| v.is_finite());
                let max = finite.fold(f32::NEG_INFINITY, f32::max);
                all.retain(|e| e.1 > f32::NEG_INFINITY && max - e.1 <= span);
            }
        }
        all
    }

    /// Compares [`survivor_probs`] with the distribution over the whole row: bit for bit after a
    /// top-k, and else within rounding.
    fn check_survivor_probs(
        params: &SamplingParams,
        logits: &[f32],
        survivors: &[(u32, f32)],
        label: &str,
    ) {
        let (mut scratch, mut entries) = (SamplingScratch::default(), Vec::new());
        let n = logits.len();
        let got = survivor_probs(params, n, survivors, &mut scratch, &mut entries);
        let TargetProbs::Sparse { n: len, entries } = got else {
            panic!("dense");
        };
        assert_eq!(len, n);
        assert!(entries.is_sorted_by(|a, b| a.0 < b.0), "{label}");
        let want = params.probs(logits, n, &TokenHistory::default(), &[]);
        let exact = matches!(survivor_rule(params), Some(SurvivorRule::TopK(_)));
        for (token, want) in (0..).zip(want) {
            let got = got.prob(token);
            // The whole row adds up hundreds of ties in FP32.
            let close = (got - want).abs() <= 2e-5 * want && (got > 0.0) == (want > 0.0);
            let equal = if exact { got == want } else { close };
            assert!(equal, "{label}: {params:?}, token {token}: {got} for {want}");
        }
    }

    /// Parameters for which verify rows need only their survivors.
    fn sparse_params() -> Vec<SamplingParams> {
        let params = |temperature, min_p, top_k, top_p| SamplingParams {
            temperature,
            min_p,
            top_k,
            top_p,
            ..Default::default()
        };
        vec![
            params(1.0, 0.005, 0, 1.0),
            params(0.6, 0.05, 0, 0.9),
            params(1.3, 1.0, 0, 1.0),
            params(1.0, 0.02, 100, 0.95),
            params(1.0, 0.0, 1, 1.0),
            params(0.8, 0.0, 40, 0.9),
            params(1.0, 0.01, 20, 1.0),
            params(1.5, 0.0, 64, 0.0),
        ]
    }

    #[test]
    fn nemochonk_survivors_have_the_distribution_of_the_row() {
        let mut rng = Rng::from_seed(Some(5));
        for steps in [1 << 20, 60, 2] {
            for case in 0..20 {
                let mut logits: Vec<f32> = (0..1000)
                    .map(|_| 30.0 * (rng.next_u64() % steps) as f32 / steps as f32 - 12.0)
                    .collect();
                match case % 4 {
                    1 => logits.iter_mut().step_by(3).for_each(|v| *v = f32::NAN),
                    2 => logits.iter_mut().step_by(2).for_each(|v| *v = f32::NEG_INFINITY),
                    3 => logits[500..].fill(f32::NEG_INFINITY),
                    _ => {}
                }
                for params in sparse_params() {
                    let found = survivors(&logits, survivor_rule(&params).unwrap());
                    check_survivor_probs(&params, &logits, &found, &format!("{steps} {case}"));
                }
            }
        }
        // Nothing to choose from is token 0, as over the whole row.
        for params in sparse_params() {
            for logits in [[f32::NEG_INFINITY; 9], [f32::NAN; 9]] {
                let found = survivors(&logits, survivor_rule(&params).unwrap());
                check_survivor_probs(&params, &logits, &found, "nothing");
            }
        }
    }

    #[test]
    fn nemochonk_survivor_rules_are_for_sampling_without_penalties() {
        assert_eq!(survivor_rule(&SamplingParams::default()), None);
        let base = SamplingParams {
            temperature: 1.0,
            min_p: 0.005,
            ..Default::default()
        };
        let Some(SurvivorRule::Near(span)) = survivor_rule(&base) else {
            panic!("min_p");
        };
        let exact = -(0.005f32.ln());
        assert!(span > exact && span < exact + 1e-3, "{span}");
        for (set, want) in [
            ((|p| p.top_k = 64) as fn(&mut SamplingParams), true),
            (|p| p.top_k = 65, true),
            (|p| p.min_p = 0.0, false),
            (|p| (p.min_p, p.top_k) = (0.0, 64), true),
            (|p| (p.min_p, p.top_k) = (0.0, 65), false),
            (|p| p.min_p = 1.5, false),
            (|p| p.min_p = f32::NAN, false),
            (|p| p.temperature = f32::INFINITY, false),
            (|p| p.temperature = 0.0, false),
            (|p| p.presence_penalty = 0.1, false),
            (|p| p.repetition_penalty = 1.1, false),
        ] {
            let mut params = base.clone();
            set(&mut params);
            assert_eq!(survivor_rule(&params).is_some(), want, "{params:?}");
        }
    }

    #[test]
    fn nemochonk_impossible_drafts_are_rejected() {
        let dense = [0.0f32, 0.25, 0.0, 0.75];
        let entries = &[(1, 0.25f32), (3, 0.75)][..];
        let mut rng = Rng::from_seed(Some(6));
        for p in [
            TargetProbs::Dense(&dense),
            TargetProbs::Sparse { n: 4, entries },
        ] {
            for (draft, q) in [
                (2, &[(2, 1.0f32)][..]),
                (0, &[(0, 0.5), (2, 0.5)]),
                (9, &[(9, 0.9), (3, 0.1)]),
                (2, &[(3, 0.75), (2, 0.25)]),
            ] {
                for _ in 0..2000 {
                    let token = verify_sampled(p, draft, q, &mut rng);
                    assert!(p.prob(token) > 0.0, "{draft} from {q:?} gave {token}");
                }
            }
            // `q` covers all of 3's mass, so only 1 can follow a rejection.
            let q = [(3, 0.75), (2, 0.25)];
            assert_eq!(verify_sampled(p, 2, &q, &mut rng), 1);
            // Certain on both sides, and equal distributions.
            for _ in 0..2000 {
                assert_eq!(verify_sampled(p, 3, &[(3, 0.75), (1, 0.25)], &mut rng), 3);
            }
        }
        let one = TargetProbs::Sparse {
            n: 4,
            entries: &[(3, 1.0)],
        };
        for _ in 0..2000 {
            assert_eq!(verify_sampled(one, 3, &[(3, 1.0)], &mut rng), 3);
            assert_eq!(verify_sampled(one, 1, &[(1, 1.0)], &mut rng), 3);
        }
    }

    #[test]
    fn nemochonk_suffix_drafts_start_with_the_anchor_once() {
        let prefix: Vec<u32> = (0..30).chain(0..5).collect();
        let mut codrafter = NemoChonkCoDrafter::new(suffix_config(7));
        codrafter.observe_tokens(&prefix);
        let mut draft = |prefix: &[u32], anchor, most, vocab| {
            suffix_draft(&mut codrafter, prefix, anchor, most, vocab)
        };
        assert_eq!(draft(&prefix, 5, 3, 512), Some(vec![5, 6, 7, 8]));
        assert_eq!(draft(&prefix, 5, 0, 512), None);
        // The anchor counts for the match: 4 was never followed by 9.
        assert_eq!(draft(&prefix, 9, 3, 512), None);
        // Tokens the target does not know end the draft.
        assert_eq!(draft(&prefix, 5, 3, 8), Some(vec![5, 6, 7]));
        assert_eq!(draft(&prefix, 5, 3, 6), None);
        // Contexts shorter than the query window, and none at all.
        assert_eq!(draft(&[0, 1], 2, 2, 512), Some(vec![2, 3, 4]));
        assert_eq!(draft(&[], 2, 2, 512), None);
    }

    /// A stand-in for the target: mostly periodic, so that drafts hit, but broken up by a
    /// dependence on the position, so that they also miss.
    fn toy_logits(history: &[u32]) -> Vec<f32> {
        let (n, last) = (history.len(), history[history.len() - 1]);
        let mut logits = vec![0.0; 8];
        logits[((last + 1) % 6) as usize] = 2.0;
        if n % 11 == 0 {
            logits[7] = 3.0;
        }
        logits
    }

    /// The co-drafted round loop of the engine on [`toy_logits`]. `verify` consumes the rows
    /// after the anchor and the drafts, given the tokens before, and returns what follows them.
    fn codrafted(
        prompt: &[u32],
        outputs: usize,
        mut verify: impl FnMut(&[u32], &[u32], Vec<Vec<f32>>) -> Vec<u32>,
    ) -> (Vec<u32>, NemoChonkCoDrafterStats) {
        let mut codrafter = NemoChonkCoDrafter::new(suffix_config(7));
        let (&anchor, prefix) = prompt.split_last().unwrap();
        let (mut anchor, mut prefix) = (anchor, prefix.to_vec());
        codrafter.observe_tokens(&prefix);
        let end = prompt.len() + outputs;
        while prefix.len() + 1 < end {
            let most = (end - prefix.len() - 2).min(EXACT_VERIFY_ROWS - 1);
            let tokens = suffix_draft(&mut codrafter, &prefix, anchor, most, 8);
            let tokens = tokens.unwrap_or_else(|| vec![anchor]);
            let rows = (1..=tokens.len())
                .map(|n| toy_logits(&[&prefix, &tokens[..n]].concat()))
                .collect();
            let next = verify(&prefix, &tokens, rows);
            assert_eq!(next[..next.len() - 1], tokens[1..next.len()]);
            codrafter.record_accepted(next.len() - 1);
            prefix.extend(&tokens[..next.len()]);
            codrafter.observe_tokens(&tokens[..next.len()]);
            anchor = next[next.len() - 1];
        }
        prefix.push(anchor);
        (prefix, codrafter.stats())
    }

    fn argmax(logits: &[f32]) -> u32 {
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        best.unwrap() as u32
    }

    #[test]
    fn nemochonk_codrafted_greedy_rounds_equal_plain_decoding() {
        let mut want = vec![0, 1, 2];
        while want.len() < 203 {
            want.push(argmax(&toy_logits(&want)));
        }
        let (got, stats) = codrafted(&want[..3], 200, |_, tokens, rows| {
            let greedy = rows.iter().map(|row| argmax(row)).collect();
            Round::new(tokens[0], &tokens[1..], greedy).next
        });
        assert_eq!(got, want);
        assert!(stats.accepted_tokens > 0, "{stats:?}");
        assert!(stats.accepted_tokens < stats.drafted_tokens, "{stats:?}");
    }

    /// Two sampled tokens, the first of which the co-drafter drafts, have the target's joint
    /// distribution.
    #[test]
    fn nemochonk_codrafted_samples_follow_the_target() {
        const RUNS: usize = 100_000;
        let sampling = SamplingParams {
            temperature: 1.0,
            ..Default::default()
        };
        let prompt = [0, 1, 2, 3, 4, 5, 0, 1, 2];
        let mut scratch = SamplingScratch::default();
        let mut rng = Rng::from_seed(Some(11));
        let mut counts = [[0usize; 8]; 8];
        let mut accepted = 0;
        for _ in 0..RUNS {
            let (got, stats) = codrafted(&prompt, 2, |prefix, tokens, rows| {
                let history = sampling.history(prefix);
                let mut next = Vec::new();
                for (i, row) in rows.iter().enumerate() {
                    let draft = tokens.get(i + 1).copied();
                    let probs = scratch.target_probs(&sampling, row, 8, &history, &[]);
                    next.push(verify_row(probs, draft, &mut rng));
                    if draft != Some(next[i]) {
                        break;
                    }
                }
                next
            });
            counts[got[9] as usize][got[10] as usize] += 1;
            accepted += stats.accepted_tokens;
        }
        assert!(accepted > 0);
        let softmax = |history: &[u32]| {
            let exp: Vec<f64> = toy_logits(history)
                .iter()
                .map(|&l| f64::from(l).exp())
                .collect();
            let sum: f64 = exp.iter().sum();
            exp.iter().map(|e| e / sum).collect::<Vec<_>>()
        };
        let first = softmax(&prompt);
        for (a, row) in counts.iter().enumerate() {
            let second = softmax(&[&prompt[..], &[a as u32]].concat());
            for (b, &count) in row.iter().enumerate() {
                let p = first[a] * second[b];
                let sigma = (p * (1.0 - p) / RUNS as f64).sqrt();
                let got = count as f64 / RUNS as f64;
                assert!((got - p).abs() < 5.0 * sigma, "{a} {b}: {got} for {p}");
            }
        }
    }

    /// Everything `load` reads on the host, and the checkpoint layout against the caches'.
    #[test]
    #[ignore = "requires the synthetic checkpoint"]
    fn nemochonk_engine_host_side_loads_realdims() {
        use crate::nemochonk_cuda::{read_json, Config};
        let dir = realdims_dir();
        let config = NemoChonkConfig::from_dir(&dir).unwrap();
        let tokenizer = synth_tokenizer(&dir);
        assert_eq!(tokenizer.vocab_size(), config.vocab_size);
        assert_ne!(
            checkpoint_fingerprint(&config, false, false, false, true),
            checkpoint_fingerprint(&config, false, false, false, false)
        );
        let params = read_json(&dir.join("params.json")).unwrap();
        let [kv, index] = Config::parse(&params).unwrap().cache_row_bytes();
        let [mtp_kv, mtp_index] = Config::parse_mtp(&params).unwrap().0.cache_row_bytes();
        let layout = NemoChonkKvLayout::from_config(&config, 1024, true).unwrap();
        let mut rows = [vec![kv; layout.num_dsa], vec![index; layout.num_dsa]].concat();
        rows.extend([mtp_kv, mtp_index]);
        assert_eq!(layout.plane_row_bytes(), rows);
    }

    // --- GPU ---

    fn load(load_mtp: bool, prefix_cache_bytes: usize) -> NemoChonkEngine {
        let use_cuda_graph = NemoChonkCudaOptions::default().use_cuda_graph;
        load_with(load_mtp, prefix_cache_bytes, use_cuda_graph)
    }

    fn load_with(
        load_mtp: bool,
        prefix_cache_bytes: usize,
        use_cuda_graph: bool,
    ) -> NemoChonkEngine {
        let opts = NemoChonkEngineOptions {
            cuda: NemoChonkCudaOptions {
                max_seq_len: 1024,
                use_cuda_graph,
                ..Default::default()
            },
            load_mtp,
            prefix_cache_bytes,
            ..Default::default()
        };
        let dir = realdims_dir();
        NemoChonkEngine::load_with_tokenizer(&dir, synth_tokenizer(&dir), opts).unwrap()
    }

    fn prompt(n: u32) -> Vec<u32> {
        (0..n).map(|i| (i * 41 + 7) % 512).collect()
    }

    fn generate(
        engine: &mut NemoChonkEngine,
        prompt: &[u32],
        sampling: &SamplingParams,
    ) -> Vec<u32> {
        let out = engine.generate_speculative(prompt, 48, sampling, &mut |_| true);
        out.unwrap().token_ids
    }

    /// Each test prompt extends the shorter ones. Continuing from one of those cuts the first
    /// prefill where that of a repeated prompt is not cut, which rounds differently.
    fn forget_last_prompt<const N: usize>(engines: [&mut NemoChonkEngine; N]) {
        for engine in engines {
            engine.reset_caches().unwrap();
        }
    }

    /// Greedy, and sampled where only one token is possible, with drafts of every kind: the
    /// drafter's own, and single-token shortlists that the target does choose now and then.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_speculation_is_lossless_realdims() {
        let (mut plain, mut mtp) = (load(false, 0), load(true, 0));
        let greedy = SamplingParams::default();
        let penalized = SamplingParams {
            repetition_penalty: 1.3,
            ..Default::default()
        };
        let top1 = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            seed: Some(3),
            ..Default::default()
        };
        for n in [1, 7, 60, 530] {
            let prompt = prompt(n);
            forget_last_prompt([&mut plain, &mut mtp]);
            let want = generate(&mut plain, &prompt, &greedy);
            let want_penalized = generate(&mut plain, &prompt, &penalized);
            let mut shortlists = vec![None];
            shortlists.extend(want.iter().take(4).map(|&t| Some([t])));
            for ids in shortlists {
                mtp.set_shortlist(ids.as_ref().map(|ids| &ids[..])).unwrap();
                assert_eq!(generate(&mut mtp, &prompt, &greedy), want, "{n} {ids:?}");
                assert_eq!(
                    generate(&mut mtp, &prompt, &top1),
                    want,
                    "{n} {ids:?} top-1"
                );
                let got = generate(&mut mtp, &prompt, &penalized);
                assert_eq!(got, want_penalized, "{n} {ids:?} penalized");
            }
        }
        let stats = mtp.mtp_stats();
        eprintln!(
            "{stats:?}, {:.3} accepted per round",
            stats.mean_accepted_per_round()
        );
        assert!(stats.accepted_tokens > 0, "no draft was ever accepted");
    }

    /// The co-drafter changes no token, alone or before the MTP drafter, which stays in step.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_codrafter_is_lossless_realdims() {
        let mut plain = load(false, 0);
        let greedy = SamplingParams::default();
        let top1 = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            seed: Some(3),
            ..Default::default()
        };
        for load_mtp in [false, true] {
            let opts = NemoChonkEngineOptions {
                cuda: NemoChonkCudaOptions {
                    max_seq_len: 1024,
                    ..Default::default()
                },
                load_mtp,
                codrafter: Some(suffix_config(7)),
                ..Default::default()
            };
            let dir = realdims_dir();
            let tokenizer = synth_tokenizer(&dir);
            let mut engine = NemoChonkEngine::load_with_tokenizer(&dir, tokenizer, opts).unwrap();
            assert_eq!(engine.has_mtp(), load_mtp);
            for n in [1, 7, 60, 530, 1000] {
                let prompt = prompt(n);
                engine.set_workspace_suffix_index(None);
                forget_last_prompt([&mut plain, &mut engine]);
                let want = generate(&mut plain, &prompt, &greedy);
                assert_eq!(generate(&mut engine, &prompt, &greedy), want, "{n}");
                // An index of the answer itself, which makes drafts that are accepted.
                let text = [&prompt[..], &want].concat();
                let index = Arc::new(WorkspaceSuffixIndex::build(&[text]));
                engine.set_workspace_suffix_index(Some(index));
                for sampling in [&greedy, &top1] {
                    assert_eq!(generate(&mut engine, &prompt, sampling), want, "{n}");
                }
            }
            let stats = engine.codrafter_stats();
            eprintln!("mtp={load_mtp}: {stats:?}, {:?}", engine.mtp_stats());
            assert!(stats.accepted_tokens > 0, "no draft was ever accepted");
            assert!(load_mtp || engine.mtp_stats().rounds == 0);
        }
    }

    /// Drafting with the Q4 head changes no token, with and without captured graphs, and also
    /// right after another head was in use.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_q4_draft_head_is_lossless_realdims() {
        let mut plain = load(false, 0);
        assert!(plain.set_q4_draft_head(true).is_err());
        assert!(!plain.has_q4_draft_head());
        let greedy = SamplingParams::default();
        let prompts = [1, 7, 60, 530].map(prompt);
        let want = prompts.each_ref().map(|prompt| {
            forget_last_prompt([&mut plain]);
            generate(&mut plain, prompt, &greedy)
        });
        for use_cuda_graph in [false, true] {
            let mut mtp = load_with(true, 0, use_cuda_graph);
            let mut q4_rounds = 0;
            for (prompt, want) in prompts.iter().zip(&want) {
                let label = format!("graph={use_cuda_graph}, {} prompt tokens", prompt.len());
                forget_last_prompt([&mut mtp]);
                mtp.set_q4_draft_head(true).unwrap();
                assert!(mtp.has_q4_draft_head() && mtp.shortlist.is_none());
                let before = mtp.mtp_stats().rounds;
                assert_eq!(&generate(&mut mtp, prompt, &greedy), want, "{label}: Q4");
                q4_rounds += mtp.mtp_stats().rounds - before;

                mtp.set_shortlist(Some(&want[..1])).unwrap();
                assert!(!mtp.has_q4_draft_head() && mtp.shortlist.is_some());
                let got = generate(&mut mtp, prompt, &greedy);
                assert_eq!(&got, want, "{label}: shortlist");

                mtp.set_q4_draft_head(true).unwrap();
                assert_eq!(
                    &generate(&mut mtp, prompt, &greedy),
                    want,
                    "{label}: Q4 again"
                );

                mtp.set_q4_draft_head(false).unwrap();
                assert!(!mtp.has_q4_draft_head() && mtp.shortlist.is_none());
                assert_eq!(&generate(&mut mtp, prompt, &greedy), want, "{label}: BF16");
            }
            eprintln!("graph={use_cuda_graph}: {:?}", mtp.mtp_stats());
            assert!(q4_rounds > 0, "graph={use_cuda_graph}: nothing was drafted");
        }
    }

    /// Sampled MTP drafts with the parameters of a live client, from the full and the Q4 head,
    /// with and without captured graphs: every token is one that plain sampling could choose, the
    /// state afterwards is that of decoding the same tokens, and graphs change nothing.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mtp_sampled_runs_and_is_lossless_realdims() {
        let mut plain = load(false, 0);
        let vocab = plain.vocab_size();
        let greedy = SamplingParams::default();
        let sampling = |seed| SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            seed: Some(seed),
            ..Default::default()
        };
        let top1 = SamplingParams {
            top_k: 1,
            ..sampling(3)
        };
        let mut runs: [Vec<Vec<u32>>; 2] = Default::default();
        for use_cuda_graph in [false, true] {
            let mut mtp = load_with(true, 0, use_cuda_graph);
            for q4 in [false, true, false] {
                mtp.set_q4_draft_head(q4).unwrap();
                let before = mtp.mtp_stats();
                for n in [1, 7, 60, 530] {
                    let prompt = prompt(n);
                    let label = format!("graph={use_cuda_graph} q4={q4} n={n}");
                    let sampling = sampling(u64::from(n));

                    forget_last_prompt([&mut plain, &mut mtp]);
                    let out = generate(&mut mtp, &prompt, &sampling);
                    assert!(
                        out.len() == 48 || out.last() == Some(&EOS_TOKEN_ID),
                        "{label}"
                    );
                    let (&last, fed) = out.split_last().unwrap();
                    let consumed = [&prompt[..], fed].concat();
                    assert_eq!(mtp.prefix, consumed, "{label}");
                    assert_eq!(mtp.pos(), consumed.len(), "{label}");
                    assert_eq!(mtp.target.pos(), consumed.len(), "{label}");
                    let drafter = mtp.drafter.as_ref().unwrap();
                    assert_eq!(drafter.pos(), consumed.len() - 1, "{label}");
                    assert_eq!(drafter.synced_pos(), consumed.len() - 1, "{label}");

                    plain.prefill(&prompt).unwrap();
                    let history = sampling.history(&prompt);
                    for (i, &token) in out.iter().enumerate() {
                        let p = sampling.probs(plain.logits(), vocab, &history, &[]);
                        assert!(p[token as usize] > 0.0, "{label}: token {i}");
                        plain.decode_step(token).unwrap();
                    }
                    mtp.decode_step(last).unwrap();
                    assert!(mtp.logits() == plain.logits(), "{label}: logits");
                    runs[usize::from(use_cuda_graph)].push(out);

                    // With one possible token, sampled drafts change nothing either.
                    forget_last_prompt([&mut plain, &mut mtp]);
                    let want = generate(&mut plain, &prompt, &greedy);
                    assert_eq!(generate(&mut mtp, &prompt, &top1), want, "{label}: top-1");
                    assert_eq!(
                        generate(&mut mtp, &prompt, &greedy),
                        want,
                        "{label}: greedy"
                    );

                    sampled_chain_checks(&mut mtp, &prompt, &sampling, &top1, &label);
                }
                let after = mtp.mtp_stats();
                eprintln!("graph={use_cuda_graph} q4={q4}: {before:?} to {after:?}");
                assert!(after.rounds > before.rounds, "nothing was drafted");
                assert!(
                    after.accepted_tokens > before.accepted_tokens,
                    "nothing was accepted"
                );
            }
        }
        assert_eq!(runs[0], runs[1], "graphs changed a sampled token");
    }

    /// One sampled chain after `prompt`: its proposals, its cache rows, and the same chain again
    /// after a rewind. With one possible token it is the greedy chain.
    fn sampled_chain_checks(
        engine: &mut NemoChonkEngine,
        prompt: &[u32],
        sampling: &SamplingParams,
        top1: &SamplingParams,
        label: &str,
    ) {
        engine.reset_caches().unwrap();
        let anchor = engine.prefill(prompt).unwrap();
        let synced = prompt.len() - 1;
        let mut chain = |params: Option<&SamplingParams>| {
            let mut rng = Rng::from_seed(Some(17));
            let history = params.map(|p| p.history(prompt)).unwrap_or_default();
            let with = params.map(|params| DraftSampling {
                params,
                history: &history,
                rng: &mut rng,
            });
            let drafted = engine.draft_tokens(anchor, Draft::Mtp(3), with).unwrap();
            assert_eq!(drafted.source, DraftSource::Mtp);
            assert_eq!((drafted.tokens.len(), drafted.tokens[0]), (4, anchor));
            let drafter = engine.drafter.as_mut().unwrap();
            assert_eq!(drafter.pos(), synced + 3, "{label}");
            drafter.rewind(synced).unwrap();
            assert_eq!((drafter.pos(), drafter.synced_pos()), (synced, synced));
            (drafted.tokens, drafted.proposals)
        };
        let (tokens, proposals) = chain(Some(sampling));
        assert_eq!(proposals.len(), 3, "{label}");
        for (draft, q) in tokens[1..].iter().zip(&proposals) {
            assert!((1..=16).contains(&q.len()), "{label}: {q:?}");
            assert!(
                q.iter().any(|e| e.0 == *draft && e.1 > 0.0),
                "{label}: {q:?}"
            );
            let sum: f32 = q.iter().map(|e| e.1).sum();
            assert!((sum - 1.0).abs() < 1e-5, "{label}: {q:?}");
        }
        let (greedy, none) = chain(None);
        assert!(none.is_empty());
        assert_eq!(chain(Some(top1)).0, greedy, "{label}");
        assert_eq!(chain(Some(sampling)), (tokens, proposals), "{label}: again");
    }

    /// The survivors of a verify pass give the distributions of its full rows, rows that overflow
    /// say so and keep their logits, and sampling draws the same tokens from either.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_sparse_verify_matches_full_logits_realdims() {
        let mut engine = load(true, 0);
        let vocab = engine.vocab_size();
        let flat = SamplingParams {
            temperature: 1e4,
            min_p: 0.001,
            ..Default::default()
        };
        assert!(vocab > 256, "nothing can overflow");
        for n in [5, 60] {
            engine.reset_caches().unwrap();
            engine.prefill(&prompt(n)).unwrap();
            for rows in 1..=engine.verify_rows {
                let tokens = prompt(rows as u32 + 9)[9..].to_vec();
                let full = engine.target.forward_verify_batch(&tokens).unwrap();
                engine.target.commit_verified(0).unwrap();
                for params in sparse_params().iter().chain([&flat]) {
                    let rule = survivor_rule(params).unwrap();
                    let SurvivorBuffers { scratch, out } = engine.survivors.as_ref().unwrap();
                    let target = &mut engine.target;
                    let got = target.forward_verify_sparse(&tokens, rule, (scratch, out));
                    let got = got.unwrap();
                    assert_eq!(got.len(), rows);
                    for (r, (got, logits)) in got.iter().zip(&full).enumerate() {
                        let label = format!("{n} prompt tokens, row {r} of {rows}");
                        assert!(target.verify_logits(r).unwrap() == *logits, "{label}");
                        let want = survivors(logits, rule);
                        assert_eq!(got.is_none(), want.len() > 256, "{label}: {params:?}");
                        if let Some(got) = got {
                            assert_eq!(*got, want, "{label}: {params:?}");
                            check_survivor_probs(params, logits, got, &label);
                        }
                        assert!(got.is_none() || !std::ptr::eq(params, &flat), "{label}");
                    }
                    target.commit_verified(0).unwrap();
                }
            }
        }

        for params in sparse_params().iter().chain([&flat]) {
            for seed in 1..4 {
                let params = SamplingParams {
                    seed: Some(seed),
                    ..params.clone()
                };
                forget_last_prompt([&mut engine]);
                let sparse = generate(&mut engine, &prompt(60), &params);
                let buffers = engine.survivors.take();
                forget_last_prompt([&mut engine]);
                assert_eq!(generate(&mut engine, &prompt(60), &params), sparse, "{params:?}");
                engine.survivors = buffers;
            }
        }
    }

    /// The logits and the position follow the consumed tokens, also in the middle of a round,
    /// and leaving a round for another token continues like plain decoding.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_can_leave_a_round_realdims() {
        let (mut plain, mut mtp) = (load(false, 0), load(true, 0));
        let prompt = prompt(12);
        for leave_after in 0..6 {
            for engine in [&mut plain, &mut mtp] {
                engine.reset_caches().unwrap();
            }
            let mut next = plain.prefill(&prompt).unwrap();
            assert_eq!(mtp.prefill(&prompt).unwrap(), next);
            for step in 0..12 {
                if step == leave_after {
                    next = (next + 1) % 512;
                }
                let want = plain.decode_step(next).unwrap();
                assert_eq!(mtp.greedy_step(next, 20).unwrap(), want);
                assert_eq!(mtp.pos(), plain.pos());
                mtp.sync_logits().unwrap();
                assert!(
                    mtp.logits() == plain.logits(),
                    "leave {leave_after}, step {step}"
                );
                next = want;
            }
        }
    }

    /// A `NEMOCHONK_DIR` target with the `BARE_DFLASH2_DIR` drafter generates what it does
    /// without, at 7 drafts exactly and at 15 up to near-ties. It is ready again after a host
    /// snapshot was restored.
    #[test]
    #[ignore = "requires GB10 GPU and the published NemoChonk and DFlash-2 checkpoints"]
    fn nemochonk_engine_dflash2_is_lossless() {
        let path = |name: &str| PathBuf::from(std::env::var_os(name).expect(name));
        let (dir, drafter) = (path("NEMOCHONK_DIR"), path("BARE_DFLASH2_DIR"));
        let load = |block: Option<usize>, fp8_trunk| {
            let opts = NemoChonkEngineOptions {
                cuda: NemoChonkCudaOptions {
                    max_seq_len: 4096,
                    fp8_trunk,
                    ..Default::default()
                },
                load_mtp: false,
                dflash2_dir: block.map(|_| drafter.clone()),
                dflash2_active_block_size: block,
                codrafter: block.map(|_| suffix_config(7)),
                prefix_cache_bytes: 1 << 30,
                ..Default::default()
            };
            NemoChonkEngine::load(&dir, opts).unwrap()
        };
        let texts = ["The capital of France is", "def fibonacci(n):\n    "];
        let greedy = SamplingParams::default();
        let top1 = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            seed: Some(3),
            ..Default::default()
        };
        for fp8_trunk in [false, true] {
            // One model fits the machine at a time.
            let mut plain = load(None, fp8_trunk);
            let prompts = texts.map(|t| plain.tokenizer().encode(t, true).unwrap());
            let want = prompts.each_ref().map(|p| generate(&mut plain, p, &greedy));
            drop(plain);
            for block in [8, 16] {
                let mut engine = load(Some(block), fp8_trunk);
                assert_eq!(engine.dflash2_draft_len(), block - 1);
                for (prompt, want) in prompts.iter().zip(&want) {
                    for sampling in [&greedy, &top1] {
                        let got = generate(&mut engine, prompt, sampling);
                        let same = got.iter().zip(want).take_while(|(a, b)| a == b).count();
                        eprintln!("fp8={fp8_trunk} block={block}: {same} of {} equal", want.len());
                        assert!(block > EXACT_VERIFY_ROWS || got == *want);
                    }
                }
                let stats = engine.dflash2_stats();
                eprintln!("{stats:?}, {:.3} per round", stats.mean_accepted_per_round());
                assert!(stats.accepted_tokens > 0, "no draft was ever accepted");

                engine.store_prefix().unwrap();
                let longer = [engine.resident_tokens(), &[9]].concat();
                engine.reset_caches().unwrap();
                engine.prepare_prompt(&longer).unwrap();
                assert_eq!(engine.pos(), longer.len() - 1);
                engine.prefill(&[9]).unwrap();
                assert!(engine.dflash2.as_ref().unwrap().ready(engine.pos()));
                engine.greedy_step(5, 4).unwrap();
            }
        }
    }

    /// After an answer longer than the DFlash-2 window, a rewind brings back the very context rows
    /// of the prompt, so DFlash-2 drafts at once, and what an engine drafts that never answered.
    #[test]
    #[ignore = "requires GB10 GPU and the published NemoChonk and DFlash-2 checkpoints"]
    fn nemochonk_boundary_rewind_restores_the_dflash2_ring() {
        let path = |name: &str| PathBuf::from(std::env::var_os(name).expect(name));
        let opts = NemoChonkEngineOptions {
            cuda: NemoChonkCudaOptions {
                max_seq_len: 16384,
                ..Default::default()
            },
            load_mtp: false,
            dflash2_dir: Some(path("BARE_DFLASH2_DIR")),
            ..Default::default()
        };
        let mut engine = NemoChonkEngine::load(&path("NEMOCHONK_DIR"), opts).unwrap();
        let window = engine.dflash2.as_ref().unwrap().engine.ctx_ring_len();
        assert!(2 * window + 400 < engine.max_seq_len(), "window of {window}");
        let ring = |e: &NemoChonkEngine| {
            let dflash2 = e.dflash2.as_ref().unwrap();
            dflash2.snapshot(&e.target, e.pos(), None).unwrap().unwrap()
        };
        let more = [11, 12, 13];
        for n in [20, window + 300] {
            let first = prompt(n as u32);
            let next = [&first[..], &more].concat();
            let run = |engine: &mut NemoChonkEngine| {
                let token = engine.prefill(&more).unwrap();
                let before = engine.dflash2_stats().rounds;
                let out = continuation(engine, token);
                assert!(engine.dflash2_stats().rounds > before, "DFlash-2 rests");
                out
            };
            engine.reset_caches().unwrap();
            engine.prefill(&first).unwrap();
            let at_prompt = ring(&engine);
            let want = run(&mut engine);

            engine.reset_caches().unwrap();
            let mut token = engine.prefill(&first).unwrap();
            for _ in 0..window + 50 {
                token = engine.decode_step(token).unwrap();
            }
            assert_eq!(engine.rewind_to_prompt_boundary(&next).unwrap(), Some(n));
            assert!(engine.dflash2.as_ref().unwrap().ready(n));
            assert!(ring(&engine) == at_prompt, "{n} prompt tokens");
            assert!(run(&mut engine) == want, "{n} prompt tokens");
        }
    }

    /// A host snapshot brings back the DFlash-2 context it was made with, before and after the ring
    /// wrapped, and DFlash-2 drafts from it at once what it did without the detour.
    #[test]
    #[ignore = "requires GB10 GPU and the published NemoChonk and DFlash-2 checkpoints"]
    fn nemochonk_snapshot_restores_the_dflash2_ring() {
        let path = |name: &str| PathBuf::from(std::env::var_os(name).expect(name));
        let opts = NemoChonkEngineOptions {
            cuda: NemoChonkCudaOptions {
                max_seq_len: 16384,
                ..Default::default()
            },
            load_mtp: false,
            dflash2_dir: Some(path("BARE_DFLASH2_DIR")),
            prefix_cache_bytes: 2 << 30,
            ..Default::default()
        };
        let mut engine = NemoChonkEngine::load(&path("NEMOCHONK_DIR"), opts).unwrap();
        let window = engine.dflash2.as_ref().unwrap().engine.ctx_ring_len();
        let more = [11, 12, 13];
        let run = |engine: &mut NemoChonkEngine| {
            let token = engine.prefill(&more).unwrap();
            let before = engine.dflash2_stats().rounds;
            let out = continuation(engine, token);
            assert!(engine.dflash2_stats().rounds > before, "DFlash-2 rests");
            out
        };
        for n in [20, window + 300] {
            let first = prompt(n as u32);
            engine.reset_caches().unwrap();
            engine.prefill(&first).unwrap();
            let ring = engine.dflash2_ring(None).unwrap();
            engine.store_prefix().unwrap();
            let want = run(&mut engine);

            engine.reset_caches().unwrap();
            engine.prefill(&prompt(window as u32 + 77)[1..]).unwrap();
            let next = [&first[..], &more].concat();
            assert_eq!(engine.prepare_prompt(&next).unwrap(), n);
            assert!(engine.dflash2.as_ref().unwrap().ready(n));
            assert!(engine.dflash2_ring(None) == Some(ring), "{n} prompt tokens");
            assert!(run(&mut engine) == want, "{n} prompt tokens");
        }
    }

    /// Host snapshots and disk checkpoints continue bit for bit, across page boundaries, and
    /// drafting works from them.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_checkpoints_continue_bitwise_realdims() {
        let dir = std::env::temp_dir().join(format!("nemochonk-engine-v2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = V2Store::open_with_config(V2StoreConfig {
            dir: dir.clone(),
            ..Default::default()
        })
        .unwrap();
        for with_mtp in [false, true] {
            let mut engine = load(with_mtp, 64 << 20);
            let run = |engine: &mut NemoChonkEngine| {
                let mut out = vec![(engine.decode_step(9).unwrap(), engine.logits().to_vec())];
                for left in (0..12).rev() {
                    let next = engine.greedy_step(out[out.len() - 1].0, left + 1).unwrap();
                    engine.sync_logits().unwrap();
                    out.push((next, engine.logits().to_vec()));
                }
                out
            };
            let tokens = prompt(145);
            let mut parent = None;
            let mut saved = Vec::new();
            for (from, to) in [(0, 5), (5, 64), (64, 81), (81, 145)] {
                engine.prefill(&tokens[from..to]).unwrap();
                engine.store_prefix().unwrap();
                let tag = format!("mtp-{with_mtp}-{to}");
                let tier = GuaranteeTier::BitwiseContinuation;
                let sampler = SamplerWire {
                    rng_algo: crate::prefix_cache::ssd_cache::format::RngAlgo::SplitMix64,
                    rng_state: 0,
                    initial_seed: None,
                    temperature_bits: 0.0f32.to_bits(),
                    top_p_bits: 1.0f32.to_bits(),
                    top_k: 0,
                    presence_penalty_bits: 0.0f32.to_bits(),
                    repetition_penalty_bits: 1.0f32.to_bits(),
                    prompt_len: to as u32,
                    history_enabled: false,
                    prompt_only_tokens: Vec::new(),
                    generated_tokens: Vec::new(),
                };
                let report = engine
                    .save_v2_checkpoint(&mut store, parent, Some(&tag), Some(sampler), tier)
                    .unwrap();
                assert_eq!(report.reused_pages, from / 64, "{tag}");
                assert_eq!(report.written_pages, to / 64 - from / 64, "{tag}");
                parent = Some(report.ckpt_id);
                saved.push((to, tag));
            }
            let mut fresh = load(with_mtp, 0);
            for (n, tag) in &saved {
                fresh.reset_caches().unwrap();
                for (from, to) in [(0, 5), (5, 64), (64, 81), (81, 145)] {
                    if to <= *n {
                        fresh.prefill(&tokens[from..to]).unwrap();
                    }
                }
                let want = run(&mut fresh);

                engine.reset_caches().unwrap();
                let selector = V2Selector::Tag(tag);
                let tier = GuaranteeTier::BitwiseContinuation;
                let report = engine
                    .restore_v2_checkpoint(&store, selector, tier)
                    .unwrap();
                assert_eq!(report.restored_tokens, *n);
                assert_eq!(engine.resident_tokens(), &tokens[..*n]);
                assert!(run(&mut engine) == want, "{tag}: checkpoint");

                let longer = [&tokens[..*n], &[9]].concat();
                assert_eq!(engine.prepare_prompt(&longer).unwrap(), *n);
                assert!(run(&mut engine) == want, "{tag}: snapshot");
            }
            let missing = V2Selector::Tag("missing");
            let failed = engine.restore_v2_checkpoint(&store, missing, GuaranteeTier::KvRestore);
            assert!(failed.is_err());
            assert_eq!(engine.pos(), 0);
            engine.prefill(&tokens[..5]).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Greedy tokens and the logits after each, speculating if there is a drafter.
    fn continuation(engine: &mut NemoChonkEngine, first: u32) -> Vec<(u32, Vec<f32>)> {
        let mut out = vec![(first, engine.logits().to_vec())];
        for left in (0..16).rev() {
            let next = engine.greedy_step(out[out.len() - 1].0, left + 1).unwrap();
            engine.sync_logits().unwrap();
            out.push((next, engine.logits().to_vec()));
        }
        out
    }

    /// After an answer was decoded, the prompt goes on as in an engine that never decoded one:
    /// from the live state, a host snapshot, and a checkpoint, all three saved after the answer.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_prompt_boundary_rewind_is_bitexact_realdims() {
        let dir = std::env::temp_dir().join(format!("nemochonk-boundary-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for with_mtp in [false, true] {
            let mut cold = load(with_mtp, 0);
            for n in [1, 5, 64, 81, 300] {
                let label = format!("mtp={with_mtp}, {n} prompt tokens");
                let (first, more) = (prompt(n), [11, 12, 13, 14, 15]);
                let next = [&first[..], &more].concat();
                cold.reset_caches().unwrap();
                cold.prefill(&first).unwrap();
                let token = cold.prefill(&more).unwrap();
                let want = continuation(&mut cold, token);

                // A store of its own: a checkpoint of a shorter prompt would cut the prefill of this
                // one where the cold engine does not, which rounds differently.
                let dir = dir.join(format!("{with_mtp}-{n}"));
                std::fs::create_dir_all(&dir).unwrap();
                let store = V2Store::open(&dir).unwrap();
                let opts = |bytes, store| NemoChonkEngineOptions {
                    cuda: NemoChonkCudaOptions {
                        max_seq_len: 1024,
                        ..Default::default()
                    },
                    load_mtp: with_mtp,
                    prefix_cache_bytes: bytes,
                    prefix_store: store,
                    ..Default::default()
                };
                let load = |bytes, store| {
                    let (dir, opts) = (realdims_dir(), opts(bytes, store));
                    NemoChonkEngine::load_with_tokenizer(&dir, synth_tokenizer(&dir), opts).unwrap()
                };
                let mut warm = load(64 << 20, Some(store));
                let answer = generate(&mut warm, &first, &SamplingParams::default());
                assert!(answer.len() > 1 && warm.pos() > first.len(), "{label}");
                let stats = warm.prefix_cache().unwrap().stats();
                assert_eq!((stats.l1_restores, stats.l2_restores), (0, 0), "{label}");
                assert_eq!(warm.prompt_boundary_tokens(), Some(&first[..]));
                assert!(warm.persist_prefix(true).unwrap(), "{label}");

                // Twice, since a boundary outlives the rewind.
                for _ in 0..2 {
                    let rewound = warm.rewind_to_prompt_boundary(&next).unwrap();
                    assert_eq!(rewound, Some(first.len()), "{label}");
                    assert_eq!(warm.resident_tokens(), first);
                    assert!(warm.logits().is_empty(), "stale logits");
                    warm.plain_step(3).unwrap();
                }
                assert_eq!(warm.prepare_prompt(&next).unwrap(), first.len());
                let token = warm.prefill(&more).unwrap();
                assert!(continuation(&mut warm, token) == want, "{label}: rewind");
                assert_eq!(warm.prefix_cache().unwrap().stats().l1_restores, 0);

                warm.reset_caches().unwrap();
                assert_eq!(warm.prompt_boundary_tokens(), None);
                assert_eq!(warm.prepare_prompt(&next).unwrap(), first.len());
                assert_eq!(warm.prefix_cache().unwrap().stats().l1_restores, 1);
                let token = warm.prefill(&more).unwrap();
                assert!(continuation(&mut warm, token) == want, "{label}: snapshot");
                drop(warm);

                let mut restarted = load(0, Some(V2Store::open(&dir).unwrap()));
                assert_eq!(restarted.prepare_prompt(&next).unwrap(), first.len());
                let stats = restarted.prefix_cache().unwrap().stats();
                assert_eq!(stats.l2_restores, 1, "{label}");
                let token = restarted.prefill(&more).unwrap();
                assert!(
                    continuation(&mut restarted, token) == want,
                    "{label}: checkpoint"
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
