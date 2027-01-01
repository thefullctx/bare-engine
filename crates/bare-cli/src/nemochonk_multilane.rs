//! Continuous-batching NemoChonk serve loop over a multi-lane runtime.
//!
//! [`NemoChonkMultiLaneBackend`] drives [`NemoChonkBatchScheduler`] and implements
//! [`BatchInferenceBackend::run_batch_joinable`]. [`NemoChonkLaneRuntime`] matches
//! the Wave 3B `NemoChonkMultiLaneEngine` surface so `main.rs` can wrap that
//! engine later without changing this loop.
//!
//! A request starts from the longest strict prefix of its prompt that an idle lane holds, an idle
//! lane had at the end of its last prompt, or the prefix cache has in RAM or on SSD. After its
//! turn, the lane is saved for later requests, and restarts of the server.
//!
//! The MTP drafter knows the sequences of all lanes. While two or more of them can draft, each step
//! verifies the drafts of all in one pass over the weights; see [`MultiLaneStep`]. DFlash-2 knows the
//! sequence of one lane only, its owner. A long idle conversation keeps it, and its lane, while a
//! short unrelated request runs in another one, but not for a second one in a row.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bare_cuda::vmm::VmmSlabStats;
use bare_model::nemochonk_batch::{LaneChoice, LaneSpecRequest, NemoChonkBatchError};
use bare_model::nemochonk_batch_sched::{
    solo_prefill_chunk_for_fast, BatchPolicy, BatchStep, LaneId, LaneSpecStep, LaneState,
    NemoChonkBatchScheduler,
};
use bare_model::nemochonk_cache::{longest_first, NemoChonkPrefixSource};
use bare_model::sampling::{Rng, SamplingParams, TokenHistory};
use bare_model::structured::{Constraints, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::{
    NemoChonkMtpStats, NemoChonkMultiLaneEngine, TekkenStreamDecoder, TekkenTokenizer,
};
use bare_server::{
    BatchInferenceBackend, BatchRequest, GenerateParams, GenerateStats, RequestValidator,
    ResponseFormat, StreamEvent, WireChat,
};

use super::{
    accept_rate_pct, constraints_for, decode_output_token, effort_from_params,
    render_request_tokens_with_prefix, request_validator, sampling_from_params,
    should_persist_sys_snap, structured_allow_thinking, sys_snap_len, OutputFlow, OutputPiece,
    OutputStream, TEXT_ONLY_REJECT,
};

const IDLE_POLL: Duration = Duration::from_millis(2);
/// An idle conversation of at least this many tokens can keep the drafters from a new request...
const LONG_OWNER_TOKENS: usize = 2048;
/// ...whose prompt is less than one part in this many of it...
const LONG_OWNER_RATIO: usize = 4;
/// ...and shorter than this, like one for a title. A longer one is a conversation of its own.
const SHORT_INTERLEAVED_PROMPT_MAX: usize = 2048;
/// For how many requests in a row it can do so before it has a turn itself.
const MAX_CONSECUTIVE_SHIELDS: usize = 1;

/// What the serve loop needs to know of the GPU drafters, MTP and DFlash-2.
pub trait NemoChonkDrafterState {
    /// Whether there are any.
    fn has_gpu_drafter(&self) -> bool;
    /// The lane whose sequence those follow that know only one.
    fn drafter_owner(&self) -> Option<usize>;
    /// Whether they follow `lane` once it is back at its prompt boundary.
    fn boundary_reclaims_drafters(&self, lane: usize) -> bool;
    /// Lets the drafters join `lane` in the middle of its sequence, also those that follow another
    /// lane. All other lanes must be idle. Returns whether one did; then the next step of `lane`
    /// should be a plain one. After an error `lane` is as before, without the drafters.
    fn catch_up_drafters(&mut self, lane: usize) -> Result<bool, String>;
    /// Whether a drafter that knows all lanes at once follows `lane`.
    fn lane_has_mtp(&self, _lane: usize) -> bool {
        false
    }
    /// Whether that drafter can draft for the next step of `lane`.
    fn lane_mtp_ready(&self, _lane: usize) -> bool {
        false
    }
    /// Lets that drafter join `lane` in the middle of its sequence, whatever the other lanes do.
    /// Returns whether it did. After an error `lane` is as before.
    fn catch_up_lane_mtp(&mut self, _lane: usize) -> Result<bool, String> {
        Ok(false)
    }
    /// A speculative step of several lanes in one pass, with the tokens of each. Those without
    /// [`LaneSpecRequest::choose`] get none, only logits. An error that names a lane leaves all of
    /// them as they were. Only asked for while two or more are [`Self::lane_mtp_ready`].
    fn multi_lane_spec_step(
        &mut self,
        _requests: &mut [LaneSpecRequest<'_>],
    ) -> Result<Vec<LaneSpecStep>, NemoChonkBatchError> {
        Err("no drafter for several lanes".to_string().into())
    }
}

impl NemoChonkDrafterState for NemoChonkMultiLaneEngine {
    fn has_gpu_drafter(&self) -> bool {
        self.has_mtp() || self.has_dflash2()
    }

    fn drafter_owner(&self) -> Option<usize> {
        NemoChonkMultiLaneEngine::drafter_owner(self)
    }

    fn boundary_reclaims_drafters(&self, lane: usize) -> bool {
        NemoChonkMultiLaneEngine::boundary_reclaims_drafters(self, lane)
    }

    fn catch_up_drafters(&mut self, lane: usize) -> Result<bool, String> {
        NemoChonkMultiLaneEngine::catch_up_drafters(self, lane)
    }

    fn lane_has_mtp(&self, lane: usize) -> bool {
        NemoChonkMultiLaneEngine::lane_has_mtp(self, lane)
    }

    fn lane_mtp_ready(&self, lane: usize) -> bool {
        NemoChonkMultiLaneEngine::lane_mtp_ready(self, lane)
    }

    fn catch_up_lane_mtp(&mut self, lane: usize) -> Result<bool, String> {
        NemoChonkMultiLaneEngine::catch_up_lane_mtp(self, lane)
    }

    fn multi_lane_spec_step(
        &mut self,
        requests: &mut [LaneSpecRequest<'_>],
    ) -> Result<Vec<LaneSpecStep>, NemoChonkBatchError> {
        NemoChonkMultiLaneEngine::multi_lane_spec_step(self, requests)
    }
}

/// Wave 3B multi-lane engine contract. Method signatures match
/// `NemoChonkMultiLaneEngine` verbatim.
pub trait NemoChonkLaneRuntime: NemoChonkDrafterState + Send {
    fn num_lanes(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
    /// Whether prefill runs the BARE FAST kernels, which take larger chunks.
    fn fast_prefill(&self) -> bool {
        false
    }
    fn vmm_stats(&self) -> VmmSlabStats;
    /// Cache growth that the memory budget denied so far.
    fn vmm_denied_total(&self) -> u64;
    /// Whether `lane` can be reused without a reset.
    fn lane_is_valid(&self, lane: usize) -> bool;
    fn reset_lane(&mut self, lane: usize) -> Result<(), String>;
    fn release_drafters(&mut self) {}
    fn lane_resident_tokens(&self, lane: usize) -> &[u32];
    fn capture_lane_prompt_boundary(&mut self, lane: usize) -> Result<(), String>;
    fn lane_prompt_boundary_tokens(&self, lane: usize) -> Option<&[u32]>;
    fn rewind_lane_to_prompt_boundary(
        &mut self,
        lane: usize,
        prompt: &[u32],
    ) -> Result<Option<usize>, String>;
    fn stored_prefixes(&mut self, prompt: &[u32]) -> Vec<(usize, NemoChonkPrefixSource)>;
    fn restore_lane(&mut self, lane: usize, source: NemoChonkPrefixSource)
        -> Result<usize, String>;
    fn persist_lane(&mut self, lane: usize, boundary: bool) -> Result<bool, String>;
    /// Like `persist_lane`, but does not wait for the disk.
    fn persist_lane_async(&mut self, lane: usize, boundary: bool) -> Result<bool, String>;
    fn poll_pending_spills(&mut self);
    fn flush_pending_spills(&mut self);
    fn prefill_lane_chunk(
        &mut self,
        lane: usize,
        tokens: &[u32],
        predict: bool,
    ) -> Result<(), String>;
    fn lane_logits(&self, lane: usize) -> &[f32];
    /// An error that names a lane leaves all of them as they were.
    fn decode_lanes_batch(
        &mut self,
        lanes: &[usize],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, NemoChonkBatchError>;
    fn single_lane_spec_step(
        &mut self,
        lane: usize,
        anchor: u32,
        max_steps: usize,
        sampling: &SamplingParams,
        history: &mut TokenHistory,
        rng: &mut Rng,
    ) -> Result<LaneSpecStep, String>;
}

/// Prompt tokenizer plus a fresh per-request decoder. Tests supply a tiny vocab.
pub trait NemoChonkCodec: Send + Sync {
    fn encode_request(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<Vec<u32>, String>;
    /// Leading system+tools tokens of this request. `0` when there is no such prefix.
    fn leading_system_prefix_len(
        &self,
        _params: &GenerateParams,
        _wire: Option<&WireChat>,
    ) -> Result<usize, String> {
        Ok(0)
    }
    fn encode_request_with_system_prefix(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<(Vec<u32>, usize), String> {
        Ok((
            self.encode_request(params, wire)?,
            self.leading_system_prefix_len(params, wire)?,
        ))
    }
    fn decoder(&self) -> Box<dyn NemoChonkDecoder>;
    /// What structured output needs. A request for it fails if there is none.
    fn vocabulary(&self) -> Result<Arc<TokenVocabulary>, String>;
}

/// Incremental detokenizer for one completion.
pub trait NemoChonkDecoder: Send {
    fn push(&mut self, token: u32) -> Result<OutputPiece, String>;
    fn flush(&mut self) -> String;
}

/// Production codec over Tekken, using the same prompt renderer as single-lane serve.
pub struct TekkenNemoChonkCodec {
    tokenizer: Arc<TekkenTokenizer>,
    vocabulary: Result<Arc<TokenVocabulary>, String>,
}

impl TekkenNemoChonkCodec {
    pub fn new(tokenizer: TekkenTokenizer) -> Self {
        let vocabulary = TokenVocabulary::from_tekken(&tokenizer).map(Arc::new);
        if let Err(e) = &vocabulary {
            eprintln!("NemoChonk: no structured output: {e}");
        }
        Self {
            tokenizer: Arc::new(tokenizer),
            vocabulary,
        }
    }
}

impl NemoChonkCodec for TekkenNemoChonkCodec {
    fn encode_request(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<Vec<u32>, String> {
        Ok(self.encode_request_with_system_prefix(params, wire)?.0)
    }

    fn leading_system_prefix_len(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<usize, String> {
        Ok(self.encode_request_with_system_prefix(params, wire)?.1)
    }

    fn encode_request_with_system_prefix(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<(Vec<u32>, usize), String> {
        render_request_tokens_with_prefix(&self.tokenizer, params, wire)
    }

    fn decoder(&self) -> Box<dyn NemoChonkDecoder> {
        Box::new(TekkenCodecDecoder {
            tokenizer: Arc::clone(&self.tokenizer),
            inner: TekkenStreamDecoder::new(),
        })
    }

    fn vocabulary(&self) -> Result<Arc<TokenVocabulary>, String> {
        self.vocabulary.clone()
    }
}

struct TekkenCodecDecoder {
    tokenizer: Arc<TekkenTokenizer>,
    inner: TekkenStreamDecoder,
}

impl NemoChonkDecoder for TekkenCodecDecoder {
    fn push(&mut self, token: u32) -> Result<OutputPiece, String> {
        decode_output_token(&mut self.inner, &self.tokenizer, token)
    }

    fn flush(&mut self) -> String {
        self.inner.flush()
    }
}

/// Chunks of `policy.prefill_chunk_tokens`, or [`solo_prefill_chunk_for_fast`] while one lane
/// prefills alone.
fn new_scheduler(policy: BatchPolicy, fast: bool) -> Result<NemoChonkBatchScheduler, String> {
    NemoChonkBatchScheduler::new(policy).and_then(|s| s.with_fast_solo_prefill_chunk(fast))
}

/// Continuous-batching backend driven by [`NemoChonkBatchScheduler`].
pub struct NemoChonkMultiLaneBackend<R> {
    runtime: R,
    codec: Arc<dyn NemoChonkCodec>,
    model_id: String,
    policy: BatchPolicy,
    /// How many requests in a row the idle drafter owner has kept the drafters from.
    drafter_shield_uses: usize,
}

impl<R: NemoChonkLaneRuntime> NemoChonkMultiLaneBackend<R> {
    pub fn new(
        runtime: R,
        codec: Arc<dyn NemoChonkCodec>,
        model_id: String,
    ) -> Result<Self, String> {
        let policy = BatchPolicy {
            max_lanes: runtime.num_lanes(),
            prefill_chunk_tokens: 512,
            decode_priority_steps: 4,
        };
        if policy.max_lanes != runtime.num_lanes() {
            return Err(format!(
                "policy max_lanes {} != runtime lanes {}",
                policy.max_lanes,
                runtime.num_lanes()
            ));
        }
        new_scheduler(policy, runtime.fast_prefill())?;
        Ok(Self {
            runtime,
            codec,
            model_id,
            policy,
            drafter_shield_uses: 0,
        })
    }

    #[cfg(test)]
    pub fn with_policy(
        runtime: R,
        codec: Arc<dyn NemoChonkCodec>,
        model_id: String,
        policy: BatchPolicy,
    ) -> Result<Self, String> {
        if policy.max_lanes != runtime.num_lanes() {
            return Err(format!(
                "policy max_lanes {} != runtime lanes {}",
                policy.max_lanes,
                runtime.num_lanes()
            ));
        }
        new_scheduler(policy, runtime.fast_prefill())?;
        Ok(Self {
            runtime,
            codec,
            model_id,
            policy,
            drafter_shield_uses: 0,
        })
    }

    #[cfg(test)]
    pub fn runtime(&self) -> &R {
        &self.runtime
    }

    #[cfg(test)]
    pub fn runtime_mut(&mut self) -> &mut R {
        &mut self.runtime
    }

    fn drive<J: BatchJob>(
        &mut self,
        jobs: Vec<J>,
        next: &mut dyn FnMut(&Self, Duration) -> Option<J>,
    ) {
        let mut scheduler = match new_scheduler(self.policy, self.runtime.fast_prefill()) {
            Ok(scheduler) => scheduler,
            Err(err) => {
                for job in jobs {
                    fail_unstarted(&job, err.clone());
                }
                return;
            }
        };
        let mut pending: Vec<PendingJob<J>> = Vec::new();
        let mut active: Vec<Option<LaneWork<J>>> =
            (0..self.policy.max_lanes).map(|_| None).collect();
        let mut request_seq = 1u64;

        for job in jobs {
            self.ingest_job(
                job,
                &mut pending,
                &mut active,
                &mut scheduler,
                &mut request_seq,
            );
        }

        loop {
            if active.iter().any(Option::is_some) {
                self.runtime.poll_pending_spills();
            } else {
                self.runtime.flush_pending_spills();
            }
            loop {
                self.admit_pending(&mut pending, &mut active, &mut scheduler, &mut request_seq);
                let occupied = active.iter().filter(|slot| slot.is_some()).count();
                if occupied >= self.policy.max_lanes {
                    break;
                }
                let wait = if occupied == 0 && pending.is_empty() {
                    IDLE_POLL
                } else {
                    Duration::ZERO
                };
                match next(self, wait) {
                    Some(job) => {
                        self.ingest_job(
                            job,
                            &mut pending,
                            &mut active,
                            &mut scheduler,
                            &mut request_seq,
                        );
                    }
                    None => break,
                }
            }
            self.admit_pending(&mut pending, &mut active, &mut scheduler, &mut request_seq);

            if active.iter().all(Option::is_none) && pending.is_empty() {
                break;
            }

            match scheduler.next_step() {
                BatchStep::Idle => {
                    if pending.is_empty() {
                        break;
                    }
                    self.admit_pending(&mut pending, &mut active, &mut scheduler, &mut request_seq);
                    if active.iter().all(Option::is_none) && !pending.is_empty() {
                        for PendingJob { job, choice } in pending.drain(..) {
                            job.finish(choice, Err("no free NemoChonk lane".into()));
                        }
                        break;
                    }
                }
                BatchStep::PrefillChunk { lane, start, len } => {
                    self.run_prefill_chunk(
                        &mut scheduler,
                        &mut active,
                        &mut pending,
                        lane,
                        start,
                        len,
                    );
                }
                BatchStep::SingleLaneSpeculative { lane } => {
                    self.run_single_lane_decode(&mut scheduler, &mut active, &mut pending, lane);
                }
                BatchStep::BatchedDecode { lanes } => {
                    self.run_batched_decode(&mut scheduler, &mut active, &mut pending, lanes);
                }
            }
        }
        self.runtime.flush_pending_spills();
    }

    fn ingest_job<J: BatchJob>(
        &mut self,
        job: J,
        pending: &mut Vec<PendingJob<J>>,
        active: &mut [Option<LaneWork<J>>],
        scheduler: &mut NemoChonkBatchScheduler,
        request_seq: &mut u64,
    ) {
        if job.count_only() {
            let counted = self
                .codec
                .encode_request(job.params(), job.wire())
                .map(|ids| ids.len());
            job.finish_count(counted);
            return;
        }
        job.arm_choices();
        pending.push(PendingJob { job, choice: 0 });
        self.admit_pending(pending, active, scheduler, request_seq);
    }

    fn admit_pending<J: BatchJob>(
        &mut self,
        pending: &mut Vec<PendingJob<J>>,
        active: &mut [Option<LaneWork<J>>],
        scheduler: &mut NemoChonkBatchScheduler,
        request_seq: &mut u64,
    ) {
        let mut index = 0;
        while index < pending.len() {
            if active.iter().filter(|slot| slot.is_some()).count() >= self.policy.max_lanes {
                break;
            }
            let PendingJob { job, choice } = pending.remove(index);
            if job.is_cancelled() || !job.dispatch_choice(choice) {
                finish_cancelled(&job, choice, GenerateStats::default());
                finish_remaining_choices(&job, choice);
                continue;
            }
            match self.prepare_choice(&job, choice) {
                Ok(prepared) => {
                    let leftover = self.admit_prepared(
                        PendingJob { job, choice },
                        prepared,
                        active,
                        pending,
                        scheduler,
                        request_seq,
                    );
                    if let Some(job) = leftover {
                        pending.insert(index, job);
                        index += 1;
                    }
                }
                Err(err) => {
                    job.finish(choice, Err(err.clone()));
                    finish_remaining_choices_err(&job, choice, err);
                }
            }
        }
    }

    fn prepare_choice<J: BatchJob>(
        &self,
        job: &J,
        choice: usize,
    ) -> Result<PreparedChoice, String> {
        let params = job.choice_params(choice);
        if !params.image_urls.is_empty() {
            return Err(TEXT_ONLY_REJECT.into());
        }
        let (prompt, leading_system_prefix_tokens) =
            self.codec.encode_request_with_system_prefix(&params, job.wire())?;
        if prompt.is_empty() {
            return Err("empty NemoChonk prompt".into());
        }
        if prompt.len() >= self.runtime.max_seq_len() {
            return Err(format!(
                "prompt of {} tokens leaves no room in max_seq_len {}",
                prompt.len(),
                self.runtime.max_seq_len()
            ));
        }
        if params.max_tokens == 0 {
            return Err("max_tokens must be > 0".into());
        }
        let room = self.runtime.max_seq_len().saturating_sub(prompt.len());
        let max_tokens = params.max_tokens.min(room);
        let sampling = sampling_from_params(&params);
        let effort = effort_from_params(&params);
        let allow_thinking = structured_allow_thinking(params.is_chat, effort);
        let sampler = constraints_for(&params.response_format)?
            .map(|constraints| {
                let vocabulary = self.codec.vocabulary()?;
                LaneSampler::new(vocabulary, constraints, &sampling, &prompt, allow_thinking)
            })
            .transpose()?;
        Ok(PreparedChoice {
            max_tokens,
            prompt,
            sys_snap_len: sys_snap_len(leading_system_prefix_tokens),
            sampling,
            sampler,
            output: OutputStream::new(&params),
        })
    }

    fn admit_prepared<J: BatchJob>(
        &mut self,
        pending_job: PendingJob<J>,
        prepared: PreparedChoice,
        active: &mut [Option<LaneWork<J>>],
        pending: &mut Vec<PendingJob<J>>,
        scheduler: &mut NemoChonkBatchScheduler,
        request_seq: &mut u64,
    ) -> Option<PendingJob<J>> {
        let PendingJob { job, choice } = pending_job;
        if self.empty_lane_count(scheduler, active) == 0 {
            return Some(PendingJob { job, choice });
        }
        let idle: Vec<usize> = (0..self.policy.max_lanes)
            .filter(|&idx| {
                active[idx].is_none() && scheduler.lane_state(LaneId(idx)) == Some(LaneState::Empty)
            })
            .collect();
        let alone = active.iter().all(Option::is_none);
        let reuse = self.reuse_prefix(&idle, alone, &prepared.prompt);
        let cached = reuse.as_ref().map_or(0, |reuse| reuse.tokens);
        let ssd_restored = reuse.as_ref().is_some_and(|reuse| reuse.from_ssd);
        let target = match &reuse {
            Some(reuse) => Some(reuse.lane),
            None => self.cheapest_lane(&idle),
        };
        let Some(lane_idx) = target else {
            return Some(PendingJob { job, choice });
        };
        let lane = LaneId(lane_idx);
        // The scheduler must start behind what the runtime holds of the prompt.
        let _ = scheduler.sync_lane_cache(lane, prepared.prompt[..cached].to_vec());
        let request_id = *request_seq;
        *request_seq = request_seq.saturating_add(1);
        let prefix_len = match scheduler.submit_on_lane(
            lane,
            request_id,
            prepared.prompt.clone(),
            prepared.max_tokens,
        ) {
            Ok(prefix_len) => prefix_len,
            Err(_) => return Some(PendingJob { job, choice }),
        };
        let ready = match &reuse {
            Some(reuse) if reuse.tokens == prefix_len => Ok(()),
            None if prefix_len == 0 => {
                let reset = self.runtime.reset_lane(lane_idx);
                if reset.is_ok() && alone && !self.long_owner_keeps(lane_idx, &prepared.prompt) {
                    self.release_drafters();
                }
                reset
            }
            _ => Err(format!(
                "NemoChonk scheduler starts lane {lane_idx} at {prefix_len} tokens, not {cached}"
            )),
        };
        if let Err(err) = ready {
            let _ = scheduler.cancel(lane);
            let _ = scheduler.release_lane(lane);
            job.finish(choice, Err(err.clone()));
            finish_remaining_choices_err(&job, choice, err);
            return None;
        }
        if !job.event(
            choice,
            StreamEvent::Start {
                prompt_tokens: prepared.prompt.len(),
                cached_tokens: cached,
            },
        ) {
            let _ = scheduler.cancel(lane);
            let _ = scheduler.release_lane(lane);
            finish_cancelled(
                &job,
                choice,
                GenerateStats {
                    prompt_tokens: prepared.prompt.len(),
                    cached_tokens: cached,
                    finish_reason: "cancelled".into(),
                    prefix_cache_hit: Some(cached > 0),
                    ssd_restored,
                    ..GenerateStats::default()
                },
            );
            finish_remaining_choices(&job, choice);
            return None;
        }

        let undrafted = self.count_shield(lane_idx, alone, &prepared.prompt);
        let history = prepared.sampling.history(&prepared.prompt);
        let rng = Rng::from_seed(prepared.sampling.seed);
        let mut work = LaneWork {
            job,
            choice,
            max_tokens: prepared.max_tokens,
            prompt: prepared.prompt,
            sys_snap_len: prepared.sys_snap_len,
            sys_snap_saved: false,
            sampling: prepared.sampling,
            sampler: prepared.sampler,
            history,
            rng,
            decoder: self.codec.decoder(),
            output: prepared.output,
            generated: Vec::new(),
            pending_token: None,
            prefill_done: cached,
            cached_tokens: cached,
            ssd_restored,
            started: Instant::now(),
            ttft_ms: None,
            drafted: 0,
            accepted: 0,
            rounds: 0,
            undrafted,
            mtp_tried: false,
        };

        if prefix_len == work.prompt.len() {
            if let Err(err) = self.manual_prefill(&mut work, lane_idx) {
                self.fail_owned(scheduler, pending, lane, work, err);
                return None;
            }
            if let Some(work) = self.after_prefill_sample(scheduler, pending, lane, work) {
                active[lane_idx] = Some(work);
            }
            return None;
        }

        active[lane_idx] = Some(work);
        None
    }

    /// How much of a sequence is lost with the state of `lane`.
    fn held_tokens(&self, lane: usize) -> usize {
        let boundary = self.runtime.lane_prompt_boundary_tokens(lane);
        let resident = self.runtime.lane_resident_tokens(lane).len();
        resident.max(boundary.map_or(0, <[u32]>::len))
    }

    /// The idle lane that a request without any prefix empties: the one that holds least, and of
    /// equal ones the first without the drafters.
    fn cheapest_lane(&self, idle: &[usize]) -> Option<usize> {
        let owner = self.runtime.drafter_owner();
        let cost = |&lane: &usize| (self.held_tokens(lane), owner == Some(lane), lane);
        idle.iter().copied().min_by_key(cost)
    }

    /// Whether the drafters stay with the long conversation of another lane instead of going to
    /// `lane` for `prompt`, which is short and tiny next to it. They would have to see all of it
    /// again. Only meaningful while every other lane is idle. Changes nothing, so that all who ask
    /// about one request get the same answer; [`Self::count_shield`] counts it.
    fn long_owner_keeps(&self, lane: usize, prompt: &[u32]) -> bool {
        let owner = self.runtime.drafter_owner().filter(|&owner| owner != lane);
        owner.is_some_and(|owner| {
            let held = self.held_tokens(owner);
            held >= LONG_OWNER_TOKENS
                && prompt.len() < SHORT_INTERLEAVED_PROMPT_MAX
                && held > prompt.len().saturating_mul(LONG_OWNER_RATIO)
                && self.drafter_shield_uses < MAX_CONSECUTIVE_SHIELDS
        })
    }

    /// Notes who has the drafters when the request of `prompt` starts in `lane`, or is `alone` from
    /// now on. Call it once for each of the two, after the last [`Self::long_owner_keeps`]. Returns
    /// whether the request has to do without them for the sake of an idle owner.
    fn count_shield(&mut self, lane: usize, alone: bool, prompt: &[u32]) -> bool {
        let owner = self.runtime.drafter_owner();
        if owner.is_none_or(|owner| owner == lane) {
            self.drafter_shield_uses = 0;
            return false;
        }
        let shielded = alone && self.long_owner_keeps(lane, prompt);
        self.drafter_shield_uses += usize::from(shielded);
        shielded
    }

    fn release_drafters(&mut self) {
        self.runtime.release_drafters();
        self.drafter_shield_uses = 0;
    }

    /// Gets the drafters for `lane`, which is about to draft while all others are idle, if it
    /// started without them: beside their owner, or from a prefix that was saved without their
    /// rows. Returns whether it did, and a plain step is due.
    fn catch_up_drafters<J>(&mut self, work: &mut LaneWork<J>, lane: usize) -> bool {
        if work.undrafted || self.runtime.drafter_owner() == Some(lane) {
            return false;
        }
        work.undrafted = self.count_shield(lane, true, &work.prompt);
        if work.undrafted {
            return false;
        }
        let caught_up = self.runtime.catch_up_drafters(lane).unwrap_or_else(|e| {
            eprintln!("NemoChonk lane {lane}: the drafters cannot catch up: {e}");
            // Not again at every step.
            work.undrafted = true;
            false
        });
        if caught_up || work.undrafted {
            self.drafter_shield_uses = 0;
        }
        caught_up
    }

    /// Gets the drafter that knows all lanes for `lane`, if it speculates but started without it.
    /// Once per answer: every other lane waits for this.
    fn catch_up_mtp<J>(&mut self, work: &mut LaneWork<J>, lane: usize) {
        if work.mtp_tried || !work.speculates() || self.runtime.lane_has_mtp(lane) {
            return;
        }
        work.mtp_tried = true;
        if let Err(e) = self.runtime.catch_up_lane_mtp(lane) {
            eprintln!("NemoChonk lane {lane}: the MTP drafter cannot catch up: {e}");
        }
    }

    /// Brings the longest available strict prefix of `prompt` into one of the `idle` lanes. `None`
    /// if there is none, or none that works. `alone` tells that no other lane is in use.
    ///
    /// Of equally long ones, what a lane holds is cheapest. But a lane that lost the drafters may
    /// not get them back that way, and then a stored prefix, which can bring their state along, comes
    /// before it and replaces it in the same lane. If that fails, the lane is usually empty.
    fn reuse_prefix(&mut self, idle: &[usize], alone: bool, prompt: &[u32]) -> Option<LaneReuse> {
        use NemoChonkPrefixSource::{Boundary, Resident};
        let mut live = Vec::new();
        for &lane in idle {
            let resident = self.runtime.lane_resident_tokens(lane);
            if exact_append(resident, prompt) {
                live.push((resident.len(), (lane, Resident)));
            }
        }
        for &lane in idle {
            let boundary = self.runtime.lane_prompt_boundary_tokens(lane);
            if let Some(boundary) = boundary.filter(|b| exact_append(b, prompt)) {
                live.push((boundary.len(), (lane, Boundary)));
            }
        }
        let reclaim = alone && self.runtime.has_gpu_drafter();
        let owner = self.runtime.drafter_owner();
        let (undrafted, mut candidates): (Vec<_>, Vec<_>) =
            live.into_iter().partition(|&(_, (lane, source))| {
                let drafted = owner == Some(lane)
                    || self.runtime.lane_has_mtp(lane)
                    || source == Boundary && self.runtime.boundary_reclaims_drafters(lane);
                reclaim && !drafted && !self.long_owner_keeps(lane, prompt)
            });
        // A stored prefix replaces what is cheapest to lose.
        let held = |&lane: &usize| self.runtime.lane_resident_tokens(lane).len();
        let target = idle.iter().copied().min_by_key(held)?;
        let stored = self.runtime.stored_prefixes(prompt);
        candidates.extend(stored.into_iter().map(|(n, source)| {
            let replaced = undrafted.iter().filter(|&&(live, _)| live <= n);
            let lane = replaced.max_by_key(|&&(live, _)| live);
            (n, (lane.map_or(target, |&(_, (lane, _))| lane), source))
        }));
        // The order decides between equal lengths.
        candidates.extend(undrafted);

        for (tokens, (lane, source)) in longest_first(candidates) {
            let ready = match source {
                Resident => {
                    // A restore that failed may have emptied the lane.
                    let resident = self.runtime.lane_resident_tokens(lane);
                    Ok(exact_append(resident, prompt).then_some(resident.len()))
                }
                Boundary => self.runtime.rewind_lane_to_prompt_boundary(lane, prompt),
                stored => {
                    if alone && !self.long_owner_keeps(lane, prompt) {
                        self.release_drafters();
                    }
                    self.runtime.restore_lane(lane, stored).map(Some)
                }
            };
            match ready {
                Ok(Some(tokens)) => {
                    return Some(LaneReuse {
                        lane,
                        tokens,
                        from_ssd: matches!(source, NemoChonkPrefixSource::L2(_)),
                    })
                }
                Ok(None) => {}
                Err(e) => eprintln!("NemoChonk lane {lane}: cannot reuse {tokens} tokens: {e}"),
            }
        }
        None
    }

    fn empty_lane_count<J>(
        &self,
        scheduler: &NemoChonkBatchScheduler,
        active: &[Option<LaneWork<J>>],
    ) -> usize {
        (0..self.policy.max_lanes)
            .filter(|&lane| {
                active.get(lane).is_none_or(Option::is_none)
                    && scheduler.lane_state(LaneId(lane)) == Some(LaneState::Empty)
            })
            .count()
    }

    fn persist_sys_snap<J: BatchJob>(
        &mut self,
        work: &mut LaneWork<J>,
        lane: usize,
    ) -> Result<(), String> {
        if work.sys_snap_saved
            || work.prefill_done != work.sys_snap_len
            || !should_persist_sys_snap(work.sys_snap_len, work.prompt.len(), work.cached_tokens)
        {
            return Ok(());
        }
        if let Err(e) = self.runtime.persist_lane(lane, false) {
            eprintln!("NemoChonk lane {lane}: cannot save the system prefix: {e}");
        }
        work.sys_snap_saved = true;
        Ok(())
    }

    fn prefill_lane_span<J: BatchJob>(
        &mut self,
        work: &mut LaneWork<J>,
        lane: usize,
        end: usize,
    ) -> Result<(), String> {
        let snap = work.sys_snap_len;
        if should_persist_sys_snap(snap, work.prompt.len(), work.cached_tokens)
            && work.prefill_done < snap
            && snap < end
        {
            let last = false;
            self.runtime
                .prefill_lane_chunk(lane, &work.prompt[work.prefill_done..snap], last)?;
            let _ = work
                .job
                .event(work.choice, StreamEvent::PrefillTokens(snap - work.prefill_done));
            work.prefill_done = snap;
            self.persist_sys_snap(work, lane)?;
        }
        if work.prefill_done < end {
            let last = end == work.prompt.len();
            self.runtime
                .prefill_lane_chunk(lane, &work.prompt[work.prefill_done..end], last)?;
            let _ = work.job.event(
                work.choice,
                StreamEvent::PrefillTokens(end - work.prefill_done),
            );
            work.prefill_done = end;
        }
        if work.prefill_done == snap {
            self.persist_sys_snap(work, lane)?;
        }
        Ok(())
    }

    fn manual_prefill<J: BatchJob>(
        &mut self,
        work: &mut LaneWork<J>,
        lane: usize,
    ) -> Result<(), String> {
        if !exact_append(self.runtime.lane_resident_tokens(lane), &work.prompt) {
            self.runtime.reset_lane(lane)?;
            work.prefill_done = 0;
            work.cached_tokens = 0;
            work.ssd_restored = false;
            work.sys_snap_saved = false;
        }
        let chunk = solo_prefill_chunk_for_fast(self.runtime.fast_prefill());
        while work.prefill_done < work.prompt.len() {
            if work.job.is_cancelled() {
                return Err("cancelled".into());
            }
            let end = (work.prefill_done + chunk).min(work.prompt.len());
            self.prefill_lane_span(work, lane, end)?;
        }
        Ok(())
    }

    fn run_prefill_chunk<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        active: &mut [Option<LaneWork<J>>],
        queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        start: usize,
        len: usize,
    ) {
        let Some(mut work) = active[lane.0].take() else {
            return;
        };
        if work.job.is_cancelled() {
            self.cancel_owned(scheduler, queued, lane, work);
            return;
        }
        if work.prefill_done < work.prompt.len() {
            let take = (work.prompt.len() - work.prefill_done).min(len.max(1));
            let end = work.prefill_done + take;
            if let Err(err) = self.prefill_lane_span(&mut work, lane.0, end) {
                self.fail_owned(scheduler, queued, lane, work, err);
                return;
            }
        }
        if let Err(err) = scheduler.complete_prefill_chunk(lane, len) {
            self.fail_owned(scheduler, queued, lane, work, err);
            return;
        }
        if scheduler.lane_state(lane) == Some(LaneState::Decoding) {
            if work.prefill_done < work.prompt.len() {
                if let Err(err) = self.manual_prefill(&mut work, lane.0) {
                    self.fail_owned(scheduler, queued, lane, work, err);
                    return;
                }
            }
            if let Some(work) = self.after_prefill_sample(scheduler, queued, lane, work) {
                active[lane.0] = Some(work);
            }
        } else {
            active[lane.0] = Some(work);
        }
        let _ = start;
    }

    fn after_prefill_sample<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        mut work: LaneWork<J>,
    ) -> Option<LaneWork<J>> {
        // Without it, the next prompt only has less to reuse.
        if let Err(e) = self.runtime.capture_lane_prompt_boundary(lane.0) {
            eprintln!("NemoChonk lane {}: no prompt boundary: {e}", lane.0);
        }
        let logits = self.runtime.lane_logits(lane.0).to_vec();
        match self.sample_and_emit(&mut work, &logits) {
            Ok(SampleOutcome::Continue(token)) => {
                if let Err(err) = scheduler.record_decode_token(lane, token, false) {
                    self.fail_owned(scheduler, queued, lane, work, err);
                    return None;
                }
                work.pending_token = Some(token);
                Some(work)
            }
            Ok(SampleOutcome::Finished) => {
                let last = *work.generated.last().unwrap_or(&0);
                let _ = scheduler.record_decode_token(lane, last, true);
                self.complete_lane(scheduler, queued, lane, work);
                None
            }
            Ok(SampleOutcome::Cancelled) => {
                self.cancel_owned(scheduler, queued, lane, work);
                None
            }
            Err(err) => {
                self.fail_owned(scheduler, queued, lane, work, err);
                None
            }
        }
    }

    fn catch_up_decode_lane<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        mut work: LaneWork<J>,
    ) -> Option<LaneWork<J>> {
        if work.job.is_cancelled() {
            self.cancel_owned(scheduler, queued, lane, work);
            return None;
        }
        if work.prefill_done < work.prompt.len() {
            if let Err(err) = self.manual_prefill(&mut work, lane.0) {
                self.fail_owned(scheduler, queued, lane, work, err);
                return None;
            }
        }
        if work.pending_token.is_none() {
            return self.after_prefill_sample(scheduler, queued, lane, work);
        }
        Some(work)
    }

    fn run_single_lane_decode<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        active: &mut [Option<LaneWork<J>>],
        queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
    ) {
        let Some(work) = active[lane.0].take() else {
            return;
        };
        let Some(mut work) = self.catch_up_decode_lane(scheduler, queued, lane, work) else {
            return;
        };
        let pending_token = work.pending_token.unwrap_or(0);
        let remaining = work.max_tokens.saturating_sub(work.generated.len());
        let use_spec = work.speculates();
        self.catch_up_mtp(&mut work, lane.0);
        // Another lane may be in the middle of its prompt.
        let alone = active.iter().all(Option::is_none);
        let caught_up = use_spec && alone && self.catch_up_drafters(&mut work, lane.0);
        if use_spec && !caught_up {
            match self.runtime.single_lane_spec_step(
                lane.0,
                pending_token,
                remaining,
                &work.sampling,
                &mut work.history,
                &mut work.rng,
            ) {
                Ok(step) => self.apply_spec_step(scheduler, queued, active, lane, work, step),
                Err(err) => self.fail_owned(scheduler, queued, lane, work, err),
            }
            return;
        }

        match self.runtime.decode_lanes_batch(&[lane.0], &[pending_token]) {
            Ok(logits) => {
                let Some(lane_logits) = logits.first().cloned() else {
                    self.fail_owned(
                        scheduler,
                        queued,
                        lane,
                        work,
                        "decode_lanes_batch returned no logits".into(),
                    );
                    return;
                };
                self.apply_sampled_logits(scheduler, queued, active, lane, work, &lane_logits);
            }
            Err(err) => self.fail_owned(scheduler, queued, lane, work, err.message),
        }
    }

    /// Emits the tokens of a speculative step of `lane`, as far as the answer goes.
    fn apply_spec_step<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        queued: &mut Vec<PendingJob<J>>,
        active: &mut [Option<LaneWork<J>>],
        lane: LaneId,
        mut work: LaneWork<J>,
        step: LaneSpecStep,
    ) {
        work.drafted = work.drafted.saturating_add(step.drafted);
        work.accepted = work.accepted.saturating_add(step.accepted);
        work.rounds = work.rounds.saturating_add(step.rounds);
        if step.tokens.is_empty() {
            let err = "speculative step returned no tokens".into();
            self.fail_owned(scheduler, queued, lane, work, err);
            return;
        }
        for token in step.tokens {
            match self.emit_token(&mut work, token, false) {
                Ok(SampleOutcome::Continue(token)) => {
                    if let Err(err) = scheduler.record_decode_token(lane, token, false) {
                        self.fail_owned(scheduler, queued, lane, work, err);
                        return;
                    }
                    work.pending_token = Some(token);
                }
                Ok(SampleOutcome::Finished) => {
                    let last = *work.generated.last().unwrap_or(&token);
                    let _ = scheduler.record_decode_token(lane, last, true);
                    self.complete_lane(scheduler, queued, lane, work);
                    return;
                }
                Ok(SampleOutcome::Cancelled) => {
                    self.cancel_owned(scheduler, queued, lane, work);
                    return;
                }
                Err(err) => {
                    self.fail_owned(scheduler, queued, lane, work, err);
                    return;
                }
            }
        }
        active[lane.0] = Some(work);
    }

    /// One step of all `lanes`, two or more in ascending order. Verifies drafts if at least two of
    /// them have some, and otherwise feeds each one token.
    fn step_lanes<J: BatchJob>(
        &mut self,
        active: &mut [Option<LaneWork<J>>],
        lanes: &[usize],
    ) -> Result<Vec<MultiLaneStep>, NemoChonkBatchError> {
        let drafting = |&&lane: &&usize| {
            let speculates = active[lane].as_ref().is_some_and(LaneWork::speculates);
            speculates && self.runtime.lane_mtp_ready(lane)
        };
        if lanes.iter().filter(drafting).count() < 2 {
            let pending = |&lane: &usize| active[lane].as_ref().and_then(|w| w.pending_token);
            let tokens: Vec<u32> = lanes.iter().map(|l| pending(l).unwrap_or(0)).collect();
            let logits = self.runtime.decode_lanes_batch(lanes, &tokens)?;
            return Ok(logits.into_iter().map(MultiLaneStep::Logits).collect());
        }
        let works = active.iter_mut().enumerate();
        let works = works.filter(|(lane, _)| lanes.contains(lane));
        let mut requests: Vec<_> = works
            .filter_map(|(lane, work)| {
                let work = work.as_mut()?;
                let choose = work.speculates().then(|| LaneChoice {
                    max_steps: work.max_tokens - work.generated.len(),
                    sampling: &work.sampling,
                    history: &mut work.history,
                    rng: &mut work.rng,
                });
                Some(LaneSpecRequest {
                    lane,
                    anchor: work.pending_token.unwrap_or(0),
                    choose,
                })
            })
            .collect();
        let steps = self.runtime.multi_lane_spec_step(&mut requests)?;
        let steps = requests.iter().zip(steps);
        Ok(steps
            .map(|(request, step)| match &request.choose {
                Some(_) => MultiLaneStep::Chosen(step),
                None => MultiLaneStep::Logits(self.runtime.lane_logits(request.lane).to_vec()),
            })
            .collect())
    }

    fn run_batched_decode<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        active: &mut [Option<LaneWork<J>>],
        queued: &mut Vec<PendingJob<J>>,
        lanes: Vec<LaneId>,
    ) {
        let mut live = Vec::new();
        for lane in lanes {
            let Some(work) = active[lane.0].take() else {
                continue;
            };
            let Some(mut work) = self.catch_up_decode_lane(scheduler, queued, lane, work) else {
                continue;
            };
            self.catch_up_mtp(&mut work, lane.0);
            active[lane.0] = Some(work);
            live.push(lane);
        }
        live.sort();
        // Again without each lane that alone keeps the batch from running.
        let steps = loop {
            match live[..] {
                [] => return,
                [lane] => return self.run_single_lane_decode(scheduler, active, queued, lane),
                _ => {}
            }
            let lane_indices: Vec<usize> = live.iter().map(|lane| lane.0).collect();
            let err = match self.step_lanes(active, &lane_indices) {
                Ok(steps) => break steps,
                Err(err) => err,
            };
            let at_fault = live.iter().position(|lane| Some(lane.0) == err.lane);
            let failed = match at_fault {
                Some(at) => vec![live.remove(at)],
                None => std::mem::take(&mut live),
            };
            for lane in failed {
                if let Some(work) = active[lane.0].take() {
                    self.fail_owned(scheduler, queued, lane, work, err.message.clone());
                }
            }
        };
        let mut steps = steps.into_iter();
        for lane in live {
            let step = steps.next();
            let Some(work) = active[lane.0].take() else {
                continue;
            };
            if work.job.is_cancelled() {
                self.cancel_owned(scheduler, queued, lane, work);
                continue;
            }
            match step {
                Some(MultiLaneStep::Chosen(step)) => {
                    self.apply_spec_step(scheduler, queued, active, lane, work, step);
                }
                Some(MultiLaneStep::Logits(logits)) => {
                    self.apply_sampled_logits(scheduler, queued, active, lane, work, &logits);
                }
                None => {
                    let err = "missing batched logits for lane".into();
                    self.fail_owned(scheduler, queued, lane, work, err);
                }
            }
        }
    }

    fn apply_sampled_logits<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        queued: &mut Vec<PendingJob<J>>,
        active: &mut [Option<LaneWork<J>>],
        lane: LaneId,
        mut work: LaneWork<J>,
        logits: &[f32],
    ) {
        match self.sample_and_emit(&mut work, logits) {
            Ok(SampleOutcome::Continue(token)) => {
                if let Err(err) = scheduler.record_decode_token(lane, token, false) {
                    self.fail_owned(scheduler, queued, lane, work, err);
                    return;
                }
                work.pending_token = Some(token);
                active[lane.0] = Some(work);
            }
            Ok(SampleOutcome::Finished) => {
                let last = *work.generated.last().unwrap_or(&0);
                let _ = scheduler.record_decode_token(lane, last, true);
                self.complete_lane(scheduler, queued, lane, work);
            }
            Ok(SampleOutcome::Cancelled) => self.cancel_owned(scheduler, queued, lane, work),
            Err(err) => self.fail_owned(scheduler, queued, lane, work, err),
        }
    }

    fn sample_and_emit<J: BatchJob>(
        &mut self,
        work: &mut LaneWork<J>,
        logits: &[f32],
    ) -> Result<SampleOutcome, String> {
        if work.job.is_cancelled() {
            return Ok(SampleOutcome::Cancelled);
        }
        let vocab = self.runtime.vocab_size();
        let token = sample_next(work, logits, vocab)?;
        self.emit_token(work, token, true)
    }

    fn emit_token<J: BatchJob>(
        &mut self,
        work: &mut LaneWork<J>,
        token: u32,
        record_history: bool,
    ) -> Result<SampleOutcome, String> {
        work.generated.push(token);
        if record_history {
            work.history.push(token);
        }
        if work.ttft_ms.is_none() {
            work.ttft_ms = Some(work.started.elapsed().as_secs_f64() * 1000.0);
        }
        if !work.job.event(work.choice, StreamEvent::OutputTokens(1)) {
            return Ok(SampleOutcome::Cancelled);
        }
        let piece = work.decoder.push(token)?;
        let mut emit = |event| work.job.event(work.choice, event);
        let flow = work.output.push(piece, &mut emit);
        if flow == OutputFlow::Cancelled {
            return Ok(SampleOutcome::Cancelled);
        }
        let mut finished = flow == OutputFlow::Stopped
            || token == self.runtime.eos_token_id()
            || work.generated.len() >= work.max_tokens;
        if let Some(sampler) = &mut work.sampler {
            finished |= sampler.accept(token)?;
        }
        if finished {
            work.output.finish(work.decoder.flush(), &mut emit);
            return Ok(SampleOutcome::Finished);
        }
        Ok(SampleOutcome::Continue(token))
    }

    fn complete_lane<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        work: LaneWork<J>,
    ) {
        let eos = self.runtime.eos_token_id();
        work.job.finish(work.choice, Ok(finish_stats(&work, eos)));
        let _ = scheduler.release_lane(lane);
        // The client has its answer. Its next prompt may leave the reasoning out, and then
        // continues this prompt only. Other lanes do not wait until all is on disk.
        let boundary = work.output.has_reasoning();
        let saved = if scheduler.active_lanes() > 0 {
            self.runtime.persist_lane_async(lane.0, boundary)
        } else {
            self.runtime.persist_lane(lane.0, boundary)
        };
        work.job.record_post_turn_spill(saved.unwrap_or_else(|e| {
            eprintln!("NemoChonk lane {}: cannot save the turn: {e}", lane.0);
            false
        }));
        requeue_next_choice(work.job, work.choice, queued);
    }

    fn cancel_owned<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        _queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        work: LaneWork<J>,
    ) {
        let mut stats = finish_stats(&work, self.runtime.eos_token_id());
        stats.finish_reason = "cancelled".into();
        work.job.finish(work.choice, Ok(stats));
        finish_remaining_choices(&work.job, work.choice);
        // What the lane has of the sequence can serve the next request.
        if !self.runtime.lane_is_valid(lane.0) {
            let _ = self.runtime.reset_lane(lane.0);
        }
        let _ = scheduler.cancel(lane);
        let _ = scheduler.release_lane(lane);
    }

    fn fail_owned<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        work: LaneWork<J>,
        err: String,
    ) {
        if err == "cancelled" {
            self.cancel_owned(scheduler, queued, lane, work);
            return;
        }
        work.job.finish(work.choice, Err(err.clone()));
        finish_remaining_choices_err(&work.job, work.choice, err);
        let _ = self.runtime.reset_lane(lane.0);
        let _ = scheduler.cancel(lane);
        let _ = scheduler.release_lane(lane);
    }
}

impl<R: NemoChonkLaneRuntime> BatchInferenceBackend for NemoChonkMultiLaneBackend<R> {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_batch_size(&self) -> usize {
        self.runtime.num_lanes()
    }

    fn max_seq_len(&self) -> Option<usize> {
        Some(self.runtime.max_seq_len())
    }

    fn worker_start(&mut self) {
        let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
    }

    fn default_reasoning_effort() -> Option<f32>
    where
        Self: Sized,
    {
        Some(0.7)
    }

    fn uses_ordered_chat(&self) -> bool {
        true
    }

    fn request_validator(&self) -> RequestValidator {
        request_validator()
    }

    fn multimodal_rejection(&self) -> Option<&'static str> {
        Some(TEXT_ONLY_REJECT)
    }

    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        let stats = self.runtime.vmm_stats();
        Some(bare_server::VmmMetricsSnapshot {
            reserved_virtual_bytes: stats.reserved_bytes as u64,
            committed_physical_bytes: stats.committed_bytes as u64,
            peak_committed_bytes: stats.peak_committed_bytes as u64,
            denied_total: self.runtime.vmm_denied_total(),
        })
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String>
    where
        Self: Sized,
    {
        match format {
            ResponseFormat::Text | ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_) => {
                Ok(())
            }
        }
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
        self.run_batch_joinable(jobs, &mut |_, _| None);
    }

    fn run_batch_joinable(
        &mut self,
        jobs: Vec<BatchRequest>,
        next: &mut dyn FnMut(&Self, Duration) -> Option<BatchRequest>,
    ) {
        self.drive(jobs, next);
    }
}

trait BatchJob {
    fn params(&self) -> &GenerateParams;
    fn wire(&self) -> Option<&WireChat>;
    fn count_only(&self) -> bool;
    fn choices(&self) -> usize;
    fn is_cancelled(&self) -> bool;
    fn arm_choices(&self) {}
    fn dispatch_choice(&self, _index: usize) -> bool {
        !self.is_cancelled()
    }
    fn choice_params(&self, index: usize) -> GenerateParams;
    fn event(&self, index: usize, event: StreamEvent) -> bool;
    fn finish(&self, index: usize, result: Result<GenerateStats, String>);
    fn finish_count(&self, result: Result<usize, String>);
    /// Whether the turn, which has finished, was written to SSD.
    fn record_post_turn_spill(&self, spilled: bool);
}

impl BatchJob for BatchRequest {
    fn params(&self) -> &GenerateParams {
        &self.params
    }
    fn wire(&self) -> Option<&WireChat> {
        self.wire.as_ref()
    }
    fn count_only(&self) -> bool {
        self.count_only
    }
    fn choices(&self) -> usize {
        self.choices
    }
    fn is_cancelled(&self) -> bool {
        self.is_cancelled()
    }
    fn arm_choices(&self) {
        self.defer_choices();
    }
    fn dispatch_choice(&self, index: usize) -> bool {
        BatchRequest::dispatch_choice(self, index)
    }
    fn choice_params(&self, index: usize) -> GenerateParams {
        self.choice_params(index)
    }
    fn event(&self, index: usize, event: StreamEvent) -> bool {
        self.event(index, event)
    }
    fn finish(&self, index: usize, result: Result<GenerateStats, String>) {
        let _ = BatchRequest::finish(self, index, result);
    }
    fn finish_count(&self, result: Result<usize, String>) {
        BatchRequest::finish_count(self, result);
    }
    fn record_post_turn_spill(&self, spilled: bool) {
        BatchRequest::record_post_turn_spill(self, spilled);
    }
}

struct PendingJob<J> {
    job: J,
    choice: usize,
}

/// A prefix of a prompt that is ready in a lane.
struct LaneReuse {
    lane: usize,
    tokens: usize,
    from_ssd: bool,
}

struct PreparedChoice {
    max_tokens: usize,
    prompt: Vec<u32>,
    sys_snap_len: usize,
    sampling: SamplingParams,
    sampler: Option<LaneSampler>,
    output: OutputStream,
}

/// The grammar, penalties and random numbers of one structured answer, with what they refer to.
struct LaneSampler {
    /// Borrows from the two fields below, which must outlive it.
    sampler: StructuredSampler<'static>,
    _constraints: Arc<Constraints>,
    _vocabulary: Arc<TokenVocabulary>,
}

impl LaneSampler {
    fn new(
        vocabulary: Arc<TokenVocabulary>,
        constraints: Constraints,
        sampling: &SamplingParams,
        prompt: &[u32],
        allow_thinking: bool,
    ) -> Result<Self, String> {
        let constraints = Arc::new(constraints);
        // SAFETY: Both references point into heap allocations that the `Arc`s in this struct keep
        // alive and in place, and nothing mutates what they share. `sampler` is dropped first, and
        // it never leaves this struct, nor does anything with its lifetime.
        let (vocabulary_ref, constraints_ref): (&'static _, &'static _) =
            unsafe { (&*Arc::as_ptr(&vocabulary), &*Arc::as_ptr(&constraints)) };
        let mut sampler = StructuredSampler::for_nemochonk(
            vocabulary_ref,
            constraints_ref,
            sampling.clone(),
            allow_thinking,
        )?;
        sampler.set_history(sampling.history(prompt));
        Ok(Self {
            sampler,
            _constraints: constraints,
            _vocabulary: vocabulary,
        })
    }

    fn next(
        &mut self,
        logits: &[f32],
        vocab: usize,
        sampling: &SamplingParams,
    ) -> Result<u32, String> {
        self.sampler.next(logits, vocab, sampling)
    }

    /// Takes the chosen token and returns whether it ends the answer.
    fn accept(&mut self, token: u32) -> Result<bool, String> {
        Ok(matches!(self.sampler.accept(token)?, StructuredEvent::End))
    }
}

struct LaneWork<J> {
    job: J,
    choice: usize,
    max_tokens: usize,
    prompt: Vec<u32>,
    sys_snap_len: usize,
    sys_snap_saved: bool,
    sampling: SamplingParams,
    /// For structured output. Lives as long as the answer, so that its random numbers go on.
    sampler: Option<LaneSampler>,
    history: TokenHistory,
    rng: Rng,
    decoder: Box<dyn NemoChonkDecoder>,
    output: OutputStream,
    generated: Vec<u32>,
    pending_token: Option<u32>,
    prefill_done: usize,
    cached_tokens: usize,
    ssd_restored: bool,
    started: Instant,
    ttft_ms: Option<f64>,
    drafted: u64,
    accepted: u64,
    rounds: u64,
    /// Leaves the drafters to the idle lane that they follow, or failed to get them.
    undrafted: bool,
    /// Has asked the drafter of all lanes to join. Once is enough.
    mtp_tried: bool,
}

impl<J> LaneWork<J> {
    /// Whether the lane may take several tokens in a step. Structured output chooses each from its
    /// logits, and a stop string may end the answer at any of them.
    fn speculates(&self) -> bool {
        let remaining = self.max_tokens.saturating_sub(self.generated.len());
        self.sampler.is_none() && remaining > 1 && self.sampling.stop.is_empty()
    }
}

/// What one lane got from a step of several.
enum MultiLaneStep {
    /// It drafted, or could have: its tokens are chosen.
    Chosen(LaneSpecStep),
    /// It was fed one token. The next one is chosen from these logits.
    Logits(Vec<f32>),
}

enum SampleOutcome {
    Continue(u32),
    Finished,
    Cancelled,
}

fn exact_append(resident: &[u32], prompt: &[u32]) -> bool {
    !resident.is_empty() && resident.len() < prompt.len() && prompt.starts_with(resident)
}

fn argmax_token(logits: &[f32], vocab: usize) -> u32 {
    let n = vocab.min(logits.len());
    let mut best = 0u32;
    let mut score = f32::NEG_INFINITY;
    for (i, &value) in logits.iter().take(n).enumerate() {
        if value > score {
            score = value;
            best = i as u32;
        }
    }
    best
}

fn sample_next<J>(work: &mut LaneWork<J>, logits: &[f32], vocab: usize) -> Result<u32, String> {
    if let Some(sampler) = &mut work.sampler {
        sampler.next(logits, vocab, &work.sampling)
    } else if work.sampling.is_greedy() {
        Ok(argmax_token(logits, vocab))
    } else {
        Ok(work
            .sampling
            .sample(logits, vocab, &work.history, &mut work.rng))
    }
}

fn finish_stats<J>(work: &LaneWork<J>, eos: u32) -> GenerateStats {
    let ended = work.generated.last() == Some(&eos);
    let drafts = NemoChonkMtpStats {
        drafted_tokens: work.drafted,
        accepted_tokens: work.accepted,
        rounds: work.rounds,
    };
    let mut stats = GenerateStats {
        prompt_tokens: work.prompt.len(),
        cached_tokens: work.cached_tokens,
        completion_tokens: work.generated.len(),
        finish_reason: work.output.finish_reason(ended).into(),
        stop_sequence: work.output.stop_sequence(),
        ttft_ms: work.ttft_ms,
        prefix_cache_hit: Some(work.cached_tokens > 0),
        ssd_restored: work.ssd_restored,
        reasoning_tokens: work.output.reasoning_tokens(),
        ..GenerateStats::default()
    };
    if work.generated.len() > 1 {
        if let Some(ttft) = work.ttft_ms {
            let decode_ms = work.started.elapsed().as_secs_f64() * 1000.0 - ttft;
            if decode_ms > 0.0 {
                stats.decode_tok_s = Some((work.generated.len() - 1) as f64 / (decode_ms / 1000.0));
            }
        }
    }
    if drafts.rounds > 0 {
        stats.accept_rate_pct = Some(accept_rate_pct(drafts));
        stats.mean_k = Some(drafts.drafted_tokens as f64 / drafts.rounds as f64);
        stats.accepted_per_round = Some(drafts.mean_accepted_per_round());
    }
    stats
}

fn finish_cancelled<J: BatchJob>(job: &J, choice: usize, mut stats: GenerateStats) {
    stats.finish_reason = "cancelled".into();
    job.finish(choice, Ok(stats));
}

fn finish_remaining_choices<J: BatchJob>(job: &J, choice: usize) {
    for next in (choice + 1)..job.choices() {
        finish_cancelled(job, next, GenerateStats::default());
    }
}

fn finish_remaining_choices_err<J: BatchJob>(job: &J, choice: usize, err: String) {
    for next in (choice + 1)..job.choices() {
        job.finish(next, Err(err.clone()));
    }
}

fn requeue_next_choice<J: BatchJob>(job: J, choice: usize, queued: &mut Vec<PendingJob<J>>) {
    let next = choice + 1;
    if next < job.choices() {
        if job.is_cancelled() {
            finish_remaining_choices(&job, choice);
        } else {
            queued.push(PendingJob { job, choice: next });
        }
    }
}

fn fail_unstarted<J: BatchJob>(job: &J, err: String) {
    if job.count_only() {
        job.finish_count(Err(err));
    } else {
        job.finish(0, Err(err));
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::tiny_tokenizer;
    use super::*;
    use bare_model::nemochonk_cache::NemoChonkL2Hit;
    use bare_model::nemochonk_protocol::NemoChonkControl;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    #[derive(Clone, Debug, PartialEq)]
    enum Call {
        Reset(usize),
        ReleaseDrafters,
        CatchUp(usize),
        Prefill {
            tokens: Vec<u32>,
        },
        Decode {
            lanes: Vec<usize>,
        },
        Spec {
            lane: usize,
        },
        /// A shared speculative step, and which of its lanes choose their tokens in it.
        SharedSpec {
            lanes: Vec<usize>,
            choosing: Vec<usize>,
        },
        Rewind(usize),
        Restore(usize, NemoChonkPrefixSource),
        Persist(usize, bool),
        PersistAsync(usize, bool),
        /// A poll that found the spill of this lane written.
        Spilled(usize),
        /// Waited for the spill of this lane.
        Flush(usize),
    }

    /// Token sequences that outlive the runtime, as on an SSD.
    type Ssd = Arc<Mutex<Vec<Vec<u32>>>>;

    struct MockRuntime {
        lanes: usize,
        max_seq_len: usize,
        vocab: usize,
        eos: u32,
        fast: bool,
        resident: Vec<Vec<u32>>,
        logits: Vec<Vec<f32>>,
        log: Vec<Call>,
        fail_prefill_lane: Option<usize>,
        /// Has no memory left for another token of this lane.
        full_lane: Option<usize>,
        /// Lanes whose state a failed step left behind.
        broken: Vec<bool>,
        emit: Vec<u32>,
        stats: VmmSlabStats,
        spec_push_history: bool,
        spec_history_seen: Vec<u8>,
        boundary: Vec<Option<Vec<u32>>>,
        l1: Option<Vec<Vec<u32>>>,
        ssd: Option<Ssd>,
        /// The lane and sequences that are on their way to the SSD.
        spilling: Option<(usize, Vec<Vec<u32>>)>,
        /// How many polls the SSD needs for them.
        spill_polls: usize,
        fail_restore: bool,
        /// Fails restores before they touch the lane.
        refuse_restore: bool,
        gpu_drafter: bool,
        fail_catch_up: bool,
        owner: Option<usize>,
        /// The lane that lost the drafters to a batch, and its tokens that they know.
        detached: Option<(usize, usize)>,
        /// Saved sequences that came with the rows of the drafter.
        drafter_rows: Vec<Vec<u32>>,
        /// Whether there is a drafter that knows all lanes, and which it follows.
        mtp: bool,
        mtp_follows: Vec<bool>,
        /// What each lane says before it repeats `emit`.
        script: Vec<VecDeque<u32>>,
    }

    impl MockRuntime {
        fn new(lanes: usize) -> Self {
            let vocab = 32;
            Self {
                lanes,
                max_seq_len: 128,
                vocab,
                eos: 1,
                fast: false,
                resident: vec![Vec::new(); lanes],
                logits: vec![peak_logits(vocab, 10); lanes],
                log: Vec::new(),
                fail_prefill_lane: None,
                full_lane: None,
                broken: vec![false; lanes],
                emit: vec![10; lanes],
                stats: VmmSlabStats {
                    reserved_bytes: 4096,
                    committed_bytes: 1024,
                    peak_committed_bytes: 2048,
                    ..VmmSlabStats::default()
                },
                spec_push_history: true,
                spec_history_seen: Vec::new(),
                boundary: vec![None; lanes],
                l1: None,
                ssd: None,
                spilling: None,
                spill_polls: 0,
                fail_restore: false,
                refuse_restore: false,
                gpu_drafter: false,
                fail_catch_up: false,
                owner: None,
                detached: None,
                drafter_rows: Vec::new(),
                mtp: false,
                mtp_follows: vec![false; lanes],
                script: vec![VecDeque::new(); lanes],
            }
        }

        fn drafters_lose(&mut self, lane: usize) {
            self.owner = self.owner.filter(|&owner| owner != lane);
            self.detached = self.detached.filter(|&(owner, _)| owner != lane);
        }

        fn drafters_follow(&mut self, lane: usize) {
            (self.owner, self.detached) = (Some(lane), None);
        }

        fn next_token(&mut self, lane: usize) -> u32 {
            self.script[lane].pop_front().unwrap_or(self.emit[lane])
        }

        /// Saves `tokens` of `lane` to both tiers and returns whether they are new to the SSD.
        fn save(&mut self, lane: usize, tokens: &[u32]) -> bool {
            self.drafter_rows.retain(|held| held != tokens);
            if self.owner == Some(lane) {
                self.drafter_rows.push(tokens.to_vec());
            }
            if let Some(l1) = &mut self.l1 {
                l1.push(tokens.to_vec());
            }
            let Some(ssd) = &self.ssd else { return false };
            let mut ssd = ssd.lock().unwrap();
            let new = !ssd.iter().any(|held| held == tokens);
            if new {
                ssd.push(tokens.to_vec());
            }
            new
        }

        fn end_spill(&mut self) -> Option<usize> {
            let (lane, saved) = self.spilling.take()?;
            for tokens in saved {
                self.save(lane, &tokens);
            }
            Some(lane)
        }

        fn seed_resident(&mut self, lane: usize, tokens: Vec<u32>) {
            self.resident[lane] = tokens;
        }

        fn set_emit(&mut self, lane: usize, token: u32) {
            self.emit[lane] = token;
            self.logits[lane] = peak_logits(self.vocab, token);
        }
    }

    fn peak_logits(vocab: usize, token: u32) -> Vec<f32> {
        let mut logits = vec![0.0; vocab];
        if (token as usize) < vocab {
            logits[token as usize] = 10.0;
        }
        logits
    }

    impl NemoChonkDrafterState for MockRuntime {
        fn has_gpu_drafter(&self) -> bool {
            self.gpu_drafter
        }
        fn drafter_owner(&self) -> Option<usize> {
            self.owner
        }
        fn boundary_reclaims_drafters(&self, lane: usize) -> bool {
            let boundary = self.boundary[lane].as_ref().map(Vec::len);
            let rows = self.detached.filter(|&(of, _)| of == lane);
            let covered = rows.is_some_and(|(_, synced)| boundary.is_some_and(|b| b <= synced));
            self.owner == Some(lane) || self.owner.is_none() && covered
        }
        fn catch_up_drafters(&mut self, lane: usize) -> Result<bool, String> {
            let tokens = self.resident[lane].len();
            let free = match (self.owner, self.detached) {
                (Some(owner), _) => owner != lane,
                (None, Some((of, rows))) => of != lane && (tokens >= 2048 || rows < 2048),
                (None, None) => true,
            };
            let fits = (1..=32_768).contains(&tokens);
            if !self.gpu_drafter || self.spilling.is_some() || !free || !fits {
                return Ok(false);
            }
            self.log.push(Call::CatchUp(lane));
            (self.owner, self.detached) = (None, None);
            if self.fail_catch_up {
                return Err("no memory".into());
            }
            self.owner = Some(lane);
            Ok(true)
        }
        fn lane_has_mtp(&self, lane: usize) -> bool {
            self.mtp && self.mtp_follows[lane]
        }
        fn lane_mtp_ready(&self, lane: usize) -> bool {
            self.lane_has_mtp(lane)
        }
        fn catch_up_lane_mtp(&mut self, lane: usize) -> Result<bool, String> {
            if !self.mtp || self.mtp_follows[lane] {
                return Ok(false);
            }
            self.log.push(Call::CatchUp(lane));
            if self.fail_catch_up {
                return Err("no memory".into());
            }
            self.mtp_follows[lane] = true;
            Ok(true)
        }
        /// Every lane that chooses takes up to three tokens.
        fn multi_lane_spec_step(
            &mut self,
            requests: &mut [LaneSpecRequest<'_>],
        ) -> Result<Vec<LaneSpecStep>, NemoChonkBatchError> {
            let lanes: Vec<usize> = requests.iter().map(|r| r.lane).collect();
            assert!(lanes.len() > 1 && lanes.is_sorted(), "{lanes:?}");
            if let Some(lane) = self.full_lane.filter(|lane| lanes.contains(lane)) {
                return Err(NemoChonkBatchError {
                    lane: Some(lane),
                    message: "no memory".into(),
                });
            }
            let choosing = requests.iter().filter(|r| r.choose.is_some());
            self.log.push(Call::SharedSpec {
                choosing: choosing.map(|r| r.lane).collect(),
                lanes,
            });
            let mut steps = Vec::new();
            for request in requests {
                let lane = request.lane;
                self.resident[lane].push(request.anchor);
                let Some(choice) = &mut request.choose else {
                    let next = self.next_token(lane);
                    self.logits[lane] = peak_logits(self.vocab, next);
                    steps.push(LaneSpecStep::default());
                    continue;
                };
                let count = choice.max_steps.min(3);
                let tokens: Vec<u32> = (0..count).map(|_| self.next_token(lane)).collect();
                choice.history.extend(&tokens);
                self.resident[lane].extend(&tokens[..count - 1]);
                steps.push(LaneSpecStep {
                    tokens,
                    drafted: 3,
                    accepted: count as u64 - 1,
                    rounds: 1,
                });
            }
            Ok(steps)
        }
    }

    /// Drafter ownership changes as in `NemoChonkMultiLaneEngine`.
    impl NemoChonkLaneRuntime for MockRuntime {
        fn num_lanes(&self) -> usize {
            self.lanes
        }
        fn max_seq_len(&self) -> usize {
            self.max_seq_len
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn eos_token_id(&self) -> u32 {
            self.eos
        }
        fn fast_prefill(&self) -> bool {
            self.fast
        }
        fn vmm_stats(&self) -> VmmSlabStats {
            self.stats
        }
        fn vmm_denied_total(&self) -> u64 {
            3
        }
        fn lane_is_valid(&self, lane: usize) -> bool {
            !self.broken[lane]
        }
        fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
            self.log.push(Call::Reset(lane));
            self.broken[lane] = false;
            self.drafters_lose(lane);
            self.mtp_follows[lane] = false;
            self.resident[lane].clear();
            self.boundary[lane] = None;
            Ok(())
        }
        fn capture_lane_prompt_boundary(&mut self, lane: usize) -> Result<(), String> {
            self.boundary[lane] = Some(self.resident[lane].clone());
            Ok(())
        }
        fn lane_prompt_boundary_tokens(&self, lane: usize) -> Option<&[u32]> {
            self.boundary[lane].as_deref()
        }
        fn rewind_lane_to_prompt_boundary(
            &mut self,
            lane: usize,
            prompt: &[u32],
        ) -> Result<Option<usize>, String> {
            let boundary = self.boundary[lane].clone();
            let Some(boundary) = boundary.filter(|b| exact_append(b, prompt)) else {
                return Ok(None);
            };
            self.log.push(Call::Rewind(lane));
            if self.boundary_reclaims_drafters(lane) {
                self.drafters_follow(lane);
            }
            self.resident[lane] = boundary;
            Ok(Some(self.resident[lane].len()))
        }
        fn stored_prefixes(&mut self, prompt: &[u32]) -> Vec<(usize, NemoChonkPrefixSource)> {
            self.flush_pending_spills();
            let best = |held: &[Vec<u32>]| {
                let fits = held
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| exact_append(t, prompt));
                fits.map(|(at, t)| (t.len(), at)).max()
            };
            let l1 = self.l1.as_deref().and_then(best);
            let l1 = l1.map(|(n, at)| (n, NemoChonkPrefixSource::L1(at)));
            let l2 = self.ssd.as_ref().and_then(|ssd| best(&ssd.lock().unwrap()));
            let l2 = l2.map(|(tokens, at)| {
                let hit = NemoChonkL2Hit {
                    tokens,
                    ckpt_id: None,
                    lru_id: Some(at as u64),
                };
                (tokens, NemoChonkPrefixSource::L2(hit))
            });
            l1.into_iter().chain(l2).collect()
        }
        fn restore_lane(
            &mut self,
            lane: usize,
            source: NemoChonkPrefixSource,
        ) -> Result<usize, String> {
            self.log.push(Call::Restore(lane, source));
            self.drafters_lose(lane);
            self.mtp_follows[lane] = false;
            if self.refuse_restore {
                return Err("refused".into());
            }
            self.resident[lane].clear();
            self.boundary[lane] = None;
            if self.fail_restore {
                return Err("damaged".into());
            }
            self.resident[lane] = match source {
                NemoChonkPrefixSource::L1(at) => self.l1.as_ref().unwrap()[at].clone(),
                NemoChonkPrefixSource::L2(hit) => {
                    let at = hit.lru_id.unwrap() as usize;
                    self.ssd.as_ref().unwrap().lock().unwrap()[at].clone()
                }
                live => return Err(format!("{live:?} is not stored")),
            };
            let rows = self.drafter_rows.contains(&self.resident[lane]);
            if self.gpu_drafter && self.owner.is_none() {
                self.detached = None;
                self.owner = rows.then_some(lane);
            }
            Ok(self.resident[lane].len())
        }
        fn persist_lane(&mut self, lane: usize, boundary: bool) -> Result<bool, String> {
            self.flush_pending_spills();
            self.log.push(Call::Persist(lane, boundary));
            let mut spilled = self.save(lane, &self.resident[lane].clone());
            if let Some(tokens) = self.boundary[lane].clone().filter(|_| boundary) {
                spilled |= self.save(lane, &tokens);
            }
            Ok(spilled)
        }
        fn persist_lane_async(&mut self, lane: usize, boundary: bool) -> Result<bool, String> {
            self.flush_pending_spills();
            self.log.push(Call::PersistAsync(lane, boundary));
            let mut saved = vec![self.resident[lane].clone()];
            saved.extend(self.boundary[lane].clone().filter(|_| boundary));
            self.spilling = self.ssd.is_some().then_some((lane, saved));
            Ok(self.spilling.is_some())
        }
        fn poll_pending_spills(&mut self) {
            if self.spilling.is_some() && self.spill_polls > 0 {
                self.spill_polls -= 1;
            } else if let Some(lane) = self.end_spill() {
                self.log.push(Call::Spilled(lane));
            }
        }
        fn flush_pending_spills(&mut self) {
            if let Some(lane) = self.end_spill() {
                self.log.push(Call::Flush(lane));
            }
        }
        fn release_drafters(&mut self) {
            self.log.push(Call::ReleaseDrafters);
            self.owner = None;
        }
        fn lane_resident_tokens(&self, lane: usize) -> &[u32] {
            &self.resident[lane]
        }
        fn prefill_lane_chunk(
            &mut self,
            lane: usize,
            tokens: &[u32],
            predict: bool,
        ) -> Result<(), String> {
            if self.fail_prefill_lane == Some(lane) {
                return Err(format!("prefill failed on lane {lane}"));
            }
            self.log.push(Call::Prefill {
                tokens: tokens.to_vec(),
            });
            if self.gpu_drafter && self.owner.is_none() && self.resident[lane].is_empty() {
                self.drafters_follow(lane);
            }
            self.mtp_follows[lane] |= self.mtp && self.resident[lane].is_empty();
            self.resident[lane].extend_from_slice(tokens);
            if predict {
                let next = self.next_token(lane);
                self.logits[lane] = peak_logits(self.vocab, next);
            }
            Ok(())
        }
        fn lane_logits(&self, lane: usize) -> &[f32] {
            &self.logits[lane]
        }
        fn decode_lanes_batch(
            &mut self,
            lanes: &[usize],
            tokens: &[u32],
        ) -> Result<Vec<Vec<f32>>, NemoChonkBatchError> {
            if let Some(lane) = self.full_lane.filter(|lane| lanes.contains(lane)) {
                return Err(NemoChonkBatchError {
                    lane: Some(lane),
                    message: "no memory".into(),
                });
            }
            self.log.push(Call::Decode {
                lanes: lanes.to_vec(),
            });
            let missed = |owner: &usize| lanes.len() > 1 && lanes.contains(owner);
            if let Some(owner) = self.owner.take_if(|owner| missed(owner)) {
                self.detached = Some((owner, self.resident[owner].len()));
            }
            let mut out = Vec::new();
            for (&lane, &token) in lanes.iter().zip(tokens.iter()) {
                self.resident[lane].push(token);
                let next = self.next_token(lane);
                self.logits[lane] = peak_logits(self.vocab, next);
                out.push(self.logits[lane].clone());
            }
            Ok(out)
        }
        fn single_lane_spec_step(
            &mut self,
            lane: usize,
            anchor: u32,
            max_steps: usize,
            _sampling: &SamplingParams,
            history: &mut TokenHistory,
            _rng: &mut Rng,
        ) -> Result<LaneSpecStep, String> {
            self.log.push(Call::Spec { lane });
            self.spec_history_seen.push(history.state(25));
            self.resident[lane].push(anchor);
            let n = max_steps.clamp(1, 2);
            let mut tokens = Vec::new();
            for offset in 0..n {
                let token = if self.spec_push_history {
                    self.next_token(lane)
                } else {
                    25 + offset as u32
                };
                tokens.push(token);
                if self.spec_push_history {
                    history.push(token);
                }
            }
            if let Some((_last, rest)) = tokens.split_last() {
                self.resident[lane].extend_from_slice(rest);
            }
            self.logits[lane] = peak_logits(self.vocab, self.emit[lane]);
            Ok(LaneSpecStep {
                drafted: n as u64,
                accepted: n as u64,
                rounds: 1,
                tokens,
            })
        }
    }

    struct TinyCodec;

    impl NemoChonkCodec for TinyCodec {
        fn encode_request(
            &self,
            params: &GenerateParams,
            _wire: Option<&WireChat>,
        ) -> Result<Vec<u32>, String> {
            if let Some(ids) = &params.prompt_ids {
                return Ok(ids.clone());
            }
            if params.prompt.is_empty() {
                return Err("empty NemoChonk prompt".into());
            }
            Ok(params
                .prompt
                .bytes()
                .map(|b| u32::from(b) % 30 + 2)
                .collect())
        }
        fn decoder(&self) -> Box<dyn NemoChonkDecoder> {
            Box::new(TinyDecoder)
        }
        fn vocabulary(&self) -> Result<Arc<TokenVocabulary>, String> {
            Err("no vocabulary".into())
        }
    }

    struct TinyDecoder;

    const THINK: u32 = 30;
    const END_THINK: u32 = 31;

    impl NemoChonkDecoder for TinyDecoder {
        fn push(&mut self, token: u32) -> Result<OutputPiece, String> {
            let control = match token {
                0 | 1 => return Ok(OutputPiece::default()),
                THINK => Some(NemoChonkControl::Think),
                END_THINK => Some(NemoChonkControl::EndThink),
                _ => None,
            };
            let ch = char::from_u32(96 + (token % 26)).unwrap_or('?');
            let text = control.map_or_else(|| ch.to_string(), |_| String::new());
            Ok(OutputPiece { text, control })
        }
        fn flush(&mut self) -> String {
            String::new()
        }
    }

    #[derive(Clone)]
    struct TestJob {
        params: GenerateParams,
        count_only: bool,
        cancelled: Arc<AtomicBool>,
        cancel_after_outputs: usize,
        cancel_after_prefills: usize,
        events: Arc<Mutex<Vec<StreamEvent>>>,
        result: Arc<Mutex<Option<Result<GenerateStats, String>>>>,
        count: Arc<Mutex<Option<Result<usize, String>>>>,
        spilled: Arc<Mutex<Option<bool>>>,
    }

    impl TestJob {
        fn generate(prompt_ids: Vec<u32>, max_tokens: usize) -> Self {
            Self {
                params: GenerateParams {
                    prompt_ids: Some(prompt_ids),
                    max_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    repetition_penalty: 1.0,
                    ..GenerateParams::default()
                },
                count_only: false,
                cancelled: Arc::new(AtomicBool::new(false)),
                cancel_after_outputs: 0,
                cancel_after_prefills: 0,
                events: Arc::new(Mutex::new(Vec::new())),
                result: Arc::new(Mutex::new(None)),
                count: Arc::new(Mutex::new(None)),
                spilled: Arc::new(Mutex::new(None)),
            }
        }

        fn text(&self) -> String {
            self.events
                .lock()
                .unwrap()
                .iter()
                .filter_map(|event| match event {
                    StreamEvent::Content(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        }

        fn stats(&self) -> GenerateStats {
            self.result
                .lock()
                .unwrap()
                .clone()
                .expect("job finished")
                .expect("job succeeded")
        }
    }

    impl BatchJob for TestJob {
        fn params(&self) -> &GenerateParams {
            &self.params
        }
        fn wire(&self) -> Option<&WireChat> {
            None
        }
        fn count_only(&self) -> bool {
            self.count_only
        }
        fn choices(&self) -> usize {
            1
        }
        fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::Relaxed)
        }
        fn choice_params(&self, _index: usize) -> GenerateParams {
            self.params.clone()
        }
        fn event(&self, _index: usize, event: StreamEvent) -> bool {
            if self.is_cancelled() {
                return false;
            }
            let output = matches!(event, StreamEvent::OutputTokens(_));
            let prefill = matches!(event, StreamEvent::PrefillTokens(_));
            self.events.lock().unwrap().push(event);
            if output && self.cancel_after_outputs > 0 {
                let outputs = self
                    .events
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|event| matches!(event, StreamEvent::OutputTokens(_)))
                    .count();
                if outputs >= self.cancel_after_outputs {
                    self.cancelled.store(true, Ordering::Relaxed);
                    return false;
                }
            }
            if prefill && self.cancel_after_prefills > 0 {
                let prefills = self
                    .events
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|event| matches!(event, StreamEvent::PrefillTokens(_)))
                    .count();
                if prefills >= self.cancel_after_prefills {
                    self.cancelled.store(true, Ordering::Relaxed);
                    return false;
                }
            }
            true
        }
        fn finish(&self, _index: usize, result: Result<GenerateStats, String>) {
            *self.result.lock().unwrap() = Some(result);
        }
        fn finish_count(&self, result: Result<usize, String>) {
            *self.count.lock().unwrap() = Some(result);
        }
        fn record_post_turn_spill(&self, spilled: bool) {
            assert!(
                self.result.lock().unwrap().is_some(),
                "the answer comes first"
            );
            *self.spilled.lock().unwrap() = Some(spilled);
        }
    }

    fn backend(lanes: usize) -> NemoChonkMultiLaneBackend<MockRuntime> {
        NemoChonkMultiLaneBackend::new(
            MockRuntime::new(lanes),
            Arc::new(TinyCodec),
            "nemochonk-test".into(),
        )
        .expect("backend")
    }

    fn drive(backend: &mut NemoChonkMultiLaneBackend<MockRuntime>, jobs: Vec<TestJob>) {
        backend.drive(jobs, &mut |_, _| None);
    }

    #[test]
    fn nemochonk_multilane_solo_request_uses_speculative_path() {
        let mut backend = backend(2);
        backend.runtime_mut().set_emit(0, 10);
        let job = TestJob::generate(vec![4, 5, 6], 4);
        let probe = job.clone();
        drive(&mut backend, vec![job]);
        let stats = probe.stats();
        assert!(stats.accept_rate_pct.is_some(), "{stats:?}");
        assert!(stats.mean_k.is_some());
        assert!(stats.accepted_per_round.is_some());
        assert!(backend
            .runtime()
            .log
            .iter()
            .any(|call| matches!(call, Call::Spec { .. })));
        assert_eq!(stats.completion_tokens, 4);
        assert!(!probe.text().is_empty());
    }

    #[test]
    fn nemochonk_multilane_two_lanes_decode_sorted_without_crosstalk() {
        let mut backend = backend(2);
        backend.runtime_mut().set_emit(0, 10);
        backend.runtime_mut().set_emit(1, 11);
        let a = TestJob::generate(vec![4, 5], 16);
        let b = TestJob::generate(vec![7, 8], 16);
        let pa = a.clone();
        let pb = b.clone();
        drive(&mut backend, vec![a, b]);
        assert_eq!(pa.text(), "j".repeat(16));
        assert_eq!(pb.text(), "k".repeat(16));
        let batched = backend.runtime().log.iter().any(|call| match call {
            Call::Decode { lanes, .. } => lanes.as_slice() == [0, 1],
            _ => false,
        });
        assert!(
            batched,
            "expected sorted batched decode, log={:?}",
            backend.runtime().log
        );
    }

    /// Steps of several lanes at once, in order.
    fn joint_steps(runtime: &MockRuntime) -> Vec<Call> {
        let joint = |call: &&Call| match call {
            Call::Decode { lanes } => lanes.len() > 1,
            Call::SharedSpec { .. } => true,
            _ => false,
        };
        runtime.log.iter().filter(joint).cloned().collect()
    }

    fn mtp_backend(lanes: usize) -> NemoChonkMultiLaneBackend<MockRuntime> {
        let mut backend = backend(lanes);
        backend.runtime_mut().mtp = true;
        backend
    }

    /// Tokens of an answer that is not over before the other lanes have read their prompts.
    const LONG_ANSWER: usize = 60;

    fn shared(lanes: &[usize], choosing: &[usize]) -> Call {
        Call::SharedSpec {
            lanes: lanes.to_vec(),
            choosing: choosing.to_vec(),
        }
    }

    /// The answers of 2 to 4 lanes are those of each alone, and joint steps are speculative but for
    /// the last token of an answer.
    #[test]
    fn nemochonk_multilane_lanes_share_speculative_steps() {
        for lanes in 2..=4 {
            let answer =
                |lane: usize| (0..LONG_ANSWER).map(move |i| (2 + (i * 7 + lane * 3) % 24) as u32);
            let job = |lane: usize| TestJob::generate(vec![2 + lane as u32; 3 + lane], LONG_ANSWER);
            let text = |lane: usize, mtp: bool| {
                let mut backend = backend(1);
                backend.runtime_mut().mtp = mtp;
                backend.runtime_mut().script[0] = answer(lane).collect();
                let job = job(lane);
                drive(&mut backend, vec![job.clone()]);
                job.text()
            };
            let mut backend = mtp_backend(lanes);
            for lane in 0..lanes {
                backend.runtime_mut().script[lane] = answer(lane).collect();
            }
            let jobs: Vec<TestJob> = (0..lanes).map(job).collect();
            drive(&mut backend, jobs.clone());
            for (lane, job) in jobs.iter().enumerate() {
                assert_eq!(job.text(), text(lane, false), "lane {lane} of {lanes}");
                assert_eq!(job.stats().completion_tokens, LONG_ANSWER);
            }
            let steps = joint_steps(backend.runtime());
            assert!(!steps.is_empty());
            // A lane with one token left has no use for drafts, and then another one may be alone.
            let plain = steps.iter().filter(|s| matches!(s, Call::Decode { .. }));
            assert!(plain.count() < lanes, "{steps:?}");
            let all: Vec<usize> = (0..lanes).collect();
            assert!(steps.contains(&shared(&all, &all)), "{steps:?}");
        }
    }

    /// Without two lanes that can draft, joint steps are plain: no drafter, or all but one have a
    /// stop string.
    #[test]
    fn nemochonk_multilane_falls_back_to_plain_batches() {
        for (mtp, stops) in [(false, 0), (true, 1), (true, 2)] {
            let mut backend = backend(2);
            backend.runtime_mut().mtp = mtp;
            let jobs = [0, 1].map(|lane| {
                let mut job = TestJob::generate(vec![2, 3, 4 + lane], LONG_ANSWER);
                if (lane as usize) < stops {
                    job.params.stop = vec!["#".into()];
                }
                job
            });
            drive(&mut backend, jobs.to_vec());
            for job in &jobs {
                assert_eq!(job.stats().completion_tokens, LONG_ANSWER);
            }
            let steps = joint_steps(backend.runtime());
            let plain = Call::Decode { lanes: vec![0, 1] };
            assert!(!steps.is_empty());
            assert!(
                steps.iter().all(|s| *s == plain),
                "{mtp} {stops}: {steps:?}"
            );
        }
    }

    /// A lane that chooses token by token is fed in the shared pass of the others, and its stop
    /// string still cuts at the right place.
    #[test]
    fn nemochonk_multilane_stop_lane_shares_the_pass() {
        let mut backend = mtp_backend(3);
        let script = (0..20).map(|_| 3).chain([4, 5, 6, 7]);
        backend.runtime_mut().script[1] = script.collect();
        let jobs = [0, 1, 2].map(|lane| TestJob::generate(vec![2, 3, 4 + lane], LONG_ANSWER));
        let mut jobs = jobs.to_vec();
        jobs[1].params.stop = vec!["ef".into()];
        drive(&mut backend, jobs.clone());
        assert_eq!(jobs[1].text(), "c".repeat(20) + "d");
        for lane in [0, 2] {
            assert_eq!(jobs[lane].stats().completion_tokens, LONG_ANSWER);
        }
        let steps = joint_steps(backend.runtime());
        assert!(steps.contains(&shared(&[0, 1, 2], &[0, 2])), "{steps:?}");
    }

    /// A lane that cannot take another token fails alone; the others go on drafting.
    #[test]
    fn nemochonk_multilane_shared_step_fails_only_the_lane_at_fault() {
        let mut backend = mtp_backend(3);
        backend.runtime_mut().full_lane = Some(1);
        let jobs = [0, 1, 2].map(|lane| TestJob::generate(vec![2, 3, 4 + lane], LONG_ANSWER));
        drive(&mut backend, jobs.to_vec());
        let failed = jobs[1].result.lock().unwrap().clone().unwrap();
        assert!(failed.unwrap_err().contains("no memory"));
        for lane in [0, 2] {
            assert_eq!(jobs[lane].stats().completion_tokens, LONG_ANSWER);
        }
        assert!(joint_steps(backend.runtime()).contains(&shared(&[0, 2], &[0, 2])));
    }

    /// A lane that the drafter does not know, as after a restore without its rows, gets it once,
    /// while the other goes on. If that fails, both decode plainly, and it is not tried again.
    #[test]
    fn nemochonk_multilane_lane_without_mtp_catches_up_beside_others() {
        for fails in [false, true] {
            let mut backend = mtp_backend(2);
            backend.runtime_mut().fail_catch_up = fails;
            // Continues what the lane holds, which the drafter never saw.
            backend.runtime_mut().seed_resident(1, vec![9, 8, 7]);
            let jobs = [vec![9, 8, 7, 6], vec![2, 3, 4]].map(|p| TestJob::generate(p, 12));
            drive(&mut backend, jobs.to_vec());
            for job in &jobs {
                assert_eq!(job.stats().completion_tokens, 12);
            }
            let runtime = backend.runtime();
            let catch_ups = runtime.log.iter().filter(|c| matches!(c, Call::CatchUp(_)));
            assert_eq!(
                catch_ups.collect::<Vec<_>>(),
                [&Call::CatchUp(1)],
                "{fails}"
            );
            let steps = joint_steps(runtime);
            let speculative = steps.contains(&shared(&[0, 1], &[0, 1]));
            assert_eq!(speculative, !fails, "{steps:?}");
        }
    }

    #[test]
    fn nemochonk_multilane_three_lanes_batch_cleanly() {
        let mut backend = backend(3);
        backend.runtime_mut().set_emit(0, 10);
        backend.runtime_mut().set_emit(1, 11);
        backend.runtime_mut().set_emit(2, 12);
        let jobs: Vec<_> = (0..3)
            .map(|i| TestJob::generate(vec![4 + i as u32, 5], 16))
            .collect();
        let probes = jobs.to_vec();
        drive(&mut backend, jobs);
        assert_eq!(probes[0].text(), "j".repeat(16));
        assert_eq!(probes[1].text(), "k".repeat(16));
        assert_eq!(probes[2].text(), "l".repeat(16));
        assert!(backend.runtime().log.iter().any(|call| match call {
            Call::Decode { lanes, .. } => lanes.as_slice() == [0, 1, 2],
            _ => false,
        }));
    }

    #[test]
    fn nemochonk_multilane_four_lanes_batch_cleanly() {
        let mut backend = backend(4);
        for lane in 0..4 {
            backend.runtime_mut().set_emit(lane, 10 + lane as u32);
        }
        let jobs: Vec<_> = (0..4)
            .map(|i| TestJob::generate(vec![4 + i as u32, 6], 24))
            .collect();
        let probes = jobs.to_vec();
        drive(&mut backend, jobs);
        assert_eq!(probes[0].text(), "j".repeat(24));
        assert_eq!(probes[1].text(), "k".repeat(24));
        assert_eq!(probes[2].text(), "l".repeat(24));
        assert_eq!(probes[3].text(), "m".repeat(24));
        assert!(backend.runtime().log.iter().any(|call| match call {
            Call::Decode { lanes, .. } => lanes.as_slice() == [0, 1, 2, 3],
            _ => false,
        }));
    }

    #[test]
    fn nemochonk_multilane_joinable_request_joins_mid_decode() {
        let mut backend = backend(2);
        backend.runtime_mut().set_emit(0, 10);
        backend.runtime_mut().set_emit(1, 11);
        let first = TestJob::generate(vec![4, 5, 6], 16);
        let second = TestJob::generate(vec![7, 8], 12);
        let p1 = first.clone();
        let p2 = second.clone();
        let mut queued = Some(second);
        backend.drive(vec![first], &mut |_, _| queued.take());
        assert_eq!(p1.stats().completion_tokens, 16);
        assert_eq!(p2.stats().completion_tokens, 12);
        assert!(p1.text().chars().all(|c| c == 'j'));
        assert!(p2.text().chars().all(|c| c == 'k'));
        let log = &backend.runtime().log;
        let batched_at = log.iter().rposition(
            |call| matches!(call, Call::Decode { lanes, .. } if lanes.as_slice() == [0, 1]),
        );
        assert!(batched_at.is_some(), "expected 2-lane decode, log={log:?}");
        assert!(
            log.iter()
                .skip(batched_at.unwrap() + 1)
                .any(|call| matches!(call, Call::Spec { lane: 1, .. })),
            "request #2 should resume solo speculative decode, log={log:?}"
        );
    }

    #[test]
    fn nemochonk_multilane_exact_append_skips_prefix_without_reset() {
        let mut backend = backend(1);
        backend.runtime_mut().seed_resident(0, vec![4, 5, 6]);
        backend.runtime_mut().set_emit(0, 10);
        let job = TestJob::generate(vec![4, 5, 6, 7], 2);
        let probe = job.clone();
        drive(&mut backend, vec![job]);
        assert_eq!(probe.stats().cached_tokens, 3);
        let resets = backend
            .runtime()
            .log
            .iter()
            .filter(|call| matches!(call, Call::Reset(0)))
            .count();
        assert_eq!(resets, 0, "log={:?}", backend.runtime().log);
        let prefills: Vec<_> = backend
            .runtime()
            .log
            .iter()
            .filter_map(|call| match call {
                Call::Prefill { tokens, .. } => Some(tokens.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(prefills, vec![vec![7]]);
    }

    #[test]
    fn nemochonk_multilane_diverged_prompt_resets_and_prefills_from_zero() {
        let mut backend = backend(1);
        backend.runtime_mut().seed_resident(0, vec![4, 5, 6]);
        backend.runtime_mut().set_emit(0, 10);
        let job = TestJob::generate(vec![4, 9, 9], 2);
        drive(&mut backend, vec![job]);
        assert!(backend
            .runtime()
            .log
            .iter()
            .any(|call| matches!(call, Call::Reset(0))));
        let first_prefill = backend.runtime().log.iter().find_map(|call| match call {
            Call::Prefill { tokens, .. } => Some(tokens.clone()),
            _ => None,
        });
        assert_eq!(first_prefill, Some(vec![4, 9, 9]));
    }

    #[test]
    fn nemochonk_multilane_equal_or_shorter_prompt_resets() {
        let mut backend = backend(1);
        backend.runtime_mut().seed_resident(0, vec![4, 5, 6, 7]);
        backend.runtime_mut().set_emit(0, 10);
        let job = TestJob::generate(vec![4, 5, 6], 2);
        drive(&mut backend, vec![job]);
        assert!(backend
            .runtime()
            .log
            .iter()
            .any(|call| matches!(call, Call::Reset(0))));
        let first_prefill = backend.runtime().log.iter().find_map(|call| match call {
            Call::Prefill { tokens, .. } => Some(tokens.clone()),
            _ => None,
        });
        assert_eq!(first_prefill, Some(vec![4, 5, 6]));
    }

    #[test]
    fn nemochonk_multilane_cancel_mid_prefill_releases_only_that_lane() {
        let mut backend = NemoChonkMultiLaneBackend::with_policy(
            MockRuntime::new(2),
            Arc::new(TinyCodec),
            "nemochonk-test".into(),
            BatchPolicy {
                max_lanes: 2,
                prefill_chunk_tokens: 4,
                decode_priority_steps: 4,
            },
        )
        .expect("backend");
        backend.runtime_mut().set_emit(0, 11);
        backend.runtime_mut().set_emit(1, 11);
        let mut cancel = TestJob::generate((2..22).collect(), 8);
        cancel.cancel_after_prefills = 1;
        let sibling = TestJob::generate(vec![7, 8], 8);
        let probe = sibling.clone();
        drive(&mut backend, vec![cancel.clone(), sibling]);
        assert_eq!(cancel.stats().finish_reason, "cancelled");
        assert_eq!(probe.stats().completion_tokens, 8);
        assert_eq!(probe.text(), "k".repeat(8));
        assert!(backend
            .runtime()
            .log
            .iter()
            .any(|call| matches!(call, Call::Reset(0) | Call::Reset(1))));
    }

    #[test]
    fn nemochonk_multilane_cancel_mid_decode_releases_only_that_lane() {
        let mut backend = backend(2);
        backend.runtime_mut().set_emit(0, 10);
        backend.runtime_mut().set_emit(1, 11);
        let mut cancel = TestJob::generate(vec![4, 5], 16);
        cancel.cancel_after_outputs = 3;
        let sibling = TestJob::generate(vec![7, 8], 12);
        let probe = sibling.clone();
        drive(&mut backend, vec![cancel.clone(), sibling]);
        assert_eq!(cancel.stats().finish_reason, "cancelled");
        assert_eq!(probe.stats().completion_tokens, 12);
        assert_eq!(probe.text(), "k".repeat(12));
    }

    #[test]
    fn nemochonk_multilane_per_lane_sampling_max_tokens_and_stop() {
        let mut backend = backend(2);
        backend.runtime_mut().set_emit(0, 10);
        backend.runtime_mut().set_emit(1, 11);
        let mut a = TestJob::generate(vec![4, 5], 2);
        a.params.stop = vec!["j".into()];
        a.params.temperature = 0.0;
        let mut b = TestJob::generate(vec![7, 8], 4);
        b.params.seed = Some(7);
        b.params.top_k = 8;
        let pa = a.clone();
        let pb = b.clone();
        drive(&mut backend, vec![a, b]);
        assert_eq!(pa.stats().completion_tokens, 1);
        assert_eq!(pa.stats().finish_reason, "stop");
        assert_eq!(pa.stats().stop_sequence.as_deref(), Some("j"));
        assert_eq!(pa.text(), "");
        assert_eq!(pb.stats().completion_tokens, 4);
        assert_eq!(pb.text(), "kkkk");
    }

    #[test]
    fn nemochonk_multilane_count_only_skips_lanes() {
        let mut backend = backend(2);
        let mut job = TestJob::generate(vec![4, 5, 6, 7], 3);
        job.count_only = true;
        let probe = job.clone();
        drive(&mut backend, vec![job]);
        assert_eq!(*probe.count.lock().unwrap(), Some(Ok(4)));
        assert!(backend.runtime().log.is_empty());
        assert!(probe.result.lock().unwrap().is_none());
    }

    #[test]
    fn nemochonk_multilane_error_isolation_fails_only_one_lane() {
        let mut backend = backend(2);
        backend.runtime_mut().fail_prefill_lane = Some(0);
        backend.runtime_mut().set_emit(1, 11);
        let bad = TestJob::generate(vec![4, 5], 3);
        let good = TestJob::generate(vec![7, 8], 3);
        let pb = good.clone();
        drive(&mut backend, vec![bad.clone(), good]);
        assert!(bad.result.lock().unwrap().as_ref().unwrap().is_err());
        assert_eq!(pb.stats().completion_tokens, 3);
        assert_eq!(pb.text(), "kkk");
    }

    #[test]
    fn nemochonk_multilane_stop_string_across_tokens_is_cut_out() {
        // `j`, then `kl`.
        for (stop, text, reason) in [("kl", "j", "stop"), ("lx", "jkl", "length")] {
            let mut backend = backend(1);
            backend.runtime_mut().script[0] = [10, 11, 12].into();
            let mut job = TestJob::generate(vec![4, 5], 3);
            job.params.stop = vec![stop.into()];
            drive(&mut backend, vec![job.clone()]);
            assert_eq!(job.text(), text);
            assert_eq!(job.stats().finish_reason, reason);
            let matched = (reason == "stop").then_some(stop);
            assert_eq!(job.stats().stop_sequence.as_deref(), matched);
        }
    }

    #[test]
    fn nemochonk_multilane_eos_as_the_last_allowed_token_is_a_stop() {
        for (last, reason) in [(1, "stop"), (12, "length")] {
            for spec in [true, false] {
                let mut backend = backend(1);
                backend.runtime_mut().script[0] = [10, 11, last].into();
                let mut job = TestJob::generate(vec![4, 5], 3);
                if !spec {
                    job.params.stop = vec!["unused".into()];
                }
                drive(&mut backend, vec![job.clone()]);
                assert_eq!(job.stats().completion_tokens, 3);
                assert_eq!(job.stats().finish_reason, reason, "spec={spec}");
            }
        }
    }

    #[test]
    fn nemochonk_multilane_full_lane_fails_alone() {
        for lanes in [2, 3] {
            let mut backend = backend(lanes);
            backend.runtime_mut().full_lane = Some(0);
            let jobs: Vec<_> = (0..lanes as u32)
                .map(|i| TestJob::generate(vec![4 + i, 5], 16))
                .collect();
            drive(&mut backend, jobs.clone());
            let failed = jobs[0].result.lock().unwrap().clone().unwrap();
            assert_eq!(failed.unwrap_err(), "no memory");
            for job in &jobs[1..] {
                assert_eq!(job.stats().completion_tokens, 16);
                assert_eq!(job.text(), "j".repeat(16));
            }
        }
    }

    #[test]
    fn nemochonk_multilane_cancelled_turn_leaves_its_prefix() {
        for broken in [false, true] {
            let mut backend = backend(1);
            let mut job = TestJob::generate(vec![4, 5, 6], 16);
            job.cancel_after_outputs = 3;
            backend.runtime_mut().broken[0] = broken;
            // An empty lane is reset at the start, which this seed avoids.
            backend.runtime_mut().seed_resident(0, vec![4, 5]);
            drive(&mut backend, vec![job.clone()]);
            assert_eq!(job.stats().finish_reason, "cancelled");
            let runtime = backend.runtime();
            assert_eq!(runtime.log.contains(&Call::Reset(0)), broken);
            let held = runtime.resident[0].clone();
            assert_eq!(held.is_empty(), broken);
            if !broken {
                assert!(held.starts_with(&[4, 5, 6, 10]));
                let next = TestJob::generate([&held[..], &[9]].concat(), 2);
                drive(&mut backend, vec![next.clone()]);
                assert_eq!(next.stats().cached_tokens, held.len());
            }
        }
    }

    #[test]
    fn nemochonk_multilane_structured_output_needs_the_vocabulary() {
        let mut backend = backend(1);
        let mut job = TestJob::generate(vec![4, 5], 4);
        job.params.response_format = ResponseFormat::JsonObject;
        drive(&mut backend, vec![job.clone()]);
        let failed = job.result.lock().unwrap().clone().unwrap();
        assert_eq!(failed.unwrap_err(), "no vocabulary");
        assert!(backend.runtime().log.is_empty());
    }

    /// A sampler that lives as long as the answer draws from all of its random numbers.
    #[test]
    fn nemochonk_multilane_structured_sampler_continues_across_tokens() {
        let tokenizer = tiny_tokenizer();
        let vocab = tokenizer.vocab_size();
        let table = Arc::new(TokenVocabulary::from_tekken(&tokenizer).unwrap());
        let format = ResponseFormat::JsonSchema(serde_json::json!({"type": "string"}));
        let rules = || constraints_for(&format).unwrap().unwrap();
        let sampling = SamplingParams {
            temperature: 1.0,
            seed: Some(7),
            repetition_penalty: 1.1,
            ..SamplingParams::default()
        };
        // Letters only, so that the string goes on.
        let mut logits = vec![f32::NEG_INFINITY; vocab];
        logits[40 + usize::from(b'"')] = -30.0;
        logits[40 + usize::from(b'a')..40 + usize::from(b'z')].fill(1.0);

        let constraints = rules();
        let mut want =
            StructuredSampler::for_nemochonk(&table, &constraints, sampling.clone(), false)
                .unwrap();
        want.set_history(sampling.history(&[4, 5]));
        let new = LaneSampler::new(Arc::clone(&table), rules(), &sampling, &[4, 5], false);
        // It may move.
        let mut lanes = vec![new.unwrap()];
        lanes.reserve(64);
        let mut tokens = Vec::new();
        for _ in 0..24 {
            let token = lanes[0].next(&logits, vocab, &sampling).unwrap();
            assert_eq!(token, want.next(&logits, vocab, &sampling).unwrap());
            assert!(!lanes[0].accept(token).unwrap());
            want.accept(token).unwrap();
            tokens.push(token);
        }
        // The first number of the seed for each would repeat one choice.
        tokens.dedup();
        assert!(tokens.len() > 12, "{tokens:?}");
    }

    #[test]
    fn nemochonk_multilane_vmm_stats_and_response_format() {
        let backend = backend(2);
        let snap = BatchInferenceBackend::vmm_stats(&backend).expect("vmm");
        assert_eq!(snap.reserved_virtual_bytes, 4096);
        assert_eq!(snap.committed_physical_bytes, 1024);
        assert_eq!(snap.peak_committed_bytes, 2048);
        assert_eq!(snap.denied_total, 3);
        assert!(
            NemoChonkMultiLaneBackend::<MockRuntime>::validate_response_format(
                &ResponseFormat::Text
            )
            .is_ok()
        );
        assert!(
            NemoChonkMultiLaneBackend::<MockRuntime>::validate_response_format(
                &ResponseFormat::JsonObject
            )
            .is_ok()
        );
        assert_eq!(backend.max_batch_size(), 2);
        assert_eq!(backend.max_seq_len(), Some(128));
        assert_eq!(
            NemoChonkMultiLaneBackend::<MockRuntime>::default_reasoning_effort(),
            Some(0.7)
        );
        assert!(backend.uses_ordered_chat());
        assert_eq!(backend.multimodal_rejection(), Some(TEXT_ONLY_REJECT));
    }

    #[test]
    fn nemochonk_multilane_spec_history_not_double_pushed_and_drafter_release() {
        let mut backend = backend(2);
        backend.runtime_mut().set_emit(0, 10);
        // Disable MockRuntime's own push: if emit_token double-pushed returned tokens,
        // round 2 would observe token 25 in history (state == 2) instead of unseen (state == 0).
        backend.runtime_mut().spec_push_history = false;
        let mut first = TestJob::generate(vec![4, 5, 6], 6);
        first.params.repetition_penalty = 1.1;
        let p1 = first.clone();
        drive(&mut backend, vec![first]);
        assert_eq!(p1.stats().completion_tokens, 6);
        assert_eq!(backend.runtime().spec_history_seen, vec![0, 0]);
        assert_eq!(
            backend
                .runtime()
                .log
                .iter()
                .filter(|c| matches!(c, Call::ReleaseDrafters))
                .count(),
            1
        );

        // Exact-append multi-turn request must NOT call release_drafters().
        backend.runtime_mut().log.clear();
        let mut append_prompt = backend.runtime().lane_resident_tokens(0).to_vec();
        append_prompt.push(19);
        let followup = TestJob::generate(append_prompt, 3);
        let p2 = followup.clone();
        drive(&mut backend, vec![followup]);
        assert!(p2.stats().cached_tokens > 0);
        assert!(
            !backend
                .runtime()
                .log
                .iter()
                .any(|c| matches!(c, Call::ReleaseDrafters)),
            "exact append must keep drafter ownership: {:?}",
            backend.runtime().log
        );

        // Unrelated solo request with no active lanes MUST call release_drafters().
        backend.runtime_mut().log.clear();
        let unrelated = TestJob::generate(vec![20, 21, 22], 2);
        drive(&mut backend, vec![unrelated]);
        assert_eq!(
            backend
                .runtime()
                .log
                .iter()
                .filter(|c| matches!(c, Call::ReleaseDrafters))
                .count(),
            1
        );
    }

    /// Sizes of the prefill chunks made only of `token`, in order.
    fn prefill_sizes(runtime: &MockRuntime, token: u32) -> Vec<usize> {
        runtime
            .log
            .iter()
            .filter_map(|call| match call {
                Call::Prefill { tokens } if tokens.iter().all(|&t| t == token) => {
                    Some(tokens.len())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn nemochonk_multilane_solo_prefill_uses_full_rows_until_lanes_overlap() {
        let mut solo = backend(2);
        solo.runtime_mut().max_seq_len = 8192;
        drive(&mut solo, vec![TestJob::generate(vec![4; 5000], 2)]);
        assert_eq!(prefill_sizes(solo.runtime(), 4), [2048, 2048, 904]);

        let mut fast = backend(2);
        fast.runtime_mut().max_seq_len = 8192;
        fast.runtime_mut().fast = true;
        drive(&mut fast, vec![TestJob::generate(vec![4; 5000], 2)]);
        assert_eq!(prefill_sizes(fast.runtime(), 4), [4096, 904]);

        let mut shared = backend(2);
        shared.runtime_mut().max_seq_len = 8192;
        let first = TestJob::generate(vec![4; 6144], 2);
        // Decodes for longer than the first prompt takes to prefill, so the lanes stay overlapped.
        let second = TestJob::generate(vec![5; 1000], 64);
        let (p1, p2) = (first.clone(), second.clone());
        let mut queued = Some(second);
        shared.drive(vec![first], &mut |_, _| {
            let started = p1
                .events
                .lock()
                .unwrap()
                .iter()
                .any(|event| matches!(event, StreamEvent::PrefillTokens(_)));
            if started {
                queued.take()
            } else {
                None
            }
        });
        assert_eq!(p1.stats().completion_tokens, 2);
        assert_eq!(p2.stats().completion_tokens, 64);
        let mut expected = vec![2048];
        expected.extend([512; 8]);
        assert_eq!(prefill_sizes(shared.runtime(), 4), expected);
        assert_eq!(prefill_sizes(shared.runtime(), 5), [512, 488]);
    }

    #[test]
    fn nemochonk_multilane_shared_partial_prefix_does_not_split_prefill() {
        let mut backend = backend(1);
        backend.runtime_mut().set_emit(0, 10);
        let first = TestJob::generate(vec![1, 2, 3, 10, 11], 2);
        let second = TestJob::generate(vec![1, 2, 3, 20, 21, 22], 2);
        let p1 = first.clone();
        let p2 = second.clone();
        let mut queued = Some(second);
        backend.drive(vec![first], &mut |_, _| {
            if p1.result.lock().unwrap().is_some() {
                queued.take()
            } else {
                None
            }
        });
        assert_eq!(p1.stats().completion_tokens, 2);
        assert_eq!(p2.stats().completion_tokens, 2);
        let prefills: Vec<_> = backend
            .runtime()
            .log
            .iter()
            .filter_map(|call| match call {
                Call::Prefill { tokens } => Some(tokens.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            prefills,
            vec![vec![1, 2, 3, 10, 11], vec![1, 2, 3, 20, 21, 22]]
        );
        assert_eq!(
            backend
                .runtime()
                .log
                .iter()
                .filter(|c| matches!(c, Call::Reset(0)))
                .count(),
            2
        );
    }

    /// Runs a chat turn alone in `lane` whose answer is a thought and two tokens, `[18, 19]`.
    fn reasoning_turn(
        backend: &mut NemoChonkMultiLaneBackend<MockRuntime>,
        lane: usize,
        prompt: &[u32],
    ) -> TestJob {
        let runtime = backend.runtime_mut();
        runtime.log.clear();
        runtime.script[lane] = [THINK, 12, 13, END_THINK, 18, 19, 1].into();
        let mut job = TestJob::generate(prompt.to_vec(), 32);
        job.params.is_chat = true;
        drive(backend, vec![job.clone()]);
        assert!(job.stats().reasoning_tokens.unwrap() > 0);
        assert_eq!(job.stats().finish_reason, "stop");
        job
    }

    fn cached_backend(lanes: usize, l1: bool, ssd: &Ssd) -> NemoChonkMultiLaneBackend<MockRuntime> {
        let mut backend = backend(lanes);
        let runtime = backend.runtime_mut();
        runtime.l1 = l1.then(Vec::new);
        runtime.ssd = Some(Arc::clone(ssd));
        backend
    }

    fn prefilled(runtime: &MockRuntime) -> Vec<u32> {
        let chunks = runtime.log.iter().filter_map(|call| match call {
            Call::Prefill { tokens } => Some(tokens.clone()),
            _ => None,
        });
        chunks.flatten().collect()
    }

    const FIRST: [u32; 5] = [4, 5, 6, 7, 8];
    /// [`FIRST`], its answer without the thought, and another question.
    const STRIPPED: [u32; 9] = [4, 5, 6, 7, 8, 18, 19, 1, 9];

    #[test]
    fn nemochonk_multilane_stripped_reasoning_rewinds_to_the_prompt() {
        let mut backend = backend(2);
        reasoning_turn(&mut backend, 0, &FIRST);
        assert!(backend.runtime().resident[0].len() > FIRST.len());
        let next = reasoning_turn(&mut backend, 0, &STRIPPED);
        assert_eq!(next.stats().cached_tokens, FIRST.len());
        assert!(!next.stats().ssd_restored);
        let log = &backend.runtime().log;
        assert_eq!(log[0], Call::Rewind(0), "{log:?}");
        assert_eq!(prefilled(backend.runtime()), STRIPPED[FIRST.len()..]);
        // The lane keeps its drafters and is never emptied.
        let lost = |c: &Call| matches!(c, Call::Reset(_) | Call::ReleaseDrafters);
        assert!(!log.iter().any(lost), "{log:?}");
        // The boundary has moved on to the new prompt.
        let boundary = backend.runtime().lane_prompt_boundary_tokens(0);
        assert_eq!(boundary, Some(&STRIPPED[..]));
    }

    #[test]
    fn nemochonk_multilane_restart_restores_the_prompt_from_ssd() {
        let ssd = Ssd::default();
        let mut before = cached_backend(2, true, &ssd);
        let first = reasoning_turn(&mut before, 0, &FIRST);
        assert_eq!(*first.spilled.lock().unwrap(), Some(true));
        assert!(before.runtime().log.contains(&Call::Persist(0, true)));
        let resident = before.runtime().resident[0].clone();
        assert_eq!(*ssd.lock().unwrap(), [resident, FIRST.to_vec()]);
        drop(before);

        let mut after = cached_backend(2, true, &ssd);
        let next = reasoning_turn(&mut after, 0, &STRIPPED);
        let stats = next.stats();
        assert_eq!(
            (stats.cached_tokens, stats.ssd_restored),
            (FIRST.len(), true)
        );
        assert_eq!(stats.prefix_cache_hit, Some(true));
        assert_eq!(prefilled(after.runtime()), STRIPPED[FIRST.len()..]);
        let log = &after.runtime().log;
        // The restored lane may claim the drafters, since no other one is at work.
        assert_eq!(log[0], Call::ReleaseDrafters);
        assert!(
            matches!(log[1], Call::Restore(0, NemoChonkPrefixSource::L2(_))),
            "{log:?}"
        );
        assert!(!log.contains(&Call::Reset(0)));
    }

    #[test]
    fn nemochonk_multilane_turns_without_reasoning_save_no_boundary() {
        let ssd = Ssd::default();
        let mut backend = cached_backend(1, false, &ssd);
        let job = TestJob::generate(FIRST.to_vec(), 3);
        drive(&mut backend, vec![job.clone()]);
        assert!(backend.runtime().log.contains(&Call::Persist(0, false)));
        assert_eq!(
            *ssd.lock().unwrap(),
            [backend.runtime().resident[0].clone()]
        );
        assert_eq!(*job.spilled.lock().unwrap(), Some(true));
        // Without a store, nothing counts as spilled.
        backend.runtime_mut().ssd = None;
        let job = TestJob::generate(vec![20, 21], 3);
        drive(&mut backend, vec![job.clone()]);
        assert_eq!(*job.spilled.lock().unwrap(), Some(false));
    }

    #[test]
    fn nemochonk_multilane_switching_back_restores_from_ram_into_another_lane() {
        let mut backend = backend(2);
        backend.runtime_mut().l1 = Some(Vec::new());
        reasoning_turn(&mut backend, 0, &FIRST);
        // Other sessions take first the empty lane, then the one that holds less.
        reasoning_turn(&mut backend, 1, &[24, 25, 26, 27, 28, 29]);
        assert!(backend.runtime().log.contains(&Call::Reset(1)));
        reasoning_turn(&mut backend, 0, &[20, 21, 22]);
        assert!(backend.runtime().log.contains(&Call::Reset(0)));
        backend.runtime_mut().reset_lane(1).unwrap();
        // The first one comes back while the second is resident: the empty lane gets it.
        let back = reasoning_turn(&mut backend, 1, &STRIPPED);
        assert_eq!(back.stats().cached_tokens, FIRST.len());
        assert!(!back.stats().ssd_restored);
        let log = &backend.runtime().log;
        let restored = |c: &Call| matches!(c, Call::Restore(1, NemoChonkPrefixSource::L1(_)));
        assert!(log.iter().any(restored), "{log:?}");
        assert_eq!(backend.runtime().resident[0][..3], [20, 21, 22]);
    }

    /// The longest strict prefix wins wherever it is; of equal ones, the cheapest.
    #[test]
    fn nemochonk_multilane_picks_the_longest_prefix_of_all_tiers() {
        let prompt: Vec<u32> = (2..12).collect();
        let head = |n: usize| prompt[..n].to_vec();
        // Lengths of: resident in lane 0, boundary in lane 1, RAM, SSD.
        for (lengths, want) in [
            (
                [6, 5, 4, 3],
                Call::Prefill {
                    tokens: prompt[6..].to_vec(),
                },
            ),
            ([4, 6, 5, 3], Call::Rewind(1)),
            ([4, 5, 7, 6], Call::Restore(0, NemoChonkPrefixSource::L1(0))),
            (
                [3, 3, 3, 3],
                Call::Prefill {
                    tokens: prompt[3..].to_vec(),
                },
            ),
            ([2, 3, 3, 3], Call::Rewind(1)),
            // The whole prompt leaves nothing to predict from.
            (
                [10, 10, 5, 10],
                Call::Restore(0, NemoChonkPrefixSource::L1(0)),
            ),
        ] {
            let mut backend = cached_backend(2, true, &Ssd::default());
            let runtime = backend.runtime_mut();
            runtime.seed_resident(0, head(lengths[0]));
            runtime.seed_resident(1, [&prompt[..lengths[1]], &[25; 9]].concat());
            runtime.boundary[1] = Some(head(lengths[1]));
            runtime.l1.as_mut().unwrap().push(head(lengths[2]));
            runtime
                .ssd
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .push(head(lengths[3]));
            let job = TestJob::generate(prompt.clone(), 2);
            drive(&mut backend, vec![job.clone()]);
            let log = &backend.runtime().log;
            let first = log.iter().find(|c| !matches!(c, Call::ReleaseDrafters));
            assert_eq!(first, Some(&want), "{lengths:?}");
            let cached = job.stats().cached_tokens;
            let longest = lengths.into_iter().filter(|&n| n < prompt.len()).max();
            assert_eq!(Some(cached), longest, "{lengths:?}");
            // Scheduler and runtime agree on where the prompt goes on.
            assert_eq!(
                prefilled(backend.runtime()),
                prompt[cached..],
                "{lengths:?}"
            );
        }

        let ssd = Ssd::default();
        ssd.lock().unwrap().extend([head(4), head(8)]);
        let mut backend = cached_backend(2, true, &ssd);
        backend.runtime_mut().seed_resident(1, head(5));
        let job = TestJob::generate(prompt.clone(), 2);
        drive(&mut backend, vec![job.clone()]);
        let stats = job.stats();
        assert_eq!((stats.cached_tokens, stats.ssd_restored), (8, true));
        assert_eq!(backend.runtime().resident[1], head(5));
    }

    #[test]
    fn nemochonk_multilane_failed_restore_falls_back() {
        let prompt: Vec<u32> = (2..12).collect();
        let ssd = Ssd::default();
        ssd.lock().unwrap().push(prompt[..8].to_vec());
        for lanes in [1, 2] {
            let mut backend = cached_backend(lanes, false, &ssd);
            backend.runtime_mut().fail_restore = true;
            backend.runtime_mut().seed_resident(0, prompt[..5].to_vec());
            let job = TestJob::generate(prompt.clone(), 2);
            drive(&mut backend, vec![job.clone()]);
            // The only lane lost its state to the attempt; otherwise the resident prefix is next.
            let cached = if lanes == 1 { 0 } else { 5 };
            let stats = job.stats();
            assert_eq!((stats.cached_tokens, stats.ssd_restored), (cached, false));
            assert_eq!(prefilled(backend.runtime()), prompt[cached..]);
        }
    }

    /// A lane that is restored while another decodes neither disturbs it nor takes its drafters.
    #[test]
    fn nemochonk_multilane_restores_beside_a_busy_lane() {
        let ssd = Ssd::default();
        ssd.lock().unwrap().push(FIRST.to_vec());
        let mut backend = cached_backend(2, false, &ssd);
        backend.runtime_mut().set_emit(0, 10);
        backend.runtime_mut().set_emit(1, 11);
        let busy = TestJob::generate(vec![20, 21], 16);
        let restored = TestJob::generate(STRIPPED.to_vec(), 8);
        let mut queued = Some(restored.clone());
        backend.drive(vec![busy.clone()], &mut |_, _| queued.take());
        assert_eq!(busy.text(), "j".repeat(16));
        assert_eq!(restored.text(), "k".repeat(8));
        assert_eq!(restored.stats().cached_tokens, FIRST.len());
        assert!(restored.stats().ssd_restored);
        let log = &backend.runtime().log;
        let released = log.iter().filter(|c| **c == Call::ReleaseDrafters).count();
        assert_eq!(released, 1, "only for the first request: {log:?}");
    }

    const LONG: usize = 15_000;

    /// Two lanes that share GPU drafters, with room for long prompts and an L1 cache.
    fn drafted_backend() -> NemoChonkMultiLaneBackend<MockRuntime> {
        let mut backend = backend(2);
        let runtime = backend.runtime_mut();
        runtime.max_seq_len = 32_768;
        runtime.gpu_drafter = true;
        runtime.l1 = Some(Vec::new());
        backend
    }

    /// A chat prompt of `n` tokens, without a prefix in common with one of another `first`.
    fn chat_prompt(first: u32, n: usize) -> Vec<u32> {
        let mut prompt = vec![7; n];
        prompt[0] = first;
        prompt
    }

    /// The prompt after [`reasoning_turn`]: its answer without the thought, and a question.
    fn next_prompt(prompt: &[u32]) -> Vec<u32> {
        [prompt, &[18, 19, 1, 9]].concat()
    }

    fn solo(backend: &mut NemoChonkMultiLaneBackend<MockRuntime>, prompt: Vec<u32>) -> TestJob {
        backend.runtime_mut().log.clear();
        let job = TestJob::generate(prompt, 4);
        drive(backend, vec![job.clone()]);
        assert_eq!(job.stats().completion_tokens, 4);
        job
    }

    fn restores(runtime: &MockRuntime) -> Vec<usize> {
        let lanes = runtime.log.iter().filter_map(|call| match call {
            Call::Restore(lane, _) => Some(*lane),
            _ => None,
        });
        lanes.collect()
    }

    #[test]
    fn nemochonk_multilane_cold_miss_spares_the_long_lane() {
        // The long chat may be there as the live sequence, or as the boundary of one.
        for boundary in [false, true] {
            let mut backend = drafted_backend();
            let long = chat_prompt(3, LONG);
            let runtime = backend.runtime_mut();
            if boundary {
                runtime.boundary[0] = Some(long.clone());
            } else {
                runtime.seed_resident(0, long.clone());
            }
            solo(&mut backend, chat_prompt(4, 150));
            // The lane with less is taken again, though it is not empty now.
            solo(&mut backend, chat_prompt(5, 150));
            let runtime = backend.runtime();
            assert!(runtime.log.contains(&Call::Reset(1)), "{:?}", runtime.log);
            assert!(!runtime.log.contains(&Call::Reset(0)));
            assert_eq!(runtime.resident[1][0], 5);
            if boundary {
                assert_eq!(runtime.boundary[0].as_ref(), Some(&long));
            } else {
                assert_eq!(runtime.resident[0], long);
            }
        }
    }

    #[test]
    fn nemochonk_multilane_cold_miss_ties_go_to_the_first_lane_without_drafters() {
        for (owner, want) in [(None, 0), (Some(0), 1), (Some(1), 0)] {
            let mut backend = drafted_backend();
            backend.runtime_mut().owner = owner;
            backend.runtime_mut().seed_resident(0, vec![3; 20]);
            backend.runtime_mut().seed_resident(1, vec![3; 20]);
            assert_eq!(backend.cheapest_lane(&[0, 1]), Some(want), "{owner:?}");
            // Length comes first.
            backend.runtime_mut().seed_resident(want, vec![3; 21]);
            assert_eq!(backend.cheapest_lane(&[0, 1]), Some(1 - want), "{owner:?}");
        }
    }

    #[test]
    fn nemochonk_multilane_tiny_miss_leaves_the_drafters_with_the_long_chat() {
        let mut backend = drafted_backend();
        let first = chat_prompt(3, LONG);
        reasoning_turn(&mut backend, 0, &first);
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
        let title = chat_prompt(4, 150);
        solo(&mut backend, title.clone());
        let runtime = backend.runtime();
        assert!(runtime.log.contains(&Call::Reset(1)));
        assert!(!runtime.log.contains(&Call::ReleaseDrafters));
        assert_eq!(runtime.drafter_owner(), Some(0));

        // Nor does it take them when it continues after another turn of the chat, live or restored.
        let second = next_prompt(&first);
        reasoning_turn(&mut backend, 0, &second);
        let again = [&backend.runtime().resident[1][..], &[9]].concat();
        let job = solo(&mut backend, again.clone());
        assert_eq!(job.stats().cached_tokens, again.len() - 1);
        assert!(restores(backend.runtime()).is_empty());
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
        let third = next_prompt(&second);
        reasoning_turn(&mut backend, 0, &third);
        backend.runtime_mut().reset_lane(1).unwrap();
        solo(&mut backend, again);
        assert_eq!(restores(backend.runtime()), [1]);
        assert_eq!(backend.runtime().drafter_owner(), Some(0));

        let next = reasoning_turn(&mut backend, 0, &next_prompt(&third));
        assert_eq!(next.stats().cached_tokens, third.len());
        let runtime = backend.runtime();
        assert_eq!(runtime.log[0], Call::Rewind(0));
        assert_eq!(runtime.drafter_owner(), Some(0));
    }

    /// Lane 0 with an idle chat of `n` tokens that has the drafters.
    fn idle_owner(n: usize) -> (NemoChonkMultiLaneBackend<MockRuntime>, Vec<u32>) {
        let mut backend = drafted_backend();
        backend.runtime_mut().max_seq_len = 131_072;
        let prompt = chat_prompt(3, n);
        reasoning_turn(&mut backend, 0, &prompt);
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
        (backend, prompt)
    }

    fn catch_ups(runtime: &MockRuntime) -> usize {
        let caught_up = |c: &&Call| matches!(c, Call::CatchUp(_));
        runtime.log.iter().filter(caught_up).count()
    }

    #[test]
    fn nemochonk_multilane_idle_giant_does_not_keep_the_drafters_from_a_chat() {
        for giant in [55_000, 110_000] {
            let (mut backend, _) = idle_owner(giant);
            solo(&mut backend, chat_prompt(4, 14_000));
            let runtime = backend.runtime();
            assert!(runtime.log.contains(&Call::ReleaseDrafters));
            assert_eq!(runtime.drafter_owner(), Some(1), "turn 1 beside {giant}");
            for turn in 2..=4 {
                let next = [&backend.runtime().resident[1][..], &[9]].concat();
                let job = solo(&mut backend, next.clone());
                assert_eq!(job.stats().cached_tokens, next.len() - 1);
                let runtime = backend.runtime();
                assert_eq!(runtime.drafter_owner(), Some(1), "turn {turn}");
                // They were there from the first token on.
                assert_eq!(catch_ups(runtime), 0);
            }
            assert!(backend.runtime().resident[0].len() > giant);
        }
    }

    /// Later turns of a chat whose first one ran without the drafters, live or restored.
    #[test]
    fn nemochonk_multilane_idle_giant_gives_up_the_drafters_to_a_later_turn() {
        for stored in [false, true] {
            let (mut backend, _) = idle_owner(110_000);
            let chat = chat_prompt(4, 14_000);
            let runtime = backend.runtime_mut();
            runtime.l1 = stored.then(|| vec![chat.clone()]);
            if !stored {
                runtime.seed_resident(1, chat.clone());
            }
            let job = solo(&mut backend, [&chat[..], &[9]].concat());
            assert_eq!(job.stats().cached_tokens, chat.len());
            let runtime = backend.runtime();
            assert_eq!(runtime.drafter_owner(), Some(1), "stored={stored}");
            let at = at(runtime, Call::CatchUp(1));
            assert_eq!(runtime.log[at + 1], Call::Decode { lanes: vec![1] });
            assert_eq!(runtime.log[at + 2], Call::Spec { lane: 1 });
        }
    }

    #[test]
    fn nemochonk_multilane_idle_owner_shields_the_drafters_once_per_turn() {
        let (mut backend, mut chat) = idle_owner(14_000);
        assert_eq!(backend.drafter_shield_uses, 0);
        for turn in 0..3 {
            solo(&mut backend, chat_prompt(4 + turn, 400));
            assert_eq!(backend.runtime().drafter_owner(), Some(0));
            assert_eq!(backend.drafter_shield_uses, 1);
            // The chat goes on with them, and can shield them again.
            chat = next_prompt(&chat);
            reasoning_turn(&mut backend, 0, &chat);
            assert_eq!(backend.runtime().log[0], Call::Rewind(0));
            assert_eq!(backend.runtime().drafter_owner(), Some(0));
            assert_eq!(backend.drafter_shield_uses, 0);
        }
        solo(&mut backend, chat_prompt(20, 400));
        solo(&mut backend, chat_prompt(21, 400));
        let runtime = backend.runtime();
        assert!(runtime.log.contains(&Call::ReleaseDrafters));
        assert_eq!(runtime.drafter_owner(), Some(1));
        assert_eq!(backend.drafter_shield_uses, 0);
        // The chat was saved with the rows of the drafter.
        reasoning_turn(&mut backend, 0, &next_prompt(&chat));
        assert_eq!(restores(backend.runtime()), [0]);
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
    }

    /// However many places ask about a request, it counts once.
    #[test]
    fn nemochonk_multilane_shield_counts_a_request_once() {
        let title = chat_prompt(4, 400);
        let next = [&title[..], &[9]].concat();
        // Nothing to reuse, the live lane, and a stored prefix.
        for (live, stored) in [(false, false), (true, false), (false, true)] {
            let (mut backend, _) = idle_owner(14_000);
            let runtime = backend.runtime_mut();
            runtime.l1 = stored.then(|| vec![title.clone()]);
            if live {
                runtime.seed_resident(1, title.clone());
            }
            for _ in 0..3 {
                // Asking changes nothing.
                assert!(backend.long_owner_keeps(1, &next));
            }
            let job = TestJob::generate(next.clone(), 12);
            backend.runtime_mut().log.clear();
            drive(&mut backend, vec![job.clone()]);
            let reused = if live || stored { title.len() } else { 0 };
            assert_eq!(job.stats().cached_tokens, reused);
            let runtime = backend.runtime();
            assert_eq!(restores(runtime).len(), usize::from(stored));
            let steps = runtime.log.iter().filter(|c| **c == Call::Spec { lane: 1 });
            assert!(steps.count() > 1);
            assert_eq!(catch_ups(runtime), 0);
            assert_eq!(runtime.drafter_owner(), Some(0));
            assert_eq!(backend.drafter_shield_uses, 1, "{live} {stored}");
            assert!(!backend.long_owner_keeps(1, &next));
        }
    }

    /// Runs `first` in lane 0, and `second` from its first token on in lane 1.
    fn overlap(
        backend: &mut NemoChonkMultiLaneBackend<MockRuntime>,
        first: (usize, usize),
        second: (usize, usize),
    ) -> [TestJob; 2] {
        backend.runtime_mut().max_seq_len = 131_072;
        let first = TestJob::generate(chat_prompt(3, first.0), first.1);
        let second = TestJob::generate(chat_prompt(4, second.0), second.1);
        let mut queued = Some(second.clone());
        backend.drive(vec![first.clone()], &mut |_, _| {
            let events = first.events.lock().unwrap();
            let decodes = |e: &StreamEvent| matches!(e, StreamEvent::OutputTokens(_));
            events.iter().any(decodes).then(|| queued.take())?
        });
        for job in [&first, &second] {
            assert_eq!(job.stats().completion_tokens, job.params.max_tokens);
        }
        [first, second]
    }

    #[test]
    fn nemochonk_multilane_chat_gets_the_drafters_once_it_is_alone() {
        let both = Call::Decode { lanes: vec![0, 1] };
        // With a batch of both, and with an owner that ends while the other reads its prompt.
        for (first, batched) in [(400, true), (4, false)] {
            let mut backend = drafted_backend();
            overlap(&mut backend, (14_000, first), (14_000, 200));
            let runtime = backend.runtime();
            assert_eq!(runtime.log.contains(&both), batched);
            let at = at(runtime, Call::CatchUp(1));
            let idle = |c: &Call| matches!(c, Call::PersistAsync(0, _));
            assert!(runtime.log[..at].iter().any(idle), "lane 0 was not done");
            assert!(!runtime.log[at..].contains(&both));
            assert_eq!(runtime.log[at + 1], Call::Decode { lanes: vec![1] });
            assert_eq!(runtime.log[at + 2], Call::Spec { lane: 1 });
            assert_eq!(runtime.drafter_owner(), Some(1));
        }
    }

    #[test]
    fn nemochonk_multilane_some_lanes_stay_without_the_drafters() {
        // A title that outlives a long chat leaves it the rows, after a batch and without one.
        let mut backend = drafted_backend();
        overlap(&mut backend, (14_000, 40), (400, 200));
        assert_eq!(catch_ups(backend.runtime()), 0);
        assert!(backend.runtime().boundary_reclaims_drafters(0));
        let mut backend = drafted_backend();
        overlap(&mut backend, (14_000, 3), (1500, 200));
        assert_eq!(catch_ups(backend.runtime()), 0);
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
        assert_eq!(backend.drafter_shield_uses, 1);
        // So does a lane that is too long to read again.
        let mut backend = drafted_backend();
        overlap(&mut backend, (14_000, 4), (33_000, 200));
        assert_eq!(catch_ups(backend.runtime()), 0);
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
        // A failure costs the answer nothing, and is not repeated.
        let mut backend = drafted_backend();
        backend.runtime_mut().fail_catch_up = true;
        overlap(&mut backend, (14_000, 40), (14_000, 200));
        assert_eq!(catch_ups(backend.runtime()), 1);
        assert_eq!(backend.runtime().drafter_owner(), None);
    }

    #[test]
    fn nemochonk_multilane_large_miss_takes_the_drafters() {
        // Tokens that the owner holds, those of the new prompt, and whether the owner keeps them.
        for (held, prompt, keeps) in [
            (4000, 5000, false),
            (4000, 1000, false),
            (4000, 999, true),
            (2048, 100, true),
            (2047, 100, false),
            // Long in itself, however much the owner holds.
            (15_000, 2047, true),
            (15_000, 2048, false),
        ] {
            let mut backend = drafted_backend();
            backend.runtime_mut().seed_resident(0, vec![3; held]);
            backend.runtime_mut().owner = Some(0);
            solo(&mut backend, chat_prompt(4, prompt));
            let runtime = backend.runtime();
            let released = runtime.log.contains(&Call::ReleaseDrafters);
            assert_eq!(released, !keeps, "{held} {prompt}");
            let owner = if keeps { 0 } else { 1 };
            assert_eq!(runtime.drafter_owner(), Some(owner), "{held} {prompt}");
            assert_eq!(runtime.resident[0].len(), held);
        }
    }

    #[test]
    fn nemochonk_multilane_stored_prefix_brings_the_drafters_back() {
        for l1 in [true, false] {
            // Lost to another large session, before which a batch may have taken them.
            for batch in [true, false] {
                let ssd = Ssd::default();
                let mut backend = drafted_backend();
                backend.runtime_mut().ssd = Some(Arc::clone(&ssd));
                if !l1 {
                    backend.runtime_mut().l1 = None;
                }
                let first = chat_prompt(3, LONG);
                reasoning_turn(&mut backend, 0, &first);
                if batch {
                    let runtime = backend.runtime_mut();
                    runtime.decode_lanes_batch(&[0, 1], &[8, 8]).unwrap();
                    assert_eq!(runtime.drafter_owner(), None);
                }
                solo(&mut backend, chat_prompt(4, 5000));
                assert_eq!(backend.runtime().drafter_owner(), Some(1));
                let other = backend.runtime().resident[1].clone();
                let next = reasoning_turn(&mut backend, 0, &next_prompt(&first));
                let stats = next.stats();
                assert_eq!((stats.cached_tokens, stats.ssd_restored), (LONG, !l1));
                let runtime = backend.runtime();
                assert_eq!(runtime.log[0], Call::ReleaseDrafters);
                assert_eq!(restores(runtime), [0], "over its own boundary");
                assert_eq!(runtime.drafter_owner(), Some(0));
                assert_eq!(runtime.resident[1], other);
                // The next turn needs no copy.
                reasoning_turn(&mut backend, 0, &next_prompt(&next_prompt(&first)));
                assert_eq!(backend.runtime().log[0], Call::Rewind(0));
                assert_eq!(backend.runtime().drafter_owner(), Some(0));
            }
        }
    }

    /// Runs a chat turn in lane 0 that a short request joins, so that both decode in batches.
    fn overlapped_turn(backend: &mut NemoChonkMultiLaneBackend<MockRuntime>, prompt: &[u32]) {
        let runtime = backend.runtime_mut();
        runtime.log.clear();
        let thought = [&[THINK][..], &[12; 20], &[END_THINK, 18, 19, 1]].concat();
        runtime.script[0] = thought.into();
        let mut chat = TestJob::generate(prompt.to_vec(), 64);
        chat.params.is_chat = true;
        let title = TestJob::generate(chat_prompt(4, 150), 4);
        let mut queued = Some(title.clone());
        backend.drive(vec![chat.clone()], &mut |_, _| {
            let events = chat.events.lock().unwrap();
            let decodes = |e: &StreamEvent| matches!(e, StreamEvent::OutputTokens(_));
            events.iter().any(decodes).then(|| queued.take())?
        });
        assert!(chat.stats().reasoning_tokens.unwrap() > 0);
        assert_eq!(chat.stats().finish_reason, "stop");
        assert_eq!(title.stats().completion_tokens, 4);
        let log = &backend.runtime().log;
        assert!(log.contains(&Call::Decode { lanes: vec![0, 1] }));
        assert!(log.contains(&Call::Persist(0, true)));
        // The turn was saved without the rows of the drafter.
        assert_eq!(backend.runtime().drafter_owner(), None);
        assert!(!backend.runtime().drafter_rows.contains(&prompt.to_vec()));
    }

    #[test]
    fn nemochonk_multilane_turn_after_a_batch_rewinds_and_regains_the_drafters() {
        let mut backend = drafted_backend();
        let mut prompt = chat_prompt(3, LONG);
        // Again and again, not only the first time.
        for _ in 0..3 {
            overlapped_turn(&mut backend, &prompt);
            let cached = prompt.len();
            prompt = next_prompt(&prompt);
            let next = reasoning_turn(&mut backend, 0, &prompt);
            assert_eq!(next.stats().cached_tokens, cached);
            let runtime = backend.runtime();
            assert_eq!(runtime.log[0], Call::Rewind(0), "{:?}", runtime.log);
            assert!(restores(runtime).is_empty());
            assert_eq!(runtime.drafter_owner(), Some(0));
            assert!(runtime.drafter_rows.contains(&prompt));
            prompt = next_prompt(&prompt);
        }
    }

    /// The boundary is no better than a stored prefix once the drafters know less of it. Either
    /// way, they have to read the whole prompt again.
    #[test]
    fn nemochonk_multilane_boundary_past_the_drafter_rows_does_not_regain_them() {
        let first = chat_prompt(3, LONG);
        for (synced, rewinds) in [(LONG, true), (LONG - 1, false)] {
            let mut backend = drafted_backend();
            overlapped_turn(&mut backend, &first);
            backend.runtime_mut().detached = Some((0, synced));
            let next = reasoning_turn(&mut backend, 0, &next_prompt(&first));
            assert_eq!(next.stats().cached_tokens, LONG);
            let runtime = backend.runtime();
            assert_eq!(restores(runtime).is_empty(), rewinds, "{synced}");
            assert_eq!(catch_ups(runtime), usize::from(!rewinds), "{synced}");
            assert_eq!(runtime.drafter_owner(), Some(0), "{synced}");
        }
    }

    /// Without the drafter's rows, a stored prefix still is as good as the boundary.
    #[test]
    fn nemochonk_multilane_stored_prefix_without_drafter_rows_still_serves() {
        let mut backend = drafted_backend();
        let first = chat_prompt(3, LONG);
        reasoning_turn(&mut backend, 0, &first);
        backend.runtime_mut().drafter_rows.clear();
        backend.runtime_mut().owner = None;
        let next = reasoning_turn(&mut backend, 0, &next_prompt(&first));
        assert_eq!(next.stats().cached_tokens, LONG);
        assert_eq!(restores(backend.runtime()), [0]);
        assert_eq!(catch_ups(backend.runtime()), 1);
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
    }

    #[test]
    fn nemochonk_multilane_rewinds_if_no_stored_prefix_works() {
        let first = chat_prompt(3, LONG);
        let turn = || {
            let mut backend = drafted_backend();
            reasoning_turn(&mut backend, 0, &first);
            backend.runtime_mut().owner = None;
            backend
        };
        // Nothing stored.
        let mut backend = turn();
        backend.runtime_mut().l1 = None;
        let next = reasoning_turn(&mut backend, 0, &next_prompt(&first));
        assert_eq!(next.stats().cached_tokens, LONG);
        assert_eq!(backend.runtime().log[0], Call::Rewind(0));

        // A restore that fails before it touches the lane.
        let mut backend = turn();
        backend.runtime_mut().refuse_restore = true;
        let next = reasoning_turn(&mut backend, 0, &next_prompt(&first));
        assert_eq!(next.stats().cached_tokens, LONG);
        assert_eq!(restores(backend.runtime()), [0]);
        assert!(backend.runtime().log.contains(&Call::Rewind(0)));

        // One that empties it, while another lane has the same boundary.
        let mut backend = turn();
        backend.runtime_mut().fail_restore = true;
        backend.runtime_mut().boundary[1] = Some(first.clone());
        let next = solo(&mut backend, next_prompt(&first));
        assert_eq!(next.stats().cached_tokens, LONG);
        assert_eq!(restores(backend.runtime()).len(), 1);

        // One that empties the only lane with it: from the start, but with the drafters.
        let mut backend = turn();
        backend.runtime_mut().fail_restore = true;
        let next = solo(&mut backend, next_prompt(&first));
        assert_eq!(next.stats().cached_tokens, 0);
        assert_eq!(restores(backend.runtime()), [0]);
        assert_eq!(prefilled(backend.runtime()), next_prompt(&first));
        assert_eq!(backend.runtime().drafter_owner(), Some(0));
    }

    /// Where `call` is in the log, once.
    fn at(runtime: &MockRuntime, call: Call) -> usize {
        let log = &runtime.log;
        let found: Vec<usize> = (0..log.len()).filter(|&i| log[i] == call).collect();
        assert_eq!(found.len(), 1, "{call:?} in {log:?}");
        found[0]
    }

    /// A short answer in lane 0 and a long one in lane 1, on an SSD that needs `polls` polls.
    fn short_beside_long(polls: usize) -> (NemoChonkMultiLaneBackend<MockRuntime>, [TestJob; 2]) {
        let mut backend = cached_backend(2, false, &Ssd::default());
        backend.runtime_mut().spill_polls = polls;
        let jobs = [
            TestJob::generate(vec![20, 21], 3),
            TestJob::generate(vec![24, 25], 24),
        ];
        (backend, jobs)
    }

    #[test]
    fn nemochonk_multilane_other_lanes_decode_while_a_turn_is_spilled() {
        let (mut backend, jobs) = short_beside_long(3);
        drive(&mut backend, jobs.to_vec());
        let runtime = backend.runtime();
        let started = at(runtime, Call::PersistAsync(0, false));
        let spilled = at(runtime, Call::Spilled(0));
        let steps = &runtime.log[started + 1..spilled];
        assert_eq!(steps.len(), 3, "one after each poll: {:?}", runtime.log);
        assert!(steps.contains(&Call::Spec { lane: 1 }));
        // The last turn has nobody to wait for it.
        assert!(spilled < at(runtime, Call::Persist(1, false)));
        assert!(!runtime.log.iter().any(|c| matches!(c, Call::Flush(_))));
        for job in &jobs {
            assert_eq!(*job.spilled.lock().unwrap(), Some(true));
        }
        assert_eq!(jobs[1].text().len(), 24);
        let ssd = runtime.ssd.as_ref().unwrap().lock().unwrap();
        assert_eq!(*ssd, runtime.resident);
    }

    #[test]
    fn nemochonk_multilane_idle_lanes_leave_no_spill_behind() {
        // The other lane finishes, or is cancelled, before the SSD is ready.
        let (mut backend, jobs) = short_beside_long(usize::MAX);
        drive(&mut backend, jobs.to_vec());
        let runtime = backend.runtime();
        assert!(at(runtime, Call::Flush(0)) < at(runtime, Call::Persist(1, false)));
        assert_eq!(runtime.ssd.as_ref().unwrap().lock().unwrap().len(), 2);

        let (mut backend, mut jobs) = short_beside_long(usize::MAX);
        jobs[1].cancel_after_outputs = 8;
        drive(&mut backend, jobs.to_vec());
        let runtime = backend.runtime();
        assert!(at(runtime, Call::PersistAsync(0, false)) < at(runtime, Call::Flush(0)));
        assert_eq!(runtime.spilling, None);
        let ssd = runtime.ssd.as_ref().unwrap().lock().unwrap();
        assert_eq!(*ssd, [runtime.resident[0].clone()]);
    }

    /// A request that joins while a turn is on its way to the SSD finds it there.
    #[test]
    fn nemochonk_multilane_spill_ends_before_prefixes_are_looked_up() {
        let mut backend = cached_backend(3, false, &Ssd::default());
        backend.runtime_mut().spill_polls = usize::MAX;
        backend.runtime_mut().script[0] = [THINK, 12, END_THINK, 18, 1].into();
        let mut turn = TestJob::generate(FIRST.to_vec(), 32);
        turn.params.is_chat = true;
        let busy = TestJob::generate(vec![24, 25], 40);
        let joined = TestJob::generate(STRIPPED.to_vec(), 2);
        let mut queued = Some(joined.clone());
        let mut next = |backend: &NemoChonkMultiLaneBackend<MockRuntime>, _| {
            let spilling = backend.runtime().spilling.is_some();
            queued.take_if(|_| spilling)
        };
        backend.drive(vec![turn, busy.clone()], &mut next);
        let runtime = backend.runtime();
        let started = at(runtime, Call::PersistAsync(0, true));
        let flushed = runtime
            .log
            .iter()
            .position(|c| *c == Call::Flush(0))
            .unwrap();
        let reused = |c: &Call| matches!(c, Call::Rewind(0) | Call::Restore(..));
        let reused = runtime.log.iter().position(reused).unwrap();
        assert!(started < flushed && flushed < reused, "{:?}", runtime.log);
        assert_eq!(joined.stats().cached_tokens, FIRST.len());
        assert_eq!(busy.text().len(), 40);
    }

    /// The sampler of a lane refers to nothing that moves with the lane or goes before it.
    #[test]
    fn nemochonk_multilane_sampler_survives_moves_and_the_codec() {
        let tokenizer = tiny_tokenizer();
        let vocab = tokenizer.vocab_size();
        let vocabulary = Arc::new(TokenVocabulary::from_tekken(&tokenizer).unwrap());
        let constraints = constraints_for(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap();
        let sampling = SamplingParams::default();
        let held = Arc::downgrade(&vocabulary);
        let sampler = LaneSampler::new(vocabulary, constraints, &sampling, &[4], false).unwrap();
        let rules = Arc::downgrade(&sampler._constraints);
        // To the heap, and from there to other places.
        let mut lanes: Vec<Option<LaneSampler>> = vec![None, Some(*Box::new(sampler))];
        lanes.reserve(64);
        lanes.swap(0, 1);
        let mut sampler = lanes[0].take().unwrap();
        let token = sampler.next(&vec![0.0; vocab], vocab, &sampling).unwrap();
        assert!(!sampler.accept(token).unwrap());
        assert_eq!((held.strong_count(), rules.strong_count()), (1, 1));
        drop(sampler);
        assert_eq!((held.strong_count(), rules.strong_count()), (0, 0));
    }

    #[test]
    fn nemochonk_multilane_structured_allow_thinking_follows_effort() {
        use bare_model::NemoChonkReasoningEffort::{High, Low, Max, None as EffortNone};
        assert!(!structured_allow_thinking(true, EffortNone));
        assert!(structured_allow_thinking(true, Low));
        assert!(structured_allow_thinking(true, High));
        assert!(structured_allow_thinking(true, Max));
        assert!(!structured_allow_thinking(false, High));
    }

    struct PrefixCodec {
        prefix: usize,
    }

    impl NemoChonkCodec for PrefixCodec {
        fn encode_request(
            &self,
            params: &GenerateParams,
            wire: Option<&WireChat>,
        ) -> Result<Vec<u32>, String> {
            TinyCodec.encode_request(params, wire)
        }
        fn leading_system_prefix_len(
            &self,
            _params: &GenerateParams,
            _wire: Option<&WireChat>,
        ) -> Result<usize, String> {
            Ok(self.prefix)
        }
        fn decoder(&self) -> Box<dyn NemoChonkDecoder> {
            TinyCodec.decoder()
        }
        fn vocabulary(&self) -> Result<Arc<TokenVocabulary>, String> {
            TinyCodec.vocabulary()
        }
    }

    fn prefix_backend(prefix: usize) -> NemoChonkMultiLaneBackend<MockRuntime> {
        let mut runtime = MockRuntime::new(1);
        runtime.max_seq_len = 1024;
        runtime.l1 = Some(Vec::new());
        NemoChonkMultiLaneBackend::new(
            runtime,
            Arc::new(PrefixCodec { prefix }),
            "nemochonk-test".into(),
        )
        .expect("backend")
    }

    #[test]
    fn nemochonk_multilane_sys_snap_is_saved_and_reused() {
        let mut backend = prefix_backend(256);
        let mut first = vec![7; 300];
        first[256] = 8;
        let mut second = vec![7; 310];
        second[256] = 9;
        let job1 = TestJob::generate(first.clone(), 2);
        drive(&mut backend, vec![job1.clone()]);
        assert_eq!(job1.stats().completion_tokens, 2);
        let saved: Vec<_> = backend
            .runtime()
            .l1
            .as_ref()
            .unwrap()
            .iter()
            .filter(|tokens| tokens.len() == 256)
            .cloned()
            .collect();
        assert_eq!(saved, vec![first[..256].to_vec()]);
        let persist_mid = backend
            .runtime()
            .log
            .iter()
            .any(|call| matches!(call, Call::Persist(0, false)));
        assert!(persist_mid, "{:?}", backend.runtime().log);
        let boundary = backend.runtime().lane_prompt_boundary_tokens(0);
        assert_eq!(boundary.map(<[u32]>::len), Some(first.len()));

        backend.runtime_mut().log.clear();
        let job2 = TestJob::generate(second.clone(), 2);
        drive(&mut backend, vec![job2.clone()]);
        assert_eq!(job2.stats().cached_tokens, 256);
        assert_eq!(job2.stats().prefix_cache_hit, Some(true));
        let prefills: Vec<_> = backend
            .runtime()
            .log
            .iter()
            .filter_map(|call| match call {
                Call::Prefill { tokens } => Some(tokens.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(prefills.concat(), second[256..]);
        assert_eq!(
            backend.runtime().lane_prompt_boundary_tokens(0).map(<[u32]>::len),
            Some(second.len())
        );
    }

    #[test]
    fn nemochonk_multilane_short_sys_prefix_is_not_snapshotted() {
        let mut backend = prefix_backend(255);
        let prompt = vec![7; 300];
        let job = TestJob::generate(prompt, 2);
        drive(&mut backend, vec![job]);
        let saved_short = backend
            .runtime()
            .l1
            .as_ref()
            .unwrap()
            .iter()
            .any(|tokens| tokens.len() == 192);
        assert!(!saved_short);
    }
}
