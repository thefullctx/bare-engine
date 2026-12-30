//! Continuous-batching NemoChonk serve loop over a multi-lane runtime.
//!
//! [`NemoChonkMultiLaneBackend`] drives [`NemoChonkBatchScheduler`] and implements
//! [`BatchInferenceBackend::run_batch_joinable`]. [`NemoChonkLaneRuntime`] matches
//! the Wave 3B `NemoChonkMultiLaneEngine` surface so `main.rs` can wrap that
//! engine later without changing this loop.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bare_cuda::vmm::VmmSlabStats;
use bare_model::nemochonk_batch_sched::{
    BatchPolicy, BatchStep, LaneId, LaneSpecStep, LaneState, NemoChonkBatchScheduler,
};
use bare_model::sampling::{Rng, SamplingParams, TokenHistory};
use bare_model::structured::{Constraints, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::{
    find_stop_suffix, NemoChonkMtpStats, NemoChonkReasoningEffort, NemoChonkStreamEvent,
    NemoChonkStreamParser, TekkenStreamDecoder, TekkenTokenizer,
};
use bare_server::{
    BatchInferenceBackend, BatchRequest, GenerateParams, GenerateStats, ResponseFormat,
    StreamEvent, WireChat,
};

use super::{
    accept_rate_pct, constraints_for, effort_from_params, map_stream_event, render_request_tokens,
    sampling_from_params, TEXT_ONLY_REJECT,
};

const IDLE_POLL: Duration = Duration::from_millis(2);

/// Wave 3B multi-lane engine contract. Method signatures match
/// `NemoChonkMultiLaneEngine` verbatim.
pub trait NemoChonkLaneRuntime: Send {
    fn num_lanes(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
    fn vmm_stats(&self) -> VmmSlabStats;
    fn reset_lane(&mut self, lane: usize) -> Result<(), String>;
    fn release_drafters(&mut self) {}
    fn lane_resident_tokens(&self, lane: usize) -> &[u32];
    fn prefill_lane_chunk(
        &mut self,
        lane: usize,
        tokens: &[u32],
        predict: bool,
    ) -> Result<(), String>;
    fn lane_logits(&self, lane: usize) -> &[f32];
    fn decode_lanes_batch(
        &mut self,
        lanes: &[usize],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, String>;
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
    fn decoder(&self) -> Box<dyn NemoChonkDecoder>;
    fn vocabulary(&self) -> Option<Arc<TokenVocabulary>>;
}

/// Incremental detokenizer for one completion.
pub trait NemoChonkDecoder: Send {
    fn push(&mut self, token: u32) -> Result<String, String>;
    fn flush(&mut self) -> String;
}

/// Production codec over Tekken, using the same prompt renderer as single-lane serve.
pub struct TekkenNemoChonkCodec {
    tokenizer: Arc<TekkenTokenizer>,
    vocabulary: Option<Arc<TokenVocabulary>>,
}

impl TekkenNemoChonkCodec {
    pub fn new(tokenizer: TekkenTokenizer) -> Self {
        let vocabulary = TokenVocabulary::from_tekken(&tokenizer).ok().map(Arc::new);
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
        render_request_tokens(&self.tokenizer, params, wire)
    }

    fn decoder(&self) -> Box<dyn NemoChonkDecoder> {
        Box::new(TekkenCodecDecoder {
            tokenizer: Arc::clone(&self.tokenizer),
            inner: TekkenStreamDecoder::new(),
        })
    }

    fn vocabulary(&self) -> Option<Arc<TokenVocabulary>> {
        self.vocabulary.clone()
    }
}

struct TekkenCodecDecoder {
    tokenizer: Arc<TekkenTokenizer>,
    inner: TekkenStreamDecoder,
}

impl NemoChonkDecoder for TekkenCodecDecoder {
    fn push(&mut self, token: u32) -> Result<String, String> {
        let keep = self.tokenizer.is_special_id(token)
            && matches!(
                self.tokenizer.id_to_token(token).ok().as_deref(),
                Some("[THINK]" | "[/THINK]" | "[TOOL_CALLS]" | "[ARGS]")
            );
        self.inner.push(&self.tokenizer, token, !keep)
    }

    fn flush(&mut self) -> String {
        self.inner.flush()
    }
}

/// Continuous-batching backend driven by [`NemoChonkBatchScheduler`].
pub struct NemoChonkMultiLaneBackend<R> {
    runtime: R,
    codec: Arc<dyn NemoChonkCodec>,
    model_id: String,
    policy: BatchPolicy,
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
        NemoChonkBatchScheduler::new(policy)?;
        Ok(Self {
            runtime,
            codec,
            model_id,
            policy,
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
        NemoChonkBatchScheduler::new(policy)?;
        Ok(Self {
            runtime,
            codec,
            model_id,
            policy,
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
        let mut scheduler = match NemoChonkBatchScheduler::new(self.policy) {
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
        let prompt = self.codec.encode_request(&params, job.wire())?;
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
        let constraints = constraints_for(&params.response_format)?;
        let chat = params.is_chat;
        let allow_thinking = chat && effort_from_params(&params) != NemoChonkReasoningEffort::None;
        Ok(PreparedChoice {
            max_tokens,
            prompt,
            sampling,
            constraints,
            chat,
            allow_thinking,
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
        for (idx, slot) in active.iter().enumerate().take(self.policy.max_lanes) {
            let candidate = LaneId(idx);
            if slot.is_none() && scheduler.lane_state(candidate) == Some(LaneState::Empty) {
                let resident = self.runtime.lane_resident_tokens(idx);
                let cache = if exact_append(resident, &prepared.prompt) {
                    resident.to_vec()
                } else {
                    Vec::new()
                };
                let _ = scheduler.sync_lane_cache(candidate, cache);
            }
        }
        let request_id = *request_seq;
        *request_seq = request_seq.saturating_add(1);
        let (lane, prefix_len) =
            match scheduler.submit(request_id, prepared.prompt.clone(), prepared.max_tokens) {
                Ok(admitted) => admitted,
                Err(_) => return Some(PendingJob { job, choice }),
            };
        let lane_idx = lane.0;
        let resident = self.runtime.lane_resident_tokens(lane_idx).to_vec();
        let exact = exact_append(&resident, &prepared.prompt);
        let cached = if exact { resident.len() } else { 0 };
        if !exact {
            if let Err(err) = self.runtime.reset_lane(lane_idx) {
                let _ = scheduler.cancel(lane);
                let _ = scheduler.release_lane(lane);
                job.finish(choice, Err(err.clone()));
                finish_remaining_choices_err(&job, choice, err);
                return None;
            }
            if active.iter().all(Option::is_none) {
                self.runtime.release_drafters();
            }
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
                    ..GenerateStats::default()
                },
            );
            finish_remaining_choices(&job, choice);
            return None;
        }

        let history = prepared.sampling.history(&prepared.prompt);
        let rng = Rng::from_seed(prepared.sampling.seed);
        let mut work = LaneWork {
            job,
            choice,
            max_tokens: prepared.max_tokens,
            prompt: prepared.prompt,
            sampling: prepared.sampling,
            constraints: prepared.constraints,
            vocabulary: self.codec.vocabulary(),
            allow_thinking: prepared.allow_thinking,
            history,
            rng,
            decoder: self.codec.decoder(),
            parser: NemoChonkStreamParser::new(),
            chat: prepared.chat,
            tool_index: 0,
            reasoning_tokens: 0,
            generated: Vec::new(),
            stop_tail: String::new(),
            pending_token: None,
            prefill_done: cached,
            cached_tokens: cached,
            started: Instant::now(),
            ttft_ms: None,
            drafted: 0,
            accepted: 0,
            rounds: 0,
            finish_reason: "length".into(),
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

    fn manual_prefill<J: BatchJob>(
        &mut self,
        work: &mut LaneWork<J>,
        lane: usize,
    ) -> Result<(), String> {
        if !exact_append(self.runtime.lane_resident_tokens(lane), &work.prompt) {
            self.runtime.reset_lane(lane)?;
            work.prefill_done = 0;
            work.cached_tokens = 0;
        }
        while work.prefill_done < work.prompt.len() {
            if work.job.is_cancelled() {
                return Err("cancelled".into());
            }
            let end = (work.prefill_done + self.policy.prefill_chunk_tokens).min(work.prompt.len());
            let last = end == work.prompt.len();
            self.runtime
                .prefill_lane_chunk(lane, &work.prompt[work.prefill_done..end], last)?;
            let _ = work.job.event(
                work.choice,
                StreamEvent::PrefillTokens(end - work.prefill_done),
            );
            work.prefill_done = end;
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
            let last = end == work.prompt.len();
            if let Err(err) =
                self.runtime
                    .prefill_lane_chunk(lane.0, &work.prompt[work.prefill_done..end], last)
            {
                self.fail_owned(scheduler, queued, lane, work, err);
                return;
            }
            let _ = work
                .job
                .event(work.choice, StreamEvent::PrefillTokens(take));
            work.prefill_done = end;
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
        let use_spec = work.constraints.is_none() && remaining > 1 && work.sampling.stop.is_empty();
        if use_spec {
            match self.runtime.single_lane_spec_step(
                lane.0,
                pending_token,
                remaining,
                &work.sampling,
                &mut work.history,
                &mut work.rng,
            ) {
                Ok(step) => {
                    work.drafted = work.drafted.saturating_add(step.drafted);
                    work.accepted = work.accepted.saturating_add(step.accepted);
                    work.rounds = work.rounds.saturating_add(step.rounds);
                    if step.tokens.is_empty() {
                        self.fail_owned(
                            scheduler,
                            queued,
                            lane,
                            work,
                            "speculative step returned no tokens".into(),
                        );
                        return;
                    }
                    for token in step.tokens {
                        match self.emit_token(&mut work, token, false) {
                            Ok(SampleOutcome::Continue(token)) => {
                                if let Err(err) = scheduler.record_decode_token(lane, token, false)
                                {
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
            Err(err) => self.fail_owned(scheduler, queued, lane, work, err),
        }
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
            let Some(work) = self.catch_up_decode_lane(scheduler, queued, lane, work) else {
                continue;
            };
            active[lane.0] = Some(work);
            live.push(lane);
        }
        live.sort();
        if live.is_empty() {
            return;
        }
        if live.len() == 1 {
            self.run_single_lane_decode(scheduler, active, queued, live[0]);
            return;
        }
        let lane_indices: Vec<usize> = live.iter().map(|lane| lane.0).collect();
        let input_tokens: Vec<u32> = live
            .iter()
            .map(|lane| {
                active[lane.0]
                    .as_ref()
                    .and_then(|work| work.pending_token)
                    .unwrap_or(0)
            })
            .collect();
        let logits = match self
            .runtime
            .decode_lanes_batch(&lane_indices, &input_tokens)
        {
            Ok(logits) => logits,
            Err(err) => {
                for lane in live {
                    if let Some(work) = active[lane.0].take() {
                        self.fail_owned(scheduler, queued, lane, work, err.clone());
                    }
                }
                return;
            }
        };
        for (offset, lane) in live.into_iter().enumerate() {
            let Some(work) = active[lane.0].take() else {
                continue;
            };
            if work.job.is_cancelled() {
                self.cancel_owned(scheduler, queued, lane, work);
                continue;
            }
            let Some(lane_logits) = logits.get(offset).cloned() else {
                self.fail_owned(
                    scheduler,
                    queued,
                    lane,
                    work,
                    "missing batched logits for lane".into(),
                );
                continue;
            };
            self.apply_sampled_logits(scheduler, queued, active, lane, work, &lane_logits);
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
        if !piece.is_empty() {
            work.stop_tail.push_str(&piece);
            let events = if work.chat {
                work.parser.push(&piece)
            } else {
                vec![NemoChonkStreamEvent::Content(piece)]
            };
            for event in events {
                if matches!(event, NemoChonkStreamEvent::Reasoning(_)) {
                    work.reasoning_tokens += 1;
                    if !work.job.event(
                        work.choice,
                        StreamEvent::ReasoningTokens(work.reasoning_tokens),
                    ) {
                        return Ok(SampleOutcome::Cancelled);
                    }
                }
                if !work
                    .job
                    .event(work.choice, map_stream_event(event, &mut work.tool_index))
                {
                    return Ok(SampleOutcome::Cancelled);
                }
            }
        }
        if work.constraints.is_some() && structured_ended(work, token)? {
            work.finish_reason = "stop".into();
            self.flush_work(work);
            return Ok(SampleOutcome::Finished);
        }
        if token == self.runtime.eos_token_id() {
            work.finish_reason = "stop".into();
            self.flush_work(work);
            return Ok(SampleOutcome::Finished);
        }
        if !work.sampling.stop.is_empty()
            && find_stop_suffix(&work.stop_tail, &work.sampling.stop).is_some()
        {
            work.finish_reason = "stop".into();
            self.flush_work(work);
            return Ok(SampleOutcome::Finished);
        }
        if work.generated.len() >= work.max_tokens {
            work.finish_reason = "length".into();
            self.flush_work(work);
            return Ok(SampleOutcome::Finished);
        }
        Ok(SampleOutcome::Continue(token))
    }

    fn flush_work<J: BatchJob>(&self, work: &mut LaneWork<J>) {
        let tail = work.decoder.flush();
        if !tail.is_empty() {
            let events = if work.chat {
                work.parser.push(&tail)
            } else {
                vec![NemoChonkStreamEvent::Content(tail)]
            };
            for event in events {
                let _ = work
                    .job
                    .event(work.choice, map_stream_event(event, &mut work.tool_index));
            }
        }
        if work.chat {
            for event in work.parser.finish() {
                let _ = work
                    .job
                    .event(work.choice, map_stream_event(event, &mut work.tool_index));
            }
        }
    }

    fn complete_lane<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        mut work: LaneWork<J>,
    ) {
        if work.tool_index > 0 {
            work.finish_reason = "tool_calls".into();
        }
        work.job.finish(work.choice, Ok(finish_stats(&work)));
        let _ = scheduler.release_lane(lane);
        requeue_next_choice(work.job, work.choice, queued);
    }

    fn cancel_owned<J: BatchJob>(
        &mut self,
        scheduler: &mut NemoChonkBatchScheduler,
        _queued: &mut Vec<PendingJob<J>>,
        lane: LaneId,
        work: LaneWork<J>,
    ) {
        let mut stats = finish_stats(&work);
        stats.finish_reason = "cancelled".into();
        work.job.finish(work.choice, Ok(stats));
        finish_remaining_choices(&work.job, work.choice);
        let _ = self.runtime.reset_lane(lane.0);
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

    fn multimodal_rejection(&self) -> Option<&'static str> {
        Some(TEXT_ONLY_REJECT)
    }

    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        let stats = self.runtime.vmm_stats();
        Some(bare_server::VmmMetricsSnapshot {
            reserved_virtual_bytes: stats.reserved_bytes as u64,
            committed_physical_bytes: stats.committed_bytes as u64,
            peak_committed_bytes: stats.peak_committed_bytes as u64,
            denied_total: 0,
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
}

struct PendingJob<J> {
    job: J,
    choice: usize,
}

struct PreparedChoice {
    max_tokens: usize,
    prompt: Vec<u32>,
    sampling: SamplingParams,
    constraints: Option<Constraints>,
    chat: bool,
    allow_thinking: bool,
}

struct LaneWork<J> {
    job: J,
    choice: usize,
    max_tokens: usize,
    prompt: Vec<u32>,
    sampling: SamplingParams,
    constraints: Option<Constraints>,
    vocabulary: Option<Arc<TokenVocabulary>>,
    allow_thinking: bool,
    history: TokenHistory,
    rng: Rng,
    decoder: Box<dyn NemoChonkDecoder>,
    parser: NemoChonkStreamParser,
    chat: bool,
    tool_index: usize,
    reasoning_tokens: usize,
    generated: Vec<u32>,
    stop_tail: String,
    pending_token: Option<u32>,
    prefill_done: usize,
    cached_tokens: usize,
    started: Instant,
    ttft_ms: Option<f64>,
    drafted: u64,
    accepted: u64,
    rounds: u64,
    finish_reason: String,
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
    if let (Some(constraints), Some(vocabulary)) =
        (work.constraints.as_ref(), work.vocabulary.as_ref())
    {
        let mut sampler = StructuredSampler::for_nemochonk(
            vocabulary,
            constraints,
            work.sampling.clone(),
            work.allow_thinking,
        )?;
        sampler.set_history(work.sampling.history(&work.prompt));
        for &token in &work.generated {
            let _ = sampler.accept(token)?;
        }
        sampler.next(logits, vocab, &work.sampling)
    } else if work.sampling.is_greedy() {
        Ok(argmax_token(logits, vocab))
    } else {
        Ok(work
            .sampling
            .sample(logits, vocab, &work.history, &mut work.rng))
    }
}

fn structured_ended<J>(work: &mut LaneWork<J>, token: u32) -> Result<bool, String> {
    let (Some(constraints), Some(vocabulary)) =
        (work.constraints.as_ref(), work.vocabulary.as_ref())
    else {
        return Ok(false);
    };
    let mut sampler = StructuredSampler::for_nemochonk(
        vocabulary,
        constraints,
        work.sampling.clone(),
        work.allow_thinking,
    )?;
    sampler.set_history(work.sampling.history(&work.prompt));
    let last = work.generated.len().saturating_sub(1);
    for &prev in &work.generated[..last] {
        let _ = sampler.accept(prev)?;
    }
    Ok(matches!(sampler.accept(token)?, StructuredEvent::End))
}

fn finish_stats<J>(work: &LaneWork<J>) -> GenerateStats {
    let drafts = NemoChonkMtpStats {
        drafted_tokens: work.drafted,
        accepted_tokens: work.accepted,
        rounds: work.rounds,
    };
    let mut stats = GenerateStats {
        prompt_tokens: work.prompt.len(),
        cached_tokens: work.cached_tokens,
        completion_tokens: work.generated.len(),
        finish_reason: work.finish_reason.clone(),
        ttft_ms: work.ttft_ms,
        prefix_cache_hit: Some(work.cached_tokens > 0),
        reasoning_tokens: work.chat.then_some(work.reasoning_tokens),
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
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    #[derive(Clone, Debug)]
    enum Call {
        Reset(usize),
        ReleaseDrafters,
        Prefill {
            tokens: Vec<u32>,
        },
        Decode {
            lanes: Vec<usize>,
        },
        Spec {
            lane: usize,
        },
    }

    struct MockRuntime {
        lanes: usize,
        max_seq_len: usize,
        vocab: usize,
        eos: u32,
        resident: Vec<Vec<u32>>,
        logits: Vec<Vec<f32>>,
        log: Vec<Call>,
        fail_prefill_lane: Option<usize>,
        emit: Vec<u32>,
        stats: VmmSlabStats,
        spec_push_history: bool,
        spec_history_seen: Vec<u8>,
    }

    impl MockRuntime {
        fn new(lanes: usize) -> Self {
            let vocab = 32;
            Self {
                lanes,
                max_seq_len: 128,
                vocab,
                eos: 1,
                resident: vec![Vec::new(); lanes],
                logits: vec![peak_logits(vocab, 10); lanes],
                log: Vec::new(),
                fail_prefill_lane: None,
                emit: vec![10; lanes],
                stats: VmmSlabStats {
                    reserved_bytes: 4096,
                    committed_bytes: 1024,
                    peak_committed_bytes: 2048,
                    ..VmmSlabStats::default()
                },
                spec_push_history: true,
                spec_history_seen: Vec::new(),
            }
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
        fn vmm_stats(&self) -> VmmSlabStats {
            self.stats
        }
        fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
            self.log.push(Call::Reset(lane));
            self.resident[lane].clear();
            Ok(())
        }
        fn release_drafters(&mut self) {
            self.log.push(Call::ReleaseDrafters);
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
            self.resident[lane].extend_from_slice(tokens);
            if predict {
                self.logits[lane] = peak_logits(self.vocab, self.emit[lane]);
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
        ) -> Result<Vec<Vec<f32>>, String> {
            self.log.push(Call::Decode {
                lanes: lanes.to_vec(),
            });
            let mut out = Vec::new();
            for (&lane, &token) in lanes.iter().zip(tokens.iter()) {
                self.resident[lane].push(token);
                self.logits[lane] = peak_logits(self.vocab, self.emit[lane]);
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
                    self.emit[lane]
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
        fn vocabulary(&self) -> Option<Arc<TokenVocabulary>> {
            None
        }
    }

    struct TinyDecoder;

    impl NemoChonkDecoder for TinyDecoder {
        fn push(&mut self, token: u32) -> Result<String, String> {
            if token <= 1 {
                return Ok(String::new());
            }
            let ch = char::from_u32(96 + (token % 26)).unwrap_or('?');
            Ok(ch.to_string())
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
    fn nemochonk_multilane_vmm_stats_and_response_format() {
        let backend = backend(2);
        let snap = BatchInferenceBackend::vmm_stats(&backend).expect("vmm");
        assert_eq!(snap.reserved_virtual_bytes, 4096);
        assert_eq!(snap.committed_physical_bytes, 1024);
        assert_eq!(snap.peak_committed_bytes, 2048);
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
}
