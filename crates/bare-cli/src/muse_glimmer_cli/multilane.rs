//! `bare serve --batch-lanes 2..`: one thread per request on a shared engine.
//!
//! Requests of a batch run the same code as a single lane, except that a [`LaneGate`] orders
//! their prompt chunks and lets one pass over the weights verify the tiles of all of them.
use super::*;
use bare_model::engine::argmax_f32;
use bare_model::muse_glimmer::cache::{LaneEngine, LaneGate, MuseLanes, Prepared};
use bare_server::{BatchInferenceBackend, BatchRequest};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{mpsc, Arc, MutexGuard, OnceLock};
use std::time::Duration;

/// Lanes that no request holds, and when each was last used.
struct Pool {
    free: Vec<bool>,
    used: Vec<u64>,
    clock: u64,
}

/// What a lane holds that a new prompt could reuse.
#[derive(Clone, Copy)]
struct Fit {
    /// Tokens in common with the prompt.
    shared: usize,
    /// Tokens of the live conversation.
    held: usize,
}

impl Pool {
    fn new(lanes: usize) -> Self {
        Self { free: vec![true; lanes], used: vec![0; lanes], clock: 0 }
    }

    /// Take the free lane that continues the prompt best, else the one unused for longest.
    /// All chats share a few tokens, so a short match is not a conversation to continue.
    fn take(&mut self, prompt: usize, fit: impl Fn(usize) -> Fit) -> Option<usize> {
        let score = |i: usize| {
            let Fit { shared, held } = fit(i);
            if 2 * shared >= prompt.min(held.max(1)) { shared } else { 0 }
        };
        let free = (0..self.free.len()).filter(|&i| self.free[i]);
        let lane = free.max_by_key(|&i| (score(i), std::cmp::Reverse((self.used[i], i))))?;
        self.free[lane] = false;
        Some(lane)
    }

    fn put(&mut self, lane: usize) {
        self.clock += 1;
        self.used[lane] = self.clock;
        self.free[lane] = true;
    }
}

/// A lane held by one request.
struct Held<'a> {
    pool: &'a Mutex<Pool>,
    lane: usize,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).put(self.lane);
    }
}

pub(crate) struct MultiLaneBackend {
    /// Loaded for the first image. Dropped before the lanes release the CUDA context.
    vision: Mutex<Option<MuseGlimmerVisionEncoder>>,
    gate: LaneGate<MuseLanes>,
    pool: Mutex<Pool>,
    lanes: usize,
    capacity: usize,
    tok: Arc<BareTokenizer>,
    dir: PathBuf,
    guard: MemoryGuard,
    model_id: String,
    options: MuseOptions,
    /// Whether prompt chunks join the rounds of decoding lanes.
    fused: bool,
    /// Loaded for the first constrained reply.
    vocabulary: OnceLock<Result<TokenVocabulary, String>>,
    decoded: DecodedImages,
    /// Where each lane leaves its verified tiles.
    taps: Vec<Tap>,
    /// The only user of the SSD directory. The lanes keep to memory. Whoever holds this must not
    /// wait for the gate, as lanes lock it during a turn.
    v2_store: Option<Mutex<V2Cache>>,
    /// Continue the conversation of each lane, unless something else ran on it since.
    samplers: Mutex<Vec<Option<SamplerWire>>>,
}

impl Drop for MultiLaneBackend {
    fn drop(&mut self) {
        self.gate.peek(|e| {
            let _ = e.ctx().set_current();
        });
    }
}

impl MultiLaneBackend {
    pub(crate) fn load(
        dir: &Path,
        model_id: String,
        opts: &crate::EngineOptions,
        lanes: usize,
    ) -> Result<Self, String> {
        let draft = assistant(&opts.drafter_choice, opts.draft_steps, dir);
        let options = MuseOptions::for_engine(opts)?;
        let Loaded { engine, tok, guard, identity } = Loaded::new(dir, &options, &draft, lanes)?;
        let capacity = engine.max_seq_len();
        let slots = options.prefix_slots.unwrap_or(1);
        let v2_store = V2Cache::for_engine(&engine, &identity, &options, lanes)?;
        let engine = MuseLanes::new(engine, lanes, &guard, identity, slots, None)?;
        Ok(Self {
            vision: Mutex::new(None),
            gate: LaneGate::new(engine),
            pool: Mutex::new(Pool::new(lanes)),
            lanes,
            capacity,
            tok,
            dir: dir.to_path_buf(),
            guard,
            model_id,
            options,
            fused: parse_fused_prefill(std::env::var("BARE_MUSE_FUSED_PREFILL").ok().as_deref()),
            vocabulary: OnceLock::new(),
            decoded: DecodedImages::default(),
            taps: vec![Tap::default(); lanes],
            v2_store: v2_store.map(Mutex::new),
            samplers: Mutex::new(vec![None; lanes]),
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn execution_label(&self) -> String {
        let label = self.options.execution_label(self.gate.peek(|e| e.adapter_id()));
        format!("{label}; batch-lanes={}", self.lanes)
    }

    fn prompt(&self, p: &GenerateParams, wire: Option<&WireChat>) -> Result<Prompt, String> {
        let image = |src: &str| self.decoded.take(src).map_or_else(|| load_image(src), Ok);
        request_prompt(&self.tok, p, wire, self.capacity, &image)
    }

    /// Hold the free lane that suits `ids` best. There is one, as no more threads than lanes run.
    fn hold(&self, ids: &[u32]) -> Result<Held<'_>, String> {
        let fits: Vec<Fit> = self.gate.peek(|e| {
            (0..self.lanes).map(|i| Fit { shared: e.affinity(i, ids), held: e.pos(i) }).collect()
        });
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let lane = pool.take(ids.len(), |i| fits[i]).ok_or("no free Muse Glimmer lane")?;
        Ok(Held { pool: &self.pool, lane })
    }

    fn v2(&self) -> Option<MutexGuard<'_, V2Cache>> {
        self.v2_store.as_ref().map(|v2| v2.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn checkpoints(&self) -> Result<MutexGuard<'_, V2Cache>, CheckpointError> {
        self.v2().ok_or(CheckpointError::Unsupported)
    }

    fn set_sampler(&self, lane: usize, sampler: Option<SamplerWire>) {
        self.samplers.lock().unwrap_or_else(|e| e.into_inner())[lane] = sampler;
    }

    /// Store the finished turn of `lane` on SSD.
    fn spill(&self, lane: usize) -> Result<bool, String> {
        // Let the other lanes decode while the spill of one of them is being written.
        while !self.v2().map_or(Ok(true), |mut v2| v2.ready_for(lane))? {
            std::thread::sleep(SPILL_POLL);
        }
        self.gate.turn().run(|e| {
            e.with_lane_v2(lane, |e, table| self.v2().map_or(Ok(false), |mut v2| v2.spill(lane, e, table)))
        })
    }

    /// Store the end of the prompt that the finished turn of `lane` answered. See
    /// [`V2Cache::spill_boundary`].
    fn spill_boundary(&self, lane: usize) -> Result<bool, String> {
        // The spill of the turn has the pages of the prompt. The other lanes go on meanwhile.
        while !self.v2().map_or(Ok(true), |mut v2| v2.landed(lane, false))? {
            std::thread::sleep(SPILL_POLL);
        }
        self.gate.turn().run(|e| {
            let boundary = e.with_lane(lane, |e, cache| Ok(cache.prompt_boundary(e)))?;
            let Some(boundary) = boundary else { return Ok(false) };
            e.with_lane_v2(lane, |e, table| {
                self.v2().map_or(Ok(false), |mut v2| v2.spill_boundary(lane, e, table, boundary))
            })
        })
    }

    /// `Backend::generate` on one of the lanes. Also returns the lane.
    fn generate(
        &self,
        p: &GenerateParams,
        wire: Option<&WireChat>,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<(GenerateStats, Held<'_>), String> {
        let started = Instant::now();
        let sampling = crate::sampling_params(p);
        let Prompt { ids, images } = self.prompt(p, wire)?;
        let (tools, choice) = request_tools(p)?;
        let schema = request_schema(&p.response_format)?;
        let forced = matches!(choice, MuseToolChoice::Required | MuseToolChoice::Named(_));
        let mut guide = None;
        if schema.is_some() || forced {
            let vocabulary = self.vocabulary.get_or_init(|| TokenVocabulary::from_dir(&self.dir));
            guide = MuseGuide::new(schema.as_ref(), tools, &choice, vocabulary.as_ref().map_err(Clone::clone)?);
        }
        let held = self.hold(&ids)?;
        let lane = held.lane;
        self.set_sampler(lane, None);
        // Reads the headers of the stored conversations, so do it before taking a turn.
        let stored = self.v2().and_then(|mut v2| v2.lookup(&ids, 0));
        let gone = || Err("request cancelled".to_owned());
        let mut turn = self.gate.turn();
        let mut read = None;
        let mut pick = loop {
            if cancelled() {
                return gone();
            }
            let prepared = turn.run(|e| {
                let prepared = e.with_lane(lane, |e, cache| {
                    // A request that was cancelled may have left some.
                    e.set_visual_rows(Vec::new())?;
                    cache.prepare_step(e, &ids, read.take())
                })?;
                if matches!(&prepared, Prepared::Ready(pick) if pick.restored_slot.is_some()) {
                    // Pages that both conversations share were still computed separately.
                    e.with_lane_v2(lane, |_, table| {
                        table.reset_all();
                        Ok(())
                    })?;
                }
                Ok(prepared)
            })?;
            match prepared {
                Prepared::Ready(pick) => break pick,
                Prepared::Read(mut next) => {
                    // Other lanes go on meanwhile, which they could not if this one kept its turn.
                    drop(turn);
                    next.load()?;
                    read = Some(next);
                    turn = self.gate.turn();
                }
            }
        };
        if let Some(hit) = stored.filter(|hit| hit.matched_tokens > pick.reuse) {
            // Holds up the other lanes for the time it takes to read the pages.
            pick.reuse = turn.run(|e| {
                let restored = e.with_lane_v2(lane, |e, table| {
                    self.v2().ok_or("no SSD cache")?.restore_hit(e, table, &hit)
                });
                match restored {
                    Ok(()) => pick.ssd_restored = true,
                    Err(e) => eprintln!("[muse-prefix-cache] SSD restore failed: {e}"),
                }
                Ok(e.pos(lane))
            })?;
        }
        let cached_tokens = pick.reuse;
        if cancelled() || !event(StreamEvent::Start { prompt_tokens: ids.len(), cached_tokens }) {
            return gone();
        }
        if needs_vision(&images, cached_tokens) {
            // Busy also counts as not loaded: another lane may be loading it.
            if !self.vision.try_lock().is_ok_and(|vision| vision.is_some()) {
                // A queued turn holds up rounds even while it runs nothing, so leave the queue.
                drop(turn);
                self.gate.peek(|e| e.ctx().set_current()).map_err(|e| e.to_string())?;
                load_vision(&mut self.vision.lock().unwrap_or_else(|e| e.into_inner()), &self.dir, &self.guard)?;
                if cancelled() {
                    return gone();
                }
                turn = self.gate.turn();
                // The new turn does not notice that a panic elsewhere cleared this lane before it.
                if self.gate.peek(|e| e.pos(lane)) != cached_tokens {
                    return Err("another Muse Glimmer lane failed".into());
                }
            }
            turn.run(|e| e.with_lane(lane, |e, _| {
                // Never waits for a load, as every lane gets here with the encoder loaded.
                let mut vision = self.vision.lock().unwrap_or_else(|e| e.into_inner());
                let vision = load_vision(&mut vision, &self.dir, &self.guard)?;
                let rows = visual_rows(vision, e, &self.guard, &images, cached_tokens)?;
                e.set_visual_rows(rows)
            }))?;
        }
        let mut last = &ids[cached_tokens..];
        let MuseOptions { prefill_chunk: base, prefill_chunk_explicit: explicit, .. } = self.options;
        let finish = |e: &mut MuseLanes| {
            e.with_lane(lane, |e, cache| {
                e.set_visual_rows(Vec::new())?;
                cache.checkpoint_prompt(e)
            })?;
            Ok(e.draft_counts(lane))
        };
        let (before, mut model) = loop {
            if cancelled() {
                return gone();
            }
            // Another lane may finish between two chunks. None can start, as this turn is first.
            if self.fused && turn.others_decoding(lane) {
                let size = |room| choose_fused_chunk(self.options.exec_mode, base, explicit, room);
                if let Some((n, reply)) = turn.fuse(lane, last, size, finish)? {
                    if let Some(reply) = reply {
                        break reply;
                    }
                    if !event(StreamEvent::PrefillTokens(n)) {
                        return gone();
                    }
                    last = &last[n..];
                    continue;
                }
            }
            let size = choose_prefill_chunk(base, explicit, turn.others_decoding(lane));
            if last.len() <= size {
                break turn.decode(lane, |e| {
                    e.with_lane(lane, |e, _| e.prefill(last))?;
                    finish(e)
                })?;
            }
            let (chunk, rest) = last.split_at(size);
            turn.run(|e| e.with_lane(lane, |e, _| prefill_chunk(e, chunk)))?;
            if !event(StreamEvent::PrefillTokens(size)) {
                return gone();
            }
            last = rest;
        };
        let first = argmax_f32(model.logits()) as u32;
        if !event(StreamEvent::PrefillTokens(last.len())) {
            return gone();
        }
        let seeded = v2::fixed_seed(&sampling);
        let mut replied = Replied::generate(
            &mut model, &self.tok, &ids, first, p, &seeded, guide.as_mut(), (tools, choice),
            &self.taps[lane], cancelled, event, started,
        );
        if self.v2_store.is_some() && replied.is_ok() {
            // Greedy replies leave the last logits on the device, where the next round of any
            // lane overwrites them. A checkpoint needs them.
            if let Err(e) = model.sync_logits() {
                replied = Err(e);
            }
        }
        let pos = model.pos();
        // Other lanes need not wait for this one any longer.
        drop(model);
        let replied = replied?;
        let (gen, reply) = replied.result?;
        if self.v2_store.is_some() {
            let guided = guide.is_some();
            self.set_sampler(lane, v2::reply_sampler(&sampling, &seeded, &ids, &gen.token_ids, guided, pos));
        }
        let after = self.gate.peek(|e| e.draft_counts(lane));
        Ok((request_stats(reply, ids.len(), &pick, before, after), held))
    }

    /// Serve one choice. Returns false if the rest of the job's choices are pointless.
    fn serve(&self, job: &BatchRequest, index: usize) -> bool {
        if !job.dispatch_choice(index) {
            return false;
        }
        let params = job.choice_params_cow(index);
        let run = || {
            self.generate(&params, job.wire.as_ref(), &|| job.is_cancelled(), &mut |e| job.event(index, e))
        };
        // A panic must fail this request only.
        let result = catch_unwind(AssertUnwindSafe(run))
            .unwrap_or_else(|_| Err("the Muse Glimmer lane panicked".into()));
        let (result, held) = match result {
            Ok((stats, held)) => (Ok(stats), Some(held)),
            Err(e) => (Err(e), None),
        };
        // The next prompt may leave the reasoning out.
        let reasoned = result.as_ref().is_ok_and(|stats| stats.reasoning_tokens.is_some());
        let delivered = job.finish(index, result);
        let Some(held) = held else { return false };
        if self.v2_store.is_some() {
            let attempt = |store: &dyn Fn() -> Result<bool, String>| {
                let stored = catch_unwind(AssertUnwindSafe(store)).unwrap_or_else(|_| Err("panic".into()));
                stored.unwrap_or_else(|e| {
                    eprintln!("[muse-prefix-cache] SSD spill failed: {e}");
                    false
                })
            };
            let mut stored = attempt(&|| self.spill(held.lane));
            if reasoned {
                stored |= attempt(&|| self.spill_boundary(held.lane));
            }
            job.record_post_turn_spill(stored);
        }
        delivered
    }
}

/// How often a finished lane checks whether the disk is done with another one.
const SPILL_POLL: Duration = Duration::from_millis(10);

impl BatchInferenceBackend for MultiLaneBackend {
    /// Saves the conversation of the lane that was used last.
    fn save_checkpoint(&mut self, req: &SaveCheckpointRequest) -> Result<SaveCheckpointResponse, CheckpointError> {
        drop(self.checkpoints()?);
        let lane = self.gate.peek(|e| e.best_save_lane()).ok_or_else(v2::nothing_to_save)?;
        let sampler = self.samplers.lock().unwrap_or_else(|e| e.into_inner())[lane].clone();
        let saved = self.gate.turn().run(|e| {
            e.with_lane_v2(lane, |e, table| Ok(self.checkpoints().and_then(|mut v2| v2.save(lane, e, table, sampler, req))))
        });
        saved.map_err(CheckpointError::Io)?
    }
    /// Replaces the conversation of an empty lane, else of the one unused for longest. The next
    /// prompt that continues the checkpoint finds it there. See [`V2Cache::restore`] for
    /// checkpoints that only restore their context.
    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        drop(self.checkpoints()?);
        let lane = self.gate.peek(|e| e.restore_target_lane());
        let chunk = self.options.prefill_chunk;
        let restored = self.gate.turn().run(|e| {
            e.with_lane_v2(lane, |e, table| {
                let held = e.resident().to_vec();
                let restored = self.checkpoints().and_then(|mut v2| v2.restore(e, table, req, chunk));
                if restored.is_ok() || e.resident() != held {
                    self.set_sampler(lane, None);
                }
                Ok(restored)
            })
        });
        let (response, sampler) = restored.map_err(CheckpointError::Io)??;
        self.set_sampler(lane, sampler);
        Ok(response)
    }
    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        self.checkpoints()?.list()
    }
    fn verify_checkpoint(&self, selector: &CheckpointSelectorDto) -> Result<VerifyCheckpointResponse, CheckpointError> {
        self.checkpoints()?.verify(selector)
    }
    fn unpin_checkpoint(&mut self, selector: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        self.checkpoints()?.unpin(selector)
    }
    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        self.taps = self.gate.peek(|e| e.set_xray(&active));
    }
    fn reports_xray(&self) -> bool {
        true
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        self.gate.peek(|lanes| {
            let stats = lanes.vmm_stats();
            Some(bare_server::VmmMetricsSnapshot {
                reserved_virtual_bytes: stats.reserved_bytes as u64,
                committed_physical_bytes: stats.committed_bytes as u64,
                peak_committed_bytes: stats.peak_committed_bytes as u64,
                denied_total: lanes.vmm_denied_total(),
            })
        })
    }
    fn max_seq_len(&self) -> Option<usize> {
        Some(self.capacity)
    }
    fn default_reasoning_effort() -> Option<f32> {
        Some(DEFAULT_EFFORT)
    }
    fn uses_ordered_chat(&self) -> bool {
        true
    }
    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        request_schema(format).map(|_| ())
    }
    fn request_validator(&self) -> RequestValidator {
        validator(self.tok.clone(), self.capacity, self.decoded.clone())
    }
    fn max_batch_size(&self) -> usize {
        self.lanes
    }
    fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
        self.run_batch_joinable(jobs, &mut |_, _| None);
    }
    fn run_batch_joinable(
        &mut self,
        jobs: Vec<BatchRequest>,
        next: &mut dyn FnMut(&Self, Duration) -> Option<BatchRequest>,
    ) {
        let this = &*self;
        // Counting needs no lane.
        let start = |job: BatchRequest| {
            if job.count_only {
                job.finish_count(this.prompt(&job.params, job.wire.as_ref()).map(|prompt| prompt.ids.len()));
                return None;
            }
            job.defer_choices();
            Some(job)
        };
        let jobs = jobs.into_iter().filter_map(start).collect();
        run_choices(
            jobs,
            |job| job.choices,
            this.lanes,
            &mut |wait| next(this, wait).and_then(start),
            |job, index| this.serve(job, index),
        );
    }
}

/// Most prompt tokens per chunk while another lane decodes. That lane gets one round between
/// two chunks, so the chunk sets the longest pause in its reply.
const OVERLAP_PREFILL_CHUNK: usize = 256;

/// Tokens of the next prompt chunk. A size that the user chose always wins.
fn choose_prefill_chunk(base: usize, explicit: bool, others_decoding: bool) -> usize {
    if others_decoding && !explicit { base.min(OVERLAP_PREFILL_CHUNK) } else { base }
}

/// Rows of a pass that verifies tiles and runs a prompt chunk. On GB10 these sizes help both
/// the prompt and the replies. EXACT passes spend more time per row, so they pause the replies
/// longer than separate ones do from 384 rows on, FAST passes from 512.
fn fused_rows(mode: ExecMode) -> usize {
    match mode {
        ExecMode::Exact => 256,
        ExecMode::Fast => 384,
    }
}

/// Tokens of the next prompt chunk in a round that has room for `room` of them. Zero to run
/// the chunk on its own, as when the user chose a size that does not fit.
fn choose_fused_chunk(mode: ExecMode, base: usize, explicit: bool, room: usize) -> usize {
    match explicit {
        true if base <= room => base,
        true => 0,
        // The tiles take the rest of the widest pass.
        false => (room + fused_rows(mode)).saturating_sub(MuseLanes::PASS_ROWS),
    }
}

/// `BARE_MUSE_FUSED_PREFILL=0` keeps prompt chunks and rounds apart.
fn parse_fused_prefill(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// How often a free lane looks for a new request.
const POLL: Duration = Duration::from_millis(2);

/// Call `serve` for every choice of every job on up to `lanes` threads: first choices first,
/// so that no job waits for the alternatives of another one. Stops with a job's choices once
/// one returns false. Lanes that are left take jobs from `next` until all lanes are free.
fn run_choices<J: Send + Sync>(
    jobs: Vec<J>,
    choices: impl Fn(&J) -> usize,
    lanes: usize,
    next: &mut dyn FnMut(Duration) -> Option<J>,
    serve: impl Fn(&J, usize) -> bool + Sync,
) {
    /// Frees the lane even if its thread panics.
    struct Done(mpsc::Sender<()>);
    impl Drop for Done {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let share = |job: J| (choices(&job), Arc::new((job, AtomicBool::new(false))));
    let jobs: Vec<_> = jobs.into_iter().map(share).collect();
    let most = jobs.iter().map(|job| job.0).max().unwrap_or(0);
    let mut queue: VecDeque<_> = (0..most)
        .flat_map(|index| jobs.iter().filter(move |job| index < job.0).map(move |job| (job.1.clone(), index)))
        .collect();
    drop(jobs);
    let (done, finished) = mpsc::channel();
    let mut running = 0;
    let serve = &serve;
    std::thread::scope(|s| loop {
        running -= finished.try_iter().count();
        while running < lanes {
            let Some((job, index)) = queue.pop_front() else { break };
            if job.1.load(Relaxed) {
                continue;
            }
            running += 1;
            let done = Done(done.clone());
            s.spawn(move || {
                // Dropped in reverse order, so the job is gone before the lane counts as free.
                let (_done, job) = (done, job);
                if !serve(&job.0, index) {
                    job.1.store(true, Relaxed);
                }
            });
        }
        if running == 0 {
            break;
        }
        if running == lanes {
            let _ = finished.recv();
            running -= 1;
        } else if let Some(job) = next(POLL) {
            let (n, job) = share(job);
            queue.extend((0..n).map(|index| (job.clone(), index)));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn prompt_chunks_shrink_only_while_another_lane_decodes() {
        for base in [512, 1024, 4096] {
            assert_eq!(choose_prefill_chunk(base, false, false), base);
            assert_eq!(choose_prefill_chunk(base, false, true), 256);
        }
        // Never larger than the base.
        assert_eq!(choose_prefill_chunk(64, false, true), 64);
        // An explicit size wins.
        for base in [32, 256, 1024, 4096] {
            for others_decoding in [false, true] {
                assert_eq!(choose_prefill_chunk(base, true, others_decoding), base);
            }
        }
    }

    #[test]
    fn fused_chunks_fill_the_pass_next_to_the_tiles() {
        for (mode, rows) in [(ExecMode::Exact, 256), (ExecMode::Fast, 384)] {
            for tiles in [1, 16, 32, 64] {
                let room = MuseLanes::PASS_ROWS - tiles;
                for base in [512, 1024] {
                    assert_eq!(choose_fused_chunk(mode, base, false, room) + tiles, rows);
                }
                for base in [32, 256, room] {
                    assert_eq!(choose_fused_chunk(mode, base, true, room), base);
                }
                // Too large to share a pass, so it runs on its own.
                for base in [room + 1, 1024, 4096] {
                    assert_eq!(choose_fused_chunk(mode, base, true, room), 0);
                }
            }
            assert_eq!(choose_fused_chunk(mode, 1024, false, 0), 0);
        }
        for (value, on) in [(None, true), (Some("1"), true), (Some(""), true), (Some("0"), false), (Some(" 0 "), false)] {
            assert_eq!(parse_fused_prefill(value), on);
        }
    }

    #[test]
    fn prompts_go_to_the_lane_that_holds_their_conversation() {
        let mut pool = Pool::new(3);
        let fit = |shared: [usize; 3], held: [usize; 3]| move |i: usize| Fit { shared: shared[i], held: held[i] };
        // Nothing to reuse: lanes in order.
        assert_eq!(pool.take(100, fit([0; 3], [0; 3])), Some(0));
        assert_eq!(pool.take(100, fit([0; 3], [0; 3])), Some(1));
        pool.put(1);
        pool.put(0);
        // A shared header is no reason to drop a conversation while a lane is empty.
        assert_eq!(pool.take(500, fit([20, 20, 0], [400, 900, 0])), Some(2));
        pool.put(2);
        // The next turn, whose reasoning the client dropped.
        assert_eq!(pool.take(500, fit([20, 450, 20], [400, 900, 30])), Some(1));
        // A better lane is busy. Otherwise the oldest one.
        assert_eq!(pool.take(500, fit([20, 450, 20], [400, 900, 300])), Some(0));
        assert_eq!(pool.take(500, fit([20, 450, 20], [400, 900, 300])), Some(2));
        assert_eq!(pool.take(500, fit([0; 3], [0; 3])), None);
    }

    #[test]
    fn choices_run_in_waves_and_stop_with_their_job() {
        for lanes in [1, 2, 4] {
            let seen = Mutex::new(Vec::new());
            let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
            run_choices(vec![1, 3, 2, 3], |&n| n, lanes, &mut |_| None, |&n, index| {
                peak.fetch_max(running.fetch_add(1, Relaxed) + 1, Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(5));
                seen.lock().unwrap().push((n, index));
                running.fetch_sub(1, Relaxed);
                n != 2
            });
            let mut seen = seen.into_inner().unwrap();
            seen.sort_unstable();
            seen.retain(|&item| item != (2, 1) || lanes == 1);
            assert_eq!(seen, [(1, 0), (2, 0), (3, 0), (3, 0), (3, 1), (3, 1), (3, 2), (3, 2)]);
            assert!(peak.into_inner() <= lanes);
        }
        run_choices(Vec::<usize>::new(), |&n| n, 4, &mut |_| None, |_, _| true);
    }

    #[test]
    fn a_free_lane_takes_a_job_while_another_one_runs() {
        let (joined, waiting) = mpsc::channel();
        let waiting = Mutex::new(waiting);
        let mut later = vec!["third", "second"];
        run_choices(
            vec!["first"],
            |_| 1,
            2,
            &mut |_| later.pop(),
            |&job, _| {
                match job {
                    // Lasts until the others have come and gone on the second lane.
                    "first" => {
                        let waiting = waiting.lock().unwrap();
                        let next = || waiting.recv_timeout(Duration::from_secs(5)).unwrap();
                        assert_eq!([next(), next()], ["second", "third"]);
                    }
                    job => joined.clone().send(job).unwrap(),
                }
                true
            },
        );
        assert!(later.is_empty());
    }
}
